#include "ipc_server.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include <cstring>
#include <ctime>
#include <mutex>

namespace {

constexpr uint64_t kPreviewMagic = 0x48565350524556ULL;  // "HVSPREV"
constexpr size_t kMaxLine = 1 << 16;

uint64_t NowMs() {
  struct timespec ts;
  clock_gettime(CLOCK_REALTIME, &ts);
  return static_cast<uint64_t>(ts.tv_sec) * 1000 + ts.tv_nsec / 1000000;
}

}  // namespace

IpcServer::IpcServer() = default;

IpcServer::~IpcServer() {
  stop();
}

bool IpcServer::start(const std::string &sockPath, const std::string &shmName,
                      size_t shmBytes, std::string &err) {
  sockPath_ = sockPath;
  shmName_ = shmName;
  shmBytes_ = shmBytes;

  // Shared memory (POSIX, no file needed: /dev/shm-backed on Linux).
  shmFd_ = shm_open(shmName.c_str(), O_CREAT | O_RDWR, 0666);
  if (shmFd_ < 0) {
    err = std::string("shm_open failed: ") + strerror(errno);
    return false;
  }
  if (ftruncate(shmFd_, static_cast<off_t>(shmBytes_)) != 0) {
    err = std::string("ftruncate failed: ") + strerror(errno);
    return false;
  }
  shmBase_ = static_cast<uint8_t *>(
      mmap(nullptr, shmBytes_, PROT_READ | PROT_WRITE, MAP_SHARED, shmFd_, 0));
  if (shmBase_ == MAP_FAILED) {
    shmBase_ = nullptr;
    err = std::string("mmap failed: ") + strerror(errno);
    return false;
  }
  header_ = reinterpret_cast<PreviewHeader *>(shmBase_);
  frameBase_ = shmBase_ + sizeof(PreviewHeader);
  memset(shmBase_, 0, shmBytes_);
  header_->magic = kPreviewMagic;
  header_->frameBytes = shmBytes_ - sizeof(PreviewHeader);

  // Unix domain socket.
  listenFd_ = socket(AF_UNIX, SOCK_STREAM, 0);
  if (listenFd_ < 0) {
    err = std::string("socket failed: ") + strerror(errno);
    return false;
  }
  struct sockaddr_un addr;
  memset(&addr, 0, sizeof(addr));
  addr.sun_family = AF_UNIX;
  if (sockPath_.size() >= sizeof(addr.sun_path)) {
    err = "socket path too long";
    return false;
  }
  strncpy(addr.sun_path, sockPath_.c_str(), sizeof(addr.sun_path) - 1);
  unlink(sockPath_.c_str());
  if (bind(listenFd_, reinterpret_cast<struct sockaddr *>(&addr),
           sizeof(addr)) != 0) {
    err = std::string("bind failed: ") + strerror(errno);
    return false;
  }
  if (listen(listenFd_, 8) != 0) {
    err = std::string("listen failed: ") + strerror(errno);
    return false;
  }
  // Non-blocking accept so the accept loop can observe stop() promptly
  // (otherwise shutdown can deadlock joining a thread blocked in accept()).
  int flags = fcntl(listenFd_, F_GETFL, 0);
  fcntl(listenFd_, F_SETFL, flags | O_NONBLOCK);

  running_ = true;
  acceptThread_ = std::thread(&IpcServer::acceptLoop, this);
  return true;
}

void IpcServer::acceptLoop() {
  while (running_) {
    int fd = accept(listenFd_, nullptr, nullptr);
    if (fd >= 0) {
      int flags = fcntl(fd, F_GETFL, 0);
      fcntl(fd, F_SETFL, flags | O_NONBLOCK);
      {
        std::lock_guard<std::mutex> lk(muClients_);
        clients_.push_back(fd);
      }
      std::thread(&IpcServer::clientLoop, this, fd).detach();
      continue;
    }
    if (errno == EAGAIN || errno == EWOULDBLOCK) {
      struct timespec ts {0, 10 * 1000 * 1000};
      nanosleep(&ts, nullptr);
      continue;
    }
    if (!running_) break;
    struct timespec ts {0, 50 * 1000 * 1000};
    nanosleep(&ts, nullptr);
  }
}

void IpcServer::clientLoop(int fd) {
  std::string buf;
  char tmp[4096];
  while (running_) {
    ssize_t n = recv(fd, tmp, sizeof(tmp), 0);
    if (n <= 0) {
      if (n == 0) break;  // peer closed
      if (errno == EAGAIN || errno == EWOULDBLOCK) {
        struct timespec ts {0, 20 * 1000 * 1000};
        nanosleep(&ts, nullptr);
        continue;
      }
      break;
    }
    buf.append(tmp, static_cast<size_t>(n));
    if (buf.size() > kMaxLine * 4) buf.clear();  // guard
    size_t pos;
    while ((pos = buf.find('\n')) != std::string::npos) {
      std::string line = buf.substr(0, pos);
      buf.erase(0, pos + 1);
      if (!line.empty() && commandHandler_) {
        std::string resp = commandHandler_(line);
        if (!resp.empty()) {
          resp.push_back('\n');
          send(fd, resp.data(), resp.size(), MSG_NOSIGNAL);
        }
      }
    }
  }
  removeClient(fd);
  close(fd);
}

void IpcServer::removeClient(int fd) {
  std::lock_guard<std::mutex> lk(muClients_);
  for (auto it = clients_.begin(); it != clients_.end(); ++it) {
    if (*it == fd) {
      clients_.erase(it);
      break;
    }
  }
}

void IpcServer::broadcast(const std::string &json) {
  std::string line = json + "\n";
  std::lock_guard<std::mutex> lk(muClients_);
  for (int fd : clients_) {
    ssize_t r = send(fd, line.data(), line.size(), MSG_NOSIGNAL);
    if (r < 0 && (errno == EPIPE || errno == ECONNRESET)) {
      // dead client; will be cleaned up by its own loop
    }
  }
}

bool IpcServer::publishPreview(const uint8_t *bgr, int w, int h,
                               uint64_t tsMs) {
  if (!frameBase_ || header_->frameBytes < static_cast<size_t>(w) * h * 3) {
    return false;
  }
  // Seqlock: odd seq = writer active (frame may be torn), even seq = coherent.
  // Readers retry while seq is odd or if it changed during their read.
  __atomic_store_n(&header_->seq, seq_ + 1, __ATOMIC_RELEASE);
  memcpy(frameBase_, bgr, static_cast<size_t>(w) * h * 3);
  header_->w = w;
  header_->h = h;
  header_->tsMs = tsMs;
  seq_ += 2;
  __atomic_store_n(&header_->seq, seq_, __ATOMIC_RELEASE);
  return true;
}

void IpcServer::stop() {
  running_ = false;
  if (listenFd_ >= 0) {
    close(listenFd_);  // wake the accept loop
    listenFd_ = -1;
  }
  if (acceptThread_.joinable()) acceptThread_.join();
  {
    std::lock_guard<std::mutex> lk(muClients_);
    for (int fd : clients_) close(fd);
    clients_.clear();
  }
  cleanupSocket();
  cleanupShm();
}

void IpcServer::cleanupSocket() {
  if (listenFd_ >= 0) {
    close(listenFd_);
    listenFd_ = -1;
  }
  if (!sockPath_.empty()) unlink(sockPath_.c_str());
}

void IpcServer::cleanupShm() {
  if (shmBase_) {
    munmap(shmBase_, shmBytes_);
    shmBase_ = nullptr;
  }
  if (shmFd_ >= 0) {
    close(shmFd_);
    shmFd_ = -1;
  }
  if (!shmName_.empty()) shm_unlink(shmName_.c_str());
}
