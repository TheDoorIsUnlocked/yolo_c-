#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

// Shared-memory preview header (also mirrored to python-client/ipc_protocol.py).
// Layout: header (64 bytes) followed by w*h*3 BGR bytes.
struct PreviewHeader {
  uint64_t magic;   // kPreviewMagic
  uint64_t seq;     // seqlock: odd = writer active; even = coherent frame
                    // (incremented by 2 per published frame, release store)
  int32_t w, h;
  uint64_t tsMs;
  uint64_t frameBytes;
};

// Unix-domain-socket JSON server + POSIX shared memory preview writer.
class IpcServer {
 public:
  // Returns a JSON response string for a command payload.
  using CommandHandler = std::function<std::string(const std::string &)>;

  IpcServer();
  ~IpcServer();

  bool start(const std::string &sockPath, const std::string &shmName,
             size_t shmBytes, std::string &err);
  void stop();

  bool publishPreview(const uint8_t *bgr, int w, int h, uint64_t tsMs);
  void broadcast(const std::string &json);

  void setCommandHandler(CommandHandler h) { commandHandler_ = std::move(h); }

 private:
  void acceptLoop();
  void clientLoop(int fd);
  void removeClient(int fd);
  void cleanupSocket();
  void cleanupShm();

  std::string sockPath_;
  std::string shmName_;
  size_t shmBytes_ = 0;
  int listenFd_ = -1;
  int shmFd_ = -1;
  uint8_t *shmBase_ = nullptr;
  PreviewHeader *header_ = nullptr;
  uint8_t *frameBase_ = nullptr;
  uint64_t seq_ = 0;

  std::atomic<bool> running_{false};
  std::thread acceptThread_;
  std::thread shmCleanup_;
  std::vector<int> clients_;
  std::mutex muClients_;

  CommandHandler commandHandler_;
};
