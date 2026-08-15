#include "capture/mvs_camera.h"
#include "ipc/ipc_server.h"
#include "postprocess.h"
#include "preprocess/gpu_preprocess.h"
#include "trt_engine.h"

#include <cuda_runtime_api.h>
#include <opencv2/imgproc.hpp>

#include <csignal>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

using Clock = std::chrono::high_resolution_clock;

double Ms(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

volatile sig_atomic_t g_quit = 0;
void OnSignal(int) { g_quit = 1; }

struct Options {
  std::string source = "bayer:testdata/355_bayer.raw";
  std::string engine = "models/3631_fp16.engine";
  std::string names = "models/3631.names";
  std::string modelsDir = "models";
  std::string logDir = "out/records";
  float conf = 0.25f;
  int imgsz = 640;
  int frames = 0;  // 0 = run until Ctrl+C / quit command
  int camWidth = 3072;
  int camHeight = 2048;
  std::string sockPath = "/tmp/hvs_service.sock";
  std::string shmName = "/hvs_preview";
  int previewW = 720;
  int previewH = 480;
};

bool ParseArgs(int argc, char **argv, Options &opt, std::string &err) {
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&](const char *name) -> std::string {
      if (i + 1 >= argc) {
        fprintf(stderr, "missing value for %s\n", name);
        return "";
      }
      return argv[++i];
    };
    if (a == "--source") opt.source = next("--source");
    else if (a == "--engine") opt.engine = next("--engine");
    else if (a == "--names") opt.names = next("--names");
    else if (a == "--conf") opt.conf = std::stof(next("--conf"));
    else if (a == "--imgsz") opt.imgsz = std::stoi(next("--imgsz"));
    else if (a == "--frames") opt.frames = std::stoi(next("--frames"));
    else if (a == "--cam-width") opt.camWidth = std::stoi(next("--cam-width"));
    else if (a == "--cam-height") opt.camHeight = std::stoi(next("--cam-height"));
    else if (a == "--socket-path") opt.sockPath = next("--socket-path");
    else if (a == "--shm-name") opt.shmName = next("--shm-name");
    else if (a == "--preview-w") opt.previewW = std::stoi(next("--preview-w"));
    else if (a == "--preview-h") opt.previewH = std::stoi(next("--preview-h"));
    else if (a == "--models-dir") opt.modelsDir = next("--models-dir");
    else if (a == "--log-dir") opt.logDir = next("--log-dir");
    else if (a == "--help") {
      printf("usage: service_main --source camera:<ip>|bayer:<raw> "
             "[--engine e] [--names n] [--conf 0.25] [--frames N] "
             "[--models-dir models] [--log-dir out/records]\n");
      return false;
    } else {
      err = "unknown argument: " + a;
      return false;
    }
  }
  return true;
}

bool LoadNames(const std::string &path, std::vector<std::string> &names) {
  std::ifstream f(path);
  if (!f) return false;
  std::string line;
  while (std::getline(f, line)) {
    while (!line.empty() && (line.back() == '\r' || line.back() == ' ' ||
                             line.back() == '\t')) line.pop_back();
    if (!line.empty()) names.push_back(line);
  }
  return true;
}

// Minimal JSON field extraction for the v1 control protocol:
// extracts a string or number value for a top-level key.
std::string JsonField(const std::string &s, const std::string &key) {
  const std::string pat = "\"" + key + "\"";
  size_t p = s.find(pat);
  if (p == std::string::npos) return "";
  p += pat.size();
  while (p < s.size() && (s[p] == ' ' || s[p] == '\t')) ++p;
  if (p < s.size() && s[p] == ':') ++p;
  while (p < s.size() && (s[p] == ' ' || s[p] == '\t')) ++p;
  if (p >= s.size()) return "";
  if (s[p] == '"') {
    size_t q = s.find('"', p + 1);
    return q == std::string::npos ? "" : s.substr(p + 1, q - p - 1);
  }
  size_t end = s.find_first_of(",}", p);
  std::string v = s.substr(p, end == std::string::npos ? std::string::npos : end - p);
  while (!v.empty() && (v.back() == ' ' || v.back() == '\t')) v.pop_back();
  return v;
}

std::string JsonEscape(const std::string &s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          char buf[8];
          snprintf(buf, sizeof(buf), "\\u%04x", c);
          out += buf;
        } else {
          out += c;
        }
    }
  }
  return out;
}

// ISO-8601 local timestamp with milliseconds and the +08:00 offset (Asia/Shanghai).
std::string NowIso() {
  using namespace std::chrono;
  auto now = system_clock::now();
  auto ms = duration_cast<milliseconds>(now.time_since_epoch()).count();
  time_t sec = static_cast<time_t>(ms / 1000);
  int rem = static_cast<int>(ms % 1000);
  struct tm tm;
  localtime_r(&sec, &tm);
  char buf[64];
  strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%S", &tm);
  char off[8];
  strftime(off, sizeof(off), "%z", &tm);  // e.g. "+0800"
  std::string zone = off;
  if (zone.size() == 5) zone.insert(3, 1, ':');
  char out[96];
  snprintf(out, sizeof(out), "%s.%03d%s", buf, rem, zone.c_str());
  return out;
}

struct RuntimeModel {
  std::shared_ptr<TrtEngine> engine;
  std::vector<float> output;
  std::vector<std::string> names;
  std::string name;  // basename, e.g. "3631_fp16"
  std::string path;
  std::string namesFile;  // resolved names file, empty = fallback
};

bool BuildModel(const std::string &path, const std::string &modelsDir,
                const std::vector<std::string> &fallbackNames,
                std::shared_ptr<RuntimeModel> &out, std::string &err) {
  auto m = std::make_shared<RuntimeModel>();
  m->engine = std::make_shared<TrtEngine>();
  if (!m->engine->load(path, err)) return false;

  const TrtBinding *in = m->engine->inputBinding();
  const TrtBinding *ob = m->engine->outputBinding();
  if (in->dims.size() != 4 || in->dims[1] != 3 || in->dims[2] != 640 ||
      in->dims[3] != 640) {
    err = "engine input must be 1x3x640x640 (this build supports 640 only)";
    return false;
  }
  if (ob->dims.size() < 2 || ob->dims.back() != 6) {
    err = "engine output must be (N,6) detection tensor";
    return false;
  }
  m->output.assign(static_cast<size_t>(m->engine->outputVolume()), 0.f);

  m->name = std::filesystem::path(path).stem().string();
  m->path = path;
  std::string namesPath =
      (std::filesystem::path(modelsDir) / (m->name + ".names")).string();
  if (LoadNames(namesPath, m->names)) {
    m->namesFile = namesPath;
  } else {
    m->names = fallbackNames;
  }
  out = std::move(m);
  return true;
}

// Daily JSONL result logger. One line per frame: ts, seq, model, fps, conf,
// ng, detections. Appends + flushes per frame for durability.
class ResultLogger {
 public:
  bool open(const std::string &dir, std::string &err) {
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) {
      err = "cannot create log dir " + dir + ": " + ec.message();
      return false;
    }
    dir_ = dir;
    return true;
  }

  void write(const std::string &jsonLine) {
    std::string day = DayStamp();
    if (day != day_ || !file_.is_open()) {
      file_.close();
      std::string path = dir_ + "/detections-" + day + ".jsonl";
      file_.open(path, std::ios::app);
      day_ = day;
    }
    if (file_.is_open()) {
      file_ << jsonLine << '\n';
      file_.flush();
    }
  }

  const std::string &dir() const { return dir_; }

 private:
  static std::string DayStamp() {
    using namespace std::chrono;
    time_t sec = system_clock::to_time_t(system_clock::now());
    struct tm tm;
    localtime_r(&sec, &tm);
    char buf[16];
    strftime(buf, sizeof(buf), "%Y%m%d", &tm);
    return buf;
  }

  std::string dir_;
  std::string day_;
  std::ofstream file_;
};

bool IsNgClass(const std::string &cls) {
  return cls.find("NG") != std::string::npos ||
         cls.find("ng") != std::string::npos;
}

}  // namespace

int main(int argc, char **argv) {
  Options opt;
  std::string err;
  if (!ParseArgs(argc, argv, opt, err)) {
    if (!err.empty()) fprintf(stderr, "error: %s\n", err.c_str());
    return 2;
  }
  signal(SIGINT, OnSignal);
  signal(SIGTERM, OnSignal);

  std::vector<std::string> fallbackNames;
  if (!opt.names.empty() && !LoadNames(opt.names, fallbackNames)) {
    fprintf(stderr, "warning: cannot read names file %s\n", opt.names.c_str());
  }

  std::shared_ptr<RuntimeModel> model;
  if (!BuildModel(opt.engine, opt.modelsDir, fallbackNames, model, err)) {
    fprintf(stderr, "error: %s\n", err.c_str());
    return 1;
  }
  printf("engine loaded: %s (output %zu floats, names=%zu)\n",
         model->path.c_str(), model->output.size(), model->names.size());
  std::mutex modelMtx;  // guards the shared_ptr swap only (load happens off-lock)

  GpuPreprocessor pre;
  if (!pre.init(opt.camWidth, opt.camHeight, opt.imgsz, err)) {
    fprintf(stderr, "error: %s\n", err.c_str());
    return 1;
  }
  cv::cuda::Stream stream;
  float *tensorDevice = nullptr;
  const size_t tensorBytes =
      static_cast<size_t>(3) * opt.imgsz * opt.imgsz * sizeof(float);
  if (cudaMalloc(reinterpret_cast<void **>(&tensorDevice), tensorBytes) !=
      cudaSuccess) {
    fprintf(stderr, "error: cudaMalloc tensor\n");
    return 1;
  }

  // Source setup.
  MvsCamera cam;
  std::vector<uint8_t> bayerBuf;
  const uint8_t *bayerPtr = nullptr;
  bool isCamera = opt.source.rfind("camera:", 0) == 0;
  bool isBayer = opt.source.rfind("bayer:", 0) == 0;
  if (isCamera) {
    std::string ip = opt.source.substr(7);
    if (!cam.open(ip, opt.camWidth, opt.camHeight, err) ||
        !cam.startGrab(err)) {
      fprintf(stderr, "error: %s\n", err.c_str());
      return 1;
    }
  } else if (isBayer) {
    std::string path = opt.source.substr(6);
    std::ifstream f(path, std::ios::binary);
    if (!f) {
      fprintf(stderr, "error: cannot open bayer file %s\n", path.c_str());
      return 1;
    }
    const size_t expect = static_cast<size_t>(opt.camWidth) * opt.camHeight;
    bayerBuf.resize(expect);
    f.read(reinterpret_cast<char *>(bayerBuf.data()), expect);
    if (f.gcount() != static_cast<std::streamsize>(expect)) {
      fprintf(stderr, "error: bayer file too small\n");
      return 1;
    }
    bayerPtr = bayerBuf.data();
  } else {
    fprintf(stderr, "error: --source must start with camera: or bayer:\n");
    return 2;
  }

  ResultLogger logger;
  if (!logger.open(opt.logDir, err)) {
    fprintf(stderr, "error: %s\n", err.c_str());
    return 1;
  }
  printf("result log dir: %s\n", logger.dir().c_str());

  // IPC.
  IpcServer ipc;
  std::atomic<float> conf(opt.conf);
  std::atomic<bool> runFlag(true);
  std::atomic<uint64_t> frameCount(0);
  std::atomic<double> fps(0.0);
  std::atomic<uint64_t> ngTotal(0);
  std::string lastError = "";
  ipc.setCommandHandler([&](const std::string &line) -> std::string {
    std::string cmd = JsonField(line, "cmd");
    if (cmd == "status") {
      std::string curModel;
      size_t namesCount = 0;
      {
        std::lock_guard<std::mutex> lk(modelMtx);
        curModel = model->name;
        namesCount = model->names.size();
      }
      char buf[512];
      snprintf(buf, sizeof(buf),
               "{\"req\":\"status\",\"status\":\"%s\",\"fps\":%.1f,"
               "\"frame_count\":%llu,\"ng_total\":%llu,\"model\":\"%s\","
               "\"class_count\":%zu,\"log_dir\":\"%s\",\"error\":%s}",
               runFlag.load() ? "running" : "stopped", fps.load(),
               static_cast<unsigned long long>(frameCount.load()),
               static_cast<unsigned long long>(ngTotal.load()),
               JsonEscape(curModel).c_str(), namesCount,
               JsonEscape(logger.dir()).c_str(),
               lastError.empty() ? "null" : ("\"" + JsonEscape(lastError) + "\"").c_str());
      return buf;
    }
    if (cmd == "set_params") {
      std::string c = JsonField(line, "conf");
      if (!c.empty()) conf.store(std::stof(c));
      return "{\"req\":\"set_params\",\"status\":\"ok\"}";
    }
    if (cmd == "start") {
      runFlag.store(true);
      return "{\"req\":\"start\",\"status\":\"ok\"}";
    }
    if (cmd == "stop") {
      runFlag.store(false);
      return "{\"req\":\"stop\",\"status\":\"ok\"}";
    }
    if (cmd == "quit") {
      g_quit = 1;
      return "{\"req\":\"quit\",\"status\":\"ok\"}";
    }
    if (cmd == "list_models") {
      std::string models;
      std::error_code ec;
      if (std::filesystem::exists(opt.modelsDir)) {
        for (const auto &e :
             std::filesystem::directory_iterator(opt.modelsDir, ec)) {
          if (ec) break;
          if (e.path().extension() != ".engine") continue;
          std::string base = e.path().stem().string();
          std::string namesFile = "";
          if (std::filesystem::exists(
                  (std::filesystem::path(opt.modelsDir) / (base + ".names")).string())) {
            namesFile = (std::filesystem::path(opt.modelsDir) / (base + ".names")).string();
          }
          if (!models.empty()) models += ",";
          models += "{\"name\":\"" + JsonEscape(base) + "\",\"path\":\"" +
                    JsonEscape(e.path().string()) + "\",\"names_file\":\"" +
                    JsonEscape(namesFile) + "\"}";
        }
      }
      std::string curModel;
      {
        std::lock_guard<std::mutex> lk(modelMtx);
        curModel = model->name;
      }
      return "{\"req\":\"list_models\",\"models\":[" + models +
             "],\"current\":\"" + JsonEscape(curModel) + "\"}";
    }
    if (cmd == "load_model") {
      std::string name = JsonField(line, "model");
      std::string path;
      if (name.find('/') != std::string::npos) {
        path = name;
      } else {
        path = (std::filesystem::path(opt.modelsDir) / (name + ".engine")).string();
      }
      std::shared_ptr<RuntimeModel> next;
      std::string loadErr;
      if (!BuildModel(path, opt.modelsDir, fallbackNames, next, loadErr)) {
        lastError = "load_model " + name + ": " + loadErr;
        return "{\"req\":\"load_model\",\"status\":\"error\",\"error\":\"" +
               JsonEscape(loadErr) + "\"}";
      }
      {
        std::lock_guard<std::mutex> lk(modelMtx);
        model = std::move(next);
      }
      lastError.clear();
      printf("switched model -> %s (names=%zu)\n", model->name.c_str(),
             model->names.size());
      return "{\"req\":\"load_model\",\"status\":\"ok\",\"model\":\"" +
             JsonEscape(model->name) + "\",\"class_count\":" +
             std::to_string(model->names.size()) + "}";
    }
    return "{\"req\":\"" + JsonEscape(cmd) +
           "\",\"status\":\"error\",\"error\":\"unknown cmd\"}";
  });

  const size_t previewBytes = static_cast<size_t>(opt.previewW) * opt.previewH * 3;
  const size_t shmBytes = sizeof(PreviewHeader) + previewBytes;
  if (!ipc.start(opt.sockPath, opt.shmName, shmBytes, err)) {
    fprintf(stderr, "error: ipc start: %s\n", err.c_str());
    return 1;
  }
  printf("service listening on %s, preview shm %s (%zux%zu)\n",
         opt.sockPath.c_str(), opt.shmName.c_str(), opt.previewW, opt.previewH);

  cv::Mat preview;
  uint64_t seq = 0;
  double sumGrab = 0, sumPre = 0, sumInfer = 0, sumPost = 0;
  int processed = 0;
  auto lastHeartbeat = Clock::now();
  auto loopStart = Clock::now();

  while (!g_quit) {
    if (opt.frames > 0 && processed >= opt.frames) break;
    if (!runFlag.load()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
      continue;
    }

    CameraFrame frame;
    auto t0 = Clock::now();
    if (isCamera) {
      if (!cam.grab(frame, 2000, err)) {
        fprintf(stderr, "grab error: %s\n", err.c_str());
        break;
      }
      bayerPtr = frame.data;
    }
    auto t1 = Clock::now();

    if (!pre.process(bayerPtr, tensorDevice, stream, err)) {
      fprintf(stderr, "error: %s\n", err.c_str());
      break;
    }
    auto t2 = Clock::now();

    std::shared_ptr<RuntimeModel> m;
    {
      std::lock_guard<std::mutex> lk(modelMtx);
      m = model;
    }
    if (!m->engine->inferFromDevice(tensorDevice, m->output.data(), err)) {
      fprintf(stderr, "error: %s\n", err.c_str());
      break;
    }
    auto t3 = Clock::now();

    auto dets = DecodeDetections(
        m->output.data(), static_cast<int>(m->output.size() / 6), conf.load(),
        opt.camWidth, opt.camHeight, opt.imgsz);
    auto t4 = Clock::now();

    // Preview: full-frame BGR resized to 720x480 on the GPU (3:2, aspect
    // preserved) -> shm. The viewer maps detections with the same scale.
    if (pre.downloadResizedBgr(preview, opt.previewW, opt.previewH, stream,
                               err)) {
      ipc.publishPreview(preview.data, opt.previewW, opt.previewH,
                         t4.time_since_epoch().count() / 1000000);
    } else {
      fprintf(stderr, "preview error: %s\n", err.c_str());
    }

    // Detection JSON (broadcast) + durable JSONL record.
    std::string msg = "{\"seq\":" + std::to_string(++seq) +
                      ",\"ts_ms\":" + std::to_string(
                          std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::system_clock::now().time_since_epoch()).count()) +
                      ",\"model\":\"" + JsonEscape(m->name) +
                      "\",\"frame\":{\"w\":" + std::to_string(opt.camWidth) +
                      ",\"h\":" + std::to_string(opt.camHeight) +
                      "},\"detections\":[";
    uint64_t frameNg = 0;
    for (size_t i = 0; i < dets.size(); ++i) {
      if (i) msg += ",";
      const auto &d = dets[i];
      std::string cls = d.cls < static_cast<int>(m->names.size())
                            ? m->names[d.cls]
                            : "cls" + std::to_string(d.cls);
      bool ng = IsNgClass(cls);
      if (ng) ++frameNg;
      msg += "{\"id\":" + std::to_string(i) + ",\"cls\":\"" + JsonEscape(cls) +
             "\",\"conf\":" + std::to_string(d.conf) + ",\"ng\":" +
             (ng ? "true" : "false") + ",\"xyxy\":[" +
             std::to_string(d.x1) + "," + std::to_string(d.y1) + "," +
             std::to_string(d.x2) + "," + std::to_string(d.y2) + "]}";
    }
    msg += "]}";
    ipc.broadcast(msg);
    if (frameNg) ngTotal.fetch_add(frameNg);

    std::string rec = "{\"ts\":\"" + NowIso() + "\",\"seq\":" +
                      std::to_string(seq) + ",\"model\":\"" + JsonEscape(m->name) +
                      "\",\"fps\":" + std::to_string(fps.load()) +
                      ",\"conf\":" + std::to_string(conf.load()) + ",\"ng\":" +
                      (frameNg ? "true" : "false") + ",\"dets\":" +
                      std::to_string(dets.size()) + ",\"detections\":[";
    for (size_t i = 0; i < dets.size(); ++i) {
      if (i) rec += ",";
      const auto &d = dets[i];
      std::string cls = d.cls < static_cast<int>(m->names.size())
                            ? m->names[d.cls]
                            : "cls" + std::to_string(d.cls);
      bool ng = IsNgClass(cls);
      rec += "{\"cls\":\"" + JsonEscape(cls) + "\",\"conf\":" +
             std::to_string(d.conf) + ",\"ng\":" + (ng ? "true" : "false") +
             ",\"xyxy\":[" + std::to_string(d.x1) + "," +
             std::to_string(d.y1) + "," + std::to_string(d.x2) + "," +
             std::to_string(d.y2) + "]}";
    }
    rec += "]}";
    logger.write(rec);

    if (processed > 0) {  // exclude first (warmup) frame
      sumGrab += Ms(t0, t1);
      sumPre += Ms(t1, t2);
      sumInfer += Ms(t2, t3);
      sumPost += Ms(t3, t4);
    }
    ++processed;
    frameCount.store(processed);
    double elapsed = Ms(loopStart, Clock::now());
    fps.store(elapsed > 0 ? processed * 1000.0 / elapsed : 0.0);

    if (Ms(lastHeartbeat, Clock::now()) >= 1000.0) {
      lastHeartbeat = Clock::now();
      char buf[512];
      snprintf(buf, sizeof(buf),
               "{\"status\":\"running\",\"fps\":%.1f,\"frame_count\":%llu,"
               "\"ng_total\":%llu,\"model\":\"%s\",\"error\":null}",
               fps.load(), static_cast<unsigned long long>(frameCount.load()),
               static_cast<unsigned long long>(ngTotal.load()),
               JsonEscape(m->name).c_str());
      ipc.broadcast(buf);
      printf("status: fps=%.1f frames=%d model=%s ng=%llu avg_grab=%.2f "
             "gpu_pre=%.2f infer=%.2f post=%.2f\n",
             fps.load(), processed, m->name.c_str(),
             static_cast<unsigned long long>(ngTotal.load()),
             processed > 1 ? sumGrab / (processed - 1) : 0,
             processed > 1 ? sumPre / (processed - 1) : 0,
             processed > 1 ? sumInfer / (processed - 1) : 0,
             processed > 1 ? sumPost / (processed - 1) : 0);
    }
  }

  cam.close();
  ipc.stop();
  cudaFree(tensorDevice);
  printf("service stopped after %d frames\n", processed);
  return 0;
}
