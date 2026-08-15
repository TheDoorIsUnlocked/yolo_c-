#include "capture/mvs_camera.h"
#include "ipc/ipc_server.h"
#include "postprocess.h"
#include "preprocess/gpu_preprocess.h"
#include "trt_engine.h"

#include <cuda_runtime_api.h>
#include <opencv2/imgproc.hpp>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::high_resolution_clock;

double Ms(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

struct Options {
  std::string source = "bayer:testdata/355_bayer.raw";
  std::string engine = "models/3631_fp16.engine";
  std::string names = "models/3631.names";
  float conf = 0.25f;
  int imgsz = 640;
  int frames = 0;  // 0 = run until Ctrl+C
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
    else if (a == "--help") {
      printf("usage: service_main --source camera:<ip>|bayer:<raw> "
             "[--engine e] [--names n] [--conf 0.25] [--frames N]\n");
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

}  // namespace

int main(int argc, char **argv) {
  Options opt;
  std::string err;
  if (!ParseArgs(argc, argv, opt, err)) {
    if (!err.empty()) fprintf(stderr, "error: %s\n", err.c_str());
    return 2;
  }

  std::vector<std::string> names;
  if (!opt.names.empty() && !LoadNames(opt.names, names)) {
    fprintf(stderr, "warning: cannot read names file %s\n", opt.names.c_str());
  }

  TrtEngine trt;
  if (!trt.load(opt.engine, err)) {
    fprintf(stderr, "error: %s\n", err.c_str());
    return 1;
  }
  std::vector<float> output(static_cast<size_t>(trt.outputVolume()));

  GpuPreprocessor pre;
  if (!pre.init(opt.camWidth, opt.camHeight, opt.imgsz, err)) {
    fprintf(stderr, "error: %s\n", err.c_str());
    return 1;
  }
  cv::cuda::Stream stream;
  float *tensorDevice = nullptr;
  const size_t tensorBytes = static_cast<size_t>(3) * opt.imgsz * opt.imgsz * sizeof(float);
  if (cudaMalloc(reinterpret_cast<void **>(&tensorDevice), tensorBytes) != cudaSuccess) {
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

  // IPC.
  IpcServer ipc;
  std::atomic<float> conf(opt.conf);
  std::atomic<bool> runFlag(true);
  std::atomic<uint64_t> frameCount(0);
  std::atomic<double> fps(0.0);
  std::string lastError = "";
  ipc.setCommandHandler([&](const std::string &line) -> std::string {
    std::string cmd = JsonField(line, "cmd");
    if (cmd == "status") {
      char buf[256];
      snprintf(buf, sizeof(buf),
               "{\"status\":\"%s\",\"fps\":%.1f,\"frame_count\":%llu,"
               "\"error\":%s}",
               runFlag.load() ? "running" : "stopped", fps.load(),
               static_cast<unsigned long long>(frameCount.load()),
               lastError.empty() ? "null" : ("\"" + lastError + "\"").c_str());
      return buf;
    }
    if (cmd == "set_params") {
      std::string c = JsonField(line, "conf");
      if (!c.empty()) conf.store(std::stof(c));
      return "{\"status\":\"ok\"}";
    }
    if (cmd == "start") {
      runFlag.store(true);
      return "{\"status\":\"ok\"}";
    }
    if (cmd == "stop") {
      runFlag.store(false);
      return "{\"status\":\"ok\"}";
    }
    return "{\"status\":\"error\",\"error\":\"unknown cmd\"}";
  });

  const size_t previewBytes = static_cast<size_t>(opt.previewW) * opt.previewH * 3;
  const size_t shmBytes = sizeof(PreviewHeader) + previewBytes;
  if (!ipc.start(opt.sockPath, opt.shmName, shmBytes, err)) {
    fprintf(stderr, "error: ipc start: %s\n", err.c_str());
    return 1;
  }
  printf("service listening on %s, preview shm %s (%zux%zu)\n",
         opt.sockPath.c_str(), opt.shmName.c_str(), opt.previewW, opt.previewH);

  cv::Mat preview(opt.previewH, opt.previewW, CV_8UC3);
  uint64_t seq = 0;
  double sumGrab = 0, sumPre = 0, sumInfer = 0, sumPost = 0;
  int processed = 0;
  auto lastHeartbeat = Clock::now();
  auto loopStart = Clock::now();

  while (runFlag.load()) {
    if (opt.frames > 0 && processed >= opt.frames) break;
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

    if (!trt.inferFromDevice(tensorDevice, output.data(), err)) {
      fprintf(stderr, "error: %s\n", err.c_str());
      break;
    }
    auto t3 = Clock::now();

    auto dets = DecodeDetections(output.data(),
                                 static_cast<int>(trt.outputVolume() / 6),
                                 conf.load(), opt.camWidth, opt.camHeight,
                                 opt.imgsz);
    auto t4 = Clock::now();

    // Preview: letterboxed 640x640 canvas -> 720x480 -> shm.
    cv::Mat lbBgr;
    if (pre.downloadBgr(lbBgr, stream, err)) {
      cv::resize(lbBgr, preview, preview.size(), 0, 0, cv::INTER_LINEAR);
      ipc.publishPreview(preview.data, opt.previewW, opt.previewH, t4.time_since_epoch().count() / 1000000);
    }

    // Detection JSON.
    std::string msg = "{\"seq\":" + std::to_string(++seq) +
                      ",\"ts_ms\":" + std::to_string(
                          std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::system_clock::now().time_since_epoch()).count()) +
                      ",\"frame\":{\"w\":" + std::to_string(opt.camWidth) +
                      ",\"h\":" + std::to_string(opt.camHeight) +
                      "},\"detections\":[";
    for (size_t i = 0; i < dets.size(); ++i) {
      if (i) msg += ",";
      const auto &d = dets[i];
      std::string cls = d.cls < static_cast<int>(names.size())
                            ? names[d.cls]
                            : "cls" + std::to_string(d.cls);
      msg += "{\"id\":" + std::to_string(i) + ",\"cls\":\"" + cls +
             "\",\"conf\":" + std::to_string(d.conf) +
             ",\"xyxy\":[" + std::to_string(d.x1) + "," +
             std::to_string(d.y1) + "," + std::to_string(d.x2) + "," +
             std::to_string(d.y2) + "]}";
    }
    msg += "]}";
    ipc.broadcast(msg);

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
      char buf[256];
      snprintf(buf, sizeof(buf),
               "{\"status\":\"running\",\"fps\":%.1f,\"frame_count\":%llu,"
               "\"error\":null}",
               fps.load(), static_cast<unsigned long long>(frameCount.load()));
      ipc.broadcast(buf);
      printf("status: fps=%.1f frames=%d avg_grab=%.2f gpu_pre=%.2f infer=%.2f "
             "post=%.2f\n",
             fps.load(), processed,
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
