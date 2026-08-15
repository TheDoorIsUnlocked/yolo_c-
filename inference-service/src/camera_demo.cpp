#include "capture/mvs_camera.h"
#include "postprocess.h"
#include "preprocess/gpu_preprocess.h"
#include "trt_engine.h"

#include <cuda_runtime_api.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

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
  std::string source;      // camera:<ip> or bayer:<raw file>
  std::string engine = "models/yolo26n_fp16.engine";
  std::string names = "";
  float conf = 0.25f;
  int imgsz = 640;
  int frames = 30;
  int camWidth = 3072;
  int camHeight = 2048;
  std::string previewDir = "";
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
    else if (a == "--preview-dir") opt.previewDir = next("--preview-dir");
    else if (a == "--help") {
      printf("usage: camera_demo --source camera:<ip>|bayer:<file.raw> "
             "--engine <e.engine> [--names n.txt] [--conf 0.25] "
             "[--frames 30] [--cam-width 3072] [--cam-height 2048]\n");
      return false;
    } else {
      err = "unknown argument: " + a;
      return false;
    }
  }
  if (opt.source.empty()) {
    err = "--source is required";
    return false;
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

void DrawOnLetterboxed(cv::Mat &img, const std::vector<Detection> &dets,
                       const std::vector<std::string> &names,
                       const LetterboxParams &lb) {
  const float ratio = lb.ratio;
  const int left = lb.dw / 2;
  const int top = lb.dh / 2;
  for (const auto &d : dets) {
    cv::Point p1(static_cast<int>(d.x1 * ratio + left),
                 static_cast<int>(d.y1 * ratio + top));
    cv::Point p2(static_cast<int>(d.x2 * ratio + left),
                 static_cast<int>(d.y2 * ratio + top));
    cv::rectangle(img, p1, p2, cv::Scalar(0, 0, 255), 3);
    std::string label = d.cls < static_cast<int>(names.size())
                            ? names[d.cls]
                            : "cls" + std::to_string(d.cls);
    label += " " + std::to_string(d.conf).substr(0, 4);
    cv::putText(img, label, cv::Point(p1.x, p1.y - 6), cv::FONT_HERSHEY_SIMPLEX,
                0.8, cv::Scalar(0, 0, 255), 2);
  }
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

  // ---- source setup ----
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
      fprintf(stderr, "error: bayer file too small (%lld < %zu)\n",
              static_cast<long long>(f.gcount()), expect);
      return 1;
    }
    bayerPtr = bayerBuf.data();
    printf("bayer source: %s (%dx%d, %zu bytes)\n", path.c_str(),
           opt.camWidth, opt.camHeight, expect);
  } else {
    fprintf(stderr, "error: --source must start with camera: or bayer:\n");
    return 2;
  }

  if (!opt.previewDir.empty()) {
    std::string cmd = "mkdir -p " + opt.previewDir;
    if (system(cmd.c_str()) != 0) fprintf(stderr, "warning: mkdir failed\n");
  }

  // ---- capture + GPU preprocess + TRT loop ----
  double sumGrab = 0, sumPre = 0, sumInfer = 0, sumPost = 0, sumFrame = 0;
  int processed = 0, timedFrames = 0;
  for (int i = 0; i < opt.frames; ++i) {
    CameraFrame frame;
    auto t0 = Clock::now();
    if (isCamera) {
      if (!cam.grab(frame, 2000, err)) {
        fprintf(stderr, "grab error: %s\n", err.c_str());
        break;
      }
      bayerPtr = frame.data;
      if (i == 0) {
        printf("camera frame: %dx%d payload=%zu\n", frame.width, frame.height,
               frame.size);
      }
    } else {
      // Simulated camera: same raw frame each iteration.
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
                                 opt.conf, opt.camWidth, opt.camHeight, opt.imgsz);
    auto t4 = Clock::now();

    if (!opt.previewDir.empty() && i == 0) {
      cv::Mat preview;
      if (pre.downloadBgr(preview, stream, err)) {
        DrawOnLetterboxed(preview, dets, names, pre.letterbox());
        cv::imwrite(opt.previewDir + "/preview_000.png", preview);
        printf("saved preview: %s/preview_000.png\n", opt.previewDir.c_str());
      }
    }

    if (i > 0) {  // exclude first (warmup) frame from averages
      sumGrab += Ms(t0, t1);
      sumPre += Ms(t1, t2);
      sumInfer += Ms(t2, t3);
      sumPost += Ms(t3, t4);
      sumFrame += Ms(t0, t4);
      ++timedFrames;
    }
    ++processed;

    if (i == 0 || i == opt.frames - 1 || (i % 10) == 9) {
      printf("frame=%d grab=%.2fms gpu_pre=%.2fms infer=%.2fms post=%.2fms "
             "total=%.2fms dets=%zu\n",
             i, Ms(t0, t1), Ms(t1, t2), Ms(t2, t3), Ms(t3, t4),
             Ms(t0, t4), dets.size());
      if (i == 0) {
        printf("  detections:");
        for (const auto &d : dets) {
          printf(" [%.1f,%.1f,%.1f,%.1f %.3f c%d]", d.x1, d.y1, d.x2, d.y2,
                 d.conf, d.cls);
        }
        printf("\n");
      }
    }
  }

  if (timedFrames > 0) {
    printf("summary: frames=%d avg_grab=%.2fms avg_gpu_pre=%.2fms "
           "(upload=%.2f bayer=%.2f resize=%.2f border=%.2f color=%.2f "
           "float=%.2f split=%.2f gather=%.2f) avg_infer=%.2fms "
           "avg_post=%.2fms avg_total=%.2fms (%.1f FPS)\n",
           processed, sumGrab / timedFrames, sumPre / timedFrames,
           pre.msUpload, pre.msBayer, pre.msResize, pre.msBorder, pre.msColor,
           pre.msFloat, pre.msSplit, pre.msGather,
           sumInfer / timedFrames, sumPost / timedFrames, sumFrame / timedFrames,
           1000.0 / (sumFrame / timedFrames));
  }

  cam.close();
  cudaFree(tensorDevice);
  return 0;
}
