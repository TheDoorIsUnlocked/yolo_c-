#include "postprocess.h"
#include "preprocess.h"
#include "trt_engine.h"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <chrono>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

namespace {

struct Options {
  std::string engine = "models/yolo26n_fp16.engine";
  std::string names = "";
  float conf = 0.25f;
  int imgsz = 640;
  std::string outDir = "out";
  std::string dumpInput = "";  // write first image's preprocessed tensor (raw float32)
  std::string dumpLb = "";     // write first image's letterboxed BGR canvas as PNG
  int iters = 1;               // repeat each image; timings exclude first (warmup) run
  bool saveImages = true;
  std::vector<std::string> images;
  std::string video = "";          // video inference mode
  std::string outVideo = "out.avi";
};

using Clock = std::chrono::high_resolution_clock;

double Ms(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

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
    if (a == "--engine") opt.engine = next("--engine");
    else if (a == "--names") opt.names = next("--names");
    else if (a == "--conf") opt.conf = std::stof(next("--conf"));
    else if (a == "--imgsz") opt.imgsz = std::stoi(next("--imgsz"));
    else if (a == "--outdir") opt.outDir = next("--outdir");
    else if (a == "--dump-input") opt.dumpInput = next("--dump-input");
    else if (a == "--dump-lb") opt.dumpLb = next("--dump-lb");
    else if (a == "--iters") opt.iters = std::max(1, std::stoi(next("--iters")));
    else if (a == "--no-save") opt.saveImages = false;
    else if (a == "--video") opt.video = next("--video");
    else if (a == "--out-video") opt.outVideo = next("--out-video");
    else if (a == "--help") {
      printf("usage: inference_demo --engine <e.engine> --names <names.txt> "
             "[--conf 0.25] [--imgsz 640] [--outdir out] <image1> [image2 ...]\n");
      return false;
    }
    else opt.images.push_back(a);
  }
  if (opt.images.empty() && opt.video.empty()) {
    err = "no input images given";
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

void DrawDetections(cv::Mat &img, const std::vector<Detection> &dets,
                    const std::vector<std::string> &names) {
  for (const auto &d : dets) {
    cv::rectangle(img, cv::Point(static_cast<int>(d.x1), static_cast<int>(d.y1)),
                  cv::Point(static_cast<int>(d.x2), static_cast<int>(d.y2)),
                  cv::Scalar(0, 0, 255), 3);
    std::string label;
    if (d.cls >= 0 && d.cls < static_cast<int>(names.size())) {
      label = names[d.cls];
    } else {
      label = "cls" + std::to_string(d.cls);
    }
    label += " " + std::to_string(d.conf).substr(0, 4);
    cv::putText(img, label, cv::Point(static_cast<int>(d.x1), static_cast<int>(d.y1) - 6),
                cv::FONT_HERSHEY_SIMPLEX, 0.9, cv::Scalar(0, 0, 255), 2);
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
  auto t0 = Clock::now();
  if (!trt.load(opt.engine, err)) {
    fprintf(stderr, "error: %s\n", err.c_str());
    return 1;
  }
  printf("engine loaded in %.1f ms: input=%s output=%s\n",
         Ms(t0, Clock::now()), trt.inputBinding()->name.c_str(),
         trt.outputBinding()->name.c_str());

  std::vector<float> output(static_cast<size_t>(trt.outputVolume()));
  if (opt.saveImages && !opt.outDir.empty()) {
    std::string cmd = "mkdir -p " + opt.outDir;
    if (system(cmd.c_str()) != 0) fprintf(stderr, "warning: mkdir failed\n");
  }

  double sumPre = 0, sumInfer = 0, sumPost = 0;
  int timedRuns = 0;

  if (!opt.video.empty()) {
    // ---- video mode: frame-by-frame inference, annotated output ----
    cv::VideoCapture cap(opt.video);
    if (!cap.isOpened()) {
      fprintf(stderr, "error: cannot open video %s\n", opt.video.c_str());
      return 1;
    }
    const double fps = cap.get(cv::CAP_PROP_FPS);
    const int vw = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    const int vh = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
    cv::VideoWriter writer(opt.outVideo, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'),
                           fps > 0 ? fps : 30.0, cv::Size(vw, vh));
    if (!writer.isOpened()) {
      fprintf(stderr, "error: cannot write video %s\n", opt.outVideo.c_str());
      return 1;
    }

    int frames = 0, detsTotal = 0;
    double tAcc = 0;
    for (;;) {
      cv::Mat bgr;
      cap >> bgr;
      if (bgr.empty()) break;
      auto t1 = Clock::now();
      PreprocessResult pre = PreprocessImage(bgr, opt.imgsz);
      auto t2 = Clock::now();
      if (!trt.infer(pre.input.data(), output.data(), err)) {
        fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
      }
      auto t3 = Clock::now();
      auto dets = DecodeDetections(output.data(), static_cast<int>(trt.outputVolume() / 6),
                                   opt.conf, bgr.cols, bgr.rows, opt.imgsz);
      auto t4 = Clock::now();
      DrawDetections(bgr, dets, names);
      writer.write(bgr);
      detsTotal += static_cast<int>(dets.size());
      tAcc += Ms(t1, t4);
      ++frames;
    }
    writer.release();
    printf("video: frames=%d total_detections=%d avg_frame=%.2fms (%.1f FPS) -> %s\n",
           frames, detsTotal, tAcc / std::max(1, frames),
           frames ? 1000.0 / (tAcc / frames) : 0.0, opt.outVideo.c_str());
    return 0;
  }

  for (const auto &imgPath : opt.images) {
    cv::Mat bgr = cv::imread(imgPath, cv::IMREAD_COLOR);
    if (bgr.empty()) {
      fprintf(stderr, "error: cannot read image %s\n", imgPath.c_str());
      continue;
    }

    for (int it = 0; it < opt.iters; ++it) {
      auto t1 = Clock::now();
      PreprocessResult pre = PreprocessImage(bgr, opt.imgsz);
      auto t2 = Clock::now();

      if (it == 0 && !opt.dumpInput.empty()) {
        std::ofstream of(opt.dumpInput, std::ios::binary);
        of.write(reinterpret_cast<const char *>(pre.input.data()),
                 static_cast<std::streamsize>(pre.input.size() * sizeof(float)));
        printf("dumped input tensor to %s (ratio=%.6f dw=%d dh=%d new=%dx%d)\n",
               opt.dumpInput.c_str(), pre.lb.ratio, pre.lb.dw, pre.lb.dh,
               pre.lb.newW, pre.lb.newH);
      }
      if (it == 0 && !opt.dumpLb.empty()) {
        std::ofstream of(opt.dumpLb, std::ios::binary);
        of.write(reinterpret_cast<const char *>(pre.letterboxed.data),
                 static_cast<std::streamsize>(pre.letterboxed.total() * pre.letterboxed.elemSize()));
        printf("dumped letterboxed BGR bytes to %s (%zu bytes)\n", opt.dumpLb.c_str(),
               pre.letterboxed.total() * pre.letterboxed.elemSize());
      }

      if (!trt.infer(pre.input.data(), output.data(), err)) {
        fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
      }
      auto t3 = Clock::now();

      auto dets = DecodeDetections(output.data(), static_cast<int>(trt.outputVolume() / 6),
                                   opt.conf, bgr.cols, bgr.rows, opt.imgsz);
      auto t4 = Clock::now();

      if (it > 0) {  // exclude first (warmup) run from averages
        sumPre += Ms(t1, t2);
        sumInfer += Ms(t2, t3);
        sumPost += Ms(t3, t4);
        ++timedRuns;
      }

      printf("{\"image\": \"%s\", \"pre_ms\": %.2f, \"infer_ms\": %.2f, "
             "\"post_ms\": %.2f, \"detections\": [",
             imgPath.c_str(), Ms(t1, t2), Ms(t2, t3), Ms(t3, t4));
      for (size_t i = 0; i < dets.size(); ++i) {
        const auto &d = dets[i];
        if (i) printf(", ");
        printf("[%.2f, %.2f, %.2f, %.2f, %.6f, %d]", d.x1, d.y1, d.x2, d.y2, d.conf, d.cls);
      }
      printf("]}\n");
    }

    if (opt.saveImages) {
      auto t1 = Clock::now();
      PreprocessResult pre = PreprocessImage(bgr, opt.imgsz);
      trt.infer(pre.input.data(), output.data(), err);
      auto dets = DecodeDetections(output.data(), static_cast<int>(trt.outputVolume() / 6),
                                   opt.conf, bgr.cols, bgr.rows, opt.imgsz);
      DrawDetections(bgr, dets, names);
      std::string outName = opt.outDir + "/" + imgPath.substr(imgPath.find_last_of('/') + 1);
      if (!cv::imwrite(outName, bgr)) {
        fprintf(stderr, "error: cannot write %s\n", outName.c_str());
      }
    }
  }

  if (timedRuns > 0) {
    printf("summary: timed_runs=%d avg_pre=%.2fms avg_infer=%.2fms avg_post=%.2fms "
           "avg_total=%.2fms\n",
           timedRuns, sumPre / timedRuns, sumInfer / timedRuns, sumPost / timedRuns,
           (sumPre + sumInfer + sumPost) / timedRuns);
  }
  return 0;
}
