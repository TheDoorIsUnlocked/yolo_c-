#pragma once

#include <opencv2/core/cuda.hpp>
#include <cuda_runtime_api.h>

#include <string>
#include <vector>

#include "preprocess.h"  // LetterboxParams

// GPU pipeline for the live camera path:
//   BayerRG8 (HxW, 8-bit) -> BGR -> letterbox resize -> border 114
//   -> RGB -> float32/255 -> NCHW contiguous device tensor.
// All steps run on the caller-provided CUDA stream; per-stage timings are
// recorded with CPU clocks (wall time between async launches).
class GpuPreprocessor {
 public:
  bool init(int inputW, int inputH, int target, std::string &err);

  // bayerHost: inputW*inputH bytes; tensorDevice: contiguous NCHW float32
  // (3*target*target floats) in device memory.
  bool process(const uint8_t *bayerHost, float *tensorDevice,
               cv::cuda::Stream &stream, std::string &err);

  // Downloads the letterboxed BGR canvas (target x target) to host memory
  // for preview/drawing.
  bool downloadBgr(cv::Mat &dst, cv::cuda::Stream &stream, std::string &err);

  // Downloads the full-frame BGR image resized to (outW x outH) on the GPU,
  // preserving aspect ratio (used for the live preview).
  bool downloadResizedBgr(cv::Mat &dst, int outW, int outH,
                          cv::cuda::Stream &stream, std::string &err);

  const LetterboxParams &letterbox() const { return lb_; }

  double msUpload = 0, msBayer = 0, msResize = 0, msBorder = 0, msColor = 0,
         msFloat = 0, msSplit = 0, msGather = 0;

 private:
  int w_ = 0, h_ = 0, target_ = 0;
  LetterboxParams lb_;
  cv::cuda::GpuMat bayer_, bgr_, resized_, padded_, rgb_, rgb32_, preview_;
  std::vector<cv::cuda::GpuMat> planes_;
  size_t tensorBytes_ = 0;
};
