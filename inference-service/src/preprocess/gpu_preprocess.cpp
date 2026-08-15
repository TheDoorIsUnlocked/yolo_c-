#include "gpu_preprocess.h"

#include <opencv2/cudaimgproc.hpp>
#include <opencv2/cudaarithm.hpp>
#include <opencv2/cudawarping.hpp>
#include <opencv2/core/cuda_stream_accessor.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cfenv>
#include <chrono>
#include <cmath>

namespace {

// MV-CU060-10GC declares PixelFormat "BayerRG8" over GigE Vision, but the
// delivered byte stream is Bayer BG in OpenCV's phase convention. Verified on
// the live camera (2026-08-15): MVS SDK's own BayerRG8->RGB conversion matches
// cv::COLOR_BayerBG2BGR with MAE 0.63, while cv::COLOR_BayerRG2BGR differs
// (R/B swapped, MAE 3.58). testdata/355_bayer.raw follows the same BG layout.
const int kBayerCvtCode = cv::COLOR_BayerBG2BGR;
const int kBayerCvtCodeEA = cv::COLOR_BayerBG2BGR_EA;

double Ms() {
  using namespace std::chrono;
  return duration_cast<duration<double, std::milli>>(
             steady_clock::now().time_since_epoch())
      .count();
}

int RoundHalfEven(double x) {
  return static_cast<int>(std::nearbyint(x));
}

}  // namespace

bool GpuPreprocessor::init(int inputW, int inputH, int target, std::string &err) {
  w_ = inputW;
  h_ = inputH;
  target_ = target;

  const double r = std::min(static_cast<double>(target) / h_,
                            static_cast<double>(target) / w_);
  lb_.ratio = static_cast<float>(r);
  lb_.newW = RoundHalfEven(w_ * r);
  lb_.newH = RoundHalfEven(h_ * r);
  lb_.dw = target - lb_.newW;
  lb_.dh = target - lb_.newH;

  if (lb_.newW <= 0 || lb_.newH <= 0) {
    err = "invalid letterbox geometry";
    return false;
  }
  tensorBytes_ = static_cast<size_t>(3) * target * target * sizeof(float);
  planes_.resize(3);
  return true;
}

bool GpuPreprocessor::process(const uint8_t *bayerHost, float *tensorDevice,
                              cv::cuda::Stream &stream, std::string &err) {
  const int top = lb_.dh / 2;
  const int bottom = lb_.dh - top;
  const int left = lb_.dw / 2;
  const int right = lb_.dw - left;

  double t0 = Ms();
  cv::Mat hostBayer(h_, w_, CV_8UC1, const_cast<uint8_t *>(bayerHost));
  bayer_.upload(hostBayer, stream);
  msUpload = Ms() - t0;

  t0 = Ms();
  bool ok = false;
  try {
    cv::cuda::cvtColor(bayer_, bgr_, kBayerCvtCode, 3, stream);
    ok = true;
  } catch (const cv::Exception &) {
    try {
      cv::cuda::cvtColor(bayer_, bgr_, kBayerCvtCodeEA, 3, stream);
      ok = true;
    } catch (const cv::Exception &e) {
      err = std::string("cuda cvtColor BayerBG2BGR failed: ") + e.what();
      return false;
    }
  }
  msBayer = Ms() - t0;

  t0 = Ms();
  cv::cuda::resize(bgr_, resized_, cv::Size(lb_.newW, lb_.newH), 0, 0,
                   cv::INTER_LINEAR, stream);
  msResize = Ms() - t0;

  t0 = Ms();
  cv::cuda::copyMakeBorder(resized_, padded_, top, bottom, left, right,
                           cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114), stream);
  msBorder = Ms() - t0;

  t0 = Ms();
  cv::cuda::cvtColor(padded_, rgb_, cv::COLOR_BGR2RGB, 3, stream);
  msColor = Ms() - t0;

  t0 = Ms();
  rgb32_.create(target_, target_, CV_32FC3);
  rgb_.convertTo(rgb32_, CV_32FC3, 1.0 / 255.0, 0.0, stream);
  msFloat = Ms() - t0;

  t0 = Ms();
  cv::cuda::split(rgb32_, planes_, stream);
  msSplit = Ms() - t0;

  t0 = Ms();
  const size_t planePitch = static_cast<size_t>(target_) * sizeof(float);
  for (int c = 0; c < 3; ++c) {
    cudaError_t ce = cudaMemcpy2DAsync(
        tensorDevice + static_cast<size_t>(c) * target_ * target_,
        planePitch, planes_[c].ptr<float>(), planes_[c].step,
        planePitch, target_, cudaMemcpyDeviceToDevice,
        cv::cuda::StreamAccessor::getStream(stream));
    if (ce != cudaSuccess) {
      err = std::string("cudaMemcpy2DAsync: ") + cudaGetErrorString(ce);
      return false;
    }
  }
  msGather = Ms() - t0;

  cudaError_t ce = cudaStreamSynchronize(cv::cuda::StreamAccessor::getStream(stream));
  if (ce != cudaSuccess) {
    err = std::string("cudaStreamSynchronize: ") + cudaGetErrorString(ce);
    return false;
  }
  return true;
}

bool GpuPreprocessor::downloadBgr(cv::Mat &dst, cv::cuda::Stream &stream,
                                  std::string &err) {
  dst.create(target_, target_, CV_8UC3);
  padded_.download(dst, stream);
  cudaError_t ce = cudaStreamSynchronize(cv::cuda::StreamAccessor::getStream(stream));
  if (ce != cudaSuccess) {
    err = std::string("cudaStreamSynchronize: ") + cudaGetErrorString(ce);
    return false;
  }
  return true;
}

bool GpuPreprocessor::downloadResizedBgr(cv::Mat &dst, int outW, int outH,
                                         cv::cuda::Stream &stream,
                                         std::string &err) {
  cv::cuda::resize(bgr_, preview_, cv::Size(outW, outH), 0, 0,
                   cv::INTER_LINEAR, stream);
  dst.create(outH, outW, CV_8UC3);
  preview_.download(dst, stream);
  cudaError_t ce =
      cudaStreamSynchronize(cv::cuda::StreamAccessor::getStream(stream));
  if (ce != cudaSuccess) {
    err = std::string("cudaStreamSynchronize: ") + cudaGetErrorString(ce);
    return false;
  }
  return true;
}
