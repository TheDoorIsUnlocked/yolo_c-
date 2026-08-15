#include "preprocess.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>

namespace {

LetterboxParams ComputeLetterbox(int srcW, int srcH, int target) {
  LetterboxParams p;
  double r = std::min(static_cast<double>(target) / srcH,
                      static_cast<double>(target) / srcW);
  p.ratio = static_cast<float>(r);
  p.newW = static_cast<int>(std::round(srcW * r));
  p.newH = static_cast<int>(std::round(srcH * r));
  p.dw = target - p.newW;
  p.dh = target - p.newH;
  return p;
}

}  // namespace

PreprocessResult PreprocessImage(const cv::Mat &bgr, int target) {
  PreprocessResult res;
  res.lb = ComputeLetterbox(bgr.cols, bgr.rows, target);

  const int padLeft = res.lb.dw / 2;
  const int padTop = res.lb.dh / 2;

  cv::Mat resized;
  cv::resize(bgr, resized, cv::Size(res.lb.newW, res.lb.newH), 0, 0,
             cv::INTER_LINEAR);

  cv::Mat canvas(target, target, CV_8UC3, cv::Scalar(114, 114, 114));
  if (padTop >= 0 && padLeft >= 0 &&
      padTop + res.lb.newH <= target && padLeft + res.lb.newW <= target) {
    resized.copyTo(canvas(cv::Rect(padLeft, padTop, res.lb.newW, res.lb.newH)));
  }
  res.letterboxed = canvas.clone();

  cv::Mat rgb;
  cv::cvtColor(canvas, rgb, cv::COLOR_BGR2RGB);

  res.input.resize(static_cast<size_t>(3) * target * target);
  const float inv = 1.0f / 255.0f;
  for (int y = 0; y < target; ++y) {
    const uint8_t *row = rgb.ptr<uint8_t>(y);
    for (int x = 0; x < target; ++x) {
      const int p = x * 3;
      res.input[y * target + x] = row[p] * inv;                    // R
      res.input[target * target + y * target + x] = row[p + 1] * inv;  // G
      res.input[2 * target * target + y * target + x] = row[p + 2] * inv;  // B
    }
  }
  return res;
}
