#pragma once

#include <opencv2/core.hpp>
#include <vector>

// Mirrors ultralytics.utils.ops.letterbox(new_shape=640, auto=True, stride=32).
struct LetterboxParams {
  float ratio = 1.0f;  // scale applied to the original image
  int dw = 0;          // total horizontal padding
  int dh = 0;          // total vertical padding
  int newW = 0;        // resized width (unpadded)
  int newH = 0;        // resized height (unpadded)
};

struct PreprocessResult {
  std::vector<float> input;  // NCHW float32, RGB, 0..1
  LetterboxParams lb;
  cv::Mat letterboxed;       // BGR canvas after letterbox (debug)
};

// BGR source -> letterboxed RGB NCHW float tensor for a square target size.
PreprocessResult PreprocessImage(const cv::Mat &bgr, int target = 640);
