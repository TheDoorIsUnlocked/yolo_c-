#pragma once

#include "preprocess.h"

#include <vector>

struct Detection {
  int cls = 0;
  float conf = 0.0f;
  float x1 = 0.0f, y1 = 0.0f, x2 = 0.0f, y2 = 0.0f;
};

// Decodes the end-to-end YOLO26 output [1, 300, 6] (xyxy, conf, cls in
// letterboxed input space), filters by confidence and maps boxes back to the
// original image coordinate system, replicating ultralytics ops.scale_boxes
// (gain-based padding with Python round semantics).
std::vector<Detection> DecodeDetections(const float *output, int maxDet,
                                        float confThres, int origW, int origH,
                                        int target);
