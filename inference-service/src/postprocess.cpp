#include "postprocess.h"

#include <algorithm>
#include <cmath>
#include <cfenv>

std::vector<Detection> DecodeDetections(const float *output, int maxDet,
                                        float confThres, int origW, int origH,
                                        int target) {
  std::vector<Detection> dets;
  dets.reserve(64);
  // Mirrors ultralytics.utils.ops.scale_boxes:
  //   gain = min(target/oh, target/ow)
  //   pad  = round((target - orig*gain)/2 - 0.1)   (Python round: half-to-even)
  const double gain = std::min(static_cast<double>(target) / origH,
                               static_cast<double>(target) / origW);
  std::fesetround(FE_TONEAREST);
  const double padX = std::nearbyint((target - origW * gain) / 2.0 - 0.1);
  const double padY = std::nearbyint((target - origH * gain) / 2.0 - 0.1);

  for (int i = 0; i < maxDet; ++i) {
    const float *row = output + i * 6;
    const float conf = row[4];
    if (conf <= confThres) continue;

    Detection d;
    d.cls = static_cast<int>(std::lround(row[5]));
    d.conf = conf;
    d.x1 = static_cast<float>((row[0] - padX) / gain);
    d.y1 = static_cast<float>((row[1] - padY) / gain);
    d.x2 = static_cast<float>((row[2] - padX) / gain);
    d.y2 = static_cast<float>((row[3] - padY) / gain);

    d.x1 = std::clamp(d.x1, 0.0f, static_cast<float>(origW));
    d.y1 = std::clamp(d.y1, 0.0f, static_cast<float>(origH));
    d.x2 = std::clamp(d.x2, 0.0f, static_cast<float>(origW));
    d.y2 = std::clamp(d.y2, 0.0f, static_cast<float>(origH));
    if (d.x2 <= d.x1 || d.y2 <= d.y1) continue;

    dets.push_back(d);
  }
  return dets;
}
