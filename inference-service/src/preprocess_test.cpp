#include "preprocess.h"

#include <cstdio>
#include <fstream>

#include <opencv2/imgcodecs.hpp>

int main(int argc, char **argv) {
  if (argc < 3) {
    fprintf(stderr, "usage: %s <image> <out_tensor.bin> [out_canvas.raw]\n", argv[0]);
    return 2;
  }
  cv::Mat bgr = cv::imread(argv[1], cv::IMREAD_COLOR);
  PreprocessResult pre = PreprocessImage(bgr, 640);

  double sum = 0;
  for (float v : pre.input) sum += v;
  printf("mean=%.4f ratio=%.6f dw=%d dh=%d new=%dx%d\n", sum / pre.input.size(),
         pre.lb.ratio, pre.lb.dw, pre.lb.dh, pre.lb.newW, pre.lb.newH);

  {
    std::ofstream of(argv[2], std::ios::binary);
    of.write(reinterpret_cast<const char *>(pre.input.data()),
             static_cast<std::streamsize>(pre.input.size() * sizeof(float)));
  }
  if (argc >= 4) {
    std::ofstream of(argv[3], std::ios::binary);
    of.write(reinterpret_cast<const char *>(pre.letterboxed.data),
             static_cast<std::streamsize>(pre.letterboxed.total() * pre.letterboxed.elemSize()));
  }
  return 0;
}
