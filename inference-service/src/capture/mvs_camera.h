#pragma once

#include <cstdint>
#include <string>

struct CameraFrame {
  const uint8_t *data = nullptr;
  size_t size = 0;
  int width = 0;
  int height = 0;
  uint64_t tsMs = 0;
};

// Hikvision GigE camera capture wrapper (MVS SDK).
// - MV-CU060-10GC: PixelFormat reports "BayerRG8", but the byte stream is
//   Bayer BG in OpenCV's convention -> debayer with cv::COLOR_BayerBG2BGR.
// - 3072x2048, continuous grab
// - double buffering: GetOneFrameTimeout returns pointers into preallocated
//   buffers, so downstream code can process zero-copy.
class MvsCamera {
 public:
  MvsCamera();
  ~MvsCamera();

  // Opens the GigE camera matching cameraIp (empty = first found).
  bool open(const std::string &cameraIp, int width, int height,
            std::string &err);
  bool startGrab(std::string &err);
  // Blocks up to timeoutMs for the next frame. Caller must not hold the
  // returned buffer across two consecutive calls (double buffer rotates).
  bool grab(CameraFrame &frame, int timeoutMs, std::string &err);
  void stop();
  void close();

  int deviceCount() const { return deviceCount_; }

 private:
  struct Impl;
  Impl *impl_ = nullptr;
  int deviceCount_ = 0;
};
