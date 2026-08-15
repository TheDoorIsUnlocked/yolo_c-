#include "mvs_camera.h"

#include <MvCameraControl.h>
#include <PixelType.h>

#include <chrono>
#include <cstdio>
#include <cstring>

struct MvsCamera::Impl {
  void *handle = nullptr;
  unsigned char *buffers[2] = {nullptr, nullptr};
  MV_FRAME_OUT_INFO_EX info = {};
  size_t frameSize = 0;
  int bufIndex = 0;
  bool grabbing = false;
};

namespace {

std::string ErrStr(unsigned int ret, const char *what) {
  char buf[256];
  snprintf(buf, sizeof(buf), "%s failed: 0x%08X", what, ret);
  return buf;
}

bool FindDeviceByIp(void *deviceList, const std::string &ip,
                    unsigned int &index) {
  auto *list = static_cast<MV_CC_DEVICE_INFO_LIST *>(deviceList);
  for (unsigned int i = 0; i < list->nDeviceNum; ++i) {
    auto *info = list->pDeviceInfo[i];
    if (info->nTLayerType != MV_GIGE_DEVICE) continue;
    auto &g = info->SpecialInfo.stGigEInfo;
    char cur[32];
    snprintf(cur, sizeof(cur), "%u.%u.%u.%u", (g.nCurrentIp >> 24) & 0xff,
             (g.nCurrentIp >> 16) & 0xff, (g.nCurrentIp >> 8) & 0xff,
             g.nCurrentIp & 0xff);
    if (ip.empty() || ip == cur) {
      index = i;
      return true;
    }
  }
  return false;
}

}  // namespace

MvsCamera::MvsCamera() : impl_(new Impl()) {
  MV_CC_Initialize();
}

MvsCamera::~MvsCamera() {
  close();
  MV_CC_Finalize();
  delete impl_;
}

bool MvsCamera::open(const std::string &cameraIp, int width, int height,
                     std::string &err) {
  close();
  MV_CC_DEVICE_INFO_LIST list;
  memset(&list, 0, sizeof(list));
  unsigned int ret = MV_CC_EnumDevices(MV_GIGE_DEVICE, &list);
  if (ret != MV_OK) {
    err = ErrStr(ret, "MV_CC_EnumDevices");
    return false;
  }
  deviceCount_ = static_cast<int>(list.nDeviceNum);
  if (list.nDeviceNum == 0) {
    err = "no GigE camera found (check link/power on eth0)";
    return false;
  }

  unsigned int index = 0;
  if (!FindDeviceByIp(&list, cameraIp, index)) {
    err = "camera with IP " + cameraIp + " not found";
    return false;
  }

  ret = MV_CC_CreateHandle(static_cast<void **>(&impl_->handle),
                           list.pDeviceInfo[index]);
  if (ret != MV_OK) {
    err = ErrStr(ret, "MV_CC_CreateHandle");
    return false;
  }
  ret = MV_CC_OpenDevice(impl_->handle, MV_ACCESS_Exclusive, 0);
  if (ret != MV_OK) {
    err = ErrStr(ret, "MV_CC_OpenDevice");
    return false;
  }

  // Pixel format: BayerRG8; resolution as requested.
  ret = MV_CC_SetEnumValue(impl_->handle, "PixelFormat", PixelType_Gvsp_BayerRG8);
  if (ret != MV_OK) err = ErrStr(ret, "Set PixelFormat");
  ret = MV_CC_SetIntValue(impl_->handle, "Width", width);
  if (ret != MV_OK) err = ErrStr(ret, "Set Width");
  ret = MV_CC_SetIntValue(impl_->handle, "Height", height);
  if (ret != MV_OK) err = ErrStr(ret, "Set Height");
  ret = MV_CC_SetEnumValue(impl_->handle, "AcquisitionMode", MV_ACQ_MODE_CONTINUOUS);
  if (ret != MV_OK) err = ErrStr(ret, "Set AcquisitionMode");
  ret = MV_CC_SetEnumValue(impl_->handle, "TriggerMode", MV_TRIGGER_MODE_OFF);
  if (ret != MV_OK) err = ErrStr(ret, "Set TriggerMode");

  impl_->frameSize = static_cast<size_t>(width) * height;
  for (auto &buf : impl_->buffers) {
    buf = new unsigned char[impl_->frameSize];
  }
  return true;
}

bool MvsCamera::startGrab(std::string &err) {
  unsigned int ret = MV_CC_StartGrabbing(impl_->handle);
  if (ret != MV_OK) {
    err = ErrStr(ret, "MV_CC_StartGrabbing");
    return false;
  }
  impl_->grabbing = true;
  return true;
}

bool MvsCamera::grab(CameraFrame &frame, int timeoutMs, std::string &err) {
  if (!impl_->grabbing) {
    err = "grab called before startGrab";
    return false;
  }
  impl_->bufIndex ^= 1;
  memset(&impl_->info, 0, sizeof(impl_->info));
  unsigned int ret = MV_CC_GetOneFrameTimeout(
      impl_->handle, impl_->buffers[impl_->bufIndex], impl_->frameSize,
      &impl_->info, timeoutMs);
  if (ret != MV_OK) {
    err = ErrStr(ret, "MV_CC_GetOneFrameTimeout");
    return false;
  }
  frame.data = impl_->buffers[impl_->bufIndex];
  frame.size = impl_->frameSize;
  frame.width = static_cast<int>(impl_->info.nWidth);
  frame.height = static_cast<int>(impl_->info.nHeight);
  frame.tsMs = static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::milliseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
  return true;
}

void MvsCamera::stop() {
  if (impl_->grabbing) {
    MV_CC_StopGrabbing(impl_->handle);
    impl_->grabbing = false;
  }
}

void MvsCamera::close() {
  stop();
  if (impl_->handle) {
    MV_CC_CloseDevice(impl_->handle);
    MV_CC_DestroyHandle(impl_->handle);
    impl_->handle = nullptr;
  }
  for (auto &buf : impl_->buffers) {
    delete[] buf;
    buf = nullptr;
  }
  impl_->frameSize = 0;
  deviceCount_ = 0;
}
