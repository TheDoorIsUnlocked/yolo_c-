#!/usr/bin/env python
"""Grab live frames from the MV-CU060-10GC and diagnose:

- frame-to-frame brightness stability (auto exposure/gain oscillation -> flicker)
- Bayer phase (RG/GR/GB/BG -> which conversion yields plausible colors)
- current camera feature settings (auto exposure/gain/WB, ROI offsets)

Artifacts are written under /tmp/cam_diag/.
"""

import os
import sys
import time
from ctypes import *

sys.path.insert(0, "/home/ubuntu/ultralytics-26/Python")

import cv2
import numpy as np
from MvImport.CameraParams_header import *  # noqa: E402,F403
from MvImport.MvCameraControl_class import *  # noqa: E402,F403
from MvImport.MvErrorDefine_const import *  # noqa: E402,F403

OUT = "/tmp/cam_diag"
os.makedirs(OUT, exist_ok=True)


def dec(p):
    return bytes(p).decode("utf-8", errors="ignore").strip("\x00")


def err(name, ret):
    if ret != 0:
        print("WARN %s ret=0x%x" % (name, ret & 0xFFFFFFFF))


def get_value(cam, key):
    v = MVCC_ENUMVALUE()
    if cam.MV_CC_GetEnumValue(key, v) == 0:
        return v.nCurValue
    vi = MVCC_INTVALUE()
    if cam.MV_CC_GetIntValue(key, vi) == 0:
        return vi.nCurValue
    vf = MVCC_FLOATVALUE()
    if cam.MV_CC_GetFloatValue(key, vf) == 0:
        return vf.fCurValue
    return None


def main():
    dev_list = MV_CC_DEVICE_INFO_LIST()
    ret = MvCamera.MV_CC_EnumDevicesEx2(MV_GIGE_DEVICE, dev_list, "", 0)
    print("enum: 0x%x, devices=%d" % (ret & 0xFFFFFFFF, dev_list.nDeviceNum))
    if dev_list.nDeviceNum < 1:
        return 1
    dev_info = cast(dev_list.pDeviceInfo[0], POINTER(MV_CC_DEVICE_INFO)).contents
    g = dev_info.SpecialInfo.stGigEInfo
    print("camera:", dec(g.chModelName), "SN:", dec(g.chSerialNumber))

    cam = MvCamera()
    try:
        print("  CreateHandle...")
        err("CreateHandle", cam.MV_CC_CreateHandle(dev_info))
        print("  OpenDevice...")
        err("OpenDevice", cam.MV_CC_OpenDevice())
        print("  OptimalPacketSize...")
        pkt = cam.MV_CC_GetOptimalPacketSize()
        print("  pkt =", pkt)
        if pkt > 0:
            err("SetPacketSize", cam.MV_CC_SetIntValue("GevSCPSPacketSize", pkt))
        err("TriggerModeOff", cam.MV_CC_SetEnumValue("TriggerMode", MV_TRIGGER_MODE_OFF))

        print("  querying camera features after open...")
        for k in [
            "PixelFormat", "Width", "Height", "OffsetX", "OffsetY",
            "ExposureAuto", "ExposureTime", "GainAuto", "Gain",
            "BalanceWhiteAuto", "AcquisitionFrameRate",
            "AcquisitionFrameRateEnable",
        ]:
            print("  %s = %s" % (k, get_value(cam, k)))
        print("  done querying")

        payload = c_uint(0)
        err("GetPayloadSize", cam.MV_CC_GetIntValue("PayloadSize", payload))
        print("payload size:", payload.value)

        err("StartGrabbing", cam.MV_CC_StartGrabbing())
        data = (c_ubyte * payload.value)()
        frame = MV_FRAME_OUT_INFO_EX()
        N = 30
        means = []
        raw_first = None
        for i in range(N):
            t0 = time.perf_counter()
            ret = cam.MV_CC_GetOneFrameTimeout(data, payload.value, frame, 1500)
            dt = (time.perf_counter() - t0) * 1000
            if ret != 0:
                print("grab fail 0x%x at %d" % (ret & 0xFFFFFFFF, i))
                break
            raw = np.frombuffer(data, dtype=np.uint8, count=frame.nFrameLen)
            bayer = raw.reshape(frame.nHeight, frame.nWidth)
            means.append((frame.nWidth, frame.nHeight, bayer.mean(), dt,
                          frame.enPixelType))
            if raw_first is None:
                raw_first = bayer.copy()
                raw_first.tofile(os.path.join(OUT, "bayer_first.raw"))
            if i < 5:
                cv2.imwrite(os.path.join(OUT, "bayer_gray_%d.png" % i), bayer)
    finally:
        err("StopGrabbing", cam.MV_CC_StopGrabbing())
        err("CloseDevice", cam.MV_CC_CloseDevice())
        cam.MV_CC_DestroyHandle()

    if raw_first is None:
        return 1

    print("frame stats (w,h,mean,dt_ms,pixeltype):")
    for m in means:
        print("  ", m)
    if len(means) >= 2:
        d = [abs(means[i][2] - means[i - 1][2]) for i in range(1, len(means))]
        print("consecutive |dmean|: avg=%.2f max=%.2f" %
              (sum(d) / len(d), max(d)))

    print("pixel type =", hex(means[0][4]))
    for name, code in [("RG", cv2.COLOR_BayerRG2BGR),
                       ("GR", cv2.COLOR_BayerGR2BGR),
                       ("GB", cv2.COLOR_BayerGB2BGR),
                       ("BG", cv2.COLOR_BayerBG2BGR)]:
        bgr = cv2.cvtColor(raw_first, code)
        b, g, r = bgr[..., 0].mean(), bgr[..., 1].mean(), bgr[..., 2].mean()
        sat = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[..., 1].mean()
        cv2.imwrite(os.path.join(OUT, "bayer_%s.png" % name), bgr)
        print("%s: BGR mean=(%.1f, %.1f, %.1f) sat=%.1f" % (name, b, g, r, sat))
    print("artifacts in", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
