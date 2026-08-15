#!/usr/bin/env python
"""Determine the true Bayer phase of the live MV-CU060-10GC frame.

The MVS SDK converts a BayerRG8 frame to RGB using the camera's own declared
pixel format. We compare that SDK RGB output against OpenCV debayer of all four
phases; the phase with minimum MAE is the pattern the pipeline should use.

Usage: python tools/diag_bayer_phase.py
"""

import sys
import time
from ctypes import *

sys.path.insert(0, "/home/ubuntu/ultralytics-26/Python")

import cv2
import numpy as np
from MvImport.CameraParams_header import *  # noqa: E402,F403
from MvImport.MvCameraControl_class import *  # noqa: E402,F403
from MvImport.MvErrorDefine_const import *  # noqa: E402,F403
from MvImport.PixelType_header import *  # noqa: E402,F403


def dec(p):
    return bytes(p).decode("utf-8", errors="ignore").strip("\x00")


def err(name, ret):
    if ret != 0:
        print("WARN %s ret=0x%x" % (name, ret & 0xFFFFFFFF))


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
        err("CreateHandle", cam.MV_CC_CreateHandle(dev_info))
        err("OpenDevice", cam.MV_CC_OpenDevice())
        pkt = cam.MV_CC_GetOptimalPacketSize()
        if pkt > 0:
            err("SetPacketSize", cam.MV_CC_SetIntValue("GevSCPSPacketSize", pkt))
        err("TriggerModeOff", cam.MV_CC_SetEnumValue("TriggerMode", MV_TRIGGER_MODE_OFF))

        payload = c_uint(0)
        err("GetPayloadSize", cam.MV_CC_GetIntValue("PayloadSize", payload))
        print("payload size:", payload.value)
        err("StartGrabbing", cam.MV_CC_StartGrabbing())

        data = (c_ubyte * payload.value)()
        frame = MV_FRAME_OUT_INFO_EX()
        ret = cam.MV_CC_GetOneFrameTimeout(data, payload.value, frame, 2000)
        if ret != 0:
            print("grab failed 0x%x" % (ret & 0xFFFFFFFF))
            return 1
        w, h = frame.nWidth, frame.nHeight
        bayer = np.frombuffer(data, dtype=np.uint8,
                              count=frame.nFrameLen).reshape(h, w).copy()
        print("frame %dx%d pixeltype=0x%x" % (w, h, frame.enPixelType))

        # SDK BayerRG8 -> RGB8 packed
        dst = (c_ubyte * (w * h * 3))()
        conv = MV_CC_PIXEL_CONVERT_PARAM()
        conv.nWidth = w
        conv.nHeight = h
        conv.enSrcPixelType = frame.enPixelType
        conv.pSrcData = cast(data, POINTER(c_ubyte))
        conv.nSrcDataLen = frame.nFrameLen
        conv.enDstPixelType = PixelType_Gvsp_RGB8_Packed
        conv.pDstBuffer = dst
        conv.nDstLen = w * h * 3
        conv.nDstBufferSize = w * h * 3
        r = cam.MV_CC_ConvertPixelType(conv)
        if r != 0:
            print("SDK ConvertPixelType failed 0x%x" % (r & 0xFFFFFFFF))
            return 1
        sdk_rgb = np.frombuffer(dst, dtype=np.uint8, count=w * h * 3)
        sdk_rgb = sdk_rgb.reshape(h, w, 3)  # RGB order
        sdk_bgr = sdk_rgb[..., ::-1]

        for name, code in [("RG", cv2.COLOR_BayerRG2BGR),
                           ("GR", cv2.COLOR_BayerGR2BGR),
                           ("GB", cv2.COLOR_BayerGB2BGR),
                           ("BG", cv2.COLOR_BayerBG2BGR)]:
            cv_bgr = cv2.cvtColor(bayer, code)
            mae = np.abs(cv_bgr.astype(int) - sdk_bgr.astype(int)).mean()
            print("  OpenCV %-2s vs SDK RGB: MAE = %.2f" % (name, mae))
    finally:
        err("StopGrabbing", cam.MV_CC_StopGrabbing())
        err("CloseDevice", cam.MV_CC_CloseDevice())
        cam.MV_CC_DestroyHandle()
    return 0


if __name__ == "__main__":
    sys.exit(main())
