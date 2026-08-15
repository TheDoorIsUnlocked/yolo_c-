#!/usr/bin/env python
"""Enumerate Hikvision GigE cameras via the MVS SDK.

Usage: python tools/mvs_enum.py
"""

import sys

sys.path.insert(0, "/home/ubuntu/ultralytics-26/Python")
from MvImport.MvCameraControl_class import *  # noqa: E402


def main():
    cam = MvCamera()
    dev_list = MV_CC_DEVICE_INFO_LIST()
    tlayer_type = MV_GIGE_DEVICE | MV_USB_DEVICE
    ret = cam.MV_CC_EnumDevices(tlayer_type, dev_list)
    if ret != 0:
        print(f"EnumDevices failed: 0x{ret & 0xFFFFFFFF:08X}")
        return 1
    n = dev_list.nDeviceNum
    print(f"found {n} device(s)")
    for i in range(n):
        info = dev_list.pDeviceInfo[i]
        if info.nTLayerType == MV_GIGE_DEVICE:
            gige = info.SpecialInfo.stGigEInfo
            ip = ".".join(str(gige.nCurrentIp[i]) for i in range(4))
            mac = ":".join(f"{gige.nMacAddress[i]:02X}" for i in range(6))
            print(f"  GigE: {ip} MAC={mac} model={gige.chModelName.decode(errors='ignore')} "
                  f"sn={gige.chSerialNumber.decode(errors='ignore')}")
        elif info.nTLayerType == MV_USB_DEVICE:
            usb = info.SpecialInfo.stUsb3VInfo
            print(f"  USB3: model={usb.chModelName.decode(errors='ignore')} "
                  f"sn={usb.chSerialNumber.decode(errors='ignore')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
