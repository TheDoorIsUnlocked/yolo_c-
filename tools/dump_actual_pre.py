#!/usr/bin/env python
"""Dump the exact tensor fed to the engine during a real predict run.

Monkeypatches BasePredictor.preprocess, so the bytes written are byte-for-byte
what TensorRT receives (after /255 and dtype conversion).

Usage: python tools/dump_actual_pre.py <engine> <image> <out.bin> [--conf 0.25]
"""

import argparse

import numpy as np
from ultralytics import YOLO
from ultralytics.engine.predictor import BasePredictor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("engine")
    ap.add_argument("image")
    ap.add_argument("out")
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()

    orig = BasePredictor.preprocess

    def patched(self, im):
        tensor = orig(self, im)
        arr = tensor.detach().cpu().float().numpy()
        arr.tofile(args.out)
        print(f"dumped {arr.shape} ({arr.size * 4} bytes) to {args.out}", file=__import__("sys").stderr)
        return tensor

    BasePredictor.preprocess = patched
    model = YOLO(args.engine)
    model.predict(args.image, conf=args.conf, device=0, verbose=False, imgsz=640, task="detect")


if __name__ == "__main__":
    main()
