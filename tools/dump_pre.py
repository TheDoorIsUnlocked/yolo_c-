#!/usr/bin/env python
"""Dump the ultralytics preprocessed tensor for one image as raw float32 bytes.

Usage: python tools/dump_pre.py <image> <out.bin>
"""

import sys

import cv2
import numpy as np
from ultralytics.data.augment import LetterBox


def main():
    img_path, out_path = sys.argv[1], sys.argv[2]
    im = cv2.imread(img_path)  # BGR
    # Mirrors BasePredictor.pre_transform for a normal (non-rect) predict:
    # LetterBox(new_shape=(640,640), auto=False, stride=32, center=True).
    letterbox = LetterBox((640, 640), auto=False, stride=32, center=True)
    im = letterbox(image=im)
    print(f"letterbox: shape={im.shape}", file=sys.stderr)
    im = im[..., ::-1]  # BGR -> RGB
    im = im.transpose((2, 0, 1))  # HWC -> CHW
    im = np.ascontiguousarray(im).astype(np.float32) / 255.0
    im.tofile(out_path)
    print(f"wrote {im.size * 4} bytes to {out_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
