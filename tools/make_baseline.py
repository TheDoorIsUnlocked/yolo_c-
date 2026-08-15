#!/usr/bin/env python
"""Generate Python (ultralytics) baseline results for a TensorRT engine.

Usage:
  python tools/make_baseline.py <engine> <image> [image ...] [--conf 0.25]
"""

import argparse
import json
import time

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("engine")
    ap.add_argument("images", nargs="+")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45)
    args = ap.parse_args()

    model = YOLO(args.engine)
    t0 = time.perf_counter()
    results = []
    # Static batch=1 engine: run one image at a time.
    for img in args.images:
        results.append(
            model.predict(
                img,
                conf=args.conf,
                iou=args.iou,
                device=0,
                verbose=False,
                imgsz=640,
                task="detect",
            )[0]
        )
    total = time.perf_counter() - t0

    for r in results:
        dets = []
        if r.boxes is not None and len(r.boxes):
            xyxy = r.boxes.xyxy.cpu().numpy()
            conf = r.boxes.conf.cpu().numpy()
            cls = r.boxes.cls.cpu().numpy().astype(int)
            for b, c, k in zip(xyxy, conf, cls):
                dets.append(
                    [
                        round(float(b[0]), 2),
                        round(float(b[1]), 2),
                        round(float(b[2]), 2),
                        round(float(b[3]), 2),
                        round(float(c), 6),
                        int(k),
                    ]
                )
        print(
            json.dumps(
                {
                    "image": r.path,
                    "orig_shape": list(r.orig_shape),
                    "infer_ms": round(r.speed.get("inference", 0.0) or 0.0, 2),
                    "preprocess_ms": round(r.speed.get("preprocess", 0.0) or 0.0, 2),
                    "detections": dets,
                }
            )
        )
    print(f"# total {len(args.images)} images in {total*1000:.1f} ms", file=__import__("sys").stderr)


if __name__ == "__main__":
    main()
