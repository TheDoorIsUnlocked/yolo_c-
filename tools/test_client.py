#!/usr/bin/env python
"""Headless IPC test: connects to the service, collects status/detections and
reads shared-memory preview frames.

Usage: python tools/test_client.py [--seconds 5]
"""

import argparse
import sys
import time

sys.path.insert(0, "/home/ubuntu/yolo_c++/python-client")
from inference_client import InferenceClient  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=5.0)
    args = ap.parse_args()

    client = InferenceClient()
    client.start()

    status_seen = det_seen = frames_seen = 0
    preview_stats = None
    t0 = time.time()
    while time.time() - t0 < args.seconds:
        time.sleep(0.05)
        st = client.latest_status()
        dt = client.latest_detections()
        if st:
            status_seen += 1
            if status_seen == 1:
                print("status:", st)
        if dt:
            det_seen += 1
            if det_seen == 1:
                print("detection msg:", dt)
        fr, seq, ts = client.latest_preview()
        if fr is not None:
            frames_seen += 1
            preview_stats = (fr.shape, float(fr.mean()), float(fr.std()), seq)

    client.stop()
    print(f"summary: status_msgs={status_seen} det_msgs={det_seen} "
          f"preview_frames={frames_seen}")
    print("preview:", preview_stats)
    err = client.last_error()
    if err:
        print("last_error:", err)
    return 0 if (status_seen and det_seen and frames_seen) else 1


if __name__ == "__main__":
    sys.exit(main())
