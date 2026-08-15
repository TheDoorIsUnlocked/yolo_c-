#!/usr/bin/env python
"""Compare Python baseline vs C++ inference JSONL results.

Each line of both files must be a JSON object with "image" and
"detections" (list of [x1, y1, x2, y2, conf, cls]).

Usage: python tools/compare_results.py <baseline.jsonl> <cpp.jsonl> [--tol 1e-2]
"""

import argparse
import json


def load(path):
    out = {}
    for line in open(path):
        line = line.strip()
        if not line or not line.startswith("{"):
            continue
        obj = json.loads(line)
        out[obj["image"].split("/")[-1]] = obj["detections"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("baseline")
    ap.add_argument("cpp")
    ap.add_argument("--tol", type=float, default=1e-2)
    args = ap.parse_args()

    base = load(args.baseline)
    cpp = load(args.cpp)
    images = sorted(set(base) & set(cpp))
    missing = sorted(set(base) ^ set(cpp))
    if missing:
        print(f"WARNING: images only in one side: {missing}")

    n_boxes = 0
    mismatches = 0
    for img in images:
        a, b = base[img], cpp[img]
        if len(a) != len(b):
            print(f"MISMATCH {img}: python={len(a)} cpp={len(b)}")
            mismatches += 1
            continue
        for i, (da, db) in enumerate(zip(a, b)):
            n_boxes += 1
            if da[5] != db[5] or abs(da[4] - db[4]) > 1e-3:
                print(f"MISMATCH {img} #{i}: cls/conf {da} vs {db}")
                mismatches += 1
                continue
            if any(abs(x - y) > args.tol for x, y in zip(da[:4], db[:4])):
                print(f"MISMATCH {img} #{i}: coords {da} vs {db}")
                mismatches += 1

    print(f"images={len(images)} boxes={n_boxes} mismatches={mismatches}")
    print("PASS" if mismatches == 0 and len(images) == len(base) else "FAIL")


if __name__ == "__main__":
    main()
