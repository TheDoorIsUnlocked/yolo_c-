#!/usr/bin/env python
"""Diagnose the running service's shared-memory preview without touching it.

Reads /dev/shm/hvs_preview (host side) and measures:
- preview publish rate (seq changes per second)
- frame-to-frame brightness jumps (exposure/gain hunting -> visible flicker)
- tear rate: two rapid reads of the SAME seq that differ -> viewer shows a
  half-old/half-new frame ("画面闪烁")
- per-channel BGR statistics (color cast / Bayer phase check)

Also queries the service's control socket for status.
"""

import json
import mmap
import os
import socket
import struct
import sys
import time

HEADER = struct.Struct("<QQiiQQ")
HEADER_SIZE = HEADER.size
SHM_PATH = "/dev/shm/hvs_preview"
SOCK_PATH = "/tmp/hvs_service.sock"


def read_seq(mm):
    mm.seek(8)
    return struct.unpack("<Q", mm.read(8))[0]


def read_frame(mm, nbytes):
    mm.seek(HEADER_SIZE)
    return mm.read(nbytes)


def main():
    if not os.path.exists(SHM_PATH):
        print("no shm at", SHM_PATH)
        return 1
    fd = os.open(SHM_PATH, os.O_RDONLY)
    size = os.fstat(fd).st_size
    mm = mmap.mmap(fd, size, mmap.MAP_SHARED, mmap.PROT_READ)
    os.close(fd)

    mm.seek(0)
    magic, seq0, w, h, ts0, frame_bytes = HEADER.unpack(mm.read(HEADER_SIZE))
    print("header: magic=0x%x w=%d h=%d frame_bytes=%d shm_bytes=%d" %
          (magic, w, h, frame_bytes, size))
    if magic != 0x48565350524556:
        print("bad magic")
        return 1
    nbytes = frame_bytes

    # status query via control socket
    try:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(1.0)
        s.connect(SOCK_PATH)
        s.sendall(b'{"cmd":"status"}\n')
        resp = s.recv(4096).decode("utf-8", "ignore")
        s.close()
        print("service status:", resp.strip())
    except OSError as e:
        print("status query failed:", e)

    # ---- sampling loop (seqlock: odd seq = writer active) ----
    last_seq = seq0
    last_frame = read_frame(mm, nbytes)
    frames = []          # (seq, ts_ms, mean_b, mean_g, mean_r)
    tear_total = 0
    tear_checked = 0
    t_end = time.time() + 8.0
    while time.time() < t_end:
        seq = read_seq(mm)
        if seq & 1 or seq == last_seq:  # writer active or no new frame
            continue
        # new frame (or writer finished a frame during the previous loop)
        a = read_frame(mm, nbytes)
        # rapid second read, same seq expected
        seq2 = read_seq(mm)
        if seq2 == seq:
            b = read_frame(mm, nbytes)
            if b != a:
                tear_total += 1
            tear_checked += 1
        else:
            # writer raced us; skip this sample
            continue
        # stats on the first coherent-ish read
        import numpy as np
        arr = np.frombuffer(a, dtype=np.uint8).reshape(h, w, 3)
        mb, mg, mr = arr[..., 0].mean(), arr[..., 1].mean(), arr[..., 2].mean()
        frames.append((seq, mb, mg, mr))
        last_seq = seq

    mm.close()
    print("observed %d published frames in ~8s" % len(frames))
    if not frames:
        return 0
    dt = frames[-1][0] - frames[0][0]
    if dt > 0:
        print("publish rate: %.2f fps (seq span %d)" % (len(frames) / 8.0, dt))
    print("tear check: %d checked, %d torn (%.1f%%)" %
          (tear_checked, tear_total,
           100.0 * tear_total / max(1, tear_checked)))
    means = [(f[1], f[2], f[3]) for f in frames]
    b0 = sum(m[0] for m in means) / len(means)
    g0 = sum(m[1] for m in means) / len(means)
    r0 = sum(m[2] for m in means) / len(means)
    print("mean BGR over %d frames: (%.2f, %.2f, %.2f)" %
          (len(means), b0, g0, r0))
    deltas = [abs(means[i][0] - means[i - 1][0]) +
              abs(means[i][1] - means[i - 1][1]) +
              abs(means[i][2] - means[i - 1][2])
              for i in range(1, len(means))]
    print("frame-to-frame |dBGR|: avg=%.2f max=%.2f" %
          (sum(deltas) / len(deltas), max(deltas)))
    for f in frames[:10]:
        print("  seq=%d BGR=(%.1f, %.1f, %.1f)" % (f[0], f[1], f[2], f[3]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
