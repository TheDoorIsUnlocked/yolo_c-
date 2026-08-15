"""Shared protocol constants and helpers for the hybrid inspection IPC (v1).

Mirrors inference-service/src/ipc/ipc_server.h.
"""

import json
import struct

SOCKET_PATH = "/tmp/hvs_service.sock"
SHM_NAME = "/hvs_preview"
PREVIEW_MAGIC = 0x48565350524556  # "HVSPREV"
PREVIEW_W = 720
PREVIEW_H = 480

# PreviewHeader: magic(u64) seq(u64) w(i32) h(i32) tsMs(u64) frameBytes(u64)
# seq is a seqlock: odd while the writer is copying a frame, even when the
# frame is coherent; it increases by 2 per published frame.
PREVIEW_HEADER = struct.Struct("<QQiiQQ")
PREVIEW_HEADER_SIZE = PREVIEW_HEADER.size


def encode_command(cmd: str, params: dict | None = None) -> str:
    msg = {"cmd": cmd}
    if params:
        msg["params"] = params
    return json.dumps(msg)


def decode_line(line: bytes) -> dict:
    return json.loads(line.decode("utf-8"))
