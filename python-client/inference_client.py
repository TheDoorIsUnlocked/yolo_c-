"""Client for the C++ inference service: control/results over a Unix domain
socket, preview frames from a POSIX shared-memory buffer.
"""

import json
import mmap
import os
import queue
import socket
import struct
import threading
import time

import numpy as np

from ipc_protocol import (
    PREVIEW_HEADER,
    PREVIEW_HEADER_SIZE,
    PREVIEW_MAGIC,
    PREVIEW_W,
    PREVIEW_H,
    SHM_NAME,
    SOCKET_PATH,
)


def letterbox_params(w: int, h: int, target: int = 640):
    """Mirror the C++/ultralytics letterbox geometry for a frame size."""
    r = min(target / h, target / w)
    new_w = int(round(w * r))
    new_h = int(round(h * r))
    dw = target - new_w
    dh = target - new_h
    return {"ratio": r, "left": dw / 2, "top": dh / 2}


class InferenceClient:
    """Connects to the service, receives detection/status JSON lines and reads
    the latest preview frame from shared memory.

    Thread-safe: call start() once; poll latest_preview()/latest_detections()
    from the UI thread.
    """

    def __init__(self, socket_path=SOCKET_PATH, shm_name=SHM_NAME,
                 preview_w=PREVIEW_W, preview_h=PREVIEW_H, reconnect=True):
        self.socket_path = socket_path
        self.shm_name = shm_name
        self.preview_w = preview_w
        self.preview_h = preview_h
        self.reconnect = reconnect
        self._sock = None
        self._mm = None
        self._running = False
        self._thread = None

        self._lock = threading.Lock()
        self._latest_detections = None   # dict from last detection message
        self._latest_status = None       # dict from last status message
        self._last_error = None
        self._preview_seq = -1
        self._preview_ts = 0
        self._responses = queue.Queue()  # command responses ({"req": cmd, ...})

    # ---------------- lifecycle ----------------

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._sock:
            try:
                self._sock.close()
            except OSError:
                pass

    @property
    def connected(self) -> bool:
        return self._sock is not None

    # ---------------- control channel ----------------

    def send(self, cmd: str, params: dict | None = None):
        msg = {"cmd": cmd}
        if params:
            msg["params"] = params
        line = json.dumps(msg) + "\n"
        sock = self._sock
        if sock is None:
            return False
        try:
            sock.sendall(line.encode())
            return True
        except OSError:
            return False

    def request(self, cmd: str, params: dict | None = None,
                timeout: float = 10.0):
        """Send a command and wait for its matching response.

        Responses carry a "req" field (service protocol v1.1); stale responses
        from earlier commands are skipped. Returns the response dict or None on
        timeout / disconnect.
        """
        if not self.send(cmd, params):
            return None
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                resp = self._responses.get(timeout=deadline - time.time())
            except queue.Empty:
                return None
            if resp.get("req") == cmd:
                return resp
        return None

    def list_models(self, timeout: float = 5.0):
        return self.request("list_models", timeout=timeout)

    def load_model(self, name: str, timeout: float = 20.0):
        return self.request("load_model", {"model": name}, timeout=timeout)

    def set_conf(self, conf: float):
        return self.request("set_params", {"conf": conf}, timeout=3.0)

    def start_service(self, timeout: float = 3.0):
        return self.request("start", timeout=timeout)

    def stop_service(self, timeout: float = 3.0):
        return self.request("stop", timeout=timeout)

    def quit_service(self, timeout: float = 3.0):
        return self.request("quit", timeout=timeout)

    # ---------------- results ----------------

    def latest_detections(self):
        with self._lock:
            return self._latest_detections

    def latest_status(self):
        with self._lock:
            return self._latest_status

    def last_error(self):
        with self._lock:
            return self._last_error

    # ---------------- preview (shared memory) ----------------

    def latest_preview(self):
        """Return (bgr ndarray (H,W,3), seq, ts_ms) or (None, seq, ts)."""
        if self._mm is None:
            return None, self._preview_seq, self._preview_ts
        try:
            self._mm.seek(0)
            hdr = PREVIEW_HEADER.unpack(self._mm.read(PREVIEW_HEADER_SIZE))
            magic, seq, w, h, ts, frame_bytes = hdr
            if magic != PREVIEW_MAGIC or seq == self._preview_seq:
                return None, self._preview_seq, self._preview_ts
            expected = w * h * 3
            if expected != frame_bytes or w != self.preview_w or h != self.preview_h:
                return None, seq, ts
            # Seqlock read: writer holds odd seq while memcpy is in progress.
            # Retry while seq is odd (mid-write) or changed during the read.
            for _ in range(5):
                self._mm.seek(8)
                seq = struct.unpack("<Q", self._mm.read(8))[0]
                if seq & 1:  # writer active
                    continue
                self._mm.seek(PREVIEW_HEADER_SIZE)
                data = np.frombuffer(
                    self._mm.read(expected), dtype=np.uint8
                ).reshape(h, w, 3)
                self._mm.seek(8)
                seq2 = struct.unpack("<Q", self._mm.read(8))[0]
                if seq2 == seq:  # coherent
                    break
                seq = seq2
            else:
                return None, self._preview_seq, self._preview_ts
            self._preview_seq = seq
            self._preview_ts = ts
            return data, seq, ts
        except (OSError, ValueError, BufferError):
            return None, self._preview_seq, self._preview_ts

    # ---------------- internals ----------------

    def _connect_socket(self):
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(1.0)
        s.connect(self.socket_path)
        s.settimeout(None)
        return s

    def _open_shm(self):
        fd = os.open("/dev/shm" + self.shm_name, os.O_RDONLY)
        try:
            size = os.fstat(fd).st_size
            self._mm = mmap.mmap(fd, size, mmap.MAP_SHARED, mmap.PROT_READ)
        finally:
            os.close(fd)

    def _run(self):
        while self._running:
            try:
                self._sock = self._connect_socket()
                with self._lock:
                    self._last_error = None
                if self._mm is None:
                    try:
                        self._open_shm()
                    except (OSError, ValueError):
                        with self._lock:
                            self._last_error = "shared memory not available"
                self.send("status")
                self._recv_loop()
            except (ConnectionRefusedError, FileNotFoundError) as e:
                with self._lock:
                    self._last_error = str(e)
                self._sock = None
            except OSError as e:
                with self._lock:
                    self._last_error = str(e)
                self._sock = None
            if not self.reconnect or not self._running:
                break
            time.sleep(1.0)

    def _recv_loop(self):
        buf = b""
        while self._running and self._sock is not None:
            chunk = self._sock.recv(65536)
            if not chunk:
                break
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                if not line.strip():
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "detections" in msg:
                    with self._lock:
                        self._latest_detections = msg
                elif "req" in msg:
                    # command response (status/list_models/load_model/...)
                    self._responses.put(msg)
                elif "status" in msg:
                    # heartbeat status from the service
                    with self._lock:
                        self._latest_status = msg
