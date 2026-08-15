#!/usr/bin/env python
"""PyQt6 live viewer for the C++ inference service.

Shows the shared-memory preview with detection boxes overlaid, plus service
status and a confidence slider that pushes set_params to the service.

Usage: python live_viewer.py [--socket /tmp/hvs_service.sock]
"""

import argparse
import sys

import numpy as np
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from inference_client import InferenceClient, letterbox_params
from ipc_protocol import PREVIEW_H, PREVIEW_W, SOCKET_PATH


class LiveViewer(QMainWindow):
    def __init__(self, socket_path=SOCKET_PATH):
        super().__init__()
        self.setWindowTitle("Hybrid Inspection - Live Viewer (M3)")
        self.resize(960, 720)

        self.client = InferenceClient(socket_path=socket_path)
        self.client.start()

        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)

        self.preview_label = QLabel("connecting to service...")
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setMinimumSize(PREVIEW_W, PREVIEW_H)
        layout.addWidget(self.preview_label, stretch=1)

        controls = QHBoxLayout()
        controls.addWidget(QLabel("conf"))
        self.conf_slider = QSlider(Qt.Orientation.Horizontal)
        self.conf_slider.setRange(5, 95)
        self.conf_slider.setValue(25)
        self.conf_slider.valueChanged.connect(self._on_conf_changed)
        controls.addWidget(self.conf_slider, stretch=1)
        self.conf_label = QLabel("0.25")
        controls.addWidget(self.conf_label)
        self.status_button = QPushButton("Status")
        self.status_button.clicked.connect(lambda: self.client.send("status"))
        controls.addWidget(self.status_button)
        layout.addLayout(controls)

        self.statusBar().showMessage("connecting...")

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._refresh)
        self._timer.start(33)  # ~30 fps UI refresh

    def _on_conf_changed(self, value: int):
        conf = value / 100.0
        self.conf_label.setText(f"{conf:.2f}")
        self.client.send("set_params", {"conf": conf})

    def _refresh(self):
        frame, seq, ts = self.client.latest_preview()
        dets = self.client.latest_detections()
        status = self.client.latest_status()

        if frame is None:
            err = self.client.last_error()
            self.preview_label.setText(
                f"waiting for service... ({err or 'no frame'})"
            )
            self.statusBar().showMessage(
                f"not connected ({self.client.last_error() or 'no preview'})"
            )
            return

        # BGR numpy -> QImage
        img = QImage(frame.data, frame.shape[1], frame.shape[0],
                     frame.shape[1] * 3, QImage.Format.Format_BGR888)
        pix = QPixmap.fromImage(img.copy())

        painter = QPainter(pix)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        font = QFont()
        font.setPointSize(10)
        painter.setFont(font)

        n_ng = 0
        if dets and dets.get("detections"):
            lb = letterbox_params(dets["frame"]["w"], dets["frame"]["h"])
            ratio, left, top = lb["ratio"], lb["left"], lb["top"]
            sx = PREVIEW_W / 640.0
            sy = PREVIEW_H / 640.0
            for d in dets["detections"]:
                x1, y1, x2, y2 = d["xyxy"]
                x1p = (x1 * ratio + left) * sx
                y1p = (y1 * ratio + top) * sy
                x2p = (x2 * ratio + left) * sx
                y2p = (y2 * ratio + top) * sy
                is_ng = "NG" in str(d.get("cls", ""))
                if is_ng:
                    n_ng += 1
                color = QColor(255, 40, 40) if is_ng else QColor(40, 200, 80)
                painter.setPen(QPen(color, 3))
                painter.drawRect(int(x1p), int(y1p),
                                 int(x2p - x1p), int(y2p - y1p))
                label = f"{d.get('cls','')} {d.get('conf',0):.2f}"
                painter.setPen(QPen(QColor(0, 0, 0), 1))
                painter.drawText(int(x1p), max(12, int(y1p) - 4), label)
        painter.end()

        self.preview_label.setPixmap(
            pix.scaled(self.preview_label.size(),
                       Qt.AspectRatioMode.KeepAspectRatio,
                       Qt.TransformationMode.SmoothTransformation)
        )

        fps = (status or {}).get("fps", 0.0)
        frames = (status or {}).get("frame_count", 0)
        n_dets = len(dets.get("detections", [])) if dets else 0
        self.statusBar().showMessage(
            f"connected | fps={fps:.1f} frames={frames} dets={n_dets} "
            f"NG={n_ng} seq={seq}"
        )

    def closeEvent(self, event):
        self.client.stop()
        super().closeEvent(event)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--socket", default=SOCKET_PATH)
    ap.add_argument("--seconds", type=float, default=0,
                    help="auto-close after N seconds (smoke test)")
    args = ap.parse_args()

    from PyQt6.QtWidgets import QApplication
    app = QApplication(sys.argv)
    win = LiveViewer(socket_path=args.socket)
    win.show()
    if args.seconds > 0:
        QTimer.singleShot(int(args.seconds * 1000), app.quit)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
