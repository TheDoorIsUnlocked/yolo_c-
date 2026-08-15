#!/usr/bin/env python
"""PyQt6 live viewer for the C++ inference service.

Shows the shared-memory preview with detection boxes overlaid, plus service
status, model switching, pause/resume, screenshots and the records manager.

Usage: python live_viewer.py [--socket /tmp/hvs_service.sock] [--log-dir out/records]
"""

import argparse
import os
import sys
import time
from datetime import datetime

import numpy as np
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from inference_client import InferenceClient
from ipc_protocol import PREVIEW_H, PREVIEW_W, SOCKET_PATH
from records_window import RecordsWindow


class LiveViewer(QMainWindow):
    def __init__(self, socket_path=SOCKET_PATH, log_dir="out/records"):
        super().__init__()
        self.log_dir = log_dir
        self.setWindowTitle("混合检测 - 实时检测 (M4)")
        self.resize(1024, 760)

        self.client = InferenceClient(socket_path=socket_path)
        self.client.start()

        self._have_frame = False
        self._current_pix = None
        self._last_ng_save = 0.0
        self._switching_model = False
        self._records_win = None

        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)

        # ---- 控制条:模型 / 置信度 / 开始停止 / 截图 / 记录 ----
        controls = QHBoxLayout()
        controls.addWidget(QLabel("检测模型:"))
        self.model_combo = QComboBox()
        self.model_combo.setMinimumWidth(180)
        self.model_combo.setToolTip("选择要加载的检测模型(热切换,不影响服务运行)")
        self.model_combo.activated.connect(self._on_model_selected)
        controls.addWidget(self.model_combo)

        controls.addSpacing(16)
        controls.addWidget(QLabel("置信度:"))
        self.conf_slider = QSlider(Qt.Orientation.Horizontal)
        self.conf_slider.setRange(5, 95)
        self.conf_slider.setValue(25)
        self.conf_slider.valueChanged.connect(self._on_conf_changed)
        controls.addWidget(self.conf_slider, stretch=1)
        self.conf_label = QLabel("0.25")
        controls.addWidget(self.conf_label)

        controls.addSpacing(16)
        self.btn_run = QPushButton("暂停")
        self.btn_run.setToolTip("暂停/继续检测(服务保持运行)")
        self.btn_run.clicked.connect(self._toggle_run)
        controls.addWidget(self.btn_run)

        self.btn_shot = QPushButton("截图")
        self.btn_shot.setToolTip("保存当前画面(含检测框)到 out/screenshots")
        self.btn_shot.clicked.connect(self._save_screenshot)
        controls.addWidget(self.btn_shot)

        self.btn_records = QPushButton("检测记录")
        self.btn_records.setToolTip("查看历史检测结果和 NG 统计")
        self.btn_records.clicked.connect(self._open_records)
        controls.addWidget(self.btn_records)
        layout.addLayout(controls)

        # ---- 预览区 ----
        self.preview_label = QLabel("正在连接服务...")
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setMinimumSize(PREVIEW_W, PREVIEW_H)
        layout.addWidget(self.preview_label, stretch=1)

        self.statusBar().showMessage("正在连接服务...")

        # 右下角常驻的推理帧率显示(状态栏右侧,低帧率变色提醒)
        self.lbl_fps = QLabel("推理帧率: --.- FPS")
        self.lbl_fps.setStyleSheet(
            "font-size: 14px; font-weight: bold; padding: 2px 10px;"
            "border: 1px solid #888; border-radius: 4px;"
        )
        self.lbl_fps.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_fps.setMinimumWidth(150)
        self.statusBar().addPermanentWidget(self.lbl_fps)

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._refresh)
        self._timer.start(33)  # ~30 fps UI refresh

        # 启动后加载模型列表
        QTimer.singleShot(300, self._load_models)

    # ---------------- 模型管理 ----------------

    def _load_models(self):
        resp = self.client.list_models()
        if not resp or "models" not in resp:
            self.model_combo.addItem("(无法获取模型列表)")
            return
        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        self.model_combo.addItem("未选择")
        for m in resp["models"]:
            self.model_combo.addItem(m["name"], m)
        cur = resp.get("current")
        idx = self.model_combo.findText(cur) if cur else -1
        if idx >= 0:
            self.model_combo.setCurrentIndex(idx)
        else:
            self.model_combo.setCurrentIndex(0)
        self.model_combo.blockSignals(False)

    def _on_model_selected(self, index):
        if self._switching_model or index <= 0:
            return
        data = self.model_combo.itemData(index)
        if not data:
            return
        self._switching_model = True
        self.model_combo.setEnabled(False)
        self.statusBar().showMessage(f"正在加载模型 {data['name']} ...")
        resp = self.client.load_model(data["name"], timeout=20.0)
        self.model_combo.setEnabled(True)
        self._switching_model = False
        if resp and resp.get("status") == "ok":
            self.statusBar().showMessage(
                f"模型已切换: {resp.get('model', data['name'])} "
                f"({resp.get('class_count', '?')} 个类别)"
            )
        else:
            err = (resp or {}).get("error", "加载失败(超时或服务未连接)")
            QMessageBox.warning(self, "模型加载失败", err)
            self._load_models()  # 恢复列表

    def _toggle_run(self):
        if self.btn_run.text() == "暂停":
            resp = self.client.stop_service()
            if resp:
                self.btn_run.setText("继续")
        else:
            resp = self.client.start_service()
            if resp:
                self.btn_run.setText("暂停")

    # ---------------- 截图 / 记录 ----------------

    def _save_screenshot(self, ng: bool = False):
        if self._current_pix is None:
            QMessageBox.information(self, "提示", "还没有画面可保存")
            return
        out_dir = os.path.join(self.log_dir, "..", "screenshots")
        out_dir = os.path.abspath(out_dir)
        os.makedirs(out_dir, exist_ok=True)
        name = datetime.now().strftime("%Y%m%d_%H%M%S")
        if ng:
            name = "NG_" + name
        path = os.path.join(out_dir, name + ".png")
        self._current_pix.save(path)
        return path

    def _auto_save_ng(self, dets):
        now = time.time()
        if now - self._last_ng_save < 5.0:  # 限频:至少间隔 5 秒
            return
        has_ng = any(d.get("ng") for d in (dets.get("detections") or []))
        if not has_ng:
            return
        self._last_ng_save = now
        self._save_screenshot(ng=True)

    def _open_records(self):
        if self._records_win is None:
            self._records_win = RecordsWindow(self.log_dir, self)
        self._records_win.show()
        self._records_win.raise_()

    # ---------------- 界面刷新 ----------------

    def _on_conf_changed(self, value: int):
        conf = value / 100.0
        self.conf_label.setText(f"{conf:.2f}")
        self.client.send("set_params", {"conf": conf})  # 异步,不阻塞界面

    def _refresh(self):
        frame, seq, ts = self.client.latest_preview()
        dets = self.client.latest_detections()
        status = self.client.latest_status()

        if frame is None:
            if not self._have_frame:
                err = self.client.last_error()
                self.preview_label.setText(
                    f"正在连接服务... ({err or '无画面'})"
                )
            self.lbl_fps.setText("推理帧率: --.- FPS")
            self.statusBar().showMessage(
                f"未连接 ({self.client.last_error() or '无预览'})"
            )
            return
        self._have_frame = True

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
            # Preview is the full camera frame scaled to PREVIEW_W x PREVIEW_H
            # (same 3:2 aspect), so detection coordinates map linearly.
            sx = PREVIEW_W / dets["frame"]["w"]
            sy = PREVIEW_H / dets["frame"]["h"]
            for d in dets["detections"]:
                x1, y1, x2, y2 = d["xyxy"]
                x1p, y1p = x1 * sx, y1 * sy
                x2p, y2p = x2 * sx, y2 * sy
                is_ng = bool(d.get("ng"))
                if is_ng:
                    n_ng += 1
                color = QColor(255, 40, 40) if is_ng else QColor(40, 200, 80)
                painter.setPen(QPen(color, 3))
                painter.drawRect(int(x1p), int(y1p),
                                 int(x2p - x1p), int(y2p - y1p))
                label = f"{d.get('cls', '')} {d.get('conf', 0):.2f}"
                painter.setPen(QPen(QColor(0, 0, 0), 1))
                painter.drawText(int(x1p), max(12, int(y1p) - 4), label)
        painter.end()

        self._current_pix = pix
        self.preview_label.setPixmap(
            pix.scaled(self.preview_label.size(),
                       Qt.AspectRatioMode.KeepAspectRatio,
                       Qt.TransformationMode.SmoothTransformation)
        )

        # NG 自动截图(限频)
        if dets:
            self._auto_save_ng(dets)

        fps = (status or {}).get("fps", 0.0)
        frames = (status or {}).get("frame_count", 0)
        ng_total = (status or {}).get("ng_total", 0)
        model = (status or {}).get("model", "")
        n_dets = len(dets.get("detections", [])) if dets else 0
        self.lbl_fps.setText(f"推理帧率: {fps:.1f} FPS")
        # 颜色:>=10 正常(绿),1~10 偏低(橙),<1 停滞(红)
        color = "#2e7d32" if fps >= 10.0 else ("#e65100" if fps >= 1.0 else "#c62828")
        self.lbl_fps.setStyleSheet(
            "font-size: 14px; font-weight: bold; padding: 2px 10px;"
            f"border: 1px solid {color}; border-radius: 4px; color: {color};"
        )
        self.statusBar().showMessage(
            f"模型: {model} | fps={fps:.1f} 帧数={frames} "
            f"本帧目标={n_dets} 本帧NG={n_ng} 累计NG={ng_total} seq={seq}"
        )

    def closeEvent(self, event):
        self.client.stop()
        super().closeEvent(event)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--socket", default=SOCKET_PATH)
    ap.add_argument("--log-dir", default="out/records",
                    help="服务端检测记录目录(用于记录管理窗口)")
    ap.add_argument("--seconds", type=float, default=0,
                    help="auto-close after N seconds (smoke test)")
    args = ap.parse_args()

    from PyQt6.QtWidgets import QApplication
    app = QApplication(sys.argv)
    win = LiveViewer(socket_path=args.socket, log_dir=args.log_dir)
    win.show()
    if args.seconds > 0:
        QTimer.singleShot(int(args.seconds * 1000), app.quit)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
