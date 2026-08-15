#!/usr/bin/env python
"""检测记录管理窗口(PyQt6)。

读取服务端落盘的 JSONL 记录(out/records/detections-YYYYMMDD.jsonl),
展示历史检测结果、NG 统计,支持按模型/时间过滤,适合非技术用户日常查看。
"""

import json
import os
import subprocess
import sys
from datetime import datetime, timedelta

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

MAX_RECORDS = 2000
TAIL_BYTES = 4 * 1024 * 1024  # per file, read only the newest tail


def tail_jsonl(path: str, max_bytes: int = TAIL_BYTES):
    """Return the newest JSON objects from a JSONL file (tail read)."""
    out = []
    try:
        size = os.path.getsize(path)
        if size == 0:
            return out
        start = max(0, size - max_bytes)
        with open(path, "rb") as f:
            f.seek(start)
            data = f.read().decode("utf-8", "replace")
        lines = data.splitlines()
        if start > 0 and lines and not lines[0].lstrip().startswith("{"):
            lines = lines[1:]  # drop partial first line from the tail window
        for ln in lines:
            ln = ln.strip()
            if not ln:
                continue
            try:
                out.append(json.loads(ln))
            except json.JSONDecodeError:
                continue
    except OSError:
        pass
    return out


def load_records(log_dir: str):
    """All records from the newest log files, newest first (capped)."""
    records = []
    if not os.path.isdir(log_dir):
        return records
    for fn in sorted(os.listdir(log_dir)):
        if fn.startswith("detections-") and fn.endswith(".jsonl"):
            records.extend(tail_jsonl(os.path.join(log_dir, fn)))
    records.sort(key=lambda r: r.get("ts", ""), reverse=True)
    return records[:MAX_RECORDS]


def summary_of(dets):
    """'3631×2, 3631NG×1' style summary, or '无目标'."""
    if not dets:
        return "无目标"
    counts = {}
    for d in dets:
        counts[d.get("cls", "?")] = counts.get(d.get("cls", "?"), 0) + 1
    return ", ".join(f"{k}×{v}" for k, v in sorted(counts.items()))


class RecordDetailDialog(QDialog):
    def __init__(self, rec: dict, parent=None):
        super().__init__(parent)
        self.setWindowTitle("检测详情")
        self.resize(560, 360)
        lay = QVBoxLayout(self)
        info = (
            f"时间: {rec.get('ts', '')}\n"
            f"模型: {rec.get('model', '')}   置信度阈值: {rec.get('conf', '')}\n"
            f"结果: {'NG' if rec.get('ng') else 'OK'}"
        )
        lay.addWidget(QLabel(info))
        dets = rec.get("detections") or []
        if dets:
            rows = []
            for d in dets:
                x1, y1, x2, y2 = d.get("xyxy", [0, 0, 0, 0])
                rows.append(
                    f"{d.get('cls', '?')}  conf={d.get('conf', 0):.3f}  "
                    f"框=[{x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f}]"
                )
            lay.addWidget(QLabel("\n".join(rows)))
        else:
            lay.addWidget(QLabel("该帧没有检测到目标"))
        close = QPushButton("关闭")
        close.clicked.connect(self.accept)
        lay.addWidget(close, alignment=Qt.AlignmentFlag.AlignRight)


class RecordsWindow(QMainWindow):
    """历史检测结果管理窗口。"""

    def __init__(self, log_dir: str, parent=None):
        super().__init__(parent)
        self.log_dir = log_dir
        self.setWindowTitle("检测记录管理")
        self.resize(980, 620)

        central = QWidget()
        self.setCentralWidget(central)
        lay = QVBoxLayout(central)

        # 统计区
        self.lbl_stats = QLabel("加载中...")
        self.lbl_stats.setStyleSheet(
            "font-size: 14px; padding: 6px; background: #f2f2f2;"
        )
        lay.addWidget(self.lbl_stats)

        # 过滤区
        filters = QHBoxLayout()
        filters.addWidget(QLabel("只看 NG:"))
        self.chk_ng = QCheckBox()
        self.chk_ng.stateChanged.connect(self._on_filter)
        filters.addWidget(self.chk_ng)
        filters.addWidget(QLabel("模型:"))
        self.combo_model = QComboBox()
        self.combo_model.addItem("全部")
        self.combo_model.currentIndexChanged.connect(self._on_filter)
        filters.addWidget(self.combo_model)
        filters.addWidget(QLabel("时间:"))
        self.combo_time = QComboBox()
        self.combo_time.addItems(["全部", "今天", "最近 1 小时"])
        self.combo_time.currentIndexChanged.connect(self._on_filter)
        filters.addWidget(self.combo_time)
        filters.addStretch(1)
        btn_refresh = QPushButton("刷新")
        btn_refresh.clicked.connect(self.refresh)
        filters.addWidget(btn_refresh)
        btn_open = QPushButton("打开日志目录")
        btn_open.clicked.connect(self._open_dir)
        filters.addWidget(btn_open)
        lay.addLayout(filters)

        # 记录表
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(
            ["时间", "模型", "结果", "目标数", "目标详情"]
        )
        self.table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(
            QTableWidget.SelectionBehavior.SelectRows
        )
        self.table.doubleClicked.connect(self._show_detail)
        lay.addWidget(self.table)

        self._timer = QTimer(self)
        self._timer.timeout.connect(self.refresh)
        self._timer.start(2000)  # 自动刷新
        self.refresh()

    def _on_filter(self, *_):
        self.refresh()

    def _open_dir(self):
        if os.path.isdir(self.log_dir):
            subprocess.Popen(["xdg-open", self.log_dir])
        else:
            QMessageBox.information(self, "提示", f"日志目录不存在:\n{self.log_dir}")

    def _show_detail(self, *_):
        row = self.table.currentRow()
        if 0 <= row < len(self._visible):
            RecordDetailDialog(self._visible[row], self).exec()

    def refresh(self):
        records = load_records(self.log_dir)
        # 模型过滤列表
        models = sorted({r.get("model", "?") for r in records})
        if models:
            cur = self.combo_model.currentText()
            self.combo_model.blockSignals(True)
            self.combo_model.clear()
            self.combo_model.addItem("全部")
            self.combo_model.addItems(models)
            idx = self.combo_model.findText(cur)
            self.combo_model.setCurrentIndex(max(0, idx))
            self.combo_model.blockSignals(False)

        model_filter = self.combo_model.currentText()
        time_filter = self.combo_time.currentIndex()  # 0 all, 1 today, 2 1h
        now = datetime.now()
        today = now.date().isoformat()
        one_hour_ago = (now - timedelta(hours=1)).isoformat()

        visible = []
        for r in records:
            ts = r.get("ts", "")
            if self.chk_ng.isChecked() and not r.get("ng"):
                continue
            if model_filter != "全部" and r.get("model") != model_filter:
                continue
            if time_filter == 1 and not ts.startswith(today):
                continue
            if time_filter == 2 and ts < one_hour_ago:
                continue
            visible.append(r)
        self._visible = visible

        total_recs = len(records)
        total_dets = sum(r.get("dets", 0) for r in records)
        ng_recs = sum(1 for r in records if r.get("ng"))
        ng_dets = sum(
            sum(1 for d in (r.get("detections") or []) if d.get("ng"))
            for r in records
        )
        self.lbl_stats.setText(
            f"记录数: {total_recs}   |   检测目标: {total_dets}   |   "
            f"NG 记录: {ng_recs}   |   NG 目标: {ng_dets}   |   "
            f"日志目录: {self.log_dir}   |   显示: {len(visible)} 条"
        )

        self.table.setRowCount(len(visible))
        for i, r in enumerate(visible):
            ts = r.get("ts", "")
            model = r.get("model", "?")
            ng = bool(r.get("ng"))
            dets = r.get("detections") or []
            cells = [
                ts,
                model,
                "NG" if ng else "OK",
                str(r.get("dets", len(dets))),
                summary_of(dets),
            ]
            for c, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if c == 2:
                    item.setForeground(
                        Qt.GlobalColor.red if ng else Qt.GlobalColor.darkGreen
                    )
                self.table.setItem(i, c, item)


if __name__ == "__main__":
    from PyQt6.QtWidgets import QApplication

    app = QApplication(sys.argv)
    log_dir = sys.argv[1] if len(sys.argv) > 1 else "out/records"
    win = RecordsWindow(log_dir)
    win.show()
    sys.exit(app.exec())
