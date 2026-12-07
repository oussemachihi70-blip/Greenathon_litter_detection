"""PySide6 main window: ESP32 AI Litter Detection.

All neural-network inference runs on the ESP32-S3. This window selects a JPG, sends it
through the background SerialWorker and displays the result returned by the board.
"""
from __future__ import annotations

import time
from pathlib import Path

from PIL import Image
from PySide6.QtCore import QMetaObject, QSettings, Qt, QThread, Signal
from PySide6.QtGui import QAction, QFont, QImage, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QDoubleSpinBox,
                               QFileDialog, QFormLayout, QGridLayout, QGroupBox, QHBoxLayout, QHeaderView,
                               QLabel, QMainWindow, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton,
                               QScrollArea, QSizePolicy, QSplitter, QTableWidget, QTableWidgetItem,
                               QTabWidget, QVBoxLayout, QWidget)

try:  # pragma: no cover
    from . import image_visualization as viz
    from . import protocol as P
    from .serial_client import BAUD_RATES, DEFAULT_BAUD, SerialWorker, list_ports
except ImportError:  # pragma: no cover
    import image_visualization as viz  # type: ignore
    import protocol as P  # type: ignore
    from serial_client import BAUD_RATES, DEFAULT_BAUD, SerialWorker, list_ports  # type: ignore

APP_TITLE = "ESP32 AI Litter Detection"


def pil_to_pixmap(image: Image.Image) -> QPixmap:
    rgb = image.convert("RGB")
    data = rgb.tobytes("raw", "RGB")
    qimg = QImage(data, rgb.width, rgb.height, rgb.width * 3, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(qimg.copy())


class ImageView(QLabel):
    """Shows a pixmap scaled to the available space, keeping the aspect ratio."""

    def __init__(self, placeholder: str):
        super().__init__(placeholder)
        self._placeholder = placeholder
        self._pixmap: QPixmap | None = None
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(320, 240)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setStyleSheet("QLabel { background: #1e1e1e; color: #9a9a9a; border: 1px solid #444; }")

    def set_image(self, image: Image.Image | None) -> None:
        self._pixmap = pil_to_pixmap(image) if image is not None else None
        self._refresh()

    def clear_image(self) -> None:
        self._pixmap = None
        self.setPixmap(QPixmap())
        self.setText(self._placeholder)

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        self._refresh()

    def _refresh(self) -> None:
        if self._pixmap is None:
            self.clear_image()
            return
        self.setPixmap(self._pixmap.scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                           Qt.TransformationMode.SmoothTransformation))


class MainWindow(QMainWindow):
    request_open = Signal(str, int)
    request_close = Signal()
    request_detect = Signal(object, float, bool)

    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_TITLE)
        self.resize(1400, 860)
        self.settings = QSettings("ESP32LitterDetection", "pc_app")
        self.device_info: P.DeviceInfo | None = None
        self.connected = False
        self.busy = False
        self.image_check: viz.JpegCheck | None = None
        self.original: Image.Image | None = None
        self.annotated: Image.Image | None = None
        self.result: P.DetectionResult | None = None
        self._detect_started = 0.0

        self._build_ui()
        self._start_worker()
        self.refresh_ports()
        self._update_state()

    # ------------------------------------------------------------------ UI construction
    def _build_ui(self) -> None:
        controls = QWidget()
        cl = QVBoxLayout(controls)

        # 1. connection
        g1 = QGroupBox("1. ESP32 connection")
        f1 = QGridLayout(g1)
        self.port_combo = QComboBox()
        self.port_combo.setMinimumWidth(220)
        self.refresh_btn = QPushButton("Refresh ports")
        self.baud_combo = QComboBox()
        for b in BAUD_RATES:
            self.baud_combo.addItem(str(b), b)
        saved_baud = int(self.settings.value("baud", DEFAULT_BAUD))
        self.baud_combo.setCurrentIndex(max(0, self.baud_combo.findData(saved_baud)))
        self.connect_btn = QPushButton("Connect")
        self.status_dot = QLabel("●")
        self.status_text = QLabel("Disconnected")
        self.device_label = QLabel("—")
        self.device_label.setWordWrap(True)
        self.device_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        f1.addWidget(QLabel("COM port"), 0, 0)
        f1.addWidget(self.port_combo, 0, 1)
        f1.addWidget(self.refresh_btn, 0, 2)
        f1.addWidget(QLabel("Baud rate"), 1, 0)
        f1.addWidget(self.baud_combo, 1, 1)
        f1.addWidget(self.connect_btn, 1, 2)
        status_row = QHBoxLayout()
        status_row.addWidget(self.status_dot)
        status_row.addWidget(self.status_text, 1)
        f1.addLayout(status_row, 2, 0, 1, 3)
        f1.addWidget(self.device_label, 3, 0, 1, 3)
        cl.addWidget(g1)

        # 2. image
        g2 = QGroupBox("2. Image")
        v2 = QVBoxLayout(g2)
        self.select_btn = QPushButton("Select JPG…")
        self.file_label = QLabel("No image selected")
        self.file_label.setWordWrap(True)
        self.convert_box = QCheckBox("Re-encode unsupported JPEGs (progressive, CMYK…) as baseline")
        self.convert_box.setChecked(True)
        v2.addWidget(self.select_btn)
        v2.addWidget(self.file_label)
        v2.addWidget(self.convert_box)
        cl.addWidget(g2)

        # 3. detection
        g3 = QGroupBox("3. Detection (runs on the ESP32)")
        v3 = QVBoxLayout(g3)
        form = QFormLayout()
        self.threshold_spin = QDoubleSpinBox()
        self.threshold_spin.setRange(0.05, 0.99)
        self.threshold_spin.setSingleStep(0.05)
        self.threshold_spin.setDecimals(2)
        self.threshold_spin.setValue(float(self.settings.value("threshold", 0.5)))
        self.threshold_spin.setToolTip("Litter probability threshold, applied on the ESP32. Re-run DETECT after changing it.")
        form.addRow("Threshold", self.threshold_spin)
        v3.addLayout(form)
        self.show_cells = QCheckBox("Show litter cells")
        self.show_regions = QCheckBox("Show approximate regions")
        self.show_labels = QCheckBox("Show confidence labels")
        self.show_heatmap = QCheckBox("Show probability heat map")
        self.show_grid = QCheckBox("Show grid")
        self.preview_box = QCheckBox("Ask the ESP32 for its model input (96×96 preview)")
        for cb, default in ((self.show_cells, True), (self.show_regions, True), (self.show_labels, True),
                            (self.show_heatmap, False), (self.show_grid, False), (self.preview_box, True)):
            cb.setChecked(default)
            v3.addWidget(cb)
        self.detect_btn = QPushButton("DETECT")
        self.detect_btn.setMinimumHeight(46)
        f = QFont()
        f.setPointSize(13)
        f.setBold(True)
        self.detect_btn.setFont(f)
        self.detect_btn.setStyleSheet("QPushButton:enabled { background: #2e7d32; color: white; }")
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.stage_label = QLabel("Idle")
        v3.addWidget(self.detect_btn)
        v3.addWidget(self.progress)
        v3.addWidget(self.stage_label)
        cl.addWidget(g3)

        row = QHBoxLayout()
        self.save_btn = QPushButton("Save annotated image…")
        self.clear_btn = QPushButton("Clear / reset")
        row.addWidget(self.save_btn)
        row.addWidget(self.clear_btn)
        cl.addLayout(row)
        cl.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(controls)
        scroll.setMinimumWidth(400)

        # images
        self.image_tabs = QTabWidget()
        self.original_view = ImageView("Select a JPG to preview it here")
        self.annotated_view = ImageView("The annotated result appears here after DETECT")
        self.preview_view = ImageView("Model input sent back by the ESP32 (enable the preview option)")
        self.image_tabs.addTab(self.original_view, "Original JPG")
        self.image_tabs.addTab(self.annotated_view, "Annotated result")
        self.image_tabs.addTab(self.preview_view, "Model input (ESP32)")

        # results + log
        self.result_tabs = QTabWidget()
        results = QWidget()
        rl = QHBoxLayout(results)
        summary = QGroupBox("Summary")
        self.summary_form = QFormLayout(summary)
        self.summary_labels: dict[str, QLabel] = {}
        for key in ("Litter cells", "Approx. regions", "Max confidence", "Threshold used", "Inference (ESP32)",
                    "Decode + resize (ESP32)", "Total on ESP32", "Transfer (USB)", "Image", "ESP32 status"):
            lab = QLabel("—")
            lab.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            self.summary_labels[key] = lab
            self.summary_form.addRow(key, lab)
        legend = QLabel(
            "<b>Legend</b><br><span style='color:#ff2828'>■</span> litter cell (probability ≥ threshold)<br>"
            "<span style='color:#ffd700'>□</span> approximate region = adjacent cells grouped by the ESP32 "
            "(not a bounding box predicted by the model)<br>Cells are 8×8 px of the model input, stretched "
            "back to the JPG size.")
        legend.setWordWrap(True)
        self.summary_form.addRow(legend)
        rl.addWidget(summary, 2)

        tables = QTabWidget()
        self.cells_table = self._make_table(["#", "Grid x", "Grid y", "Litter p", "Background p",
                                             "Center (px)", "Cell area (px)"])
        self.regions_table = self._make_table(["Region", "Material", "Cells", "Max p", "Mean p", "Centroid (px)",
                                               "Approx. area (px)", "Grid span"])
        tables.addTab(self.cells_table, "Detected cells")
        tables.addTab(self.regions_table, "Approximate regions")
        rl.addWidget(tables, 3)
        self.result_tabs.addTab(results, "Results")
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(5000)
        self.result_tabs.addTab(self.log_view, "Log")

        right = QSplitter(Qt.Orientation.Vertical)
        right.addWidget(self.image_tabs)
        right.addWidget(self.result_tabs)
        right.setStretchFactor(0, 3)
        right.setStretchFactor(1, 2)
        main = QSplitter(Qt.Orientation.Horizontal)
        main.addWidget(scroll)
        main.addWidget(right)
        main.setStretchFactor(1, 1)
        self.setCentralWidget(main)
        self.statusBar().showMessage("Ready")

        quit_action = QAction("Quit", self)
        quit_action.triggered.connect(self.close)
        self.menuBar().addMenu("&File").addAction(quit_action)

        # signals
        self.refresh_btn.clicked.connect(self.refresh_ports)
        self.connect_btn.clicked.connect(self.toggle_connection)
        self.select_btn.clicked.connect(self.select_image)
        self.detect_btn.clicked.connect(self.detect)
        self.save_btn.clicked.connect(self.save_annotated)
        self.clear_btn.clicked.connect(self.clear_reset)
        for cb in (self.show_cells, self.show_regions, self.show_labels, self.show_heatmap, self.show_grid):
            cb.toggled.connect(self._redraw)

    @staticmethod
    def _make_table(headers: list[str]) -> QTableWidget:
        t = QTableWidget(0, len(headers))
        t.setHorizontalHeaderLabels(headers)
        t.verticalHeader().setVisible(False)
        t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        t.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        t.horizontalHeader().setStretchLastSection(True)
        t.setSortingEnabled(True)
        return t

    # ------------------------------------------------------------------ worker thread
    def _start_worker(self) -> None:
        self.thread = QThread(self)
        self.worker = SerialWorker()
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.setup)
        self.request_open.connect(self.worker.open_port)
        self.request_close.connect(self.worker.close_port)
        self.request_detect.connect(self.worker.run_detection)
        self.worker.connected.connect(self.on_connected)
        self.worker.disconnected.connect(self.on_disconnected)
        self.worker.progress.connect(self.on_progress)
        self.worker.result_ready.connect(self.on_result)
        self.worker.failed.connect(self.on_failed)
        self.worker.log_message.connect(self.log)
        self.worker.busy_changed.connect(self.on_busy)
        self.thread.start()

    # ------------------------------------------------------------------ actions
    def log(self, text: str) -> None:
        self.log_view.appendPlainText(f"{time.strftime('%H:%M:%S')}  {text}")

    def refresh_ports(self) -> None:
        current = self.port_combo.currentData() or self.settings.value("port", "")
        self.port_combo.clear()
        ports = list_ports()
        for p in ports:
            self.port_combo.addItem(p.label, p.device)
        if not ports:
            self.port_combo.addItem("No serial port found", None)
        idx = self.port_combo.findData(current)
        if idx >= 0:
            self.port_combo.setCurrentIndex(idx)
        self.log(f"Found {len(ports)} serial port(s)" + (": " + ", ".join(p.device for p in ports) if ports else ""))
        self._update_state()

    def toggle_connection(self) -> None:
        if self.connected:
            self.request_close.emit()
            return
        port = self.port_combo.currentData()
        if not port:
            self.on_failed("No COM port", "Connect the ESP32-S3 with a USB data cable, then click 'Refresh ports'.")
            return
        baud = int(self.baud_combo.currentData())
        self.settings.setValue("port", port)
        self.settings.setValue("baud", baud)
        self._set_status("#f0a000", f"Connecting to {port}…")
        self.request_open.emit(port, baud)

    def select_image(self) -> None:
        start = self.settings.value("last_dir", str(Path.home()))
        path, _ = QFileDialog.getOpenFileName(self, "Select a JPG image", start,
                                              "JPEG images (*.jpg *.jpeg *.JPG *.JPEG)")
        if path:
            self.load_image(path)

    def load_image(self, path: str) -> bool:
        max_bytes = self.device_info.max_jpeg_bytes if self.device_info else None
        chk = viz.check_jpeg(path, max_bytes=max_bytes)
        if not chk.ok:
            self.on_failed("Unsupported image", "\n".join(chk.errors))
            return False
        try:
            self.original = viz.load_image(path)
        except Exception as exc:  # noqa: BLE001
            self.on_failed("Cannot open image", str(exc))
            return False
        self.settings.setValue("last_dir", str(Path(path).parent))
        self.image_check = chk
        self._clear_result()
        self.original_view.set_image(self.original)
        self.image_tabs.setCurrentWidget(self.original_view)
        info = (f"<b>{Path(path).name}</b><br>{chk.width}×{chk.height} px, {chk.size_bytes / 1024:.0f} KB, "
                f"{chk.jpeg_type} JPEG ({chk.mode})")
        if chk.warnings:
            info += "<br><span style='color:#c77700'>⚠ " + "<br>⚠ ".join(chk.warnings) + "</span>"
        self.file_label.setText(info)
        for w in chk.warnings:
            self.log(f"Warning: {w}")
        self.log(f"Selected {path}")
        self._update_state()
        return True

    def detect(self) -> None:
        if not (self.connected and self.image_check):
            return
        try:
            data, note = viz.jpeg_bytes_for_device(self.image_check, self.convert_box.isChecked())
        except ValueError as exc:
            self.on_failed("Cannot send this JPEG", str(exc))
            return
        if note:
            self.log(note)
        if self.device_info and len(data) > self.device_info.max_jpeg_bytes:
            self.on_failed("Image too large", f"{len(data) / 1e6:.2f} MB > ESP32 limit "
                                              f"{self.device_info.max_jpeg_bytes / 1e6:.2f} MB")
            return
        self.settings.setValue("threshold", self.threshold_spin.value())
        self._clear_result()
        self._detect_started = time.monotonic()
        self.log(f"DETECT: sending {len(data)} bytes, threshold {self.threshold_spin.value():.2f}")
        self.request_detect.emit(data, float(self.threshold_spin.value()), self.preview_box.isChecked())

    def save_annotated(self) -> None:
        if self.annotated is None:
            return
        default = str(Path(self.settings.value("last_dir", str(Path.home()))) /
                      (Path(self.image_check.path).stem + "_litter.png"))
        path, _ = QFileDialog.getSaveFileName(self, "Save annotated image", default,
                                              "PNG image (*.png);;JPEG image (*.jpg *.jpeg)")
        if path:
            saved = viz.save_image(self.annotated, path)
            self.log(f"Saved annotated image to {saved}")
            self.statusBar().showMessage(f"Saved {saved}", 5000)

    def clear_reset(self) -> None:
        if self.busy:
            self.worker.cancel()   # thread-safe, aborts the transfer
            self.log("Cancelling…")
            return
        self.image_check = None
        self.original = None
        self.original_view.clear_image()
        self.file_label.setText("No image selected")
        self._clear_result()
        self.progress.setValue(0)
        self.stage_label.setText("Idle")
        self._update_state()

    # ------------------------------------------------------------------ worker callbacks
    def on_connected(self, info: P.DeviceInfo) -> None:
        self.connected = True
        self.device_info = info
        ok_color = "#2e7d32" if info.model_ok else "#c62828"
        self._set_status(ok_color, "Connected — model ready" if info.model_ok else "Connected — MODEL NOT READY")
        self.device_label.setText(
            f"Firmware {info.firmware_version}, protocol v{info.protocol_version}<br>"
            f"Model input {info.input_size}×{info.input_size}×{info.input_channels}, grid {info.grid_size}×{info.grid_size}<br>"
            f"INT8 in: scale {info.input_scale:g}, zp {info.input_zero_point} · out: scale {info.output_scale:g}, "
            f"zp {info.output_zero_point}<br>Arena {info.arena_used / 1024:.0f}/{info.arena_size / 1024:.0f} KB · "
            f"PSRAM free {info.psram_free / 1e6:.1f}/{info.psram_total / 1e6:.1f} MB · heap free {info.heap_free / 1024:.0f} KB<br>"
            f"Max JPG {info.max_jpeg_bytes / 1e6:.1f} MB · Status: {info.status_text}")
        if self.threshold_spin.value() <= 0:
            self.threshold_spin.setValue(info.default_threshold)
        self.summary_labels["ESP32 status"].setText(info.status_text)
        self.log(f"Connected: firmware {info.firmware_version}, {info.status_text}")
        if not info.model_ok:
            self.on_failed("Model not ready", f"The ESP32 reports: {info.status_text}")
        self._update_state()

    def on_disconnected(self, reason: str) -> None:
        self.connected = False
        self.device_info = None
        self._set_status("#9e9e9e" if not reason else "#c62828", "Disconnected" + (f" ({reason.splitlines()[0]})" if reason else ""))
        self.device_label.setText("—")
        self.log("Disconnected" + (f": {reason}" if reason else ""))
        self._update_state()

    def on_progress(self, text: str, pct: int) -> None:
        self.progress.setValue(pct)
        self.stage_label.setText(text)

    def on_busy(self, busy: bool) -> None:
        self.busy = busy
        self._update_state()

    def on_failed(self, title: str, message: str) -> None:
        self.log(f"ERROR – {title}: {message}")
        self.stage_label.setText(f"Error: {title}")
        self.statusBar().showMessage(f"{title}: {message.splitlines()[0]}", 8000)
        if not getattr(self, "_quiet_errors", False):
            QMessageBox.warning(self, title, message)

    def on_result(self, result: P.DetectionResult) -> None:
        self.result = result
        pc_ms = (time.monotonic() - self._detect_started) * 1000
        s = self.summary_labels
        s["Litter cells"].setText(f"<b>{len(result.cells)}</b> of {result.grid_size ** 2}")
        mats = sorted({g.material for g in result.regions if getattr(g, "material", "")})
        s["Approx. regions"].setText(str(len(result.regions)) + (f" — {', '.join(mats)}" if mats else ""))
        s["Max confidence"].setText(f"{result.max_litter_prob:.3f}")
        s["Threshold used"].setText(f"{result.threshold:.2f}")
        s["Inference (ESP32)"].setText(f"<b>{result.inference_us / 1000:.2f} ms</b>")
        s["Decode + resize (ESP32)"].setText(f"{result.decode_us / 1000:.1f} ms (quantize {result.quantize_us / 1000:.2f} ms)")
        s["Total on ESP32"].setText(f"{result.total_ms} ms")
        transfer = getattr(result, "transfer_s", None)
        s["Transfer (USB)"].setText(f"{transfer:.2f} s" if transfer is not None else "—")
        scale = f", decoded at 1/{1 << result.jpeg_scale_shift}" if result.jpeg_scale_shift else ""
        prog = " (progressive: DC-only decode)" if result.progressive else ""
        s["Image"].setText(f"{result.jpeg_width}×{result.jpeg_height}{scale}{prog} → {result.input_size}×{result.input_size}")
        self._fill_tables(result)
        if result.preview is not None:
            pv = Image.frombytes("RGB", (result.preview.width, result.preview.height), result.preview.rgb)
            self.preview_view.set_image(pv.resize((pv.width * 4, pv.height * 4), Image.Resampling.NEAREST))
        self._redraw()
        self.image_tabs.setCurrentWidget(self.annotated_view)
        self.stage_label.setText(f"Done: {len(result.cells)} litter cell(s) in {pc_ms / 1000:.1f} s")
        self.log(f"RESULT: {len(result.cells)} cell(s), {len(result.regions)} region(s), max p "
                 f"{result.max_litter_prob:.3f}, inference {result.inference_us / 1000:.2f} ms, "
                 f"ESP32 total {result.total_ms} ms")
        self._update_state()

    # ------------------------------------------------------------------ helpers
    def _fill_tables(self, r: P.DetectionResult) -> None:
        def item(value) -> QTableWidgetItem:
            it = QTableWidgetItem()
            it.setData(Qt.ItemDataRole.DisplayRole, value)   # numbers sort numerically
            return it

        self.cells_table.setSortingEnabled(False)
        self.cells_table.setRowCount(len(r.cells))
        for i, c in enumerate(r.cells):
            vals = [item(i + 1), item(c.gx), item(c.gy), item(round(c.p_litter, 3)), item(round(c.p_background, 3)),
                    item(f"({c.cx}, {c.cy})"), item(f"({c.x0},{c.y0})–({c.x1},{c.y1})")]
            for j, it in enumerate(vals):
                self.cells_table.setItem(i, j, it)
        self.cells_table.setSortingEnabled(True)
        self.regions_table.setSortingEnabled(False)
        self.regions_table.setRowCount(len(r.regions))
        for i, g in enumerate(r.regions):
            mat = f"{g.material} ({g.material_share:.0%})" if getattr(g, "material", "") else "—"
            vals = [item(i + 1), item(mat), item(g.n_cells), item(round(g.max_p, 3)), item(round(g.mean_p, 3)),
                    item(f"({g.centroid_x:.0f}, {g.centroid_y:.0f})"), item(f"({g.x0},{g.y0})–({g.x1},{g.y1})"),
                    item(f"x {g.gx0}–{g.gx1}, y {g.gy0}–{g.gy1}")]
            for j, it in enumerate(vals):
                self.regions_table.setItem(i, j, it)
        self.regions_table.setSortingEnabled(True)

    def _redraw(self) -> None:
        if self.result is None or self.original is None:
            return
        self.annotated = viz.annotate(self.original, self.result, show_cells=self.show_cells.isChecked(),
                                      show_regions=self.show_regions.isChecked(),
                                      show_labels=self.show_labels.isChecked(),
                                      show_heatmap=self.show_heatmap.isChecked(),
                                      show_grid=self.show_grid.isChecked())
        self.annotated_view.set_image(self.annotated)
        self._update_state()

    def _clear_result(self) -> None:
        self.result = None
        self.annotated = None
        self.annotated_view.clear_image()
        self.preview_view.clear_image()
        for key, lab in self.summary_labels.items():
            if key != "ESP32 status":
                lab.setText("—")
        self.cells_table.setRowCount(0)
        self.regions_table.setRowCount(0)

    def _set_status(self, color: str, text: str) -> None:
        self.status_dot.setStyleSheet(f"color: {color}; font-size: 18px;")
        self.status_text.setText(text)

    def _update_state(self) -> None:
        idle = not self.busy
        self.connect_btn.setText("Disconnect" if self.connected else "Connect")
        self.connect_btn.setEnabled(idle)
        self.port_combo.setEnabled(idle and not self.connected)
        self.baud_combo.setEnabled(idle and not self.connected)
        self.refresh_btn.setEnabled(idle and not self.connected)
        self.select_btn.setEnabled(idle)
        model_ok = bool(self.device_info and self.device_info.model_ok)
        self.detect_btn.setEnabled(idle and self.connected and model_ok and self.image_check is not None)
        self.save_btn.setEnabled(idle and self.annotated is not None)
        self.clear_btn.setText("Cancel" if self.busy else "Clear / reset")

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API
        self.worker.cancel()
        # Blocking: the worker closes the port before the thread stops.
        QMetaObject.invokeMethod(self.worker, "shutdown", Qt.ConnectionType.BlockingQueuedConnection)
        self.thread.quit()
        self.thread.wait(3000)
        super().closeEvent(event)


def run() -> int:
    app = QApplication.instance() or QApplication([])
    app.setApplicationName(APP_TITLE)
    win = MainWindow()
    win.show()
    return app.exec()
