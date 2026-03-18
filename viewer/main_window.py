"""PySide6 main window for the local 4DGS viewer."""

# pyright: reportMissingImports=false

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction, QImage, QMouseEvent, QPixmap, QWheelEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from viewer.camera_controller import OrbitCameraController
from viewer.session import ViewerSession


class RenderLabel(QLabel):
    def __init__(self, parent: "ViewerMainWindow"):
        super().__init__()
        self.parent_window = parent
        self.setMinimumSize(parent.session.args.width, parent.session.args.height)
        self.setAlignment(Qt.AlignCenter)
        self.setMouseTracking(True)
        self._last_pos = None

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self._last_pos = event.position()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._last_pos is None:
            return
        delta = event.position() - self._last_pos
        if event.buttons() & Qt.LeftButton:
            if event.modifiers() & Qt.ShiftModifier:
                self.parent_window.pan_camera(delta.x(), delta.y())
            else:
                self.parent_window.orbit_camera(delta.x(), delta.y())
        elif event.buttons() & Qt.RightButton:
            self.parent_window.pan_camera(delta.x(), delta.y())
        self._last_pos = event.position()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._last_pos = None

    def wheelEvent(self, event: QWheelEvent) -> None:
        self.parent_window.zoom_camera(event.angleDelta().y() / 120.0)


class ViewerMainWindow(QMainWindow):
    def __init__(self, session: ViewerSession):
        super().__init__()
        self.session = session
        self.setWindowTitle("4DGaussians Viewer")

        default_split = session.list_splits()[0]
        self.current_split = default_split
        self.current_presets = session.list_presets(default_split)
        self.current_preset = self.current_presets[0]
        self.camera_controller = OrbitCameraController(
            session.get_default_camera_state(self.current_preset)
        )
        self.play_direction = 1.0

        central = QWidget(self)
        self.setCentralWidget(central)
        layout = QHBoxLayout(central)

        self.render_label = RenderLabel(self)
        layout.addWidget(self.render_label, stretch=1)

        side = QWidget(self)
        side_layout = QVBoxLayout(side)
        layout.addWidget(side)

        form = QFormLayout()
        side_layout.addLayout(form)

        self.split_combo = QComboBox()
        self.split_combo.addItems(session.list_splits())
        self.split_combo.currentTextChanged.connect(self.on_split_changed)
        form.addRow("Split", self.split_combo)

        self.camera_combo = QComboBox()
        self._populate_camera_combo()
        self.camera_combo.currentIndexChanged.connect(self.on_camera_changed)
        form.addRow("Camera", self.camera_combo)

        self.time_slider = QSlider(Qt.Horizontal)
        self.time_slider.setRange(0, 1000)
        self.time_slider.valueChanged.connect(self.on_time_changed)
        form.addRow("Time", self.time_slider)

        self.play_button = QPushButton("Play")
        self.play_button.clicked.connect(self.toggle_playback)
        form.addRow("Playback", self.play_button)

        self.ping_pong = QCheckBox()
        self.ping_pong.setChecked(True)
        form.addRow("Ping-pong", self.ping_pong)

        self.width_spin = QSpinBox()
        self.width_spin.setRange(320, 1920)
        self.width_spin.setValue(session.args.width)
        form.addRow("Width", self.width_spin)

        self.height_spin = QSpinBox()
        self.height_spin.setRange(240, 1080)
        self.height_spin.setValue(session.args.height)
        form.addRow("Height", self.height_spin)

        screenshot_button = QPushButton("Save Screenshot")
        screenshot_button.clicked.connect(self.save_screenshot)
        side_layout.addWidget(screenshot_button)

        self.status_label = QLabel("")
        side_layout.addWidget(self.status_label)
        side_layout.addStretch(1)

        self.playback_timer = QTimer(self)
        self.playback_timer.timeout.connect(self.advance_playback)
        self.playback_timer.setInterval(33)

        reset_action = QAction("Reset View", self)
        reset_action.triggered.connect(self.reset_camera)
        self.addAction(reset_action)
        reset_action.setShortcut("R")

        space_action = QAction("Play/Pause", self)
        space_action.triggered.connect(self.toggle_playback)
        self.addAction(space_action)
        space_action.setShortcut("Space")

        self._sync_time_slider(self.current_preset.camera.time)
        self.render_current_view()

    def _populate_camera_combo(self) -> None:
        self.camera_combo.blockSignals(True)
        self.camera_combo.clear()
        for preset in self.current_presets:
            self.camera_combo.addItem(preset.label)
        self.camera_combo.blockSignals(False)

    def on_split_changed(self, split: str) -> None:
        self.current_split = split
        self.current_presets = self.session.list_presets(split)
        self.current_preset = self.current_presets[0]
        self._populate_camera_combo()
        self.camera_controller.set_state(
            self.session.get_default_camera_state(self.current_preset)
        )
        self._sync_time_slider(self.current_preset.camera.time)
        self.render_current_view()

    def on_camera_changed(self, index: int) -> None:
        if index < 0:
            return
        self.current_preset = self.current_presets[index]
        self.camera_controller.set_state(
            self.session.get_default_camera_state(self.current_preset)
        )
        self._sync_time_slider(self.current_preset.camera.time)
        self.render_current_view()

    def on_time_changed(self, _: int) -> None:
        if self.current_presets:
            time_value = self._slider_to_time(self.time_slider.value())
            self.camera_controller.set_time(time_value)
            self.render_current_view()

    def toggle_playback(self) -> None:
        if self.playback_timer.isActive():
            self.playback_timer.stop()
            self.play_button.setText("Play")
        else:
            self.playback_timer.start()
            self.play_button.setText("Pause")

    def advance_playback(self) -> None:
        value = self.time_slider.value() + int(4 * self.play_direction)
        if value >= self.time_slider.maximum():
            if self.ping_pong.isChecked():
                self.play_direction = -1.0
                value = self.time_slider.maximum()
            else:
                value = self.time_slider.minimum()
        elif value <= self.time_slider.minimum():
            if self.ping_pong.isChecked():
                self.play_direction = 1.0
                value = self.time_slider.minimum()
            else:
                value = self.time_slider.maximum()
        self.time_slider.setValue(value)

    def orbit_camera(self, dx: float, dy: float) -> None:
        self.camera_controller.orbit(dx, dy)
        self.render_current_view()

    def pan_camera(self, dx: float, dy: float) -> None:
        self.camera_controller.pan(dx, dy)
        self.render_current_view()

    def zoom_camera(self, delta: float) -> None:
        self.camera_controller.zoom(delta)
        self.render_current_view()

    def reset_camera(self) -> None:
        self.camera_controller.set_state(
            self.session.get_default_camera_state(self.current_preset)
        )
        self._sync_time_slider(self.current_preset.camera.time)
        self.render_current_view()

    def render_current_view(self) -> None:
        state = self.camera_controller.state
        image = self.session.render_free_camera(
            state, self.width_spin.value(), self.height_spin.value()
        )
        self.render_label.setPixmap(self._to_pixmap(image))
        self.status_label.setText(
            f"time={state.time:.3f} radius={state.radius:.2f} yaw={state.yaw:.2f} pitch={state.pitch:.2f}"
        )

    def save_screenshot(self) -> None:
        pixmap = self.render_label.pixmap()
        if pixmap is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Screenshot", "viewer.png", "PNG (*.png)"
        )
        if path:
            pixmap.save(path)

    def _sync_time_slider(self, time_value: float) -> None:
        self.time_slider.blockSignals(True)
        self.time_slider.setValue(self._time_to_slider(float(time_value)))
        self.time_slider.blockSignals(False)
        self.camera_controller.set_time(float(time_value))

    def _time_to_slider(self, time_value: float) -> int:
        time_min, time_max = self.session.get_time_range()
        if time_max <= time_min:
            return 0
        progress = (time_value - time_min) / (time_max - time_min)
        return int(np.clip(progress, 0.0, 1.0) * self.time_slider.maximum())

    def _slider_to_time(self, slider_value: int) -> float:
        time_min, time_max = self.session.get_time_range()
        progress = slider_value / max(self.time_slider.maximum(), 1)
        return float(time_min + progress * (time_max - time_min))

    @staticmethod
    def _to_pixmap(image: np.ndarray) -> QPixmap:
        height, width, _ = image.shape
        bytes_per_line = image.strides[0]
        qimage = QImage(image.data, width, height, bytes_per_line, QImage.Format_RGB888)
        return QPixmap.fromImage(qimage.copy())
