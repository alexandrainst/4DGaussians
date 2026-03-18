from __future__ import annotations

from dataclasses import replace

import numpy as np

from viewer.session import ViewerCameraState


class OrbitCameraController:
    def __init__(self, state: ViewerCameraState):
        self.state = state

    def set_state(self, state: ViewerCameraState) -> None:
        self.state = state

    def orbit(self, delta_x: float, delta_y: float) -> ViewerCameraState:
        yaw = self.state.yaw - delta_x * 0.01
        pitch = np.clip(self.state.pitch - delta_y * 0.01, -1.45, 1.45)
        self.state = replace(self.state, yaw=float(yaw), pitch=float(pitch))
        return self.state

    def zoom(self, delta: float) -> ViewerCameraState:
        radius = max(0.05, self.state.radius * (0.9**delta))
        self.state = replace(self.state, radius=float(radius))
        return self.state

    def pan(self, delta_x: float, delta_y: float) -> ViewerCameraState:
        forward = np.array(
            [
                np.cos(self.state.pitch) * np.sin(self.state.yaw),
                np.sin(self.state.pitch),
                np.cos(self.state.pitch) * np.cos(self.state.yaw),
            ],
            dtype=np.float32,
        )
        up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        right = np.cross(up, forward)
        right /= np.linalg.norm(right) + 1e-8
        true_up = np.cross(forward, right)
        scale = self.state.radius * 0.0015
        target = self.state.target - right * delta_x * scale + true_up * delta_y * scale
        self.state = replace(self.state, target=target.astype(np.float32))
        return self.state

    def set_time(self, time_value: float) -> ViewerCameraState:
        self.state = replace(self.state, time=float(time_value))
        return self.state
