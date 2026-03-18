"""Runtime session and camera utilities for the custom local viewer."""

# pyright: reportMissingImports=false

from __future__ import annotations

from argparse import ArgumentParser, Namespace
from dataclasses import dataclass
from typing import Any, Iterable, cast

import numpy as np
import torch

from arguments import ModelHiddenParams, ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import GaussianModel, render
from scene import Scene
from scene.cameras import MiniCam
from utils.config_utils import load_config
from utils.general_utils import safe_state
from utils.graphics_utils import getProjectionMatrix
from utils.params_utils import merge_hparams


@dataclass(frozen=True)
class CameraPreset:
    split: str
    index: int
    label: str
    camera: Any


@dataclass
class ViewerCameraState:
    target: np.ndarray
    radius: float
    yaw: float
    pitch: float
    fov_y: float
    time: float
    znear: float = 0.01
    zfar: float = 100.0


def build_viewer_args(argv: list[str] | None = None) -> Namespace:
    parser = ArgumentParser(description="Local viewer for trained 4D Gaussian scenes")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    hyperparam = ModelHiddenParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--configs", type=str)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)

    args = get_combined_args(parser) if argv is None else parser.parse_args(argv)
    if getattr(args, "configs", None):
        config = load_config(args.configs)
        args = merge_hparams(args, config)
    safe_state(getattr(args, "quiet", False))

    setattr(args, "_model_group", model)
    setattr(args, "_pipeline_group", pipeline)
    setattr(args, "_hyper_group", hyperparam)
    return args


class ViewerSession:
    def __init__(self, args: Namespace):
        self.args = args
        model_group = cast(ModelParams, getattr(args, "_model_group"))
        pipeline_group = cast(PipelineParams, getattr(args, "_pipeline_group"))
        hyper_group = cast(ModelHiddenParams, getattr(args, "_hyper_group"))

        self.dataset = cast(Any, model_group.extract(args))
        self.pipeline = cast(Any, pipeline_group.extract(args))
        self.hyper = hyper_group.extract(args)
        self.gaussians = GaussianModel(self.dataset.sh_degree, self.hyper)
        self.scene = Scene(
            self.dataset, self.gaussians, load_iteration=args.iteration, shuffle=False
        )
        self.dataset_type = self.scene.dataset_type
        self.time_min = 0.0
        self.time_max = (
            float(self.scene.maxtime) if float(self.scene.maxtime) > 0 else 1.0
        )
        bg_color = [1, 1, 1] if self.dataset.white_background else [0, 0, 0]
        self.background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
        self._camera_presets = self._build_camera_presets()

    def _build_camera_presets(self) -> dict[str, list[CameraPreset]]:
        presets: dict[str, list[CameraPreset]] = {}
        for split_name, getter in (
            ("train", self.scene.getTrainCameras),
            ("test", self.scene.getTestCameras),
            ("video", self.scene.getVideoCameras),
        ):
            dataset = getter()
            split_presets: list[CameraPreset] = []
            for index in range(len(dataset)):
                camera = dataset[index]
                split_presets.append(
                    CameraPreset(
                        split=split_name,
                        index=index,
                        label=f"{split_name}:{index:04d} t={float(camera.time):.3f}",
                        camera=camera,
                    )
                )
            presets[split_name] = split_presets
        return presets

    def list_splits(self) -> list[str]:
        return [split for split, cameras in self._camera_presets.items() if cameras]

    def list_presets(self, split: str) -> list[CameraPreset]:
        return self._camera_presets.get(split, [])

    def get_preset(self, split: str, index: int) -> CameraPreset:
        return self._camera_presets[split][index]

    def get_time_range(self) -> tuple[float, float]:
        return self.time_min, self.time_max

    def get_default_camera_state(
        self, preset: CameraPreset | None = None
    ) -> ViewerCameraState:
        if preset is None:
            presets = (
                self.list_presets("video")
                or self.list_presets("train")
                or self.list_presets("test")
            )
            if not presets:
                raise ValueError("No camera presets available")
            preset = presets[0]

        camera = preset.camera
        camera_center = camera.camera_center.detach().cpu().numpy().astype(np.float32)
        target = self._default_target()
        offset = camera_center - target
        radius = float(np.linalg.norm(offset))
        if radius < 1e-5:
            radius = max(float(self.scene.cameras_extent), 1.0)
            offset = np.array([0.0, 0.0, radius], dtype=np.float32)

        yaw = float(np.arctan2(offset[0], offset[2]))
        horizontal = float(np.linalg.norm(offset[[0, 2]]))
        pitch = float(np.arctan2(offset[1], horizontal))
        return ViewerCameraState(
            target=target,
            radius=radius,
            yaw=yaw,
            pitch=pitch,
            fov_y=float(camera.FoVy),
            time=float(camera.time),
            znear=float(camera.znear),
            zfar=float(camera.zfar),
        )

    def _default_target(self) -> np.ndarray:
        xyz = (
            self.gaussians.get_xyz.detach().mean(dim=0).cpu().numpy().astype(np.float32)
        )
        return xyz

    def render_preset(self, preset: CameraPreset) -> np.ndarray:
        return self._render_camera(preset.camera)

    def render_free_camera(
        self, state: ViewerCameraState, width: int, height: int
    ) -> np.ndarray:
        camera = self._build_minicam(state, width, height)
        return self._render_camera(camera)

    def _render_camera(self, camera: Any) -> np.ndarray:
        with torch.no_grad():
            rendering = render(
                camera,
                self.gaussians,
                self.pipeline,
                self.background,
                stage="fine",
                cam_type=self.dataset_type,
            )["render"]
        image = (
            torch.clamp(rendering, min=0.0, max=1.0)
            .mul(255)
            .byte()
            .permute(1, 2, 0)
            .contiguous()
            .cpu()
            .numpy()
        )
        return image

    def _build_minicam(
        self, state: ViewerCameraState, width: int, height: int
    ) -> MiniCam:
        forward = np.array(
            [
                np.cos(state.pitch) * np.sin(state.yaw),
                np.sin(state.pitch),
                np.cos(state.pitch) * np.cos(state.yaw),
            ],
            dtype=np.float32,
        )
        camera_center = state.target + state.radius * forward
        world_view_transform = self._look_at(camera_center, state.target)
        projection = (
            getProjectionMatrix(
                znear=state.znear,
                zfar=state.zfar,
                fovX=self._fovx_from_fovy(state.fov_y, width, height),
                fovY=state.fov_y,
            )
            .transpose(0, 1)
            .to(device="cuda")
        )
        full_proj_transform = (
            world_view_transform.unsqueeze(0).bmm(projection.unsqueeze(0)).squeeze(0)
        )
        mini_cam = MiniCam(
            width,
            height,
            state.fov_y,
            self._fovx_from_fovy(state.fov_y, width, height),
            state.znear,
            state.zfar,
            world_view_transform,
            full_proj_transform,
            state.time,
        )
        mini_cam.camera_center = torch.tensor(
            camera_center, dtype=torch.float32, device="cuda"
        )
        return mini_cam

    def _look_at(self, camera_center: np.ndarray, target: np.ndarray) -> torch.Tensor:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        forward = target - camera_center
        forward /= np.linalg.norm(forward) + 1e-8
        right = np.cross(up, forward)
        right /= np.linalg.norm(right) + 1e-8
        true_up = np.cross(forward, right)

        c2w = np.eye(4, dtype=np.float32)
        c2w[:3, 0] = right
        c2w[:3, 1] = true_up
        c2w[:3, 2] = forward
        c2w[:3, 3] = camera_center
        world_to_view = np.linalg.inv(c2w)
        return torch.tensor(world_to_view.T, dtype=torch.float32, device="cuda")

    @staticmethod
    def _fovx_from_fovy(fov_y: float, width: int, height: int) -> float:
        aspect = max(width / max(height, 1), 1e-6)
        return float(2.0 * np.arctan(np.tan(fov_y * 0.5) * aspect))
