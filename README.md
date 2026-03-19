# 4DGaussians

This fork is set up for a simple local workflow:

1. download a prepared dataset
2. train with Docker Compose
3. inspect the trained scene with the built-in PySide6 viewer

The commands below are written around the HyperNeRF `vrig/3dprinter` scene because that is the path currently wired into the default viewer service.

## What you need

- Docker with Compose support
- NVIDIA Container Toolkit
- an NVIDIA GPU on the machine that will train and render
- X11 access if you want to launch the Qt viewer from Docker

## 1. Get the 3dprinter dataset

Download the HyperNeRF dataset release:

- https://github.com/google/hypernerf/releases/tag/v0.1

For this repo, place the `vrig/3dprinter` scene here:

```text
data/
  hypernerf/
    vrig/
      3dprinter/
        dataset.json
        metadata.json
        scene.json
        camera/
        rgb/
          2x/
        depth/
          2x/
        points3D_downsample2.ply
```

Important:

- `points3D_downsample2.ply` must exist in the scene root
- if your dataset download does not include it, you need a pregenerated point cloud or you need to generate it separately with COLMAP

Quick check:

```bash
ls data/hypernerf/vrig/3dprinter
```

You should see at least:

- `dataset.json`
- `metadata.json`
- `scene.json`
- `points3D_downsample2.ply`

## 2. Build the Docker image

```bash
docker compose build --no-cache app
```

The image uses:

- CUDA 12.8
- Python 3.10
- `uv` for Python package installation

It also applies a small compatibility patch to the bundled CUDA submodules at build time so they compile against the modern PyTorch/CUDA stack used in this fork.

## 3. Train the 3dprinter scene

```bash
docker compose run --rm app \
  python train.py \
  -s data/hypernerf/vrig/3dprinter \
  --port 6017 \
  --expname "hypernerf/3dprinter" \
  --configs arguments/hypernerf/3dprinter.py
```

Training output goes to:

```text
output/hypernerf/3dprinter/
```

Useful files after training include:

- `output/hypernerf/3dprinter/point_cloud/iteration_<N>/point_cloud.ply`
- `output/hypernerf/3dprinter/point_cloud/iteration_<N>/deformation.pth`

## 4. Smoke-test the trained model

This renders one frame without opening a GUI:

```bash
docker compose run --rm app \
  python viewer/smoke_test.py \
  --model_path output/hypernerf/3dprinter \
  --source_path data/hypernerf/vrig/3dprinter \
  --configs arguments/hypernerf/3dprinter.py \
  --iteration -1
```

It writes:

```text
output/hypernerf/3dprinter/viewer_smoke_test.png
```

## 5. Open the Qt viewer

The repository includes a local PySide6 viewer with:

- preset train/test/video camera selection
- time slider
- play/pause ping-pong playback
- mouse orbit, pan, and zoom
- screenshot export

If you are on a local X11 desktop session:

```bash
export DISPLAY=${DISPLAY:-:0}
export XAUTHORITY=${XAUTHORITY:-$HOME/.Xauthority}
docker compose run --rm python-viewer
```

If you are connected over SSH with X11 forwarding, prefer trusted forwarding:

```bash
ssh -Y <host>
```

Then inside that SSH session:

```bash
export XAUTHORITY=${XAUTHORITY:-$HOME/.Xauthority}
docker compose run --rm python-viewer
```

The `python-viewer` service defaults to:

- `VIEWER_MODEL_PATH=output/hypernerf/3dprinter`
- `VIEWER_SOURCE_PATH=data/hypernerf/vrig/3dprinter`
- `VIEWER_CONFIG=arguments/hypernerf/3dprinter.py`

To inspect another scene, override them:

```bash
VIEWER_MODEL_PATH=output/hypernerf/another_scene \
VIEWER_SOURCE_PATH=data/hypernerf/vrig/another_scene \
VIEWER_CONFIG=arguments/hypernerf/another_scene.py \
docker compose run --rm python-viewer
```

## Useful commands

Open a shell in the container:

```bash
docker compose run --rm app
```

Render from a trained model with the repo renderer:

```bash
docker compose run --rm app \
  python render.py \
  --model_path output/hypernerf/3dprinter \
  --skip_train \
  --configs arguments/hypernerf/3dprinter.py
```

Check that the training CLI still starts correctly:

```bash
docker compose run --rm app python train.py --help
```

## Notes

- This README is intentionally focused on the Docker + HyperNeRF + Qt viewer workflow in this fork
- The original upstream README had many additional dataset and script paths that are not the focus here
- `docs/viewer_usage.md` still documents the original upstream SIBR viewer path, but this fork’s recommended viewer is the local Qt viewer under `viewer/`
