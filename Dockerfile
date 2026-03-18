FROM nvidia/cuda:12.8.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV UV_LINK_MODE=copy
ENV UV_PROJECT_ENVIRONMENT=/opt/venv
ENV PATH=/opt/venv/bin:/root/.local/bin:${PATH}
ENV FORCE_CUDA=1
ENV TORCH_CUDA_ARCH_LIST=12.0+PTX

WORKDIR /workspace

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    curl \
    ffmpeg \
    git \
    libegl1 \
    libgl1 \
    libglib2.0-0 \
    libglx0 \
    libopengl0 \
    libsm6 \
    libx11-xcb1 \
    libxkbcommon-x11-0 \
    libxcb-cursor0 \
    libxcb-icccm4 \
    libxcb-image0 \
    libxcb-keysyms1 \
    libxcb-randr0 \
    libxcb-render-util0 \
    libxcb-shape0 \
    libxcb-shm0 \
    libxcb-sync1 \
    libxcb-util1 \
    libxcb-xfixes0 \
    libxcb-xinerama0 \
    libxext6 \
    libxrender1 \
    pkg-config \
    python3.10 \
    python3.10-dev \
    python3-pip \
    python3.10-venv \
    xauth \
    && rm -rf /var/lib/apt/lists/*

RUN curl -LsSf https://astral.sh/uv/install.sh | sh

COPY . /workspace

RUN python3 docker/apply_submodule_compat.py

RUN uv venv --python 3.10 /opt/venv

RUN uv pip install --index-url https://download.pytorch.org/whl/cu128 \
    torch torchvision torchaudio

RUN uv pip install \
    imageio[ffmpeg] \
    lpips \
    matplotlib \
    numpy \
    open3d \
    opencv-python-headless \
    pillow \
    plyfile \
    PySide6 \
    pytorch-msssim \
    scipy \
    scikit-learn \
    tensorboard \
    tqdm

RUN uv pip install --no-build-isolation -e submodules/simple-knn
RUN uv pip install --no-build-isolation -e submodules/depth-diff-gaussian-rasterization

COPY docker/python-viewer-entrypoint.sh /usr/local/bin/python-viewer-entrypoint
RUN chmod +x /usr/local/bin/python-viewer-entrypoint

CMD ["bash"]
