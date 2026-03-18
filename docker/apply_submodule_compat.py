from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def replace_text(path: Path, replacements: list[tuple[str, str]]) -> None:
    text = path.read_text(encoding="utf-8")
    for old, new in replacements:
        if old not in text:
            raise RuntimeError(f"Expected text not found in {path}: {old!r}")
        text = text.replace(old, new)
    path.write_text(text, encoding="utf-8")


def patch_simple_knn() -> None:
    replace_text(
        ROOT / "submodules/simple-knn/simple_knn.cu",
        [
            (
                "#include <cub/device/device_radix_sort.cuh>\n#include <vector>",
                "#include <cub/device/device_radix_sort.cuh>\n#include <cfloat>\n#include <vector>",
            )
        ],
    )
    replace_text(
        ROOT / "submodules/simple-knn/spatial.cu",
        [
            (
                "  SimpleKNN::knn(P, (float3*)points.contiguous().data<float>(), means.contiguous().data<float>());",
                "  SimpleKNN::knn(P, (float3*)points.contiguous().data_ptr<float>(), means.contiguous().data_ptr<float>());",
            )
        ],
    )
    init_path = ROOT / "submodules/simple-knn/simple_knn/__init__.py"
    init_path.write_text(
        'from ._C import distCUDA2\n\n__all__ = ["distCUDA2"]\n', encoding="utf-8"
    )


def patch_diff_rasterizer() -> None:
    replace_text(
        ROOT / "submodules/depth-diff-gaussian-rasterization/rasterize_points.cu",
        [
            (
                '    AT_ERROR("means3D must have dimensions (num_points, 3)");',
                '    TORCH_CHECK(false, "means3D must have dimensions (num_points, 3)");',
            ),
            (".data<float>()", ".data_ptr<float>()"),
            (".data<int>()", ".data_ptr<int>()"),
            (".data<bool>()", ".data_ptr<bool>()"),
        ],
    )


if __name__ == "__main__":
    patch_simple_knn()
    patch_diff_rasterizer()
