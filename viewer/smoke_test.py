from __future__ import annotations

from pathlib import Path
import sys

from PIL import Image

sys.path.append(str(Path(__file__).resolve().parents[1]))

from viewer.session import build_viewer_args, ViewerSession


def main() -> None:
    args = build_viewer_args()
    session = ViewerSession(args)
    presets = (
        session.list_presets("video")
        or session.list_presets("train")
        or session.list_presets("test")
    )
    if not presets:
        raise RuntimeError("No camera presets available for smoke test")

    image = session.render_preset(presets[0])
    output_path = Path(session.dataset.model_path) / "viewer_smoke_test.png"
    Image.fromarray(image).save(output_path)
    print(f"Saved smoke test render to {output_path}")


if __name__ == "__main__":
    main()
