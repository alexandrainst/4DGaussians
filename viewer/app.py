"""Application entry point for the local 4DGS viewer."""

# pyright: reportMissingImports=false

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

sys.path.append(str(Path(__file__).resolve().parents[1]))

from viewer.main_window import ViewerMainWindow
from viewer.session import build_viewer_args, ViewerSession


def main() -> int:
    args = build_viewer_args()
    session = ViewerSession(args)
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    window = ViewerMainWindow(session)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
