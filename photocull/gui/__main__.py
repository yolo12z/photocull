"""PhotoCull GUI 入口：python -m photocull.gui [--root 项目目录]"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

from .main_window import MainWindow


def run(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="photocull-gui")
    parser.add_argument("--root", default=None, help="项目根目录（含 .cullcache）")
    args = parser.parse_args(argv)

    app = QApplication(sys.argv[:1])
    app.setApplicationName("PhotoCull")
    app.setOrganizationName("PhotoCull")
    from .theme import STYLE
    app.setStyleSheet(STYLE)

    root = Path(args.root).resolve() if args.root else Path.cwd()
    window = MainWindow(root)
    window.resize(1500, 920)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(run())
