"""主窗口：导入工作台 + 连拍对比。"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import QComboBox, QMainWindow, QTabWidget

from .. import db
from ..config import db_path
from ..i18n import normalize_language, retranslate_tree, set_language
from .compare_page import ComparePage
from .import_page import ImportPage


class MainWindow(QMainWindow):
    def __init__(self, root: Path, parent=None):
        super().__init__(parent)
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.db_file = str(db_path(self.root))
        self.conn = db.connect(self.db_file)
        self.project_id = db.ensure_project(self.conn, self.root.name, self.root)
        self.language = normalize_language(db.get_setting(self.conn, "language"))
        set_language(self.language)

        self.setWindowTitle(f"PhotoCull — {self.root}")
        self.tabs = QTabWidget()
        self.import_page = ImportPage(self.conn, self.project_id, self.root, self.db_file)
        self.compare_page = ComparePage(self.conn, self.project_id, self.root)
        self.tabs.addTab(self.import_page, "导入工作台")
        self.tabs.addTab(self.compare_page, "连拍对比")
        self.language_combo = QComboBox()
        self.language_combo.addItem("中文", "zh_CN")
        self.language_combo.addItem("English", "en_US")
        self.language_combo.setCurrentIndex(
            self.language_combo.findData(self.language)
        )
        self.language_combo.currentIndexChanged.connect(self._on_language_changed)
        self.tabs.setCornerWidget(self.language_combo)
        self.setCentralWidget(self.tabs)

        self.import_page.imported.connect(self._on_imported)
        self.compare_page.refresh_groups()
        self._retranslate()

    def _on_language_changed(self, _index: int) -> None:
        self.language = self.language_combo.currentData()
        set_language(self.language)
        db.set_setting(self.conn, "language", self.language)
        self._retranslate()

    def _retranslate(self) -> None:
        retranslate_tree(self, self.language)
        if self.language == "en_US":
            message = (
                f"Project DB: {self.db_file}  |  P Keep · X Reject · M Maybe · 1—5 Rating · "
                "Space 1:1 · Left/Right Group · Ctrl+Z Undo"
            )
        else:
            message = (
                f"项目库：{self.db_file}　|　P 保留 · X 淘汰 · M 待定 · 1—5 星级 · "
                "Space 1:1 · ←/→ 切组 · Ctrl+Z 撤销"
            )
        self.statusBar().showMessage(message)

    def _on_imported(self, info: dict) -> None:
        self.compare_page.refresh_groups()
        self.tabs.setCurrentWidget(self.compare_page)
        grouped = info.get("grouped") or {}
        by_type = grouped.get("by_type", {})
        summary = "，".join(f"{k} {v}" for k, v in by_type.items() if v) or "未分组"
        self.statusBar().showMessage(
            f"导入 {info['imported']} 张 · 重复 {info['duplicates']} · "
            f"配对 {info['paired']} · 分组：{summary}"
        )

    def closeEvent(self, event) -> None:
        self.import_page.shutdown()
        self.compare_page.shutdown()
        self.conn.close()
        super().closeEvent(event)
