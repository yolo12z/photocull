"""命名记忆编辑器：查看和管理本机跨项目命名记忆，不涉及项目内模板。"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView, QDialog, QHBoxLayout, QInputDialog, QLabel, QListWidget,
    QListWidgetItem, QMessageBox, QPushButton, QVBoxLayout,
)

from ..i18n import retranslate_tree, tr
from ..people import (
    clear_global_memory, fingerprint_label, forget_global_name, global_memory_path,
    load_global_templates, rename_global_name,
)


class MemoryDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(tr("命名记忆（仅本机）"))
        self.resize(440, 340)

        root = QVBoxLayout(self)
        root.addWidget(QLabel(tr(
            "本机记忆用于跨项目自动回填姓名；不同模型的人脸向量互相隔离，"
            "这里的删除只影响本机，不修改照片。"
        )))
        self.name_list = QListWidget()
        self.name_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.name_list.itemSelectionChanged.connect(self._sync_buttons)
        root.addWidget(self.name_list)
        self.path_label = QLabel()
        self.path_label.setWordWrap(True)
        root.addWidget(self.path_label)

        buttons = QHBoxLayout()
        self.btn_rename = QPushButton(tr("重命名姓名"))
        self.btn_rename.clicked.connect(self._rename)
        self.btn_forget = QPushButton(tr("遗忘所选"))
        self.btn_forget.clicked.connect(self._forget)
        self.btn_clear = QPushButton(tr("清空全部"))
        self.btn_clear.clicked.connect(self._clear)
        self.btn_close = QPushButton(tr("关闭"))
        self.btn_close.clicked.connect(self.accept)
        for button in (self.btn_rename, self.btn_forget, self.btn_clear):
            buttons.addWidget(button)
        buttons.addStretch(1)
        buttons.addWidget(self.btn_close)
        root.addLayout(buttons)

        self._reload()
        retranslate_tree(self)

    def _reload(self) -> None:
        selected = set(self._selected_names())
        self.name_list.clear()
        templates = load_global_templates()
        for template in templates:
            fingerprint = template.get("model_fingerprint") or ""
            if fingerprint:
                text = tr("{name}（{samples} 个人脸样本）· 模型 {fingerprint}").format(
                    name=template["name"], samples=template["sample_count"],
                    fingerprint=fingerprint_label(fingerprint),
                )
            else:
                text = tr("{name}（{samples} 个人脸样本）· 旧模板（未记录模型）").format(
                    name=template["name"], samples=template["sample_count"],
                )
            item = QListWidgetItem(text)
            item.setData(Qt.UserRole, template["name"])
            item.setSelected(template["name"] in selected)
            self.name_list.addItem(item)
        if not templates:
            self.name_list.addItem(tr("本机暂无跨项目命名记忆。"))
        self.path_label.setText(
            tr("存储位置：{path}").format(path=global_memory_path())
        )
        self._sync_buttons()

    def _selected_names(self) -> list[str]:
        return [item.data(Qt.UserRole) for item in self.name_list.selectedItems()
                if item.data(Qt.UserRole)]

    def _has_names(self) -> bool:
        return any(self.name_list.item(index).data(Qt.UserRole)
                   for index in range(self.name_list.count()))

    def _sync_buttons(self) -> None:
        count = len(self._selected_names())
        self.btn_rename.setEnabled(count >= 1)
        self.btn_forget.setEnabled(count >= 1)
        self.btn_clear.setEnabled(self._has_names())

    def _rename(self) -> None:
        names = self._selected_names()
        if not names:
            return
        name, ok = QInputDialog.getText(
            self, tr("重命名姓名"), tr("新姓名"), text=names[0]
        )
        if not ok:
            return
        if not rename_global_name(names[0], name):
            QMessageBox.warning(
                self, tr("重命名失败"),
                tr("姓名不能为空、不能是默认“人物 N”，且不能与已有姓名重复。"),
            )
            return
        self._reload()

    def _forget(self) -> None:
        names = self._selected_names()
        if not names:
            return
        removed = sum(1 for name in names if forget_global_name(name))
        self._reload()
        QMessageBox.information(
            self, tr("已遗忘"),
            tr("已遗忘 {count} 位人物的姓名。").format(count=removed),
        )

    def _clear(self) -> None:
        if not self._has_names():
            return
        answer = QMessageBox.question(
            self, tr("清空命名记忆"),
            tr("确定清空本机全部命名记忆？项目内命名不受影响。"),
        )
        if answer != QMessageBox.Yes:
            return
        count = clear_global_memory()
        self._reload()
        QMessageBox.information(
            self, tr("已清空"),
            tr("已清空本机命名记忆（{count} 位人物）。").format(count=count),
        )
