"""人物管理：重命名、合并与删除聚类人物，不改原图与决策。"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QDialog, QHBoxLayout, QInputDialog, QLabel,
    QListWidget, QListWidgetItem, QMessageBox, QPushButton, QVBoxLayout,
)

from .. import db
from ..i18n import retranslate_tree, tr, tr_dynamic
from ..people import (
    apply_auto_names, delete_person, list_people, merge_people, rename_person,
    shared_name_memory_enabled, undo_auto_names,
)
from .memory_dialog import MemoryDialog


def _person_name(text: str) -> str:
    for separator in ("（", " ("):
        if separator in text:
            return text.split(separator)[0]
    return text


class PeopleDialog(QDialog):
    changed = Signal()

    def __init__(self, conn, project_id: int, parent=None):
        super().__init__(parent)
        self.conn = conn
        self.project_id = project_id
        self.setWindowTitle(tr("人物管理"))
        self.resize(430, 360)

        root = QVBoxLayout(self)
        root.addWidget(QLabel(tr("可重命名、合并同一人的多个簇，或删除误检；不修改照片与决策。")))
        self.person_list = QListWidget()
        self.person_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.person_list.itemSelectionChanged.connect(self._sync_buttons)
        root.addWidget(self.person_list)

        self.global_check = QCheckBox(tr("跨项目复用命名（仅本机）"))
        self.global_check.setToolTip(
            tr("命名会写入本机全局记忆，其他项目聚类时可自动回填同一人的姓名。")
        )
        self.global_check.setChecked(shared_name_memory_enabled(conn))
        self.global_check.toggled.connect(self._toggle_shared_memory)
        root.addWidget(self.global_check)

        buttons = QHBoxLayout()
        self.btn_auto = QPushButton(tr("自动命名"))
        self.btn_auto.clicked.connect(self._auto_name)
        self.btn_undo = QPushButton(tr("撤销自动命名"))
        self.btn_undo.clicked.connect(self._undo_auto)
        self.btn_memory = QPushButton(tr("命名记忆…"))
        self.btn_memory.clicked.connect(self._open_memory)
        self.btn_rename = QPushButton(tr("重命名"))
        self.btn_rename.clicked.connect(self._rename)
        self.btn_merge = QPushButton(tr("合并所选"))
        self.btn_merge.clicked.connect(self._merge)
        self.btn_delete = QPushButton(tr("删除人物"))
        self.btn_delete.clicked.connect(self._delete)
        self.btn_close = QPushButton(tr("关闭"))
        self.btn_close.clicked.connect(self.accept)
        for button in (self.btn_auto, self.btn_undo, self.btn_memory, self.btn_rename,
                       self.btn_merge, self.btn_delete):
            buttons.addWidget(button)
        buttons.addStretch(1)
        buttons.addWidget(self.btn_close)
        root.addLayout(buttons)

        self._reload()
        retranslate_tree(self)

    def _reload(self) -> None:
        selected = set(self._selected_ids())
        self.person_list.clear()
        for person in list_people(self.conn, self.project_id):
            item = QListWidgetItem(
                tr("{name}（{photos} 张照片，{faces} 个人脸）").format(
                    name=person["name"], photos=person["photo_count"],
                    faces=person["face_count"],
                ),
                self.person_list,
            )
            item.setData(Qt.UserRole, person["id"])
            item.setSelected(person["id"] in selected)
        self._sync_buttons()

    def _selected_ids(self) -> list[int]:
        return [item.data(Qt.UserRole) for item in self.person_list.selectedItems()]

    def _sync_buttons(self) -> None:
        count = len(self.person_list.selectedItems())
        self.btn_rename.setEnabled(count >= 1)
        self.btn_delete.setEnabled(count >= 1)
        self.btn_merge.setEnabled(count >= 2)

    def _toggle_shared_memory(self, checked: bool) -> None:
        db.set_setting(self.conn, "name_memory_global", "1" if checked else "0")

    def _auto_name(self) -> None:
        result = apply_auto_names(self.conn, self.project_id)
        if not result["renamed"]:
            QMessageBox.information(self, tr("自动命名"), tr_dynamic(result["reason"]))
            return
        self._reload()
        self.changed.emit()
        QMessageBox.information(
            self, tr("自动命名完成"),
            tr("已按命名记忆回填 {count} 位人物。").format(count=result["renamed"]),
        )

    def _undo_auto(self) -> None:
        result = undo_auto_names(self.conn, self.project_id)
        if not result["reverted"]:
            QMessageBox.information(self, tr("撤销自动命名"), tr_dynamic(result["reason"]))
            return
        self._reload()
        self.changed.emit()
        QMessageBox.information(
            self, tr("撤销自动命名"),
            tr("已撤销 {count} 位人物的自动命名。").format(count=result["reverted"]),
        )

    def _open_memory(self) -> None:
        MemoryDialog(self).exec()

    def _rename(self) -> None:
        ids = self._selected_ids()
        if not ids:
            return
        current = self.person_list.selectedItems()[0]
        name, ok = QInputDialog.getText(
            self, tr("重命名人物"), tr("新名称"),
            text=_person_name(current.text()),
        )
        if not ok or not name.strip():
            return
        if not rename_person(self.conn, self.project_id, ids[0], name):
            QMessageBox.warning(self, tr("重命名失败"), tr("名称为空或人物不存在。"))
            return
        self._reload()
        self.changed.emit()

    def _merge(self) -> None:
        ids = self._selected_ids()
        if len(ids) < 2:
            return
        names = {item.data(Qt.UserRole): _person_name(item.text())
                 for item in self.person_list.selectedItems()}
        labels = [names[pid] for pid in ids]
        target_name, ok = QInputDialog.getItem(
            self, tr("合并人物"), tr("合并到哪个人物？"), labels, 0, False
        )
        if not ok:
            return
        target_id = ids[labels.index(target_name)]
        result = merge_people(self.conn, self.project_id, ids, target_id)
        if not result["ok"]:
            QMessageBox.warning(self, tr("合并失败"), tr_dynamic(result["reason"]))
            return
        self._reload()
        self.changed.emit()
        QMessageBox.information(
            self, tr("合并完成"),
            tr("已合并 {merged} 位人物，移动 {moved} 个人脸。").format(
                merged=result["merged"], moved=result["moved"]
            ),
        )

    def _delete(self) -> None:
        ids = self._selected_ids()
        if not ids:
            return
        answer = QMessageBox.question(
            self, tr("删除人物"),
            tr("删除所选 {count} 位人物及其人脸记录？照片与决策不受影响。").format(count=len(ids)),
        )
        if answer != QMessageBox.Yes:
            return
        faces = sum(delete_person(self.conn, self.project_id, pid)["faces"] for pid in ids)
        self._reload()
        self.changed.emit()
        QMessageBox.information(
            self, tr("已删除"),
            tr("已删除 {count} 位人物、{faces} 个人脸记录。").format(count=len(ids), faces=faces),
        )
