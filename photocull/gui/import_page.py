"""导入工作台：三栏分类 + 顶栏双卡状态 + 底栏规则 + 预检/导入。"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import Qt, Signal, QSize
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QFrame, QHBoxLayout, QHeaderView,
    QInputDialog, QLabel, QLineEdit, QListView, QListWidget, QListWidgetItem,
    QMessageBox, QPushButton, QSplitter, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget,
)

from .. import db
from ..config import cache_dir
from ..exif import shoot_date
from ..i18n import tr, tr_dynamic
from ..importer import detect_card_relation, estimate_time_offset, precheck
from ..grouping import GROUP_RULES_DEFAULT, GROUP_RULES_SETTING, load_group_rules
from .workers import ImportWorker, ScanWorker, ThumbWorker

ROLE_LABELS = {
    "backup": "备份", "split": "分工", "overflow": "溢出",
    "multi_cam": "双机位", "unknown": "未知",
}
ROLE_OPTIONS = {
    "自动判断（推荐）": None,
    "备份（同文件去重）": "backup",
    "分工（RAW/JPEG 互补）": "split",
    "溢出（文件名续接）": "overflow",
    "双机位（时间交错）": "multi_cam",
}

TEMPLATE_ALIASES = {
    "拍摄日": "shoot_date", "设备": "camera", "镜头": "lens",
    "年": "year", "月": "month", "日": "day",
    "文件名": "stem", "原名": "stem", "序列": "no",
}


def _normalize_template(text: str) -> str:
    for chinese, english in TEMPLATE_ALIASES.items():
        text = text.replace("{" + chinese + "}", "{" + english + "}")
    return text


def fmt_ts(ts: float | None) -> str:
    if not ts:
        return "-"
    return datetime.fromtimestamp(ts).strftime("%m-%d %H:%M:%S")


def fmt_size(size: float) -> str:
    for unit, suffix in (("GB", 1 << 30), ("MB", 1 << 20), ("KB", 1 << 10)):
        if size >= suffix:
            return f"{size / suffix:.1f} {unit}"
    return f"{int(size)} B"


def lens_label(unit) -> str:
    info = unit.info
    return info.lens_model or info.lens_id or tr("未知镜头")


def flash_label(unit) -> str:
    info = unit.info
    if info.flash_raw is None:
        label = tr("闪光未知")
    else:
        label = tr("有闪光") if info.flash_fired else tr("无闪光")
    if info.flash_external is True:
        label += tr("（外接：{type}）").format(
            type=info.flash_type or tr("外接闪光灯"))
    elif info.flash_external is False:
        label += tr("（已确认非外接）")
    return label


class ImportPage(QWidget):
    imported = Signal(object)

    def __init__(self, conn, project_id: int, root: Path, db_file: str, parent=None):
        super().__init__(parent)
        self.conn = conn
        self.project_id = project_id
        self.root = Path(root)
        self.db_file = db_file
        self.cache = cache_dir(self.root)
        self.group_rules = load_group_rules(conn, project_id)
        self.scans: list = []
        self.source_paths: list[Path] = []
        self.merge_override: str | None = None
        self._scan_worker = None
        self._thumb_worker = None
        self._import_worker = None
        self._rows: list[tuple[str, list]] = []
        self._column_groups: list[tuple[str, list]] = []
        self._thumb_items: list[tuple[str, str]] = []
        self._pending_draft: dict | None = None
        self._restoring = False
        self._named_presets: dict = {}
        self._builtin_preset_count = 0
        self._build_ui()
        self._load_presets()
        self._refresh_sources()
        self._set_busy(False)
        self._restore_draft()

    # ---------------- UI ----------------

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        self.merge_bar = QFrame()
        self.merge_bar.setObjectName("MergeBar")
        bar = QHBoxLayout(self.merge_bar)
        bar.setContentsMargins(14, 10, 14, 10)
        self.merge_label = QLabel(tr("尚未选择来源。点击“添加来源”开始扫描。"))
        self.merge_label.setObjectName("MergeText")
        bar.addWidget(self.merge_label, 1)
        self.btn_add = QPushButton("添加来源")
        self.btn_add.setObjectName("Primary")
        self.btn_relation = QPushButton("调整关系")
        self.btn_offset = QPushButton("时间偏移")
        self.btn_align = QPushButton("对齐建议")
        self.btn_align.setAccessibleName("双机位时间对齐建议")
        self.btn_align.setAccessibleDescription("通过拍摄时间分布互相关估计偏移，确认后应用")
        self.btn_clear = QPushButton("清空")
        for b in (self.btn_add, self.btn_relation, self.btn_offset,
                  self.btn_align, self.btn_clear):
            bar.addWidget(b)
        self.btn_add.clicked.connect(self._add_source)
        self.btn_relation.clicked.connect(self._change_relation)
        self.btn_offset.clicked.connect(self._set_offset)
        self.btn_align.clicked.connect(self._suggest_offset)
        self.btn_clear.clicked.connect(self._clear_sources)
        root.addWidget(self.merge_bar)

        self.splitter = QSplitter(Qt.Horizontal)
        root.addWidget(self.splitter, 1)
        self.splitter.addWidget(self._build_sources_panel())
        self.splitter.addWidget(self._build_classify_panel())
        self.splitter.addWidget(self._build_preview_panel())
        self.splitter.setSizes([300, 640, 380])

        root.addWidget(self._build_rules_panel())

    def _panel(self, title: str) -> tuple[QFrame, QVBoxLayout]:
        frame = QFrame()
        frame.setObjectName("Card")
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(12, 10, 12, 12)
        layout.setSpacing(8)
        label = QLabel(title)
        label.setObjectName("Title")
        layout.addWidget(label)
        return frame, layout

    def _build_sources_panel(self) -> QFrame:
        frame, layout = self._panel("来源")
        self.source_table = QTableWidget(0, 7)
        self.source_table.setHorizontalHeaderLabels(
            ["来源", "机身", "机位", "序列号", "文件", "时间范围", "关系"])
        self.source_table.itemSelectionChanged.connect(self._sync_camera_button)
        header = self.source_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        for i in range(1, 7):
            header.setSectionResizeMode(i, QHeaderView.ResizeToContents)
        self.source_table.verticalHeader().setVisible(False)
        self.source_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.source_table.setEditTriggers(QTableWidget.NoEditTriggers)
        layout.addWidget(self.source_table, 1)
        self.btn_camera = QPushButton(tr("设置机位"))
        self.btn_camera.setEnabled(False)
        self.btn_camera.clicked.connect(self._set_camera_label)
        layout.addWidget(self.btn_camera)
        hint = QLabel("序列号缺失时关系判断置信度会降低，可手动指定。")
        hint.setObjectName("Hint")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        return frame

    def _build_classify_panel(self) -> QFrame:
        frame, layout = self._panel("分类视图")
        row1 = QHBoxLayout()
        row1.addWidget(QLabel("主维度"))
        self.dim_combo = QComboBox()
        for text, key in (("日期", "date"), ("设备", "device"),
                          ("镜头", "lens"), ("闪光", "flash")):
            self.dim_combo.addItem(text, key)
        row1.addWidget(self.dim_combo)
        self.view_combo = QComboBox()
        self.view_combo.addItem("分类汇总", "summary")
        self.view_combo.addItem("分列视图", "columns")
        self.view_combo.addItem("交错视图（按时间）", "interleaved")
        self.view_combo.setAccessibleName("分类视图模式")
        row1.addWidget(self.view_combo)
        row1.addWidget(QLabel("排序"))
        self.sort_combo = QComboBox()
        for text, key in (("时间", "time"), ("设备", "device"), ("镜头", "lens"),
                          ("闪光", "flash"), ("大小", "size")):
            self.sort_combo.addItem(text, key)
        self.sort_combo.setAccessibleName("分类排序")
        self.sort_combo.setToolTip("排序影响照片顺序与分类顺序，同分类内仍按时间排列")
        row1.addWidget(self.sort_combo)
        self.order_combo = QComboBox()
        self.order_combo.addItem("升序", "asc")
        self.order_combo.addItem("降序", "desc")
        self.order_combo.setAccessibleName("分类排序方向")
        row1.addWidget(self.order_combo)
        row1.addStretch(1)
        layout.addLayout(row1)

        filters = QHBoxLayout()
        self.filter_combos: dict[str, QComboBox] = {}
        for key, text in (("date", "日期"), ("device", "设备"),
                          ("lens", "镜头"), ("flash", "闪光")):
            filters.addWidget(QLabel(text))
            combo = QComboBox()
            combo.setMinimumWidth(110)
            combo.currentIndexChanged.connect(self._rebuild_classification)
            self.filter_combos[key] = combo
            filters.addWidget(combo)
        btn_reset = QPushButton("重置筛选")
        filters.addWidget(btn_reset)
        self.btn_all_interleaved = QPushButton(tr("全部照片（按时间交错）"))
        self.btn_all_interleaved.setToolTip(tr(
            "清除分类筛选，按有效拍摄时间显示全部照片"))
        self.btn_all_interleaved.clicked.connect(self._show_all_interleaved)
        filters.addWidget(self.btn_all_interleaved)
        filters.addStretch(1)
        layout.addLayout(filters)

        self.classify_table = QTableWidget(0, 5)
        self.classify_table.verticalHeader().setVisible(False)
        self.classify_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.classify_table.setSelectionMode(QTableWidget.SingleSelection)
        self.classify_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.classify_table.setAlternatingRowColors(False)
        header = self.classify_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        for i in range(1, 5):
            header.setSectionResizeMode(i, QHeaderView.ResizeToContents)
        self.classify_table.currentCellChanged.connect(self._on_row_selected)
        self.classify_table.cellClicked.connect(self._on_cell_clicked)
        self.classify_table.horizontalHeader().sectionClicked.connect(
            self._on_column_clicked)
        layout.addWidget(self.classify_table, 1)

        self.classify_summary = QLabel(tr("共 0 张"))
        self.classify_summary.setObjectName("Hint")
        layout.addWidget(self.classify_summary)

        self.dim_combo.currentIndexChanged.connect(self._rebuild_classification)
        self.view_combo.currentIndexChanged.connect(self._rebuild_classification)
        self.sort_combo.currentIndexChanged.connect(self._rebuild_classification)
        self.order_combo.currentIndexChanged.connect(self._rebuild_classification)
        btn_reset.clicked.connect(self._reset_filters)
        return frame

    def _build_preview_panel(self) -> QFrame:
        frame, layout = self._panel("预览与统计")
        self.stats_label = QLabel(tr("导入前在此查看分组统计。"))
        self.stats_label.setWordWrap(True)
        self.stats_label.setObjectName("Hint")
        layout.addWidget(self.stats_label)
        self.thumb_list = QListWidget()
        self.thumb_list.setViewMode(QListView.IconMode)
        self.thumb_list.setIconSize(QSize(132, 100))
        self.thumb_list.setGridSize(QSize(148, 132))
        self.thumb_list.setResizeMode(QListView.Adjust)
        self.thumb_list.setMovement(QListView.Static)
        self.thumb_list.setWordWrap(True)
        layout.addWidget(self.thumb_list, 1)
        return frame

    def _build_rules_panel(self) -> QFrame:
        frame = QFrame()
        frame.setObjectName("Card")
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(8)

        row1 = QHBoxLayout()
        row1.addWidget(QLabel("规则预设"))
        self.preset_combo = QComboBox()
        for text, key in (("自动", "auto"), ("人像", "portrait"), ("体育", "sports"),
                          ("活动", "event"), ("风光", "landscape"), ("延时", "timelapse")):
            self.preset_combo.addItem(text, key)
        self._builtin_preset_count = self.preset_combo.count()
        row1.addWidget(self.preset_combo)
        self.btn_save_preset = QPushButton("保存规则")
        self.btn_save_preset.setToolTip("把当前导入规则保存为命名预设")
        self.btn_delete_preset = QPushButton("删除规则")
        row1.addWidget(self.btn_save_preset)
        row1.addWidget(self.btn_delete_preset)

        row1.addWidget(QLabel("来源关系"))
        self.merge_combo = QComboBox()
        self.merge_combo.addItems(list(ROLE_OPTIONS.keys()))
        row1.addWidget(self.merge_combo)

        row1.addWidget(QLabel("目标路径模板"))
        self.target_edit = QLineEdit("{拍摄日}/{设备}")
        self.target_edit.setMinimumWidth(170)
        row1.addWidget(self.target_edit, 1)

        row1.addWidget(QLabel("命名"))
        self.naming_edit = QLineEdit("保持原名")
        self.naming_edit.setMinimumWidth(110)
        row1.addWidget(self.naming_edit)
        row1.addWidget(QLabel("复制到"))
        self.copy_check = QCheckBox("启用")
        self.copy_check.setToolTip("勾选后把文件复制到指定目录；来源原图不移动")
        row1.addWidget(self.copy_check)
        self.copy_edit = QLineEdit()
        self.copy_edit.setPlaceholderText("目标目录，留空则原地索引")
        self.copy_edit.setMinimumWidth(170)
        row1.addWidget(self.copy_edit, 1)
        self.btn_copy_dir = QPushButton("浏览…")
        row1.addWidget(self.btn_copy_dir)
        layout.addLayout(row1)

        row2 = QHBoxLayout()
        self.pair_check = QCheckBox("RAW+JPEG 配对")
        self.pair_check.setChecked(True)
        self.dedupe_check = QCheckBox("跨卡去重")
        self.dedupe_check.setChecked(True)
        self.group_check = QCheckBox("导入后自动分组")
        self.group_check.setChecked(True)
        for cb in (self.pair_check, self.dedupe_check, self.group_check):
            row2.addWidget(cb)
        self.group_check.toggled.connect(self._sync_group_rule_enabled)
        self.group_rule_checks = {}
        for key, label in (("hdr", "HDR 分组"), ("pano", "全景分组"),
                           ("focus_stack", "景深分组")):
            check = QCheckBox(tr(label))
            check.setToolTip(tr("关闭后相关照片仍按普通连拍规则处理"))
            check.setChecked(self.group_rules[key])
            check.toggled.connect(self._save_group_rules)
            self.group_rule_checks[key] = check
            row2.addWidget(check)
        self._sync_group_rule_enabled()
        row2.addStretch(1)
        self.rule_status = QLabel("原地索引，不移动原图；规则写入导入会话。")
        self.rule_status.setObjectName("Hint")
        row2.addWidget(self.rule_status)
        self.btn_precheck = QPushButton("预检")
        self.btn_import = QPushButton("开始导入")
        self.btn_import.setObjectName("Primary")
        row2.addWidget(self.btn_precheck)
        row2.addWidget(self.btn_import)
        self.btn_precheck.clicked.connect(self._show_precheck)
        self.btn_import.clicked.connect(self._do_import)
        self.btn_copy_dir.clicked.connect(self._choose_copy_dir)
        self.btn_save_preset.clicked.connect(self._save_named_preset)
        self.btn_delete_preset.clicked.connect(self._delete_named_preset)
        self.copy_check.toggled.connect(self._on_copy_toggled)
        self.target_edit.editingFinished.connect(self._save_draft)
        self.naming_edit.editingFinished.connect(self._save_draft)
        self.copy_edit.editingFinished.connect(self._save_draft)
        for checkbox in (self.pair_check, self.dedupe_check, self.group_check):
            checkbox.toggled.connect(self._save_draft)
        self.preset_combo.currentIndexChanged.connect(self._on_preset_changed)
        self.merge_combo.currentIndexChanged.connect(self._on_merge_combo)
        layout.addLayout(row2)
        return frame

    # ---------------- 扫描 ----------------

    def _add_source(self) -> None:
        path = QFileDialog.getExistingDirectory(self, tr("选择来源文件夹（可重复添加）"), str(self.root))
        if not path:
            return
        resolved = Path(path).resolve()
        if resolved in self.source_paths:
            self.rule_status.setText(tr("该来源已添加。"))
            return
        self.source_paths.append(resolved)
        self._save_draft()
        self._start_scan()

    def _start_scan(self) -> None:
        if not self.source_paths:
            return
        self._set_busy(True)
        self.rule_status.setText(tr("扫描中…"))
        worker = ScanWorker([str(p) for p in self.source_paths], self)
        worker.done.connect(self._on_scanned)
        worker.failed.connect(self._on_scan_failed)
        worker.finished.connect(lambda: self._set_busy(False))
        self._scan_worker = worker
        worker.start()

    def _on_scanned(self, scans: list) -> None:
        existing_labels = {str(scan.root): getattr(scan, "camera_label", None)
                           for scan in self.scans}
        self.scans = scans
        pending = self._pending_draft
        self._pending_draft = None
        offsets = (pending or {}).get("time_offsets", {})
        camera_labels = (pending or {}).get("camera_labels", {})
        for scan in scans:
            root = str(scan.root)
            if root in camera_labels:
                scan.camera_label = camera_labels[root]
                scan.camera_label_explicit = True
            elif root in existing_labels and existing_labels[root]:
                scan.camera_label = existing_labels[root]
                scan.camera_label_explicit = True
            else:
                columns = {row["name"] for row in self.conn.execute(
                    "PRAGMA table_info(sources)")}
                row = self.conn.execute(
                    "SELECT camera_label FROM sources WHERE project_id=? AND path=? "
                    "ORDER BY id DESC LIMIT 1", (self.project_id, root)).fetchone() \
                    if "camera_label" in columns else None
                scan.camera_label = row["camera_label"] if row else None
            try:
                scan.time_offset_sec = int(offsets.get(root, scan.time_offset_sec))
            except (TypeError, ValueError):
                pass
        if len(scans) > 1:
            for other in scans[1:]:
                detect_card_relation(scans[0], other)
        self.merge_override = (pending or {}).get("merge")
        self._refresh_sources()
        self._refresh_filters()
        self._rebuild_classification()
        units = sum(len(s.units) for s in scans)
        files = sum(s.file_count for s in scans)
        self.rule_status.setText(tr("扫描完成：{sources} 个来源，{files} 个文件，{units} 个拍摄单元。").format(
            sources=len(scans), files=files, units=units))
        self._set_busy(False)
        self._save_draft()

    def _on_scan_failed(self, message: str) -> None:
        self._set_busy(False)
        self.rule_status.setText(message)
        QMessageBox.warning(self, tr("扫描失败"), tr_dynamic(message))

    # ---------------- 来源与关系 ----------------

    def _refresh_sources(self) -> None:
        self.source_table.setRowCount(0)
        for i, scan in enumerate(self.scans):
            row = self.source_table.rowCount()
            self.source_table.insertRow(row)
            values = [
                scan.root.name,
                scan.camera_model or tr("未知"),
                getattr(scan, "camera_label", None) or "-",
                (scan.camera_serial or tr("缺失"))[-6:],
                str(scan.file_count),
                f"{fmt_ts(scan.time_start)} → {fmt_ts(scan.time_end)}",
                tr(ROLE_LABELS.get(scan.card_role, "未知")),
            ]
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                if col == 0:
                    item.setData(Qt.UserRole, i)
                    item.setToolTip(str(scan.root))
                self.source_table.setItem(row, col, item)
        self._sync_camera_button()

        if not self.scans:
            self.merge_label.setText(tr("尚未选择来源。点击“添加来源”开始扫描。"))
            return
        parts = []
        for scan in self.scans:
            parts.append(tr("{name}（{model}，序列号 {serial}，{files} 文件）").format(
                name=scan.root.name, model=scan.camera_model or tr("未知机型"),
                serial=(scan.camera_serial or tr("缺失"))[-4:], files=scan.file_count,
            ))
        relation = tr(ROLE_LABELS.get(self.scans[0].card_role, "未知")) if len(self.scans) > 1 \
            else tr("单来源")
        if len(self.scans) > 1:
            reason = self.scans[0].relation_reason
            self.merge_label.setText(
                tr("检测到 {count} 个来源：{parts} → 关系：{relation}（{reason}）").format(
                    count=len(self.scans), parts=" / ".join(parts),
                    relation=relation, reason=reason,
                )
            )
        else:
            self.merge_label.setText(tr("来源：{summary}").format(summary=parts[0]))

    def _sync_camera_button(self) -> None:
        row = self.source_table.currentRow()
        scan = self.scans[row] if 0 <= row < len(self.scans) else None
        self.btn_camera.setEnabled(scan is not None)
        self.btn_camera.setText(tr("清除机位") if scan and getattr(scan, "camera_label", None)
                                else tr("设置机位"))

    def _set_camera_label(self) -> None:
        row = self.source_table.currentRow()
        if not 0 <= row < len(self.scans):
            return
        scan = self.scans[row]
        models = {unit.info.model for unit in scan.units if unit.info.model}
        if len(models) > 1:
            QMessageBox.information(self, tr("设置机位"),
                                    tr("来源包含多个机身，请先拆分来源。"))
            return
        label, ok = QInputDialog.getText(
            self, tr("设置机位"), tr("机位名称："),
            text=getattr(scan, "camera_label", None) or "")
        if not ok:
            return
        scan.camera_label = label.strip() or None
        scan.camera_label_explicit = True
        self._refresh_sources()
        self.source_table.selectRow(row)
        self._sync_camera_button()
        self._save_draft()

    def _change_relation(self) -> None:
        if not self.scans:
            return
        items = list(ROLE_OPTIONS.keys())
        current = next((k for k, v in ROLE_OPTIONS.items() if v == self.merge_override), items[0])
        choice, ok = QInputDialog.getItem(self, tr("调整来源关系"), tr("合并策略："), items,
                                          items.index(current), False)
        if not ok:
            return
        self.merge_override = ROLE_OPTIONS[choice]
        self.merge_combo.setCurrentText(choice)
        self._apply_relation_preview()

    def _on_merge_combo(self, index: int) -> None:
        self.merge_override = list(ROLE_OPTIONS.values())[index]
        self._apply_relation_preview()

    def _apply_relation_preview(self) -> None:
        if not self.scans:
            return
        if self.merge_override:
            for scan in self.scans:
                scan.card_role = self.merge_override
                scan.relation_reason = tr("手动指定")
        else:
            if len(self.scans) > 1:
                for other in self.scans[1:]:
                    detect_card_relation(self.scans[0], other)
            else:
                self.scans[0].card_role = "unknown"
                self.scans[0].relation_reason = tr("单来源")
        self._refresh_sources()

    def _set_offset(self) -> None:
        if not self.scans:
            return
        row = self.source_table.currentRow()
        index = 0
        if row >= 0:
            item = self.source_table.item(row, 0)
            index = item.data(Qt.UserRole) if item else 0
        scan = self.scans[index]
        value, ok = QInputDialog.getInt(
            self, tr("时间偏移"),
            tr("{name} 偏移秒数（仅用于排序/合并视图，不写 EXIF）：").format(name=scan.root.name),
            scan.time_offset_sec, -86400, 86400, 1,
        )
        if not ok:
            return
        scan.time_offset_sec = value
        self._refresh_sources()
        self._rebuild_classification()
        self.rule_status.setText(tr("{name} 时间偏移 {value}s（仅排序，不改原图时间）").format(
            name=scan.root.name, value=value))
        self._save_draft()

    def _suggest_offset(self) -> None:
        if len(self.scans) < 2:
            QMessageBox.information(self, tr("对齐建议"), tr("请至少添加两个带拍摄时间的来源。"))
            return
        row = self.source_table.currentRow()
        target_index = row if row > 0 else 1
        reference, target = self.scans[0], self.scans[target_index]
        suggestion = estimate_time_offset(reference, target)
        if suggestion.matches < 3 or suggestion.confidence < 0.35:
            QMessageBox.information(
                self, tr("对齐建议"),
                suggestion.reason + "\n\n" + tr("相关峰不够明确，请改用“时间偏移”手动设置。"),
            )
            return
        answer = QMessageBox.question(
            self, tr("确认时间对齐"),
            tr("以 {reference} 为基准。\n{reason}\n\n应用该偏移？").format(
                reference=reference.root.name, reason=suggestion.reason),
        )
        if answer != QMessageBox.Yes:
            return
        target.time_offset_sec = suggestion.offset_sec
        self._refresh_sources()
        self._rebuild_classification()
        self.rule_status.setText(
            tr("已应用建议：{name} 偏移 {value}s（仅排序，不改原图时间）").format(
                name=target.root.name, value=suggestion.offset_sec)
        )
        self._save_draft()

    def _clear_sources(self) -> None:
        self.scans = []
        self.source_paths = []
        self.merge_override = None
        self._rows = []
        self.source_table.setRowCount(0)
        self.classify_table.setRowCount(0)
        self.thumb_list.clear()
        self.stats_label.setText(tr("导入前在此查看分组统计。"))
        self.classify_summary.setText(tr("共 0 张"))
        self.merge_label.setText(tr("尚未选择来源。点击“添加来源”开始扫描。"))
        for combo in self.filter_combos.values():
            combo.blockSignals(True)
            combo.clear()
            combo.addItem("全部", None)
            combo.blockSignals(False)
        self.rule_status.setText(tr("已清空来源。"))
        self._save_draft()

    # ---------------- 分类 ----------------

    def _all_units(self) -> list[tuple[object, object]]:
        pairs = []
        for scan in self.scans:
            for unit in scan.units:
                pairs.append((unit, scan))
        return pairs

    def _eff_ts(self, pair) -> float:
        unit, scan = pair
        return (unit.timestamp or 0.0) + scan.time_offset_sec

    def _unit_value(self, pair, dim: str) -> str:
        unit, scan = pair
        if dim == "date":
            return shoot_date(self._eff_ts(pair)) or "未知日期"
        if dim == "device":
            return unit.info.model or "未知设备"
        if dim == "lens":
            return lens_label(unit)
        return flash_label(unit)

    def _refresh_filters(self) -> None:
        for key, combo in self.filter_combos.items():
            current = combo.currentData()
            combo.blockSignals(True)
            combo.clear()
            combo.addItem("全部", None)
            values = sorted({self._unit_value(p, key) for p in self._all_units()})
            for value in values:
                combo.addItem(value, value)
            index = combo.findData(current)
            combo.setCurrentIndex(max(0, index))
            combo.blockSignals(False)

    def _reset_filters(self) -> None:
        for combo in self.filter_combos.values():
            combo.blockSignals(True)
            combo.setCurrentIndex(0)
            combo.blockSignals(False)
        self._rebuild_classification()

    def _show_all_interleaved(self) -> None:
        self._reset_filters()
        self.view_combo.setCurrentIndex(self.view_combo.findData("interleaved"))
        self.dim_combo.setCurrentIndex(self.dim_combo.findData("date"))
        self.sort_combo.setCurrentIndex(self.sort_combo.findData("time"))
        self.order_combo.setCurrentIndex(self.order_combo.findData("asc"))
        self._rebuild_classification()

    def _filtered_pairs(self) -> list[tuple[object, object]]:
        pairs = self._all_units()
        for key, combo in self.filter_combos.items():
            value = combo.currentData()
            if value:
                pairs = [p for p in pairs if self._unit_value(p, key) == value]
        return pairs

    def _sort_pairs(self, pairs: list[tuple[object, object]]) -> list[tuple[object, object]]:
        """按时间/设备/镜头/闪光/大小排序；同类内按时间，方向由升序/降序决定。"""
        key = self.sort_combo.currentData()
        if key in ("device", "lens", "flash"):
            sort_key = lambda pair: (self._unit_value(pair, key), self._eff_ts(pair))
        elif key == "size":
            sort_key = lambda pair: (pair[0].size, self._eff_ts(pair))
        else:
            sort_key = self._eff_ts
        return sorted(pairs, key=sort_key,
                      reverse=self.order_combo.currentData() == "desc")

    def _rebuild_classification(self) -> None:
        pairs = self._sort_pairs(self._filtered_pairs())
        mode = self.view_combo.currentData()
        self._rows = []
        self._column_groups = []
        self.classify_table.setRowCount(0)

        if mode == "interleaved":
            self.classify_table.setColumnCount(6)
            self.classify_table.setHorizontalHeaderLabels(
                ["时间", "文件名", "设备", "镜头", "闪光", "大小"])
            for pair in pairs:
                unit, scan = pair
                row = self.classify_table.rowCount()
                self.classify_table.insertRow(row)
                values = [
                    fmt_ts(self._eff_ts(pair)), unit.path.name,
                    unit.info.model or "-", lens_label(unit), flash_label(unit),
                    fmt_size(unit.size),
                ]
                for col, value in enumerate(values):
                    self.classify_table.setItem(row, col, QTableWidgetItem(value))
                self._rows.append((unit.path.name, [pair]))
            self.classify_summary.setText(tr("共 {count} 张（交错显示）").format(count=len(pairs)))
        else:
            dim = self.dim_combo.currentData()
            grouped: dict[str, list] = {}
            for pair in pairs:
                grouped.setdefault(self._unit_value(pair, dim), []).append(pair)
            keys = sorted(grouped, reverse=self.order_combo.currentData() == "desc")
            if mode == "columns":
                self._fill_columns(grouped, keys)
            else:
                self.classify_table.setColumnCount(4)
                self.classify_table.setHorizontalHeaderLabels(
                    [tr("分类"), tr("数量"), tr("总大小"), tr("时间范围")])
                for key in keys:
                    items = grouped[key]
                    row = self.classify_table.rowCount()
                    self.classify_table.insertRow(row)
                    stamps = [self._eff_ts(p) for p in items]
                    values = [
                        key, tr("{count} 张").format(count=len(items)),
                        fmt_size(sum(p[0].size for p in items)),
                        f"{fmt_ts(min(stamps))} → {fmt_ts(max(stamps))}",
                    ]
                    for col, value in enumerate(values):
                        self.classify_table.setItem(row, col, QTableWidgetItem(value))
                    self._rows.append((key, items))
                self.classify_summary.setText(
                    tr("共 {count} 张，按「{dim}」分为 {groups} 组").format(
                        count=len(pairs), dim=self.dim_combo.currentText(),
                        groups=len(grouped)))

        header = self.classify_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        for i in range(1, self.classify_table.columnCount()):
            header.setSectionResizeMode(i, QHeaderView.ResizeToContents)

        if mode == "columns" and self._column_groups:
            self._show_group(*self._column_groups[0])
        elif self._rows:
            self.classify_table.selectRow(0)
        else:
            self.stats_label.setText(tr("当前筛选无匹配照片。"))
            self.thumb_list.clear()

    def _fill_columns(self, grouped: dict[str, list], keys: list[str]) -> None:
        """分列视图：主维度每类一列，按时间顺序纵向列照片（最多 6 列/20 行）。"""
        max_columns, max_rows = 6, 20
        shown = keys[:max_columns]
        self._column_groups = [(key, grouped[key]) for key in shown]
        self.classify_table.setColumnCount(max(1, len(shown)))
        if shown:
            self.classify_table.setHorizontalHeaderLabels(
                [tr("{key}（{count}）").format(key=key, count=len(grouped[key]))
                 for key in shown])
        else:
            self.classify_table.setHorizontalHeaderLabels([tr("无数据")])
        rows = min(max((len(grouped[key]) for key in shown), default=0), max_rows)
        for row in range(rows):
            self.classify_table.insertRow(row)
            for col, key in enumerate(shown):
                items = grouped[key]
                if row >= len(items):
                    continue
                unit = items[row][0]
                cell = QTableWidgetItem(unit.path.name)
                cell.setToolTip(str(unit.path))
                self.classify_table.setItem(row, col, cell)
        total = sum(len(p) for p in grouped.values())
        more = tr("（最多显示 6 列，其余类未展开）") if len(keys) > max_columns else ""
        self.classify_summary.setText(
            tr("共 {total} 张，按「{dim}」分列显示 {shown}/{keys} 类{more}；每列最多 {rows} 张预览").format(
                total=total, dim=self.dim_combo.currentText(), shown=len(shown),
                keys=len(keys), more=more, rows=max_rows))

    def _on_row_selected(self, row: int, *_args) -> None:
        if self.view_combo.currentData() == "columns":
            return
        if not (0 <= row < len(self._rows)):
            return
        label, pairs = self._rows[row]
        self._show_group(label, pairs)

    def _on_cell_clicked(self, row: int, col: int) -> None:
        self._on_column_clicked(col)

    def _on_column_clicked(self, col: int) -> None:
        if self.view_combo.currentData() != "columns":
            return
        if 0 <= col < len(self._column_groups):
            self._show_group(*self._column_groups[col])

    def _show_group(self, label: str, pairs: list) -> None:
        units = [p[0] for p in pairs]
        total = sum(u.size for u in units)
        stamps = [self._eff_ts(p) for p in pairs]
        devices = sorted({u.info.model or tr("未知") for u in units})
        lenses = sorted({lens_label(u) for u in units})
        flash_yes = sum(u.info.flash_fired is True for u in units)
        flash_external = sum(u.info.flash_external is True for u in units)
        flash_unknown = sum(u.info.flash_raw is None for u in units)
        self.stats_label.setText(
            tr("<b>{label}</b><br>{count} 张 · {size}<br>{start} → {end}<br>"
               "设备：{devices}<br>镜头：{lenses}<br>闪光：{flash_yes}/{total} 张有闪光；"
               "外接 {external}，未知 {unknown}").format(
                label=label, count=len(units), size=fmt_size(total),
                start=fmt_ts(min(stamps)), end=fmt_ts(max(stamps)),
                devices=', '.join(devices[:3]) + ('…' if len(devices) > 3 else ''),
                lenses=', '.join(lenses[:3]) + ('…' if len(lenses) > 3 else ''),
                flash_yes=flash_yes, total=len(units), external=flash_external,
                unknown=flash_unknown,
            )
        )
        self._load_thumbs(units)

    def _load_thumbs(self, units: list) -> None:
        self.thumb_list.clear()
        self._thumb_items = []
        subset = units[:48]
        if not subset:
            return
        for unit in subset:
            item = QListWidgetItem(unit.path.name)
            item.setToolTip(str(unit.path))
            self.thumb_list.addItem(item)
            self._thumb_items.append((str(unit.path), ""))
        items = [(i, str(u.path)) for i, u in enumerate(subset)]
        if self._thumb_worker and self._thumb_worker.isRunning():
            self._thumb_worker.requestInterruption()
        worker = ThumbWorker(items, str(self.cache), self)
        worker.loaded.connect(lambda result, w=worker: self._on_thumbs_loaded(result, w))
        self._thumb_worker = worker
        worker.start()

    def _on_thumbs_loaded(self, items: list, worker=None) -> None:
        if worker is not None and worker is not self._thumb_worker:
            return
        for photo_id, preview, _err in items:
            if photo_id >= self.thumb_list.count():
                continue
            item = self.thumb_list.item(photo_id)
            if not preview:
                item.setIcon(QIcon())
                continue
            pixmap = QPixmap(preview)
            if not pixmap.isNull():
                item.setIcon(QIcon(pixmap.scaled(132, 100, Qt.KeepAspectRatio,
                                                 Qt.SmoothTransformation)))

    # ---------------- 预检与导入 ----------------

    def _precheck_text(self) -> str | None:
        if not self.scans:
            return None
        pc = precheck(self.scans, self._preset_key(), self._current_group_rules())
        lines = [
            tr("文件 {files} 个，拍摄单元 {units} 个，RAW+JPEG 配对 {pairs} 组").format(
                files=pc.files, units=pc.units, pairs=pc.pairs),
            tr("预计重复 {duplicates}，时间不可靠 {unreliable}，镜头信息缺失 {lens}，闪光信息缺失 {flash}").format(
                duplicates=pc.duplicates, unreliable=pc.unreliable_time,
                lens=pc.missing_lens, flash=pc.missing_flash),
            tr("预计分组：场景 {scenes}，连拍 {bursts}，延时 {delays}，组照 {composites}（HDR/全景/景深）").format(
                scenes=pc.estimated_scenes, bursts=pc.estimated_bursts,
                delays=pc.estimated_delays, composites=pc.estimated_composites),
            tr("不可读 {count}").format(count=pc.unreadable),
        ]
        for rel in pc.relations:
            lines.append(
                tr("{name}：{model}，{files} 文件，关系 {relation}").format(
                    name=Path(rel['path']).name, model=rel['camera_model'] or tr("未知机型"),
                    files=rel['files'],
                    relation=tr(ROLE_LABELS.get(rel['cards'], rel['cards'])),
                )
            )
        if self.copy_check.isChecked() and self.copy_edit.text().strip():
            lines.append(
                tr("复制落盘：{path}，目录模板 {template}，命名 {naming}").format(
                    path=self.copy_edit.text().strip(),
                    template=self.target_edit.text().strip() or tr("默认"),
                    naming=self.naming_edit.text().strip() or tr("保持原名"),
                )
            )
        else:
            lines.append(tr("说明：原地索引，不移动/重命名原图。"))
        return "\n".join(lines)

    def _choose_copy_dir(self) -> None:
        path = QFileDialog.getExistingDirectory(
            self, tr("选择复制目标目录"), self.copy_edit.text().strip() or str(self.root))
        if path:
            self.copy_edit.setText(path)
            self.copy_check.setChecked(True)

    def _on_copy_toggled(self, enabled: bool) -> None:
        self.rule_status.setText(
            tr("复制落盘：来源原图不移动，冲突自动加序号")
            if enabled else tr("原地索引，不移动原图；规则写入导入会话。"))
        self._save_draft()

    def _preset_key(self) -> str:
        data = self.preset_combo.currentData()
        if isinstance(data, dict):
            return str(data.get("preset") or "auto")
        return data or "auto"

    def _load_presets(self) -> None:
        try:
            raw = db.get_setting(self.conn, "import_presets")
            stored = json.loads(raw) if raw else {}
        except Exception:  # noqa: BLE001
            stored = {}
        self._named_presets = stored if isinstance(stored, dict) else {}
        while self.preset_combo.count() > self._builtin_preset_count:
            self.preset_combo.removeItem(self.preset_combo.count() - 1)
        for name, rules in self._named_presets.items():
            if not isinstance(rules, dict):
                continue
            self.preset_combo.addItem(
                tr("预设：{name}").format(name=name),
                {"preset": rules.get("preset", "auto"), "name": name})

    def _on_preset_changed(self) -> None:
        if self._restoring:
            return
        data = self.preset_combo.currentData()
        if isinstance(data, dict):
            self._apply_rule_payload(self._named_presets.get(data.get("name"), {}))
        self._save_draft()

    def _apply_rule_payload(self, rules: dict) -> None:
        self._restoring = True
        try:
            self.target_edit.setText(rules.get("template", self.target_edit.text()))
            self.naming_edit.setText(rules.get("naming", self.naming_edit.text()))
            self.copy_check.setChecked(bool(rules.get("copy_enabled", False)))
            self.copy_edit.setText(rules.get("copy_to", self.copy_edit.text()))
            self.pair_check.setChecked(bool(rules.get("pair", True)))
            self.dedupe_check.setChecked(bool(rules.get("dedupe", True)))
            self.group_check.setChecked(bool(rules.get("group", True)))
            group_rules = {**GROUP_RULES_DEFAULT, **rules.get('group_rules', {})}
            for key, check in self.group_rule_checks.items():
                check.setChecked(bool(group_rules[key]))
            preset = rules.get("preset", "auto")
            if not isinstance(self.preset_combo.currentData(), dict):
                for index in range(self.preset_combo.count()):
                    data = self.preset_combo.itemData(index)
                    if isinstance(data, str) and data == preset:
                        self.preset_combo.setCurrentIndex(index)
                        break
        finally:
            self._restoring = False

    def _sync_group_rule_enabled(self, *_args) -> None:
        for check in self.group_rule_checks.values():
            check.setEnabled(self.group_check.isChecked())

    def _current_group_rules(self) -> dict:
        return {key: check.isChecked() for key, check in self.group_rule_checks.items()}

    def _save_group_rules(self, *_args) -> None:
        if self._restoring:
            return
        self.group_rules = self._current_group_rules()
        db.set_setting(self.conn, GROUP_RULES_SETTING,
                       json.dumps(self.group_rules, ensure_ascii=False))
        self._save_draft()
        self.rule_status.setText(tr("分组识别规则已保存；预检与下次分组会立即采用。"))
        self._rebuild_classification()

    def _rule_payload(self) -> dict:
        return {
            "preset": self._preset_key(),
            "template": self.target_edit.text().strip(),
            "naming": self.naming_edit.text().strip(),
            "copy_enabled": self.copy_check.isChecked(),
            "copy_to": self.copy_edit.text().strip(),
            "pair": self.pair_check.isChecked(),
            "dedupe": self.dedupe_check.isChecked(),
            "group": self.group_check.isChecked(),
            "group_rules": self._current_group_rules(),
        }

    def _save_named_preset(self) -> None:
        name, ok = QInputDialog.getText(self, tr("保存规则预设"), tr("预设名称："))
        if not ok or not name.strip():
            return
        name = name.strip()
        self._named_presets[name] = self._rule_payload()
        db.set_setting(self.conn, "import_presets",
                       json.dumps(self._named_presets, ensure_ascii=False))
        self._load_presets()
        for index in range(self.preset_combo.count()):
            data = self.preset_combo.itemData(index)
            if isinstance(data, dict) and data.get("name") == name:
                self.preset_combo.setCurrentIndex(index)
                break
        self.rule_status.setText(tr("已保存规则预设「{name}」。").format(name=name))

    def _delete_named_preset(self) -> None:
        data = self.preset_combo.currentData()
        if not isinstance(data, dict):
            QMessageBox.information(self, tr("删除规则预设"),
                                    tr("请先在“规则预设”下拉中选择一个已保存的预设。"))
            return
        name = data.get("name")
        if QMessageBox.question(self, tr("删除规则预设"),
                                tr("删除预设「{name}」？").format(name=name)) \
                != QMessageBox.Yes:
            return
        self._named_presets.pop(name, None)
        db.set_setting(self.conn, "import_presets",
                       json.dumps(self._named_presets, ensure_ascii=False))
        self._load_presets()
        self.preset_combo.setCurrentIndex(0)
        self.rule_status.setText(tr("已删除规则预设「{name}」。").format(name=name))

    def _save_draft(self, *_args) -> None:
        """保存导入工作台草稿，供异常退出或下次启动恢复。"""
        if self._restoring:
            return
        data = {
            "sources": [str(path) for path in self.source_paths],
            "time_offsets": {str(scan.root): scan.time_offset_sec for scan in self.scans},
            "camera_labels": {str(scan.root): getattr(scan, "camera_label", None)
                              for scan in self.scans},
            "template": self.target_edit.text(),
            "naming": self.naming_edit.text(),
            "copy_enabled": self.copy_check.isChecked(),
            "copy_to": self.copy_edit.text(),
            "pair": self.pair_check.isChecked(),
            "dedupe": self.dedupe_check.isChecked(),
            "group": self.group_check.isChecked(),
            "group_rules": self._current_group_rules(),
            "preset": self._preset_key(),
            "merge": self.merge_override,
        }
        try:
            db.set_setting(self.conn, "import_draft", json.dumps(data, ensure_ascii=False))
        except Exception:  # noqa: BLE001
            pass

    def _restore_draft(self) -> None:
        try:
            raw = db.get_setting(self.conn, "import_draft")
            data = json.loads(raw) if raw else None
        except Exception:  # noqa: BLE001
            return
        if not isinstance(data, dict):
            return
        self._restoring = True
        try:
            self.target_edit.setText(data.get("template", self.target_edit.text()))
            self.naming_edit.setText(data.get("naming", self.naming_edit.text()))
            self.copy_check.setChecked(bool(data.get("copy_enabled", False)))
            self.copy_edit.setText(data.get("copy_to", ""))
            self.pair_check.setChecked(bool(data.get("pair", True)))
            self.dedupe_check.setChecked(bool(data.get("dedupe", True)))
            self.group_check.setChecked(bool(data.get("group", True)))
            preset_index = self.preset_combo.findData(data.get("preset"))
            if preset_index >= 0:
                self.preset_combo.setCurrentIndex(preset_index)
            self.merge_override = data.get("merge")
            self._pending_draft = data
            self.source_paths = [
                Path(path) for path in data.get("sources", []) if Path(path).exists()
            ]
        finally:
            self._restoring = False
        if self.source_paths:
            self.rule_status.setText(tr("已恢复上次导入草稿，正在重新扫描…"))
            self._start_scan()

    def _show_precheck(self) -> None:
        text = self._precheck_text()
        if text is None:
            QMessageBox.information(self, tr("预检"), tr("请先添加并扫描来源。"))
            return
        QMessageBox.information(self, tr("导入预检"), text)

    def _do_import(self) -> None:
        if not self.scans:
            QMessageBox.information(self, tr("导入"), tr("请先添加并扫描来源。"))
            return
        text = self._precheck_text() or ""
        answer = QMessageBox.question(self, tr("确认导入"), text + "\n\n" + tr("开始导入？"))
        if answer != QMessageBox.Yes:
            return

        copy_enabled = self.copy_check.isChecked()
        copy_to = self.copy_edit.text().strip()
        if copy_enabled and not copy_to:
            QMessageBox.warning(self, tr("导入"), tr("已启用复制落盘，请选择目标目录。"))
            return
        template = _normalize_template(
            self.target_edit.text().strip() or "{shoot_date}/{camera}/{lens}")
        name_text = self.naming_edit.text().strip()
        if not copy_enabled or name_text in ("", "保持原名"):
            name_template = None
        elif "{" not in name_text:
            name_template = name_text + "_{stem}"
        else:
            name_template = _normalize_template(name_text)
        if not copy_enabled:
            copy_to = ""

        rules = {
            "target_template": self.target_edit.text().strip(),
            "naming": self.naming_edit.text().strip(),
            "pair": self.pair_check.isChecked(),
            "dedupe": self.dedupe_check.isChecked(),
            "dedupe_hash": True,
            "background": True,
            "preset": self._preset_key(),
            "time_offsets": {str(s.root): s.time_offset_sec for s in self.scans},
            "group_rules": self._current_group_rules(),
        }
        self._set_busy(True)
        self.rule_status.setText(tr("导入中（后台索引）…"))
        worker = ImportWorker(
            self.db_file, str(self.root), self.root.name, self.scans, rules,
            self.merge_override, self.group_check.isChecked(),
            self._preset_key(), self,
            copy_to=copy_to or None, template=template, name_template=name_template,
        )
        worker.done.connect(self._on_imported)
        worker.failed.connect(self._on_import_failed)
        worker.finished.connect(lambda: self._set_busy(False))
        self._import_worker = worker
        worker.start()

    def _on_imported(self, info: dict) -> None:
        self._set_busy(False)
        grouped = info.get("grouped") or {}
        by_type = grouped.get("by_type", {})
        summary = "，".join(f"{tr(k)} {v}" for k, v in by_type.items() if v) or tr("未分组")
        text = tr("新增 {imported}，已存在跳过 {skipped}，重复 {duplicates}，配对 {paired}{copied}。").format(
            imported=info['imported'], skipped=info['skipped'],
            duplicates=info['duplicates'], paired=info['paired'],
            copied=tr("，复制 {copied}").format(copied=info.get('copied', 0))
            if info.get("copied") else "",
        ) + "\n" + tr("分组：{summary}").format(summary=summary)
        self.rule_status.setText(tr("导入完成：{text}").format(text=text.replace("\n", " ")))
        QMessageBox.information(self, tr("导入完成"), text)
        self.imported.emit(info)

    def _on_import_failed(self, message: str) -> None:
        self._set_busy(False)
        self.rule_status.setText(tr_dynamic(message))
        QMessageBox.critical(self, tr("导入失败"), tr_dynamic(message))

    def _set_busy(self, busy: bool) -> None:
        for widget in (self.btn_add, self.btn_relation, self.btn_offset, self.btn_align,
                       self.btn_clear, self.btn_camera, self.btn_precheck, self.btn_import):
            widget.setEnabled(not busy)
        self.btn_import.setText(tr("导入中…") if busy else tr("开始导入"))

    def shutdown(self) -> None:
        self._save_draft()
        for worker in (self._scan_worker, self._import_worker, self._thumb_worker):
            if worker and worker.isRunning():
                worker.wait(2000)
