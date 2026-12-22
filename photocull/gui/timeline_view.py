"""固定高度、可横向滚动的场景与分组时间轴。"""

from __future__ import annotations

from datetime import datetime
import math
from statistics import median

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QFontMetricsF, QPainter, QPen
from PySide6.QtWidgets import (
    QGraphicsItem, QGraphicsRectItem, QGraphicsScene, QGraphicsSimpleTextItem,
    QGraphicsView, QVBoxLayout, QWidget,
)

from ..i18n import tr


_TYPE_LABELS = {
    "burst": "连拍", "delay": "延时", "hdr": "HDR 分组",
    "pano": "全景分组", "focus_stack": "景深分组", "manual": "手动指定",
}
_GROUP_STYLES = {
    "burst": ("#e8f0ff", "#577db5", Qt.BrushStyle.SolidPattern),
    "delay": ("#fff2d5", "#9d742c", Qt.BrushStyle.BDiagPattern),
    "hdr": ("#f1e8fc", "#8b60ac", Qt.BrushStyle.Dense6Pattern),
    "pano": ("#e0f3f0", "#408c82", Qt.BrushStyle.HorPattern),
    "focus_stack": ("#fce8ef", "#b36985", Qt.BrushStyle.CrossPattern),
    "manual": ("#e9edf2", "#758296", Qt.BrushStyle.SolidPattern),
}


def _timestamp(value) -> float | None:
    if value is None:
        return None
    try:
        value = float(value)
        if math.isfinite(value):
            datetime.fromtimestamp(value)
            return value
    except (TypeError, ValueError, OverflowError, OSError):
        pass
    return None


def _bounds(data: dict) -> tuple[float | None, float | None]:
    start = _timestamp(data.get("start_ts"))
    end = _timestamp(data.get("end_ts"))
    if start is not None and end is not None and end < start:
        start, end = end, start
    return start, end


def _sort_key(data: dict) -> float:
    start, end = _bounds(data)
    return start if start is not None else end if end is not None else math.inf


def _duration(data: dict) -> float:
    start, end = _bounds(data)
    return end - start if start is not None and end is not None else 0.0


def _format_time(value: float | None, full: bool = False, group: bool = False) -> str:
    if value is None:
        return tr("未知")
    date = datetime.fromtimestamp(value)
    if full:
        return date.isoformat(sep=" ", timespec="milliseconds")
    return date.strftime("%H:%M" if group else "%m-%d %H:%M")


def _time_range(data: dict, full: bool = False, group: bool = False) -> str:
    start, end = _bounds(data)
    return f"{_format_time(start, full, group)} → {_format_time(end, full, group)}"


def _counts(data: dict) -> str:
    return tr("{frames} 帧 · 待处理 {pending}").format(
        frames=data.get("frames", 0), pending=data.get("pending", 0),
    )


def _title(data: dict, kind: str) -> str:
    if kind == "scene":
        label = tr("场景")
    elif data["id"] == 0:
        label = tr("未分组照片")
    else:
        group_type = data.get("type", "")
        label = tr(_TYPE_LABELS.get(group_type, group_type or "分组"))
    name = data.get("name")
    title = f"{label} #{data['id']}" + (f" · {name}" if name else "")
    if data.get("protected"):
        title = f"[{tr('已保护')}] {title}"
    if data.get("user_confirmed"):
        title = f"[{tr('用户已确认')}] {title}"
    return title


def _tooltip(data: dict, kind: str) -> str:
    lines = [_title(data, kind), f"{tr('时间范围')}：{_time_range(data, full=True)}", _counts(data)]
    if kind == "group" and data.get("confidence") is not None:
        lines.append(tr("置信度：{confidence}").format(confidence=data["confidence"]))
    return "\n".join(lines)


class _TimelineItem(QGraphicsRectItem):
    def __init__(self, width, height, kind, item_id, activate, parent=None,
                 rename_scene=None):
        super().__init__(0, 0, width, height, parent)
        self.setData(0, kind)
        self.setData(1, item_id)
        self.setAcceptedMouseButtons(Qt.MouseButton.LeftButton)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._activate = activate
        self._rename_scene = rename_scene
        self.normal_pen = QPen(QColor("#d0d9e6"), 1)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            event.accept()
            self._activate(self.data(0), self.data(1))
        else:
            event.ignore()

    def mouseDoubleClickEvent(self, event):
        if (event.button() == Qt.MouseButton.LeftButton and self.data(0) == "scene"
                and self._rename_scene):
            event.accept()
            self._rename_scene(self.data(1))
        else:
            super().mouseDoubleClickEvent(event)


class _TimelineView(QGraphicsView):
    viewport_resized = Signal()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.viewport_resized.emit()

    def wheelEvent(self, event):
        delta = event.pixelDelta()
        amount = delta.x() or delta.y()
        if not amount:
            angle = event.angleDelta()
            amount = (angle.x() or angle.y()) / 120 * self.horizontalScrollBar().singleStep() * 3
        if amount:
            bar = self.horizontalScrollBar()
            bar.setValue(bar.value() - round(amount))
            event.accept()
        else:
            super().wheelEvent(event)


class SceneTimeline(QWidget):
    group_selected = Signal(int)
    scene_selected = Signal(int)
    scene_rename_requested = Signal(int)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setAccessibleName(tr("场景时间轴"))
        self.setFixedHeight(166)
        self.scene = QGraphicsScene(self)
        self.view = _TimelineView(self)
        self.view.setScene(self.scene)
        self.view.setAccessibleName(tr("场景时间轴"))
        self.view.viewport().setAccessibleName(tr("场景时间轴"))
        self.view.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.view.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self.view.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.view.horizontalScrollBar().setSingleStep(40)
        self.view.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.view.setBackgroundBrush(QColor("#f7f8fa"))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.view)
        self.group_items: dict[int, QGraphicsRectItem] = {}
        self.scene_items: dict[int, QGraphicsRectItem] = {}
        self._current_group_id: int | None = None
        self.view.viewport_resized.connect(self._ensure_current_visible)
        self.set_data([], [], None)

    def set_data(self, scenes: list[dict], detached: list[dict], ungrouped: dict | None):
        self.group_items.clear()
        self.scene_items.clear()
        self.scene.clear()
        all_groups = [group for scene in scenes for group in scene.get("groups", [])]
        all_groups.extend(detached)
        if ungrouped is not None:
            all_groups.append(ungrouped)
        durations = [duration for group in all_groups if (duration := _duration(group)) > 0]
        unit = median(durations) if durations else 1.0
        blocks = [(scene, "scene") for scene in scenes]
        blocks.extend((group, "group") for group in detached)
        if ungrouped is not None:
            blocks.append((ungrouped, "group"))
        blocks.sort(key=lambda block: _sort_key(block[0]))
        x = 8.0
        previous_end = None
        for data, kind in blocks:
            start, end = _bounds(data)
            gap_width, gap_tip = self._gap(previous_end, start, unit)
            if x > 8:
                if gap_tip:
                    self._draw_gap(x, 79, gap_width, gap_tip)
                x += gap_width
            if kind == "scene":
                width = self._draw_scene(data, x, unit)
            else:
                width = self._group_width(data, unit)
                self._draw_group(data, x, 69, width)
            x += width
            if end is not None:
                previous_end = max(previous_end, end) if previous_end is not None else end
            else:
                previous_end = None
        if not blocks:
            label = self.scene.addSimpleText(tr("暂无场景或分组"), self._font())
            label.setBrush(QColor("#758296"))
            label.setPos(12, 55)
        self.scene.setSceneRect(0, 0, max(1, x + 8), 142)
        self.set_current_group(self._current_group_id)

    def set_current_group(self, group_id: int | None):
        previous = self.group_items.get(self._current_group_id)
        if previous is not None:
            previous.setPen(previous.normal_pen)
        self._current_group_id = group_id
        current = self.group_items.get(group_id)
        if current is not None:
            current.setPen(QPen(QColor("#245fd0"), 3))
        self._ensure_current_visible()

    def showEvent(self, event):
        super().showEvent(event)
        self._ensure_current_visible()

    def _ensure_current_visible(self):
        item = self.group_items.get(self._current_group_id)
        if item is not None:
            self.view.ensureVisible(item, 12, 0)

    def _activate(self, kind: str, item_id: int):
        if kind == "scene":
            self.scene_selected.emit(item_id)
        else:
            self.set_current_group(item_id)
            self.group_selected.emit(item_id)

    def _font(self, bold=False) -> QFont:
        font = QFont(self.font())
        font.setPointSizeF(8.5)
        font.setBold(bold)
        return font

    def _text(self, parent, text, x, y, width, bold=False):
        font = self._font(bold)
        label = QGraphicsSimpleTextItem(parent)
        label.setFont(font)
        label.setText(QFontMetricsF(font).elidedText(text, Qt.TextElideMode.ElideRight, width))
        label.setBrush(QColor("#263448"))
        label.setPos(x, y)
        label.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        label.setToolTip(parent.toolTip())
        return label

    @staticmethod
    def _group_width(data: dict, unit: float) -> float:
        return max(100.0, min(360.0, _duration(data) / unit * 180.0))

    @staticmethod
    def _gap(previous_end, start, unit):
        if previous_end is None or start is None or start <= previous_end:
            return 12.0, None
        seconds = start - previous_end
        natural_width = seconds / unit * 180.0
        if seconds >= 60 or natural_width > 48:
            tip = tr("长空白已压缩：{start} → {end}（{seconds} 秒）").format(
                start=_format_time(previous_end, full=True), end=_format_time(start, full=True),
                seconds=f"{seconds:g}",
            )
            return 32.0, tip
        return max(12.0, natural_width), None

    def _draw_gap(self, x, y, width, tooltip, parent=None):
        marker = QGraphicsRectItem(0, 0, width, 34, parent)
        if parent is None:
            self.scene.addItem(marker)
        marker.setPos(x, y)
        marker.setPen(QPen(Qt.PenStyle.NoPen))
        marker.setBrush(QBrush(QColor("#e5e9ef"), Qt.BrushStyle.BDiagPattern))
        marker.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        marker.setToolTip(tooltip)
        self._text(marker, "//", 6, 8, width - 8, bold=True)

    def _draw_scene(self, data, x, unit):
        groups = sorted(data.get("groups", []), key=_sort_key)
        group_layout = []
        offset = 10.0
        previous_end = None
        scene_start, scene_end = _bounds(data)
        if groups and scene_start is not None and scene_end is not None and scene_end > scene_start:
            scene_duration = scene_end - scene_start
            scale = max(0.02, min(0.3, 640.0 / scene_duration))
            for group in groups:
                start, end = _bounds(group)
                if start is None or end is None:
                    offset = max(offset, 10.0 + 100.0)
                    width = self._group_width(group, unit)
                    group_layout.append((group, offset, width, 12.0, None))
                    offset += width
                    continue
                group_x = 10.0 + max(0.0, start - scene_start) * scale
                group_width = max(100.0, min(360.0, max(0.0, end - start) * scale))
                gap_width, gap_tip = self._gap(previous_end, start, unit)
                group_x = max(group_x, offset + (gap_width if group_layout else 0.0))
                group_layout.append((group, group_x, group_width, gap_width, gap_tip))
                offset = max(offset, group_x + group_width)
                previous_end = max(previous_end, end) if previous_end is not None else end
        else:
            for group in groups:
                start, end = _bounds(group)
                gap_width, gap_tip = self._gap(previous_end, start, unit)
                if group_layout:
                    offset += gap_width
                group_width = self._group_width(group, unit)
                group_layout.append((group, offset, group_width, gap_width, gap_tip))
                offset += group_width
                if end is not None:
                    previous_end = max(previous_end, end) if previous_end is not None else end
                else:
                    previous_end = None
        width = max(250.0, offset + 10)
        item = QGraphicsRectItem(0, 0, width, 132)
        item.setPos(x, 6)
        item.setPen(QPen(QColor("#c7d3e2"), 1))
        item.setBrush(QColor("#e9eff8"))
        item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        item.setToolTip(_tooltip(data, "scene"))
        self.scene.addItem(item)
        title = _TimelineItem(width - 16, 20, "scene", data["id"], self._activate, item,
                              self.scene_rename_requested.emit)
        title.setPos(8, 2)
        title.setPen(QPen(Qt.PenStyle.NoPen))
        title.setBrush(QColor("#dce6f4"))
        title.setToolTip(_tooltip(data, "scene") + "\n" + tr("单击跳转，双击重命名场景"))
        self.scene_items[data["id"]] = title
        self._text(title, _title(data, "scene"), 4, 1, width - 24, bold=True)
        self._text(item, _time_range(data), 10, 24, width - 20)
        self._text(item, _counts(data), 10, 43, width - 20)
        for group, offset, group_width, gap_width, gap_tip in group_layout:
            if gap_tip:
                self._draw_gap(offset - gap_width, 73, gap_width, gap_tip, item)
            self._draw_group(group, offset, 63, group_width, item)
        return width

    def _draw_group(self, data, x, y, width, parent=None):
        item = _TimelineItem(width, 64, "group", data["id"], self._activate, parent)
        if parent is None:
            self.scene.addItem(item)
        item.setPos(x, y)
        background, border, pattern = _GROUP_STYLES.get(data.get("type"), _GROUP_STYLES["manual"])
        item.normal_pen = QPen(QColor(border), 1)
        item.setPen(item.normal_pen)
        item.setBrush(QColor(background))
        item.setToolTip(_tooltip(data, "group"))
        self.group_items[data["id"]] = item
        if pattern != Qt.BrushStyle.SolidPattern:
            stripe = QGraphicsRectItem(0, 0, 6, 64, item)
            stripe.setPen(QPen(Qt.PenStyle.NoPen))
            stripe.setBrush(QBrush(QColor(border), pattern))
            stripe.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
            stripe.setToolTip(item.toolTip())
        self._text(item, _title(data, "group"), 10, 4, width - 16, bold=True)
        self._text(item, _time_range(data, group=True), 10, 24, width - 16)
        self._text(item, _counts(data), 10, 44, width - 16)
        return item
