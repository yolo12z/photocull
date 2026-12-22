"""连拍对比：2—4 宫格同步缩放/平移、AI 理由、决策与撤销。"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import Qt, Signal, QTimer, QSize, QRect, QRectF, QPoint
from PySide6.QtGui import (
    QColor, QFont, QKeySequence, QPainter, QPen, QPixmap, QShortcut,
)
from PySide6.QtWidgets import (
    QComboBox, QDialog, QFrame, QGraphicsPixmapItem, QGraphicsScene, QGraphicsView,
    QGridLayout, QHBoxLayout, QInputDialog, QLabel, QListWidget, QListWidgetItem, QListView,
    QMessageBox, QProgressBar, QPushButton, QRubberBand, QSplitter, QTextBrowser,
    QVBoxLayout, QWidget,
)

from .. import db
from ..actions import apply_decisions, undo_last
from ..config import FULL_PIXMAP_CACHE_MB, PIXMAP_CACHE_MB, cache_dir, db_path
from ..grouping import (
    COMPOSITE_TYPES, confirm_group, merge_groups, redo_manual_group_op, rename_group,
    set_group_protected, split_group, undo_manual_group_op,
)
from ..i18n import tr, tr_dynamic
from ..people import list_people
from ..preview import resolve_full_image
from ..report import build_report
from ..xmp import export_decisions, export_lightroom_plugin, precheck_export
from ..scoring import group_ranking
from .scoring_settings import ScoringSettingsDialog
from .people_dialog import PeopleDialog
from .timeline_view import SceneTimeline
from .workers import PeopleWorker, ProxyWorker, ScoreWorker

TYPE_LABELS = {
    "burst": "连拍", "delay": "延时", "hdr": "HDR",
    "pano": "全景", "focus_stack": "景深", "manual": "手动",
}
STATE_LABELS = {"keep": "✓", "reject": "✗", "maybe": "?", "pending": "·"}
# 这些标签只说明相机写过对焦字段，不含坐标，不能据此猜测画面位置。
AF_UNKNOWN_LABELS = {"", "Unknown", "unknown", "Not set", "None", "none"}


def fmt_ts(ts: float | None) -> str:
    if not ts:
        return "-"
    return datetime.fromtimestamp(ts).strftime("%m-%d %H:%M")


def trim_pixmap_cache(cache: dict[int, QPixmap], budget_bytes: int,
                      keep: set[int]) -> None:
    """按插入顺序淘汰非当前宫格的 pixmap；当前宫格即使超预算也保留。"""
    def size_of(pixmap: QPixmap) -> int:
        return max(0, pixmap.width()) * max(0, pixmap.height()) * 4

    total = sum(size_of(pixmap) for pixmap in cache.values())
    for photo_id in list(cache):
        if total <= budget_bytes:
            break
        if photo_id in keep:
            continue
        total -= size_of(cache.pop(photo_id))


class SyncImageView(QGraphicsView):
    view_changed = Signal(float, object)
    clicked = Signal()
    focus_point = Signal(float, float)
    focus_rect = Signal(float, float, float, float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self._item = QGraphicsPixmapItem()
        self._scene.addItem(self._item)
        self.setScene(self._scene)
        self.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setStyleSheet("background:#111417; border:none;")
        self._syncing = False
        self._has_image = False
        self._af_rects: list[tuple[float, float, float, float]] = []
        self._af_visible = True
        self._face_rects: list[tuple[float, float, float, float]] = []
        self._face_closed = False
        self._face_visible = True
        self._hotspot_select = False
        self._selecting = False
        self._selection_origin = None
        self._rubber: QRubberBand | None = None
        self.setAccessibleName("图像对比视图")

    def set_af_rectangles(self, rectangles) -> None:
        self._af_rects = list(rectangles or [])
        self.viewport().update()

    def set_af_visible(self, visible: bool) -> None:
        self._af_visible = bool(visible)
        self.viewport().update()

    def af_visible(self) -> bool:
        return self._af_visible

    def set_face_rectangles(self, rectangles, closed: bool = False) -> None:
        self._face_rects = list(rectangles or [])
        self._face_closed = bool(closed)
        self.viewport().update()

    def set_face_visible(self, visible: bool) -> None:
        self._face_visible = bool(visible)
        self.viewport().update()

    def face_visible(self) -> bool:
        return self._face_visible

    def drawForeground(self, painter, rect) -> None:
        super().drawForeground(painter, rect)
        if not self._has_image:
            return
        bounds = self.sceneRect()
        if not bounds.width() or not bounds.height():
            return
        face_rects = self._face_rects if self._face_visible else []
        af_rects = self._af_rects if self._af_visible else []
        if not face_rects and not af_rects:
            return
        painter.save()
        # 切到视口坐标绘制，避免缩放时框线变粗、编号文字被放大。
        painter.resetTransform()
        if face_rects:
            color = QColor(255, 80, 80) if self._face_closed else QColor(0, 200, 255)
            self._draw_boxes(painter, face_rects, color, bounds)
        if af_rects:
            self._draw_boxes(painter, af_rects, QColor(255, 196, 0), bounds, numbered=True)
        painter.restore()

    def _draw_boxes(self, painter, rectangles, color: QColor, bounds: QRectF,
                    numbered: bool = False) -> None:
        painter.setPen(QPen(color, 2))
        font = QFont(painter.font())
        font.setPointSize(9)
        painter.setFont(font)
        multiple = numbered and len(rectangles) > 1
        for index, (x, y, width, height) in enumerate(rectangles, start=1):
            scene_rect = QRectF(x * bounds.width(), y * bounds.height(),
                                width * bounds.width(), height * bounds.height())
            target = self.mapFromScene(scene_rect).boundingRect()
            painter.drawRect(target)
            if multiple:
                painter.drawText(target.topLeft() + QPoint(3, 12), str(index))

    def set_hotspot_select(self, enabled: bool) -> None:
        self._hotspot_select = enabled

    def has_image(self) -> bool:
        return self._has_image

    def load_pixmap(self, pixmap: QPixmap) -> None:
        self._item.setPixmap(pixmap)
        self._scene.setSceneRect(self._item.boundingRect())
        self._has_image = not pixmap.isNull()
        self.fit()

    def fit(self) -> None:
        if not self._has_image:
            return
        self.resetTransform()
        self.fitInView(self._item, Qt.KeepAspectRatio)

    def clear_image(self) -> None:
        self._item.setPixmap(QPixmap())
        self._has_image = False

    def current_scale(self) -> float:
        return self.transform().m11()

    def center_point(self):
        return self.mapToScene(self.viewport().rect().center())

    def apply_sync(self, scale: float, center) -> None:
        if not self._has_image:
            return
        self._syncing = True
        self.resetTransform()
        self.scale(scale, scale)
        self.centerOn(center)
        self._syncing = False

    def scene_norm_center(self) -> tuple[float, float]:
        """返回视口中心在图像中的归一化坐标，便于跨分辨率同步。"""
        rect = self.sceneRect()
        if not self._has_image or not rect.width() or not rect.height():
            return 0.5, 0.5
        center = self.center_point()
        return center.x() / rect.width(), center.y() / rect.height()

    def apply_sync_norm(self, scale: float, nx: float, ny: float) -> None:
        if not self._has_image:
            return
        rect = self.sceneRect()
        self._syncing = True
        self.resetTransform()
        self.scale(scale, scale)
        self.centerOn(rect.width() * nx, rect.height() * ny)
        self._syncing = False

    def replace_pixmap(self, pixmap: QPixmap) -> None:
        """替换图像但保留当前缩放与归一化中心（用于全分辨率/闪烁切换）。"""
        scale = self.current_scale() if self._has_image else 1.0
        nx, ny = self.scene_norm_center()
        self._item.setPixmap(pixmap)
        self._scene.setSceneRect(self._item.boundingRect())
        self._has_image = not pixmap.isNull()
        if self._has_image:
            self.apply_sync_norm(scale, nx, ny)

    def _emit_view(self) -> None:
        if not self._syncing and self._has_image:
            self.view_changed.emit(self.current_scale(), self.center_point())

    def wheelEvent(self, event) -> None:
        if not self._has_image:
            return
        factor = 1.25 if event.angleDelta().y() > 0 else 0.8
        new_scale = self.current_scale() * factor
        if 0.05 <= new_scale <= 8.0:
            self.scale(factor, factor)
            self._emit_view()
        event.accept()

    def scrollContentsBy(self, dx: int, dy: int) -> None:
        super().scrollContentsBy(dx, dy)
        self._emit_view()

    def mousePressEvent(self, event) -> None:
        self.clicked.emit()
        if (self._has_image and self._hotspot_select
                and event.button() == Qt.LeftButton
                and event.modifiers() & Qt.ShiftModifier):
            self._selecting = True
            self._selection_origin = event.position().toPoint()
            if self._rubber is None:
                self._rubber = QRubberBand(QRubberBand.Rectangle, self)
            self._rubber.setGeometry(QRect(self._selection_origin, QSize()))
            self._rubber.show()
            event.accept()
            return
        if self._has_image and event.button() == Qt.LeftButton:
            rect = self.sceneRect()
            point = self.mapToScene(event.position().toPoint())
            if rect.width() and rect.height():
                self.focus_point.emit(point.x() / rect.width(), point.y() / rect.height())
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._selecting and self._rubber is not None:
            rect = QRect(self._selection_origin, event.position().toPoint()).normalized()
            self._rubber.setGeometry(rect)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._selecting and self._rubber is not None:
            rect = self._rubber.geometry()
            self._rubber.hide()
            self._selecting = False
            if rect.width() > 4 and rect.height() > 4:
                scene_rect = self.sceneRect()
                top_left = self.mapToScene(rect.topLeft())
                bottom_right = self.mapToScene(rect.bottomRight())
                if scene_rect.width() and scene_rect.height():
                    nx = max(0.0, top_left.x() / scene_rect.width())
                    ny = max(0.0, top_left.y() / scene_rect.height())
                    nw = min(1.0 - nx, (bottom_right.x() - top_left.x()) / scene_rect.width())
                    nh = min(1.0 - ny, (bottom_right.y() - top_left.y()) / scene_rect.height())
                    if nw > 0 and nh > 0:
                        self.focus_rect.emit(nx, ny, nw, nh)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        self.fit()
        self._emit_view()
        super().mouseDoubleClickEvent(event)


class ComparePanel(QFrame):
    activated = Signal(int)
    focused = Signal(int, float, float)
    rect_selected = Signal(int, float, float, float, float)

    def __init__(self, index: int, parent=None):
        super().__init__(parent)
        self.index = index
        self.setObjectName("Panel")
        self.setProperty("active", False)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)
        self.view = SyncImageView(self)
        layout.addWidget(self.view, 1)
        self.caption = QLabel("加载中…")
        self.caption.setObjectName("Hint")
        self.caption.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.caption)
        self.badge = QLabel("", self.view)
        self.badge.setObjectName("Badge")
        self.badge.hide()
        self.view.clicked.connect(lambda: self.activated.emit(self.index))
        self.view.focus_point.connect(
            lambda nx, ny: self.focused.emit(self.index, nx, ny))
        self.view.focus_rect.connect(
            lambda nx, ny, nw, nh: self.rect_selected.emit(self.index, nx, ny, nw, nh))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.badge.adjustSize()
        self.badge.move(10, 10)

    def set_active(self, active: bool) -> None:
        self.setProperty("active", active)
        self.style().unpolish(self)
        self.style().polish(self)

    def set_badge(self, text: str, peak: bool = False) -> None:
        self.badge.setObjectName("Peak" if peak else "Badge")
        self.badge.setText(text)
        self.badge.setVisible(bool(text))
        self.badge.adjustSize()
        self.style().unpolish(self.badge)
        self.style().polish(self.badge)

    def set_caption(self, text: str) -> None:
        self.caption.setText(text)


class ComparePage(QWidget):
    def __init__(self, conn, project_id: int, root: Path, parent=None):
        super().__init__(parent)
        self.conn = conn
        self.project_id = project_id
        self.root = Path(root)
        self.cache = cache_dir(self.root)
        self.rows: list[dict] = []
        self.compare_rows: list[dict] = []
        self.panels: list[ComparePanel] = []
        self.group_id: int | None = None
        self._group_name: str | None = None
        self.active_index = 0
        self.peak_id = None
        self.reference_id = None
        self._darkroom_active = False
        self._darkroom_was_maximized = False
        self._darkroom_was_fullscreen = False
        self._darkroom_sidebar_visible = True
        self._darkroom_toolbar_visible = True
        self._darkroom_bottom_visible = True
        self._darkroom_timeline_visible = True
        self._darkroom_ungrouped_visible = False
        self._pixmaps: dict[int, QPixmap] = {}
        self._full_pixmaps: dict[int, QPixmap] = {}
        self._preview_worker = None
        self._score_worker = None
        self._people_worker = None
        self.person_id: int | None = None
        self.camera_key: str | None = None
        self._camera_labels: dict[str, str] = {}
        self._syncing = False
        self._one_to_one = False
        self._sync_enabled = True
        self._compare_set_active = False
        self._compare_set_layout = None
        self._hotspot_mode = False
        self._blink_active = False
        self._blink_pair: tuple[QPixmap, QPixmap] | None = None
        self._blink_show_second = False
        self._blink_timer = QTimer(self)
        self._blink_timer.setInterval(500)
        self._blink_timer.timeout.connect(self._blink_tick)
        self._build_ui()
        self._refresh_people()
        self._restore_session()
        self._install_shortcuts()
        self.setFocusPolicy(Qt.StrongFocus)

    # ---------------- UI ----------------

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        self.toolbar = QFrame()
        toolbar = QHBoxLayout(self.toolbar)
        toolbar.setContentsMargins(0, 0, 0, 0)
        toolbar.addWidget(QLabel("分组"))
        self.group_combo = QComboBox()
        self.group_combo.setMinimumWidth(360)
        self.group_combo.currentIndexChanged.connect(self._on_group_changed)
        toolbar.addWidget(self.group_combo)
        self.btn_prev = QPushButton("上一组")
        self.btn_next = QPushButton("下一组")
        self.btn_unfinished = QPushButton("下一未完成组")
        self.btn_prev.clicked.connect(lambda: self._step_group(-1))
        self.btn_next.clicked.connect(lambda: self._step_group(1))
        self.btn_unfinished.clicked.connect(self._jump_unfinished)
        for b in (self.btn_prev, self.btn_next, self.btn_unfinished):
            toolbar.addWidget(b)
        self.btn_rename = QPushButton("重命名")
        self.btn_rename.clicked.connect(self._rename_group)
        self.btn_protect = QPushButton("保护本组")
        self.btn_protect.setCheckable(True)
        self.btn_protect.setToolTip("保护后重分组不会覆盖本组；低置信组照请先人工核对")
        self.btn_protect.toggled.connect(self._toggle_protect)
        self.btn_confirm = QPushButton("确认组照")
        self.btn_confirm.setToolTip("仅组照候选可用；确认后整组保护，重分组不会覆盖")
        self.btn_confirm.clicked.connect(self._confirm_current_group)
        toolbar.addWidget(self.btn_rename)
        toolbar.addWidget(self.btn_protect)
        toolbar.addWidget(self.btn_confirm)

        toolbar.addWidget(QLabel("宫格"))
        self.layout_combo = QComboBox()
        for n in (2, 3, 4):
            self.layout_combo.addItem(f"{n} 张", n)
        self.layout_combo.setCurrentIndex(1)
        self.layout_combo.currentIndexChanged.connect(self._on_layout_changed)
        toolbar.addWidget(self.layout_combo)
        toolbar.addWidget(QLabel(tr("机位")))
        self.camera_combo = QComboBox()
        self.camera_combo.setAccessibleName(tr("机位筛选"))
        self.camera_combo.setToolTip(tr("按序列号优先，否则型号筛选；无序列号的同型号机身无法区分"))
        self.camera_combo.currentIndexChanged.connect(self._on_camera_changed)
        toolbar.addWidget(self.camera_combo)
        toolbar.addWidget(QLabel("人物"))
        self.person_combo = QComboBox()
        self.person_combo.setToolTip("只看包含所选人物的照片；不修改任何决策")
        self.person_combo.currentIndexChanged.connect(self._on_person_changed)
        toolbar.addWidget(self.person_combo)
        self.btn_manage_people = QPushButton(tr("管理人物"))
        self.btn_manage_people.clicked.connect(self._open_people_dialog)
        toolbar.addWidget(self.btn_manage_people)
        toolbar.addStretch(1)
        self.btn_people = QPushButton("人物聚类")
        self.btn_people.clicked.connect(self._run_people)
        toolbar.addWidget(self.btn_people)
        self.btn_score = QPushButton("运行 AI 评分")
        self.btn_score.clicked.connect(self._run_score)
        self.btn_undo = QPushButton("撤销 Ctrl+Z")
        self.btn_undo.clicked.connect(self._undo)
        self.btn_redo = QPushButton(tr("重做 Ctrl+Shift+Z"))
        self.btn_redo.clicked.connect(self._redo)
        self.btn_group_undo = QPushButton(tr("撤销分组 Ctrl+Alt+Z"))
        self.btn_group_undo.clicked.connect(self._undo_group_op)
        self.btn_group_redo = QPushButton(tr("重做分组 Ctrl+Alt+Shift+Z"))
        self.btn_group_redo.clicked.connect(self._redo_group_op)
        toolbar.addWidget(self.btn_redo)
        toolbar.addWidget(self.btn_group_undo)
        toolbar.addWidget(self.btn_group_redo)
        toolbar.addWidget(self.btn_score)
        toolbar.addWidget(self.btn_undo)
        self.btn_settings = QPushButton("评分设置")
        self.btn_settings.clicked.connect(self._open_scoring_settings)
        toolbar.addWidget(self.btn_settings)
        self.btn_sync = QPushButton(tr("同步缩放 Z"))
        self.btn_sync.setCheckable(True)
        self.btn_sync.setChecked(True)
        self.btn_sync.toggled.connect(self._set_sync_enabled)
        toolbar.addWidget(self.btn_sync)
        self.btn_compare_set = QPushButton(tr("比较集 C"))
        self.btn_compare_set.setCheckable(True)
        self.btn_compare_set.toggled.connect(self._toggle_compare_set)
        toolbar.addWidget(self.btn_compare_set)
        self.btn_hotspot = QPushButton("焦点热区")
        self.btn_hotspot.setCheckable(True)
        self.btn_hotspot.setToolTip("开启后点击任意位置同步放大；Shift+拖拽框选热区")
        self.btn_hotspot.toggled.connect(self._set_hotspot_mode)
        toolbar.addWidget(self.btn_hotspot)
        self.btn_af = QPushButton(tr("对焦框"))
        self.btn_af.setCheckable(True)
        self.btn_af.setChecked(True)
        self.btn_af.setToolTip(tr("在画面上叠加相机对焦点框；无坐标时只显示标签，不猜测位置"))
        self.btn_af.toggled.connect(self._set_af_overlay)
        toolbar.addWidget(self.btn_af)
        self.btn_face = QPushButton(tr("人脸框"))
        self.btn_face.setCheckable(True)
        self.btn_face.setChecked(True)
        self.btn_face.setToolTip(tr("叠加人物聚类检测到的人脸框；闭眼时显示红框"))
        self.btn_face.toggled.connect(self._set_face_overlay)
        toolbar.addWidget(self.btn_face)
        self.btn_report = QPushButton(tr("导出选片报告"))
        self.btn_report.clicked.connect(self._export_report)
        toolbar.addWidget(self.btn_report)
        self.btn_export_xmp = QPushButton(tr("导出 XMP"))
        self.btn_export_xmp.clicked.connect(self._export_xmp)
        toolbar.addWidget(self.btn_export_xmp)
        self.btn_export_lightroom = QPushButton(tr("导出 Lightroom 决策"))
        self.btn_export_lightroom.clicked.connect(self._export_lightroom)
        toolbar.addWidget(self.btn_export_lightroom)
        self.btn_darkroom = QPushButton(tr("暗房 F"))
        self.btn_darkroom.setCheckable(True)
        self.btn_darkroom.toggled.connect(self._toggle_darkroom)
        toolbar.addWidget(self.btn_darkroom)
        root.addWidget(self.toolbar)
        self.timeline = SceneTimeline(self)
        self.timeline.group_selected.connect(self._on_timeline_group_selected)
        self.timeline.scene_selected.connect(self._on_timeline_scene_selected)
        self.timeline.scene_rename_requested.connect(
            self._rename_scene_from_timeline, Qt.ConnectionType.QueuedConnection)
        self.timeline_ungrouped = QPushButton(tr("打开未分组照片"))
        self.timeline_ungrouped.clicked.connect(lambda: self._on_timeline_group_selected(0))
        root.addWidget(self.timeline)
        root.addWidget(self.timeline_ungrouped)
        self.progress_bar = QProgressBar()
        self.progress_bar.setObjectName("GroupDecisionProgress")
        self.progress_bar.setAccessibleName(tr("组内决策进度"))
        self.progress_bar.setToolTip(tr("进度按完整分组计算，与当前筛选项无关"))
        root.addWidget(self.progress_bar)

        self.splitter = QSplitter(Qt.Horizontal)
        root.addWidget(self.splitter, 1)

        self.grid_host = QWidget()
        self.grid_host.setObjectName("Root")
        self.grid = QGridLayout(self.grid_host)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setSpacing(8)
        self.splitter.addWidget(self.grid_host)

        side = QFrame()
        side.setObjectName("Card")
        side_layout = QVBoxLayout(side)
        side_layout.setContentsMargins(10, 10, 10, 10)
        side_layout.setSpacing(6)
        title = QLabel("组内缩略图")
        title.setObjectName("Section")
        side_layout.addWidget(title)
        self.btn_split = QPushButton(tr("在当前帧前拆分"))
        self.btn_split.clicked.connect(self._split_current_group)
        self.btn_merge = QPushButton(tr("与其他分组合并"))
        self.btn_merge.clicked.connect(self._merge_current_group)
        side_layout.addWidget(self.btn_split)
        side_layout.addWidget(self.btn_merge)
        self.btn_reference = QPushButton(tr("固定参考帧"))
        self.btn_reference.setCheckable(True)
        self.btn_reference.clicked.connect(self._toggle_reference)
        side_layout.addWidget(self.btn_reference)
        self.decision_filter = QComboBox()
        self.decision_filter.addItem(tr("全部照片"), False)
        self.decision_filter.addItem(tr("仅未决策"), True)
        self.issue_filter = QComboBox()
        self.issue_filter.addItem(tr("全部问题"), None)
        self.issue_filter.addItem(tr("AI 推荐"), "peak")
        self.issue_filter.addItem(tr("闭眼"), "closed_eyes")
        self.issue_filter.addItem(tr("重复"), "duplicate")
        self.issue_filter.addItem(tr("对焦异常"), "af")
        self.issue_filter.addItem(tr("曝光异常"), "exposure")
        self.issue_filter.setToolTip(tr(
            "仅过滤显示，不改变保留/淘汰决策；无对焦或人脸数据时不视为异常"))
        self.sort_combo = QComboBox()
        self.sort_combo.addItem(tr("AI 得分"), "score")
        self.sort_combo.addItem(tr("拍摄顺序"), "position")
        for control in (self.decision_filter, self.issue_filter, self.sort_combo):
            control.currentIndexChanged.connect(lambda _: self.load_group(self.group_id))
            side_layout.addWidget(control)
        self.strip = QListWidget()
        self.strip.setViewMode(QListView.IconMode)
        self.strip.setIconSize(QSize(118, 88))
        self.strip.setGridSize(QSize(128, 118))
        self.strip.setMaximumHeight(300)
        self.strip.itemClicked.connect(self._on_strip_clicked)
        self.strip.setResizeMode(QListView.Adjust)
        self.strip.setMovement(QListView.Static)
        self.strip.setWordWrap(True)
        side_layout.addWidget(self.strip)
        reasons_title = QLabel("AI 理由与置信度")
        reasons_title.setObjectName("Section")
        side_layout.addWidget(reasons_title)
        self.reasons = QTextBrowser()
        self.reasons.setMinimumHeight(240)
        side_layout.addWidget(self.reasons, 1)
        self.sidebar = side
        self.splitter.addWidget(side)
        self.splitter.setSizes([1100, 330])

        self.bottom_bar = QFrame()
        self.bottom_bar.setObjectName("Card")
        row = QHBoxLayout(self.bottom_bar)
        row.setContentsMargins(12, 8, 12, 8)
        self.btn_keep = QPushButton("保留 P")
        self.btn_keep.setObjectName("Primary")
        self.btn_reject = QPushButton("淘汰 X")
        self.btn_reject.setObjectName("Danger")
        self.btn_maybe = QPushButton("待定 M")
        self.btn_keep.clicked.connect(lambda: self._decide("keep"))
        self.btn_reject.clicked.connect(lambda: self._decide("reject"))
        self.btn_maybe.clicked.connect(lambda: self._decide("maybe"))
        for b in (self.btn_keep, self.btn_reject, self.btn_maybe):
            row.addWidget(b)
        row.addSpacing(12)
        row.addWidget(QLabel("星级"))
        for star in range(0, 6):
            btn = QPushButton(str(star) if star else "0")
            btn.setFixedWidth(34)
            btn.clicked.connect(lambda _=False, s=star: self._rate(s))
            row.addWidget(btn)
        row.addSpacing(8)
        self.label_combo = QComboBox()
        self.label_combo.addItem("无色标", None)
        for color in ("Red", "Yellow", "Green", "Blue", "Purple"):
            self.label_combo.addItem(color, color)
        self.label_combo.currentIndexChanged.connect(self._apply_label)
        row.addWidget(self.label_combo)
        row.addStretch(1)
        self.btn_group_keep = QPushButton("整组保留")
        self.btn_group_reject = QPushButton("整组淘汰")
        self.btn_group_keep.clicked.connect(lambda: self._decide("keep", group=True))
        self.btn_group_reject.clicked.connect(lambda: self._decide("reject", group=True))
        row.addWidget(self.btn_group_keep)
        row.addWidget(self.btn_group_reject)
        hint = QLabel("←/→ 切组 · Space 1:1 · D 差异闪烁 · F 暗房 · Ctrl+Z 撤销")
        hint.setObjectName("Hint")
        row.addWidget(hint)
        root.addWidget(self.bottom_bar)

        self.setAccessibleName("连拍对比工作台")
        for widget, name, description in (
            (self.group_combo, "分组选择", "选择要对比的连拍或延时分组"),
            (self.layout_combo, "宫格数量", "选择同时对比的照片数量"),
            (self.person_combo, "只看人物", "筛选包含所选人物的照片，不修改决策"),
            (self.strip, "组内缩略图", "点击缩略图替换当前活动面板"),
            (self.reasons, "AI 理由与置信度", "当前照片的评分理由"),
            (self.label_combo, "色标", "为当前照片设置 XMP 色标"),
            (self.btn_keep, "保留", "快捷键 P"),
            (self.btn_reject, "淘汰", "快捷键 X"),
            (self.btn_maybe, "待定", "快捷键 M"),
            (self.btn_score, "运行 AI 评分", "重新计算当前项目的评分"),
            (self.btn_undo, "撤销", "快捷键 Ctrl+Z"),
            (self.btn_settings, "评分设置", "调整评分维度与权重"),
            (self.btn_hotspot, "焦点热区", "点击或 Shift 拖拽框选后同步放大"),
            (self.btn_sync, "同步缩放", "同步所有图像视图的缩放与平移，快捷键 Z"),
            (self.btn_compare_set, "比较集", "暂时显示当前排序下的前四张照片，快捷键 C"),
            (self.btn_report, "导出选片报告", "生成 HTML 报告"),
            (self.btn_export_xmp, "导出 XMP", "预检并将决策导出为 XMP sidecar"),
            (self.btn_export_lightroom, "导出 Lightroom 决策", "生成 Lightroom 决策交接插件"),
            (self.btn_rename, "重命名分组", "为当前场景或分组设置名称"),
            (self.btn_protect, "保护分组", "保护后自动重分组不会覆盖本组"),
        ):
            widget.setAccessibleName(name)
            widget.setAccessibleDescription(description)

    def _install_shortcuts(self) -> None:
        seqs = {
            "P": lambda: self._decide("keep"),
            "X": lambda: self._decide("reject"),
            "M": lambda: self._decide("maybe"),
            "Space": self._toggle_one_to_one,
            "D": self._toggle_blink,
            "C": lambda: self._toggle_compare_set(not self._compare_set_active),
            "Z": lambda: self._set_sync_enabled(not self._sync_enabled),
            "Left": lambda: self._step_group(-1),
            "Right": lambda: self._step_group(1),
            "Return": self._jump_unfinished,
            "Enter": self._jump_unfinished,
            "F": lambda: self._toggle_darkroom(not self._darkroom_active),
            "Escape": lambda: self._toggle_darkroom(False) if self._darkroom_active else None,
            "Ctrl+Z": self._undo,
            "Ctrl+Shift+Z": self._redo,
            "Ctrl+Alt+Z": self._undo_group_op,
            "Ctrl+Alt+Shift+Z": self._redo_group_op,
        }
        for star in range(1, 6):
            seqs[str(star)] = (lambda s=star: self._rate(s))
        for key, handler in seqs.items():
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setContext(Qt.WidgetWithChildrenShortcut)
            shortcut.activated.connect(handler)

    # ---------------- 分组列表 ----------------

    def refresh_groups(self, preferred: int | None = None) -> None:
        current = preferred if preferred is not None else self.group_id
        if current is None:
            current = self._session().get("group_id")
        self._refresh_cameras()
        params = (self.project_id,)
        rows = self.conn.execute(
            f"""
            SELECT g.id, g.type, g.name, g.start_ts, g.protected,
                   (SELECT COUNT(*) FROM group_members m WHERE m.group_id = g.id) AS frames,
                   (SELECT COUNT(*) FROM group_members m WHERE m.group_id = g.id
                    AND NOT EXISTS (SELECT 1 FROM decisions d
                                    WHERE d.photo_id = m.photo_id AND d.state <> 'pending')) AS pending
            FROM groups g WHERE g.project_id = ? AND g.type != 'scene'
            ORDER BY g.start_ts
            """,
            params,
        ).fetchall()
        self.group_combo.blockSignals(True)
        self.group_combo.clear()
        for r in rows:
            members = group_ranking(self.conn, r['id'], person_id=self.person_id,
                                    project_id=self.project_id, camera_key=self.camera_key)
            if members:
                summary = dict(r)
                summary['frames'] = len(members)
                summary['pending'] = sum(m['state'] == 'pending' for m in members)
                self.group_combo.addItem(self._group_label(summary), r["id"])
        ungrouped = group_ranking(self.conn, 0, person_id=self.person_id,
                                  project_id=self.project_id, camera_key=self.camera_key)
        if ungrouped:
            self.group_combo.addItem(tr("未分组照片") + f"（{len(ungrouped)}）", 0)
        self._refresh_timeline(current)
        index = self.group_combo.findData(current)
        self.group_combo.setCurrentIndex(index if index >= 0 else 0)
        self.group_combo.blockSignals(False)
        if self.group_combo.count():
            self.load_group(self.group_combo.currentData())
        else:
            self.group_id = None
            self.reference_id = None
            self.btn_reference.setChecked(False)
            self._stop_blink(restore=False)
            self._clear_view("暂无可对比分组。请先在导入工作台导入并分组。")
            self._save_session()

    def _refresh_timeline(self, preferred: int | None = None) -> None:
        scenes = self.conn.execute(
            "SELECT id, name, start_ts, end_ts, protected FROM groups "
            "WHERE project_id=? AND type='scene' ORDER BY start_ts, id",
            (self.project_id,),
        ).fetchall()
        visible_scenes = []
        ungrouped_rows = group_ranking(
            self.conn, 0, person_id=self.person_id, project_id=self.project_id,
            camera_key=self.camera_key)
        ungrouped_by_photo = {row['photo_id']: row for row in ungrouped_rows}
        for scene in scenes:
            scene_members = self.conn.execute(
                "SELECT m.photo_id FROM group_members m JOIN photos p ON p.id=m.photo_id "
                "WHERE m.group_id=?", (scene['id'],)).fetchall()
            visible_ids = {row['photo_id'] for row in scene_members}
            if self.camera_key is not None:
                visible_ids = {pid for pid in visible_ids if self.conn.execute(
                    f"SELECT {db.CAMERA_KEY_SQL} FROM photos p WHERE p.id=?", (pid,)
                ).fetchone()[0] == self.camera_key}
            if self.person_id is not None and visible_ids:
                placeholders = ','.join('?' * len(visible_ids))
                people_rows = self.conn.execute(
                    f"SELECT DISTINCT photo_id FROM face_clusters WHERE person_id=? "
                    f"AND photo_id IN ({placeholders})", (self.person_id, *visible_ids),
                ).fetchall()
                visible_ids &= {row['photo_id'] for row in people_rows}
            if not visible_ids:
                continue
            visible_group_ids = [row['id'] for row in self.conn.execute(
                "SELECT id FROM groups WHERE parent_scene_id=? AND type!='scene'",
                (scene['id'],))]
            visible_grouped_ids = set()
            for group_id in visible_group_ids:
                visible_grouped_ids.update(row['photo_id'] for row in self.conn.execute(
                    "SELECT photo_id FROM group_members WHERE group_id=?", (group_id,)))
            scene_ungrouped = {pid: ungrouped_by_photo[pid] for pid in visible_ids
                               if pid in ungrouped_by_photo and pid not in visible_grouped_ids}
            scene_groups = self.conn.execute(
                "SELECT id, type, name, start_ts, end_ts, protected, user_confirmed, confidence "
                "FROM groups WHERE parent_scene_id=? AND type!='scene' "
                "ORDER BY start_ts, id", (scene['id'],)).fetchall()
            groups = []
            for group in scene_groups:
                members = group_ranking(self.conn, group['id'], person_id=self.person_id,
                                        project_id=self.project_id, camera_key=self.camera_key)
                if not members:
                    continue
                item = dict(group)
                item['frames'] = len(members)
                item['pending'] = sum(row['state'] == 'pending' for row in members)
                groups.append(item)
            visible_scenes.append({
                'id': scene['id'], 'name': scene['name'],
                'start_ts': scene['start_ts'], 'end_ts': scene['end_ts'],
                'protected': scene['protected'], 'frames': len(visible_ids),
                'pending': (sum(row['state'] == 'pending' for group in groups
                                for row in group_ranking(
                                    self.conn, group['id'], person_id=self.person_id,
                                    project_id=self.project_id, camera_key=self.camera_key))
                            + sum(row['state'] == 'pending'
                                  for row in scene_ungrouped.values())),
                'groups': groups,
            })
        detached = []
        rows = self.conn.execute(
            "SELECT id, type, name, start_ts, end_ts, protected, user_confirmed, confidence "
            "FROM groups WHERE project_id=? AND type!='scene' AND "
            "(parent_scene_id IS NULL OR parent_scene_id NOT IN "
            "(SELECT id FROM groups WHERE project_id=? AND type='scene')) "
            "ORDER BY start_ts, id", (self.project_id, self.project_id),
        ).fetchall()
        for row in rows:
            members = group_ranking(self.conn, row['id'], person_id=self.person_id,
                                    project_id=self.project_id, camera_key=self.camera_key)
            if members:
                item = dict(row)
                item['frames'] = len(members)
                item['pending'] = sum(member['state'] == 'pending' for member in members)
                detached.append(item)
        self.timeline.set_data(visible_scenes, detached, None)
        self._darkroom_ungrouped_visible = bool(ungrouped_rows)
        self.timeline_ungrouped.setVisible(
            self._darkroom_ungrouped_visible and not self._darkroom_active)
        self.timeline_ungrouped.setText(tr("打开未分组照片") + f"（{len(ungrouped_rows)}）")
        self.timeline.set_current_group(self.group_id if self.group_id is not None else preferred)

    def _on_timeline_group_selected(self, group_id: int) -> None:
        index = self.group_combo.findData(group_id)
        if index >= 0:
            self.group_combo.setCurrentIndex(index)

    def _on_timeline_scene_selected(self, scene_id: int) -> None:
        groups = self.conn.execute(
            "SELECT id FROM groups WHERE parent_scene_id=? AND type!='scene' "
            "ORDER BY start_ts, id", (scene_id,)).fetchall()
        for group in groups:
            if self.group_combo.findData(group['id']) >= 0:
                self._on_timeline_group_selected(group['id'])
                return
        if self.group_combo.findData(0) >= 0:
            self._on_timeline_group_selected(0)

    def _rename_scene_from_timeline(self, scene_id: int) -> None:
        scene = self.conn.execute(
            "SELECT name FROM groups WHERE id=? AND project_id=? AND type='scene'",
            (scene_id, self.project_id)).fetchone()
        if scene is None:
            return
        text, ok = QInputDialog.getText(
            self, tr("重命名场景"), tr("场景名称（留空恢复默认）："),
            text=scene['name'] or "")
        if ok and rename_group(self.conn, self.project_id, scene_id, text):
            self._refresh_timeline(self.group_id)

    def _refresh_cameras(self) -> None:
        rows = self.conn.execute(
            "SELECT DISTINCT camera_label, camera_serial, camera_model FROM photos"
            " WHERE project_id = ? ORDER BY camera_model, camera_serial, camera_label",
            (self.project_id,)).fetchall()
        labels = {}
        for row in rows:
            serial, model, manual = row['camera_serial'], row['camera_model'], row['camera_label']
            key = db.camera_key(manual, serial, model)
            label = (f"{manual} · {model}" if manual and model else manual
                     or (f"{model} · {serial}" if model and serial
                         else serial or model or tr('未知机位')))
            labels.setdefault(key, [])
            if label not in labels[key]:
                labels[key].append(label)
        self._camera_labels = {key: ' / '.join(values) for key, values in labels.items()}
        self.camera_combo.blockSignals(True)
        self.camera_combo.clear()
        self.camera_combo.addItem(tr('全部机位'), None)
        for key, label in self._camera_labels.items():
            self.camera_combo.addItem(label, key)
        index = self.camera_combo.findData(self.camera_key)
        self.camera_combo.setCurrentIndex(index if index >= 0 else 0)
        self.camera_key = self.camera_combo.currentData()
        self.camera_combo.blockSignals(False)

    def _on_camera_changed(self, _index: int) -> None:
        self.camera_key = self.camera_combo.currentData()
        self.refresh_groups(self.group_id)

    def _refresh_people(self) -> None:
        current = self.person_id
        self.person_combo.blockSignals(True)
        self.person_combo.clear()
        self.person_combo.addItem(tr("全部人物"), None)
        for person in list_people(self.conn, self.project_id):
            self.person_combo.addItem(
                f"{person['name']}（{person['photo_count']} 张）", person["id"]
            )
        index = self.person_combo.findData(current)
        self.person_combo.setCurrentIndex(index if index >= 0 else 0)
        self.person_id = self.person_combo.currentData()
        self.person_combo.blockSignals(False)

    def _on_person_changed(self, _index: int) -> None:
        self.person_id = self.person_combo.currentData()
        self.refresh_groups(self.group_id)

    def _open_people_dialog(self) -> None:
        dialog = PeopleDialog(self.conn, self.project_id, self)
        dialog.changed.connect(self._on_people_changed)
        dialog.exec()
        self._refresh_people()
        self.refresh_groups(self.group_id)

    def _on_people_changed(self) -> None:
        self._refresh_people()
        self.refresh_groups(self.group_id)

    def _on_group_changed(self, _index: int) -> None:
        gid = self.group_combo.currentData()
        if gid is not None:
            self.load_group(gid)

    def _session(self) -> dict:
        try:
            raw = db.get_setting(self.conn, "ui_session")
            data = json.loads(raw) if raw else {}
        except Exception:  # noqa: BLE001
            return {}
        return data if isinstance(data, dict) else {}

    def _save_session(self) -> None:
        try:
            db.set_setting(self.conn, "ui_session", json.dumps({
                "group_id": self.group_id,
                "reference_id": self.reference_id,
                "layout": self.layout_combo.currentData(),
                "active_index": self.active_index,
            }, ensure_ascii=False))
        except Exception:  # noqa: BLE001
            pass

    def _restore_session(self) -> None:
        """恢复上次的宫格数量；组与焦点在 refresh_groups/load_group 时恢复。"""
        layout = self._session().get("layout")
        index = self.layout_combo.findData(layout)
        if index >= 0:
            self.layout_combo.blockSignals(True)
            self.layout_combo.setCurrentIndex(index)
            self.layout_combo.blockSignals(False)

    def _group_label(self, r) -> str:
        name = f" · {r['name']}" if r["name"] else ""
        lock = "🔒 " if r["protected"] else ""
        pending = f" · 待处理 {r['pending']}" if r["pending"] else " · 已完成"
        cameras = self.conn.execute(
            f"SELECT DISTINCT {db.CAMERA_KEY_SQL} AS camera_key"
            " FROM group_members m JOIN photos p ON p.id = m.photo_id"
            " WHERE m.group_id = ? ORDER BY camera_key", (r['id'],)).fetchall()
        camera_text = ' / '.join(self._camera_labels.get(c['camera_key'], c['camera_key'])
                                 for c in cameras)
        if len(cameras) > 1:
            camera_text = tr('多机位') + ': ' + camera_text
        return (f"{lock}#{r['id']} {TYPE_LABELS.get(r['type'], r['type'])} "
                f"{r['frames']} 帧 {fmt_ts(r['start_ts'])}{name} · {camera_text}{pending}")

    def _refresh_current_group_label(self) -> None:
        if self.group_id is None:
            return
        row = self.conn.execute(
            "SELECT g.id, g.type, g.name, g.start_ts, g.protected,"
            " (SELECT COUNT(*) FROM group_members m WHERE m.group_id = g.id) AS frames,"
            " (SELECT COUNT(*) FROM group_members m WHERE m.group_id = g.id"
            "  AND NOT EXISTS (SELECT 1 FROM decisions d WHERE d.photo_id = m.photo_id"
            "                  AND d.state <> 'pending')) AS pending"
            " FROM groups g WHERE g.id = ?",
            (self.group_id,),
        ).fetchone()
        index = self.group_combo.findData(self.group_id)
        if row and index >= 0:
            members = group_ranking(self.conn, self.group_id, person_id=self.person_id,
                                    project_id=self.project_id, camera_key=self.camera_key)
            summary = dict(row)
            summary['frames'] = len(members)
            summary['pending'] = sum(m['state'] == 'pending' for m in members)
            self.group_combo.setItemText(index, self._group_label(summary))

    def _refresh_after_group_history(self, result: dict) -> None:
        if not result.get('ok'):
            return
        ids = result['payload']['restored_ids']
        self._refresh_cameras()
        self._refresh_people()
        self.refresh_groups(ids[0] if ids else None)

    def _undo_group_op(self) -> None:
        result = undo_manual_group_op(self.conn, self.project_id)
        if not result.get('ok'):
            QMessageBox.information(self, tr('撤销分组'), tr_dynamic(result['reason']))
            return
        self._refresh_after_group_history(result)

    def _redo_group_op(self) -> None:
        result = redo_manual_group_op(self.conn, self.project_id)
        if not result.get('ok'):
            QMessageBox.information(self, tr('重做分组'), tr_dynamic(result['reason']))
            return
        self._refresh_after_group_history(result)

    def _split_current_group(self) -> None:
        if not self.group_id or not self.compare_rows:
            return
        photo_id = self.compare_rows[self.active_index]['photo_id']
        members = self.conn.execute(
            'SELECT photo_id FROM group_members WHERE group_id=? ORDER BY position',
            (self.group_id,),
        ).fetchall()
        at = [r['photo_id'] for r in members].index(photo_id)
        if at == 0:
            QMessageBox.information(self, tr('拆分分组'), tr('首帧前无法拆分，请选择后续照片。'))
            return
        if QMessageBox.question(self, tr('拆分分组'), tr(
                '按原始拍摄顺序在当前帧前拆分整个分组？两部分会自动保护，照片与决策不变。'
                )) != QMessageBox.Yes:
            return
        _, second = split_group(self.conn, self.project_id, self.group_id, at)
        self.refresh_groups(second)

    def _merge_current_group(self) -> None:
        if not self.group_id:
            return
        groups = self.conn.execute(
            "SELECT id, name, type FROM groups WHERE project_id=? AND type != 'scene'"
            ' AND id != ? ORDER BY start_ts, id', (self.project_id, self.group_id),
        ).fetchall()
        if not groups:
            QMessageBox.information(self, tr('合并分组'), tr('没有其他可合并分组。'))
            return
        labels = [f"#{g['id']} {g['name'] or TYPE_LABELS.get(g['type'], g['type'])}" for g in groups]
        selected, ok = QInputDialog.getItem(self, tr('合并分组'), tr('选择要合并的分组'),
                                           labels, 0, False)
        if not ok:
            return
        target = groups[labels.index(selected)]['id']
        if QMessageBox.question(self, tr('合并分组'), tr(
                '合并两个完整分组？新组会自动保护，照片与决策不变。'
                )) != QMessageBox.Yes:
            return
        merged = merge_groups(self.conn, self.project_id, [self.group_id, target])
        self.refresh_groups(merged)

    def _rename_group(self) -> None:
        if self.group_id is None:
            return
        text, ok = QInputDialog.getText(self, "重命名分组", "名称：",
                                        text=self._group_name or "")
        if not ok:
            return
        if rename_group(self.conn, self.project_id, self.group_id, text):
            self._group_name = text.strip() or None
            self._refresh_current_group_label()
            self._refresh_timeline(self.group_id)

    def _toggle_protect(self, checked: bool) -> None:
        if self.group_id is None:
            return
        if not set_group_protected(self.conn, self.project_id, self.group_id, checked):
            return
        row = self.conn.execute("SELECT confidence FROM groups WHERE id = ?",
                                (self.group_id,)).fetchone()
        if checked and row and (row["confidence"] or 0) < 0.5:
            QMessageBox.information(
                self, "已保护低置信组照",
                "该组置信度较低，已保护并将在重分组时保留。请核对组成员是否正确。",
            )
        self._refresh_current_group_label()
        self._refresh_timeline(self.group_id)

    def _refresh_confirm_button(self) -> None:
        row = None
        if self.group_id:
            row = self.conn.execute(
                "SELECT type, user_confirmed FROM groups WHERE id = ? AND project_id = ?",
                (self.group_id, self.project_id),
            ).fetchone()
        candidate = bool(row and row['type'] in COMPOSITE_TYPES)
        self.btn_confirm.setEnabled(candidate and not row['user_confirmed'])
        self.btn_confirm.setText(tr("已确认组照") if row and row['user_confirmed']
                                else tr("确认组照"))

    def _confirm_current_group(self) -> None:
        if not self.group_id:
            return
        if QMessageBox.question(
            self, tr("确认组照"),
            tr("确认该组照判断？组成员将整组保护，重分组不会覆盖；照片与决策不变。"),
        ) != QMessageBox.StandardButton.Yes:
            return
        try:
            confirm_group(self.conn, self.project_id, self.group_id)
        except ValueError:
            QMessageBox.information(
                self, tr("确认组照"), tr("该分组不是组照候选，无法标记为已确认。"))
            return
        self.btn_protect.blockSignals(True)
        self.btn_protect.setChecked(True)
        self.btn_protect.blockSignals(False)
        self._refresh_confirm_button()
        self._refresh_current_group_label()
        self._refresh_timeline(self.group_id)

    def _step_group(self, direction: int) -> None:
        index = self.group_combo.currentIndex() + direction
        if 0 <= index < self.group_combo.count():
            self.group_combo.setCurrentIndex(index)

    def _jump_unfinished(self) -> None:
        count = self.group_combo.count()
        current = self.group_combo.currentIndex()
        for step in range(1, count + 1):
            index = (current + step) % count
            members = group_ranking(
                self.conn, self.group_combo.itemData(index), person_id=self.person_id,
                project_id=self.project_id, camera_key=self.camera_key)
            if any(r['state'] == 'pending' for r in members):
                self.group_combo.setCurrentIndex(index)
                return
        QMessageBox.information(self, "选片进度", "所有分组均已处理完成。")

    def _clear_view(self, message: str) -> None:
        while self.grid.count():
            item = self.grid.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self.panels = []
        self.rows = []
        self.compare_rows = []
        self.reasons.setHtml(f"<p style='color:#8a93a3'>{message}</p>")
        self.strip.clear()

    # ---------------- 载入分组 ----------------

    def load_group(self, group_id: int | None) -> None:
        if group_id is None:
            return
        self._refresh_decision_progress(group_id)
        saved = self._session()
        if self.group_id != group_id:
            self.reference_id = (saved.get('reference_id')
                                 if saved.get('group_id') == group_id else None)
        self.group_id = group_id
        self._stop_blink(restore=False)
        self._one_to_one = False
        group = self.conn.execute(
            "SELECT name, protected, confidence FROM groups WHERE id = ?", (group_id,)
        ).fetchone()
        self._group_name = group["name"] if group else None
        self.btn_protect.blockSignals(True)
        self.btn_protect.setChecked(bool(group and group["protected"]))
        self.btn_protect.blockSignals(False)
        self.btn_split.setEnabled(group_id != 0)
        self.btn_merge.setEnabled(group_id != 0)
        self.btn_rename.setEnabled(group_id != 0)
        self.btn_protect.setEnabled(group_id != 0)
        self._refresh_confirm_button()
        self.rows = group_ranking(self.conn, group_id, person_id=self.person_id,
                                  project_id=self.project_id, camera_key=self.camera_key)
        if group_id and not self.rows:
            self.refresh_groups()
            return
        if not any(r['photo_id'] == self.reference_id for r in self.rows):
            self.reference_id = None
        self.btn_reference.setChecked(self.reference_id is not None)
        if self.decision_filter.currentData():
            self.rows = [r for r in self.rows
                         if r['state'] == 'pending' or r['photo_id'] == self.reference_id]
        self.rows = self._ordered_rows()
        self._pixmaps.clear()
        self._full_pixmaps.clear()
        self.strip.clear()
        if not self.rows:
            self._clear_view("该分组没有可用照片。")
            return

        order = sorted(self.rows, key=lambda r: (-r["score"], r["position"]))
        self.peak_id = order[0]["photo_id"]
        if self.issue_filter.currentData():
            self.rows = [r for r in self.rows
                         if self._issue_match(r) or r["photo_id"] == self.reference_id]
            if not self.rows:
                self._clear_view(tr("没有符合问题筛选的照片。"))
                return
        count = self.layout_combo.currentData() or 3
        self.compare_rows = self.rows[:count]
        self.active_index = 0
        saved = self._session()
        if saved.get("group_id") == group_id:
            try:
                self.active_index = min(int(saved.get("active_index", 0)),
                                        len(self.compare_rows) - 1)
            except (TypeError, ValueError):
                self.active_index = 0
        self._rebuild_panels()
        self._populate_strip()
        self._refresh_active()
        self._start_previews()
        self._save_session()

    def _ordered_rows(self) -> list[dict]:
        key = (lambda r: r['position']) if self.sort_combo.currentData() == 'position' else (
            lambda r: (-r['score'], r['position']))
        return sorted(self.rows, key=key)

    def _issue_match(self, row: dict) -> bool:
        """按问题筛选；未评分（unavailable）不计为异常。"""
        issue = self.issue_filter.currentData()
        if issue == "peak":
            return row["photo_id"] == self.peak_id
        if issue == "closed_eyes":
            return row.get("eye_state") == "closed"
        if issue == "duplicate":
            return bool(row.get("duplicate_of"))
        if issue == "af":
            return row.get("af_face_state") == "miss"
        if issue == "exposure":
            return row.get("exposure_state") in ("highlight_clip", "shadow_clip", "both")
        return True

    def _toggle_reference(self) -> None:
        if self.reference_id is not None:
            self.reference_id = None
        elif self.compare_rows:
            self.reference_id = self.compare_rows[self.active_index]['photo_id']
        self._save_session()
        self.load_group(self.group_id)

    def _set_sync_enabled(self, enabled: bool) -> None:
        self._sync_enabled = bool(enabled)
        if self.btn_sync.isChecked() != self._sync_enabled:
            self.btn_sync.blockSignals(True)
            self.btn_sync.setChecked(self._sync_enabled)
            self.btn_sync.blockSignals(False)

    def _toggle_compare_set(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if enabled == self._compare_set_active:
            return
        if enabled:
            self._compare_set_layout = self.layout_combo.currentData()
            self._compare_set_active = True
            target = self.layout_combo.findData(4)
        else:
            self._compare_set_active = False
            target = self.layout_combo.findData(self._compare_set_layout)
            self._compare_set_layout = None
        self.btn_compare_set.blockSignals(True)
        self.btn_compare_set.setChecked(self._compare_set_active)
        self.btn_compare_set.blockSignals(False)
        if target >= 0 and target != self.layout_combo.currentIndex():
            self.layout_combo.setCurrentIndex(target)
        elif self.rows:
            self._rebuild_panels()

    def _on_layout_changed(self, index: int) -> None:
        layout = self.layout_combo.itemData(index)
        if self._compare_set_active and layout != 4:
            self._compare_set_active = False
            self._compare_set_layout = None
            self.btn_compare_set.blockSignals(True)
            self.btn_compare_set.setChecked(False)
            self.btn_compare_set.blockSignals(False)
        self._rebuild_panels()

    def _rebuild_panels(self) -> None:
        if not self.rows:
            return
        self._stop_blink(restore=False)
        for panel in self.panels:
            panel.setParent(None)
            panel.deleteLater()
        self.panels = []
        count = self.layout_combo.currentData() or 3
        ordered = self._ordered_rows()
        reference = next((r for r in ordered if r['photo_id'] == self.reference_id), None)
        if reference:
            ordered = [reference] + [r for r in ordered if r['photo_id'] != self.reference_id]
        self.compare_rows = ordered[:count]
        self.active_index = min(self.active_index, max(0, len(self.compare_rows) - 1))
        positions = [(0, 0), (0, 1), (1, 0), (1, 1)]
        for i in range(len(self.compare_rows)):
            panel = ComparePanel(i)
            panel.setAccessibleName(f"对比面板 {i + 1}")
            panel.view.set_hotspot_select(self._hotspot_mode)
            panel.view.set_af_visible(self.btn_af.isChecked())
            panel.view.set_face_visible(self.btn_face.isChecked())
            panel.activated.connect(self._activate_panel)
            panel.view.view_changed.connect(
                lambda scale, center, view=panel.view: self._sync_views(scale, center, view))
            panel.focused.connect(self._on_focus_point)
            panel.rect_selected.connect(self._on_focus_rect)
            self.grid.addWidget(panel, *positions[i])
            self.panels.append(panel)
        self._paint_panels()
        self._activate_panel(self.active_index)
        self._save_session()

    def _paint_panels(self) -> None:
        for i, panel in enumerate(self.panels):
            if i >= len(self.compare_rows):
                continue
            row = self.compare_rows[i]
            suffix = self._af_caption_suffix(row)
            panel.set_caption(
                f"photo {row['photo_id']} · 得分 {row['score']:.3f} · "
                f"{row.get('state', 'pending')}{(' · ' + suffix) if suffix else ''}")
            pixmap = self._pixmaps.get(row["photo_id"])
            if pixmap and not pixmap.isNull():
                if (panel.property("photo_id") != row["photo_id"]
                        or not panel.view.has_image()):
                    panel.view.load_pixmap(pixmap)
                    panel.setProperty("photo_id", row["photo_id"])
            elif panel.property("photo_id") != row["photo_id"]:
                panel.set_caption(panel.caption.text() + " · 预览加载中…")
                panel.view.clear_image()
                panel.setProperty("photo_id", row["photo_id"])
            panel.view.set_af_rectangles(row.get('af_rectangles'))
            panel.view.set_af_visible(self.btn_af.isChecked())
            panel.view.set_face_rectangles(row.get('face_rectangles'),
                                           row.get('eye_state') == 'closed')
            panel.view.set_face_visible(self.btn_face.isChecked())
            panel.view.setToolTip(self._af_tooltip(row))
            panel.set_badge(self._badge_text(row), peak=row["photo_id"] == self.peak_id)

    def _badge_text(self, row: dict) -> str:
        parts = []
        if row['photo_id'] == self.reference_id:
            parts.append(tr("参考帧"))
        if row["photo_id"] == self.peak_id:
            parts.append("★ AI 推荐")
        if row.get("eye_state") == "closed":
            parts.append("闭眼")
        if row.get("duplicate_of"):
            parts.append("疑似重复")
        if row.get("exposure_state") in ("highlight_clip", "shadow_clip", "both"):
            parts.append("曝光异常")
        af_text = self._af_badge(row)
        if af_text:
            parts.append(af_text)
        face_text = self._af_face_text(row)
        if face_text:
            parts.append(face_text)
        if row.get("reasons", {}).get("motion_blur", {}).get("state") == "suspected":
            parts.append("疑似拖影")
        return " · ".join(parts)

    def _populate_strip(self) -> None:
        self.strip.clear()
        for row in self._ordered_rows():
            state = STATE_LABELS.get(row.get("state", "pending"), "·")
            star = "★" if row["photo_id"] == self.peak_id else " "
            item = QListWidgetItem(f"{star}{state} #{row['photo_id']}")
            item.setData(Qt.UserRole, row["photo_id"])
            item.setToolTip(Path(row["path"]).name)
            self.strip.addItem(item)

    def _start_previews(self) -> None:
        if self._preview_worker and self._preview_worker.isRunning():
            self._preview_worker.requestInterruption()
        items = [(r["photo_id"], r["path"]) for r in self.rows[:24]]
        worker = ProxyWorker(items, str(self.cache), self)
        worker.loaded.connect(self._on_previews)
        self._preview_worker = worker
        worker.start()

    def _on_previews(self, mapping: dict) -> None:
        for photo_id, (preview, _err) in mapping.items():
            if not preview:
                continue
            pixmap = QPixmap(preview)
            if not pixmap.isNull():
                self._pixmaps[photo_id] = pixmap
        trim_pixmap_cache(
            self._pixmaps, PIXMAP_CACHE_MB * 1024 * 1024,
            {row["photo_id"] for row in self.compare_rows})
        for k in range(self.strip.count()):
            item = self.strip.item(k)
            photo_id = item.data(Qt.UserRole)
            pixmap = self._pixmaps.get(photo_id)
            if pixmap:
                item.setIcon(pixmap.scaled(118, 88, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        self._paint_panels()
        self._refresh_active()

    # ---------------- 交互 ----------------

    def _activate_panel(self, index: int) -> None:
        if not (0 <= index < len(self.panels)):
            return
        self._stop_blink()
        self.active_index = index
        for i, panel in enumerate(self.panels):
            panel.set_active(i == index)
        self._refresh_active()
        self._save_session()

    def _refresh_active(self) -> None:
        if not (0 <= self.active_index < len(self.compare_rows)):
            return
        row = self.compare_rows[self.active_index]
        reasons = row.get("reasons", {})
        lines = [f"<b>photo {row['photo_id']}</b> · 得分 <b>{row['score']:.3f}</b>"]
        labels = {
            "clarity": "清晰度", "eye": "闭眼", "duplicate": "查重",
            "exposure": "曝光", "motion_blur": "运动模糊", "composition": "构图",
            "af": "对焦", "preview": "预览",
        }
        for key, label in labels.items():
            info = reasons.get(key)
            if not info:
                continue
            conf = info.get("confidence")
            conf_text = f"（置信度 {conf:.0%}）" if isinstance(conf, (int, float)) else ""
            lines.append(f"<p style='margin:4px 0'><b>{label}</b>：{info.get('reason', '')}{conf_text}</p>")
        lines.append(f"<p style='color:#8a93a3'>状态：{row.get('state', 'pending')} · "
                     f"星级：{row.get('rating', 0)}</p>")
        self.reasons.setHtml("".join(lines))

    def _sync_views(self, scale: float, center, source=None) -> None:
        if self._syncing or self._blink_active or not self._sync_enabled:
            return
        self._syncing = True
        for panel in self.panels:
            if panel.view is not source:
                panel.view.apply_sync(scale, center)
        self._syncing = False

    def _toggle_one_to_one(self) -> None:
        if not self.panels or not self.compare_rows:
            return
        self._stop_blink()
        self._one_to_one = not self._one_to_one
        if self._one_to_one:
            active_view = self.panels[self.active_index].view
            nx, ny = active_view.scene_norm_center()
            for panel, row in zip(self.panels, self.compare_rows):
                pixmap = self._full_pixmap(row)
                if pixmap:
                    panel.view.replace_pixmap(pixmap)
            self._syncing = True
            for panel in self.panels:
                panel.view.apply_sync_norm(1.0, nx, ny)
            self._syncing = False
        else:
            for panel, row in zip(self.panels, self.compare_rows):
                pixmap = self._pixmaps.get(row["photo_id"])
                if pixmap:
                    panel.view.replace_pixmap(pixmap)
                panel.view.fit()

    def _full_pixmap(self, row: dict) -> QPixmap | None:
        """按需加载全分辨率图像；RAW 走内嵌预览缓存，失败时回退到 1200px 预览。"""
        photo_id = row["photo_id"]
        cached = self._full_pixmaps.get(photo_id)
        if cached is not None:
            return cached if not cached.isNull() else None
        full_path, _err = resolve_full_image(row["path"], self.cache)
        pixmap = QPixmap(str(full_path)) if full_path else QPixmap()
        if pixmap.isNull():
            pixmap = self._pixmaps.get(photo_id, QPixmap())
        self._full_pixmaps[photo_id] = pixmap
        trim_pixmap_cache(
            self._full_pixmaps, FULL_PIXMAP_CACHE_MB * 1024 * 1024,
            {row["photo_id"] for row in self.compare_rows} | {photo_id})
        return pixmap if not pixmap.isNull() else None

    def _toggle_blink(self) -> None:
        if not self.panels or not self.compare_rows:
            return
        if self._blink_active:
            self._stop_blink()
            return
        if self._one_to_one:
            self._toggle_one_to_one()
        active_row = self.compare_rows[self.active_index]
        reference_id = self.reference_id if self.reference_id is not None else self.peak_id
        peak_row = next((r for r in self.rows if r['photo_id'] == reference_id), active_row)
        if active_row['photo_id'] == self.reference_id:
            self.active_index = next((i for i, r in enumerate(self.compare_rows)
                                      if r['photo_id'] != self.reference_id), self.active_index)
            active_row = self.compare_rows[self.active_index]
        if active_row["photo_id"] != peak_row["photo_id"]:
            other_row = active_row
        else:
            other_row = next(
                (r for r in sorted(self.rows, key=lambda x: (-x["score"], x["position"]))
                 if r["photo_id"] != peak_row["photo_id"]),
                None,
            )
        if other_row is None:
            QMessageBox.information(self, "差异闪烁", "组内至少需要两张照片。")
            return
        peak_pixmap = self._full_pixmap(peak_row)
        other_pixmap = self._full_pixmap(other_row)
        if not peak_pixmap or not other_pixmap:
            QMessageBox.warning(self, "差异闪烁", "全分辨率图像不可用，无法闪烁对比。")
            return
        panel = self.panels[self.active_index]
        panel.view.load_pixmap(peak_pixmap)
        panel.set_caption(
            f"差异闪烁：photo {peak_row['photo_id']} ↔ photo {other_row['photo_id']} · D 退出")
        self._blink_pair = (peak_pixmap, other_pixmap)
        self._blink_show_second = False
        self._blink_active = True
        self._blink_timer.start()

    def _blink_tick(self) -> None:
        if not self._blink_active or not self._blink_pair or not self.panels:
            return
        self._blink_show_second = not self._blink_show_second
        pixmap = self._blink_pair[1 if self._blink_show_second else 0]
        self.panels[self.active_index].view.replace_pixmap(pixmap)

    def _stop_blink(self, restore: bool = True) -> None:
        if not self._blink_active:
            return
        self._blink_timer.stop()
        self._blink_active = False
        self._blink_pair = None
        if not restore or not (0 <= self.active_index < len(self.compare_rows)):
            return
        panel = self.panels[self.active_index]
        pixmap = self._pixmaps.get(self.compare_rows[self.active_index]["photo_id"])
        if pixmap:
            panel.view.replace_pixmap(pixmap)
            panel.view.fit()
        self._paint_panels()

    def _export_report(self) -> None:
        try:
            path = build_report(self.conn, self.project_id, self.root)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "导出报告失败", str(exc))
            return
        QMessageBox.information(self, "选片报告", f"已生成：\n{path}")

    def _export_xmp(self) -> None:
        try:
            summary = precheck_export(self.conn, self.project_id)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, tr("XMP 预检失败"), str(exc))
            return
        if not summary["decided"]:
            QMessageBox.information(self, tr("XMP 预检"), tr("没有已决策照片可导出。"))
            return
        message = tr("XMP 预检结果") + "\n" + "\n".join((
            tr("已决策照片：{count}").format(count=summary["decided"]),
            tr("已有 sidecar：{count}").format(count=summary["existing_sidecars"]),
            tr("字段冲突：{count}").format(count=summary["conflicts"]),
            tr("无写入权限：{count}").format(count=summary["unwritable"]),
            tr("JPEG 独立 sidecar 不被 Lightroom 读取；Rating=-1 不等于 Lightroom 拒绝旗标，建议用 Lightroom 决策交接。"),
        ))
        if QMessageBox.question(self, tr("导出 XMP"), message) != QMessageBox.Yes:
            return
        action, ok = QInputDialog.getItem(
            self, tr("XMP 冲突策略"), tr("选择 sidecar 写入策略："),
            [tr("合并（保留其他元数据）"), tr("跳过已有 sidecar"),
             tr("覆盖（自动备份）"), tr("另存为 .new.xmp")], 0, False)
        if not ok:
            return
        action_key = {
            tr("合并（保留其他元数据）"): "merge",
            tr("跳过已有 sidecar"): "skip",
            tr("覆盖（自动备份）"): "overwrite",
            tr("另存为 .new.xmp"): "copy",
        }[action]
        try:
            result = export_decisions(self.conn, self.project_id, action=action_key)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, tr("XMP 导出失败"), str(exc))
            return
        result_text = tr("写入 {written}，跳过 {skipped}，备份 {backups}，错误 {errors}").format(
            **result)
        if result["error_details"]:
            result_text += "\n" + "\n".join(
                f"{item['path']}: {item['error']}" for item in result["error_details"][:10])
        box = QMessageBox(self)
        box.setWindowTitle(tr("XMP 导出结果"))
        box.setText(result_text)
        box.setIcon(QMessageBox.Icon.Warning if result["errors"] else QMessageBox.Icon.Information)
        box.exec()

    def _export_lightroom(self) -> None:
        try:
            path = export_lightroom_plugin(self.conn, self.project_id, self.root)
        except ValueError as exc:
            QMessageBox.information(self, tr("Lightroom 决策导出"), tr_dynamic(str(exc)))
            return
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, tr("Lightroom 决策导出失败"), str(exc))
            return
        QMessageBox.information(
            self, tr("Lightroom 决策导出"),
            tr("插件已生成：{path}\n\n{instructions}").format(
                path=path,
                instructions=tr(
                    "先在 Lightroom 导入照片，再在增效工具管理器添加插件，"
                    "通过“图库→增效工具额外信息→应用 PhotoCull 决策”执行。"
                    "仅更新目录；自动写入 XMP 若已启用由 Lightroom 自身控制。"
                ),
            ),
        )

    def _toggle_darkroom(self, enabled: bool | None = None) -> None:
        if enabled is None:
            enabled = not self._darkroom_active
        if not enabled:
            self._exit_darkroom()
            return
        if self._darkroom_active:
            return
        window = self.window()
        self._darkroom_was_maximized = window.isMaximized()
        self._darkroom_was_fullscreen = window.isFullScreen()
        self._darkroom_sidebar_visible = not self.sidebar.isHidden()
        self._darkroom_toolbar_visible = not self.toolbar.isHidden()
        self._darkroom_bottom_visible = not self.bottom_bar.isHidden()
        self._darkroom_timeline_visible = not self.timeline.isHidden()
        self._darkroom_active = True
        self.btn_darkroom.blockSignals(True)
        self.btn_darkroom.setChecked(True)
        self.btn_darkroom.blockSignals(False)
        self.btn_darkroom.setText(tr("退出暗房 Esc"))
        self.sidebar.hide()
        self.toolbar.hide()
        self.bottom_bar.hide()
        self.timeline.hide()
        self.timeline_ungrouped.hide()
        window.showFullScreen()

    def _exit_darkroom(self) -> None:
        if not self._darkroom_active:
            return
        self._darkroom_active = False
        self.btn_darkroom.blockSignals(True)
        self.btn_darkroom.setChecked(False)
        self.btn_darkroom.blockSignals(False)
        self.btn_darkroom.setText(tr("暗房 F"))
        self.sidebar.setVisible(self._darkroom_sidebar_visible)
        self.toolbar.setVisible(self._darkroom_toolbar_visible)
        self.bottom_bar.setVisible(self._darkroom_bottom_visible)
        self.timeline.setVisible(self._darkroom_timeline_visible)
        self.timeline_ungrouped.setVisible(
            self._darkroom_timeline_visible and self._darkroom_ungrouped_visible)
        window = self.window()
        if self._darkroom_was_fullscreen:
            window.showFullScreen()
        elif self._darkroom_was_maximized:
            window.showMaximized()
        else:
            window.showNormal()

    def _set_hotspot_mode(self, enabled: bool) -> None:
        self._hotspot_mode = enabled
        self.btn_hotspot.setText("退出焦点热区" if enabled else "焦点热区")
        for panel in self.panels:
            panel.view.set_hotspot_select(enabled)
        if enabled:
            self._stop_blink()

    def _set_af_overlay(self, enabled: bool) -> None:
        for panel in self.panels:
            panel.view.set_af_visible(enabled)

    def _set_face_overlay(self, enabled: bool) -> None:
        for panel in self.panels:
            panel.view.set_face_visible(enabled)

    @staticmethod
    def _af_label(row: dict) -> str | None:
        """返回可用对焦标签；相机写 Unknown/Not set 时视为无标签。"""
        label = row.get('af_points_in_focus') or row.get('af_point')
        if not label or label in AF_UNKNOWN_LABELS:
            return None
        return str(label)

    def _af_badge(self, row: dict) -> str:
        label = self._af_label(row)
        count = len(row.get('af_rectangles') or [])
        if count:
            if label:
                return tr("相机对焦点：{point} · 对焦框 {count}").format(
                    point=label, count=count)
            return tr("对焦框 {count}").format(count=count)
        if label:
            return tr("相机对焦点：{point}").format(point=label)
        if row.get('af_state') == 'unavailable':
            return tr("对焦信息缺失")
        return ''

    def _af_face_text(self, row: dict) -> str:
        eye_state = row.get('af_eye_state')
        if eye_state == 'hit':
            return tr("对焦框覆盖眼部")
        if eye_state == 'miss':
            return tr("对焦框未覆盖检测到的眼部")
        state = row.get('af_face_state')
        if state == 'hit':
            return tr("对焦点命中人脸")
        if state == 'miss':
            return tr("对焦点偏离人脸")
        if state == 'no_face':
            return tr("画面未检测到人脸")
        return ''

    def _af_caption_suffix(self, row: dict) -> str:
        """有标签但无坐标时提示不可用；有坐标时由画面上的框表达位置。"""
        if self._af_label(row) and not row.get('af_rectangles'):
            return tr("对焦点坐标不可用")
        return ''

    def _af_tooltip(self, row: dict) -> str:
        label = self._af_label(row)
        rects = row.get('af_rectangles') or []
        if not rects:
            if label:
                return tr("相机标签：{point}，未提供对焦框坐标").format(point=label)
            return ''
        lines = [tr("相机对焦点：{point}").format(point=label) if label
                 else tr("对焦框")]
        for index, (x, y, width, height) in enumerate(rects, start=1):
            lines.append(f"#{index} x={x:.3f} y={y:.3f} w={width:.3f} h={height:.3f}")
        state = row.get('af_face_state')
        if state == 'hit':
            lines.append(tr("对焦点中心落在人脸框内"))
        elif state == 'miss':
            lines.append(tr("对焦点中心不在任何人脸框内"))
        elif state == 'no_face':
            lines.append(tr("人物聚类未在此照片检测到人脸"))
        elif state == 'unavailable':
            lines.append(tr("缺少人脸聚类结果，无法比对对焦点与人脸"))
        eye_state = row.get('af_eye_state')
        if eye_state == 'hit':
            lines.append(tr("对焦框覆盖检测到的眼部关键点"))
        elif eye_state == 'miss':
            lines.append(tr("对焦框未覆盖检测到的眼部关键点"))
        elif row.get('eye_points'):
            lines.append(tr("检测到眼部关键点，但对焦框未覆盖"))
        lines.append(tr("坐标为该照片的归一化位置（0–1）"))
        return "\n".join(lines)

    def _on_focus_point(self, index: int, nx: float, ny: float) -> None:
        if not self._hotspot_mode:
            return
        self._activate_panel(index)
        self._focus_at(nx, ny)

    def _on_focus_rect(self, index: int, nx: float, ny: float,
                       nw: float, nh: float) -> None:
        if not self._hotspot_mode or nw <= 0 or nh <= 0:
            return
        self._activate_panel(index)
        # 让选区约占视口 80%，同时限制最大放大倍数
        scale = max(1.0, min(8.0, min(0.8 / nw, 0.8 / nh)))
        self._focus_at(nx + nw / 2, ny + nh / 2, scale)

    def _focus_at(self, nx: float, ny: float, scale: float = 2.5) -> None:
        if not self.panels:
            return
        self._stop_blink()
        self._syncing = True
        for panel in self.panels:
            panel.view.apply_sync_norm(scale, nx, ny)
        self._syncing = False

    def _on_strip_clicked(self, item: QListWidgetItem) -> None:
        if not self.panels or not self.compare_rows:
            return
        self._stop_blink()
        photo_id = item.data(Qt.UserRole)
        row = next((r for r in self.rows if r["photo_id"] == photo_id), None)
        if not row:
            return
        if self.reference_id is not None:
            if photo_id == self.reference_id:
                self._activate_panel(0)
                return
            if self.compare_rows[self.active_index]['photo_id'] == self.reference_id:
                self.active_index = 1 if len(self.compare_rows) > 1 else 0
                if self.active_index == 0:
                    return
        self.compare_rows[self.active_index] = row
        panel = self.panels[self.active_index]
        pixmap = self._pixmaps.get(photo_id)
        panel.set_caption(f"photo {photo_id} · 得分 {row['score']:.3f} · {row.get('state', 'pending')}")
        if pixmap:
            panel.view.load_pixmap(pixmap)
            panel.setProperty("photo_id", photo_id)
        panel.set_badge(self._badge_text(row), peak=photo_id == self.peak_id)
        self._refresh_active()

    # ---------------- 决策 ----------------

    def _decide(self, state: str, group: bool = False, rating: int | None = None) -> None:
        if not self.compare_rows:
            return
        if group:
            photo_ids = [r['photo_id'] for r in group_ranking(
                self.conn, self.group_id, person_id=self.person_id,
                project_id=self.project_id, camera_key=self.camera_key)]
        else:
            photo_ids = [self.compare_rows[self.active_index]["photo_id"]]
        apply_decisions(self.conn, self.project_id, photo_ids, state, rating=rating)
        self._reload_states()

    def _rate(self, stars: int) -> None:
        if not self.compare_rows:
            return
        photo_id = self.compare_rows[self.active_index]["photo_id"]
        apply_decisions(self.conn, self.project_id, [photo_id], "keep", rating=stars)
        self._reload_states()

    def _apply_label(self, _index: int) -> None:
        if not self.compare_rows:
            return
        label = self.label_combo.currentData()
        row = self.compare_rows[self.active_index]
        state = row.get("state", "pending")
        if state == "pending":
            state = "keep"
        apply_decisions(self.conn, self.project_id, [row["photo_id"]], state, label=label)
        self._reload_states()

    def _reload_states(self) -> None:
        if self.group_id is None:
            return
        self._stop_blink()
        refreshed = {r["photo_id"]: r for r in group_ranking(
            self.conn, self.group_id, person_id=self.person_id, project_id=self.project_id, camera_key=self.camera_key)}
        if self.decision_filter.currentData() or self.issue_filter.currentData():
            self.load_group(self.group_id)
            self._refresh_group_label()
            return
        for row in self.rows:
            fresh = refreshed.get(row["photo_id"])
            if fresh:
                row["state"] = fresh["state"]
                row["rating"] = fresh["rating"]
        for row in self.compare_rows:
            fresh = refreshed.get(row["photo_id"])
            if fresh:
                row["state"] = fresh["state"]
                row["rating"] = fresh["rating"]
        self._populate_strip()
        self._paint_panels()
        self._refresh_active()
        self._refresh_group_label()
        if all(r.get("state", "pending") != "pending" for r in self.rows):
            QTimer.singleShot(120, self._auto_next)

    def _refresh_decision_progress(self, group_id: int | None = None) -> None:
        if group_id is None:
            group_id = self.group_id
        if group_id is None:
            self.progress_bar.setRange(0, 1)
            self.progress_bar.setValue(0)
            self.progress_bar.setFormat(tr("无分组"))
            return
        row = self.conn.execute(
            """SELECT COUNT(*) AS total,
                      SUM(CASE WHEN d.state <> 'pending' THEN 1 ELSE 0 END) AS decided
                 FROM group_members m
                 LEFT JOIN decisions d ON d.photo_id = m.photo_id
                WHERE m.group_id = ?""", (group_id,)).fetchone()
        total = int(row["total"] or 0)
        decided = min(total, int(row["decided"] or 0))
        self.progress_bar.setRange(0, max(1, total))
        self.progress_bar.setValue(decided)
        self.progress_bar.setFormat(tr("已决策 {decided}/{total}").format(
            decided=decided, total=total))
        self.progress_bar.setToolTip(tr(
            "进度按完整分组计算，与当前筛选项无关"))

    def _refresh_group_label(self) -> None:
        self._refresh_decision_progress()
        index = self.group_combo.currentIndex()
        if index < 0:
            return
        pending = sum(r['state'] == 'pending' for r in group_ranking(
            self.conn, self.group_id, person_id=self.person_id, project_id=self.project_id, camera_key=self.camera_key))
        text = self.group_combo.itemText(index).split(" · 待处理")[0].split(" · 已完成")[0]
        self.group_combo.blockSignals(True)
        self.group_combo.setItemText(
            index, text + (f" · 待处理 {pending}" if pending else " · 已完成"))
        self.group_combo.blockSignals(False)
        self._refresh_timeline(self.group_id)

    def _auto_next(self) -> None:
        if not self.rows:
            return
        if any(r.get("state", "pending") == "pending" for r in self.rows):
            return
        self._step_group(1)

    def _undo(self) -> None:
        count = undo_last(self.conn, self.project_id)
        if not count:
            QMessageBox.information(self, "撤销", "没有可撤销的决策。")
            return
        self._reload_states()

    def _redo(self) -> None:
        from ..actions import redo_last
        if not redo_last(self.conn, self.project_id):
            QMessageBox.information(self, tr("重做"), tr("没有可重做的决策。"))
            return
        self._reload_states()

    def _run_score(self, force: bool = False) -> None:
        if self._score_worker and self._score_worker.isRunning():
            return
        self.btn_score.setEnabled(False)
        self.btn_score.setText("评分中…")
        worker = ScoreWorker(str(db_path(self.root)), self.project_id, str(self.root),
                             force=force, parent=self)
        worker.done.connect(self._on_scored)
        worker.failed.connect(self._on_score_failed)
        worker.finished.connect(self._on_score_finished)
        self._score_worker = worker
        worker.start()

    def _on_score_finished(self) -> None:
        self.btn_score.setEnabled(True)
        self.btn_score.setText(tr("运行 AI 评分"))

    def _on_scored(self, counts: dict) -> None:
        self.refresh_groups(self.group_id)
        QMessageBox.information(
            self, tr("AI 评分完成"),
            tr("照片 {photos}，成功 {scored}，预览失败 {preview_failed}，"
               "重复提示 {duplicates}，闭眼 {closed_eyes}").format(
                photos=counts["photos"], scored=counts["scored"],
                preview_failed=counts["preview_failed"],
                duplicates=counts["duplicates"], closed_eyes=counts["closed_eyes"],
            ),
        )

    def _on_score_failed(self, message: str) -> None:
        QMessageBox.warning(self, tr("AI 评分失败"), message)

    def _run_people(self) -> None:
        if self._people_worker and self._people_worker.isRunning():
            return
        self.btn_people.setEnabled(False)
        self.btn_people.setText(tr("聚类中…"))
        worker = PeopleWorker(str(db_path(self.root)), self.project_id, str(self.root), parent=self)
        worker.done.connect(self._on_people_done)
        worker.failed.connect(self._on_people_failed)
        worker.finished.connect(self._on_people_finished)
        self._people_worker = worker
        worker.start()

    def _on_people_finished(self) -> None:
        self.btn_people.setEnabled(True)
        self.btn_people.setText(tr("人物聚类"))

    def _on_people_done(self, result: dict) -> None:
        self._refresh_people()
        if result["state"] == "unavailable":
            QMessageBox.warning(self, tr("人物聚类不可用"), tr_dynamic(result["reason"]))
            return
        self.refresh_groups(self.group_id)
        auto_named = result.get("auto_named", 0)
        message = tr("扫描 {scanned} 张，人脸 {faces} 个，人物 {people} 位，未归类噪声 {noise} 个。").format(
            scanned=result["scanned"], faces=result["faces"],
            people=result["people"], noise=result["noise"],
        )
        if auto_named:
            message += tr("其中 {count} 位按命名记忆自动回填姓名。").format(count=auto_named)
        message += "\n" + tr("可在上方“人物”下拉只看某位人物；不会自动改变决策。")
        QMessageBox.information(self, tr("人物聚类完成"), message)

    def _on_people_failed(self, message: str) -> None:
        QMessageBox.warning(self, tr("人物聚类失败"), message)

    def _open_scoring_settings(self) -> None:
        dialog = ScoringSettingsDialog(self.conn, self.project_id, self)
        if dialog.exec() == QDialog.Accepted and dialog.rescore:
            self._run_score(force=True)

    def shutdown(self) -> None:
        self._save_session()
        self._blink_timer.stop()
        for worker in (self._preview_worker, self._score_worker, self._people_worker):
            if worker and worker.isRunning():
                worker.wait(2000)
