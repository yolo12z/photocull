"""评分设置：维度开关与权重编辑，保存到项目库 settings 表。"""

from __future__ import annotations

import json

from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QGridLayout, QHBoxLayout, QLabel,
    QMessageBox, QPushButton, QVBoxLayout,
)

from .. import db
from ..config import SCORE_DIMS_DEFAULT, SCORE_WEIGHTS, WEIGHT_PRESETS
from ..i18n import retranslate_tree, tr, tr_dynamic
from ..scoring import suggest_weights

DIM_LABELS = {
    "clarity": "清晰度",
    "eye": "闭眼",
    "duplicate": "查重",
    "exposure": "曝光",
    "motion_blur": "运动模糊",
    "composition": "构图提示",
    "aesthetic": "美感（实验）",
}
WEIGHT_LABELS = {
    "clarity": "清晰度 z-score 权重",
    "eye": "睁眼权重",
    "duplicate": "重复扣分",
    "exposure": "曝光异常扣分",
    "motion_blur": "运动模糊扣分",
    "composition": "三分法加分",
    "aesthetic": "美感加分（实验）",
}


class ScoringSettingsDialog(QDialog):
    def __init__(self, conn, project_id: int | None = None, parent=None):
        super().__init__(parent)
        self.conn = conn
        self.project_id = project_id
        self.rescore = False
        self.setWindowTitle(tr("评分设置"))
        self.setMinimumWidth(420)

        root = QVBoxLayout(self)
        hint = QLabel(tr("关闭维度后不写对应理由、不计分；权重保存后需重新评分才生效。"
                         "美感为实验性启发式，默认关闭。"))
        hint.setWordWrap(True)
        hint.setObjectName("Hint")
        root.addWidget(hint)

        preset_row = QHBoxLayout()
        preset_row.addWidget(QLabel(tr("权重预设")))
        self.weight_preset_combo = QComboBox()
        for key, text in (("default", "默认"), ("portrait", "人像"), ("event", "活动"),
                          ("landscape", "风光"), ("timelapse", "延时")):
            self.weight_preset_combo.addItem(tr(text), key)
        preset_row.addWidget(self.weight_preset_combo)
        btn_apply_preset = QPushButton(tr("应用预设"))
        btn_apply_preset.setToolTip(tr("只填入权重，保存后重新评分才生效"))
        btn_apply_preset.clicked.connect(self._apply_weight_preset)
        preset_row.addWidget(btn_apply_preset)
        preset_row.addStretch(1)
        root.addLayout(preset_row)

        grid = QGridLayout()
        grid.setHorizontalSpacing(18)
        grid.setVerticalSpacing(8)
        grid.addWidget(QLabel(tr("维度")), 0, 0)
        grid.addWidget(QLabel(tr("开关")), 0, 1)
        grid.addWidget(QLabel(tr("权重")), 0, 2)
        grid.addWidget(QLabel(""), 0, 3)

        dims = self._load_json("score_dims", SCORE_DIMS_DEFAULT)
        weights = self._load_json("score_weights", SCORE_WEIGHTS)
        self.dim_boxes: dict[str, QCheckBox] = {}
        self.weight_boxes: dict[str, QDoubleSpinBox] = {}
        for row, key in enumerate(SCORE_DIMS_DEFAULT, start=1):
            box = QCheckBox()
            box.setChecked(bool(dims.get(key, True)))
            self.dim_boxes[key] = box
            grid.addWidget(QLabel(tr(DIM_LABELS.get(key, key))), row, 0)
            grid.addWidget(box, row, 1)

            spin = QDoubleSpinBox()
            spin.setRange(0.0, 2.0)
            spin.setSingleStep(0.05)
            spin.setDecimals(2)
            spin.setValue(float(weights.get(key, SCORE_WEIGHTS[key])))
            self.weight_boxes[key] = spin
            grid.addWidget(spin, row, 2)
            grid.addWidget(QLabel(tr(WEIGHT_LABELS.get(key, key))), row, 3)
        root.addLayout(grid)

        buttons = QHBoxLayout()
        btn_learn = QPushButton(tr("从决策学习权重"))
        btn_learn.setToolTip(tr("根据项目内保留/淘汰记录，建议一组个性化权重"))
        btn_learn.clicked.connect(self._learn_from_decisions)
        buttons.addWidget(btn_learn)
        btn_default = QPushButton(tr("恢复默认"))
        btn_default.clicked.connect(self._restore_defaults)
        buttons.addWidget(btn_default)
        buttons.addStretch(1)
        btn_cancel = QPushButton(tr("取消"))
        btn_cancel.clicked.connect(self.reject)
        btn_save = QPushButton(tr("仅保存"))
        btn_save.clicked.connect(lambda: self._save(False))
        btn_rescore = QPushButton(tr("保存并重新评分"))
        btn_rescore.setObjectName("Primary")
        btn_rescore.clicked.connect(lambda: self._save(True))
        buttons.addWidget(btn_cancel)
        buttons.addWidget(btn_save)
        buttons.addWidget(btn_rescore)
        root.addLayout(buttons)
        self.setWindowTitle(tr("评分设置"))
        retranslate_tree(self)

    def _load_json(self, key: str, defaults: dict) -> dict:
        merged = dict(defaults)
        raw = db.get_setting(self.conn, key)
        if raw:
            try:
                loaded = json.loads(raw)
            except json.JSONDecodeError:
                loaded = None
            if isinstance(loaded, dict):
                for name, value in loaded.items():
                    if name in merged:
                        merged[name] = value
        return merged

    def _apply_weight_preset(self) -> None:
        preset = WEIGHT_PRESETS.get(self.weight_preset_combo.currentData())
        if not preset:
            return
        for dim, value in preset.items():
            if dim in self.weight_boxes:
                self.weight_boxes[dim].setValue(float(value))

    def _restore_defaults(self) -> None:
        for key, box in self.dim_boxes.items():
            box.setChecked(bool(SCORE_DIMS_DEFAULT[key]))
        for key, spin in self.weight_boxes.items():
            spin.setValue(float(SCORE_WEIGHTS[key]))

    def _learn_from_decisions(self) -> None:
        if self.project_id is None:
            QMessageBox.information(self, tr("学习权重"), tr("缺少项目信息，无法分析决策。"))
            return
        result = suggest_weights(self.conn, self.project_id)
        samples = result["samples"]
        if not result["ok"]:
            QMessageBox.information(self, tr("学习权重"), tr_dynamic(result["reason"]))
            return
        lines = [
            tr_dynamic(result["reason"]), "",
            tr("样本：保留 {keep} / 淘汰 {reject}，置信度 {confidence}").format(
                keep=samples['keep'], reject=samples['reject'],
                confidence=f"{result['confidence']:.0%}"), "",
        ]
        for dim, new in result["weights"].items():
            old = result["base"][dim]
            if abs(new - old) >= 0.005:
                lines.append(tr("{dim}：{old} → {new}").format(
                    dim=tr(DIM_LABELS.get(dim, dim)),
                    old=f"{old:.2f}", new=f"{new:.2f}"))
        if not result["changes"]:
            lines.append(tr("（当前权重与你的决策一致，无需调整）"))
        answer = QMessageBox.question(
            self, tr("建议权重"),
            "\n".join(lines) + "\n\n" + tr("应用建议并保存？"))
        if answer != QMessageBox.Yes:
            return
        for dim, value in result["weights"].items():
            if dim in self.weight_boxes:
                self.weight_boxes[dim].setValue(float(value))
        QMessageBox.information(
            self, tr("已应用建议"),
            tr("建议权重已填入。点击“保存并重新评分”后生效；可随时恢复默认。"),
        )

    def _save(self, rescore: bool) -> None:
        dims = {key: box.isChecked() for key, box in self.dim_boxes.items()}
        weights = {key: round(spin.value(), 3) for key, spin in self.weight_boxes.items()}
        db.set_setting(self.conn, "score_dims", json.dumps(dims, ensure_ascii=False))
        db.set_setting(self.conn, "score_weights", json.dumps(weights, ensure_ascii=False))
        self.rescore = rescore
        self.accept()
