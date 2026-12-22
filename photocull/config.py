"""全局配置与默认参数（与 docs/design.md 第 6、7 节一致）。"""

from __future__ import annotations

import os
import re
from pathlib import Path

APP_NAME = "PhotoCull"
CACHE_DIR_NAME = ".cullcache"

RAW_EXT = {
    ".cr2", ".cr3", ".nef", ".nrw", ".arw", ".srf", ".sr2", ".orf", ".rw2",
    ".raf", ".pef", ".dng", ".srw", ".3fr", ".erf", ".mef", ".mos", ".mrw",
    ".x3f",
}
JPEG_EXT = {".jpg", ".jpeg", ".jpe"}
IMAGE_EXT = RAW_EXT | JPEG_EXT | {".tif", ".tiff", ".png", ".heic"}

# ---- 分组默认参数 ----
SHORT_GAP_SECONDS = 10.0          # 计算 base 的“短间隔”上限
T_BURST_MIN = 0.8
T_BURST_MAX = 3.0
T_BURST_SCALE = 1.8
PRESET_T_BURST = {                # 预设直接指定阈值
    "portrait": 2.5,
    "sports": 1.0,
    "event": 2.0,
    "landscape": 3.0,
    "timelapse": 30.0,
}
T_SCENE_MIN = 900.0               # 15 分钟
SCENE_BURST_FACTOR = 20.0

DELAY_MIN_FRAMES = 10
DELAY_MIN_GAP = 2.0
DELAY_MAX_GAP = 60.0
DELAY_STABILITY = 0.3

COMPOSITE_MAX_GAP = 2.0
HDR_MAX_GAP = 1.5
HDR_MIN_FRAMES = 3
HDR_MAX_FRAMES = 9
CONTENT_SCENE_DIFF_THRESHOLD = 0.2
CONTENT_SCENE_STABILITY_THRESHOLD = 0.12

SHOOT_DAY_BOUNDARY_HOUR = 4       # 凌晨 4 点分界

# ---- 检测默认参数 ----
PREVIEW_MAX_EDGE = 1200
PROXY_MAX_EDGE = 2560
PIXMAP_CACHE_MB = 512        # 对比页代理图内存上限（当前宫格始终保留）
FULL_PIXMAP_CACHE_MB = 256   # 全分辨率缓存上限
CLARITY_Z_WEIGHT = 0.6
OPEN_EYE_WEIGHT = 0.3
DUPLICATE_PENALTY_WEIGHT = 0.1
DUPLICATE_HAMMING_MAX = 6
EXPOSURE_CLIP_RATIO = 0.02        # 两端贴边像素比例阈值
EAR_CLOSED_THRESHOLD = 0.18

# ---- 评分维度开关与融合权重 ----
# settings 表 key=score_dims 可存 JSON 覆盖开关，例如 {"composition": false}
SCORE_DIMS_DEFAULT = {
    "clarity": True,
    "eye": True,
    "duplicate": True,
    "exposure": True,
    "motion_blur": True,
    "composition": True,
    "aesthetic": False,      # 实验性美感评分默认关闭
}
SCORE_WEIGHTS = {
    "clarity": CLARITY_Z_WEIGHT,
    "eye": OPEN_EYE_WEIGHT,
    "duplicate": DUPLICATE_PENALTY_WEIGHT,
    "exposure": 0.10,
    "motion_blur": 0.10,
    "composition": 0.05,
    "aesthetic": 0.05,
}
MOTION_BLUR_RATIO_THRESHOLD = 4.0   # 方向梯度能量差异倍数
COMPOSITION_TILT_WARN_DEG = 2.0     # 地平线倾斜提示阈值
AESTHETIC_STD_SCALE = 64.0          # 对比度归一化尺度
AESTHETIC_COLOR_SCALE = 64.0        # 色彩丰富度归一化尺度

# 权重预设：只改权重，不改维度开关；应用后需用户保存并重新评分
WEIGHT_PRESETS = {
    "default": dict(SCORE_WEIGHTS),
    "portrait": {
        "clarity": 0.65, "eye": 0.45, "duplicate": 0.10, "exposure": 0.10,
        "motion_blur": 0.05, "composition": 0.05, "aesthetic": 0.05,
    },
    "event": {
        "clarity": 0.55, "eye": 0.35, "duplicate": 0.15, "exposure": 0.10,
        "motion_blur": 0.15, "composition": 0.05, "aesthetic": 0.05,
    },
    "landscape": {
        "clarity": 0.70, "eye": 0.05, "duplicate": 0.10, "exposure": 0.10,
        "motion_blur": 0.05, "composition": 0.15, "aesthetic": 0.10,
    },
    "timelapse": {
        "clarity": 0.50, "eye": 0.00, "duplicate": 0.20, "exposure": 0.15,
        "motion_blur": 0.15, "composition": 0.10, "aesthetic": 0.05,
    },
}

# ---- XMP ----
XMP_NS = {
    "x": "adobe:ns:meta/",
    "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "xmp": "http://ns.adobe.com/xap/1.0/",
    "cull": "https://photocull.local/ns/1.0/",
}


def project_root(root: str | os.PathLike | None = None) -> Path:
    return Path(root or os.getcwd()).resolve()


def cache_dir(root: Path) -> Path:
    p = root / CACHE_DIR_NAME
    (p / "thumbs").mkdir(parents=True, exist_ok=True)
    (p / "previews").mkdir(parents=True, exist_ok=True)
    (p / "proxies").mkdir(parents=True, exist_ok=True)
    (p / "full").mkdir(parents=True, exist_ok=True)
    (p / "logs").mkdir(parents=True, exist_ok=True)
    return p


def db_path(root: Path) -> Path:
    return cache_dir(root) / "db.sqlite"


_USER_PATH_RE = re.compile(r"([A-Za-z]:[\\/]Users[\\/])[^\\/:*?\"<>|\r\n]+", re.I)
_SERIAL_RE = re.compile(
    r"(?i)\b(serial(?:number)?|序列号|sn)(\s*[:=]\s*)([A-Za-z0-9-]{4,})"
)


def redact_text(text: str) -> str:
    """日志/错误信息脱敏：隐藏系统用户名与相机序列号。"""
    text = text.replace(str(Path.home()), "~")
    text = _USER_PATH_RE.sub(r"\1<user>", text)
    return _SERIAL_RE.sub(r"\1\2***", text)
