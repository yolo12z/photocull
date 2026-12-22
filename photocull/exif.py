"""EXIF 读取：Pillow 优先，exiftool 可选回退；时间兜底与降级标注。"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from PIL import ExifTags, Image

from .config import SHOOT_DAY_BOUNDARY_HOUR

_EXIFTOOL = None
_NAME_TS_RE = re.compile(
    r"(?P<y>(?:19|20)\d{2})[_-]?(?P<m>\d{2})[_-]?(?P<d>\d{2})"
    r"[ _T-]?(?P<H>\d{2})(?P<M>\d{2})(?P<S>\d{2})"
)

TAG_DATETIME_ORIGINAL = 36867
TAG_DATETIME_DIGITIZED = 36868
TAG_DATETIME = 306
TAG_MAKE = 271
TAG_MODEL = 272
TAG_ORIENTATION = 274
TAG_SERIAL = 42033
TAG_LENS_MODEL = 42036
TAG_LENS_SPEC = 42034
TAG_FOCAL = 37386
TAG_EXPOSURE = 33434
TAG_FNUMBER = 33437
TAG_ISO = 34855
TAG_ISO_ALT = 0x8832
TAG_FLASH = 37385
TAG_OFFSET_TIME = 36881


def exiftool_available() -> bool:
    global _EXIFTOOL
    if _EXIFTOOL is None:
        _EXIFTOOL = shutil.which("exiftool")
    return bool(_EXIFTOOL)


@dataclass
class ExifInfo:
    timestamp: float | None = None
    timestamp_reliable: bool = True
    timestamp_source: str = "exif"
    make: str | None = None
    model: str | None = None
    serial: str | None = None
    lens_model: str | None = None
    lens_id: str | None = None
    lens_reliable: bool = True
    focal: float | None = None
    exposure_time: float | None = None
    f_number: float | None = None
    iso: int | None = None
    flash_raw: int | None = None
    flash_fired: bool | None = None
    flash_mode: int | None = None
    flash_external: bool | None = None
    flash_type: str | None = None
    width: int | None = None
    height: int | None = None
    orientation: int | None = None
    offset_time: str | None = None
    extra: dict = field(default_factory=dict)

    def to_json(self) -> str:
        payload = {
            "make": self.make,
            "model": self.model,
            "serial": self.serial,
            "lens_model": self.lens_model,
            "lens_id": self.lens_id,
            "lens_reliable": self.lens_reliable,
            "focal": self.focal,
            "exposure_time": self.exposure_time,
            "f_number": self.f_number,
            "iso": self.iso,
            "flash_raw": self.flash_raw,
            "flash_fired": self.flash_fired,
            "flash_mode": self.flash_mode,
            "flash_external": self.flash_external,
            "flash_type": self.flash_type,
            "offset_time": self.offset_time,
            "timestamp_source": self.timestamp_source,
            "timestamp_reliable": self.timestamp_reliable,
            **self.extra,
        }
        return json.dumps(payload, ensure_ascii=False)


def _exiftool_value(data: dict, name: str):
    if name in data:
        return data[name]
    matches = [value for key, value in data.items()
               if key.rsplit(":", 1)[-1] == name]
    return matches[0] if matches else None


def _maker_flash_metadata(data: dict) -> tuple[bool | None, str | None, dict]:
    raw = {
        key: value for key, value in data.items()
        if key.rsplit(":", 1)[-1] in {
            "ExternalFlash", "ExternalFlashModel", "FlashModel", "FlashType"
        } and (":" in key or key in {
            "ExternalFlash", "ExternalFlashModel", "FlashModel", "FlashType"
        })
    }
    external = None
    flash_type = None
    for key, value in raw.items():
        tag = key.rsplit(":", 1)[-1]
        text = _clean(value)
        if tag == "ExternalFlash":
            normalized = str(value).strip().casefold()
            if normalized in {"1", "true", "yes", "on", "attached", "external"}:
                external = True
            elif normalized in {"0", "false", "no", "off", "none", "internal", "built-in"}:
                external = False
        elif text and text.casefold() not in {"none", "unknown", "n/a", "-", "0"}:
            flash_type = text
            normalized = text.casefold()
            if any(marker in normalized for marker in (
                    "no external", "not attached", "none", "built-in", "built in", "internal")):
                external = False
            elif tag == "ExternalFlashModel" or any(
                    marker in normalized for marker in ("external", "speedlite", "speedlight")):
                external = True
    return external, flash_type, raw


def _clean(value) -> str | None:
    if value is None:
        return None
    if isinstance(value, bytes):
        value = value.decode("utf-8", "ignore")
    text = str(value).replace("\x00", "").strip()
    return text or None


def _rational(value) -> float | None:
    if value is None:
        return None
    try:
        if isinstance(value, tuple) and len(value) == 2:
            num, den = value
            return float(num) / float(den) if den else None
        if hasattr(value, "numerator") and hasattr(value, "denominator"):
            return float(value.numerator) / float(value.denominator or 1)
        return float(value)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _as_int(value) -> int | None:
    try:
        if isinstance(value, (tuple, list)):
            value = value[0] if value else None
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _parse_exif_datetime(text) -> float | None:
    text = _clean(text)
    if not text:
        return None
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y:%m:%d %H:%M", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(text, fmt).timestamp()
        except ValueError:
            continue
    return None


def guess_timestamp_from_name(name: str) -> float | None:
    m = _NAME_TS_RE.search(name)
    if not m:
        return None
    try:
        return datetime(
            int(m["y"]), int(m["m"]), int(m["d"]),
            int(m["H"]), int(m["M"]), int(m["S"]),
        ).timestamp()
    except ValueError:
        return None


def decode_flash(value: int | None) -> tuple[bool | None, int | None]:
    """返回 (是否触发, 闪光模式: 0未知 1强制开 2强制关 3自动)。"""
    if value is None:
        return None, None
    return bool(value & 0x01), (value >> 3) & 0x03


def shoot_date(timestamp: float | None, boundary_hour: int = SHOOT_DAY_BOUNDARY_HOUR) -> str | None:
    if timestamp is None:
        return None
    dt = datetime.fromtimestamp(timestamp) - timedelta(hours=boundary_hour)
    return dt.strftime("%Y-%m-%d")


def _read_with_pillow(path: Path, info: ExifInfo) -> bool:
    try:
        with Image.open(path) as im:
            info.width, info.height = im.size
            exif = im.getexif()
            root = dict(exif)
            try:
                sub = dict(exif.get_ifd(ExifTags.IFD.Exif))
            except Exception:
                sub = {}
    except Exception:
        return False

    merged = {**root, **sub}
    info.make = _clean(merged.get(TAG_MAKE))
    info.model = _clean(merged.get(TAG_MODEL))
    info.serial = _clean(merged.get(TAG_SERIAL))
    lens_model = _clean(merged.get(TAG_LENS_MODEL))
    if lens_model and lens_model.lower() not in {"unknown", "n/a", "-"}:
        info.lens_model = lens_model
    spec = merged.get(TAG_LENS_SPEC)
    if isinstance(spec, (tuple, list)) and len(spec) == 4:
        lo, hi = _rational(spec[0]), _rational(spec[1])
        ap = _rational(spec[3])
        if lo and hi:
            info.lens_id = f"{lo:g}-{hi:g}mm" + (f" f/{ap:g}" if ap else "")
    info.focal = _rational(merged.get(TAG_FOCAL))
    info.exposure_time = _rational(merged.get(TAG_EXPOSURE))
    info.f_number = _rational(merged.get(TAG_FNUMBER))
    info.iso = _as_int(merged.get(TAG_ISO)) or _as_int(merged.get(TAG_ISO_ALT))
    info.flash_raw = _as_int(merged.get(TAG_FLASH))
    info.flash_fired, info.flash_mode = decode_flash(info.flash_raw)
    info.orientation = _as_int(merged.get(TAG_ORIENTATION))
    info.offset_time = _clean(merged.get(TAG_OFFSET_TIME))
    info.extra["exif_available"] = True

    ts = None
    for tag, source in (
        (TAG_DATETIME_ORIGINAL, "DateTimeOriginal"),
        (TAG_DATETIME_DIGITIZED, "DateTimeDigitized"),
        (TAG_DATETIME, "DateTime"),
    ):
        ts = _parse_exif_datetime(merged.get(tag))
        if ts is not None:
            info.timestamp = ts
            info.timestamp_source = source
            info.timestamp_reliable = True

    info.extra["af_point"] = merged.get("AFPointSelected")
    info.extra["af_points_in_focus"] = merged.get("AFPointsInFocus")
    info.extra["af_point_coordinates"] = (
        merged.get("AFPointSelectedCoordinates") or merged.get("AFPointsInFocusCoordinates")
    )
    if info.lens_model is None:
        info.lens_reliable = False
    return info.timestamp is not None


def _read_with_exiftool(path: Path, info: ExifInfo) -> bool:
    if not exiftool_available():
        return False
    try:
        out = subprocess.run(
            [_EXIFTOOL, "-json", "-G1", "-n", "-fast", str(path)],
            capture_output=True, text=True, timeout=20,
        )
        data = json.loads(out.stdout)[0]
    except Exception:
        return False

    exif_name_map = {
        "AFInfo2.AFPointsInFocus": "AFPointsInFocus",
        "AFInfo2.AFPointSelected": "AFPointSelected",
        "AFInfo2.AFPointsInFocusCoordinates": "AFPointsInFocusCoordinates",
        "AFInfo2.AFPointSelectedCoordinates": "AFPointSelectedCoordinates",
    }
    for exif_key, extra_key in exif_name_map.items():
        value = data.get(exif_key)
        if value is None:
            value = _exiftool_value(data, extra_key)
        if value is not None:
            data.setdefault(extra_key, value)
    info.make = _clean(_exiftool_value(data, "Make")) or info.make
    info.model = _clean(_exiftool_value(data, "Model")) or info.model
    info.serial = _clean(_exiftool_value(data, "SerialNumber")
                         or _exiftool_value(data, "BodySerialNumber")) or info.serial
    info.lens_model = _clean(_exiftool_value(data, "LensModel")) or info.lens_model
    info.focal = _exiftool_value(data, "FocalLength") or info.focal
    info.exposure_time = _exiftool_value(data, "ExposureTime") or info.exposure_time
    info.f_number = _exiftool_value(data, "FNumber") or info.f_number
    info.iso = _as_int(_exiftool_value(data, "ISO")) or info.iso
    flash_raw = _exiftool_value(data, "Flash")
    if flash_raw is not None:
        info.flash_raw = _as_int(flash_raw)
    info.flash_external, info.flash_type, maker_flash = _maker_flash_metadata(data)
    if maker_flash:
        info.extra["maker_flash_raw"] = maker_flash
    info.flash_fired, info.flash_mode = decode_flash(info.flash_raw)
    ts = _parse_exif_datetime(_exiftool_value(data, "DateTimeOriginal")) or _parse_exif_datetime(
        _exiftool_value(data, "CreateDate")
    )
    if ts is not None:
        info.timestamp = ts
        info.timestamp_source = "DateTimeOriginal(exiftool)"
        info.timestamp_reliable = True
    info.extra["af_point"] = data.get("AFPointSelected") or info.extra.get("af_point")
    info.extra["af_points_in_focus"] = data.get("AFPointsInFocus") or info.extra.get("af_points_in_focus")
    info.extra["af_point_coordinates"] = (
        data.get("AFPointSelectedCoordinates")
        or data.get("AFPointsInFocusCoordinates")
        or info.extra.get("af_point_coordinates")
    )
    info.extra["exiftool"] = True
    return True


def read_exif(path: str | Path) -> ExifInfo:
    path = Path(path)
    info = ExifInfo()
    _read_with_pillow(path, info)
    if exiftool_available():
        _read_with_exiftool(path, info)

    try:
        stat = path.stat()
        mtime = stat.st_mtime
    except OSError:
        mtime = None

    if info.timestamp is None:
        ts = guess_timestamp_from_name(path.name)
        if ts is not None:
            info.timestamp = ts
            info.timestamp_source = "filename"
            info.timestamp_reliable = False
        elif mtime is not None:
            info.timestamp = mtime
            info.timestamp_source = "mtime"
            info.timestamp_reliable = False
        info.extra["fallback"] = True
    return info
