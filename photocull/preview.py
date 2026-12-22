"""缩略图/预览图生成与缓存（RAW 通过 exiftool 提取内嵌预览）。"""

from __future__ import annotations

import hashlib
import io
import subprocess
from pathlib import Path

from PIL import Image

from .config import RAW_EXT, PREVIEW_MAX_EDGE, PROXY_MAX_EDGE
from .exif import exiftool_available


def _cache_key(path: Path) -> str:
    try:
        stat = path.stat()
        raw = f"{path.resolve()}|{stat.st_mtime_ns}|{stat.st_size}"
    except OSError:
        raw = str(path)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:24]


def _extract_raw_preview_bytes(path: Path) -> bytes | None:
    """用 exiftool 提取 RAW 内嵌 JPEG 预览；失败返回 None。"""
    if not exiftool_available():
        return None
    for tag in ("-PreviewImage", "-JpgFromRaw", "-ThumbnailImage"):
        try:
            out = subprocess.run(
                ["exiftool", "-b", tag, str(path)],
                capture_output=True, timeout=30,
            )
            if out.returncode == 0 and out.stdout:
                return out.stdout
        except Exception:
            continue
    return None


def resolve_full_image(
    path: str | Path,
    cache_root: str | Path,
) -> tuple[Path | None, str | None]:
    """返回可用于 1:1 查看的全分辨率图像路径。

    普通图片直接返回原图；RAW 没有可直接解码的像素，改为提取内嵌 JPEG 预览并缓存到
    ``full/`` 目录。返回值与 :func:`ensure_preview` 一致，失败时附带原因。
    """
    path = Path(path)
    if path.suffix.lower() not in RAW_EXT:
        return (path, None) if path.exists() else (None, "原图不存在")

    target = Path(cache_root) / "full" / f"{_cache_key(path)}.jpg"
    if target.exists():
        return target, None
    data = _extract_raw_preview_bytes(path)
    if not data:
        return None, "RAW 内嵌预览提取失败（需要 exiftool），无法 1:1 查看"
    try:
        image = Image.open(io.BytesIO(data)).convert("RGB")
        target.parent.mkdir(parents=True, exist_ok=True)
        image.save(target, "JPEG", quality=95)
        image.close()
        return target, None
    except Exception as exc:  # noqa: BLE001
        return None, f"RAW 预览缓存失败: {exc}"


def _ensure_scaled(
    path: str | Path,
    target_dir: str | Path,
    max_edge: int,
    quality: int,
) -> tuple[Path | None, str | None]:
    path = Path(path)
    target = Path(target_dir) / f"{_cache_key(path)}.jpg"
    if target.exists():
        return target, None

    image = None
    try:
        if path.suffix.lower() in RAW_EXT:
            data = _extract_raw_preview_bytes(path)
            if not data:
                return None, "RAW 内嵌预览提取失败（需要 exiftool）"
            image = Image.open(io.BytesIO(data))
        else:
            image = Image.open(path)
        image = image.convert("RGB")
    except Exception as exc:  # noqa: BLE001
        return None, f"无法打开预览: {exc}"

    try:
        image.thumbnail((max_edge, max_edge))
        target.parent.mkdir(parents=True, exist_ok=True)
        image.save(target, "JPEG", quality=quality)
        return target, None
    finally:
        try:
            image.close()
        except Exception:
            pass


def ensure_preview(
    path: str | Path,
    cache_root: str | Path,
    max_edge: int = PREVIEW_MAX_EDGE,
) -> tuple[Path | None, str | None]:
    """返回 (预览图路径, 失败原因)。预览图缓存名为内容无关的路径指纹，可安全清理。"""
    return _ensure_scaled(path, cache_root, max_edge, 88)


def ensure_proxy(
    path: str | Path,
    cache_root: str | Path,
    max_edge: int = PROXY_MAX_EDGE,
) -> tuple[Path | None, str | None]:
    """生成较大尺寸代理图，供对比页缩放查看，避免频繁回退 1200px 预览。"""
    return _ensure_scaled(path, Path(cache_root) / "proxies", max_edge, 92)
