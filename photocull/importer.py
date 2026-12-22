"""导入：扫描、RAW+JPEG 配对、双卡关系判断、去重、预检、写库。"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from . import db
from .config import CACHE_DIR_NAME, IMAGE_EXT, JPEG_EXT, RAW_EXT
from .exif import ExifInfo, read_exif, shoot_date
from .grouping import GROUP_RULES_DEFAULT, Frame, segment


@dataclass
class Unit:
    """一个拍摄单元：RAW+JPEG 配对后只算一帧。"""
    path: Path
    pair_path: Path | None
    size: int
    mtime: float
    info: ExifInfo
    stem: str
    files: list[Path] = field(default_factory=list)
    source_path: Path | None = None

    @property
    def ext(self) -> str:
        return self.path.suffix.lower()

    @property
    def timestamp(self) -> float | None:
        return self.info.timestamp


@dataclass
class SourceScan:
    root: Path
    units: list[Unit] = field(default_factory=list)
    file_count: int = 0
    camera_model: str | None = None
    camera_serial: str | None = None
    time_start: float | None = None
    time_end: float | None = None
    card_role: str = "unknown"
    time_offset_sec: int = 0
    relation_reason: str = ""
    unreadable: int = 0
    camera_label: str | None = None
    camera_label_explicit: bool = False

    def stats(self) -> dict:
        stamps = [u.timestamp for u in self.units if u.timestamp is not None]
        return {
            "path": str(self.root),
            "files": self.file_count,
            "units": len(self.units),
            "camera_model": self.camera_model,
            "camera_serial": self.camera_serial,
            "camera_label": self.camera_label,
            "time_start": min(stamps) if stamps else None,
            "time_end": max(stamps) if stamps else None,
            "cards": self.card_role,
            "relation": self.relation_reason,
            "unreadable": self.unreadable,
        }


def _iter_files(root: Path):
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        if CACHE_DIR_NAME in p.parts:
            continue
        if p.suffix.lower() in IMAGE_EXT:
            yield p


def _first_exif(unit_paths: list[Path]) -> tuple[ExifInfo, Path]:
    """优先主文件；主文件读不到时间时用同组另一格式兜底。"""
    primary = next((p for p in unit_paths if p.suffix.lower() in RAW_EXT), unit_paths[0])
    info = read_exif(primary)
    if info.timestamp is None or info.model is None:
        for other in unit_paths:
            if other == primary:
                continue
            alt = read_exif(other)
            if alt.timestamp is not None:
                info.timestamp = alt.timestamp
                info.timestamp_source = alt.timestamp_source + "(配对文件)"
                info.timestamp_reliable = alt.timestamp_reliable
            for attr in ("make", "model", "serial", "lens_model", "focal",
                         "exposure_time", "f_number", "iso", "flash_raw",
                         "flash_fired", "flash_mode", "flash_external", "flash_type"):
                if getattr(info, attr) is None and getattr(alt, attr) is not None:
                    setattr(info, attr, getattr(alt, attr))
    return info, primary


def scan_source(root: str | Path) -> SourceScan:
    root = Path(root).resolve()
    scan = SourceScan(root=root)
    if not root.exists():
        raise FileNotFoundError(f"来源不存在: {root}")

    by_stem: dict[str, list[Path]] = {}
    for file in _iter_files(root):
        scan.file_count += 1
        if file.stat().st_size == 0:
            scan.unreadable += 1
            continue
        key = file.stem.lower()
        by_stem.setdefault(key, []).append(file)

    for stem, paths in sorted(by_stem.items()):
        raw = [p for p in paths if p.suffix.lower() in RAW_EXT]
        jpg = [p for p in paths if p.suffix.lower() in JPEG_EXT]
        others = [p for p in paths if p not in raw and p not in jpg]
        group = raw or jpg or others
        primary = group[0]
        info, _ = _first_exif(group)
        pair = None
        if raw and jpg:
            pair = jpg[0] if primary.suffix.lower() in RAW_EXT else raw[0]
        try:
            stat = primary.stat()
            size, mtime = stat.st_size, stat.st_mtime
        except OSError:
            size, mtime = 0, 0.0
        scan.units.append(Unit(
            path=primary, pair_path=pair, size=size, mtime=mtime,
            info=info, stem=stem, files=group,
        ))

    scan.units.sort(key=lambda u: (u.timestamp is None, u.timestamp or 0.0))
    stamps = [u.timestamp for u in scan.units if u.timestamp is not None]
    scan.time_start = min(stamps) if stamps else None
    scan.time_end = max(stamps) if stamps else None

    # 来源级机身信息取出现最多的组合
    models: dict[tuple, int] = {}
    for u in scan.units:
        key = (u.info.model, u.info.serial)
        models[key] = models.get(key, 0) + 1
    if models:
        (model, serial), _ = max(models.items(), key=lambda kv: kv[1])
        scan.camera_model, scan.camera_serial = model, serial
    return scan


def _is_raw(unit: Unit) -> bool:
    return unit.ext in RAW_EXT


def _overlap_ratio(a: SourceScan, b: SourceScan) -> float:
    if not (a.time_start and a.time_end and b.time_start and b.time_end):
        return 0.0
    overlap = max(0.0, min(a.time_end, b.time_end) - max(a.time_start, b.time_start))
    span = min(a.time_end - a.time_start, b.time_end - b.time_start)
    return overlap / span if span > 0 else 1.0


def _numeric_suffix(name: str) -> int | None:
    digits = "".join(ch for ch in name if ch.isdigit())
    return int(digits) if digits else None


@dataclass
class OffsetSuggestion:
    """目标来源需要增加的秒数；仅建议，确认前不修改来源。"""
    offset_sec: int = 0
    confidence: float = 0.0
    matches: int = 0
    sample_count: int = 0
    reason: str = ""


def estimate_time_offset(reference: SourceScan, target: SourceScan,
                         max_offset_sec: int = 1800) -> OffsetSuggestion:
    """用一秒时间桶的互相关估计 target 相对 reference 的时钟偏移。"""
    stamps_a = sorted(
        u.timestamp for u in reference.units
        if u.timestamp is not None and u.info.timestamp_reliable
    )
    stamps_b = sorted(
        u.timestamp for u in target.units
        if u.timestamp is not None and u.info.timestamp_reliable
    )
    sample_count = min(len(stamps_a), len(stamps_b))
    if sample_count < 3:
        return OffsetSuggestion(sample_count=sample_count,
                                reason="两个来源都至少需要 3 张带可靠时间的照片")

    origin = min(stamps_a[0], stamps_b[0])
    hist_a: dict[int, int] = {}
    hist_b: dict[int, int] = {}
    for ts in stamps_a:
        index = int(round(ts - origin))
        hist_a[index] = hist_a.get(index, 0) + 1
    for ts in stamps_b:
        index = int(round(ts - origin))
        hist_b[index] = hist_b.get(index, 0) + 1

    scores: dict[int, int] = {}
    for lag in range(-max_offset_sec, max_offset_sec + 1):
        # b_index + lag = a_index，因此正 lag 表示 target 需要增加秒数。
        scores[lag] = sum(
            count * hist_a.get(index + lag, 0) for index, count in hist_b.items()
        )
    best_lag = max(scores, key=lambda lag: (scores[lag], -abs(lag)))
    best = scores[best_lag]
    second = max(
        (score for lag, score in scores.items() if abs(lag - best_lag) > 2),
        default=0,
    )
    coverage = best / max(1, sample_count)
    margin = (best - second) / best if best else 0.0
    confidence = min(0.95, max(0.0, coverage * (0.55 + 0.4 * margin)))
    if best < 3:
        confidence = 0.0
    direction = "增加" if best_lag >= 0 else "减少"
    reason = (
        f"将 {target.root.name} {direction} {abs(best_lag)} 秒后与 "
        f"{reference.root.name} 对齐；相关匹配 {best}/{sample_count}，"
        f"次峰差 {margin:.0%}"
    )
    if best < 3:
        reason += "；匹配不足，不建议自动对齐"
    return OffsetSuggestion(best_lag, confidence, best, sample_count, reason)


def offset_from_reference_photos(ref_path: str | Path,
                                 target_path: str | Path) -> OffsetSuggestion:
    """P1：以同一次快门事件的两张照片为基准，直接计算来源时间差。"""
    ref = Path(ref_path)
    target = Path(target_path)
    ref_info = read_exif(ref)
    target_info = read_exif(target)
    if ref_info.timestamp is None or target_info.timestamp is None:
        return OffsetSuggestion(reason="基准照片缺少拍摄时间，无法计算偏移")
    offset = int(round(ref_info.timestamp - target_info.timestamp))
    reliable = ref_info.timestamp_reliable and target_info.timestamp_reliable
    confidence = 0.9 if reliable else 0.4
    reason = (
        f"基准照片时间差 {offset:+d} 秒（{ref.name} − {target.name}）"
        + ("" if reliable else "；至少一张时间来自兜底，建议核对")
    )
    return OffsetSuggestion(offset, confidence, 1, 1, reason)


def detect_card_relation(a: SourceScan, b: SourceScan) -> tuple[str, str, float]:
    """返回 (卡关系, 理由, 置信度)。同时写入两个来源的 card_role。"""
    names_a = {u.stem for u in a.units}
    names_b = {u.stem for u in b.units}
    common = names_a & names_b
    smaller = max(1, min(len(names_a), len(names_b)))
    overlap_names = len(common) / smaller

    same_model = bool(a.camera_model and a.camera_model == b.camera_model)
    same_body = bool(a.camera_serial and b.camera_serial and a.camera_serial == b.camera_serial)
    if not a.camera_serial and not b.camera_serial and same_model and overlap_names > 0.8:
        same_body = True

    if same_body:
        if overlap_names > 0.8:
            role, reason, conf = "backup", f"同机身且文件名重合 {overlap_names:.0%}", 0.92
        else:
            raw_a = sum(1 for u in a.units if _is_raw(u))
            jpg_a = len(a.units) - raw_a
            raw_b = sum(1 for u in b.units if _is_raw(u))
            jpg_b = len(b.units) - raw_b
            complementary = common and (
                (raw_a > jpg_a and jpg_b > raw_b) or (jpg_a > raw_a and raw_b > jpg_b)
            )
            if complementary and len(common) / smaller > 0.5:
                role, reason, conf = "split", "同机身且 RAW/JPEG 互补，文件名对应", 0.8
            else:
                seq_a = _numeric_suffix(a.root.name) if a.root.name.isdigit() else None
                del seq_a
                ordered_a = [u for u in a.units if u.timestamp]
                ordered_b = [u for u in b.units if u.timestamp]
                continuous = (
                    ordered_a and ordered_b
                    and a.time_end is not None and b.time_start is not None
                    and a.time_end <= b.time_start + 60
                )
                if continuous and not common:
                    role, reason, conf = "overflow", "同机身、文件名序列连续、时间不重叠", 0.7
                else:
                    role, reason, conf = "unknown", "同机身但关系不明确", 0.35
    else:
        ratio = _overlap_ratio(a, b)
        if ratio > 0.3:
            role, reason, conf = "multi_cam", f"不同机身、拍摄时间重叠 {ratio:.0%}", 0.75
        else:
            role, reason, conf = "unknown", "不同机身、时间重叠低", 0.4

    a.card_role = b.card_role = role
    a.relation_reason = b.relation_reason = reason
    return role, reason, conf


@dataclass
class Precheck:
    sources: int = 0
    files: int = 0
    units: int = 0
    pairs: int = 0
    duplicates: int = 0
    unreliable_time: int = 0
    missing_lens: int = 0
    missing_flash: int = 0
    unreadable: int = 0
    estimated_scenes: int = 0
    estimated_bursts: int = 0
    estimated_delays: int = 0
    estimated_composites: int = 0
    estimated_by_type: dict = field(default_factory=dict)
    relations: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "sources": self.sources,
            "files": self.files,
            "units": self.units,
            "pairs": self.pairs,
            "duplicates": self.duplicates,
            "unreliable_time": self.unreliable_time,
            "missing_lens": self.missing_lens,
            "missing_flash": self.missing_flash,
            "unreadable": self.unreadable,
            "estimated_scenes": self.estimated_scenes,
            "estimated_bursts": self.estimated_bursts,
            "estimated_delays": self.estimated_delays,
            "estimated_composites": self.estimated_composites,
            "estimated_by_type": self.estimated_by_type,
            "relations": self.relations,
        }


def _estimate_groups(scans: list[SourceScan], preset: str | None,
                     group_rules: dict | None = None) -> dict:
    """复用正式分组算法预估数量，不创建数据库记录。"""
    by_camera: dict[str, list[Frame]] = {}
    seen: dict[tuple[str, int], list[str | None]] = {}
    photo_id = 1
    for source_index, scan in enumerate(scans):
        for unit in scan.units:
            key = (unit.stem, unit.size)
            prior_labels = seen.get(key, [])
            matching_camera = any(
                not scan.camera_label or not label or label == scan.camera_label
                for label in prior_labels)
            is_duplicate = (source_index > 0 and scan.card_role == "backup"
                            and key in seen and matching_camera)
            seen.setdefault(key, []).append(scan.camera_label)
            if is_duplicate or unit.timestamp is None:
                continue
            digits = re.findall(r"\d+", unit.path.stem)
            camera = db.camera_key(scan.camera_label, unit.info.serial, unit.info.model)
            by_camera.setdefault(camera, []).append(Frame(
                photo_id=photo_id,
                ts=float(unit.timestamp) + scan.time_offset_sec,
                camera=db.camera_key(scan.camera_label, unit.info.serial, unit.info.model),
                focal=unit.info.focal,
                exposure=unit.info.exposure_time,
                f_number=unit.info.f_number,
                iso=unit.info.iso,
                focus_distance=unit.info.extra.get("focus_distance"),
                name_digits=int(digits[-1]) if digits else None,
                image_path=str(unit.pair_path or unit.path),
            ))
            photo_id += 1

    counts = {"scene": 0, "burst": 0, "delay": 0,
              "hdr": 0, "pano": 0, "focus_stack": 0}
    for frames in by_camera.values():
        result = segment(frames, preset, group_rules or GROUP_RULES_DEFAULT)
        counts["scene"] += len(result["scenes"])
        for draft in result["groups"]:
            counts[draft.type] = counts.get(draft.type, 0) + 1
    return counts


def precheck(scans: list[SourceScan], preset: str | None = "auto",
             group_rules: dict | None = None) -> Precheck:
    pc = Precheck(sources=len(scans))
    all_units = [u for s in scans for u in s.units]
    pc.files = sum(s.file_count for s in scans)
    pc.units = len(all_units)
    pc.pairs = sum(1 for u in all_units if u.pair_path)
    pc.unreliable_time = sum(1 for u in all_units if not u.info.timestamp_reliable)
    pc.missing_lens = sum(1 for u in all_units if not u.info.lens_reliable)
    pc.missing_flash = sum(1 for u in all_units if u.info.flash_raw is None)
    pc.unreadable = sum(s.unreadable for s in scans)

    seen = set()
    for i, s in enumerate(scans):
        for u in s.units:
            key = (u.stem, u.size)
            if i > 0 and s.card_role == "backup" and key in seen:
                pc.duplicates += 1
            seen.add(key)
    pc.estimated_by_type = _estimate_groups(scans, preset, group_rules)
    pc.estimated_scenes = pc.estimated_by_type.get("scene", 0)
    pc.estimated_bursts = pc.estimated_by_type.get("burst", 0)
    pc.estimated_delays = pc.estimated_by_type.get("delay", 0)
    pc.estimated_composites = sum(
        pc.estimated_by_type.get(kind, 0) for kind in ("hdr", "pano", "focus_stack")
    )
    pc.relations = [s.stats() for s in scans]
    return pc


def _fingerprint(unit: Unit) -> str:
    """前 64KB 哈希，仅在需要更稳判重时使用。"""
    h = hashlib.sha1()
    try:
        with open(unit.path, "rb") as fh:
            h.update(fh.read(65536))
        h.update(str(unit.size).encode())
        return h.hexdigest()
    except OSError:
        return ""


def _lens_label(info: ExifInfo) -> tuple[str | None, str | None, int]:
    if info.lens_model:
        return info.lens_model, None, 1
    if info.lens_id:
        return None, info.lens_id, 0
    if info.focal:
        return None, f"未知镜头 {info.focal:g}mm", 0
    return None, "未知镜头", 0


INVALID_NAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def _safe_component(value: str, fallback: str = "unknown") -> str:
    cleaned = INVALID_NAME_CHARS.sub("_", str(value)).strip(" .")
    return cleaned[:80] or fallback


def _template_values(unit: Unit, source: Path) -> dict[str, str]:
    from datetime import datetime

    stamp = datetime.fromtimestamp(unit.timestamp) if unit.timestamp else None
    lens_model, lens_id, _ = _lens_label(unit.info)
    return {
        "shoot_date": shoot_date(unit.timestamp) or "unknown-date",
        "year": stamp.strftime("%Y") if stamp else "unknown",
        "month": stamp.strftime("%m") if stamp else "unknown",
        "day": stamp.strftime("%d") if stamp else "unknown",
        "camera": _safe_component(unit.info.model or "unknown-camera"),
        "serial": _safe_component(unit.info.serial or "unknown-serial"),
        "lens": _safe_component(lens_model or lens_id or "unknown-lens"),
        "stem": _safe_component(source.stem),
        "ext": source.suffix.lstrip("."),
        "name": _safe_component(source.name),
    }


def _unique_path(target: Path) -> Path:
    if not target.exists():
        return target
    for index in range(1, 10000):
        candidate = target.with_name(f"{target.stem}_{index}{target.suffix}")
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"目标文件重名过多: {target}")


def _copy_unit(unit: Unit, dest_root: Path, template: str,
               name_template: str | None) -> None:
    """按模板复制一个拍摄单元的全部文件，并改写 unit 的路径指向副本。"""
    dest_root = Path(dest_root)
    if unit.source_path is None:
        unit.source_path = unit.path
    mapping: dict[Path, Path] = {}
    for source in unit.files:
        values = _template_values(unit, source)
        try:
            rel_dir = template.format(**values)
            filename = (name_template.format(**values) if name_template else source.name)
        except KeyError as exc:
            raise RuntimeError(f"模板占位符不存在: {exc}") from exc
        rel_parts = [part for part in Path(rel_dir).parts if part not in ("", ".")]
        if Path(rel_dir).is_absolute() or ".." in rel_parts:
            raise RuntimeError("目标模板必须使用相对路径，且不允许包含 ..")
        filename = _safe_component(filename, fallback=source.name)
        if not Path(filename).suffix:
            filename += source.suffix
        target = dest_root.joinpath(*rel_parts) / filename
        if target.exists() and target.stat().st_size == source.stat().st_size:
            mapping[source] = target
            continue
        target = _unique_path(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        mapping[source] = target
    if unit.path not in mapping:
        raise RuntimeError(f"主文件复制失败: {unit.path}")
    unit.files = [mapping[p] for p in unit.files]
    unit.path = mapping[unit.source_path]
    unit.pair_path = mapping.get(unit.pair_path) if unit.pair_path else None


@dataclass
class ImportResult:
    project_id: int
    session_id: int
    imported: int = 0
    skipped_existing: int = 0
    duplicates: int = 0
    paired: int = 0
    copied: int = 0
    copy_errors: list[str] = field(default_factory=list)
    photos: list[int] = field(default_factory=list)
    sources: list[int] = field(default_factory=list)


def import_sources(
    conn,
    project_id: int,
    scans: list[SourceScan],
    rules: dict | None = None,
    merge_strategy: str | None = None,
    copy_to: str | Path | None = None,
    template: str = "{shoot_date}/{camera}/{lens}",
    name_template: str | None = None,
) -> ImportResult:
    rules = rules or {}
    result = ImportResult(project_id=project_id, session_id=0)

    if len(scans) > 1:
        for other in scans[1:]:
            detect_card_relation(scans[0], other)
    if len(scans) > 1 and all(scan.camera_label for scan in scans):
        labels = {scan.camera_label for scan in scans}
        if len(labels) > 1 and merge_strategy not in {"backup", "split", "overflow"}:
            for scan in scans:
                scan.card_role = "multi_cam"
    if merge_strategy:
        for s in scans:
            s.card_role = merge_strategy

    if copy_to:
        dest_root = Path(copy_to).resolve()
        for scan in scans:
            for unit in scan.units:
                try:
                    _copy_unit(unit, dest_root, template, name_template)
                    result.copied += 1
                except Exception as exc:  # noqa: BLE001
                    result.copy_errors.append(f"{unit.path}: {exc}")
        if result.copy_errors:
            raise RuntimeError(
                f"复制失败 {len(result.copy_errors)} 个文件，未写入数据库："
                + "；".join(result.copy_errors[:3]))

    source_ids: dict[int, int] = {}
    for s in scans:
        if not s.camera_label_explicit:
            previous = conn.execute(
                "SELECT camera_label FROM sources WHERE project_id=? AND path=? "
                "ORDER BY id DESC LIMIT 1", (project_id, str(s.root))).fetchone()
            if previous:
                s.camera_label = previous["camera_label"]
        cur = conn.execute(
            "INSERT INTO sources(project_id, path, source_type, camera_model, camera_serial,"
            " camera_label, card_role, file_count, time_start, time_end, time_offset_sec)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (project_id, str(s.root), "folder", s.camera_model, s.camera_serial,
             s.camera_label, s.card_role, s.file_count, s.time_start, s.time_end,
             s.time_offset_sec),
        )
        source_ids[id(s)] = cur.lastrowid
        result.sources.append(cur.lastrowid)

    pc = precheck(scans, rules.get("preset", "auto"),
                  {**GROUP_RULES_DEFAULT, **rules.get("group_rules", {})})
    cur = conn.execute(
        "INSERT INTO import_sessions(project_id, merge_strategy, time_offset_json,"
        " rule_preset_json, precheck_json) VALUES (?,?,?,?,?)",
        (
            project_id,
            merge_strategy or (scans[0].card_role if scans else "unknown"),
            json.dumps({str(s.root): s.time_offset_sec for s in scans}, ensure_ascii=False),
            json.dumps(rules, ensure_ascii=False),
            json.dumps(pc.to_dict(), ensure_ascii=False),
        ),
    )
    result.session_id = cur.lastrowid

    known: dict[str, list[tuple[int, Unit]]] = {}

    def find_duplicate(unit: Unit, split: bool) -> tuple[int, Unit] | None:
        for kept_id, kept_unit in known.get(unit.stem, []):
            if split:
                return kept_id, kept_unit
            if kept_unit.size == unit.size:
                return kept_id, kept_unit
            if rules.get("dedupe_hash") and _fingerprint(kept_unit) == _fingerprint(unit):
                return kept_id, kept_unit
        return None

    for scan in scans:
        sid = source_ids[id(scan)]
        dedupe = scan.card_role in {"backup", "split"}
        for unit in scan.units:
            duplicate = find_duplicate(unit, scan.card_role == "split") if dedupe else None
            dup = None
            if duplicate:
                kept_id, kept_unit = duplicate
                kept = conn.execute(
                    "SELECT camera_label FROM photos WHERE id=?", (kept_id,)).fetchone()
                if not scan.camera_label or not kept or kept["camera_label"] in (
                        None, scan.camera_label):
                    dup = duplicate
            if dup:
                kept_id, kept_unit = dup
                complements = _is_raw(kept_unit) != _is_raw(unit)
                if scan.card_role == "split" and complements and kept_unit.pair_path is None:
                    conn.execute(
                        "UPDATE photos SET pair_path = ? WHERE id = ?",
                        (str(unit.path), kept_id),
                    )
                    result.paired += 1
                else:
                    result.duplicates += 1
                conn.execute(
                    "INSERT OR REPLACE INTO source_photo_map(photo_id, source_id, original_path, is_duplicate_of)"
                    " VALUES (?,?,?,?)",
                    (kept_id, sid, str(unit.source_path or unit.path), kept_id),
                )
                continue

            row = conn.execute(
                "SELECT id, size, mtime, camera_label FROM photos"
                " WHERE project_id = ? AND path = ?",
                (project_id, str(unit.path)),
            ).fetchone()
            if row:
                result.skipped_existing += 1
                photo_id = row["id"]
                if row["camera_label"] is None and scan.camera_label:
                    conn.execute("UPDATE photos SET camera_label=? WHERE id=?",
                                 (scan.camera_label, photo_id))
                if abs((row["mtime"] or 0) - unit.mtime) > 1 or (row["size"] or 0) != unit.size:
                    conn.execute(
                        "UPDATE photos SET size=?, mtime=?, status='changed',"
                    " timestamp=?, timestamp_reliable=?, pair_path=?, camera_label=? WHERE id=?",
                    (unit.size, unit.mtime, unit.timestamp,
                     1 if unit.info.timestamp_reliable else 0,
                     str(unit.pair_path) if unit.pair_path else None,
                     scan.camera_label, photo_id),
                    )
            else:
                info = unit.info
                lens_model, lens_id, lens_reliable = _lens_label(info)
                cur2 = conn.execute(
                    "INSERT INTO photos(project_id, path, pair_path, size, mtime, camera_serial,"
                    " camera_label, lens, timestamp, timestamp_reliable, width, height, orientation, status,"
                    " camera_model, lens_model, lens_id, lens_info_reliable, has_flash, flash_mode,"
                    " flash_external, flash_info_reliable, shoot_date, exif_json)"
                    " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        project_id, str(unit.path),
                        str(unit.pair_path) if unit.pair_path else None,
                        unit.size, unit.mtime, info.serial, scan.camera_label,
                        lens_model or lens_id,
                        unit.timestamp, 1 if info.timestamp_reliable else 0,
                        info.width, info.height, info.orientation, "indexed",
                        info.model, lens_model, lens_id, lens_reliable,
                        (1 if info.flash_fired else 0) if info.flash_fired is not None else None,
                        info.flash_mode,
                        (1 if info.flash_external else 0) if info.flash_external is not None else None,
                        1 if info.flash_raw is not None else 0,
                        shoot_date(unit.timestamp), info.to_json(),
                    ),
                )
                photo_id = cur2.lastrowid
                conn.execute(
                    "INSERT OR IGNORE INTO decisions(photo_id) VALUES (?)", (photo_id,)
                )
                result.imported += 1
                result.photos.append(photo_id)
                if unit.pair_path:
                    result.paired += 1

            known.setdefault(unit.stem, []).append((photo_id, unit))
            conn.execute(
                "INSERT OR REPLACE INTO source_photo_map(photo_id, source_id, original_path, is_duplicate_of)"
                " VALUES (?,?,?,NULL)",
                (photo_id, sid, str(unit.source_path or unit.path)),
            )

    conn.commit()
    return result
