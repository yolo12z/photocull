"""分组：场景 / 连拍 / 延时 / HDR / 全景 / 景深合成 + 手动修正优先。"""

from __future__ import annotations

import json
import math
import re
import statistics
from functools import wraps
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from . import db
from .config import (
    COMPOSITE_MAX_GAP, DELAY_MAX_GAP, DELAY_MIN_FRAMES, DELAY_MIN_GAP,
    DELAY_STABILITY, HDR_MAX_FRAMES, HDR_MAX_GAP, HDR_MIN_FRAMES,
    PRESET_T_BURST, SCENE_BURST_FACTOR, SHORT_GAP_SECONDS, T_BURST_MAX,
    T_BURST_MIN, T_BURST_SCALE, T_SCENE_MIN, CONTENT_SCENE_DIFF_THRESHOLD,
    CONTENT_SCENE_STABILITY_THRESHOLD,
)

_DIGITS = re.compile(r"(\d+)")


@dataclass
class Frame:
    photo_id: int
    ts: float
    camera: str
    focal: float | None
    exposure: float | None
    f_number: float | None
    iso: int | None
    focus_distance: float | None
    name_digits: int | None
    exif: dict = field(default_factory=dict)
    image_path: str | None = None


@dataclass
class GroupDraft:
    type: str
    frames: list[Frame]
    confidence: float
    note: str = ""

    @property
    def start(self) -> float:
        return self.frames[0].ts

    @property
    def end(self) -> float:
        return self.frames[-1].ts


def _name_digits(path: str) -> int | None:
    stem = Path(path).stem
    digits = _DIGITS.findall(stem)
    if not digits:
        return None
    try:
        return int(digits[-1])
    except ValueError:
        return None


def load_frames(conn, project_id: int) -> list[Frame]:
    rows = conn.execute(
        """
        SELECT p.id, p.timestamp, p.camera_serial, p.camera_model, p.camera_label, p.path,
               COALESCE(p.pair_path, p.path) AS image_path, p.exif_json,
               COALESCE((
                   SELECT s.time_offset_sec FROM source_photo_map m
                   JOIN sources s ON s.id = m.source_id
                   WHERE m.photo_id = p.id AND m.is_duplicate_of IS NULL
                   ORDER BY s.id LIMIT 1
               ), 0) AS ts_offset
        FROM photos p
        WHERE p.project_id = ?
        """,
        (project_id,),
    ).fetchall()

    frames: list[Frame] = []
    for r in rows:
        if r["timestamp"] is None:
            continue
        try:
            exif = json.loads(r["exif_json"] or "{}")
        except json.JSONDecodeError:
            exif = {}
        frames.append(Frame(
            photo_id=r["id"],
            ts=float(r["timestamp"]) + float(r["ts_offset"] or 0),
            camera=db.camera_key(r["camera_label"], r["camera_serial"], r["camera_model"]),
            focal=exif.get("focal"),
            exposure=exif.get("exposure_time"),
            f_number=exif.get("f_number"),
            iso=exif.get("iso"),
            focus_distance=exif.get("focus_distance"),
            name_digits=_name_digits(r["path"]),
            exif=exif,
            image_path=r["image_path"],
        ))
    return frames


def compute_t_burst(frames: list[Frame], preset: str | None = None) -> float:
    if preset and preset != "auto" and preset in PRESET_T_BURST:
        return PRESET_T_BURST[preset]
    gaps = [
        b.ts - a.ts
        for a, b in zip(frames, frames[1:])
        if 0 < b.ts - a.ts <= SHORT_GAP_SECONDS
    ]
    if not gaps:
        return PRESET_T_BURST["event"]
    base = statistics.median(gaps)
    return max(T_BURST_MIN, min(T_BURST_MAX, base * T_BURST_SCALE))


def compute_t_scene(t_burst: float) -> float:
    return max(T_SCENE_MIN, SCENE_BURST_FACTOR * t_burst)


def _content_signature(path: str | None):
    if not path:
        return None
    try:
        with Image.open(path) as image:
            image = ImageOps.exif_transpose(image).convert("L").resize((32, 32))
            pixels = np.asarray(image, dtype=np.float32) / 255.0
    except (OSError, ValueError):
        return None
    low, high = np.quantile(pixels, (0.05, 0.95))
    if high - low < 0.05:
        return None
    # 用分位数归一化抵消曝光/亮度变化；低纹理或近乎纯色图像不作为换场依据。
    normalized = np.clip((pixels - low) / (high - low), 0.0, 1.0)
    histogram, _ = np.histogram(normalized, bins=16, range=(0.0, 1.0), density=False)
    histogram = histogram.astype(np.float32) / max(float(normalized.size), 1.0)
    return normalized, histogram


def _content_difference(left, right) -> float | None:
    if left is None or right is None:
        return None
    left_pixels, left_histogram = left
    right_pixels, right_histogram = right
    pixel_diff = float(np.mean(np.abs(left_pixels - right_pixels)))
    histogram_diff = float(np.sum(np.abs(left_histogram - right_histogram)) / 2.0)
    return 0.75 * pixel_diff + 0.25 * histogram_diff


def _content_scene_boundaries(frames: list[Frame], t_burst: float) -> list[int]:
    if len(frames) < 4:
        return []
    signatures = [_content_signature(frame.image_path) for frame in frames]
    differences = [
        _content_difference(left, right)
        for left, right in zip(signatures, signatures[1:])
    ]
    boundaries = []
    for index in range(2, len(frames) - 1):
        boundary_diff = differences[index - 1]
        if boundary_diff is None or boundary_diff < CONTENT_SCENE_DIFF_THRESHOLD:
            continue
        if frames[index].ts - frames[index - 1].ts > t_burst:
            continue
        left_diff = differences[index - 2]
        right_diff = differences[index]
        if (left_diff is not None and right_diff is not None
                and left_diff <= CONTENT_SCENE_STABILITY_THRESHOLD
                and right_diff <= CONTENT_SCENE_STABILITY_THRESHOLD):
            boundaries.append(index)
    return boundaries


def _split_scene_by_content(frames: list[Frame], t_burst: float) -> list[list[Frame]]:
    boundaries = _content_scene_boundaries(frames, t_burst)
    if not boundaries:
        return [frames]
    parts = []
    start = 0
    for boundary in boundaries:
        parts.append(frames[start:boundary])
        start = boundary
    parts.append(frames[start:])
    return [part for part in parts if part]


def _delay_runs(frames: list[Frame]) -> list[tuple[int, int]]:
    """返回满足延时条件的 [start, end) 索引区间。

    以 DELAY_MIN_FRAMES 帧滑窗找稳定段，再按中位间隔向两侧延伸，
    避免前后纯连拍/长间隔把整段稳定性带偏。
    """
    runs: list[tuple[int, int]] = []
    n = len(frames)
    i = 0
    window = DELAY_MIN_FRAMES
    while i + window <= n:
        gaps = [
            frames[k + 1].ts - frames[k].ts for k in range(i, i + window - 1)
        ]
        mean = statistics.mean(gaps)
        stable = mean > 0 and statistics.pstdev(gaps) / mean < DELAY_STABILITY
        if stable and all(DELAY_MIN_GAP <= g <= DELAY_MAX_GAP for g in gaps):
            median = statistics.median(gaps)
            j = i + window - 1
            while j + 1 < n:
                gap = frames[j + 1].ts - frames[j].ts
                if DELAY_MIN_GAP <= gap <= DELAY_MAX_GAP and abs(gap - median) <= 0.5 * median:
                    j += 1
                else:
                    break
            runs.append((i, j + 1))
            i = j + 1
        else:
            i += 1
    return runs


def _is_hdr(frames: list[Frame]) -> bool:
    if not (HDR_MIN_FRAMES <= len(frames) <= HDR_MAX_FRAMES):
        return False
    if any(b.ts - a.ts > HDR_MAX_GAP for a, b in zip(frames, frames[1:])):
        return False
    exposures = [float(f.exposure) for f in frames if f.exposure and f.exposure > 0]
    if len(exposures) != len(frames):
        return False
    # HDR 必须是快门速度的阶梯，不能仅凭 ISO 变化判定；曝光值应单调且至少有三档。
    log_exposures = sorted(math.log2(value) for value in exposures)
    steps = [b - a for a, b in zip(log_exposures, log_exposures[1:])]
    if len({round(value, 4) for value in exposures}) < 3:
        return False
    if any(step <= 0 or step > 4.5 for step in steps):
        return False
    if max(log_exposures) - min(log_exposures) < 1.5:
        return False
    if any(f.iso is None for f in frames):
        return True
    return len({f.iso for f in frames}) <= 2


def _is_pano(frames: list[Frame]) -> bool:
    if len(frames) < 3:
        return False
    if any(b.ts - a.ts > COMPOSITE_MAX_GAP for a, b in zip(frames, frames[1:])):
        return False
    focals = [f.focal for f in frames if f.focal and f.focal > 0]
    if len(focals) != len(frames) or (max(focals) - min(focals)) / max(focals) > 0.01:
        return False
    # 全景通常锁定曝光参数；曝光大幅变化更像 HDR，应交给 HDR 规则。
    exposures = [float(value) for value in (f.exposure for f in frames)
                 if value is not None and value > 0]
    if exposures and len(exposures) == len(frames) and max(exposures) / min(exposures) > 1.15:
        return False
    isos = {f.iso for f in frames if f.iso is not None}
    if len(isos) > 1:
        return False
    digits = [f.name_digits for f in frames]
    if any(d is None for d in digits):
        return False
    return all(b - a == 1 for a, b in zip(digits, digits[1:]))


def _is_focus_stack(frames: list[Frame]) -> bool:
    """依赖有效 FocusDistance、固定曝光参数与至少三个不同焦距距离。"""
    if len(frames) < 3 or len(frames) > 15:
        return False
    if any(b.ts - a.ts > COMPOSITE_MAX_GAP for a, b in zip(frames, frames[1:])):
        return False
    if any(value is None for value in (f.exposure for f in frames)):
        return False
    if any(value is None or value <= 0 for value in (f.f_number for f in frames)):
        return False
    if any(value is None for value in (f.iso for f in frames)):
        return False
    exposures = [float(f.exposure) for f in frames]
    apertures = [float(f.f_number) for f in frames]
    isos = [int(f.iso) for f in frames]
    if max(exposures) / min(exposures) > 1.02:
        return False
    if max(apertures) - min(apertures) > 0.1:
        return False
    if len(set(isos)) != 1:
        return False
    distances = [f.focus_distance for f in frames]
    if any(d is None or not math.isfinite(float(d)) or float(d) <= 0 for d in distances):
        return False
    return len({round(float(d), 6) for d in distances}) >= 3


GROUP_RULES_DEFAULT = {"hdr": True, "pano": True, "focus_stack": True}
GROUP_RULES_SETTING = "group_rules"


def load_group_rules(conn, project_id: int) -> dict:
    try:
        stored = json.loads(db.get_setting(conn, GROUP_RULES_SETTING, "{}") or "{}")
    except json.JSONDecodeError:
        stored = {}
    return {key: bool(stored.get(key, default))
            for key, default in GROUP_RULES_DEFAULT.items()}


def _classify_burst(frames: list[Frame], group_rules: dict | None = None) -> GroupDraft | None:
    rules = {**GROUP_RULES_DEFAULT, **(group_rules or {})}
    if len(frames) < 2:
        return None
    if rules["hdr"] and _is_hdr(frames):
        return GroupDraft("hdr", frames, 0.7, "曝光阶梯变化，疑似 HDR 包围")
    if rules["pano"] and _is_pano(frames):
        return GroupDraft("pano", frames, 0.6, "焦距一致、文件名连续，疑似全景接片")
    if rules["focus_stack"] and _is_focus_stack(frames):
        return GroupDraft("focus_stack", frames, 0.5, "同参数、焦点距离变化，疑似景深合成")
    confidence = 0.85 if len(frames) <= 5 else 0.7
    return GroupDraft("burst", frames, confidence, "连拍（组内选峰值）")


def segment(frames: list[Frame], preset: str | None = None,
            group_rules: dict | None = None) -> dict:
    """对单机位帧序列做分组，返回 scenes / groups / ungrouped。"""
    frames = sorted(frames, key=lambda f: f.ts)
    t_burst = compute_t_burst(frames, preset)
    t_scene = compute_t_scene(t_burst)

    # 场景：按大间隔切分
    scenes: list[list[Frame]] = []
    current: list[Frame] = []
    for f in frames:
        if current and f.ts - current[-1].ts > t_scene:
            scenes.append(current)
            current = []
        current.append(f)
    if current:
        scenes.append(current)
    scenes = [part for scene in scenes for part in _split_scene_by_content(scene, t_burst)]

    # 延时：仅在不跨场景的连续段内识别
    groups: list[GroupDraft] = []
    delay_photo_ids: set[int] = set()
    for scene in scenes:
        for start, end in _delay_runs(scene):
            run = scene[start:end]
            gaps = [b.ts - a.ts for a, b in zip(run, run[1:])]
            groups.append(GroupDraft(
                "delay", run, 0.8,
                f"延时序列：{len(run)} 帧，平均间隔 {statistics.mean(gaps):.1f}s",
            ))
            delay_photo_ids.update(f.photo_id for f in run)

    # 连拍：在剩余帧中按 T_burst 聚合；延时帧打断连续性
    for scene in scenes:
        run: list[Frame] = []

        def flush() -> None:
            nonlocal run
            if len(run) >= 2:
                draft = _classify_burst(run, group_rules)
                if draft:
                    groups.append(draft)
            run = []

        prev: Frame | None = None
        for f in scene:
            if f.photo_id in delay_photo_ids:
                flush()
                prev = None
                continue
            if prev is None or f.ts - prev.ts > t_burst:
                flush()
            run.append(f)
            prev = f
        flush()

    grouped = {f.photo_id for g in groups for f in g.frames}
    ungrouped = [f.photo_id for f in frames if f.photo_id not in grouped]
    groups.sort(key=lambda g: g.start)
    return {
        "scenes": scenes,
        "groups": groups,
        "ungrouped": ungrouped,
        "t_burst": t_burst,
        "t_scene": t_scene,
    }


def regroup(conn, project_id: int, preset: str | None = None,
            group_rules: dict | None = None) -> dict:
    """清空自动分组并按当前参数重建；手动组与已保护组及其成员被保留并排除。"""
    kept_rows = conn.execute(
        "SELECT id FROM groups WHERE project_id = ? AND (auto_generated = 0 OR protected = 1)",
        (project_id,),
    ).fetchall()
    kept_ids = {r["id"] for r in kept_rows}
    if kept_ids:
        placeholders = ",".join("?" * len(kept_ids))
        children = conn.execute(
            f"SELECT id FROM groups WHERE project_id = ? AND parent_scene_id IN ({placeholders})",
            (project_id, *kept_ids),
        ).fetchall()
        kept_ids |= {r["id"] for r in children}

    if kept_ids:
        placeholders = ",".join("?" * len(kept_ids))
        manual_rows = conn.execute(
            f"SELECT DISTINCT photo_id FROM group_members WHERE group_id IN ({placeholders})",
            tuple(kept_ids),
        ).fetchall()
    else:
        manual_rows = []
    manual_ids = {r["photo_id"] for r in manual_rows}

    if kept_ids:
        placeholders = ",".join("?" * len(kept_ids))
        conn.execute(
            f"DELETE FROM groups WHERE project_id = ? AND auto_generated = 1"
            f" AND id NOT IN ({placeholders})",
            (project_id, *kept_ids),
        )
    else:
        conn.execute(
            "DELETE FROM groups WHERE project_id = ? AND auto_generated = 1", (project_id,)
        )

    if group_rules is None:
        group_rules = load_group_rules(conn, project_id)
    else:
        normalized_rules = {key: bool(group_rules.get(key, default))
                           for key, default in GROUP_RULES_DEFAULT.items()}
        db.set_setting(conn, GROUP_RULES_SETTING, json.dumps(normalized_rules, ensure_ascii=False))
        group_rules = normalized_rules
    frames = [f for f in load_frames(conn, project_id) if f.photo_id not in manual_ids]
    by_camera: dict[str, list[Frame]] = {}
    for f in frames:
        by_camera.setdefault(f.camera, []).append(f)

    inserted = 0
    ungrouped: list[int] = []
    summary = {"burst": 0, "delay": 0, "hdr": 0, "pano": 0, "focus_stack": 0, "scene": 0}
    for camera, cam_frames in sorted(by_camera.items()):
        result = segment(cam_frames, preset, group_rules)
        ungrouped.extend(result["ungrouped"])
        scene_ids = {}
        for idx, scene_frames in enumerate(result["scenes"], start=1):
            cur = conn.execute(
                "INSERT INTO groups(project_id, type, start_ts, end_ts, auto_generated,"
                " confidence, protected, name) VALUES (?, 'scene', ?, ?, 1, 0.8, 0, ?)",
                (project_id, scene_frames[0].ts, scene_frames[-1].ts, f"场景 {idx}"),
            )
            scene_id = cur.lastrowid
            scene_ids.update({frame.photo_id: scene_id for frame in scene_frames})
            for pos, f in enumerate(scene_frames):
                conn.execute(
                    "INSERT OR IGNORE INTO group_members(group_id, photo_id, position) VALUES (?,?,?)",
                    (scene_id, f.photo_id, pos),
                )
            summary["scene"] += 1
            inserted += 1

        for draft in result["groups"]:
            parent_scene_id = scene_ids.get(draft.frames[0].photo_id)
            cur = conn.execute(
                "INSERT INTO groups(project_id, type, parent_scene_id, start_ts, end_ts,"
                " auto_generated, confidence, protected, name)"
                " VALUES (?,?,?,?,?,1,?,0,?)",
                (project_id, draft.type, parent_scene_id,
                 draft.start, draft.end, draft.confidence, draft.note),
            )
            gid = cur.lastrowid
            for pos, f in enumerate(draft.frames):
                conn.execute(
                    "INSERT OR IGNORE INTO group_members(group_id, photo_id, position) VALUES (?,?,?)",
                    (gid, f.photo_id, pos),
                )
            summary[draft.type] = summary.get(draft.type, 0) + 1
            inserted += 1

    conn.commit()
    return {
        "groups": inserted,
        "ungrouped": len(ungrouped),
        "by_type": summary,
        "t_burst": compute_t_burst(frames, preset),
        "t_scene": compute_t_scene(compute_t_burst(frames, preset)),
    }


def _group_transaction(func):
    @wraps(func)
    def wrapped(conn, *args, **kwargs):
        outer = conn.in_transaction
        try:
            if not outer:
                conn.execute("BEGIN IMMEDIATE")
            conn.execute("SAVEPOINT manual_group_operation")
            result = func(conn, *args, **kwargs)
            conn.execute("RELEASE SAVEPOINT manual_group_operation")
            if not outer:
                conn.commit()
            return result
        except Exception as exc:
            if conn.in_transaction:
                if outer:
                    conn.execute("ROLLBACK TO SAVEPOINT manual_group_operation")
                    conn.execute("RELEASE SAVEPOINT manual_group_operation")
                else:
                    conn.rollback()
            if func.__name__ in ('undo_manual_group_op', 'redo_manual_group_op'):
                return {'ok': False, 'reason': f'手动分组操作失败：{exc}',
                        'payload': {'restored_ids': []}}
            raise
    return wrapped


@_group_transaction
def merge_groups(conn, project_id: int, group_ids: list[int], name: str | None = None) -> int:
    group_ids = list(dict.fromkeys(group_ids))
    if len(group_ids) < 2:
        raise ValueError("至少选择两个分组")
    valid = conn.execute(
        f"SELECT id FROM groups WHERE project_id=? AND type != 'scene'"
        f" AND id IN ({','.join('?' * len(group_ids))})", [project_id, *group_ids],
    ).fetchall()
    if len(valid) != len(group_ids):
        raise ValueError("分组不存在或不属于当前项目")
    snapshots = []
    for group_id in group_ids:
        group = conn.execute(
            "SELECT id, project_id, type, parent_scene_id, start_ts, end_ts, auto_generated,"
            " confidence, protected, user_confirmed, name FROM groups WHERE id=?", (group_id,),
        ).fetchone()
        members = conn.execute(
            "SELECT photo_id, position FROM group_members WHERE group_id=? ORDER BY position",
            (group_id,),
        ).fetchall()
        snapshots.append({"group": dict(group), "members": [dict(r) for r in members]})
    rows = conn.execute(
        f"SELECT photo_id FROM group_members WHERE group_id IN ({','.join('?' * len(group_ids))})"
        " ORDER BY position",
        group_ids,
    ).fetchall()
    photo_ids = list(dict.fromkeys(r['photo_id'] for r in rows))
    if not photo_ids:
        raise ValueError("待合并分组为空")
    ts_rows = conn.execute(
        f"SELECT id, timestamp FROM photos WHERE id IN ({','.join('?' * len(photo_ids))})",
        photo_ids,
    ).fetchall()
    ts_map = {r["id"]: r["timestamp"] or 0 for r in ts_rows}
    photo_ids.sort(key=lambda pid: ts_map.get(pid, 0))

    conn.execute(
        f"DELETE FROM groups WHERE id IN ({','.join('?' * len(group_ids))})", group_ids
    )
    cur = conn.execute(
        "INSERT INTO groups(project_id, type, start_ts, end_ts, auto_generated, confidence,"
        " protected, name) VALUES (?, 'manual', ?, ?, 0, 1.0, 1, ?)",
        (project_id, ts_map[photo_ids[0]], ts_map[photo_ids[-1]], name or "手动分组"),
    )
    gid = cur.lastrowid
    for pos, pid in enumerate(photo_ids):
        conn.execute(
            "INSERT OR IGNORE INTO group_members(group_id, photo_id, position) VALUES (?,?,?)",
            (gid, pid, pos),
        )
    conn.execute(
        "DELETE FROM manual_group_ops WHERE project_id=? AND op_type IN ('undo_split','undo_merge')",
        (project_id,),
    )
    merged_group = conn.execute(
        "SELECT id, project_id, type, parent_scene_id, start_ts, end_ts, auto_generated,"
        " confidence, protected, user_confirmed, name FROM groups WHERE id=?", (gid,),
    ).fetchone()
    merged_members = conn.execute(
        "SELECT photo_id, position FROM group_members WHERE group_id=? ORDER BY position", (gid,),
    ).fetchall()
    conn.execute(
        "INSERT INTO manual_group_ops(project_id, op_type, payload_json) VALUES (?, 'merge', ?)",
        (project_id, json.dumps({"group_ids": group_ids, "snapshots": snapshots,
                                  "new_group": gid,
                                  "merged_snapshot": {"group": dict(merged_group),
                                                      "members": [dict(r) for r in merged_members]}},
                                ensure_ascii=False)),
    )
    return gid


@_group_transaction
def split_group(conn, project_id: int, group_id: int, at: int) -> tuple[int, int]:
    group = conn.execute(
        "SELECT * FROM groups WHERE id=? AND project_id=? AND type != 'scene'",
        (group_id, project_id),
    ).fetchone()
    if not group:
        raise ValueError("分组不存在或不属于当前项目")
    rows = conn.execute(
        "SELECT photo_id, position FROM group_members WHERE group_id = ? ORDER BY position", (group_id,)
    ).fetchall()
    photo_ids = [r["photo_id"] for r in rows]
    original_snapshot = {"group": dict(group), "members": [dict(r) for r in rows]}
    if not (0 < at < len(photo_ids)):
        raise ValueError(f"拆分位置需在 1..{len(photo_ids) - 1} 之间")

    conn.execute("DELETE FROM group_members WHERE group_id = ?", (group_id,))
    conn.execute("DELETE FROM groups WHERE id = ?", (group_id,))

    ids = []
    for suffix, part in zip(('A', 'B'), (photo_ids[:at], photo_ids[at:])):
        ts = conn.execute(
            f"SELECT MIN(timestamp), MAX(timestamp) FROM photos WHERE id IN ({','.join('?' * len(part))})",
            part,
        ).fetchone()
        cur = conn.execute(
            "INSERT INTO groups(project_id, type, parent_scene_id, start_ts, end_ts,"
            " auto_generated, confidence, protected, name)"
            " VALUES (?, 'manual', ?, ?, ?, 0, 1.0, 1, ?)",
            (project_id, group["parent_scene_id"], ts[0], ts[1],
             f"{group['name'] or '分组'} {suffix}"),
        )
        gid = cur.lastrowid
        for pos, pid in enumerate(part):
            conn.execute(
                "INSERT OR IGNORE INTO group_members(group_id, photo_id, position) VALUES (?,?,?)",
                (gid, pid, pos),
            )
        ids.append(gid)
    conn.execute("DELETE FROM manual_group_ops WHERE project_id=?"
                 " AND op_type IN ('undo_split','undo_merge')", (project_id,))
    split_snapshots = []
    for new_id in ids:
        new_group = conn.execute(
            "SELECT id, project_id, type, parent_scene_id, start_ts, end_ts, auto_generated,"
            " confidence, protected, user_confirmed, name FROM groups WHERE id=?", (new_id,),
        ).fetchone()
        new_members = conn.execute(
            "SELECT photo_id, position FROM group_members WHERE group_id=? ORDER BY position",
            (new_id,),
        ).fetchall()
        split_snapshots.append({"group": dict(new_group), "members": [dict(r) for r in new_members]})
    conn.execute(
        "INSERT INTO manual_group_ops(project_id, op_type, payload_json) VALUES (?, 'split', ?)",
        (project_id, json.dumps({"old_group": group_id, "original_snapshot": original_snapshot,
                                  "new_groups": ids, "new_snapshots": split_snapshots},
                                ensure_ascii=False)),
    )
    return ids[0], ids[1]


def _restore_group_snapshot(conn, snapshot: dict) -> None:
    group = snapshot['group']
    columns = ('id', 'project_id', 'type', 'parent_scene_id', 'start_ts', 'end_ts',
               'auto_generated', 'confidence', 'protected', 'user_confirmed', 'name')
    conn.execute(
        f"INSERT INTO groups({','.join(columns)}) VALUES ({','.join('?' for _ in columns)})",
        tuple(group.get(key) for key in columns),
    )
    conn.executemany(
        "INSERT INTO group_members(group_id, photo_id, position) VALUES (?,?,?)",
        [(group['id'], item['photo_id'], item['position']) for item in snapshot['members']],
    )


def _apply_manual_group_op(conn, project_id: int, redo: bool) -> dict:
    types = ('undo_split', 'undo_merge') if redo else ('split', 'merge')
    order = 'ASC' if redo else 'DESC'
    row = conn.execute(
        f"SELECT id, op_type, payload_json FROM manual_group_ops WHERE project_id=?"
        f" AND op_type IN (?,?) ORDER BY id {order} LIMIT 1", (project_id, *types),
    ).fetchone()
    action = '重做' if redo else '撤销'
    if not row:
        return {'ok': False, 'reason': f'没有可{action}的手动分组操作',
                'payload': {'restored_ids': []}}

    try:
        payload = json.loads(row['payload_json'])
        is_split = row['op_type'].endswith('split')
        if is_split:
            before, after = [payload['original_snapshot']], payload['new_snapshots']
            if len(after) != 2 or payload['old_group'] != before[0]['group']['id'] or (
                    payload['new_groups'] != [s['group']['id'] for s in after]):
                raise ValueError
        else:
            before, after = payload['snapshots'], [payload['merged_snapshot']]
            if len(before) < 2 or payload['group_ids'] != [s['group']['id'] for s in before] or (
                    payload['new_group'] != after[0]['group']['id']):
                raise ValueError
        columns = {r['name'] for r in conn.execute('PRAGMA table_info(groups)')}
        for snapshot in before + after:
            group, members = snapshot['group'], snapshot['members']
            if set(group) == columns - {'user_confirmed'}:
                group['user_confirmed'] = 0
            if (set(group) != columns or group['project_id'] != project_id
                    or not isinstance(members, list)
                    or any(set(m) != {'photo_id', 'position'} for m in members)):
                raise ValueError
        before_ids = [s['group']['id'] for s in before]
        after_ids = [s['group']['id'] for s in after]
        if (len(set(before_ids)) != len(before_ids) or len(set(after_ids)) != len(after_ids)
                or set(before_ids) & set(after_ids)):
            raise ValueError
    except (TypeError, KeyError, ValueError, json.JSONDecodeError):
        return {'ok': False, 'reason': '手动分组历史快照缺失或无效，无法安全操作',
                'payload': {'restored_ids': []}}

    source, target = (before, after) if redo else (after, before)
    for snapshot in source:
        group = conn.execute('SELECT * FROM groups WHERE id=?', (snapshot['group']['id'],)).fetchone()
        members = conn.execute(
            'SELECT photo_id, position FROM group_members WHERE group_id=? ORDER BY position, photo_id',
            (snapshot['group']['id'],),
        ).fetchall()
        expected = sorted(snapshot['members'], key=lambda m: (m['position'], m['photo_id']))
        if not group or dict(group) != snapshot['group'] or [dict(m) for m in members] != expected:
            raise ValueError('源分组已变化，无法安全操作')
    for snapshot in source:
        if conn.execute('SELECT 1 FROM groups WHERE parent_scene_id=? LIMIT 1',
                        (snapshot['group']['id'],)).fetchone():
            raise ValueError('源分组存在关联子组，无法安全操作')
    for snapshot in source + target:
        group = snapshot['group']
        parent = group['parent_scene_id']
        if parent is not None and not conn.execute(
                "SELECT 1 FROM groups WHERE id=? AND project_id=? AND type='scene'",
                (parent, project_id)).fetchone():
            raise ValueError('父场景不存在')
        for member in snapshot['members']:
            if not conn.execute('SELECT 1 FROM photos WHERE id=? AND project_id=?',
                                (member['photo_id'], project_id)).fetchone():
                raise ValueError('分组照片不存在')
    for snapshot in target:
        group = snapshot['group']
        if conn.execute('SELECT 1 FROM groups WHERE id=?', (group['id'],)).fetchone():
            raise ValueError('目标分组 ID 已被占用')

    for snapshot in source:
        conn.execute('DELETE FROM group_members WHERE group_id=?', (snapshot['group']['id'],))
        conn.execute('DELETE FROM groups WHERE id=?', (snapshot['group']['id'],))
    for snapshot in target:
        _restore_group_snapshot(conn, snapshot)
    op_type = row['op_type'][5:] if redo else 'undo_' + row['op_type']
    conn.execute('UPDATE manual_group_ops SET op_type=? WHERE id=?', (op_type, row['id']))
    return {'ok': True, 'reason': '', 'op_type': op_type if redo else row['op_type'],
            'payload': {'restored_ids': [s['group']['id'] for s in target]}}


@_group_transaction
def undo_manual_group_op(conn, project_id: int) -> dict:
    return _apply_manual_group_op(conn, project_id, False)


@_group_transaction
def redo_manual_group_op(conn, project_id: int) -> dict:
    return _apply_manual_group_op(conn, project_id, True)


def set_group_protected(conn, project_id: int, group_id: int,
                        protected: bool = True) -> bool:
    """确认/取消组保护；保护组在重分组时保留，不被自动算法覆盖。"""
    cur = conn.execute(
        "UPDATE groups SET protected = ? WHERE id = ? AND project_id = ?",
        (1 if protected else 0, group_id, project_id),
    )
    conn.commit()
    return cur.rowcount > 0


COMPOSITE_TYPES = ('hdr', 'pano', 'focus_stack')


@_group_transaction
def confirm_group(conn, project_id: int, group_id: int) -> bool:
    """用户显式确认组照判断；仅组照候选可用，确认同时整组保护。"""
    row = conn.execute(
        "SELECT type FROM groups WHERE id = ? AND project_id = ?",
        (group_id, project_id),
    ).fetchone()
    if row is None or row['type'] not in COMPOSITE_TYPES:
        raise ValueError("只能确认当前项目中的组照候选分组")
    cur = conn.execute(
        "UPDATE groups SET user_confirmed = 1, protected = 1"
        " WHERE id = ? AND project_id = ?",
        (group_id, project_id),
    )
    return cur.rowcount > 0


def rename_group(conn, project_id: int, group_id: int, name: str | None) -> bool:
    """设置场景/分组名称；空字符串表示清除自定义名称。"""
    cleaned = (name or "").strip() or None
    cur = conn.execute(
        "UPDATE groups SET name = ? WHERE id = ? AND project_id = ?",
        (cleaned, group_id, project_id),
    )
    conn.commit()
    return cur.rowcount > 0


def list_ungrouped(conn, project_id: int) -> list[int]:
    rows = conn.execute(
        "SELECT id FROM photos WHERE project_id = ? AND id NOT IN"
        " (SELECT photo_id FROM group_members m JOIN groups g ON g.id = m.group_id"
        "  WHERE g.project_id = ? AND g.type != 'scene') ORDER BY timestamp, id",
        (project_id, project_id),
    ).fetchall()
    return [r["id"] for r in rows]


def timeline(conn, project_id: int) -> list[dict]:
    rows = conn.execute(
        """
        SELECT g.id, g.type, g.name, g.start_ts, g.end_ts, g.confidence, g.protected,
               (SELECT COUNT(*) FROM group_members m WHERE m.group_id = g.id) AS frames
        FROM groups g WHERE g.project_id = ? AND g.type != 'scene'
        ORDER BY g.start_ts
        """,
        (project_id,),
    ).fetchall()
    return [dict(r) for r in rows]
