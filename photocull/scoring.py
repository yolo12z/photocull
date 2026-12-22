"""检测与评分：清晰度、闭眼、查重、曝光、对焦回退，组内相对比较与融合。"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import numpy as np
from PIL import Image

from . import db
from .config import (
    AESTHETIC_COLOR_SCALE, AESTHETIC_STD_SCALE, COMPOSITION_TILT_WARN_DEG,
    DUPLICATE_HAMMING_MAX, EXPOSURE_CLIP_RATIO, MOTION_BLUR_RATIO_THRESHOLD,
    PREVIEW_MAX_EDGE, SCORE_DIMS_DEFAULT, SCORE_WEIGHTS,
)
from .preview import ensure_preview

MODEL_VERSION = "mvp-1"


# ---------------- 闭眼检测（可插拔，模型缺失时显式降级） ----------------

class BlinkDetector:
    name = "base"

    def available(self) -> bool:
        return False

    def detect(self, rgb: np.ndarray) -> tuple[str, float, str]:
        return "unavailable", 0.0, "闭眼检测模型不可用（降级，不阻塞选片）"


class MediaPipeBlinkDetector(BlinkDetector):
    name = "mediapipe-facemesh"

    def __init__(self) -> None:
        try:
            import mediapipe as mp  # noqa: F401
            self._mp = mp
            self._mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True, max_num_faces=3, refine_landmarks=False
            )
            self._ok = True
        except Exception:
            self._ok = False

    def available(self) -> bool:
        return self._ok

    @staticmethod
    def _ear(landmarks, idx) -> float:
        pts = [np.array([landmarks[i].x, landmarks[i].y]) for i in idx]
        vertical = np.linalg.norm(pts[1] - pts[5]) + np.linalg.norm(pts[2] - pts[4])
        horizontal = np.linalg.norm(pts[0] - pts[3])
        return float(vertical / (2 * horizontal)) if horizontal else 0.0

    def detect(self, rgb: np.ndarray) -> tuple[str, float, str]:
        if not self._ok:
            return "unavailable", 0.0, "闭眼检测模型不可用（降级）"
        result = self._mesh.process(rgb)
        if not result.multi_face_landmarks:
            return "no_face", 0.6, "未检测到人脸"
        ears = []
        for face in result.multi_face_landmarks:
            lm = face.landmark
            ears.append(self._ear(lm, [33, 160, 158, 133, 153, 144]))
            ears.append(self._ear(lm, [362, 385, 387, 263, 373, 380]))
        avg = float(statistics.mean(ears))
        if avg < 0.18:
            return "closed", 0.7, f"检测到闭眼（EAR={avg:.2f}，中置信）"
        return "open", 0.8, f"眼睛睁开（EAR={avg:.2f}，高置信）"


_DETECTOR: BlinkDetector | None = None


def get_blink_detector() -> BlinkDetector:
    global _DETECTOR
    if _DETECTOR is None:
        candidate = MediaPipeBlinkDetector()
        _DETECTOR = candidate if candidate.available() else BlinkDetector()
    return _DETECTOR


# ---------------- 图像指标 ----------------

def _load_gray(path: Path) -> np.ndarray | None:
    try:
        with Image.open(path) as im:
            return np.asarray(im.convert("L"), dtype=np.uint8)
    except Exception:
        return None


def clarity_score(gray: np.ndarray) -> float:
    import cv2

    h, w = gray.shape
    ch, cw = int(h * 0.1), int(w * 0.1)
    crop = gray[ch:h - ch or h, cw:w - cw or w]
    return float(cv2.Laplacian(crop, cv2.CV_64F).var())


def dhash(gray: np.ndarray) -> int:
    image = Image.fromarray(gray).resize((9, 8), Image.LANCZOS)
    arr = np.asarray(image, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for bit in diff.flatten():
        bits = (bits << 1) | int(bit)
    return bits


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def exposure_state(gray: np.ndarray) -> tuple[str, str, float]:
    total = gray.size
    high = float(np.count_nonzero(gray >= 250)) / total
    low = float(np.count_nonzero(gray <= 5)) / total
    if high >= EXPOSURE_CLIP_RATIO and low >= EXPOSURE_CLIP_RATIO:
        state = "both"
        reason = f"高光溢出（{high:.1%} 像素贴边）且阴影死黑（{low:.1%}）"
    elif high >= EXPOSURE_CLIP_RATIO:
        state = "highlight_clip"
        reason = f"高光溢出，右侧 {high:.1%} 像素贴边"
    elif low >= EXPOSURE_CLIP_RATIO:
        state = "shadow_clip"
        reason = f"阴影死黑，左侧 {low:.1%} 像素贴边"
    else:
        state = "ok"
        reason = f"曝光正常（高光 {high:.1%} / 阴影 {low:.1%}）"
    return state, reason, max(high, low)


def motion_blur_state(gray: np.ndarray) -> tuple[str, str, float, float]:
    """方向梯度各向异性启发式：某一轴能量显著偏高时提示疑似拖影。"""
    import cv2

    h, w = gray.shape
    ch, cw = int(h * 0.1), int(w * 0.1)
    crop = gray[ch:h - ch or h, cw:w - cw or w]
    gx = cv2.Sobel(crop, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(crop, cv2.CV_64F, 0, 1, ksize=3)
    vx = float(np.mean(gx * gx))
    vy = float(np.mean(gy * gy))
    ratio = (max(vx, vy) + 1e-9) / (min(vx, vy) + 1e-9)
    if ratio >= MOTION_BLUR_RATIO_THRESHOLD:
        # 纵向梯度占优说明横向被抹平，反之亦然
        direction = "水平" if vy > vx else "垂直"
        confidence = min(0.8, 0.55 + ratio / 40.0)
        return ("suspected", f"方向梯度能量差 {ratio:.1f}×，疑似{direction}方向拖影",
                confidence, ratio)
    return ("ok", f"方向梯度较均衡（差异 {ratio:.1f}×），未见明显拖影", 0.6, ratio)


def composition_hint(gray: np.ndarray) -> tuple[dict, str, float]:
    """三分法/地平线启发式，只给可解释提示，不打美感分。"""
    import cv2

    h, w = gray.shape
    edges = cv2.Canny(gray, 60, 160)
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180, threshold=max(25, w // 12),
        minLineLength=max(30, w // 4), maxLineGap=8,
    )
    angles: list[float] = []
    if lines is not None:
        for line in lines:
            coords = np.asarray(line).reshape(-1)
            if coords.size < 4:
                continue
            x1, y1, x2, y2 = (float(v) for v in coords[:4])
            angle = float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
            if abs(angle) <= 20:
                angles.append(angle)
    tilt = float(np.median(angles)) if angles else 0.0

    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    energy = gx * gx + gy * gy
    total = float(energy.sum())
    if total > 1e-9:
        xs = np.arange(w, dtype=np.float64)
        ys = np.arange(h, dtype=np.float64)
        cx = float((xs * energy.sum(axis=0)).sum() / total) / max(1, w - 1)
        cy = float((ys * energy.sum(axis=1)).sum() / total) / max(1, h - 1)
    else:
        cx = cy = 0.5

    thirds = [(1 / 3, 1 / 3), (2 / 3, 1 / 3), (1 / 3, 2 / 3), (2 / 3, 2 / 3)]
    nearest = min(float(np.hypot(cx - tx, cy - ty)) for tx, ty in thirds)
    center_dist = float(np.hypot(cx - 0.5, cy - 0.5))
    if nearest <= 0.12:
        hint = "主体能量接近三分法交点"
    elif center_dist <= 0.10:
        hint = "主体居中，构图较稳"
    else:
        hint = "主体偏离三分法交点，可考虑裁切调整"
    if abs(tilt) >= COMPOSITION_TILT_WARN_DEG:
        hint += f"；地平线倾斜 {tilt:.1f}°"
    data = {"tilt_deg": round(tilt, 2), "thirds_offset": round(nearest, 3), "hint": hint}
    return data, hint, 0.55


def score_dims(conn) -> dict[str, bool]:
    """读取评分维度开关（settings.score_dims），缺失时使用默认全开。"""
    dims = dict(SCORE_DIMS_DEFAULT)
    try:
        row = conn.execute(
            "SELECT value FROM settings WHERE key = 'score_dims'"
        ).fetchone()
    except Exception:  # noqa: BLE001
        row = None
    if row and row["value"]:
        try:
            loaded = json.loads(row["value"])
        except json.JSONDecodeError:
            loaded = None
        if isinstance(loaded, dict):
            for key, value in loaded.items():
                if key in dims:
                    dims[key] = bool(value)
    return dims


def score_weights(conn) -> dict[str, float]:
    """读取评分权重（settings.score_weights），缺失项使用默认权重。"""
    weights = dict(SCORE_WEIGHTS)
    try:
        row = conn.execute(
            "SELECT value FROM settings WHERE key = 'score_weights'"
        ).fetchone()
    except Exception:  # noqa: BLE001
        row = None
    if row and row["value"]:
        try:
            loaded = json.loads(row["value"])
        except json.JSONDecodeError:
            loaded = None
        if isinstance(loaded, dict):
            for key, value in loaded.items():
                if key in weights:
                    try:
                        weights[key] = float(value)
                    except (TypeError, ValueError):
                        continue
    return weights


def aesthetic_hint(gray: np.ndarray, rgb: np.ndarray | None = None,
                   composition: dict | None = None) -> tuple[float, str, float]:
    """实验性美感启发式：曝光居中/对比/色彩/清晰/三分法，仅提示不打分。"""
    mean = float(gray.mean()) / 255.0
    exposure_term = max(0.0, 1.0 - abs(mean - 0.5) / 0.5)
    contrast_term = min(1.0, float(gray.std()) / AESTHETIC_STD_SCALE)
    if rgb is not None and rgb.size:
        channel_std = rgb.reshape(-1, rgb.shape[-1]).astype(np.float32).std(axis=1)
        color_term = min(1.0, float(channel_std.mean()) / AESTHETIC_COLOR_SCALE)
    else:
        color_term = 0.5
    sharp_term = min(1.0, float(np.log1p(clarity_score(gray))) / np.log1p(500.0))
    comp = composition or {}
    thirds_term = 1.0 if comp.get("thirds_offset", 1.0) <= 0.12 else (
        0.5 if not comp else 0.0)
    value = (0.30 * exposure_term + 0.25 * contrast_term + 0.20 * color_term
             + 0.15 * sharp_term + 0.10 * thirds_term)
    value = round(min(1.0, max(0.0, value)), 3)
    reason = (
        f"美感启发式（实验）：曝光居中 {exposure_term:.0%}、对比 {contrast_term:.0%}、"
        f"色彩 {color_term:.0%}、清晰 {sharp_term:.0%}、三分法 {thirds_term:.0%}"
    )
    return value, reason, 0.4


def _row_features(row: dict) -> dict[str, float]:
    """把一条评分/决策记录转换为“越大越好”的维度特征，供个性化权重学习。"""
    reasons = row.get("reasons") or {}
    clarity = float(reasons.get("clarity", {}).get("z", 0.0) or 0.0)
    eye = row.get("eye_state")
    composition = row.get("composition") or {}
    aesthetic = reasons.get("aesthetic", {}).get("value")
    return {
        "clarity": max(-3.0, min(3.0, clarity)),
        "eye": {"open": 1.0, "closed": 0.0}.get(eye, 0.5),
        "duplicate": 0.0 if row.get("duplicate_of") else 1.0,
        "exposure": 0.0 if row.get("exposure_state") in
        ("highlight_clip", "shadow_clip", "both") else 1.0,
        "motion_blur": 0.0 if row.get("motion_blur_state") == "suspected" else 1.0,
        "composition": 1.0 if composition.get("thirds_offset", 1.0) <= 0.12 else 0.0,
        "aesthetic": float(aesthetic) if aesthetic is not None else 0.5,
    }


def _learn_weights(rows: list[dict], base_weights: dict[str, float]) -> dict:
    keep = [r for r in rows if r.get("state") == "keep"]
    reject = [r for r in rows if r.get("state") == "reject"]
    result = {
        "ok": False,
        "reason": "",
        "base": dict(base_weights),
        "weights": dict(base_weights),
        "changes": {},
        "deltas": {},
        "samples": {"keep": len(keep), "reject": len(reject)},
        "confidence": 0.0,
    }
    if len(keep) < 5 or len(reject) < 5:
        result["reason"] = (
            f"样本不足：至少各需 5 张保留与淘汰（当前保留 {len(keep)}、淘汰 {len(reject)}）"
        )
        return result

    keep_features = [_row_features(r) for r in keep]
    reject_features = [_row_features(r) for r in reject]
    changes: dict[str, float] = {}
    deltas: dict[str, float] = {}
    for dim, base in base_weights.items():
        k_mean = statistics.mean(f[dim] for f in keep_features)
        r_mean = statistics.mean(f[dim] for f in reject_features)
        diff = k_mean - r_mean
        deltas[dim] = round(diff, 3)
        if abs(diff) < 0.05:
            continue
        changes[dim] = round(max(0.0, min(2.0, base * (1.0 + 0.6 * diff))), 3)

    weights = {**base_weights, **changes}
    total = len(keep) + len(reject)
    result.update(
        ok=True,
        weights=weights,
        changes=changes,
        deltas=deltas,
        confidence=round(min(0.9, total / 60.0), 2),
        reason=(
            "你的保留/淘汰样本与当前权重基本一致，建议保持不变。"
            if not changes else
            "根据你的决策差异生成建议权重；应用后需重新评分生效。"
        ),
    )
    return result


def suggest_weights(conn, project_id: int) -> dict:
    """P2：从项目内 keep/reject 决策学习轻量个性化权重建议（不自动应用）。"""
    rows = conn.execute(
        "SELECT d.state, s.eye_state, s.duplicate_of, s.exposure_state,"
        " s.motion_blur_state, s.composition_json, s.reason_json"
        " FROM decisions d JOIN photos p ON p.id = d.photo_id"
        " LEFT JOIN ai_scores s ON s.photo_id = d.photo_id"
        " WHERE p.project_id = ? AND d.state IN ('keep', 'reject')",
        (project_id,),
    ).fetchall()
    parsed = []
    for r in rows:
        try:
            composition = json.loads(r["composition_json"] or "{}")
        except (TypeError, json.JSONDecodeError):
            composition = {}
        try:
            reasons = json.loads(r["reason_json"] or "{}")
        except (TypeError, json.JSONDecodeError):
            reasons = {}
        parsed.append({
            "state": r["state"],
            "eye_state": r["eye_state"],
            "duplicate_of": r["duplicate_of"],
            "exposure_state": r["exposure_state"],
            "motion_blur_state": r["motion_blur_state"],
            "composition": composition,
            "reasons": reasons,
        })
    return _learn_weights(parsed, score_weights(conn))


def _af_state(exif_json: str | None) -> tuple[str, str, float]:
    try:
        data = json.loads(exif_json or "{}")
    except json.JSONDecodeError:
        data = {}
    point = data.get("af_point")
    active = data.get("af_points_in_focus")
    label = active or point
    if label not in (None, "", "Unknown", "unknown", "Not set"):
        reason = f"相机对焦信息：选择点 {point or '未知'}，合焦点 {active or '未知'}"
        return "available", reason, 0.5
    return "unavailable", "对焦信息不可用，按清晰度估计", 0.6


# ---------------- 组内相对评分 ----------------

def _group_map(conn, project_id: int) -> dict[int, int]:
    rows = conn.execute(
        """
        SELECT m.photo_id, m.group_id FROM group_members m
        JOIN groups g ON g.id = m.group_id
        WHERE g.project_id = ? AND g.type != 'scene'
        ORDER BY m.group_id
        """,
        (project_id,),
    ).fetchall()
    mapping: dict[int, int] = {}
    for r in rows:
        mapping.setdefault(r["photo_id"], r["group_id"])
    return mapping


def score_project(conn, project_id: int, cache_root: str | Path, force: bool = False,
                  progress=None) -> dict:
    detector = get_blink_detector()
    dims = score_dims(conn)
    photos = conn.execute(
        "SELECT id, path, camera_model, exif_json FROM photos WHERE project_id = ?"
        " ORDER BY timestamp",
        (project_id,),
    ).fetchall()

    rows: dict[int, dict] = {}
    total = len(photos)
    for i, p in enumerate(photos, start=1):
        if not force:
            existing = conn.execute(
                "SELECT 1 FROM ai_scores WHERE photo_id = ?", (p["id"],)
            ).fetchone()
            if existing:
                continue
        preview, err = ensure_preview(p["path"], Path(cache_root), PREVIEW_MAX_EDGE)
        conn.execute(
            "UPDATE photos SET preview_cache_path = ? WHERE id = ?",
            (str(preview) if preview else None, p["id"]),
        )
        af_state, af_reason, af_conf = _af_state(p["exif_json"])
        item = {
            "photo_id": p["id"],
            "preview": preview,
            "clarity": None,
            "eye_state": "unavailable",
            "duplicate_of": None,
            "af_state": af_state,
            "exposure_state": None,
            "motion_blur_state": None,
            "composition": None,
            "dhash": None,
            "reasons": {
                "af": {"reason": af_reason, "confidence": af_conf},
            },
        }
        if preview is None:
            item["reasons"]["preview"] = {"reason": err or "预览不可用", "confidence": 0.5}
            item["eye_state"] = "unavailable"
        else:
            gray = _load_gray(preview)
            if gray is None:
                item["reasons"]["preview"] = {"reason": "预览解码失败", "confidence": 0.5}
            else:
                item["clarity"] = clarity_score(gray)
                item["dhash"] = dhash(gray)
                exp_state, exp_reason, exp_ratio = exposure_state(gray)
                item["exposure_state"] = exp_state
                item["reasons"]["exposure"] = {
                    "reason": exp_reason, "ratio": round(exp_ratio, 4), "confidence": 0.8,
                }
                if dims.get("motion_blur", True):
                    motion_state, motion_reason, motion_conf, motion_ratio = motion_blur_state(gray)
                    item["motion_blur_state"] = motion_state
                    item["reasons"]["motion_blur"] = {
                        "state": motion_state, "reason": motion_reason,
                        "ratio": round(motion_ratio, 2), "confidence": motion_conf,
                    }
                if dims.get("composition", True):
                    comp, comp_reason, comp_conf = composition_hint(gray)
                    item["composition"] = comp
                    item["reasons"]["composition"] = {
                        "reason": comp_reason, "confidence": comp_conf, **comp,
                    }
                with Image.open(preview) as im:
                    rgb = np.asarray(im.convert("RGB"))
                if dims.get("aesthetic", False):
                    aesthetic, aesthetic_reason, aesthetic_conf = aesthetic_hint(
                        gray, rgb, item.get("composition"))
                    item["aesthetic"] = aesthetic
                    item["reasons"]["aesthetic"] = {
                        "value": aesthetic, "reason": aesthetic_reason,
                        "confidence": aesthetic_conf, "experimental": True,
                    }
                eye_state, eye_conf, eye_reason = detector.detect(rgb)
                item["eye_state"] = eye_state
                item["reasons"]["eye"] = {"reason": eye_reason, "confidence": eye_conf}
        rows[p["id"]] = item
        if progress and (i % 25 == 0 or i == total):
            progress(i, total)

    group_of = _group_map(conn, project_id)

    # 组内 z-score 与重复标记
    by_group: dict[int, list[int]] = {}
    for pid, item in rows.items():
        gid = group_of.get(pid)
        if gid is not None and item["clarity"] is not None:
            by_group.setdefault(gid, []).append(pid)

    for gid, members in by_group.items():
        values = [rows[pid]["clarity"] for pid in members]
        mean = statistics.mean(values)
        std = statistics.pstdev(values)
        median = statistics.median(values)
        ordered = sorted(values, reverse=True)
        for pid in members:
            item = rows[pid]
            z = (item["clarity"] - mean) / std if std > 1e-9 else 0.0
            delta = (item["clarity"] - median) / median if median else 0.0
            rank = ordered.index(item["clarity"]) + 1
            if abs(delta) < 0.005:
                compare = "与组内中位数基本持平"
            else:
                compare = f"比组内中位数{'高' if delta > 0 else '低'}{abs(delta):.0%}"
            item["clarity_z"] = z
            item["reasons"]["clarity"] = {
                "reason": f"组内清晰度{'最高' if rank == 1 else f'第 {rank} 名'}，{compare}",
                "z": round(z, 3),
                "confidence": 0.9,
            }

        for i, a in enumerate(members):
            for b in members[i + 1:]:
                ia, ib = rows[a], rows[b]
                if ia["dhash"] is None or ib["dhash"] is None:
                    continue
                dist = hamming(ia["dhash"], ib["dhash"])
                if dist > DUPLICATE_HAMMING_MAX:
                    continue
                worse, better = (a, b) if ia["clarity"] < ib["clarity"] else (b, a)
                if rows[worse]["duplicate_of"] is None:
                    rows[worse]["duplicate_of"] = better
                    rows[worse]["reasons"]["duplicate"] = {
                        "reason": f"与照片 {better} 相似度约 {100 - dist / 64 * 100:.0f}%，建议二选一",
                        "hamming": dist,
                        "confidence": 0.75,
                    }

    # 融合评分与落库
    weights = score_weights(conn)
    counts = {"photos": 0, "scored": 0, "preview_failed": 0, "duplicates": 0, "closed_eyes": 0}
    for pid, item in rows.items():
        counts["photos"] += 1
        clarity_z = item.get("clarity_z", 0.0) if dims.get("clarity", True) else 0.0
        eye = item["eye_state"]
        open_eye = {"open": 1.0, "closed": 0.0, "no_face": 0.5}.get(eye, 0.5)
        eye_term = open_eye if dims.get("eye", True) else 0.0
        dup_penalty = 1.0 if item["duplicate_of"] is not None and dims.get("duplicate", True) else 0.0
        exposure_bad = 1.0 if (
            item["exposure_state"] in ("highlight_clip", "shadow_clip", "both")
            and dims.get("exposure", True)
        ) else 0.0
        motion_suspect = 1.0 if (
            item.get("motion_blur_state") == "suspected" and dims.get("motion_blur", True)
        ) else 0.0
        composition = item.get("composition") or {}
        thirds_bonus = 1.0 if (
            dims.get("composition", True)
            and composition.get("thirds_offset", 1.0) <= 0.12
        ) else 0.0
        aesthetic_bonus = item.get("aesthetic", 0.0) if dims.get("aesthetic", False) else 0.0
        score = (
            weights["clarity"] * clarity_z + weights["eye"] * eye_term
            - weights["duplicate"] * dup_penalty
            - weights["exposure"] * exposure_bad
            - weights["motion_blur"] * motion_suspect
            + weights["composition"] * thirds_bonus
            + weights["aesthetic"] * aesthetic_bonus
        )
        item["score"] = round(score, 4)
        if item["duplicate_of"] is not None:
            counts["duplicates"] += 1
        if eye == "closed":
            counts["closed_eyes"] += 1
        if item["preview"] is None:
            counts["preview_failed"] += 1
        else:
            counts["scored"] += 1
        reasons = dict(item["reasons"])
        formula = (
            f"{weights['clarity']}*clarity_z + {weights['eye']}*open_eye"
            f" - {weights['duplicate']}*duplicate - {weights['exposure']}*exposure_bad"
            f" - {weights['motion_blur']}*motion_suspect"
            f" + {weights['composition']}*thirds_bonus"
        )
        if dims.get("aesthetic", False):
            formula += f" + {weights['aesthetic']}*aesthetic"
        reasons["score"] = {
            "value": round(score, 4),
            "formula": formula,
            "weights_version": MODEL_VERSION,
            "dims": dims,
        }
        conn.execute(
            "INSERT INTO ai_scores(photo_id, clarity, eye_state, duplicate_of, af_state,"
            " exposure_state, motion_blur_state, composition_json, reason_json, model_version)"
            " VALUES (?,?,?,?,?,?,?,?,?,?)"
            " ON CONFLICT(photo_id) DO UPDATE SET clarity=excluded.clarity,"
            " eye_state=excluded.eye_state, duplicate_of=excluded.duplicate_of,"
            " af_state=excluded.af_state, exposure_state=excluded.exposure_state,"
            " motion_blur_state=excluded.motion_blur_state,"
            " composition_json=excluded.composition_json, reason_json=excluded.reason_json,"
            " model_version=excluded.model_version, updated_at=datetime('now','localtime')",
            (
                pid, item["clarity"], eye, item["duplicate_of"], item["af_state"],
                item["exposure_state"], item.get("motion_blur_state"),
                json.dumps(composition, ensure_ascii=False) if composition else None,
                json.dumps(reasons, ensure_ascii=False), MODEL_VERSION,
            ),
        )
    conn.commit()
    return counts


def _af_rectangles(raw, image_width, image_height) -> list[tuple[float, float, float, float]]:
    if not image_width or not image_height:
        return []
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return []
    items = raw if isinstance(raw, list) else [raw]
    rectangles = []
    for item in items:
        if not isinstance(item, dict):
            continue
        try:
            x, y, width, height = (float(item[key]) for key in ('x', 'y', 'width', 'height'))
        except (KeyError, TypeError, ValueError):
            continue
        normalized = bool(item.get('normalized'))
        if not normalized:
            x, width = x / image_width, width / image_width
            y, height = y / image_height, height / image_height
        if (0 <= x < 1 and 0 <= y < 1 and width > 0 and height > 0
                and x + width <= 1 and y + height <= 1):
            rectangles.append((x, y, width, height))
    return rectangles


def _face_rectangles(bbox_json, image_width, image_height) -> list[tuple[float, float, float, float]]:
    """把人物聚类保存的预览像素人脸框转换为 0..1 归一化矩形。"""
    if not image_width or not image_height:
        return []
    try:
        data = json.loads(bbox_json) if isinstance(bbox_json, str) else bbox_json
        if not isinstance(data, dict):
            return []
        x, y, width, height = (float(value) for value in data["bbox"])
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        return []
    if width <= 0 or height <= 0:
        return []
    x = min(max(x / image_width, 0.0), 1.0)
    y = min(max(y / image_height, 0.0), 1.0)
    width = min(width / image_width, 1.0 - x)
    height = min(height / image_height, 1.0 - y)
    if width <= 0 or height <= 0:
        return []
    return [(x, y, width, height)]


def _face_eye_points(bbox_json, image_width, image_height) -> list[tuple[float, float]]:
    """提取 YuNet 五点检测保存的双眼中心，Haar 无 landmarks 时返回空。"""
    if not image_width or not image_height:
        return []
    try:
        data = json.loads(bbox_json) if isinstance(bbox_json, str) else bbox_json
        landmarks = data.get("landmarks") if isinstance(data, dict) else None
        if not landmarks or len(landmarks) < 2:
            return []
        points = [(float(landmarks[index][0]) / image_width,
                   float(landmarks[index][1]) / image_height) for index in range(2)]
    except (json.JSONDecodeError, TypeError, ValueError, IndexError):
        return []
    return [(x, y) for x, y in points if 0 <= x <= 1 and 0 <= y <= 1]


def _af_eye_state(af_rectangles, eye_points) -> str:
    """判断对焦框是否覆盖检测到的眼部关键点；不代表眼睛清晰或实际合焦。"""
    if not af_rectangles or not eye_points:
        return "unavailable"
    for x, y, width, height in af_rectangles:
        if any(x <= ex <= x + width and y <= ey <= y + height
               for ex, ey in eye_points):
            return "hit"
    return "miss"


def _af_face_state(af_rectangles, face_rectangles,
                   face_status: str | None) -> tuple[str, int]:
    """对焦点中心是否落在人脸框内；仅用于显示提示，不改变评分与决策。"""
    if not af_rectangles:
        return "unavailable", 0
    if not face_rectangles:
        if face_status == "no_face":
            return "no_face", 0
        return "unavailable", 0
    hits = 0
    for x, y, width, height in af_rectangles:
        cx, cy = x + width / 2, y + height / 2
        if any(fx <= cx <= fx + fw and fy <= cy <= fy + fh
               for fx, fy, fw, fh in face_rectangles):
            hits += 1
    return ("hit" if hits else "miss"), hits


def _preview_size(path: str | None) -> tuple[int, int] | None:
    if not path:
        return None
    try:
        with Image.open(path) as image:
            return image.size
    except Exception:
        return None


def group_ranking(conn, group_id: int, person_id: int | None = None,
                  project_id: int | None = None, camera_key: str | None = None) -> list[dict]:
    """返回组内排名，可按人物与机位组合筛选。"""
    person_filter = (
        " AND EXISTS (SELECT 1 FROM face_clusters f"
        " WHERE f.photo_id = m.photo_id AND f.person_id = ?)" if person_id is not None else ""
    )
    params = (group_id, person_id) if person_id is not None else (group_id,)
    if group_id == 0:
        member_source = (
            "(SELECT p.id AS photo_id, ROW_NUMBER() OVER (ORDER BY p.timestamp, p.id) AS position"
            " FROM photos p WHERE p.project_id = ? AND NOT EXISTS"
            " (SELECT 1 FROM group_members gm JOIN groups g ON g.id = gm.group_id"
            " WHERE gm.photo_id = p.id AND g.type != 'scene')) m")
        where = "1 = 1"
        params = (project_id,)
        if person_id is not None:
            params += (person_id,)
    else:
        member_source = "group_members m"
        where = "m.group_id = ?"
    camera_filter = ""
    if camera_key is not None:
        camera_filter = f" AND {db.CAMERA_KEY_SQL} = ?"
        params += (camera_key,)
    rows = conn.execute(
        f"""
        SELECT m.photo_id, m.position, p.path, s.clarity, s.eye_state, s.duplicate_of,
               s.af_state, s.exposure_state, s.reason_json, p.exif_json, p.width, p.height,
               p.preview_cache_path,
               COALESCE(d.state, 'pending') AS state, COALESCE(d.rating, 0) AS rating
        FROM {member_source}
        JOIN photos p ON p.id = m.photo_id
        LEFT JOIN ai_scores s ON s.photo_id = m.photo_id
        LEFT JOIN decisions d ON d.photo_id = m.photo_id
        WHERE {where}{person_filter}{camera_filter}
        ORDER BY m.position
        """,
        params,
    ).fetchall()
    ids = [r["photo_id"] for r in rows]
    faces_by_photo: dict[int, list[str]] = {}
    face_status: dict[int, str] = {}
    if ids:
        placeholders = ",".join("?" * len(ids))
        for face in conn.execute(
            f"SELECT photo_id, bbox_json FROM face_clusters"
            f" WHERE photo_id IN ({placeholders})", ids,
        ):
            faces_by_photo.setdefault(face["photo_id"], []).append(face["bbox_json"])
        for status in conn.execute(
            f"SELECT photo_id, state FROM photo_face_status"
            f" WHERE photo_id IN ({placeholders})", ids,
        ):
            face_status[status["photo_id"]] = status["state"]
    result = []
    for r in rows:
        reasons = json.loads(r["reason_json"] or "{}")
        score = reasons.get("score", {}).get("value", 0.0)
        exif_data = json.loads(r["exif_json"] or "{}")
        af_rects = _af_rectangles(exif_data.get("af_point_coordinates"),
                                  r["width"], r["height"])
        preview_size = _preview_size(r["preview_cache_path"])
        face_rects: list[tuple[float, float, float, float]] = []
        eye_points: list[tuple[float, float]] = []
        if preview_size:
            for bbox_json in faces_by_photo.get(r["photo_id"], []):
                face_rects.extend(_face_rectangles(bbox_json, *preview_size))
                eye_points.extend(_face_eye_points(bbox_json, *preview_size))
        face_state, face_hits = _af_face_state(
            af_rects, face_rects, face_status.get(r["photo_id"]))
        eye_state = _af_eye_state(af_rects, eye_points)
        result.append({
            "photo_id": r["photo_id"],
            "position": r["position"],
            "path": r["path"],
            "clarity": r["clarity"],
            "eye_state": r["eye_state"],
            "duplicate_of": r["duplicate_of"],
            "af_state": r["af_state"],
            "af_point": exif_data.get("af_point"),
            "af_points_in_focus": exif_data.get("af_points_in_focus"),
            "af_point_coordinates": exif_data.get("af_point_coordinates"),
            "af_rectangles": af_rects,
            "face_rectangles": face_rects,
            "af_face_state": face_state,
            "af_face_hits": face_hits,
            "af_eye_state": eye_state,
            "af_eye_hits": sum(
                1 for ex, ey in eye_points
                if any(x <= ex <= x + width and y <= ey <= y + height
                       for x, y, width, height in af_rects)),
            "eye_points": eye_points,
            "exposure_state": r["exposure_state"],
            "state": r["state"],
            "rating": r["rating"],
            "score": score,
            "reasons": reasons,
        })
    return result
