"""本地人物聚类：人脸检测 + ArcFace 向量 + DBSCAN，模型缺失时显式降级。"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import time
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image

from . import db
from .preview import ensure_preview

MODEL_VERSION = "arcface-alignment-2"
DEFAULT_EPSILON = 0.45
# 命名记忆回填阈值：同一人同一模型下通常 >0.6，跨人通常 <0.2。
AUTO_NAME_THRESHOLD = 0.55
# 跨项目记忆用于长期客户/家人等重复出现的人，阈值更保守，降低串名风险。
GLOBAL_AUTO_NAME_THRESHOLD = 0.62
R50_NAME_FINGERPRINT = (
    "arcface-alignment-2-4c06341c33c2-yunet-8f2383e4dd3c"
    "-norm-0.0078125-tta-0"
)


def global_name_threshold(fingerprint: str) -> float:
    return 0.55 if fingerprint == R50_NAME_FINGERPRINT else GLOBAL_AUTO_NAME_THRESHOLD

GLOBAL_MEMORY_FILENAME = "face_name_memory.sqlite"
# 人脸向量的模型指纹：记录在 settings，命名模板与全局记忆都按它分桶。
MODEL_FINGERPRINT_SETTING = "people_model_fingerprint"
LEGACY_FINGERPRINT = ""
_DEFAULT_NAME = re.compile(r"^人物 \d+$")
ARCFACE_REFERENCE = np.array([
    [38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
    [41.5493, 92.3655], [70.7299, 92.2041],
], dtype=np.float32)


@dataclass
class FaceDetection:
    bbox: tuple[int, int, int, int]
    embedding: np.ndarray
    confidence: float
    reason: str
    landmarks: tuple | None = None
    aligned: bool = False


def arcface_similarity_transform(landmarks) -> np.ndarray:
    """由 YuNet 顺序的右眼、左眼、鼻尖、右嘴角、左嘴角计算 ArcFace 相似变换。"""
    import cv2
    points = np.asarray(landmarks, dtype=np.float32).reshape(5, 2)
    matrix, _ = cv2.estimateAffinePartial2D(points, ARCFACE_REFERENCE, method=cv2.LMEDS)
    if matrix is None:
        raise ValueError("五点 landmarks 无法估计对齐变换")
    return matrix


def align_face(rgb: np.ndarray, landmarks) -> np.ndarray:
    """对齐到 ArcFace 标准 112×112 输入，不改变原始照片。"""
    import cv2
    matrix = arcface_similarity_transform(landmarks)
    return cv2.warpAffine(
        rgb, matrix, (112, 112), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0),
    )


class ArcFaceBackend:
    """优先 YuNet 五点对齐 + ArcFace；无检测模型时保留明确标注的 Haar 兼容降级。"""

    def __init__(self, model_path: str | Path | None = None,
                 detector_path: str | Path | None = None, *,
                 scale_factor: float = 1 / 128.0, flip_tta: bool = False):
        self.model_path = Path(model_path) if model_path else None
        self.detector_path = Path(detector_path) if detector_path else None
        self.scale_factor = float(scale_factor)
        self.flip_tta = bool(flip_tta)
        self.arcface_sha256 = ""
        self.detector_sha256 = ""
        self._net = None
        self._detector = None
        self._cascade = None
        self.model_version = "haar-unaligned-arcface-1"
        self.unavailable_reason = ""
        try:
            import cv2
            self._cv2 = cv2
            if not self.model_path:
                self.unavailable_reason = (
                    "未配置 ArcFace ONNX 模型；请用 people --model 指定本地模型，"
                    "或放到 .cullcache/models/arcface.onnx"
                )
                return
            if not self.model_path.is_file():
                self.unavailable_reason = f"ArcFace 模型不存在：{self.model_path}"
                return
            if self.detector_path:
                if not self.detector_path.is_file():
                    self.unavailable_reason = f"YuNet 五点检测模型不存在：{self.detector_path}"
                    return
                self._detector = cv2.FaceDetectorYN_create(
                    str(self.detector_path), "", (320, 320),
                    score_threshold=0.7, nms_threshold=0.3, top_k=5000,
                )
                self.model_version = "yunet-fivepoint-arcface-1"
            else:
                cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
                self._cascade = cv2.CascadeClassifier(str(cascade_path))
                if self._cascade.empty():
                    self.unavailable_reason = "OpenCV 人脸检测模型不可用"
                    return
            self._net = cv2.dnn.readNetFromONNX(str(self.model_path))
            if not np.isfinite(self.scale_factor) or self.scale_factor <= 0:
                raise ValueError("归一化 scale_factor 必须大于 0")
            with self.model_path.open("rb") as handle:
                self.arcface_sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
            if self.detector_path:
                with self.detector_path.open("rb") as handle:
                    self.detector_sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
            detector_id = (f"yunet-{self.detector_sha256[:12]}"
                           if self.detector_path else "haar-unaligned")
            self.model_version = (
                f"arcface-alignment-2-{self.arcface_sha256[:12]}-{detector_id}"
                f"-norm-{self.scale_factor:.10g}-tta-{int(self.flip_tta)}"
            )
        except Exception as exc:  # noqa: BLE001
            self._net = None
            self._detector = None
            self.unavailable_reason = f"人脸模型初始化失败：{exc}"

    def available(self) -> bool:
        return self._net is not None and (self._detector is not None or self._cascade is not None)

    def _embed(self, face: np.ndarray) -> np.ndarray | None:
        cv2 = self._cv2
        images = [face, cv2.flip(face, 1)] if self.flip_tta else [face]
        vectors = []
        for image in images:
            blob = cv2.dnn.blobFromImage(
                image, scalefactor=self.scale_factor, size=(112, 112),
                mean=(127.5, 127.5, 127.5), swapRB=False,
            )
            self._net.setInput(blob)
            vectors.append(np.asarray(self._net.forward()).reshape(-1).astype(np.float32))
        vector = np.mean(vectors, axis=0)
        norm = float(np.linalg.norm(vector))
        if not np.isfinite(norm) or norm < 1e-12:
            return None
        return vector / norm

    def _detect_five_point(self, rgb: np.ndarray) -> list[FaceDetection]:
        height, width = rgb.shape[:2]
        self._detector.setInputSize((width, height))
        _, faces = self._detector.detect(rgb)
        detections = []
        for row in [] if faces is None else faces:
            left = max(0, int(row[0]))
            top = max(0, int(row[1]))
            right = min(width, int(row[0] + row[2]))
            bottom = min(height, int(row[1] + row[3]))
            if right <= left or bottom <= top:
                continue
            landmarks = np.asarray(row[4:14], dtype=np.float32).reshape(5, 2)
            try:
                aligned = align_face(rgb, landmarks)
            except ValueError:
                continue
            vector = self._embed(aligned)
            if vector is None:
                continue
            detections.append(FaceDetection(
                (left, top, right - left, bottom - top), vector, float(row[-1]),
                "YuNet 五点检测 + ArcFace 112×112 标准对齐"
                + (" + 水平翻转 TTA" if self.flip_tta else ""),
                tuple((float(x), float(y)) for x, y in landmarks), True,
            ))
        return detections

    def _detect_unaligned(self, rgb: np.ndarray) -> list[FaceDetection]:
        cv2 = self._cv2
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        boxes = self._cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40)
        )
        height, width = gray.shape
        detections = []
        for x, y, w, h in boxes:
            mx, my = int(w * 0.08), int(h * 0.08)
            left, top = max(0, x - mx), max(0, y - my)
            right, bottom = min(width, x + w + mx), min(height, y + h + my)
            face = rgb[top:bottom, left:right]
            if face.size == 0:
                continue
            face = cv2.resize(face, (112, 112), interpolation=cv2.INTER_AREA)
            vector = self._embed(face)
            if vector is None:
                continue
            detections.append(FaceDetection(
                (int(left), int(top), int(right - left), int(bottom - top)),
                vector, 0.55,
                "Haar 人脸框 + ArcFace；兼容降级，未做五点对齐"
                + (" + 水平翻转 TTA" if self.flip_tta else ""),
                None, False,
            ))
        return detections

    def detect(self, rgb: np.ndarray) -> list[FaceDetection]:
        if not self.available():
            return []
        if self._detector is not None:
            return self._detect_five_point(rgb)
        return self._detect_unaligned(rgb)


def dbscan_cosine(embeddings: list[np.ndarray] | np.ndarray,
                  eps: float = DEFAULT_EPSILON, min_samples: int = 2) -> list[int]:
    """小规模纯 NumPy DBSCAN；-1 表示噪声，不强行归入任何人物。"""
    if eps <= 0 or min_samples < 1:
        raise ValueError("eps 必须大于 0，min_samples 至少为 1")
    if not len(embeddings):
        return []
    vectors = np.asarray(embeddings, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors = vectors / np.maximum(norms, 1e-12)
    distances = 1.0 - np.clip(vectors @ vectors.T, -1.0, 1.0)
    neighbors = [np.flatnonzero(distances[i] <= eps).tolist()
                 for i in range(len(vectors))]
    labels = [-99] * len(vectors)  # 未访问
    cluster = -1
    for index in range(len(vectors)):
        if labels[index] != -99:
            continue
        if len(neighbors[index]) < min_samples:
            labels[index] = -1
            continue
        cluster += 1
        labels[index] = cluster
        queue = [item for item in neighbors[index] if item != index]
        queued = set(queue)
        while queue:
            current = queue.pop(0)
            if labels[current] == -1:
                labels[current] = cluster
            if labels[current] != -99:
                continue
            labels[current] = cluster
            if len(neighbors[current]) >= min_samples:
                for item in neighbors[current]:
                    if item not in queued:
                        queue.append(item)
                        queued.add(item)
    return labels


def _primary_detection(detections):
    """单身份验收选择画面主脸，避免多人照片误取高置信度的背景人脸。"""
    if not detections:
        return None
    return max(
        detections,
        key=lambda item: (max(0, item.bbox[2]) * max(0, item.bbox[3]),
                          item.confidence),
    )


def validate_face_samples(backend, samples: list[dict], *, eps: float = DEFAULT_EPSILON,
                          min_same: float = 0.4, max_different: float = 0.35,
                          min_margin: float = 0.1, min_detection_rate: float = 1.0,
                          min_aligned_rate: float = 1.0) -> dict:
    """真实模型小样本验收：检出/对齐、同人与跨人相似度、聚类一致性。"""
    records = []
    for sample in samples:
        path = Path(sample["path"])
        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        detections = backend.detect(rgb)
        detection = _primary_detection(detections)
        records.append({
            "path": str(path), "identity": sample["identity"],
            "detected": detection is not None, "face_count": len(detections),
            "aligned": bool(detection and detection.aligned),
            "confidence": round(detection.confidence, 6) if detection else None,
            "landmarks": detection.landmarks if detection else None,
            "_embedding": detection.embedding if detection else None,
        })
    pairs = []
    for first, second in combinations(records, 2):
        if first["_embedding"] is None or second["_embedding"] is None:
            continue
        similarity = float(np.dot(first["_embedding"], second["_embedding"]))
        pairs.append({
            "a": first["path"], "b": second["path"],
            "same_identity": first["identity"] == second["identity"],
            "similarity": round(similarity, 6),
        })
    same = [p["similarity"] for p in pairs if p["same_identity"]]
    different = [p["similarity"] for p in pairs if not p["same_identity"]]
    embeddings = [r["_embedding"] for r in records if r["_embedding"] is not None]
    labels = iter(dbscan_cosine(embeddings, eps=eps, min_samples=2))
    for record in records:
        record["cluster"] = next(labels) if record["_embedding"] is not None else None
        del record["_embedding"]
    by_path = {r["path"]: r for r in records}
    cluster_ok = all(
        (by_path[p["a"]]["cluster"] == by_path[p["b"]]["cluster"]
         and by_path[p["a"]]["cluster"] != -1)
        if p["same_identity"] else
        (by_path[p["a"]]["cluster"] != by_path[p["b"]]["cluster"]
         or by_path[p["a"]]["cluster"] == -1)
        for p in pairs
    )
    min_same_value = min(same) if same else None
    max_different_value = max(different) if different else None
    margin = (
        min_same_value - max_different_value
        if min_same_value is not None and max_different_value is not None else None
    )
    detection_rate = sum(r["detected"] for r in records) / max(1, len(records))
    aligned_rate = sum(r["aligned"] for r in records) / max(1, len(records))
    passed = bool(
        records and detection_rate >= min_detection_rate and aligned_rate >= min_aligned_rate
        and min_same_value is not None and min_same_value >= min_same
        and max_different_value is not None and max_different_value <= max_different
        and margin is not None and margin >= min_margin and cluster_ok
    )
    return {
        "passed": passed, "model_version": getattr(backend, "model_version", "unknown"),
        "sample_count": len(records), "detection_rate": detection_rate,
        "aligned_rate": aligned_rate, "same_min": min_same_value,
        "same_mean": float(np.mean(same)) if same else None,
        "different_max": max_different_value,
        "different_mean": float(np.mean(different)) if different else None,
        "margin": margin, "cluster_consistent": cluster_ok,
        "thresholds": {"min_same": min_same, "max_different": max_different,
                       "min_margin": min_margin, "dbscan_eps": eps,
                       "min_detection_rate": min_detection_rate,
                       "min_aligned_rate": min_aligned_rate},
        "samples": records, "pairs": pairs,
    }


def validate_name_holdout(backend, samples: list[dict], *, train_per_identity: int = 2,
                          threshold: float = GLOBAL_AUTO_NAME_THRESHOLD,
                          min_accuracy: float = 0.8,
                          unknown_identities: int = 0) -> dict:
    """留出验收已知身份命名，并用未建模板身份测量陌生人误接受。"""
    if train_per_identity < 1:
        raise ValueError("每个身份的命名样本至少为 1")
    if unknown_identities < 0:
        raise ValueError("陌生人身份数量不能为负数")
    records = []
    for sample in samples:
        path = Path(sample["path"])
        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        detections = backend.detect(rgb)
        detection = _primary_detection(detections)
        records.append({
            "path": str(path), "identity": sample["identity"],
            "detected": detection is not None,
            "_embedding": detection.embedding if detection else None,
        })
    grouped = {}
    for record in records:
        if record["_embedding"] is not None:
            grouped.setdefault(record["identity"], []).append(record)
    eligible = {
        identity: items for identity, items in grouped.items()
        if len(items) >= train_per_identity + 1
    }
    ordered = sorted(eligible)
    if len(ordered) - unknown_identities < 2:
        raise ValueError("留出验收至少需要两个已知身份")
    unknown = set(ordered[-unknown_identities:]) if unknown_identities else set()
    known = [identity for identity in ordered if identity not in unknown]
    templates = {
        identity: _centroid([item["_embedding"] for item in eligible[identity][:train_per_identity]])
        for identity in known
    }
    results = []
    unknown_results = []
    test_groups = ([(identity, eligible[identity][train_per_identity:], False)
                    for identity in known]
                   + [(identity, eligible[identity], True) for identity in sorted(unknown)])
    for identity, items, is_unknown in test_groups:
        for item in items:
            ranked = sorted(
                ((name, float(np.dot(item["_embedding"], centroid)))
                 for name, centroid in templates.items()),
                key=lambda pair: (pair[1], pair[0]), reverse=True,
            )
            best_identity, best_similarity = ranked[0]
            runner_up = ranked[1] if len(ranked) > 1 else None
            assigned = best_identity if best_similarity >= threshold else None
            outcome = (("false_accept" if assigned is not None else "rejected")
                       if is_unknown else
                       "correct" if assigned == identity else
                       "wrong" if assigned is not None else "unassigned")
            result = {
                "path": item["path"], "identity": identity,
                "assigned_identity": assigned, "best_identity": best_identity,
                "similarity": round(best_similarity, 6),
                "runner_up_identity": runner_up[0] if runner_up else None,
                "runner_up_similarity": round(runner_up[1], 6) if runner_up else None,
                "score_margin": (round(best_similarity - runner_up[1], 6)
                                 if runner_up else None),
                "outcome": outcome,
            }
            (unknown_results if is_unknown else results).append(result)
    correct = sum(item["outcome"] == "correct" for item in results)
    wrong = sum(item["outcome"] == "wrong" for item in results)
    unassigned = sum(item["outcome"] == "unassigned" for item in results)
    false_accepted = sum(item["outcome"] == "false_accept" for item in unknown_results)
    tested = len(results)
    unknown_tested = len(unknown_results)
    accuracy = correct / tested if tested else 0.0
    return {
        "passed": bool(len(templates) >= 2 and tested and wrong == 0
                       and accuracy >= min_accuracy and false_accepted == 0
                       and (not unknown_identities or unknown_tested)),
        "model_version": getattr(backend, "model_version", "unknown"),
        "sample_count": len(records), "detected": sum(r["detected"] for r in records),
        "train_per_identity": train_per_identity, "identities": len(eligible),
        "known_identities": len(known), "unknown_identities": len(unknown),
        "skipped_identities": sorted({r["identity"] for r in records} - set(eligible)),
        "tested": tested, "correct": correct, "wrong": wrong, "unassigned": unassigned,
        "accuracy": accuracy, "threshold": threshold, "min_accuracy": min_accuracy,
        "unknown_tested": unknown_tested, "false_accepted": false_accepted,
        "false_accept_rate": false_accepted / unknown_tested if unknown_tested else 0.0,
        "results": results, "unknown_results": unknown_results,
    }


def _embedding(row) -> np.ndarray:
    return np.frombuffer(row["embedding_blob"], dtype=np.float32).copy()


def _status(conn, photo_id: int):
    return conn.execute(
        "SELECT * FROM photo_face_status WHERE photo_id = ?", (photo_id,)
    ).fetchone()


def _normalized(vector) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32).reshape(-1)
    return vector / max(float(np.linalg.norm(vector)), 1e-12)


def _centroid(embeddings) -> np.ndarray:
    return _normalized(np.mean(np.asarray(embeddings, dtype=np.float32), axis=0))


def _person_face_embeddings(conn, person_id: int) -> list[np.ndarray]:
    rows = conn.execute(
        "SELECT embedding_blob FROM face_clusters"
        " WHERE person_id = ? AND embedding_blob IS NOT NULL",
        (person_id,),
    ).fetchall()
    return [np.frombuffer(row["embedding_blob"], dtype=np.float32) for row in rows]


def current_model_fingerprint(conn) -> str:
    """当前项目人脸向量所属的模型指纹（每次成功聚类后写入 settings）。

    不同 backbone/预处理产生的向量不可直接比较，因此命名模板与跨项目记忆都按
    指纹分桶；升级前没有指纹的旧模板留在空桶，不参与自动命名。
    """
    return db.get_setting(conn, MODEL_FINGERPRINT_SETTING, LEGACY_FINGERPRINT) or LEGACY_FINGERPRINT


def fingerprint_label(fingerprint: str | None) -> str:
    """界面展示用短指纹；空指纹表示升级前未记录模型的旧模板。"""
    fingerprint = (fingerprint or "").strip()
    return fingerprint[:24] if fingerprint else ""


def load_templates(conn, project_id: int, fingerprint: str | None = None) -> list[dict]:
    sql = ("SELECT name, centroid_blob, sample_count, model_fingerprint FROM person_templates"
           " WHERE project_id = ?")
    params: list = [project_id]
    if fingerprint is not None:
        sql += " AND model_fingerprint = ?"
        params.append(fingerprint)
    rows = conn.execute(sql + " ORDER BY id", tuple(params)).fetchall()
    return [{
        "name": row["name"],
        "centroid": _normalized(np.frombuffer(row["centroid_blob"], dtype=np.float32)),
        "sample_count": row["sample_count"],
        "model_fingerprint": row["model_fingerprint"] or LEGACY_FINGERPRINT,
    } for row in rows]


def _upsert_template(conn, project_id: int, name: str, centroid, samples: int,
                     fingerprint: str = LEGACY_FINGERPRINT) -> None:
    conn.execute(
        "INSERT INTO person_templates"
        "(project_id, name, model_fingerprint, centroid_blob, sample_count)"
        " VALUES (?,?,?,?,?) ON CONFLICT(project_id, name, model_fingerprint) DO UPDATE SET"
        " centroid_blob = excluded.centroid_blob,"
        " sample_count = excluded.sample_count,"
        " updated_at = datetime('now','localtime')",
        (project_id, name, fingerprint or LEGACY_FINGERPRINT,
         _normalized(centroid).astype(np.float32).tobytes(), samples),
    )


def _forget_template(conn, project_id: int, name: str | None,
                     fingerprint: str = LEGACY_FINGERPRINT) -> None:
    """只清理当前指纹桶；其他模型的同名模板属于那套向量，保留。"""
    if name and not _DEFAULT_NAME.match(name):
        conn.execute(
            "DELETE FROM person_templates"
            " WHERE project_id = ? AND name = ? AND model_fingerprint = ?",
            (project_id, name, fingerprint or LEGACY_FINGERPRINT),
        )


def global_memory_path() -> Path:
    """本机全局命名记忆；PHOTOCULL_MEMORY_DIR 可重定向（测试/便携场景）。"""
    override = os.environ.get("PHOTOCULL_MEMORY_DIR")
    base = Path(override) if override else Path.home() / ".photocull"
    return base / GLOBAL_MEMORY_FILENAME


_MEMORY_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS face_name_memory ("
    " name TEXT NOT NULL,"
    " model_fingerprint TEXT NOT NULL DEFAULT '',"
    " centroid_blob BLOB NOT NULL,"
    " sample_count INTEGER NOT NULL DEFAULT 0,"
    " updated_at TEXT NOT NULL DEFAULT (datetime('now','localtime')),"
    " PRIMARY KEY (name, model_fingerprint))"
)


def _migrate_global_memory(conn: sqlite3.Connection) -> None:
    """旧本机记忆升级：主键由 name 改为 (name, model_fingerprint)。"""
    columns = {row["name"] for row in conn.execute("PRAGMA table_info(face_name_memory)")}
    if not columns or "model_fingerprint" in columns:
        return
    conn.executescript(
        "ALTER TABLE face_name_memory RENAME TO face_name_memory_legacy;"
        + _MEMORY_SCHEMA + ";"
        "INSERT INTO face_name_memory"
        " (name, model_fingerprint, centroid_blob, sample_count, updated_at)"
        " SELECT name, '', centroid_blob, sample_count, updated_at"
        " FROM face_name_memory_legacy;"
        "DROP TABLE face_name_memory_legacy;"
    )
    conn.commit()


def _memory_conn() -> sqlite3.Connection:
    path = global_memory_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    _migrate_global_memory(conn)
    conn.execute(_MEMORY_SCHEMA)
    conn.commit()
    return conn


def shared_name_memory_enabled(conn) -> bool:
    return db.get_setting(conn, "name_memory_global", "1") != "0"


def load_global_templates(fingerprint: str | None = None) -> list[dict]:
    """本机全局命名记忆；fingerprint 为 None 时返回全部（用于列表面板）。"""
    conn = _memory_conn()
    try:
        sql = ("SELECT name, centroid_blob, sample_count, model_fingerprint"
               " FROM face_name_memory")
        params: tuple = ()
        if fingerprint is not None:
            sql += " WHERE model_fingerprint = ?"
            params = (fingerprint,)
        rows = conn.execute(sql + " ORDER BY name", params).fetchall()
    finally:
        conn.close()
    return [{
        "name": row["name"],
        "centroid": _normalized(np.frombuffer(row["centroid_blob"], dtype=np.float32)),
        "sample_count": row["sample_count"],
        "model_fingerprint": row["model_fingerprint"] or LEGACY_FINGERPRINT,
        "source": "global",
    } for row in rows]


def remember_global_name(name: str, centroid, samples: int,
                         fingerprint: str = LEGACY_FINGERPRINT) -> None:
    conn = _memory_conn()
    try:
        conn.execute(
            "INSERT INTO face_name_memory(name, model_fingerprint, centroid_blob, sample_count)"
            " VALUES (?,?,?,?) ON CONFLICT(name, model_fingerprint) DO UPDATE SET"
            " centroid_blob = excluded.centroid_blob,"
            " sample_count = excluded.sample_count,"
            " updated_at = datetime('now','localtime')",
            (name, fingerprint or LEGACY_FINGERPRINT,
             _normalized(centroid).astype(np.float32).tobytes(), samples),
        )
        conn.commit()
    finally:
        conn.close()


def forget_global_name(name: str) -> bool:
    """按姓名遗忘：所有模型指纹下的同名记忆一起删除。"""
    conn = _memory_conn()
    try:
        cursor = conn.execute("DELETE FROM face_name_memory WHERE name = ?", (name,))
        conn.commit()
        return cursor.rowcount > 0
    finally:
        conn.close()


def rename_global_name(old: str, new: str) -> bool:
    """本机全局记忆改名；空名、默认名或与已有姓名重复时返回 False。

    改名作用于所有模型指纹下的同名记录（姓名是人类语义，不是向量语义）。
    """
    old = (old or "").strip()
    new = (new or "").strip()
    if not old or not new or _DEFAULT_NAME.match(new):
        return False
    conn = _memory_conn()
    try:
        if not conn.execute("SELECT 1 FROM face_name_memory WHERE name = ?",
                            (old,)).fetchone():
            return False
        if conn.execute("SELECT 1 FROM face_name_memory WHERE name = ?",
                        (new,)).fetchone():
            return False
        conn.execute(
            "UPDATE face_name_memory SET name = ?,"
            " updated_at = datetime('now','localtime') WHERE name = ?", (new, old)
        )
        conn.commit()
        return True
    finally:
        conn.close()


def clear_global_memory() -> int:
    conn = _memory_conn()
    try:
        cursor = conn.execute("DELETE FROM face_name_memory")
        conn.commit()
        return cursor.rowcount
    finally:
        conn.close()


def combined_templates(conn, project_id: int) -> list[dict]:
    """项目内模板优先，其次全局记忆；只读取当前模型指纹的桶。

    升级前无指纹的旧模板留在空桶，切换模型后不会被误用于自动命名。
    """
    fingerprint = current_model_fingerprint(conn)
    local = [{**template, "source": "project"}
             for template in load_templates(conn, project_id, fingerprint)]
    if not shared_name_memory_enabled(conn):
        return local
    names = {template["name"] for template in local}
    return local + [template for template in load_global_templates(fingerprint)
                    if template["name"] not in names]


def _remember_person(conn, project_id: int, person_id: int, name: str | None = None) -> bool:
    """把非默认名人物的人脸中心写入命名记忆；默认“人物 N”不记忆。"""
    row = conn.execute("SELECT name FROM people WHERE id = ? AND project_id = ?",
                       (person_id, project_id)).fetchone()
    if not row:
        return False
    name = (name or row["name"]).strip()
    if not name or _DEFAULT_NAME.match(name):
        return False
    embeddings = _person_face_embeddings(conn, person_id)
    if not embeddings:
        return False
    centroid = _centroid(embeddings)
    fingerprint = current_model_fingerprint(conn)
    _upsert_template(conn, project_id, name, centroid, len(embeddings), fingerprint)
    if shared_name_memory_enabled(conn):
        remember_global_name(name, centroid, len(embeddings), fingerprint)
    return True


def _match_template_person(conn, project_id: int, members: list[dict],
                           templates: list[dict], used_names: set[str],
                           threshold: float) -> tuple[int, str, str, bool] | None:
    """按中心向量匹配已命名人物；每个模板在一次聚类里只用一次。

    返回 (人物 id, 姓名, 模板来源, 是否新建人物)；新建时旧名为空，撤销时回退到默认名。
    """
    if not templates:
        return None
    centroid = _centroid([record["embedding"] for record in members])
    scored = sorted(
        ((float(np.dot(centroid, template["centroid"])), template["name"],
          template.get("source", "project"))
         for template in templates),
        reverse=True,
    )
    for similarity, name, source in scored:
        limit = (global_name_threshold(current_model_fingerprint(conn))
                 if source == "global" else threshold)
        if similarity < limit or name in used_names:
            continue
        row = conn.execute("SELECT id FROM people WHERE project_id = ? AND name = ?",
                           (project_id, name)).fetchone()
        if row:
            return row["id"], name, source, False
        person_id = conn.execute(
            "INSERT INTO people(project_id, name) VALUES (?, ?)", (project_id, name)
        ).lastrowid
        return person_id, name, source, True
    return None


def _detector_model_path(conn, cache_root: str | Path, explicit):
    configured = explicit or db.get_setting(conn, "face_detector_model")
    if configured:
        return configured
    default = Path(cache_root) / "models" / "face_detection_yunet_2023mar.onnx"
    return default if default.is_file() else None


def cluster_project(conn, project_id: int, cache_root: str | Path, *,
                    backend=None, force: bool = False, eps: float = DEFAULT_EPSILON,
                    min_samples: int = 2, model_path: str | Path | None = None,
                    detector_path: str | Path | None = None, progress=None) -> dict:
    """扫描新增/变化照片并重建人物簇；不修改原图，不自动改变保留/淘汰决策。"""
    if backend is None:
        configured = model_path or db.get_setting(conn, "arcface_model")
        if not configured:
            default_model = Path(cache_root) / "models" / "arcface.onnx"
            configured = default_model if default_model.is_file() else None
        backend = ArcFaceBackend(configured, _detector_model_path(conn, cache_root, detector_path))
    model_version = getattr(backend, "model_version", MODEL_VERSION)
    photos = conn.execute(
        "SELECT id, path, mtime, size FROM photos WHERE project_id = ? ORDER BY id",
        (project_id,),
    ).fetchall()
    if not backend.available():
        result = {
            "state": "unavailable", "photos": len(photos), "scanned": 0,
            "faces": 0, "people": 0, "no_face": 0, "failed": 0,
            "reason": getattr(backend, "unavailable_reason", "人物聚类模型不可用"),
        }
        db.set_setting(conn, "people_status", json.dumps(result, ensure_ascii=False))
        return result

    old_rows = conn.execute(
        "SELECT f.id, f.photo_id, f.person_id, f.bbox_json, f.embedding_blob"
        " FROM face_clusters f JOIN photos p ON p.id = f.photo_id"
        " WHERE p.project_id = ? ORDER BY f.id",
        (project_id,),
    ).fetchall()
    old_by_photo: dict[int, list] = {}
    for row in old_rows:
        old_by_photo.setdefault(row["photo_id"], []).append(row)

    records = []
    scanned = no_face = failed = 0
    for index, photo in enumerate(photos, start=1):
        status = _status(conn, photo["id"])
        unchanged = (
            status and status["model_version"] == model_version
            and status["source_mtime"] == photo["mtime"]
            and status["source_size"] == photo["size"]
        )
        if not force and unchanged:
            for row in old_by_photo.get(photo["id"], []):
                records.append({
                    "id": row["id"], "photo_id": row["photo_id"],
                    "person_id": row["person_id"], "bbox_json": row["bbox_json"],
                    "embedding": _embedding(row),
                })
            if status["state"] == "no_face":
                no_face += 1
            continue

        conn.execute("DELETE FROM face_clusters WHERE photo_id = ?", (photo["id"],))
        preview, error = ensure_preview(photo["path"], cache_root)
        state, detections = "scanned", []
        if not preview:
            state, failed = "preview_failed", failed + 1
        else:
            try:
                with Image.open(preview) as image:
                    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
                detections = backend.detect(rgb)
                scanned += 1
                if not detections:
                    state, no_face = "no_face", no_face + 1
            except Exception:  # noqa: BLE001
                state, failed = "error", failed + 1
        for detection in detections:
            records.append({
                "id": None, "photo_id": photo["id"], "person_id": None,
                "bbox_json": json.dumps({
                    "bbox": detection.bbox, "confidence": detection.confidence,
                    "reason": detection.reason, "landmarks": detection.landmarks,
                    "aligned": detection.aligned,
                }, ensure_ascii=False),
                "embedding": np.asarray(detection.embedding, dtype=np.float32),
            })
        conn.execute(
            "INSERT INTO photo_face_status(photo_id, state, face_count, model_version,"
            " source_mtime, source_size, updated_at) VALUES (?,?,?,?,?,?,datetime('now','localtime'))"
            " ON CONFLICT(photo_id) DO UPDATE SET state=excluded.state,"
            " face_count=excluded.face_count, model_version=excluded.model_version,"
            " source_mtime=excluded.source_mtime, source_size=excluded.source_size,"
            " updated_at=excluded.updated_at",
            (photo["id"], state, len(detections), model_version,
             photo["mtime"], photo["size"]),
        )
        if progress:
            progress(index, len(photos))

    # 本次聚类向量由该模型产生：记录指纹，命名模板与全局记忆按此分桶。
    db.set_setting(conn, MODEL_FINGERPRINT_SETTING, model_version)

    labels = dbscan_cosine([r["embedding"] for r in records], eps, min_samples)
    cluster_records: dict[int, list[dict]] = {}
    for record, label in zip(records, labels):
        if label >= 0:
            cluster_records.setdefault(label, []).append(record)

    templates = combined_templates(conn, project_id)
    used_names: set[str] = set()
    auto_named = 0
    auto_renames: list[tuple[int, str, str]] = []
    name_batch = str(time.time_ns())
    used_people: set[int] = set()
    next_person = conn.execute(
        "SELECT COUNT(*) c FROM people WHERE project_id = ?", (project_id,)
    ).fetchone()["c"] + 1
    for label in sorted(cluster_records):
        members = cluster_records[label]
        votes = Counter(r["person_id"] for r in members
                        if r["person_id"] is not None and r["person_id"] not in used_people)
        person_id = votes.most_common(1)[0][0] if votes else None
        if person_id is not None:
            voted_name = conn.execute(
                "SELECT name FROM people WHERE id = ?", (person_id,)
            ).fetchone()
            if voted_name:
                used_names.add(voted_name["name"])
        else:
            matched = _match_template_person(
                conn, project_id, members, templates, used_names, AUTO_NAME_THRESHOLD
            )
            if matched is not None:
                person_id, matched_name, matched_source, is_new = matched
                used_names.add(matched_name)
                auto_named += 1
                if is_new:
                    auto_renames.append((person_id, matched_name, matched_source))
        if person_id is None:
            while conn.execute(
                "SELECT 1 FROM people WHERE project_id = ? AND name = ?",
                (project_id, f"人物 {next_person}"),
            ).fetchone():
                next_person += 1
            cur = conn.execute(
                "INSERT INTO people(project_id, name) VALUES (?, ?)",
                (project_id, f"人物 {next_person}"),
            )
            person_id = cur.lastrowid
            next_person += 1
        used_people.add(person_id)
        for record in members:
            if record["id"] is None:
                cur = conn.execute(
                    "INSERT INTO face_clusters(person_id, photo_id, bbox_json, embedding_blob)"
                    " VALUES (?,?,?,?)",
                    (person_id, record["photo_id"], record["bbox_json"],
                     record["embedding"].astype(np.float32).tobytes()),
                )
                record["id"] = cur.lastrowid
            else:
                conn.execute("UPDATE face_clusters SET person_id = ? WHERE id = ?",
                             (person_id, record["id"]))

    for person_id, new_name, source in auto_renames:
        _record_name_change(conn, project_id, person_id, None, new_name, name_batch, source)
    for person_id in sorted(used_people):
        _remember_person(conn, project_id, person_id)
    conn.commit()
    result = {
        "state": "ok", "photos": len(photos), "scanned": scanned,
        "faces": len(records), "people": len(cluster_records), "no_face": no_face,
        "failed": failed, "noise": labels.count(-1), "auto_named": auto_named,
        "reason": "本地 ArcFace + DBSCAN 完成；噪声人脸未强行归类，请人工核对人物筛选",
        "eps": eps, "min_samples": min_samples, "model_version": model_version,
        "model_fingerprint": model_version,
    }
    db.set_setting(conn, "people_status", json.dumps(result, ensure_ascii=False))
    return result


def list_people(conn, project_id: int) -> list[dict]:
    rows = conn.execute(
        "SELECT pe.id, pe.name, COUNT(DISTINCT f.photo_id) AS photo_count,"
        " COUNT(f.id) AS face_count FROM people pe"
        " JOIN face_clusters f ON f.person_id = pe.id"
        " JOIN photos p ON p.id = f.photo_id"
        " WHERE pe.project_id = ? AND p.project_id = ?"
        " GROUP BY pe.id, pe.name ORDER BY photo_count DESC, pe.id",
        (project_id, project_id),
    ).fetchall()
    return [dict(row) for row in rows]


def photo_ids_for_person(conn, project_id: int, person_id: int) -> set[int]:
    return {row["photo_id"] for row in conn.execute(
        "SELECT DISTINCT f.photo_id FROM face_clusters f"
        " JOIN photos p ON p.id = f.photo_id"
        " WHERE p.project_id = ? AND f.person_id = ?",
        (project_id, person_id),
    ).fetchall()}


def _person_exists(conn, project_id: int, person_id: int) -> bool:
    return conn.execute(
        "SELECT 1 FROM people WHERE id = ? AND project_id = ?", (person_id, project_id)
    ).fetchone() is not None


def rename_person(conn, project_id: int, person_id: int, name: str) -> bool:
    """重命名人物；空名或不存在时返回 False，不写入半成品名称。"""
    name = (name or "").strip()
    if not name or not _person_exists(conn, project_id, person_id):
        return False
    old = conn.execute("SELECT name FROM people WHERE id = ?", (person_id,)).fetchone()
    conn.execute("UPDATE people SET name = ? WHERE id = ? AND project_id = ?",
                 (name, person_id, project_id))
    if old and old["name"] != name:
        _forget_template(conn, project_id, old["name"], current_model_fingerprint(conn))
    _remember_person(conn, project_id, person_id, name)
    conn.commit()
    return True


def merge_people(conn, project_id: int, source_ids, target_id: int) -> dict:
    """把来源人物的人脸并入目标人物并删除来源；照片与原图不受影响。"""
    sources = [pid for pid in dict.fromkeys(source_ids) if pid != target_id]
    if not _person_exists(conn, project_id, target_id):
        return {"ok": False, "moved": 0, "merged": 0, "reason": "目标人物不存在"}
    valid = [pid for pid in sources if _person_exists(conn, project_id, pid)]
    if not valid:
        return {"ok": False, "moved": 0, "merged": 0, "reason": "未选择可合并的来源人物"}
    moved = 0
    target_name = conn.execute("SELECT name FROM people WHERE id = ?",
                               (target_id,)).fetchone()["name"]
    fingerprint = current_model_fingerprint(conn)
    for source in valid:
        source_row = conn.execute("SELECT name FROM people WHERE id = ?", (source,)).fetchone()
        cursor = conn.execute("UPDATE face_clusters SET person_id = ? WHERE person_id = ?",
                              (target_id, source))
        moved += cursor.rowcount
        conn.execute("DELETE FROM people WHERE id = ? AND project_id = ?", (source, project_id))
        conn.execute("DELETE FROM person_name_history WHERE project_id = ? AND person_id = ?",
                     (project_id, source))
        if source_row and source_row["name"] != target_name:
            _forget_template(conn, project_id, source_row["name"], fingerprint)
    _remember_person(conn, project_id, target_id, target_name)
    conn.commit()
    return {"ok": True, "moved": moved, "merged": len(valid), "reason": "已合并"}


def delete_person(conn, project_id: int, person_id: int) -> dict:
    """删除人物及其人脸记录；照片保留，强制重新聚类后可重新出现。"""
    if not _person_exists(conn, project_id, person_id):
        return {"ok": False, "faces": 0, "reason": "人物不存在"}
    name_row = conn.execute("SELECT name FROM people WHERE id = ?", (person_id,)).fetchone()
    cursor = conn.execute(
        "DELETE FROM face_clusters WHERE person_id = ? AND photo_id IN"
        " (SELECT id FROM photos WHERE project_id = ?)",
        (person_id, project_id),
    )
    conn.execute("DELETE FROM people WHERE id = ? AND project_id = ?", (person_id, project_id))
    conn.execute("DELETE FROM person_name_history WHERE project_id = ? AND person_id = ?",
                 (project_id, person_id))
    if name_row:
        _forget_template(conn, project_id, name_row["name"], current_model_fingerprint(conn))
    conn.commit()
    return {"ok": True, "faces": cursor.rowcount, "reason": "已删除"}


def _record_name_change(conn, project_id: int, person_id: int, old_name: str | None,
                        new_name: str, batch_id: str, source: str) -> None:
    conn.execute(
        "INSERT INTO person_name_history(project_id, person_id, old_name, new_name,"
        " source, batch_id) VALUES (?,?,?,?,?,?)",
        (project_id, person_id, old_name, new_name, source, batch_id),
    )


def _next_default_name(conn, project_id: int) -> str:
    index = conn.execute(
        "SELECT COUNT(*) c FROM people WHERE project_id = ?", (project_id,)
    ).fetchone()["c"] + 1
    while conn.execute(
        "SELECT 1 FROM people WHERE project_id = ? AND name = ?",
        (project_id, f"人物 {index}"),
    ).fetchone():
        index += 1
    return f"人物 {index}"


def undo_auto_names(conn, project_id: int) -> dict:
    """撤销最近一批自动命名：恢复旧名（新建人物回到默认名），清理对应项目模板。

    只回退仍保持自动名的本人；已手动改过的名称不动。本机全局记忆不删除，
    因为它可能来自其他项目。
    """
    latest = conn.execute(
        "SELECT batch_id FROM person_name_history WHERE project_id = ?"
        " ORDER BY id DESC LIMIT 1", (project_id,)
    ).fetchone()
    if not latest:
        return {"reverted": 0, "names": [], "reason": "没有可撤销的自动命名"}
    batch_id = latest["batch_id"]
    rows = conn.execute(
        "SELECT id, person_id, old_name, new_name FROM person_name_history"
        " WHERE project_id = ? AND batch_id = ? ORDER BY id DESC",
        (project_id, batch_id),
    ).fetchall()
    reverted = []
    fingerprint = current_model_fingerprint(conn)
    for row in rows:
        person = conn.execute(
            "SELECT name FROM people WHERE id = ? AND project_id = ?",
            (row["person_id"], project_id),
        ).fetchone()
        if person is None or person["name"] != row["new_name"]:
            continue
        target = row["old_name"] or _next_default_name(conn, project_id)
        conn.execute("UPDATE people SET name = ? WHERE id = ? AND project_id = ?",
                     (target, row["person_id"], project_id))
        still_used = conn.execute(
            "SELECT 1 FROM people WHERE project_id = ? AND name = ? LIMIT 1",
            (project_id, row["new_name"]),
        ).fetchone()
        if not still_used:
            _forget_template(conn, project_id, row["new_name"], fingerprint)
        if not _DEFAULT_NAME.match(target):
            _remember_person(conn, project_id, row["person_id"], target)
        reverted.append(target)
    conn.execute("DELETE FROM person_name_history WHERE project_id = ? AND batch_id = ?",
                 (project_id, batch_id))
    conn.commit()
    if not reverted:
        return {"reverted": 0, "names": [], "reason": "最近一批自动命名已被手动修改，无需回退"}
    return {"reverted": len(reverted), "names": reverted,
            "reason": f"已撤销 {len(reverted)} 个自动命名"}


def apply_auto_names(conn, project_id: int,
                     threshold: float = AUTO_NAME_THRESHOLD) -> dict:
    """用命名记忆给默认名人物回填姓名；只改名称，不改人脸归属。"""
    templates = combined_templates(conn, project_id)
    if not templates:
        return {"renamed": 0, "names": [], "reason": "尚无已命名人物，先手动命名一次"}
    people = list_people(conn, project_id)
    used = {person["name"] for person in people if not _DEFAULT_NAME.match(person["name"])}
    renamed = []
    batch_id = str(time.time_ns())
    for person in people:
        if not _DEFAULT_NAME.match(person["name"]):
            continue
        embeddings = _person_face_embeddings(conn, person["id"])
        if not embeddings:
            continue
        centroid = _centroid(embeddings)
        scored = sorted(
            ((float(np.dot(centroid, template["centroid"])), template["name"],
              template.get("source", "project"))
             for template in templates), reverse=True
        )
        for similarity, name, source in scored:
            limit = (global_name_threshold(current_model_fingerprint(conn))
                     if source == "global" else threshold)
            if similarity < limit or name in used:
                continue
            conn.execute("UPDATE people SET name = ? WHERE id = ?", (name, person["id"]))
            used.add(name)
            _record_name_change(conn, project_id, person["id"], person["name"], name,
                                batch_id, source)
            renamed.append({"person_id": person["id"], "name": name,
                            "similarity": round(similarity, 4)})
            break
    conn.commit()
    if renamed:
        result = {
            "renamed": len(renamed), "names": renamed,
            "reason": f"按命名记忆（相似度 ≥ {threshold}）自动回填姓名",
        }
    else:
        result = {"renamed": 0, "names": [], "reason": "没有可匹配的默认名人物"}
    return result

