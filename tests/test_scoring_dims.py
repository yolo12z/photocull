import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from photocull import db
from photocull.config import cache_dir, db_path
from photocull.grouping import regroup
from photocull.importer import import_sources, scan_source
from photocull.scoring import (
    _learn_weights, aesthetic_hint, composition_hint, motion_blur_state, score_project,
)
from tests.test_e2e import build_shoot


class ScoringDimsTest(unittest.TestCase):
    def test_motion_blur_detects_directional_streak(self):
        rng = np.random.default_rng(3)
        gray = rng.integers(0, 255, (300, 400), dtype=np.uint8)
        blurred = cv2.blur(gray, (31, 1))  # 只沿水平方向平均，制造横向拖影
        state, reason, confidence, ratio = motion_blur_state(blurred)
        self.assertEqual(state, "suspected")
        self.assertIn("拖影", reason)
        self.assertGreater(ratio, 4.0)
        self.assertGreater(confidence, 0.5)

    def test_motion_blur_clean_texture_is_ok(self):
        rng = np.random.default_rng(4)
        gray = rng.integers(0, 255, (300, 400), dtype=np.uint8)
        state, _reason, _confidence, ratio = motion_blur_state(gray)
        self.assertEqual(state, "ok")
        self.assertLess(ratio, 1.5)

    def test_composition_reports_tilt(self):
        gray = np.full((300, 400), 255, dtype=np.uint8)
        cv2.line(gray, (20, 110), (380, 150), 0, 3)  # 约 6° 的倾斜长线
        data, reason, confidence = composition_hint(gray)
        self.assertIn("倾斜", reason)
        self.assertGreaterEqual(abs(data["tilt_deg"]), 2.0)
        self.assertGreater(confidence, 0.5)

    def test_dimension_toggles(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "proj"
            root.mkdir()
            src = root / "card1"
            build_shoot(src)
            conn = db.connect(db_path(root))
            try:
                project_id = db.ensure_project(conn, "proj", root)
                import_sources(conn, project_id, [scan_source(src)])
                regroup(conn, project_id, "event")

                db.set_setting(conn, "score_dims",
                               json.dumps({"motion_blur": False, "composition": False}))
                score_project(conn, project_id, cache_dir(root))
                row = conn.execute(
                    "SELECT reason_json, motion_blur_state, composition_json"
                    " FROM ai_scores LIMIT 1"
                ).fetchone()
                reasons = json.loads(row["reason_json"])
                self.assertNotIn("motion_blur", reasons)
                self.assertNotIn("composition", reasons)
                self.assertIsNone(row["motion_blur_state"])
                self.assertIsNone(row["composition_json"])

                db.set_setting(conn, "score_dims",
                               json.dumps({"motion_blur": True, "composition": True}))
                score_project(conn, project_id, cache_dir(root), force=True)
                row = conn.execute(
                    "SELECT reason_json, motion_blur_state, composition_json"
                    " FROM ai_scores LIMIT 1"
                ).fetchone()
                reasons = json.loads(row["reason_json"])
                self.assertIn("motion_blur", reasons)
                self.assertIn("composition", reasons)
                self.assertIn("confidence", reasons["motion_blur"])
                self.assertIn("confidence", reasons["composition"])
                self.assertIsNotNone(row["motion_blur_state"])
                self.assertIsNotNone(row["composition_json"])
            finally:
                conn.close()


    def test_aesthetic_hint_experimental(self):
        rng = np.random.default_rng(7)
        gray = rng.integers(60, 200, (240, 320), dtype=np.uint8)
        rgb = np.stack(
            [gray, gray, np.clip(gray.astype(int) + 20, 0, 255)], axis=-1
        ).astype(np.uint8)
        value, reason, confidence = aesthetic_hint(gray, rgb, {"thirds_offset": 0.05})
        self.assertGreaterEqual(value, 0.0)
        self.assertLessEqual(value, 1.0)
        self.assertIn("实验", reason)
        self.assertLess(confidence, 0.6)

        flat = np.full((240, 320), 250, dtype=np.uint8)
        flat_value, _, _ = aesthetic_hint(flat, None, {})
        self.assertLess(flat_value, value)

    def test_aesthetic_dimension_toggle(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "proj"
            root.mkdir()
            src = root / "card1"
            build_shoot(src)
            conn = db.connect(db_path(root))
            try:
                project_id = db.ensure_project(conn, "proj", root)
                import_sources(conn, project_id, [scan_source(src)])
                regroup(conn, project_id, "event")

                db.set_setting(conn, "score_dims", json.dumps({"aesthetic": True}))
                score_project(conn, project_id, cache_dir(root))
                reasons = json.loads(conn.execute(
                    "SELECT reason_json FROM ai_scores LIMIT 1").fetchone()["reason_json"])
                self.assertIn("aesthetic", reasons)
                self.assertIn("*aesthetic", reasons["score"]["formula"])
                self.assertTrue(reasons["aesthetic"]["experimental"])

                db.set_setting(conn, "score_dims", json.dumps({}))
                score_project(conn, project_id, cache_dir(root), force=True)
                reasons = json.loads(conn.execute(
                    "SELECT reason_json FROM ai_scores LIMIT 1").fetchone()["reason_json"])
                self.assertNotIn("aesthetic", reasons)
                self.assertNotIn("*aesthetic", reasons["score"]["formula"])
            finally:
                conn.close()

    def test_learn_weights_from_decisions(self):
        def row(state, clarity=0.0, eye=1.0, duplicate=0.0,
                exposure=1.0, motion=1.0, thirds=1.0):
            return {
                "state": state,
                "eye_state": "open" if eye else "closed",
                "duplicate_of": 1 if duplicate else None,
                "exposure_state": None if exposure else "highlight_clip",
                "motion_blur_state": None if motion else "suspected",
                "composition": {"thirds_offset": 0.05 if thirds else 0.4},
                "reasons": {"clarity": {"z": clarity}},
            }

        base = {"clarity": 0.6, "eye": 0.3, "duplicate": 0.1,
                "exposure": 0.1, "motion_blur": 0.1, "composition": 0.05,
                "aesthetic": 0.05}
        rows = [row("keep", clarity=1.5) for _ in range(5)]
        rows += [row("reject", clarity=-1.5, eye=0.0, duplicate=1.0,
                     exposure=0.0, motion=0.0, thirds=0.0) for _ in range(5)]
        result = _learn_weights(rows, base)
        self.assertTrue(result["ok"])
        for dim in ("clarity", "eye", "duplicate", "exposure",
                    "motion_blur", "composition"):
            self.assertGreater(result["weights"][dim], base[dim])
            self.assertLessEqual(result["weights"][dim], 2.0)
        self.assertGreater(result["confidence"], 0)

        short = _learn_weights(rows[:6], base)
        self.assertFalse(short["ok"])
        self.assertIn("样本不足", short["reason"])

    def test_score_weights_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "proj"
            root.mkdir()
            src = root / "card1"
            build_shoot(src)
            conn = db.connect(db_path(root))
            try:
                project_id = db.ensure_project(conn, "proj", root)
                import_sources(conn, project_id, [scan_source(src)])
                regroup(conn, project_id, "event")
                db.set_setting(conn, "score_weights", json.dumps({
                    "clarity": 1.0, "eye": 0.0, "duplicate": 0.0,
                    "exposure": 0.0, "motion_blur": 0.0, "composition": 0.0,
                }))
                score_project(conn, project_id, cache_dir(root))
                row = conn.execute("SELECT reason_json FROM ai_scores LIMIT 1").fetchone()
                score_reason = json.loads(row["reason_json"])["score"]
                self.assertIn("1.0*clarity_z", score_reason["formula"])
                self.assertEqual(score_reason["weights_version"], "mvp-1")
            finally:
                conn.close()


if __name__ == "__main__":
    unittest.main()
