import json
import os
import shutil
import sqlite3
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timedelta
from io import StringIO
from unittest.mock import patch
from pathlib import Path

import numpy as np
from PIL import Image

from photocull import db
from photocull.config import cache_dir, db_path
from photocull.cli import main
from photocull.grouping import regroup
from photocull.importer import import_sources, scan_source
from photocull.people import (
    ARCFACE_REFERENCE, ArcFaceBackend, FaceDetection, align_face, arcface_similarity_transform,
    apply_auto_names, cluster_project, combined_templates, dbscan_cosine, delete_person,
    forget_global_name, global_memory_path, list_people,
    load_global_templates, merge_people, photo_ids_for_person, remember_global_name,
    rename_global_name, rename_person, undo_auto_names, validate_face_samples,
    validate_name_holdout,
)
from photocull.scoring import group_ranking


class FakeFaceBackend:
    unavailable_reason = ""
    model_version = "fake-color-1"

    def available(self):
        return True

    def detect(self, rgb):
        channels = np.asarray(rgb, dtype=np.float32).mean(axis=(0, 1))
        vector = np.zeros(3, dtype=np.float32)
        vector[int(np.argmax(channels))] = 1.0
        return [FaceDetection((10, 10, 30, 30), vector, 0.9, "测试人脸",
                              tuple(map(tuple, ARCFACE_REFERENCE.tolist())), True)]


class UnavailableBackend:
    unavailable_reason = "测试：模型缺失"

    def available(self):
        return False


class PeopleTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._old_memory_dir = os.environ.get("PHOTOCULL_MEMORY_DIR")
        os.environ["PHOTOCULL_MEMORY_DIR"] = str(Path(self._tmp.name) / "memory")
        self.root = Path(self._tmp.name) / "proj"
        self.src = self.root / "card"
        self.src.mkdir(parents=True)
        base = datetime(2024, 5, 1, 10, 0, 0)
        for index, color in enumerate(((220, 20, 20), (200, 30, 30),
                                       (20, 220, 20), (30, 200, 30))):
            exif = Image.Exif()
            exif[36867] = (base + timedelta(seconds=index)).strftime("%Y:%m:%d %H:%M:%S")
            Image.new("RGB", (120, 100), color).save(
                self.src / f"IMG_{index}.JPG", "JPEG", exif=exif
            )
        self.conn = db.connect(db_path(self.root))
        self.project_id = db.ensure_project(self.conn, "proj", self.root)
        import_sources(self.conn, self.project_id, [scan_source(self.src)])
        regroup(self.conn, self.project_id, "event")

    def tearDown(self):
        self.conn.close()
        if self._old_memory_dir is None:
            os.environ.pop("PHOTOCULL_MEMORY_DIR", None)
        else:
            os.environ["PHOTOCULL_MEMORY_DIR"] = self._old_memory_dir
        self._tmp.cleanup()

    def _second_project(self) -> int:
        root = Path(self._tmp.name) / "proj2"
        shutil.copytree(self.src, root / "card")
        project_id = db.ensure_project(self.conn, "proj2", root)
        import_sources(self.conn, project_id, [scan_source(root / "card")])
        regroup(self.conn, project_id, "event")
        self._second_root = root
        return project_id

    def test_five_point_transform_maps_to_arcface_reference(self):
        landmarks = ARCFACE_REFERENCE * 1.8 + np.array([17.0, -9.0], dtype=np.float32)
        matrix = arcface_similarity_transform(landmarks)
        homogeneous = np.column_stack([landmarks, np.ones(5, dtype=np.float32)])
        mapped = homogeneous @ matrix.T
        np.testing.assert_allclose(mapped, ARCFACE_REFERENCE, atol=1e-3)
        aligned = align_face(np.zeros((240, 240, 3), dtype=np.uint8), landmarks)
        self.assertEqual(aligned.shape, (112, 112, 3))

    def test_explicit_missing_yunet_does_not_silently_fallback(self):
        dummy = self.root / "dummy-arcface.onnx"
        dummy.write_bytes(b"placeholder")
        backend = ArcFaceBackend(dummy, self.root / "missing-yunet.onnx")
        self.assertFalse(backend.available())
        self.assertIn("YuNet", backend.unavailable_reason)

    def test_model_fingerprint_covers_file_and_experimental_preprocessing(self):
        first_model = self.root / "first.onnx"
        second_model = self.root / "second.onnx"
        detector = self.root / "detector.onnx"
        first_model.write_bytes(b"first model")
        second_model.write_bytes(b"second model")
        detector.write_bytes(b"detector")
        with patch("cv2.dnn.readNetFromONNX", return_value=object()), patch(
                "cv2.FaceDetectorYN_create", return_value=object()):
            first = ArcFaceBackend(first_model, detector)
            second = ArcFaceBackend(second_model, detector)
            flipped = ArcFaceBackend(first_model, detector, flip_tta=True)
            rescaled = ArcFaceBackend(first_model, detector, scale_factor=1 / 127.5)
        self.assertTrue(first.available())
        self.assertNotEqual(first.model_version, second.model_version)
        self.assertNotEqual(first.model_version, flipped.model_version)
        self.assertNotEqual(first.model_version, rescaled.model_version)
        self.assertEqual(len(first.arcface_sha256), 64)
        self.assertEqual(len(first.detector_sha256), 64)

    def test_flip_tta_averages_original_and_mirror_embeddings(self):
        import cv2

        class FakeNet:
            def __init__(self):
                self.inputs = []

            def setInput(self, blob):
                self.inputs.append(blob.copy())

            def forward(self):
                vector = [3.0, 0.0] if len(self.inputs) == 1 else [0.0, 3.0]
                return np.array([vector], dtype=np.float32)

        backend = ArcFaceBackend.__new__(ArcFaceBackend)
        backend._cv2 = cv2
        backend._net = FakeNet()
        backend.scale_factor = 1 / 128.0
        backend.flip_tta = True
        vector = backend._embed(np.zeros((112, 112, 3), dtype=np.uint8))
        self.assertEqual(len(backend._net.inputs), 2)
        np.testing.assert_allclose(vector, np.array([2 ** -0.5, 2 ** -0.5]), atol=1e-6)

    def test_dbscan_cosine_keeps_noise_unassigned(self):
        labels = dbscan_cosine([
            np.array([1, 0]), np.array([0.99, 0.01]),
            np.array([0, 1]), np.array([0.01, 0.99]), np.array([-1, 0]),
        ], eps=0.1, min_samples=2)
        self.assertEqual(labels[0], labels[1])
        self.assertEqual(labels[2], labels[3])
        self.assertNotEqual(labels[0], labels[2])
        self.assertEqual(labels[4], -1)

    def test_named_person_restored_after_force_regroup(self):
        cluster_project(
            self.conn, self.project_id, cache_dir(self.root), backend=FakeFaceBackend(),
            eps=0.1, min_samples=2,
        )
        first = list_people(self.conn, self.project_id)[0]
        self.assertTrue(rename_person(self.conn, self.project_id, first["id"], "新娘"))

        again = cluster_project(
            self.conn, self.project_id, cache_dir(self.root), backend=FakeFaceBackend(),
            eps=0.1, min_samples=2, force=True,
        )
        self.assertEqual(again["auto_named"], 1)
        names = [person["name"] for person in list_people(self.conn, self.project_id)]
        self.assertIn("新娘", names)
        self.assertEqual(len(names), 2)

    def test_apply_auto_names_fills_default_names(self):
        cluster_project(
            self.conn, self.project_id, cache_dir(self.root), backend=FakeFaceBackend(),
            eps=0.1, min_samples=2,
        )
        first = list_people(self.conn, self.project_id)[0]
        rename_person(self.conn, self.project_id, first["id"], "新娘")
        self.conn.execute("UPDATE people SET name = '人物 9' WHERE id = ?", (first["id"],))
        self.conn.commit()

        result = apply_auto_names(self.conn, self.project_id)
        self.assertEqual(result["renamed"], 1)
        self.assertEqual(result["names"][0]["name"], "新娘")
        names = [person["name"] for person in list_people(self.conn, self.project_id)]
        self.assertIn("新娘", names)
        self.assertNotIn("人物 9", names)

    def test_rename_merge_and_delete_people(self):
        cluster_project(
            self.conn, self.project_id, cache_dir(self.root), backend=FakeFaceBackend(),
            eps=0.1, min_samples=2,
        )
        first, second = list_people(self.conn, self.project_id)
        self.assertTrue(rename_person(self.conn, self.project_id, first["id"], "  新娘  "))
        self.assertFalse(rename_person(self.conn, self.project_id, first["id"], "   "))
        self.assertFalse(rename_person(self.conn, self.project_id, 99999, "无此人"))
        self.assertEqual(list_people(self.conn, self.project_id)[0]["name"], "新娘")

        merged = merge_people(self.conn, self.project_id, [second["id"]], first["id"])
        self.assertTrue(merged["ok"])
        self.assertEqual(merged["merged"], 1)
        self.assertEqual(merged["moved"], 2)
        people = list_people(self.conn, self.project_id)
        self.assertEqual(len(people), 1)
        self.assertEqual(people[0]["photo_count"], 4)
        self.assertEqual(people[0]["face_count"], 4)

        removed = delete_person(self.conn, self.project_id, first["id"])
        self.assertTrue(removed["ok"])
        self.assertEqual(removed["faces"], 4)
        self.assertEqual(list_people(self.conn, self.project_id), [])
        self.assertEqual(self.conn.execute("SELECT COUNT(*) c FROM photos").fetchone()["c"], 4)

    def test_validation_metrics_and_acceptance(self):
        samples = [
            {"path": self.src / f"IMG_{index}.JPG", "identity": "A" if index < 2 else "B"}
            for index in range(4)
        ]
        result = validate_face_samples(
            FakeFaceBackend(), samples, eps=0.1,
            min_same=0.9, max_different=0.1, min_margin=0.5,
        )
        self.assertTrue(result["passed"])
        self.assertEqual(result["detection_rate"], 1.0)
        self.assertEqual(result["aligned_rate"], 1.0)
        self.assertEqual(result["same_min"], 1.0)
        self.assertEqual(result["different_max"], 0.0)
        self.assertTrue(result["cluster_consistent"])

    def _holdout_samples(self, extra_identity=False):
        directory = self.root / "holdout"
        directory.mkdir()
        samples = []
        identities = [("A", (220, 20, 20)), ("B", (20, 220, 20))]
        if extra_identity:
            identities.append(("C", (20, 20, 220)))
        for identity, color in identities:
            for index in range(3):
                path = directory / f"{identity}_{index}.jpg"
                Image.new("RGB", (120, 100), color).save(path, "JPEG")
                samples.append({"path": path, "identity": identity})
        return directory, samples

    def test_name_holdout_uses_train_centroids_for_unseen_photos(self):
        _directory, samples = self._holdout_samples()
        result = validate_name_holdout(
            FakeFaceBackend(), samples, train_per_identity=2,
            threshold=0.8, min_accuracy=1.0,
        )
        self.assertTrue(result["passed"])
        self.assertEqual(result["identities"], 2)
        self.assertEqual(result["tested"], 2)
        self.assertEqual(result["correct"], 2)
        self.assertEqual(result["wrong"], 0)
        self.assertEqual(result["unassigned"], 0)
        self.assertEqual({item["outcome"] for item in result["results"]}, {"correct"})
        self.assertTrue(all(item["score_margin"] == 1.0 for item in result["results"]))
        self.assertEqual(result["unknown_tested"], 0)

    def test_name_holdout_separates_unknown_rejection_and_false_accepts(self):
        _directory, samples = self._holdout_samples(extra_identity=True)
        rejected = validate_name_holdout(
            FakeFaceBackend(), samples, train_per_identity=2,
            threshold=0.8, min_accuracy=1.0, unknown_identities=1,
        )
        self.assertTrue(rejected["passed"])
        self.assertEqual(rejected["known_identities"], 2)
        self.assertEqual(rejected["unknown_identities"], 1)
        self.assertEqual(rejected["tested"], 2)
        self.assertEqual(rejected["unknown_tested"], 3)
        self.assertEqual(rejected["false_accepted"], 0)
        self.assertEqual({item["outcome"] for item in rejected["unknown_results"]}, {"rejected"})

        accepted = validate_name_holdout(
            FakeFaceBackend(), samples, train_per_identity=2,
            threshold=0.0, min_accuracy=1.0, unknown_identities=1,
        )
        self.assertFalse(accepted["passed"])
        self.assertEqual(accepted["accuracy"], 1.0)
        self.assertEqual(accepted["false_accepted"], 3)
        self.assertEqual(accepted["false_accept_rate"], 1.0)

    def test_name_holdout_high_threshold_leaves_names_unassigned(self):
        _directory, samples = self._holdout_samples()
        result = validate_name_holdout(
            FakeFaceBackend(), samples, train_per_identity=2,
            threshold=1.01, min_accuracy=0.8,
        )
        self.assertFalse(result["passed"])
        self.assertEqual(result["tested"], 2)
        self.assertEqual(result["correct"], 0)
        self.assertEqual(result["wrong"], 0)
        self.assertEqual(result["unassigned"], 2)
        self.assertTrue(all(item["assigned_identity"] is None for item in result["results"]))

    def test_validation_primary_face_prefers_largest_bbox_over_confidence(self):
        backend = FakeFaceBackend()
        small = FaceDetection(
            (0, 0, 20, 20), np.array([1.0, 0.0], dtype=np.float32), 0.99,
            "高置信度背景脸", tuple(map(tuple, ARCFACE_REFERENCE.tolist())), True,
        )
        large = FaceDetection(
            (100, 100, 40, 50), np.array([0.0, 1.0], dtype=np.float32), 0.7,
            "画面主脸", tuple(map(tuple, ARCFACE_REFERENCE.tolist())), True,
        )
        backend.detect = lambda _rgb: [small, large]
        result = validate_face_samples(
            backend, [{"path": self.src / "IMG_0.JPG", "identity": "A"}],
        )
        self.assertEqual(result["samples"][0]["face_count"], 2)
        self.assertEqual(result["samples"][0]["confidence"], 0.7)

    def test_people_validate_names_cli_writes_json_report(self):
        directory, samples = self._holdout_samples()
        manifest = directory / "manifest.json"
        manifest.write_text(json.dumps({
            "description": "测试独立留出验收",
            "samples": [{"path": item["path"].name, "identity": item["identity"]}
                        for item in samples],
        }, ensure_ascii=False), encoding="utf-8")
        model = directory / "arcface.onnx"
        detector = directory / "yunet.onnx"
        model.write_bytes(b"fake arcface")
        detector.write_bytes(b"fake yunet")
        output_path = directory / "report.json"
        output = StringIO()
        with patch("photocull.cli.ArcFaceBackend", return_value=FakeFaceBackend()) as backend_type:
            with redirect_stdout(output):
                rc = main([
                    "--root", str(self.root), "people-validate-names",
                    "--manifest", str(manifest), "--model", str(model),
                    "--detector-model", str(detector), "--output", str(output_path),
                    "--scale-factor", str(1 / 127.5), "--flip-tta",
                ])
        backend_type.assert_called_once_with(
            str(model), str(detector), scale_factor=1 / 127.5, flip_tta=True,
        )
        self.assertEqual(rc, 0)
        self.assertIn("准确率 100%", output.getvalue())
        report = json.loads(output_path.read_text(encoding="utf-8"))
        self.assertTrue(report["passed"])
        self.assertEqual(report["tested"], 2)
        self.assertEqual(report["correct"], 2)
        self.assertEqual(report["description"], "测试独立留出验收")
        self.assertEqual(len(report["arcface_sha256"]), 64)
        self.assertEqual(len(report["detector_sha256"]), 64)

    def test_cluster_incremental_and_person_filter(self):
        result = cluster_project(
            self.conn, self.project_id, cache_dir(self.root), backend=FakeFaceBackend(),
            eps=0.1, min_samples=2,
        )
        self.assertEqual(result["state"], "ok")
        self.assertEqual(result["faces"], 4)
        self.assertEqual(result["people"], 2)
        people = list_people(self.conn, self.project_id)
        self.assertEqual([p["photo_count"] for p in people], [2, 2])
        original_ids = {p["id"] for p in people}

        group = self.conn.execute(
            "SELECT id FROM groups WHERE project_id = ? AND type != 'scene' LIMIT 1",
            (self.project_id,),
        ).fetchone()
        for person in people:
            photo_ids = photo_ids_for_person(self.conn, self.project_id, person["id"])
            self.assertEqual(len(photo_ids), 2)
            ranking = group_ranking(self.conn, group["id"], person_id=person["id"])
            self.assertEqual({r["photo_id"] for r in ranking}, photo_ids)

        again = cluster_project(
            self.conn, self.project_id, cache_dir(self.root), backend=FakeFaceBackend(),
            eps=0.1, min_samples=2,
        )
        self.assertEqual(again["scanned"], 0)
        self.assertEqual({p["id"] for p in list_people(self.conn, self.project_id)}, original_ids)

    def test_people_cli_lists_saved_clusters(self):
        cluster_project(
            self.conn, self.project_id, cache_dir(self.root), backend=FakeFaceBackend(),
            eps=0.1, min_samples=2,
        )
        output = StringIO()
        with redirect_stdout(output):
            rc = main(["--root", str(self.root), "people", "--list"])
        self.assertEqual(rc, 0)
        self.assertIn("人物 1", output.getvalue())
        self.assertIn("2 张照片", output.getvalue())

    def test_people_cli_auto_name(self):
        cluster_project(
            self.conn, self.project_id, cache_dir(self.root), backend=FakeFaceBackend(),
            eps=0.1, min_samples=2,
        )
        first = list_people(self.conn, self.project_id)[0]
        rename_person(self.conn, self.project_id, first["id"], "新娘")
        self.conn.execute("UPDATE people SET name = '人物 9' WHERE id = ?", (first["id"],))
        self.conn.commit()
        output = StringIO()
        with redirect_stdout(output):
            rc = main(["--root", str(self.root), "people", "--auto-name"])
        self.assertEqual(rc, 0)
        self.assertIn("新娘", output.getvalue())

    def test_cross_project_name_reuse(self):
        cluster_project(
            self.conn, self.project_id, cache_dir(self.root), backend=FakeFaceBackend(),
            eps=0.1, min_samples=2,
        )
        first = list_people(self.conn, self.project_id)[0]
        self.assertTrue(rename_person(self.conn, self.project_id, first["id"], "新娘"))
        self.assertIn("新娘", [t["name"] for t in load_global_templates()])

        project2 = self._second_project()
        result = cluster_project(
            self.conn, project2, cache_dir(self._second_root),
            backend=FakeFaceBackend(), eps=0.1, min_samples=2,
        )
        self.assertEqual(result["auto_named"], 1)
        self.assertIn("新娘", [p["name"] for p in list_people(self.conn, project2)])

    def test_global_memory_can_be_disabled(self):
        cluster_project(
            self.conn, self.project_id, cache_dir(self.root), backend=FakeFaceBackend(),
            eps=0.1, min_samples=2,
        )
        first = list_people(self.conn, self.project_id)[0]
        rename_person(self.conn, self.project_id, first["id"], "新娘")
        db.set_setting(self.conn, "name_memory_global", "0")

        project2 = self._second_project()
        result = cluster_project(
            self.conn, project2, cache_dir(self._second_root),
            backend=FakeFaceBackend(), eps=0.1, min_samples=2,
        )
        self.assertEqual(result["auto_named"], 0)
        self.assertNotIn("新娘", [p["name"] for p in list_people(self.conn, project2)])

    def test_rename_global_name_rejects_conflicts(self):
        remember_global_name("新娘", np.array([1.0, 0.0], dtype=np.float32), 3)
        remember_global_name("新郎", np.array([0.0, 1.0], dtype=np.float32), 2)

        self.assertTrue(rename_global_name("新娘", "阿May"))
        templates = {template["name"]: template for template in load_global_templates()}
        self.assertIn("阿May", templates)
        self.assertNotIn("新娘", templates)
        self.assertEqual(templates["阿May"]["sample_count"], 3)

        self.assertFalse(rename_global_name("阿May", "新郎"))
        self.assertFalse(rename_global_name("阿May", "人物 3"))
        self.assertFalse(rename_global_name("不存在", "某人"))

    def test_r50_global_threshold_only_applies_to_validated_fingerprint(self):
        from photocull.people import R50_NAME_FINGERPRINT, global_name_threshold

        for fingerprint, expected in [
            (R50_NAME_FINGERPRINT, 0.55),
            (R50_NAME_FINGERPRINT.replace("tta-0", "tta-1"), 0.62),
            (R50_NAME_FINGERPRINT.replace("0.0078125", "0.007843137255"), 0.62),
            (R50_NAME_FINGERPRINT.replace("8f2383e4dd3c", "another-yunet"), 0.62),
            ("fake-color-1", 0.62), ("", 0.62),
        ]:
            with self.subTest(fingerprint=fingerprint):
                self.assertEqual(global_name_threshold(fingerprint), expected)

    def test_r50_threshold_in_cluster_and_manual_auto_name(self):
        from photocull.people import R50_NAME_FINGERPRINT

        for fingerprint, score, expected in [
            (R50_NAME_FINGERPRINT, 0.58, 1),
            (R50_NAME_FINGERPRINT, 0.54, 0),
            ("fake-color-1", 0.58, 0),
            ("fake-color-1", 0.63, 1),
        ]:
            with self.subTest(fingerprint=fingerprint, score=score):
                self.conn.execute("DELETE FROM person_templates")
                self.conn.execute("DELETE FROM people")
                self.conn.execute("DELETE FROM face_clusters")
                self.conn.commit()
                vector = np.array([score, 0.0, (1 - score ** 2) ** 0.5], dtype=np.float32)
                remember_global_name("阈值测试", vector, 2, fingerprint)
                backend = FakeFaceBackend()
                backend.model_version = fingerprint
                result = cluster_project(
                    self.conn, self.project_id, cache_dir(self.root), backend=backend,
                    force=True, eps=0.1, min_samples=2,
                )
                self.assertEqual(result["auto_named"], expected)
                self.conn.execute("DELETE FROM person_templates")
                self.conn.execute("UPDATE people SET name = '人物 ' || id")
                self.conn.commit()
                self.assertEqual(apply_auto_names(self.conn, self.project_id)["renamed"], expected)

    def test_global_memory_isolated_by_model_fingerprint(self):
        remember_global_name("新娘", np.array([1.0, 0.0], dtype=np.float32), 3, "model-a")
        remember_global_name("新娘", np.array([0.0, 1.0], dtype=np.float32), 4, "model-b")
        self.assertEqual(len(load_global_templates()), 2)
        only_a = load_global_templates("model-a")
        self.assertEqual([(t["name"], t["sample_count"]) for t in only_a], [("新娘", 3)])
        self.assertEqual(load_global_templates("model-c"), [])

        self.assertTrue(rename_global_name("新娘", "阿May"))
        self.assertEqual({t["name"] for t in load_global_templates()}, {"阿May"})
        self.assertTrue(forget_global_name("阿May"))
        self.assertEqual(load_global_templates(), [])

    def test_templates_isolated_by_model_fingerprint(self):
        cluster_project(
            self.conn, self.project_id, cache_dir(self.root), backend=FakeFaceBackend(),
            eps=0.1, min_samples=2,
        )
        self.assertEqual(db.get_setting(self.conn, "people_model_fingerprint"), "fake-color-1")
        first = list_people(self.conn, self.project_id)[0]
        self.assertTrue(rename_person(self.conn, self.project_id, first["id"], "新娘"))
        self.assertIn("新娘", [t["name"] for t in combined_templates(self.conn, self.project_id)])
        stored = self.conn.execute(
            "SELECT model_fingerprint FROM person_templates WHERE project_id = ?",
            (self.project_id,),
        ).fetchall()
        self.assertEqual({row["model_fingerprint"] for row in stored}, {"fake-color-1"})

        db.set_setting(self.conn, "people_model_fingerprint", "other-backbone")
        self.assertEqual(combined_templates(self.conn, self.project_id), [])
        self.conn.execute("UPDATE people SET name = '人物 9' WHERE id = ?", (first["id"],))
        self.conn.commit()
        self.assertEqual(apply_auto_names(self.conn, self.project_id)["renamed"], 0)

        db.set_setting(self.conn, "people_model_fingerprint", "fake-color-1")
        self.assertEqual(apply_auto_names(self.conn, self.project_id)["renamed"], 1)

    def test_legacy_templates_without_fingerprint_are_inert(self):
        db.set_setting(self.conn, "name_memory_global", "0")
        cluster_project(
            self.conn, self.project_id, cache_dir(self.root), backend=FakeFaceBackend(),
            eps=0.1, min_samples=2,
        )
        first = list_people(self.conn, self.project_id)[0]
        rename_person(self.conn, self.project_id, first["id"], "新娘")
        self.conn.execute(
            "UPDATE person_templates SET model_fingerprint = '' WHERE project_id = ?",
            (self.project_id,),
        )
        self.conn.commit()
        self.assertEqual(combined_templates(self.conn, self.project_id), [])

    def test_project_schema_migration_adds_model_fingerprint(self):
        path = Path(self._tmp.name) / "legacy.sqlite"
        legacy = sqlite3.connect(path)
        legacy.executescript(
            "CREATE TABLE projects ("
            " id INTEGER PRIMARY KEY AUTOINCREMENT,"
            " name TEXT NOT NULL, root_path TEXT NOT NULL);"
            "INSERT INTO projects(id, name, root_path) VALUES (1, 'legacy', 'x');"
            "CREATE TABLE person_templates ("
            " id INTEGER PRIMARY KEY AUTOINCREMENT,"
            " project_id INTEGER NOT NULL,"
            " name TEXT NOT NULL,"
            " centroid_blob BLOB NOT NULL,"
            " sample_count INTEGER NOT NULL DEFAULT 0,"
            " updated_at TEXT NOT NULL DEFAULT (datetime('now','localtime')),"
            " UNIQUE(project_id, name));"
        )
        legacy.execute(
            "INSERT INTO person_templates(project_id, name, centroid_blob, sample_count)"
            " VALUES (1, '新娘', ?, 3)",
            (np.array([1.0, 0.0], dtype=np.float32).tobytes(),),
        )
        legacy.commit()
        legacy.close()

        conn = db.connect(path)
        try:
            columns = {row["name"] for row in conn.execute("PRAGMA table_info(person_templates)")}
            self.assertIn("model_fingerprint", columns)
            row = conn.execute("SELECT name, model_fingerprint FROM person_templates").fetchone()
            self.assertEqual((row["name"], row["model_fingerprint"]), ("新娘", ""))
            conn.execute(
                "INSERT INTO person_templates(project_id, name, model_fingerprint,"
                " centroid_blob, sample_count) VALUES (1, '新娘', 'model-b', ?, 1)",
                (np.array([0.0, 1.0], dtype=np.float32).tobytes(),),
            )
            conn.commit()
            self.assertEqual(
                conn.execute("SELECT COUNT(*) c FROM person_templates").fetchone()["c"], 2)
        finally:
            conn.close()

    def test_global_memory_migration_keeps_legacy_rows(self):
        path = global_memory_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        legacy = sqlite3.connect(path)
        legacy.executescript(
            "CREATE TABLE face_name_memory ("
            " name TEXT PRIMARY KEY,"
            " centroid_blob BLOB NOT NULL,"
            " sample_count INTEGER NOT NULL DEFAULT 0,"
            " updated_at TEXT NOT NULL DEFAULT (datetime('now','localtime')));"
        )
        legacy.execute(
            "INSERT INTO face_name_memory(name, centroid_blob, sample_count)"
            " VALUES ('新娘', ?, 2)",
            (np.array([1.0, 0.0], dtype=np.float32).tobytes(),),
        )
        legacy.commit()
        legacy.close()

        rows = load_global_templates()
        self.assertEqual([(r["name"], r["model_fingerprint"]) for r in rows], [("新娘", "")])
        self.assertEqual(load_global_templates("model-b"), [])
        remember_global_name("新娘", np.array([0.0, 1.0], dtype=np.float32), 4, "model-b")
        self.assertEqual(len(load_global_templates()), 2)
        self.assertEqual(load_global_templates("model-b")[0]["sample_count"], 4)

    def test_cli_memory_list_and_forget(self):
        cluster_project(
            self.conn, self.project_id, cache_dir(self.root), backend=FakeFaceBackend(),
            eps=0.1, min_samples=2,
        )
        first = list_people(self.conn, self.project_id)[0]
        rename_person(self.conn, self.project_id, first["id"], "新娘")

        output = StringIO()
        with redirect_stdout(output):
            rc = main(["--root", str(self.root), "people", "--memory-list"])
        self.assertEqual(rc, 0)
        self.assertIn("新娘", output.getvalue())

        output = StringIO()
        with redirect_stdout(output):
            rc = main(["--root", str(self.root), "people", "--memory-forget", "新娘"])
        self.assertEqual(rc, 0)
        self.assertEqual(load_global_templates(), [])

    def test_undo_auto_names_restores_previous_names(self):
        cluster_project(
            self.conn, self.project_id, cache_dir(self.root), backend=FakeFaceBackend(),
            eps=0.1, min_samples=2,
        )
        first = list_people(self.conn, self.project_id)[0]
        rename_person(self.conn, self.project_id, first["id"], "新娘")
        self.conn.execute("UPDATE people SET name = '人物 9' WHERE id = ?", (first["id"],))
        self.conn.commit()

        result = apply_auto_names(self.conn, self.project_id)
        self.assertEqual(result["renamed"], 1)
        undo = undo_auto_names(self.conn, self.project_id)
        self.assertEqual(undo["reverted"], 1)
        self.assertEqual(undo["names"], ["人物 9"])
        names = [p["name"] for p in list_people(self.conn, self.project_id)]
        self.assertIn("人物 9", names)
        self.assertNotIn("新娘", names)
        self.assertEqual(undo_auto_names(self.conn, self.project_id)["reverted"], 0)

    def test_undo_auto_names_keeps_manual_renames(self):
        cluster_project(
            self.conn, self.project_id, cache_dir(self.root), backend=FakeFaceBackend(),
            eps=0.1, min_samples=2,
        )
        first = list_people(self.conn, self.project_id)[0]
        rename_person(self.conn, self.project_id, first["id"], "新娘")
        self.conn.execute("UPDATE people SET name = '人物 9' WHERE id = ?", (first["id"],))
        self.conn.commit()
        apply_auto_names(self.conn, self.project_id)
        rename_person(self.conn, self.project_id, first["id"], "丈母娘")

        undo = undo_auto_names(self.conn, self.project_id)
        self.assertEqual(undo["reverted"], 0)
        names = [p["name"] for p in list_people(self.conn, self.project_id)]
        self.assertIn("丈母娘", names)

    def test_undo_auto_names_across_projects_keeps_global_memory(self):
        cluster_project(
            self.conn, self.project_id, cache_dir(self.root), backend=FakeFaceBackend(),
            eps=0.1, min_samples=2,
        )
        first = list_people(self.conn, self.project_id)[0]
        rename_person(self.conn, self.project_id, first["id"], "新娘")

        project2 = self._second_project()
        cluster_project(
            self.conn, project2, cache_dir(self._second_root),
            backend=FakeFaceBackend(), eps=0.1, min_samples=2,
        )
        undo = undo_auto_names(self.conn, project2)
        self.assertEqual(undo["reverted"], 1)
        names = [p["name"] for p in list_people(self.conn, project2)]
        self.assertNotIn("新娘", names)
        self.assertTrue(all(name.startswith("人物 ") for name in names))
        self.assertIn("新娘", [t["name"] for t in load_global_templates()])

    def test_cli_undo_auto_name(self):
        cluster_project(
            self.conn, self.project_id, cache_dir(self.root), backend=FakeFaceBackend(),
            eps=0.1, min_samples=2,
        )
        first = list_people(self.conn, self.project_id)[0]
        rename_person(self.conn, self.project_id, first["id"], "新娘")
        self.conn.execute("UPDATE people SET name = '人物 9' WHERE id = ?", (first["id"],))
        self.conn.commit()
        apply_auto_names(self.conn, self.project_id)

        output = StringIO()
        with redirect_stdout(output):
            rc = main(["--root", str(self.root), "people", "--undo-auto-name"])
        self.assertEqual(rc, 0)
        self.assertIn("已撤销", output.getvalue())
        self.assertNotIn("新娘", [p["name"] for p in list_people(self.conn, self.project_id)])

    def test_missing_model_degrades_without_faces(self):
        result = cluster_project(
            self.conn, self.project_id, cache_dir(self.root), backend=UnavailableBackend()
        )
        self.assertEqual(result["state"], "unavailable")
        self.assertIn("模型缺失", result["reason"])
        self.assertEqual(list_people(self.conn, self.project_id), [])
        self.assertIn("unavailable", db.get_setting(self.conn, "people_status"))


if __name__ == "__main__":
    unittest.main()
