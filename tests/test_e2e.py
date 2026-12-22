import json
import shutil
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

from photocull import db
from photocull.actions import apply_decisions
from photocull.cli import main
from photocull.config import cache_dir, db_path
from photocull.grouping import load_group_rules, regroup
from photocull.importer import (
    detect_card_relation, estimate_time_offset, import_sources, precheck, scan_source,
)
from photocull.exif import ExifInfo, _read_with_exiftool, read_exif
from photocull.scoring import (
    _af_eye_state, _af_face_state, _af_rectangles, _af_state, _face_eye_points,
    _face_rectangles, group_ranking, score_project,
)
from photocull.xmp import read_xmp, sidecar_path

BASE_TS = datetime(2024, 5, 1, 10, 0, 0).timestamp()


def make_jpeg(path: Path, ts: float, seed: int, model="TestCam", serial="SN123"): 
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 255, (300, 400, 3), dtype=np.uint8)
    exif = Image.Exif()
    exif[36867] = datetime.fromtimestamp(ts).strftime("%Y:%m:%d %H:%M:%S")
    exif[271] = "TestMake"
    exif[272] = model
    exif[42033] = serial
    Image.fromarray(arr).save(path, "JPEG", quality=90, exif=exif)


def build_shoot(folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(5):
        make_jpeg(folder / f"IMG_{i + 1:04d}.JPG", BASE_TS + i, i)
    for i in range(3):
        make_jpeg(folder / f"IMG_{i + 6:04d}.JPG", BASE_TS + 300 + i, 100 + i)


class EndToEndTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "proj"
        self.root.mkdir()
        self.conn = db.connect(db_path(self.root))
        self.project_id = db.ensure_project(self.conn, "proj", self.root)

    def tearDown(self):
        self.conn.close()
        self._tmp.cleanup()

    def test_import_group_score_decide_export(self):
        src = self.root / "card1"
        build_shoot(src)

        scan = scan_source(src)
        self.assertEqual(len(scan.units), 8)
        res = import_sources(self.conn, self.project_id, [scan])
        self.assertEqual(res.imported, 8)

        result = regroup(self.conn, self.project_id, "event")
        self.assertEqual(result["by_type"]["burst"], 2)

        counts = score_project(self.conn, self.project_id, cache_dir(self.root))
        self.assertEqual(counts["scored"], 8)
        self.assertGreaterEqual(counts["photos"], 8)

        group = self.conn.execute(
            "SELECT id FROM groups WHERE project_id = ? AND type = 'burst'"
            " ORDER BY start_ts LIMIT 1", (self.project_id,)
        ).fetchone()
        ranking = group_ranking(self.conn, group["id"])
        self.assertEqual(len(ranking), 5)
        peak = max(ranking, key=lambda r: r["score"])
        self.assertTrue(peak["reasons"].get("clarity", {}).get("reason"))

        rc = main(["--root", str(self.root), "decide", "--group", str(group["id"]),
                   "--state", "keep", "--rating", "5", "--label", "Green"])
        self.assertEqual(rc, 0)

        rc = main(["--root", str(self.root), "export", "--yes"])
        self.assertEqual(rc, 0)

        photos = self.conn.execute(
            "SELECT path FROM photos p JOIN group_members m ON m.photo_id = p.id"
            " WHERE m.group_id = ?", (group["id"],)
        ).fetchall()
        for row in photos:
            xmp = read_xmp(sidecar_path(row["path"]))
            self.assertEqual(xmp.get("rating"), 5)
            self.assertEqual(xmp.get("label"), "Green")

    def test_undo_restores_pending(self):
        src = self.root / "card1"
        build_shoot(src)
        import_sources(self.conn, self.project_id, [scan_source(src)])
        regroup(self.conn, self.project_id, "event")
        group = self.conn.execute(
            "SELECT id FROM groups WHERE project_id = ? AND type='burst'"
            " ORDER BY start_ts LIMIT 1", (self.project_id,)
        ).fetchone()

        main(["--root", str(self.root), "decide", "--group", str(group["id"]),
              "--state", "reject"])
        pending = self.conn.execute(
            "SELECT COUNT(*) c FROM group_members m JOIN decisions d ON d.photo_id = m.photo_id"
            " WHERE m.group_id = ? AND d.state = 'pending'", (group["id"],)
        ).fetchone()["c"]
        self.assertEqual(pending, 0)

        main(["--root", str(self.root), "undo"])
        pending = self.conn.execute(
            "SELECT COUNT(*) c FROM group_members m JOIN decisions d ON d.photo_id = m.photo_id"
            " WHERE m.group_id = ? AND d.state = 'pending'", (group["id"],)
        ).fetchone()["c"]
        self.assertEqual(pending, 5)

    def test_time_offset_cross_correlation(self):
        card_a = self.root / "camA"
        card_b = self.root / "camB"
        build_shoot(card_a)
        card_b.mkdir()
        offsets = [0, 1, 2, 3, 4, 300, 301, 302]
        for i, offset in enumerate(offsets):
            make_jpeg(card_b / f"IMG_{i + 1:04d}.JPG", BASE_TS + offset + 120,
                      200 + i, serial="SN456")

        suggestion = estimate_time_offset(scan_source(card_a), scan_source(card_b))
        self.assertEqual(suggestion.offset_sec, -120)
        self.assertEqual(suggestion.matches, 8)
        self.assertGreaterEqual(suggestion.confidence, 0.6)
        self.assertIn("减少 120 秒", suggestion.reason)

        import io
        from contextlib import redirect_stdout

        output = io.StringIO()
        with redirect_stdout(output):
            rc = main(["--root", str(self.root), "precheck", str(card_a), str(card_b),
                       "--align", "--preset", "event"])
        self.assertEqual(rc, 0)
        self.assertIn("减少 120 秒", output.getvalue())
        self.assertIn("预计分组", output.getvalue())

        with redirect_stdout(output):
            rc = main(["--root", str(self.root), "import", str(card_a), str(card_b),
                       "--align", "--yes"])
        self.assertEqual(rc, 0)
        row = self.conn.execute(
            "SELECT time_offset_sec FROM sources WHERE path = ?", (str(card_b.resolve()),)
        ).fetchone()
        self.assertEqual(row["time_offset_sec"], -120)

    def test_exiftool_maker_flash_metadata_is_explicit_and_preserved(self):
        from unittest.mock import patch

        src = self.root / 'maker-flash.jpg'
        make_jpeg(src, BASE_TS, 1)
        payload = {
            'EXIF:Flash': 1,
            'MakerNotes:ExternalFlashModel': 'Speedlite 600EX',
            'MakerNotes:FlashType': 'External Speedlite',
        }
        with patch('photocull.exif.exiftool_available', return_value=True), \
                patch('photocull.exif.subprocess.run') as run:
            run.return_value.stdout = json.dumps([payload])
            info = read_exif(src)
        self.assertTrue(info.flash_fired)
        self.assertTrue(info.flash_external)
        self.assertEqual(info.flash_type, 'External Speedlite')
        self.assertEqual(json.loads(info.to_json())['maker_flash_raw'], {
            'MakerNotes:ExternalFlashModel': 'Speedlite 600EX',
            'MakerNotes:FlashType': 'External Speedlite',
        })
        self.assertIn('-G1', run.call_args.args[0])

    def test_unknown_flash_remains_null_on_import(self):
        src = self.root / 'flash-state'
        build_shoot(src)
        scan = scan_source(src)
        scan.units[0].info.flash_raw = None
        scan.units[0].info.flash_fired = None
        scan.units[0].info.flash_external = None
        scan.units[1].info.flash_raw = 1
        scan.units[1].info.flash_fired = True
        scan.units[1].info.flash_external = True
        scan.units[1].info.flash_type = 'Speedlite 600EX'
        import_sources(self.conn, self.project_id, [scan])
        rows = self.conn.execute(
            'SELECT has_flash, flash_external, flash_info_reliable, exif_json '
            'FROM photos WHERE project_id=? ORDER BY id', (self.project_id,)).fetchall()
        self.assertIsNone(rows[0]['has_flash'])
        self.assertIsNone(rows[0]['flash_external'])
        self.assertEqual(rows[0]['flash_info_reliable'], 0)
        self.assertEqual(rows[1]['has_flash'], 1)
        self.assertEqual(rows[1]['flash_external'], 1)
        self.assertEqual(json.loads(rows[1]['exif_json'])['flash_type'], 'Speedlite 600EX')

    def test_af_metadata_exiftool_runs_even_when_pillow_reads_timestamp(self):
        from unittest.mock import patch
        src = self.root / 'af.jpg'
        make_jpeg(src, BASE_TS, 1)
        payload = {'AFPointSelected': 'Center', 'AFPointsInFocus': 'Center',
                   'AFPointSelectedCoordinates': {'x': 0.4, 'y': 0.3,
                                                  'width': 0.2, 'height': 0.2,
                                                  'normalized': True}}
        with patch('photocull.exif.exiftool_available', return_value=True), \
                patch('photocull.exif.subprocess.run') as run:
            run.return_value.stdout = json.dumps([payload])
            info = read_exif(src)
        run.assert_called_once()
        data = json.loads(info.to_json())
        self.assertEqual(data['af_point'], 'Center')
        self.assertEqual(data['af_points_in_focus'], 'Center')
        self.assertTrue(data['timestamp_reliable'])
        self.assertEqual(data['af_point_coordinates']['x'], 0.4)

    def test_af_state_and_coordinate_rectangles(self):
        state, reason, confidence = _af_state(json.dumps({
            'af_point': 'Center', 'af_points_in_focus': 'Center'}))
        self.assertEqual(state, 'available')
        self.assertIn('Center', reason)
        self.assertEqual(confidence, 0.5)
        rects = _af_rectangles({'x': 200, 'y': 100, 'width': 400, 'height': 200}, 1000, 500)
        self.assertEqual(rects, [(0.2, 0.2, 0.4, 0.4)])
        self.assertEqual(_af_rectangles('Center', 1000, 500), [])
        self.assertEqual(_af_rectangles({'x': 0.1, 'y': 0.1, 'width': 2, 'height': 2,
                                         'normalized': True}, 100, 100), [])

    def test_af_face_overlap_helpers(self):
        self.assertEqual(_face_rectangles({'bbox': [10, 20, 30, 40]}, 100, 100),
                         [(0.1, 0.2, 0.3, 0.4)])
        self.assertEqual(_face_rectangles('{"bbox": [10, 20, 30, 40]}', 100, 100),
                         [(0.1, 0.2, 0.3, 0.4)])
        self.assertEqual(_face_rectangles({'bbox': [1, 2, 3]}, 100, 100), [])
        self.assertEqual(_face_rectangles(None, 100, 100), [])
        self.assertEqual(_face_rectangles({'bbox': [10, 20, 30, 40]}, 0, 0), [])
        clamped = _face_rectangles({'bbox': [90, 90, 30, 30]}, 100, 100)
        self.assertEqual(len(clamped), 1)
        self.assertAlmostEqual(clamped[0][0], 0.9, places=6)
        self.assertAlmostEqual(clamped[0][2], 0.1, places=6)
        self.assertAlmostEqual(clamped[0][3], 0.1, places=6)

        face = [(0.3, 0.3, 0.4, 0.4)]
        self.assertEqual(
            _af_face_state([(0.45, 0.45, 0.1, 0.1)], face, 'scanned'), ('hit', 1))
        self.assertEqual(
            _af_face_state([(0.9, 0.9, 0.05, 0.05)], face, 'scanned'), ('miss', 0))
        self.assertEqual(
            _af_face_state([(0.45, 0.45, 0.1, 0.1)], [], 'no_face'), ('no_face', 0))
        self.assertEqual(
            _af_face_state([(0.45, 0.45, 0.1, 0.1)], [], None), ('unavailable', 0))
        self.assertEqual(_af_face_state([], face, 'scanned'), ('unavailable', 0))

        landmarks = {'landmarks': [[30, 40], [70, 40], [50, 55], [35, 70], [65, 70]]}
        self.assertEqual(_face_eye_points(landmarks, 100, 100), [(0.3, 0.4), (0.7, 0.4)])
        self.assertEqual(_face_eye_points({'bbox': [10, 20, 30, 40]}, 100, 100), [])
        self.assertEqual(_face_eye_points({'landmarks': [[-1, 40], [70, 40]]}, 100, 100), [(0.7, 0.4)])
        eyes = [(0.3, 0.4), (0.7, 0.4)]
        self.assertEqual(_af_eye_state([(0.2, 0.3, 0.2, 0.2)], eyes), 'hit')
        self.assertEqual(_af_eye_state([(0.8, 0.3, 0.1, 0.2)], eyes), 'miss')
        self.assertEqual(_af_eye_state([], eyes), 'unavailable')

    def test_group_ranking_reports_af_face_hint(self):
        src = self.root / "card1"
        build_shoot(src)
        import_sources(self.conn, self.project_id, [scan_source(src)])
        regroup(self.conn, self.project_id, "event")
        score_project(self.conn, self.project_id, cache_dir(self.root))

        photo = self.conn.execute(
            "SELECT id, preview_cache_path FROM photos ORDER BY id LIMIT 1"
        ).fetchone()
        self.assertTrue(photo["preview_cache_path"])
        with Image.open(photo["preview_cache_path"]) as image:
            width, height = image.size
        self.conn.execute(
            "UPDATE photos SET exif_json = ? WHERE id = ?",
            (json.dumps({
                'af_point': 'Center', 'af_points_in_focus': 'Center',
                'af_point_coordinates': {'x': 0.43, 'y': 0.43, 'width': 0.07,
                                         'height': 0.07, 'normalized': True},
            }), photo["id"]),
        )
        self.conn.execute(
            "INSERT INTO face_clusters(photo_id, bbox_json) VALUES (?,?)",
            (photo["id"], json.dumps({
                'bbox': [int(width * 0.4), int(height * 0.4),
                         int(width * 0.2), int(height * 0.2)],
                'landmarks': [[int(width * 0.45), int(height * 0.45)],
                              [int(width * 0.55), int(height * 0.45)],
                              [int(width * 0.5), int(height * 0.52)],
                              [int(width * 0.46), int(height * 0.6)],
                              [int(width * 0.54), int(height * 0.6)]],
            })),
        )
        self.conn.execute(
            "INSERT INTO photo_face_status(photo_id, state, face_count)"
            " VALUES (?, 'scanned', 1)", (photo["id"],))
        self.conn.commit()

        group_id = self.conn.execute(
            "SELECT m.group_id FROM group_members m JOIN groups g ON g.id = m.group_id"
            " WHERE m.photo_id = ? AND g.type != 'scene'", (photo["id"],)
        ).fetchone()["group_id"]
        record = {r["photo_id"]: r for r in group_ranking(self.conn, group_id)}[photo["id"]]
        self.assertEqual(record["af_face_state"], "hit")
        self.assertEqual(record["af_face_hits"], 1)
        self.assertEqual(len(record["face_rectangles"]), 1)
        self.assertEqual(record["af_eye_state"], "hit")
        self.assertEqual(record["af_eye_hits"], 1)
        self.assertEqual(len(record["eye_points"]), 2)

        self.conn.execute(
            "UPDATE face_clusters SET bbox_json = ? WHERE photo_id = ?",
            (json.dumps({'bbox': [0, 0, int(width * 0.1), int(height * 0.1)]}),
             photo["id"]))
        self.conn.commit()
        record = {r["photo_id"]: r for r in group_ranking(self.conn, group_id)}[photo["id"]]
        self.assertEqual(record["af_face_state"], "miss")

        self.conn.execute("DELETE FROM face_clusters WHERE photo_id = ?", (photo["id"],))
        self.conn.execute(
            "UPDATE photo_face_status SET state = 'no_face', face_count = 0"
            " WHERE photo_id = ?", (photo["id"],))
        self.conn.commit()
        record = {r["photo_id"]: r for r in group_ranking(self.conn, group_id)}[photo["id"]]
        self.assertEqual(record["af_face_state"], "no_face")

    def test_manual_camera_labels_split_same_model_bodies(self):
        scans = []
        for folder_name, seed_offset, label in (
                ('body_a', 0, '机位 A'), ('body_b', 20, '机位 B')):
            source = self.root / folder_name
            source.mkdir()
            for i in range(3):
                image = np.full((40, 40, 3), 30 + seed_offset + i * 20, dtype=np.uint8)
                exif = Image.Exif()
                exif[36867] = datetime.fromtimestamp(BASE_TS + i).strftime('%Y:%m:%d %H:%M:%S')
                exif[272] = 'SameModel'
                Image.fromarray(image).save(source / f'{folder_name}_{i:04d}.JPG', exif=exif)
            scan = scan_source(source)
            self.assertIsNone(scan.camera_serial)
            scan.camera_label = label
            scans.append(scan)

        expected = precheck(scans, 'event')
        self.assertEqual(expected.estimated_scenes, 2)
        self.assertEqual(expected.estimated_bursts, 2)
        result = import_sources(self.conn, self.project_id, scans)
        self.assertEqual(result.imported, 6)
        actual = regroup(self.conn, self.project_id, 'event')
        self.assertEqual(actual['by_type'], expected.estimated_by_type)
        self.assertEqual(self.conn.execute(
            "SELECT COUNT(DISTINCT camera_label) FROM photos WHERE project_id=?",
            (self.project_id,)).fetchone()[0], 2)
        self.assertEqual(self.conn.execute(
            "SELECT COUNT(DISTINCT parent_scene_id) FROM groups"
            " WHERE project_id=? AND type='burst'", (self.project_id,)).fetchone()[0], 2)
        from photocull.scoring import group_ranking
        group_ids = self.conn.execute(
            "SELECT id FROM groups WHERE project_id=? AND type='burst' ORDER BY id",
            (self.project_id,)).fetchall()
        first_rows = group_ranking(self.conn, group_ids[0]['id'],
                                   camera_key='manual:机位 A')
        second_rows = group_ranking(self.conn, group_ids[0]['id'],
                                    camera_key='manual:机位 B')
        self.assertEqual(len(first_rows), 3)
        self.assertEqual(second_rows, [])

    def test_same_camera_backup_label_still_dedupes(self):
        scans = []
        for folder_name in ('card_a', 'card_b'):
            source = self.root / folder_name
            source.mkdir()
            for i in range(3):
                make_jpeg(source / f'IMG_{i + 1:04d}.JPG', BASE_TS + i, i,
                          model='SameModel', serial='')
            scan = scan_source(source)
            scan.camera_label = '同一机身'
            scans.append(scan)
        scans[0].card_role = scans[1].card_role = 'backup'
        result = import_sources(self.conn, self.project_id, scans)
        self.assertEqual(result.imported, 3)
        self.assertEqual(result.duplicates, 3)
        labels = self.conn.execute(
            "SELECT DISTINCT camera_label FROM photos WHERE project_id=?",
            (self.project_id,)).fetchall()
        self.assertEqual([row[0] for row in labels], ['同一机身'])

    def test_camera_label_survives_reimport_and_legacy_db_migration(self):
        source = self.root / 'labeled'
        build_shoot(source)
        scan = scan_source(source)
        scan.camera_label = 'A'
        scan.camera_label_explicit = True
        import_sources(self.conn, self.project_id, [scan])
        rescanned = scan_source(source)
        import_sources(self.conn, self.project_id, [rescanned])
        self.assertEqual(rescanned.camera_label, 'A')

        legacy = Path(self._tmp.name) / 'legacy.sqlite'
        import sqlite3
        old_conn = sqlite3.connect(legacy)
        old_conn.executescript(
            "CREATE TABLE projects(id INTEGER PRIMARY KEY AUTOINCREMENT,"
            " name TEXT NOT NULL, root_path TEXT NOT NULL);"
            "CREATE TABLE photos(id INTEGER PRIMARY KEY AUTOINCREMENT,"
            " project_id INTEGER NOT NULL, path TEXT NOT NULL, timestamp REAL,"
            " camera_serial TEXT, camera_model TEXT);"
            "CREATE TABLE sources(id INTEGER PRIMARY KEY AUTOINCREMENT,"
            " project_id INTEGER NOT NULL, path TEXT NOT NULL, camera_serial TEXT,"
            " camera_model TEXT);"
        )
        old_conn.close()
        migrated = db.connect(legacy)
        try:
            self.assertIn('camera_label', {r['name'] for r in migrated.execute(
                'PRAGMA table_info(photos)')})
            self.assertIn('camera_label', {r['name'] for r in migrated.execute(
                'PRAGMA table_info(sources)')})
        finally:
            migrated.close()

    def test_content_boundaries_match_precheck_and_regroup(self):
        src = self.root / 'content'
        src.mkdir()
        base = np.tile(np.arange(32, dtype=np.uint8) * 7, (32, 1))
        for i, pixels in enumerate((base, base, np.fliplr(base), np.fliplr(base))):
            exif = Image.Exif()
            exif[36867] = datetime.fromtimestamp(BASE_TS + i).strftime('%Y:%m:%d %H:%M:%S')
            exif[272] = 'TestCam'
            exif[42033] = 'CONTENT123'
            Image.fromarray(pixels).save(src / f'IMG_{i + 1:04d}.JPG', exif=exif)
        scan = scan_source(src)
        pc = precheck([scan], 'event')
        self.assertEqual(pc.estimated_scenes, 2)
        self.assertEqual(pc.estimated_bursts, 2)
        import_sources(self.conn, self.project_id, [scan])
        result = regroup(self.conn, self.project_id, 'event')
        self.assertEqual(result['by_type'], pc.estimated_by_type)
        members = self.conn.execute(
            "SELECT g.type, g.id, m.photo_id FROM groups g"
            " JOIN group_members m ON m.group_id = g.id"
            " WHERE g.project_id = ? ORDER BY g.type, g.id, m.position",
            (self.project_id,),
        ).fetchall()
        for kind in ('scene', 'burst'):
            groups = {}
            for row in members:
                if row['type'] == kind:
                    groups.setdefault(row['id'], []).append(row['photo_id'])
            self.assertEqual(list(groups.values()), [[1, 2], [3, 4]])

    def test_precheck_estimates_group_types(self):
        src = self.root / "card1"
        build_shoot(src)
        for i in range(12):
            make_jpeg(src / f"DELAY_{i + 1:04d}.JPG", BASE_TS + 1000 + i * 5,
                      300 + i)
        for i in range(3):
            make_jpeg(src / f"HDR_{i + 1:04d}.JPG", BASE_TS + 2000 + i,
                      400 + i)
        scan = scan_source(src)
        for unit, exposure in zip(scan.units[-3:], [1 / 1000, 1 / 250, 1 / 60]):
            unit.info.exposure_time = exposure

        pc = precheck([scan], "event")
        self.assertEqual(pc.estimated_scenes, 2)
        self.assertEqual(pc.estimated_bursts, 2)
        self.assertEqual(pc.estimated_delays, 1)
        self.assertEqual(pc.estimated_composites, 1)
        self.assertEqual(pc.to_dict()["estimated_by_type"]["hdr"], 1)
        disabled = precheck([scan], "event", {"hdr": False})
        self.assertEqual(disabled.estimated_by_type["hdr"], 0)
        self.assertEqual(disabled.estimated_bursts, 3)

    def test_project_group_rules_match_precheck_and_regroup(self):
        src = self.root / "card1"
        build_shoot(src)
        for i, exposure in enumerate([1 / 1000, 1 / 250, 1 / 60], 1):
            make_jpeg(src / f"HDR_{i:04d}.JPG", BASE_TS + 1000 + i, 500 + i)
        scan = scan_source(src)
        for unit, exposure in zip(scan.units[-3:], [1 / 1000, 1 / 250, 1 / 60]):
            unit.info.exposure_time = exposure
        import_sources(self.conn, self.project_id, [scan])
        db.set_setting(self.conn, "group_rules", json.dumps({"hdr": False}))
        rules = load_group_rules(self.conn, self.project_id)
        self.assertEqual(precheck([scan], "event", rules).estimated_by_type['hdr'], 0)
        result = regroup(self.conn, self.project_id, "event")
        self.assertEqual(result['by_type']['hdr'], 0)
        self.assertGreaterEqual(result['by_type']['burst'], 1)

    def test_confirm_composite_group_requires_explicit_action(self):
        from photocull.grouping import confirm_group, set_group_protected

        src = self.root / "card1"
        build_shoot(src)
        import_sources(self.conn, self.project_id, [scan_source(src)])
        regroup(self.conn, self.project_id, "event")
        photo_ids = [r["id"] for r in self.conn.execute(
            "SELECT id FROM photos WHERE project_id=? ORDER BY timestamp LIMIT 2",
            (self.project_id,))]
        cur = self.conn.execute(
            "INSERT INTO groups(project_id, type, start_ts, end_ts, auto_generated,"
            " confidence, protected) VALUES (?, 'hdr', 0, 1, 1, 0.7, 0)",
            (self.project_id,))
        gid = cur.lastrowid
        self.conn.executemany(
            "INSERT INTO group_members(group_id, photo_id, position) VALUES (?,?,?)",
            [(gid, pid, i) for i, pid in enumerate(photo_ids)])
        self.conn.commit()

        set_group_protected(self.conn, self.project_id, gid, True)
        row = self.conn.execute(
            "SELECT protected, user_confirmed FROM groups WHERE id=?", (gid,)).fetchone()
        self.assertEqual((row["protected"], row["user_confirmed"]), (1, 0))

        self.assertTrue(confirm_group(self.conn, self.project_id, gid))
        row = self.conn.execute(
            "SELECT protected, user_confirmed FROM groups WHERE id=?", (gid,)).fetchone()
        self.assertEqual((row["protected"], row["user_confirmed"]), (1, 1))
        self.assertTrue(confirm_group(self.conn, self.project_id, gid))

        regroup(self.conn, self.project_id, "event")
        row = self.conn.execute(
            "SELECT user_confirmed FROM groups WHERE id=?", (gid,)).fetchone()
        self.assertIsNotNone(row)
        self.assertEqual(row["user_confirmed"], 1)

        burst = self.conn.execute(
            "SELECT id FROM groups WHERE project_id=? AND type='burst' LIMIT 1",
            (self.project_id,)).fetchone()
        with self.assertRaises(ValueError):
            confirm_group(self.conn, self.project_id, burst["id"])
        with self.assertRaises(ValueError):
            confirm_group(self.conn, self.project_id + 999, gid)

    def test_legacy_group_snapshot_without_confirmation_still_restores(self):
        from photocull.grouping import merge_groups, undo_manual_group_op

        src = self.root / "card1"
        build_shoot(src)
        import_sources(self.conn, self.project_id, [scan_source(src)])
        regroup(self.conn, self.project_id, "event")
        group_ids = [r["id"] for r in self.conn.execute(
            "SELECT id FROM groups WHERE project_id=? AND type='burst'"
            " ORDER BY start_ts LIMIT 2", (self.project_id,))]
        merge_groups(self.conn, self.project_id, group_ids)
        row = self.conn.execute(
            "SELECT id, payload_json FROM manual_group_ops WHERE project_id=?"
            " AND op_type='merge'", (self.project_id,)).fetchone()
        payload = json.loads(row["payload_json"])
        for snapshot in payload["snapshots"]:
            snapshot["group"].pop("user_confirmed", None)
        self.conn.execute("UPDATE manual_group_ops SET payload_json=? WHERE id=?",
                          (json.dumps(payload, ensure_ascii=False), row["id"]))
        self.conn.commit()

        result = undo_manual_group_op(self.conn, self.project_id)
        self.assertTrue(result["ok"], result)
        confirmed = [r["user_confirmed"] for r in self.conn.execute(
            "SELECT user_confirmed FROM groups WHERE id IN (?,?)", group_ids)]
        self.assertEqual(confirmed, [0, 0])

    def test_protect_rename_survives_regroup_and_reference_offset(self):
        src = self.root / "card1"
        build_shoot(src)
        import_sources(self.conn, self.project_id, [scan_source(src)])
        regroup(self.conn, self.project_id, "event")
        gid = self.conn.execute(
            "SELECT id FROM groups WHERE project_id = ? AND type = 'burst'"
            " ORDER BY start_ts LIMIT 1", (self.project_id,)
        ).fetchone()["id"]

        self.assertEqual(main(["--root", str(self.root), "protect",
                               "--group", str(gid)]), 0)
        self.assertEqual(main(["--root", str(self.root), "rename",
                               "--group", str(gid), "--name", "迎宾"]), 0)

        regroup(self.conn, self.project_id, "event")
        row = self.conn.execute(
            "SELECT name, protected FROM groups WHERE id = ?", (gid,)
        ).fetchone()
        self.assertEqual(row["protected"], 1)
        self.assertEqual(row["name"], "迎宾")
        members = self.conn.execute(
            "SELECT COUNT(*) c FROM group_members WHERE group_id = ?", (gid,)
        ).fetchone()["c"]
        self.assertEqual(members, 5)

        self.assertEqual(main(["--root", str(self.root), "protect",
                               "--group", str(gid), "--off"]), 0)

        ref = src / "IMG_0002.JPG"
        target = src / "IMG_0001.JPG"
        self.assertEqual(main(["--root", str(self.root), "offset",
                               "--ref-photo", str(ref), "--target-photo", str(target),
                               "--apply", str(src)]), 0)
        row = self.conn.execute(
            "SELECT time_offset_sec FROM sources WHERE path LIKE ?", (str(src) + "%",)
        ).fetchone()
        self.assertEqual(row["time_offset_sec"], 1)

    def test_learn_weights_cli(self):
        src = self.root / "card1"
        build_shoot(src)
        for i in range(4):
            make_jpeg(src / f"EXTRA_{i + 1}.JPG", BASE_TS + 600 + i, 150 + i)
        import_sources(self.conn, self.project_id, [scan_source(src)])
        regroup(self.conn, self.project_id, "event")
        score_project(self.conn, self.project_id, cache_dir(self.root))
        photo_ids = [r["id"] for r in self.conn.execute(
            "SELECT id FROM photos WHERE project_id = ? ORDER BY id",
            (self.project_id,)).fetchall()]
        self.assertGreaterEqual(len(photo_ids), 10)
        apply_decisions(self.conn, self.project_id, photo_ids[:5], "keep")
        apply_decisions(self.conn, self.project_id, photo_ids[5:10], "reject")

        import io
        from contextlib import redirect_stdout

        output = io.StringIO()
        with redirect_stdout(output):
            rc = main(["--root", str(self.root), "learn-weights"])
        self.assertEqual(rc, 0)
        text = output.getvalue()
        self.assertIn("保留 5", text)
        self.assertIn("淘汰 5", text)

        with redirect_stdout(output):
            rc = main(["--root", str(self.root), "learn-weights", "--apply"])
        self.assertEqual(rc, 0)
        weights = json.loads(db.get_setting(self.conn, "score_weights"))
        self.assertIn("aesthetic", weights)
        self.assertIn("clarity", weights)

    def test_log_redaction(self):
        from photocull.config import redact_text

        text = r"读取 C:\Users\alice\photos\IMG_1.JPG 失败，serial=123456789"
        masked = redact_text(text)
        self.assertNotIn("alice", masked)
        self.assertNotIn("123456789", masked)
        self.assertIn("<user>", masked)
        self.assertIn("serial=***", masked)

    def test_raw_jpeg_pairing(self):
        src = self.root / "paired"
        src.mkdir()
        make_jpeg(src / "IMG_0100.JPG", BASE_TS, 7)
        (src / "IMG_0100.CR2").write_bytes(b"fake raw bytes")
        scan = scan_source(src)
        self.assertEqual(len(scan.units), 1)
        self.assertIsNotNone(scan.units[0].pair_path)
        self.assertEqual(scan.units[0].path.suffix.lower(), ".cr2")

        res = import_sources(self.conn, self.project_id, [scan])
        self.assertEqual(res.imported, 1)
        self.assertEqual(res.paired, 1)

    def test_backup_cards_deduped(self):
        card_a = self.root / "cardA"
        card_b = self.root / "cardB"
        build_shoot(card_a)
        shutil.copytree(card_a, card_b)

        scan_a = scan_source(card_a)
        scan_b = scan_source(card_b)
        role, _, _ = detect_card_relation(scan_a, scan_b)
        self.assertEqual(role, "backup")

        res = import_sources(self.conn, self.project_id, [scan_a, scan_b])
        self.assertEqual(res.imported, 8)
        self.assertEqual(res.duplicates, 8)


if __name__ == "__main__":
    unittest.main()
