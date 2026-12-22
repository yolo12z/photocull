import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QMessageBox
    HAS_QT = True
except ImportError:
    HAS_QT = False

from photocull import db
from photocull.config import db_path
from photocull.grouping import regroup
from photocull.importer import import_sources, scan_source
import numpy as np

from photocull.people import list_people
from photocull.scoring import score_project
from photocull.config import cache_dir
from tests.test_e2e import build_shoot


@unittest.skipUnless(HAS_QT, "PySide6 未安装")
class GuiSmokeTest(unittest.TestCase):
    app = None

    def setUp(self):
        if GuiSmokeTest.app is None:
            GuiSmokeTest.app = QApplication.instance() or QApplication([])
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "proj"
        self.root.mkdir()
        src = self.root / "card1"
        build_shoot(src)

        conn = db.connect(db_path(self.root))
        project_id = db.ensure_project(conn, "proj", self.root)
        import_sources(conn, project_id, [scan_source(src)])
        regroup(conn, project_id, "event")
        score_project(conn, project_id, cache_dir(self.root))
        conn.close()

        from photocull.gui.main_window import MainWindow
        self.window = MainWindow(self.root)
        self.window.show()
        page = self.window.compare_page
        if page._preview_worker:
            page._preview_worker.wait(5000)
        self.app.processEvents()

    def tearDown(self):
        self.window.close()
        self.app.processEvents()
        self._tmp.cleanup()

    def test_group_decision_progress_tracks_complete_group(self):
        from photocull.actions import apply_decisions

        page = self.window.compare_page
        conn = self.window.conn
        group_id = page.group_id
        total = conn.execute(
            "SELECT COUNT(*) AS n FROM group_members WHERE group_id=?", (group_id,)
        ).fetchone()["n"]
        self.assertGreaterEqual(total, 3)
        self.assertEqual(page.progress_bar.maximum(), total)
        self.assertEqual(page.progress_bar.value(), 0)
        self.assertEqual(page.progress_bar.text(), f"已决策 0/{total}")

        photo_ids = [row["photo_id"] for row in page.rows[:2]]
        apply_decisions(conn, self.window.project_id, [photo_ids[0]], "keep")
        page._reload_states()
        self.assertEqual(page.progress_bar.value(), 1)
        self.assertEqual(page.progress_bar.text(), f"已决策 1/{total}")

        page.issue_filter.setCurrentIndex(page.issue_filter.findData("peak"))
        self.app.processEvents()
        self.assertEqual(page.progress_bar.value(), 1)
        self.assertEqual(page.progress_bar.maximum(), total)
        page.issue_filter.setCurrentIndex(page.issue_filter.findData(None))
        apply_decisions(conn, self.window.project_id, [photo_ids[1]], "reject")
        page._reload_states()
        self.assertEqual(page.progress_bar.value(), 2)

        page._undo()
        self.assertEqual(page.progress_bar.value(), 1)
        page._redo()
        self.assertEqual(page.progress_bar.value(), 2)

        page.load_group(0)
        self.assertEqual(page.progress_bar.value(), 0)
        self.assertEqual(page.progress_bar.maximum(), max(
            1, conn.execute("SELECT COUNT(*) AS n FROM photos WHERE project_id=? AND NOT EXISTS "
                            "(SELECT 1 FROM group_members gm JOIN groups g ON g.id=gm.group_id "
                            "WHERE gm.photo_id=photos.id AND g.type!='scene')",
                            (self.window.project_id,)).fetchone()["n"]))
        page.load_group(group_id)

    def test_ungrouped_pool_and_pending_filter(self):
        from photocull.grouping import list_ungrouped
        from photocull.actions import apply_decisions
        page = self.window.compare_page
        conn = self.window.conn
        project = self.window.project_id
        ids = [r['photo_id'] for r in page.rows[:2]]
        conn.execute(
            "DELETE FROM group_members WHERE photo_id IN (?,?) AND group_id IN"
            " (SELECT id FROM groups WHERE type != 'scene')", ids)
        conn.commit()
        self.assertTrue(set(ids).issubset(list_ungrouped(conn, project)))
        page.refresh_groups(0)
        self.assertEqual(page.group_id, 0)
        self.assertTrue(set(ids).issubset({r['photo_id'] for r in page.rows}))
        self.assertFalse(page.btn_protect.isEnabled())
        apply_decisions(conn, project, [ids[0]], 'keep')
        page.decision_filter.setCurrentIndex(1)
        self.assertNotIn(ids[0], {r['photo_id'] for r in page.rows})
        self.assertIn(ids[1], {r['photo_id'] for r in page.rows})
        page.sort_combo.setCurrentIndex(1)
        self.assertEqual([r['position'] for r in page.rows],
                         sorted(r['position'] for r in page.rows))
        page.decision_filter.setCurrentIndex(0)
        self.assertIn(ids[0], {r['photo_id'] for r in page.rows})
        for row in page.rows:
            self.assertIn('duplicate_of', row)
            self.assertIn('af_state', row)
        page.sort_combo.setCurrentIndex(0)
        self.assertEqual([r['score'] for r in page.rows],
                         sorted((r['score'] for r in page.rows), reverse=True))
        page.load_group(0)
        photo_id = page.rows[0]['photo_id']
        conn.execute('UPDATE ai_scores SET duplicate_of = ?, af_state = ? WHERE photo_id = ?',
                     (ids[1], 'unavailable', photo_id))
        conn.commit()
        page.load_group(0)
        row = next(r for r in page.rows if r['photo_id'] == photo_id)
        self.assertIn('疑似重复', page._badge_text(row))
        self.assertIn('对焦信息缺失', page._badge_text(row))

    def test_issue_filter_narrows_display_only(self):
        page = self.window.compare_page
        conn = self.window.conn
        ids = [row["photo_id"] for row in page.rows]
        self.assertGreaterEqual(len(ids), 3)
        conn.execute("UPDATE ai_scores SET eye_state='unavailable', duplicate_of=NULL,"
                     " exposure_state='ok'")
        conn.execute("UPDATE ai_scores SET eye_state='closed' WHERE photo_id=?", (ids[0],))
        conn.execute("UPDATE ai_scores SET duplicate_of=? WHERE photo_id=?", (ids[0], ids[1]))
        conn.execute("UPDATE ai_scores SET exposure_state='both' WHERE photo_id=?", (ids[2],))
        conn.commit()
        page.load_group(page.group_id)
        self.app.processEvents()
        peak = page.peak_id
        decisions = [tuple(r) for r in conn.execute(
            "SELECT photo_id, state, rating FROM decisions ORDER BY photo_id")]

        def select(issue):
            index = page.issue_filter.findData(issue)
            self.assertGreaterEqual(index, 0)
            page.issue_filter.setCurrentIndex(index)
            self.app.processEvents()

        select("peak")
        self.assertEqual([row["photo_id"] for row in page.rows], [peak])
        select("closed_eyes")
        self.assertEqual([row["photo_id"] for row in page.rows], [ids[0]])
        select("duplicate")
        self.assertEqual([row["photo_id"] for row in page.rows], [ids[1]])
        select("exposure")
        self.assertEqual([row["photo_id"] for row in page.rows], [ids[2]])
        select("af")
        self.assertEqual(page.rows, [])
        select(None)
        self.assertEqual({row["photo_id"] for row in page.rows}, set(ids))
        self.assertEqual([tuple(r) for r in conn.execute(
            "SELECT photo_id, state, rating FROM decisions ORDER BY photo_id")], decisions)

        from PIL import Image
        preview = conn.execute("SELECT preview_cache_path FROM photos WHERE id=?",
                               (ids[1],)).fetchone()["preview_cache_path"]
        with Image.open(preview) as image:
            width, height = image.size
        conn.execute("UPDATE photos SET exif_json=? WHERE id=?", (json.dumps({
            "af_point": "Center", "af_points_in_focus": "Center",
            "af_point_coordinates": {"x": 0.4, "y": 0.4, "width": 0.1,
                                     "height": 0.1, "normalized": True},
        }), ids[1]))
        conn.execute("INSERT INTO face_clusters(photo_id, bbox_json) VALUES (?,?)",
                     (ids[1], json.dumps({"bbox": [0, 0, int(width * 0.1),
                                                   int(height * 0.1)]})))
        conn.commit()
        page.load_group(page.group_id)
        select("af")
        self.assertEqual([row["photo_id"] for row in page.rows], [ids[1]])
        conn.execute("DELETE FROM face_clusters WHERE photo_id=?", (ids[1],))
        conn.commit()
        page.load_group(page.group_id)
        select("af")
        self.assertEqual(page.rows, [])

    def test_issue_filter_persists_across_groups(self):
        page = self.window.compare_page
        conn = self.window.conn
        group_ids = [page.group_combo.itemData(i) for i in range(page.group_combo.count())
                     if page.group_combo.itemData(i)]
        self.assertGreaterEqual(len(group_ids), 2)
        other = next(gid for gid in group_ids if gid != page.group_id)
        target = conn.execute(
            "SELECT photo_id FROM group_members WHERE group_id=? ORDER BY position LIMIT 1",
            (other,)).fetchone()["photo_id"]
        conn.execute("UPDATE ai_scores SET eye_state='unavailable'")
        conn.execute("UPDATE ai_scores SET eye_state='closed' WHERE photo_id=?", (target,))
        conn.commit()
        page.issue_filter.setCurrentIndex(page.issue_filter.findData("closed_eyes"))
        self.app.processEvents()
        self.assertEqual(page.rows, [])
        index = page.group_combo.findData(other)
        self.assertGreaterEqual(index, 0)
        page.group_combo.setCurrentIndex(index)
        self.app.processEvents()
        self.assertEqual(page.group_id, other)
        self.assertEqual(page.issue_filter.currentData(), "closed_eyes")
        self.assertEqual([row["photo_id"] for row in page.rows], [target])

    def test_af_rectangles_reach_compare_view(self):
        page = self.window.compare_page
        row = dict(page.rows[0])
        row['af_rectangles'] = [(0.2, 0.3, 0.1, 0.15)]
        page.compare_rows[0] = row
        page._paint_panels()
        self.assertEqual(page.panels[0].view._af_rects, [(0.2, 0.3, 0.1, 0.15)])
        page.panels[0].view.set_af_rectangles([])
        self.assertEqual(page.panels[0].view._af_rects, [])

    def test_face_box_overlay_and_toggle(self):
        from PySide6.QtGui import QImage, QPainter, QPixmap
        page = self.window.compare_page
        row = dict(page.rows[0])
        row.update({'face_rectangles': [(0.1, 0.2, 0.3, 0.4)], 'eye_state': 'closed'})
        page.compare_rows[0] = row
        page._paint_panels()
        panel = page.panels[0]
        self.assertEqual(panel.view._face_rects, [(0.1, 0.2, 0.3, 0.4)])
        self.assertTrue(panel.view._face_closed)
        self.assertTrue(panel.view.face_visible())

        panel.view.load_pixmap(QPixmap(40, 30))
        image = QImage(80, 60, QImage.Format_RGB32)
        image.fill(0)
        painter = QPainter(image)
        panel.view.render(painter)
        painter.end()

        page.btn_face.setChecked(False)
        self.assertFalse(panel.view.face_visible())
        page.btn_face.setChecked(True)
        self.assertTrue(panel.view.face_visible())

        row.update({'eye_state': 'open'})
        page._paint_panels()
        self.assertFalse(panel.view._face_closed)
        row.update({'face_rectangles': []})
        page._paint_panels()
        self.assertEqual(panel.view._face_rects, [])

    def test_af_coordinate_display_and_toggle(self):
        from PySide6.QtGui import QImage, QPainter, QPixmap
        page = self.window.compare_page
        row = dict(page.rows[0])
        row.update({
            'af_state': 'available', 'af_point': 'Center',
            'af_points_in_focus': 'Center',
            'af_rectangles': [(0.2, 0.3, 0.1, 0.15), (0.6, 0.5, 0.2, 0.2)],
        })
        page.compare_rows[0] = row
        page._paint_panels()
        panel = page.panels[0]
        self.assertIn('对焦框 2', panel.badge.text())
        self.assertIn('Center', panel.badge.text())
        self.assertNotIn('对焦点坐标不可用', panel.caption.text())
        tooltip = panel.view.toolTip()
        self.assertIn('x=0.200', tooltip)
        self.assertIn('0–1', tooltip)

        panel.view.load_pixmap(QPixmap(40, 30))
        image = QImage(80, 60, QImage.Format_RGB32)
        image.fill(0)
        painter = QPainter(image)
        panel.view.render(painter)
        painter.end()

        page.btn_af.setChecked(False)
        self.assertFalse(panel.view.af_visible())
        page.btn_af.setChecked(True)
        self.assertTrue(panel.view.af_visible())

        row.update({'af_rectangles': [], 'af_point': 'Center',
                    'af_points_in_focus': 'Center'})
        page._paint_panels()
        self.assertIn('对焦点坐标不可用', panel.caption.text())
        self.assertIn('未提供对焦框坐标', panel.view.toolTip())
        self.assertIn('相机对焦点：Center', panel.badge.text())

    def test_af_display_helpers_edge_cases(self):
        page = self.window.compare_page
        for label in (None, '', 'Unknown', 'unknown', 'Not set', 'None'):
            self.assertIsNone(page._af_label({'af_point': label,
                                              'af_points_in_focus': label}))
        self.assertIsNone(page._af_label({}))
        self.assertEqual(
            page._af_label({'af_point': 'Right', 'af_points_in_focus': 'Center'}),
            'Center')

        self.assertEqual(
            page._af_badge({'af_state': 'available', 'af_point': 'Center',
                            'af_rectangles': [(0.1, 0.1, 0.2, 0.2)] * 2}),
            '相机对焦点：Center · 对焦框 2')
        self.assertEqual(
            page._af_badge({'af_state': 'available',
                            'af_rectangles': [(0.1, 0.1, 0.2, 0.2)]}),
            '对焦框 1')
        self.assertEqual(
            page._af_badge({'af_state': 'available', 'af_point': 'Center'}),
            '相机对焦点：Center')
        self.assertEqual(page._af_badge({'af_state': 'unavailable'}), '对焦信息缺失')
        self.assertEqual(
            page._af_badge({'af_state': 'available', 'af_point': 'Unknown'}), '')

        self.assertEqual(
            page._af_caption_suffix({'af_point': 'Center'}), '对焦点坐标不可用')
        self.assertEqual(
            page._af_caption_suffix({'af_point': 'Center',
                                     'af_rectangles': [(0.1, 0.1, 0.2, 0.2)]}), '')
        self.assertEqual(page._af_caption_suffix({}), '')

        tooltip = page._af_tooltip({
            'af_point': 'Center',
            'af_rectangles': [(0.2, 0.3, 0.1, 0.15), (0.6, 0.5, 0.2, 0.2)]})
        self.assertIn('x=0.200', tooltip)
        self.assertIn('#2', tooltip)
        self.assertIn('0–1', tooltip)
        self.assertIn('未提供对焦框坐标',
                      page._af_tooltip({'af_point': 'Center'}))
        self.assertEqual(page._af_tooltip({}), '')

        self.assertEqual(page._af_face_text({'af_face_state': 'hit'}), '对焦点命中人脸')
        self.assertEqual(page._af_face_text({'af_face_state': 'miss'}), '对焦点偏离人脸')
        self.assertEqual(page._af_face_text({'af_face_state': 'no_face'}), '画面未检测到人脸')
        self.assertEqual(page._af_face_text({'af_face_state': 'unavailable'}), '')
        self.assertEqual(page._af_face_text({'af_eye_state': 'hit'}), '对焦框覆盖眼部')
        self.assertEqual(page._af_face_text({'af_eye_state': 'miss'}), '对焦框未覆盖检测到的眼部')
        self.assertIn('对焦框覆盖眼部', page._badge_text(
            {'photo_id': -1, 'state': 'pending', 'af_eye_state': 'hit'}))
        self.assertIn('对焦框覆盖检测到的眼部关键点', page._af_tooltip({
            'af_point': 'Center', 'af_eye_state': 'hit',
            'af_rectangles': [(0.2, 0.3, 0.1, 0.15)]}))
        self.assertIn('检测到眼部关键点，但对焦框未覆盖', page._af_tooltip({
            'af_point': 'Center', 'eye_points': [(0.7, 0.7)],
            'af_rectangles': [(0.2, 0.3, 0.1, 0.15)]}))
        self.assertIn('对焦点命中人脸', page._badge_text(
            {'photo_id': -1, 'state': 'pending', 'af_face_state': 'hit'}))
        hit_tooltip = page._af_tooltip({
            'af_point': 'Center', 'af_face_state': 'hit',
            'af_rectangles': [(0.2, 0.3, 0.1, 0.15)]})
        self.assertIn('对焦点中心落在人脸框内', hit_tooltip)
        miss_tooltip = page._af_tooltip({
            'af_point': 'Center', 'af_face_state': 'miss',
            'af_rectangles': [(0.2, 0.3, 0.1, 0.15)]})
        self.assertIn('对焦点中心不在任何人脸框内', miss_tooltip)
        self.assertIn('缺少人脸聚类结果', page._af_tooltip({
            'af_point': 'Center', 'af_face_state': 'unavailable',
            'af_rectangles': [(0.2, 0.3, 0.1, 0.15)]}))

    def test_af_overlay_render_only_when_visible(self):
        from PySide6.QtGui import QColor, QImage, QPainter, QPixmap
        from photocull.gui.compare_page import SyncImageView

        view = SyncImageView()
        view.resize(200, 160)
        view.show()
        self.app.processEvents()

        def yellow_count() -> int:
            image = QImage(view.viewport().size(), QImage.Format_RGB32)
            image.fill(0)
            painter = QPainter(image)
            view.render(painter)
            painter.end()
            count = 0
            for y in range(image.height()):
                for x in range(image.width()):
                    color = QColor(image.pixel(x, y))
                    if (color.red() > 180 and color.green() > 120
                            and color.blue() < 120):
                        count += 1
            return count

        # 没有图像时不绘制
        view.set_af_rectangles([(0.2, 0.2, 0.4, 0.4)])
        self.assertEqual(yellow_count(), 0)

        pixmap = QPixmap(120, 90)
        pixmap.fill(QColor('black'))
        view.load_pixmap(pixmap)
        self.assertGreater(yellow_count(), 0)

        # 关闭叠加后不再绘制，重新开启恢复
        view.set_af_visible(False)
        self.assertEqual(yellow_count(), 0)
        view.set_af_visible(True)
        self.assertGreater(yellow_count(), 0)

        # 多框同样绘制（含序号），清空后不绘制
        view.set_af_rectangles([(0.1, 0.1, 0.2, 0.2), (0.6, 0.6, 0.2, 0.2)])
        self.assertGreater(yellow_count(), 0)
        view.set_af_rectangles([])
        self.assertEqual(yellow_count(), 0)
        view.close()

    def test_decision_undo_redo_with_pending_filter(self):
        page = self.window.compare_page
        photo_id = page.compare_rows[page.active_index]['photo_id']
        page.decision_filter.setCurrentIndex(1)
        page._decide('keep')
        self.assertNotIn(photo_id, {r['photo_id'] for r in page.rows})
        page._undo()
        self.assertIn(photo_id, {r['photo_id'] for r in page.rows})
        page._redo()
        self.assertNotIn(photo_id, {r['photo_id'] for r in page.rows})
        row = self.window.conn.execute('SELECT state FROM decisions WHERE photo_id = ?',
                                       (photo_id,)).fetchone()
        self.assertEqual(row['state'], 'keep')

    def test_pinned_reference_survives_candidate_switch_and_filter(self):
        from PySide6.QtCore import Qt
        from photocull.actions import apply_decisions
        page = self.window.compare_page
        reference_id = page.compare_rows[page.active_index]['photo_id']
        page.btn_reference.click()
        self.assertEqual(page.reference_id, reference_id)
        self.assertEqual(page.compare_rows[0]['photo_id'], reference_id)
        page._activate_panel(0)
        item = next(page.strip.item(i) for i in range(page.strip.count())
                    if page.strip.item(i).data(Qt.UserRole) != reference_id)
        candidate = item.data(Qt.UserRole)
        page._on_strip_clicked(item)
        self.assertEqual(page.compare_rows[0]['photo_id'], reference_id)
        self.assertEqual(page.compare_rows[1]['photo_id'], candidate)
        page.layout_combo.setCurrentIndex(0)
        self.assertEqual(page.compare_rows[0]['photo_id'], reference_id)
        apply_decisions(self.window.conn, self.window.project_id, [reference_id], 'keep')
        page.decision_filter.setCurrentIndex(1)
        self.assertIn(reference_id, {r['photo_id'] for r in page.rows})
        page._activate_panel(1)
        with patch.object(page, '_full_pixmap', wraps=page._full_pixmap) as full:
            page._toggle_blink()
            self.assertEqual(full.call_args_list[0].args[0]['photo_id'], reference_id)
            page._stop_blink()
        self.assertEqual(page._session()['reference_id'], reference_id)
        page.btn_reference.click()
        self.assertIsNone(page.reference_id)
        self.assertNotIn(reference_id, {r['photo_id'] for r in page.rows})

    def test_split_merge_preserves_members_decisions_and_protection(self):
        page = self.window.compare_page
        conn = self.window.conn
        old_group = page.group_id
        original = [r['photo_id'] for r in conn.execute(
            'SELECT photo_id FROM group_members WHERE group_id=? ORDER BY position', (old_group,))]
        before = [tuple(r) for r in conn.execute('SELECT * FROM decisions ORDER BY photo_id')]
        page.compare_rows[page.active_index] = next(r for r in page.rows
                                                    if r['photo_id'] == original[2])
        with patch('photocull.gui.compare_page.QMessageBox.question', return_value=QMessageBox.Yes):
            page._split_current_group()
        second = page.group_id
        parts = conn.execute("SELECT id,name,protected FROM groups WHERE type='manual' ORDER BY id").fetchall()
        self.assertEqual(len(parts), 2)
        self.assertTrue(parts[0]['name'].endswith(' A'))
        self.assertTrue(parts[1]['name'].endswith(' B'))
        self.assertTrue(all(r['protected'] for r in parts))
        self.assertEqual([r['photo_id'] for r in page.rows if r['photo_id'] in original],
                         [r['photo_id'] for r in page.rows])
        first = parts[0]['id']
        choices = conn.execute("SELECT id,name,type FROM groups WHERE project_id=? AND type!='scene'"
                               ' AND id!=? ORDER BY start_ts,id',
                               (self.window.project_id, second)).fetchall()
        choice = next(r for r in choices if r['id'] == first)
        label = f"#{first} {choice['name']}"
        with patch('photocull.gui.compare_page.QInputDialog.getItem', return_value=(label, True)), \
                patch('photocull.gui.compare_page.QMessageBox.question', return_value=QMessageBox.Yes):
            page._merge_current_group()
        merged = [r['photo_id'] for r in conn.execute(
            'SELECT photo_id FROM group_members WHERE group_id=? ORDER BY position', (page.group_id,))]
        self.assertEqual(merged, original)
        self.assertEqual(before, [tuple(r) for r in conn.execute('SELECT * FROM decisions ORDER BY photo_id')])
        regroup(conn, self.window.project_id, 'event')
        self.assertEqual(conn.execute('SELECT COUNT(*) FROM group_members WHERE group_id=?',
                                      (page.group_id,)).fetchone()[0], len(original))

    def test_group_history_undo_redo_and_conflict(self):
        from photocull.grouping import split_group, merge_groups, rename_group, undo_manual_group_op
        page = self.window.compare_page
        conn = self.window.conn
        project = self.window.project_id
        original_id = page.group_id
        original = dict(conn.execute('SELECT * FROM groups WHERE id=?', (original_id,)).fetchone())
        members = [tuple(r) for r in conn.execute(
            'SELECT photo_id,position FROM group_members WHERE group_id=? ORDER BY position',
            (original_id,))]
        first, second = split_group(conn, project, original_id, 2)
        merged = merge_groups(conn, project, [first, second])
        decisions = [tuple(r) for r in conn.execute('SELECT * FROM decisions ORDER BY photo_id')]
        page._undo_group_op()
        self.assertEqual(page.group_id, first)
        self.assertIsNone(conn.execute('SELECT id FROM groups WHERE id=?', (merged,)).fetchone())
        page._undo_group_op()
        self.assertEqual(dict(conn.execute('SELECT * FROM groups WHERE id=?', (original_id,)).fetchone()), original)
        self.assertEqual([tuple(r) for r in conn.execute(
            'SELECT photo_id,position FROM group_members WHERE group_id=? ORDER BY position',
            (original_id,))], members)
        page._redo_group_op()
        page._redo_group_op()
        self.assertEqual(page.group_id, merged)
        self.assertEqual(decisions, [tuple(r) for r in conn.execute('SELECT * FROM decisions ORDER BY photo_id')])
        rename_group(conn, project, merged, '人工修改')
        result = undo_manual_group_op(conn, project)
        self.assertFalse(result['ok'])
        self.assertEqual(conn.execute('SELECT name FROM groups WHERE id=?', (merged,)).fetchone()['name'], '人工修改')

    def test_group_history_legacy_and_new_branch(self):
        from photocull.grouping import split_group, undo_manual_group_op, redo_manual_group_op
        conn = self.window.conn
        project = self.window.project_id
        group_id = self.window.compare_page.group_id
        first, second = split_group(conn, project, group_id, 2)
        self.assertTrue(undo_manual_group_op(conn, project)['ok'])
        split_group(conn, project, group_id, 1)
        self.assertFalse(redo_manual_group_op(conn, project)['ok'])
        conn.execute('INSERT INTO manual_group_ops(project_id,op_type,payload_json) VALUES (?,?,?)',
                     (project, 'split', '{"old_group": 1, "new_groups": [2, 3]}'))
        conn.commit()
        before = [tuple(r) for r in conn.execute('SELECT * FROM groups ORDER BY id')]
        self.assertFalse(undo_manual_group_op(conn, project)['ok'])
        self.assertEqual(before, [tuple(r) for r in conn.execute('SELECT * FROM groups ORDER BY id')])

    def test_split_rejects_first_frame_and_cross_project_groups(self):
        from photocull.grouping import split_group, merge_groups
        page = self.window.compare_page
        conn = self.window.conn
        first = min(page.rows, key=lambda r:r['position'])
        page.compare_rows[page.active_index] = first
        with patch('photocull.gui.compare_page.QMessageBox.information') as info:
            page._split_current_group()
        info.assert_called_once()
        with self.assertRaises(ValueError):
            split_group(conn, self.window.project_id + 1, page.group_id, 1)
        with self.assertRaises(ValueError):
            merge_groups(conn, self.window.project_id + 1, [page.group_id, 99999])

    def test_pages_and_group_loaded(self):
        self.assertEqual(self.window.tabs.count(), 2)
        self.assertGreaterEqual(self.window.compare_page.group_combo.count(), 2)
        self.assertEqual(len(self.window.compare_page.rows), 5)
        self.assertEqual(len(self.window.compare_page.panels), 3)

    def test_sync_zoom_propagates(self):
        page = self.window.compare_page
        first, second = page.panels[0], page.panels[1]
        first.view.view_changed.emit(2.0, first.view.center_point())
        self.app.processEvents()
        self.assertAlmostEqual(second.view.current_scale(), 2.0, places=2)

        page._set_sync_enabled(False)
        original_scale = second.view.current_scale()
        first.view.view_changed.emit(3.0, first.view.center_point())
        self.app.processEvents()
        self.assertFalse(page._sync_enabled)
        self.assertAlmostEqual(second.view.current_scale(), original_scale, places=2)

        page._set_sync_enabled(True)
        first.view.view_changed.emit(2.5, first.view.center_point())
        self.app.processEvents()
        self.assertTrue(page._sync_enabled)
        self.assertAlmostEqual(second.view.current_scale(), 2.5, places=2)

    def test_compare_set_temporarily_shows_four_candidates(self):
        page = self.window.compare_page
        page.layout_combo.setCurrentIndex(page.layout_combo.findData(2))
        self.assertEqual(len(page.compare_rows), 2)
        page._toggle_compare_set(True)
        self.assertTrue(page._compare_set_active)
        self.assertEqual(page.layout_combo.currentData(), 4)
        self.assertEqual(len(page.compare_rows), 4)

        page._toggle_compare_set(False)
        self.assertFalse(page._compare_set_active)
        self.assertEqual(page.layout_combo.currentData(), 2)
        self.assertEqual(len(page.compare_rows), 2)

        page._toggle_compare_set(True)
        page.layout_combo.setCurrentIndex(page.layout_combo.findData(3))
        self.assertFalse(page._compare_set_active)
        self.assertFalse(page.btn_compare_set.isChecked())

    def test_compare_shortcuts_and_reference_frame(self):
        from PySide6.QtGui import QShortcut
        page = self.window.compare_page
        shortcuts = {shortcut.key().toString(): shortcut
                     for shortcut in page.findChildren(QShortcut)}
        reference = page.rows[-1]['photo_id']
        page.reference_id = reference
        page.layout_combo.setCurrentIndex(page.layout_combo.findData(2))
        shortcuts['C'].activated.emit()
        self.assertEqual(page.compare_rows[0]['photo_id'], reference)
        self.assertEqual(len(page.compare_rows), 4)
        shortcuts['C'].activated.emit()
        self.assertEqual(page.layout_combo.currentData(), 2)
        self.assertEqual(page.compare_rows[0]['photo_id'], reference)
        shortcuts['Z'].activated.emit()
        self.assertFalse(page.btn_sync.isChecked())
        shortcuts['Z'].activated.emit()
        self.assertTrue(page.btn_sync.isChecked())

    def test_decision_updates_strip(self):
        page = self.window.compare_page
        page._decide("reject")
        self.app.processEvents()
        state = page.compare_rows[page.active_index]["state"]
        self.assertEqual(state, "reject")
        self.assertIn("✗", page.strip.item(page.active_index).text())

    def test_one_to_one_and_blink(self):
        page = self.window.compare_page
        page._toggle_one_to_one()
        self.app.processEvents()
        self.assertTrue(page._one_to_one)
        self.assertAlmostEqual(page.panels[0].view.current_scale(), 1.0, places=2)

        page._toggle_one_to_one()
        self.app.processEvents()
        self.assertFalse(page._one_to_one)

        page._toggle_blink()
        self.app.processEvents()
        self.assertTrue(page._blink_active)
        page._blink_tick()
        self.app.processEvents()
        page._stop_blink()
        self.app.processEvents()
        self.assertFalse(page._blink_active)

    def test_people_dialog_rename_and_merge(self):
        from photocull.gui.people_dialog import PeopleDialog

        conn = self.window.conn
        photo_ids = [row["photo_id"] for row in self.window.compare_page.rows]
        people = []
        for name, ids in (("甲", photo_ids[:2]), ("乙", photo_ids[2:4])):
            person_id = conn.execute(
                "INSERT INTO people(project_id, name) VALUES (?, ?)",
                (self.window.project_id, name),
            ).lastrowid
            conn.executemany(
                "INSERT INTO face_clusters(person_id, photo_id, bbox_json) VALUES (?,?,?)",
                [(person_id, photo_id, "{}") for photo_id in ids],
            )
            people.append(person_id)
        conn.commit()

        dialog = PeopleDialog(conn, self.window.project_id)
        self.assertEqual(dialog.person_list.count(), 2)
        dialog.person_list.item(0).setSelected(True)
        dialog._sync_buttons()
        with patch("photocull.gui.people_dialog.QInputDialog.getText",
                   return_value=("新娘", True)):
            dialog._rename()
        self.assertIn("新娘", [person["name"] for person in list_people(conn, self.window.project_id)])
        dialog.global_check.setChecked(False)
        self.assertEqual(db.get_setting(conn, "name_memory_global"), "0")
        with patch("photocull.gui.people_dialog.QMessageBox.information") as info:
            dialog._undo_auto()
        self.assertIn("没有可撤销", info.call_args[0][2])
        dialog.close()

    def test_memory_dialog_rename_and_clear(self):
        from photocull.gui.memory_dialog import MemoryDialog
        from photocull.people import load_global_templates, remember_global_name

        memory_dir = str(Path(self._tmp.name) / "memory")
        with patch.dict(os.environ, {"PHOTOCULL_MEMORY_DIR": memory_dir}):
            remember_global_name("新娘", np.array([1.0, 0.0], dtype=np.float32), 2)
            remember_global_name("伴娘", np.array([0.0, 1.0], dtype=np.float32), 1)
            dialog = MemoryDialog()
            self.assertEqual(dialog.name_list.count(), 2)
            self.assertIn("存储位置", dialog.path_label.text())
            dialog.name_list.item(0).setSelected(True)
            dialog._sync_buttons()
            with patch("photocull.gui.memory_dialog.QInputDialog.getText",
                       return_value=("阿May", True)):
                dialog._rename()
            self.assertIn("阿May", [t["name"] for t in load_global_templates()])
            with patch("photocull.gui.memory_dialog.QMessageBox.question",
                       return_value=QMessageBox.Yes), \
                    patch("photocull.gui.memory_dialog.QMessageBox.information"):
                dialog._clear()
            self.assertEqual(load_global_templates(), [])
            self.assertEqual(dialog.name_list.count(), 1)
            dialog.close()

    def test_people_filter_limits_current_group(self):
        page = self.window.compare_page
        photo_ids = [row["photo_id"] for row in page.rows[:2]]
        cur = self.window.conn.execute(
            "INSERT INTO people(project_id, name) VALUES (?, ?)",
            (self.window.project_id, "新娘"),
        )
        person_id = cur.lastrowid
        self.window.conn.executemany(
            "INSERT INTO face_clusters(person_id, photo_id, bbox_json) VALUES (?,?,?)",
            [(person_id, photo_id, "{}") for photo_id in photo_ids],
        )
        self.window.conn.commit()
        page._refresh_people()
        page.person_combo.setCurrentIndex(1)
        self.app.processEvents()
        self.assertEqual({row["photo_id"] for row in page.rows}, set(photo_ids))
        page.person_combo.setCurrentIndex(0)
        self.app.processEvents()
        self.assertEqual(len(page.rows), 5)

    def test_camera_filter_groups_ungrouped_and_restore(self):
        page = self.window.compare_page
        conn = self.window.conn
        photo_ids = [row['id'] for row in conn.execute(
            "SELECT id FROM photos WHERE project_id=? ORDER BY id", (self.window.project_id,))]
        self.assertGreaterEqual(len(photo_ids), 5)
        conn.executemany(
            "UPDATE photos SET camera_model=?, camera_serial=? WHERE id=?",
            [("Body A", "A-001", photo_id) if index < 3 else
             ("Body B", "B-001", photo_id)
             for index, photo_id in enumerate(photo_ids)])
        conn.execute("DELETE FROM group_members WHERE photo_id=?", (photo_ids[0],))
        conn.commit()
        page.refresh_groups()
        camera_index = page.camera_combo.findData("B-001")
        self.assertGreaterEqual(camera_index, 0)
        page.camera_combo.setCurrentIndex(camera_index)
        self.app.processEvents()
        self.assertEqual(page.camera_key, "B-001")
        self.assertTrue(page.rows)
        self.assertTrue(all(row['photo_id'] in photo_ids[3:] for row in page.rows))
        self.assertNotIn(0, [page.group_combo.itemData(i)
                             for i in range(page.group_combo.count())])
        from PySide6.QtGui import QShortcut
        shortcuts = {shortcut.key().toString(): shortcut
                     for shortcut in page.findChildren(QShortcut)}
        shortcut = shortcuts.get('Return') or shortcuts['Enter']
        shortcut.activated.emit()
        self.app.processEvents()
        self.assertIn(page.group_id, [page.group_combo.itemData(i)
                                      for i in range(page.group_combo.count())])
        page.camera_combo.setCurrentIndex(page.camera_combo.findData(None))
        self.app.processEvents()
        self.assertIsNone(page.camera_key)
        self.assertTrue(page.group_combo.count() > 0)
        page.refresh_groups(0)
        self.assertTrue(page.rows)

    def test_enter_without_unfinished_group_keeps_selection(self):
        from PySide6.QtGui import QShortcut
        page = self.window.compare_page
        self.window.conn.execute(
            "UPDATE decisions SET state='keep' WHERE photo_id IN "
            "(SELECT id FROM photos WHERE project_id=?)", (self.window.project_id,))
        self.window.conn.commit()
        selected = page.group_id
        shortcuts = {shortcut.key().toString(): shortcut
                     for shortcut in page.findChildren(QShortcut)}
        with patch('photocull.gui.compare_page.QMessageBox.information') as information:
            (shortcuts.get('Return') or shortcuts['Enter']).activated.emit()
        self.assertEqual(page.group_id, selected)
        information.assert_called_once()

    def test_scene_timeline_tracks_filters_and_group_selection(self):
        page = self.window.compare_page
        conn = self.window.conn
        first_scene = conn.execute(
            "SELECT id FROM groups WHERE project_id=? AND type='scene' "
            "ORDER BY start_ts LIMIT 1", (self.window.project_id,)).fetchone()
        self.assertIsNotNone(first_scene)
        scene_id = first_scene['id']
        rows = conn.execute(
            "SELECT id FROM groups WHERE parent_scene_id=? AND type!='scene' "
            "ORDER BY start_ts, id", (scene_id,)).fetchall()
        self.assertTrue(rows)
        group_id = rows[0]['id']

        page.refresh_groups(group_id)
        self.assertIn(scene_id, page.timeline.scene_items)
        self.assertIn(group_id, page.timeline.group_items)
        self.assertEqual(page.timeline._current_group_id, group_id)
        self.assertFalse(page.timeline_ungrouped.isVisible())

        page.timeline.group_selected.emit(group_id)
        self.assertEqual(page.group_id, group_id)
        self.assertEqual(page.group_combo.currentData(), group_id)

        page.timeline.scene_selected.emit(scene_id)
        self.assertEqual(page.group_id, group_id)
        self.assertEqual(page.group_combo.currentData(), group_id)

        page._rename_group = lambda: None
        conn.execute("UPDATE groups SET name='场景验收' WHERE id=?", (scene_id,))
        conn.commit()
        page.refresh_groups(group_id)
        self.assertIn('场景验收', page.timeline.scene_items[scene_id].toolTip())

    def test_timeline_scene_rename_persists_and_refreshes_title(self):
        page = self.window.compare_page
        conn = self.window.conn
        scene_id = conn.execute(
            "SELECT id FROM groups WHERE project_id=? AND type='scene' LIMIT 1",
            (self.window.project_id,)).fetchone()['id']
        page.refresh_groups()
        with patch('photocull.gui.compare_page.QInputDialog.getText',
                   return_value=('命名场景', True)):
            page._rename_scene_from_timeline(scene_id)
        self.assertEqual(conn.execute(
            "SELECT name FROM groups WHERE id=?", (scene_id,)).fetchone()['name'], '命名场景')
        self.assertIn('命名场景', page.timeline.scene_items[scene_id].toolTip())

        with patch('photocull.gui.compare_page.QInputDialog.getText',
                   return_value=('', True)):
            page._rename_scene_from_timeline(scene_id)
        self.assertIsNone(conn.execute(
            "SELECT name FROM groups WHERE id=?", (scene_id,)).fetchone()['name'])
        self.assertNotIn(f'场景 #{scene_id} · 命名场景',
                         page.timeline.scene_items[scene_id].toolTip())

    def test_timeline_scene_rename_cancel_preserves_name(self):
        page = self.window.compare_page
        conn = self.window.conn
        scene_id = conn.execute(
            "SELECT id FROM groups WHERE project_id=? AND type='scene' LIMIT 1",
            (self.window.project_id,)).fetchone()['id']
        conn.execute("UPDATE groups SET name='Keep name' WHERE id=?", (scene_id,))
        conn.commit()
        with patch('photocull.gui.compare_page.QInputDialog.getText',
                   return_value=('Changed', False)):
            page._rename_scene_from_timeline(scene_id)
        self.assertEqual(conn.execute(
            "SELECT name FROM groups WHERE id=?", (scene_id,)).fetchone()['name'], 'Keep name')

    def test_scene_timeline_respects_camera_filter_and_ungrouped_entry(self):
        page = self.window.compare_page
        self.window.tabs.setCurrentWidget(page)
        self.app.processEvents()
        conn = self.window.conn
        project = self.window.project_id
        photo_ids = [row['id'] for row in conn.execute(
            "SELECT id FROM photos WHERE project_id=? ORDER BY id", (project,))]
        conn.executemany(
            "UPDATE photos SET camera_model=?, camera_serial=?, camera_label=? WHERE id=?",
            [('Body A', 'A-001', '机位 A', pid) if i < 3 else
             ('Body B', 'B-001', '机位 B', pid) for i, pid in enumerate(photo_ids)])
        conn.execute(
            "DELETE FROM group_members WHERE photo_id=? AND group_id IN "
            "(SELECT id FROM groups WHERE type!='scene')", (photo_ids[0],))
        conn.commit()
        page.camera_combo.setCurrentIndex(page.camera_combo.findData(None))
        page.camera_key = None
        page.refresh_groups()
        self.assertTrue(page.timeline_ungrouped.isVisible())
        page.camera_combo.setCurrentIndex(page.camera_combo.findData('manual:机位 B'))
        self.app.processEvents()
        for scene in page.timeline.scene_items.values():
            scene_id = scene.data(1)
            scene_ids = {row['photo_id'] for row in conn.execute(
                "SELECT photo_id FROM group_members WHERE group_id=?", (scene_id,))}
            self.assertTrue(scene_ids.intersection(set(photo_ids[3:])))
        self.assertFalse(page.timeline_ungrouped.isVisible())

    def test_report_button_exists(self):
        self.assertTrue(self.window.compare_page.btn_report.isEnabled())
        self.assertTrue(self.window.compare_page.btn_export_xmp.isEnabled())
        self.assertTrue(self.window.compare_page.btn_export_lightroom.isEnabled())

    def test_lightroom_export_generates_plugin_and_translates_button(self):
        page = self.window.compare_page
        from photocull.actions import apply_decisions
        from photocull.xmp import export_lightroom_plugin
        with patch("photocull.gui.compare_page.QMessageBox.information") as information:
            page._export_lightroom()
        self.assertIn("没有已决策照片", information.call_args.args[2])
        apply_decisions(page.conn, page.project_id, [page.rows[0]['photo_id']], 'reject')
        with patch("photocull.gui.compare_page.export_lightroom_plugin",
                   wraps=export_lightroom_plugin) as exporter, \
                patch("photocull.gui.compare_page.QMessageBox.information") as information:
            page._export_lightroom()
        exporter.assert_called_once_with(page.conn, page.project_id, page.root)
        plugins = list((page.root / '.cullcache' / 'lightroom').glob('*/PhotoCull.lrplugin'))
        self.assertEqual(len(plugins), 1)
        self.assertTrue((plugins[0] / 'Apply.lua').exists())
        self.assertIn(str(plugins[0]), information.call_args.args[2])
        self.window.language_combo.setCurrentIndex(1)
        self.app.processEvents()
        self.assertEqual(page.btn_export_lightroom.text(), "Export Lightroom decisions")
        self.window.language_combo.setCurrentIndex(0)
        self.app.processEvents()

    def test_xmp_export_precheck_and_strategy(self):
        from photocull.actions import apply_decisions
        from photocull.xmp import read_xmp

        page = self.window.compare_page
        conn = self.window.conn
        project_id = self.window.project_id
        photo_id = conn.execute(
            "SELECT id FROM photos WHERE project_id=? ORDER BY id LIMIT 1",
            (project_id,)).fetchone()['id']
        apply_decisions(conn, project_id, [photo_id], 'keep')
        with patch('photocull.gui.compare_page.QMessageBox.question',
                   return_value=QMessageBox.Yes) as question, \
             patch('photocull.gui.compare_page.QInputDialog.getItem',
                   return_value=('另存为 .new.xmp', True)), \
             patch('photocull.gui.compare_page.QMessageBox.exec') as result_box:
            page._export_xmp()
        self.assertIn('已有 sidecar', question.call_args.args[2])
        self.assertTrue(result_box.called)
        photo = conn.execute("SELECT path FROM photos WHERE id=?", (photo_id,)).fetchone()['path']
        self.assertTrue(Path(str(photo) + '.new.xmp').exists())
        self.assertEqual(read_xmp(Path(str(photo) + '.xmp')), {})

    def test_hotspot_zoom_sync(self):
        page = self.window.compare_page
        page._set_hotspot_mode(True)
        page._focus_at(0.3, 0.4, 2.0)
        self.app.processEvents()
        for panel in page.panels:
            self.assertAlmostEqual(panel.view.current_scale(), 2.0, places=2)
        page._set_hotspot_mode(False)
        self.assertFalse(page._hotspot_mode)

    def test_language_switch_persists(self):
        self.window.language_combo.setCurrentIndex(1)
        self.app.processEvents()
        self.assertEqual(self.window.tabs.tabText(0), "Import")
        self.assertEqual(self.window.compare_page.btn_report.text(), "Export report")
        self.assertEqual(self.window.compare_page.btn_export_xmp.text(), "Export XMP")
        self.assertEqual(db.get_setting(self.window.conn, "language"), "en_US")

        from photocull.gui.scoring_settings import ScoringSettingsDialog
        dialog = ScoringSettingsDialog(self.window.conn, self.window.project_id, self.window)
        self.assertEqual(dialog.windowTitle(), "Scoring settings")
        self.assertEqual(dialog.weight_preset_combo.itemText(0), "Default")
        dialog.close()

        self.window.close()
        self.app.processEvents()
        from photocull.gui.main_window import MainWindow
        self.window = MainWindow(self.root)
        self.window.show()
        self.app.processEvents()
        self.assertEqual(self.window.language, "en_US")
        self.assertEqual(self.window.tabs.tabText(1), "Compare")
        self.window.language_combo.setCurrentIndex(0)
        self.assertEqual(self.window.tabs.tabText(0), "导入工作台")
        self.assertEqual(self.window.import_page.copy_check.text(), "启用")

    def test_import_dynamic_text_follows_language(self):
        page = self.window.import_page
        self.window.language_combo.setCurrentIndex(1)
        self.assertEqual(
            page.merge_label.text(),
            "No sources yet — add a source folder to start scanning.",
        )
        page._on_copy_toggled(True)
        self.assertEqual(
            page.rule_status.text(),
            "Copy to disk: originals stay in place; conflicts get numbered suffixes",
        )
        page._on_copy_toggled(False)
        self.assertEqual(
            page.rule_status.text(),
            "Index in place; rules are saved to the import session.",
        )
        self.window.language_combo.setCurrentIndex(0)
        self.assertEqual(
            page.merge_label.text(), "尚未选择来源。点击“添加来源”开始扫描。"
        )

    def test_session_restores_group_and_layout(self):
        from photocull.gui.compare_page import ComparePage

        page = self.window.compare_page
        page.layout_combo.setCurrentIndex(page.layout_combo.findData(4))
        target = page.group_combo.itemData(1)
        page.load_group(target)
        page._save_session()

        restored = ComparePage(self.window.conn, self.window.project_id, self.root)
        try:
            restored.refresh_groups()
            if restored._preview_worker:
                restored._preview_worker.wait(5000)
            self.assertEqual(restored.group_id, target)
            self.assertEqual(restored.layout_combo.currentData(), 4)
        finally:
            restored.shutdown()
            restored.deleteLater()

    def test_scoring_settings_dialog_persists(self):
        import json

        from photocull import db
        from photocull.gui.scoring_settings import ScoringSettingsDialog

        dialog = ScoringSettingsDialog(self.window.conn, self.window.project_id)
        dialog.dim_boxes["composition"].setChecked(False)
        dialog.weight_boxes["clarity"].setValue(0.75)
        dialog._save(False)
        dims = json.loads(db.get_setting(self.window.conn, "score_dims"))
        weights = json.loads(db.get_setting(self.window.conn, "score_weights"))
        self.assertFalse(dims["composition"])
        self.assertAlmostEqual(weights["clarity"], 0.75)
        self.assertFalse(dialog.rescore)

    def test_scoring_settings_follows_language(self):
        from PySide6.QtWidgets import QLabel

        from photocull.gui.scoring_settings import ScoringSettingsDialog

        self.window.language_combo.setCurrentIndex(1)
        dialog = ScoringSettingsDialog(self.window.conn, self.window.project_id)
        self.assertEqual(dialog.windowTitle(), "Scoring settings")
        hints = [label for label in dialog.findChildren(QLabel)
                 if label.objectName() == "Hint"]
        self.assertTrue(hints[0].text().startswith("Disabled dimensions"))
        with patch("photocull.gui.scoring_settings.QMessageBox.question",
                   return_value=QMessageBox.No) as question, \
                patch("photocull.gui.scoring_settings.QMessageBox.information") as info:
            dialog._learn_from_decisions()
        text = info.call_args[0][2] if info.called else question.call_args[0][2]
        self.assertTrue(any(marker in text for marker in (
            "Not enough samples", "Samples:",
            "keeping them unchanged is recommended", "Suggested weights were derived",
        )))
        dialog.reject()
        self.window.language_combo.setCurrentIndex(0)

    def test_darkroom_fullscreen_toggle_and_restore(self):
        page = self.window.compare_page
        window = self.window
        page.sidebar.setVisible(True)
        page.toolbar.setVisible(True)
        page.bottom_bar.setVisible(True)
        page.timeline.setVisible(True)
        self.app.processEvents()
        was_fullscreen = window.isFullScreen()
        was_maximized = window.isMaximized()

        page._toggle_darkroom()
        self.app.processEvents()
        self.assertTrue(page._darkroom_active)
        self.assertTrue(window.isFullScreen())
        self.assertFalse(page.sidebar.isVisible())
        self.assertFalse(page.toolbar.isVisible())
        self.assertFalse(page.bottom_bar.isVisible())
        self.assertFalse(page.timeline.isVisible())

        page._exit_darkroom()
        self.app.processEvents()
        self.assertFalse(page._darkroom_active)
        self.assertEqual(window.isFullScreen(), was_fullscreen)
        self.assertEqual(window.isMaximized(), was_maximized)
        self.assertFalse(page.sidebar.isHidden())
        self.assertFalse(page.toolbar.isHidden())
        self.assertFalse(page.bottom_bar.isHidden())
        self.assertFalse(page.timeline.isHidden())

        page.sidebar.hide()
        page._toggle_darkroom()
        self.assertTrue(page.btn_darkroom.isChecked())
        page._toggle_darkroom(False)
        self.assertFalse(page.btn_darkroom.isChecked())
        page.sidebar.setVisible(True)
        page.toolbar.setVisible(True)
        page.bottom_bar.setVisible(True)
        page._toggle_darkroom()
        page._toggle_darkroom(False)
        self.assertFalse(page._darkroom_active)
        self.assertFalse(page.btn_darkroom.isChecked())

    def test_focus_rect_zoom(self):
        page = self.window.compare_page
        page._set_hotspot_mode(True)
        page._on_focus_rect(0, 0.2, 0.2, 0.4, 0.4)
        self.app.processEvents()
        for panel in page.panels:
            self.assertAlmostEqual(panel.view.current_scale(), 2.0, places=2)
        page._set_hotspot_mode(False)

    def test_pixmap_cache_limit(self):
        from PySide6.QtGui import QPixmap
        from photocull.gui.compare_page import trim_pixmap_cache

        cache = {index: QPixmap(100, 100) for index in range(5)}
        trim_pixmap_cache(cache, 100 * 100 * 4, keep={4})
        self.assertEqual(set(cache), {4})

    def test_accessible_names(self):
        page = self.window.compare_page
        self.assertEqual(page.group_combo.accessibleName(), "分组选择")
        self.assertEqual(page.strip.accessibleName(), "组内缩略图")
        self.assertTrue(page.btn_hotspot.accessibleDescription())
        self.assertTrue(page.panels[0].accessibleName())

    def test_time_alignment_suggestion_applied_after_confirmation(self):
        import copy
        from unittest.mock import patch

        from PySide6.QtWidgets import QMessageBox
        from photocull.importer import scan_source

        page = self.window.import_page
        first = scan_source(self.root / "card1")
        second = copy.deepcopy(first)
        second.root = self.root / "card2"
        second.camera_serial = "SN456"
        for unit in second.units:
            unit.info.timestamp += 120
            unit.info.serial = "SN456"
        page.scans = [first, second]
        page._refresh_sources()
        page.source_table.selectRow(1)

        with patch("photocull.gui.import_page.QMessageBox.question",
                   return_value=QMessageBox.Yes):
            page._suggest_offset()
        self.assertEqual(second.time_offset_sec, -120)
        self.assertIn("已应用建议", page.rule_status.text())

    def test_scoring_settings_learn_weights(self):
        from unittest.mock import patch

        from PySide6.QtWidgets import QMessageBox
        from photocull.gui.scoring_settings import ScoringSettingsDialog

        base = {"clarity": 0.6, "eye": 0.3, "duplicate": 0.1, "exposure": 0.1,
                "motion_blur": 0.1, "composition": 0.05, "aesthetic": 0.05}
        suggestion = {
            "ok": True, "reason": "根据决策建议调整", "base": base,
            "weights": {**base, "clarity": 0.9}, "changes": {"clarity": 0.9},
            "deltas": {"clarity": 0.5}, "samples": {"keep": 6, "reject": 6},
            "confidence": 0.2,
        }
        dialog = ScoringSettingsDialog(self.window.conn, self.window.project_id)
        with patch("photocull.gui.scoring_settings.suggest_weights",
                   return_value=suggestion), \
             patch("photocull.gui.scoring_settings.QMessageBox.question",
                   return_value=QMessageBox.Yes), \
             patch("photocull.gui.scoring_settings.QMessageBox.information"):
            dialog._learn_from_decisions()
        self.assertAlmostEqual(dialog.weight_boxes["clarity"].value(), 0.9, places=2)

        with patch("photocull.gui.scoring_settings.suggest_weights",
                   return_value={**suggestion, "ok": False,
                                 "reason": "样本不足：至少各需 5 张"}), \
             patch("photocull.gui.scoring_settings.QMessageBox.information") as info:
            dialog._learn_from_decisions()
        info.assert_called_once()
        self.assertAlmostEqual(dialog.weight_boxes["clarity"].value(), 0.9, places=2)

    def test_protect_and_rename_group(self):
        from unittest.mock import patch

        page = self.window.compare_page
        gid = page.group_id
        with patch("photocull.gui.compare_page.QInputDialog.getText",
                   return_value=("迎宾", True)):
            page._rename_group()
        row = self.window.conn.execute(
            "SELECT name FROM groups WHERE id = ?", (gid,)).fetchone()
        self.assertEqual(row["name"], "迎宾")
        self.assertIn("迎宾", page.group_combo.currentText())

        with patch("photocull.gui.compare_page.QMessageBox.information"):
            page.btn_protect.setChecked(True)
        row = self.window.conn.execute(
            "SELECT protected FROM groups WHERE id = ?", (gid,)).fetchone()
        self.assertEqual(row["protected"], 1)
        self.assertIn("🔒", page.group_combo.currentText())

    def test_confirm_composite_group_needs_explicit_yes(self):
        from unittest.mock import patch

        page = self.window.compare_page
        gid = page.group_id
        self.window.conn.execute(
            "UPDATE groups SET type='hdr', confidence=0.7 WHERE id=?", (gid,))
        self.window.conn.commit()
        page.load_group(gid)
        self.assertTrue(page.btn_confirm.isEnabled())
        self.assertFalse(page.btn_protect.isChecked())

        with patch("photocull.gui.compare_page.QMessageBox.question",
                   return_value=QMessageBox.StandardButton.No):
            page._confirm_current_group()
        row = self.window.conn.execute(
            "SELECT protected, user_confirmed FROM groups WHERE id=?", (gid,)).fetchone()
        self.assertEqual((row["protected"], row["user_confirmed"]), (0, 0))

        with patch("photocull.gui.compare_page.QMessageBox.question",
                   return_value=QMessageBox.StandardButton.Yes):
            page._confirm_current_group()
        row = self.window.conn.execute(
            "SELECT protected, user_confirmed FROM groups WHERE id=?", (gid,)).fetchone()
        self.assertEqual((row["protected"], row["user_confirmed"]), (1, 1))
        self.assertTrue(page.btn_protect.isChecked())
        self.assertFalse(page.btn_confirm.isEnabled())
        self.assertEqual(page.btn_confirm.text(), "已确认组照")

    def test_confirm_button_disabled_for_non_composite_and_ungrouped(self):
        page = self.window.compare_page
        self.assertFalse(page.btn_confirm.isEnabled())
        page.load_group(0)
        self.assertFalse(page.btn_confirm.isEnabled())

    def test_weight_preset_applies(self):
        from photocull.gui.scoring_settings import ScoringSettingsDialog

        dialog = ScoringSettingsDialog(self.window.conn, self.window.project_id)
        dialog.weight_preset_combo.setCurrentIndex(
            dialog.weight_preset_combo.findData("portrait"))
        dialog._apply_weight_preset()
        self.assertAlmostEqual(dialog.weight_boxes["clarity"].value(), 0.65, places=2)
        self.assertAlmostEqual(dialog.weight_boxes["eye"].value(), 0.45, places=2)

        dialog.weight_preset_combo.setCurrentIndex(
            dialog.weight_preset_combo.findData("default"))
        dialog._apply_weight_preset()
        self.assertAlmostEqual(dialog.weight_boxes["clarity"].value(), 0.6, places=2)

    def test_import_flash_labels_and_external_statistics(self):
        import copy
        from photocull.exif import ExifInfo
        from photocull.importer import scan_source
        from photocull.gui.import_page import flash_label

        page = self.window.import_page
        scan = scan_source(self.root / 'card1')
        known = copy.deepcopy(scan.units[0])
        known.info.flash_raw = 1
        known.info.flash_fired = True
        known.info.flash_external = True
        known.info.flash_type = 'Speedlite 600EX'
        unknown = copy.deepcopy(scan.units[1])
        unknown.info.flash_raw = None
        unknown.info.flash_fired = None
        unknown.info.flash_external = None
        self.assertIn('Speedlite 600EX', flash_label(known))
        self.assertEqual(flash_label(unknown), '闪光未知')
        scan.units = [known, unknown]
        page.scans = [scan]
        page._show_group('闪光验收', [(known, scan), (unknown, scan)])
        text = page.stats_label.text()
        self.assertIn('外接 1', text)
        self.assertIn('未知 1', text)

    def test_import_all_interleaved_entry(self):
        import copy
        from photocull.importer import scan_source

        page = self.window.import_page
        first = scan_source(self.root / "card1")
        second = copy.deepcopy(first)
        second.root = self.root / "card2"
        for unit in second.units:
            unit.info.timestamp = (unit.info.timestamp or 0) + 86400
        page.scans = [first, second]
        page.filter_combos["device"].setCurrentIndex(
            page.filter_combos["device"].findData(first.units[0].info.model))
        page._rebuild_classification()
        self.assertLess(page.classify_table.rowCount(), len(first.units) + len(second.units))
        page.btn_all_interleaved.click()
        self.assertEqual(page.view_combo.currentData(), "interleaved")
        self.assertEqual(page.dim_combo.currentData(), "date")
        self.assertEqual(page.sort_combo.currentData(), "time")
        self.assertEqual(page.order_combo.currentData(), "asc")
        self.assertTrue(all(combo.currentData() is None
                            for combo in page.filter_combos.values()))
        self.assertEqual(page.classify_table.rowCount(), len(first.units) + len(second.units))
        timestamps = [page.classify_table.item(row, 0).text()
                      for row in range(page.classify_table.rowCount())]
        self.assertEqual(timestamps, sorted(timestamps))

    def test_import_column_view(self):
        import copy

        from photocull.importer import scan_source

        page = self.window.import_page
        first = scan_source(self.root / "card1")
        second = copy.deepcopy(first)
        second.root = self.root / "card2"
        for unit in second.units:
            unit.info.timestamp = (unit.info.timestamp or 0) + 86400
        page.scans = [first, second]
        page.dim_combo.setCurrentIndex(page.dim_combo.findData("date"))
        page.view_combo.setCurrentIndex(page.view_combo.findData("columns"))
        page._rebuild_classification()
        self.assertEqual(page.classify_table.columnCount(), 2)
        self.assertEqual(len(page._column_groups), 2)
        self.assertTrue(page.classify_table.item(0, 0).text().endswith(".JPG"))
        self.assertIn("分列显示", page.classify_summary.text())

    def test_import_sorting_controls(self):
        from photocull.importer import scan_source

        page = self.window.import_page
        scan = scan_source(self.root / "card1")
        for index, unit in enumerate(scan.units):
            unit.size = 1000 * (index + 1)
            unit.info.model = "CamA" if index % 2 else "CamB"
        page.scans = [scan]
        sizes = {unit.path.name: unit.size for unit in scan.units}
        page.view_combo.setCurrentIndex(page.view_combo.findData("interleaved"))
        page.sort_combo.setCurrentIndex(page.sort_combo.findData("size"))

        def names():
            return [page.classify_table.item(row, 1).text()
                    for row in range(page.classify_table.rowCount())]

        page.order_combo.setCurrentIndex(page.order_combo.findData("desc"))
        page._rebuild_classification()
        self.assertEqual(names(), sorted(sizes, key=lambda name: sizes[name], reverse=True))
        page.order_combo.setCurrentIndex(page.order_combo.findData("asc"))
        page._rebuild_classification()
        self.assertEqual(names(), sorted(sizes, key=lambda name: sizes[name]))

        page.view_combo.setCurrentIndex(page.view_combo.findData("summary"))
        page.dim_combo.setCurrentIndex(page.dim_combo.findData("device"))
        page.sort_combo.setCurrentIndex(page.sort_combo.findData("device"))
        page.order_combo.setCurrentIndex(page.order_combo.findData("desc"))
        page._rebuild_classification()
        keys = [page.classify_table.item(row, 0).text()
                for row in range(page.classify_table.rowCount())]
        self.assertEqual(keys, sorted(keys, reverse=True))
        self.assertIn("共", page.classify_summary.text())

    def test_named_import_preset_save_apply_delete(self):
        import json
        from unittest.mock import patch

        from PySide6.QtWidgets import QMessageBox

        page = self.window.import_page
        page.target_edit.setText("{拍摄日}/{设备}")
        page.copy_check.setChecked(True)
        page.copy_edit.setText(str(self.root / "library"))
        with patch("photocull.gui.import_page.QInputDialog.getText",
                   return_value=("婚礼规则", True)):
            page._save_named_preset()
        stored = json.loads(db.get_setting(self.window.conn, "import_presets"))
        self.assertIn("婚礼规则", stored)
        self.assertEqual(stored["婚礼规则"]["template"], "{拍摄日}/{设备}")

        index = None
        for i in range(page.preset_combo.count()):
            data = page.preset_combo.itemData(i)
            if isinstance(data, dict) and data.get("name") == "婚礼规则":
                index = i
                break
        self.assertIsNotNone(index)
        page.target_edit.setText("已改动")
        page.copy_check.setChecked(False)
        page.preset_combo.setCurrentIndex(0)
        page.preset_combo.setCurrentIndex(index)
        self.assertEqual(page.target_edit.text(), "{拍摄日}/{设备}")
        self.assertTrue(page.copy_check.isChecked())
        self.assertEqual(page._preset_key(), "auto")

        with patch("photocull.gui.import_page.QMessageBox.question",
                   return_value=QMessageBox.Yes), \
             patch("photocull.gui.import_page.QMessageBox.information"):
            page._delete_named_preset()
        stored = json.loads(db.get_setting(self.window.conn, "import_presets"))
        self.assertNotIn("婚礼规则", stored)

    def test_import_camera_label_set_clear_and_busy(self):
        page = self.window.import_page
        scan = scan_source(self.root / "card1")
        page.scans = [scan]
        page._refresh_sources()
        page.source_table.selectRow(0)
        self.assertTrue(page.btn_camera.isEnabled())

        with patch("photocull.gui.import_page.QInputDialog.getText",
                   return_value=("  A机位  ", True)):
            page._set_camera_label()
        self.assertEqual(scan.camera_label, "A机位")
        self.assertEqual(page.source_table.item(0, 2).text(), "A机位")
        self.assertEqual(page.btn_camera.text(), "清除机位")

        with patch("photocull.gui.import_page.QInputDialog.getText",
                   return_value=("   ", True)):
            page._set_camera_label()
        self.assertIsNone(scan.camera_label)
        self.assertEqual(page.source_table.item(0, 2).text(), "-")

        page._set_busy(True)
        self.assertFalse(page.btn_camera.isEnabled())
        page._set_busy(False)
        self.assertTrue(page.btn_camera.isEnabled())

    def test_import_camera_label_draft_restored(self):
        import json
        from photocull.gui.import_page import ImportPage

        page = self.window.import_page
        page.scans = [scan_source(self.root / "card1")]
        page.scans[0].camera_label = "主机位"
        page.source_paths = [self.root / "card1"]
        page._save_draft()
        draft = json.loads(db.get_setting(self.window.conn, "import_draft"))
        self.assertEqual(draft["camera_labels"][str(self.root / "card1")], "主机位")

        restored = ImportPage(self.window.conn, self.window.project_id,
                              self.root, self.window.db_file)
        try:
            if restored._scan_worker:
                restored._scan_worker.wait(10000)
            self.app.processEvents()
            self.assertEqual(restored.scans[0].camera_label, "主机位")
        finally:
            restored.shutdown()
            restored.deleteLater()

    def test_import_draft_restored(self):
        from photocull.gui.import_page import ImportPage

        page = self.window.import_page
        page.source_paths = [self.root / "card1"]
        page.copy_check.setChecked(True)
        page.copy_edit.setText(str(self.root / "library"))
        page.target_edit.setText("{拍摄日}/{设备}")
        page.naming_edit.setText("{拍摄日}_{原名}")
        page._save_draft()

        restored = ImportPage(self.window.conn, self.window.project_id,
                              self.root, self.window.db_file)
        try:
            self.assertEqual(restored.source_paths, [self.root / "card1"])
            self.assertTrue(restored.copy_check.isChecked())
            self.assertEqual(restored.copy_edit.text(), str(self.root / "library"))
            self.assertEqual(restored.target_edit.text(), "{拍摄日}/{设备}")
            if restored._scan_worker:
                restored._scan_worker.wait(10000)
            self.app.processEvents()
            self.assertEqual(len(restored.scans), 1)
        finally:
            restored.shutdown()
            restored.deleteLater()


@unittest.skipUnless(HAS_QT, "PySide6 未安装")
class SceneTimelineMouseTest(unittest.TestCase):
    app = None

    def setUp(self):
        from photocull.gui.timeline_view import SceneTimeline

        if SceneTimelineMouseTest.app is None:
            SceneTimelineMouseTest.app = QApplication.instance() or QApplication([])
        self.timeline = SceneTimeline()
        self.addCleanup(self.timeline.close)
        self.scene_id = 11
        self.group_id = 22
        self.timeline.set_data([{
            'id': self.scene_id, 'name': '场景',
            'start_ts': 1700000000, 'end_ts': 1700000010,
            'frames': 2, 'pending': 2,
            'groups': [{
                'id': self.group_id, 'type': 'burst', 'name': '子组',
                'start_ts': 1700000000, 'end_ts': 1700000010,
                'frames': 2, 'pending': 2,
            }],
        }], [], None)
        self.group_signals = []
        self.scene_signals = []
        self.timeline.group_selected.connect(self.group_signals.append)
        self.timeline.scene_selected.connect(self.scene_signals.append)
        self.rename_signals = []
        self.timeline.scene_rename_requested.connect(self.rename_signals.append)
        self.timeline.resize(640, 166)
        self.timeline.show()
        self.app.processEvents()

    def test_child_group_mouse_click_emits_only_group_selected(self):
        item = self.timeline.group_items[self.group_id]
        title = self.timeline.scene_items[self.scene_id]
        self.assertIs(item.parentItem(), title.parentItem())
        point = self.timeline.view.mapFromScene(item.mapToScene(item.rect().center()))
        self.assertTrue(self.timeline.view.viewport().rect().contains(point))

        QTest.mouseClick(self.timeline.view.viewport(), Qt.MouseButton.LeftButton, pos=point)
        self.app.processEvents()

        self.assertEqual(self.group_signals, [self.group_id])
        self.assertEqual(self.scene_signals, [])

    def test_scene_title_double_click_requests_rename(self):
        item = self.timeline.scene_items[self.scene_id]
        point = self.timeline.view.mapFromScene(item.mapToScene(item.rect().center()))

        QTest.mouseDClick(self.timeline.view.viewport(), Qt.MouseButton.LeftButton, pos=point)
        self.app.processEvents()

        self.assertEqual(self.rename_signals, [self.scene_id])
        self.assertEqual(self.group_signals, [])

    def test_scene_title_mouse_click_emits_only_scene_selected(self):
        item = self.timeline.scene_items[self.scene_id]
        point = self.timeline.view.mapFromScene(item.mapToScene(item.rect().center()))
        self.assertTrue(self.timeline.view.viewport().rect().contains(point))

        QTest.mouseClick(self.timeline.view.viewport(), Qt.MouseButton.LeftButton, pos=point)
        self.app.processEvents()

        self.assertEqual(self.scene_signals, [self.scene_id])
        self.assertEqual(self.group_signals, [])


if __name__ == "__main__":
    unittest.main()
