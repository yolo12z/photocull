import json
import tempfile
import unittest
from pathlib import Path

from photocull import db
from photocull.actions import apply_decisions, decision_snapshot, undo_last, redo_last


class DecisionHistoryTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.conn = db.connect(Path(self.tmp.name) / 'test.sqlite')
        self.project = db.ensure_project(self.conn, 'test', self.tmp.name)
        self.pid = self.conn.execute(
            'INSERT INTO photos(project_id,path) VALUES (?,?)', (self.project, 'test.jpg')
        ).lastrowid
        self.conn.commit()

    def tearDown(self):
        self.conn.close()
        self.tmp.cleanup()

    def test_multiple_undo_redo_restores_full_snapshot_and_absence(self):
        original = decision_snapshot(self.conn, self.pid)
        apply_decisions(self.conn, self.project, [self.pid], 'keep', 4, 'Red', '表情好')
        first = decision_snapshot(self.conn, self.pid)
        apply_decisions(self.conn, self.project, [self.pid], 'maybe', 2, 'Blue', '待确认')
        second = decision_snapshot(self.conn, self.pid)
        self.assertEqual(undo_last(self.conn, self.project), 1)
        self.assertEqual(decision_snapshot(self.conn, self.pid), first)
        undo_last(self.conn, self.project)
        self.assertEqual(decision_snapshot(self.conn, self.pid), original)
        redo_last(self.conn, self.project)
        self.assertEqual(decision_snapshot(self.conn, self.pid), first)
        redo_last(self.conn, self.project)
        self.assertEqual(decision_snapshot(self.conn, self.pid), second)
        self.assertEqual(redo_last(self.conn, self.project), 0)
        self.assertEqual(self.conn.execute('SELECT COUNT(*) FROM user_overrides').fetchone()[0], 2)

    def test_new_decision_clears_redo_and_rating_preserves_reason(self):
        apply_decisions(self.conn, self.project, [self.pid], 'keep', reason='焦点好')
        apply_decisions(self.conn, self.project, [self.pid], 'keep', rating=5)
        self.assertEqual(decision_snapshot(self.conn, self.pid)['reason'], '焦点好')
        undo_last(self.conn, self.project)
        apply_decisions(self.conn, self.project, [self.pid], 'reject', reason='重复')
        self.assertEqual(redo_last(self.conn, self.project), 0)
        self.assertEqual(decision_snapshot(self.conn, self.pid)['reason'], '重复')

    def test_reason_only_change_is_undoable_and_noop_preserves_redo(self):
        apply_decisions(self.conn, self.project, [self.pid], 'keep', reason='一')
        apply_decisions(self.conn, self.project, [self.pid], 'keep', reason='二')
        undo_last(self.conn, self.project)
        self.assertEqual(decision_snapshot(self.conn, self.pid)['reason'], '一')
        self.assertEqual(apply_decisions(self.conn, self.project, [self.pid], 'keep'), 0)
        self.assertEqual(redo_last(self.conn, self.project), 1)
        self.assertEqual(decision_snapshot(self.conn, self.pid)['reason'], '二')

    def test_legacy_log_preserves_unknown_reason(self):
        apply_decisions(self.conn, self.project, [self.pid], 'keep', reason='已有理由')
        payload = {'changes': [{'photo_id': self.pid, 'old': {
            'state': 'pending', 'rating': 0, 'color_label': None}, 'new': {
            'state': 'keep', 'rating': 0, 'color_label': None}}]}
        self.conn.execute('UPDATE undo_log SET payload_json=?', (json.dumps(payload),))
        self.conn.commit()
        undo_last(self.conn, self.project)
        self.assertEqual(decision_snapshot(self.conn, self.pid)['state'], 'pending')
        redo_last(self.conn, self.project)
        self.assertEqual(decision_snapshot(self.conn, self.pid)['reason'], '已有理由')
