import tempfile
import unittest
from pathlib import Path

from photocull import db
from photocull.actions import apply_decisions
from photocull.cli import main
from photocull.config import cache_dir, db_path
from photocull.grouping import regroup
from photocull.importer import import_sources, scan_source
from photocull.report import build_report
from photocull.scoring import score_project
from tests.test_e2e import build_shoot


class ReportTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "proj"
        self.root.mkdir()
        src = self.root / "card1"
        build_shoot(src)
        self.conn = db.connect(db_path(self.root))
        self.project_id = db.ensure_project(self.conn, "proj", self.root)
        import_sources(self.conn, self.project_id, [scan_source(src)])
        regroup(self.conn, self.project_id, "event")
        score_project(self.conn, self.project_id, cache_dir(self.root))
        photo_ids = [r["photo_id"] for r in self.conn.execute(
            "SELECT id AS photo_id FROM photos ORDER BY id").fetchall()]
        apply_decisions(self.conn, self.project_id, photo_ids[:5], "keep", rating=4)
        self.conn.execute(
            "UPDATE photos SET has_flash = 1, flash_info_reliable = 1 WHERE id IN (?,?,?)",
            photo_ids[:3],
        )
        self.conn.execute(
            "UPDATE photos SET has_flash = 0, flash_info_reliable = 1 WHERE id IN (?,?)",
            photo_ids[3:5],
        )
        self.conn.commit()

    def tearDown(self):
        self.conn.close()
        self._tmp.cleanup()

    def test_report_contains_stats_and_peaks(self):
        out = Path(self._tmp.name) / "report.html"
        path = build_report(self.conn, self.project_id, self.root, out)
        self.assertTrue(path.exists())
        text = path.read_text(encoding="utf-8")
        for expected in ("选片报告", "决策分布", "闪光统计", "人物聚类", "检测理由摘要",
                         "分组与峰值帧", "运动模糊", "构图", "AI 峰值"):
            self.assertIn(expected, text)
        self.assertIn("保留", text)
        self.assertIn("<tr><td>已触发</td><td>3</td>", text)
        self.assertIn("<tr><td>未触发</td><td>2</td>", text)
        self.assertIn("<tr><td>信息缺失</td><td>3</td>", text)
        self.assertIn("60.0%", text)

    def test_cli_report_default_path(self):
        rc = main(["--root", str(self.root), "report"])
        self.assertEqual(rc, 0)
        reports = list((self.root / ".cullcache" / "reports").glob("report-*.html"))
        self.assertEqual(len(reports), 1)
        self.assertIn("选片报告", reports[0].read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
