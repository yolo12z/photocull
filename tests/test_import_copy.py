import tempfile
import unittest
from pathlib import Path

from photocull import db
from photocull.cli import main
from photocull.config import db_path
from photocull.importer import import_sources, scan_source
from tests.test_e2e import build_shoot


class ImportCopyTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "proj"
        self.root.mkdir()
        self.src = self.root / "card1"
        build_shoot(self.src)
        self.conn = db.connect(db_path(self.root))
        self.project_id = db.ensure_project(self.conn, "proj", self.root)

    def tearDown(self):
        self.conn.close()
        self._tmp.cleanup()

    def test_copy_to_template_and_rename(self):
        dest = self.root / "library"
        res = import_sources(
            self.conn, self.project_id, [scan_source(self.src)],
            copy_to=dest, template="{shoot_date}/{camera}",
            name_template="{shoot_date}_{stem}",
        )
        self.assertEqual(res.copied, 8)
        self.assertEqual(res.copy_errors, [])
        rows = self.conn.execute("SELECT path FROM photos").fetchall()
        self.assertEqual(len(rows), 8)
        for row in rows:
            copied = Path(row["path"])
            self.assertTrue(copied.exists())
            self.assertTrue(copied.is_relative_to(dest))
            self.assertTrue(copied.stem.startswith("2024-05-01_"))
        self.assertTrue((dest / "2024-05-01" / "TestCam").is_dir())

        originals = self.conn.execute(
            "SELECT original_path FROM source_photo_map").fetchall()
        self.assertTrue(originals)
        for row in originals:
            self.assertTrue(Path(row["original_path"]).is_relative_to(self.src))
        self.assertEqual(len(list(self.src.glob("*.JPG"))), 8)

    def test_cli_copy_to(self):
        dest = self.root / "library"
        rc = main(["--root", str(self.root), "import", str(self.src), "--yes",
                   "--copy-to", str(dest)])
        self.assertEqual(rc, 0)
        rows = self.conn.execute("SELECT path FROM photos").fetchall()
        self.assertEqual(len(rows), 8)
        for row in rows:
            self.assertTrue(Path(row["path"]).is_relative_to(dest))
            self.assertTrue(Path(row["path"]).exists())

    def test_bad_template_reports_error(self):
        with self.assertRaises(RuntimeError):
            import_sources(self.conn, self.project_id, [scan_source(self.src)],
                           copy_to=self.root / "library", template="{missing}")

    def test_gui_template_aliases(self):
        from photocull.gui.import_page import _normalize_template

        self.assertEqual(_normalize_template("{拍摄日}/{设备}/{镜头}"),
                         "{shoot_date}/{camera}/{lens}")
        self.assertEqual(_normalize_template("{年}-{月}-{日}_{原名}"),
                         "{year}-{month}-{day}_{stem}")


if __name__ == "__main__":
    unittest.main()
