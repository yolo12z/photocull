import tempfile
import unittest
from pathlib import Path

from photocull.xmp import Decision, build_xmp, read_xmp, sidecar_path, write_xmp


EXISTING = """<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about=""
    xmlns:dc="http://purl.org/dc/elements/1.1/"
    xmlns:xmp="http://ns.adobe.com/xap/1.0/"
    dc:creator="Alice" xmp:Rating="5" xmp:Label="Red"/>
 </rdf:RDF>
</x:xmpmeta>
<?xpacket end="w"?>"""


class XmpTest(unittest.TestCase):
    def test_sidecar_naming_follows_adobe_convention(self):
        # RAW 用同名 sidecar，否则 Lightroom 导入时不会读取
        self.assertEqual(sidecar_path("D:/p/IMG_0001.ARW").name, "IMG_0001.xmp")
        self.assertEqual(sidecar_path("D:/p/IMG_0001.NEF").name, "IMG_0001.xmp")
        # 非 RAW 保持“文件名 + .xmp”，交给支持该约定的工具
        self.assertEqual(sidecar_path("D:/p/IMG_0001.JPG").name, "IMG_0001.JPG.xmp")

    def test_roundtrip_and_merge_preserve_other_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            photo = Path(tmp) / "IMG_0001.CR2"
            photo.write_bytes(b"raw")
            sidecar = sidecar_path(photo)
            sidecar.write_text(EXISTING, encoding="utf-8")

            result = write_xmp(photo, Decision(1, "keep", 3, "Green"), action="merge")
            self.assertTrue(result["written"])
            self.assertTrue(result["backup"])
            self.assertTrue(Path(result["backup"]).exists())

            data = read_xmp(sidecar)
            self.assertEqual(data["rating"], 3)
            self.assertEqual(data["label"], "Green")
            self.assertIn("Alice", sidecar.read_text(encoding="utf-8"))
            self.assertIn("xmp:Rating=\"3\"", sidecar.read_text(encoding="utf-8"))

    def test_reject_and_maybe_mapping(self):
        with tempfile.TemporaryDirectory() as tmp:
            photo = Path(tmp) / "IMG_0002.JPG"
            photo.write_bytes(b"jpg")
            write_xmp(photo, Decision(2, "reject", 4, None))
            data = read_xmp(sidecar_path(photo))
            self.assertEqual(data["rating"], -1)
            # 与 Lightroom 自身写法一致：同时写 Rating=-1 与 xmpDM:pick
            self.assertEqual(data["pick"], -1)

            write_xmp(photo, Decision(2, "maybe", 0, "Blue"), action="overwrite")
            data = read_xmp(sidecar_path(photo))
            self.assertEqual(data["cull_state"], "maybe")
            self.assertEqual(data["label"], "Blue")
            self.assertEqual(data["pick"], 0)
            self.assertNotIn("rating", data)

            write_xmp(photo, Decision(2, "keep", 4, "Green"), action="overwrite")
            data = read_xmp(sidecar_path(photo))
            self.assertEqual(data["rating"], 4)
            self.assertEqual(data["pick"], 1)

    def test_copy_action_does_not_touch_original(self):
        with tempfile.TemporaryDirectory() as tmp:
            photo = Path(tmp) / "IMG_0003.JPG"
            photo.write_bytes(b"jpg")
            path = sidecar_path(photo)
            path.write_text(EXISTING, encoding="utf-8")
            write_xmp(photo, Decision(3, "keep", 2, None), action="copy")
            self.assertTrue(Path(str(photo) + ".new.xmp").exists())
            self.assertEqual(read_xmp(path)["rating"], 5)

    def test_invalid_existing_sidecar_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            photo = Path(tmp) / "IMG_0004.JPG"
            photo.write_bytes(b"jpg")
            sidecar_path(photo).write_text("<not xml", encoding="utf-8")
            with self.assertRaises(ValueError):
                write_xmp(photo, Decision(4, "keep", 1, None), action="merge")

    def test_lightroom_plugin_exports_decisions_without_writing_photos(self):
        import sqlite3
        from photocull.xmp import export_lightroom_plugin

        with tempfile.TemporaryDirectory() as tmp:
            conn = sqlite3.connect(':memory:')
            conn.row_factory = sqlite3.Row
            self.addCleanup(conn.close)
            conn.executescript('''
                CREATE TABLE photos(id INTEGER PRIMARY KEY, project_id INTEGER, path TEXT, pair_path TEXT);
                CREATE TABLE decisions(photo_id INTEGER, state TEXT, rating INTEGER, color_label TEXT);
            ''')
            root = Path(tmp)
            photos = [root / name for name in ["中文 '引号'.jpg", 'pair.CR2', 'reject.jpg', 'maybe.jpg']]
            for photo in photos:
                photo.write_bytes(b'original-image')
            conn.executemany('INSERT INTO photos VALUES (?,?,?,?)', [
                (1, 1, str(photos[0]), str(photos[1])),
                (2, 1, str(photos[2]), None), (3, 1, str(photos[3]), None),
                (4, 2, str(root / 'other.jpg'), None),
                (5, 1, str(root / 'pending.jpg'), None),
            ])
            conn.executemany('INSERT INTO decisions VALUES (?,?,?,?)', [
                (1, 'keep', 3, 'Green'), (2, 'reject', 4, 'Red'),
                (3, 'maybe', 2, None), (4, 'keep', 5, None), (5, 'pending', 0, None),
            ])
            bundle = export_lightroom_plugin(conn, 1, root)
            self.assertEqual(bundle.suffix, '.lrplugin')
            data = (bundle / 'Decisions.lua').read_text(encoding='utf-8')
            self.assertEqual(data.count('path ='), 4)
            self.assertEqual(data.count('pick = 1'), 2)
            self.assertIn('pick = -1', data)
            self.assertIn('pick = 0', data)
            self.assertIn('rating = 4', data)
            self.assertNotIn('中文', data)
            import re
            encoded_paths = re.findall(r'path = "([^"]*)"', data)
            decoded = [bytes(int(n) for n in re.findall(r'\\(\d{3})', path)).decode('utf-8')
                       for path in encoded_paths]
            self.assertCountEqual(decoded, [str(p.resolve()) for p in photos])
            script = (bundle / 'Apply.lua').read_text(encoding='utf-8')
            self.assertIn("setRawMetadata('pickStatus'", script)
            self.assertIn("setRawMetadata('colorNameForLabel'", script)
            self.assertIn('LrDialogs.confirm', script)
            self.assertNotIn('addPhoto', script)
            self.assertTrue((bundle / 'Info.lua').exists())
            self.assertNotEqual(export_lightroom_plugin(conn, 1, root), bundle)
            for photo in photos:
                self.assertEqual(photo.read_bytes(), b'original-image')
                self.assertFalse(sidecar_path(photo).exists())
            with self.assertRaises(ValueError):
                export_lightroom_plugin(conn, 99, root)

    def test_build_xmp_keeps_custom_attribute(self):
        text = build_xmp(EXISTING, Decision(1, "keep", 1, "Red"))
        self.assertIn("dc:creator=\"Alice\"", text)
        self.assertIn("xmp:Rating=\"1\"", text)


if __name__ == "__main__":
    unittest.main()
