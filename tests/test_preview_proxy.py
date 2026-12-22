import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

from photocull.config import cache_dir
from photocull.preview import ensure_preview, ensure_proxy


class ProxyPreviewTest(unittest.TestCase):
    def test_proxy_keeps_more_detail_than_preview(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "big.jpg"
            image = Image.new("RGB", (2000, 1500), (40, 80, 120))
            draw = ImageDraw.Draw(image)
            for x in range(0, 2000, 40):
                draw.line([(x, 0), (x, 1500)], fill=(220, 220, 220), width=2)
            image.save(source, "JPEG", quality=90)

            preview, err = ensure_preview(source, cache_dir(root))
            self.assertIsNone(err)
            proxy, err = ensure_proxy(source, cache_dir(root))
            self.assertIsNone(err)
            with Image.open(preview) as p, Image.open(proxy) as q:
                self.assertEqual(max(p.size), 1200)
                self.assertEqual(max(q.size), 2000)
                self.assertGreater(max(q.size), max(p.size))


if __name__ == "__main__":
    unittest.main()
