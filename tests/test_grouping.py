import re
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from photocull.grouping import Frame, compute_t_burst, segment


def make(pid: int, ts: float, *, focal=None, exposure=None, f_number=None,
         iso=None, focus=None, name="IMG_0001", image_path=None) -> Frame:
    digits = int(re.findall(r"\d+", name)[-1])
    return Frame(pid, ts, "camA", focal, exposure, f_number, iso, focus, digits,
                 image_path=image_path)


class GroupingTest(unittest.TestCase):
    def test_hdr_requires_exposure_ladder_not_iso_only(self):
        frames = [make(i + 1, i * 1.0, iso=iso)
                  for i, iso in enumerate([100, 200, 400, 800])]
        result = segment(frames, "event")
        self.assertEqual([g.type for g in result["groups"]], ["burst"])

        irregular = [make(i + 1, i * 1.0, exposure=e, iso=100)
                     for i, e in enumerate([1 / 1000, 1 / 125, 1 / 60, 1 / 15])]
        self.assertEqual([g.type for g in segment(irregular, "event")["groups"]], ["hdr"])

    def test_pano_rejects_exposure_or_iso_variation(self):
        base = [make(i + 1, i * 1.0, focal=35.0, exposure=1 / 125,
                     iso=100, name=f"IMG_{i + 1:04d}") for i in range(4)]
        changed_exposure = list(base)
        changed_exposure[2] = make(3, 2.0, focal=35.0, exposure=1 / 60,
                                   iso=100, name="IMG_0003")
        self.assertEqual([g.type for g in segment(
            changed_exposure, "event")["groups"]], ["burst"])
        changed_iso = list(base)
        changed_iso[2] = make(3, 2.0, focal=35.0, exposure=1 / 125,
                               iso=200, name="IMG_0003")
        self.assertEqual([g.type for g in segment(
            changed_iso, "event")["groups"]], ["burst"])

    def test_focus_stack_requires_complete_fixed_parameters(self):
        valid = [make(i + 1, i * 1.0, exposure=1 / 125, f_number=8.0,
                      iso=100, focus=float(i + 1)) for i in range(4)]
        self.assertEqual([g.type for g in segment(valid, "event")["groups"]],
                         ["focus_stack"])
        missing_aperture = [make(i + 1, i * 1.0, exposure=1 / 125,
                                 f_number=None, iso=100, focus=float(i + 1))
                            for i in range(4)]
        self.assertEqual([g.type for g in segment(
            missing_aperture, "event")["groups"]], ["burst"])
        changed_iso = list(valid)
        changed_iso[2] = make(3, 2.0, exposure=1 / 125, f_number=8.0,
                              iso=200, focus=3.0)
        self.assertEqual([g.type for g in segment(
            changed_iso, "event")["groups"]], ["burst"])

    def test_content_change_splits_adjacent_bursts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rng = np.random.default_rng(37)
            base = rng.integers(30, 220, (32, 32), dtype=np.uint8)
            other = np.fliplr(base).copy()
            images = [base, base, other, other]
            paths = []
            for index, pixels in enumerate(images, 1):
                path = root / f"IMG_{index:04d}.jpg"
                Image.fromarray(pixels).save(path)
                paths.append(str(path))
            frames = [make(i + 1, float(i), name=f"IMG_{i + 1:04d}",
                           image_path=paths[i]) for i in range(4)]
            result = segment(frames, "event")
            self.assertEqual(len(result["scenes"]), 2)
            self.assertEqual([len(scene) for scene in result["scenes"]], [2, 2])
            self.assertEqual([len(group.frames) for group in result["groups"]], [2, 2])

    def test_exposure_shift_does_not_split_same_scene(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rng = np.random.default_rng(73)
            base = rng.integers(30, 200, (32, 32), dtype=np.uint8)
            brighter = np.clip(base.astype(np.int16) + 40, 0, 255).astype(np.uint8)
            images = [base, base, brighter, brighter]
            paths = []
            for index, pixels in enumerate(images, 1):
                path = root / f"IMG_{index:04d}.jpg"
                Image.fromarray(pixels).save(path)
                paths.append(str(path))
            frames = [make(i + 1, float(i), name=f"IMG_{i + 1:04d}",
                           image_path=paths[i]) for i in range(4)]
            result = segment(frames, "event")
            self.assertEqual(len(result["scenes"]), 1)
            self.assertEqual(len(result["groups"]), 1)

    def test_content_change_does_not_split_without_stable_neighbors(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rng = np.random.default_rng(19)
            base = rng.integers(20, 220, (32, 32), dtype=np.uint8)
            other = np.fliplr(base).copy()
            images = [base, base, other, base]
            paths = []
            for index, pixels in enumerate(images, 1):
                path = root / f"IMG_{index:04d}.jpg"
                Image.fromarray(pixels).save(path)
                paths.append(str(path))
            frames = [make(i + 1, float(i), name=f"IMG_{i + 1:04d}",
                           image_path=paths[i]) for i in range(4)]
            result = segment(frames, "event")
            self.assertEqual(len(result["scenes"]), 1)
            self.assertEqual(len(result["groups"]), 1)

    def test_content_split_ignores_missing_and_corrupt_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = np.tile(np.arange(32, dtype=np.uint8) * 7, (32, 1))
            left, right = root / 'left.png', root / 'right.png'
            Image.fromarray(base).save(left)
            Image.fromarray(np.fliplr(base)).save(right)
            corrupt = root / 'corrupt.jpg'
            corrupt.write_bytes(b'not an image')
            for invalid in (None, str(root / 'missing.jpg'), str(corrupt)):
                for position in range(4):
                    with self.subTest(invalid=invalid, position=position):
                        paths = [str(left), str(left), str(right), str(right)]
                        paths[position] = invalid
                        frames = [make(i + 1, float(i), image_path=path)
                                  for i, path in enumerate(paths)]
                        result = segment(frames, 'event')
                        self.assertEqual(len(result['scenes']), 1)
                        self.assertEqual(len(result['groups']), 1)
                        self.assertEqual(len(result['groups'][0].frames), 4)

    def test_content_split_ignores_low_texture_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for textured in (False, True):
                with self.subTest(textured=textured):
                    paths = []
                    for i, level in enumerate((20, 20, 230, 230)):
                        pixels = np.full((32, 32), level, dtype=np.uint8)
                        if textured:
                            pixels[:, ::2] += 2
                        path = root / f'{i}.png'
                        Image.fromarray(pixels).save(path)
                        paths.append(str(path))
                    frames = [make(i + 1, float(i), image_path=path)
                              for i, path in enumerate(paths)]
                    result = segment(frames, 'event')
                    self.assertEqual(len(result['scenes']), 1)
                    self.assertEqual(len(result['groups']), 1)

    def test_content_split_ignores_sequences_shorter_than_four(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = np.tile(np.arange(32, dtype=np.uint8) * 7, (32, 1))
            paths = []
            for i, pixels in enumerate((base, base, np.fliplr(base))):
                path = root / f'{i}.png'
                Image.fromarray(pixels).save(path)
                paths.append(str(path))
            for count in (1, 2, 3):
                with self.subTest(count=count):
                    frames = [make(i + 1, float(i), image_path=paths[i])
                              for i in range(count)]
                    result = segment(frames, 'event')
                    self.assertEqual(len(result['scenes']), 1)
                    self.assertEqual(len(result['groups']), int(count >= 2))
                    self.assertEqual(result['ungrouped'], [1] if count == 1 else [])

    def test_burst_split_by_gap(self):
        frames = [make(i + 1, float(i)) for i in range(5)]
        frames += [make(i + 6, 300.0 + i) for i in range(3)]
        result = segment(frames, "event")
        bursts = [g for g in result["groups"] if g.type == "burst"]
        self.assertEqual(len(bursts), 2)
        self.assertEqual([len(g.frames) for g in bursts], [5, 3])
        self.assertEqual(result["ungrouped"], [])
        self.assertEqual(len(result["scenes"]), 1)

    def test_delay_sequence(self):
        frames = [make(i + 1, i * 5.0) for i in range(15)]
        result = segment(frames, "auto")
        delays = [g for g in result["groups"] if g.type == "delay"]
        self.assertEqual(len(delays), 1)
        self.assertEqual(len(delays[0].frames), 15)
        self.assertFalse([g for g in result["groups"] if g.type == "burst"])

    def test_hdr_bracket(self):
        exposures = [1 / 1000, 1 / 250, 1 / 60, 1 / 15]
        frames = [make(i + 1, i * 1.0, exposure=e) for i, e in enumerate(exposures)]
        result = segment(frames, "event")
        self.assertEqual([g.type for g in result["groups"]], ["hdr"])

    def test_group_rules_disable_special_classification_but_keep_burst(self):
        frames = [make(i + 1, i * 1.0, exposure=e)
                  for i, e in enumerate([1 / 1000, 1 / 250, 1 / 60, 1 / 15])]
        disabled = segment(frames, "event", {"hdr": False})
        self.assertEqual([g.type for g in disabled['groups']], ['burst'])
        enabled = segment(frames, "event", {"hdr": True})
        self.assertEqual([g.type for g in enabled['groups']], ['hdr'])

    def test_pano_and_focus_stack_group_rules(self):
        pano = [make(i + 1, i * 1.0, focal=35.0, name=f"IMG_{i + 1:04d}")
                for i in range(4)]
        self.assertEqual([g.type for g in segment(
            pano, "event", {"pano": False})['groups']], ['burst'])
        stack = [make(i + 1, i * 1.0, f_number=8.0, iso=100, focus=i + 1)
                 for i in range(4)]
        self.assertEqual([g.type for g in segment(
            stack, "event", {"focus_stack": False})['groups']], ['burst'])

    def test_panorama(self):
        frames = [
            make(i + 1, i * 1.0, focal=35.0, name=f"IMG_{i + 1:04d}")
            for i in range(4)
        ]
        result = segment(frames, "event")
        self.assertEqual([g.type for g in result["groups"]], ["pano"])

    def test_scene_boundary(self):
        frames = [make(1, 0.0), make(2, 1.0), make(3, 2000.0)]
        result = segment(frames, "event")
        self.assertEqual(len(result["scenes"]), 2)
        self.assertEqual(result["ungrouped"], [3])

    def test_single_frame_ungrouped(self):
        result = segment([make(1, 0.0), make(2, 5000.0)], "event")
        self.assertEqual(result["ungrouped"], [1, 2])

    def test_auto_t_burst_clamped(self):
        frames = [make(i + 1, i * 5.0) for i in range(4)]
        self.assertEqual(compute_t_burst(frames, "auto"), 3.0)

    def test_mixed_no_cross_group_after_delay(self):
        burst_a = [make(i + 1, float(i)) for i in range(3)]
        delay = [make(100 + i, 10.0 + i * 5.0) for i in range(12)]
        burst_b = [make(200 + i, 100.0 + i) for i in range(3)]
        result = segment(burst_a + delay + burst_b, "auto")
        types = sorted(g.type for g in result["groups"])
        self.assertEqual(types, ["burst", "burst", "delay"])


if __name__ == "__main__":
    unittest.main()
