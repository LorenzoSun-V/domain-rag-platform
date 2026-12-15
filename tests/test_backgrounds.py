import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

from defectgen import backgrounds
from defectgen.__main__ import _copy_inputs
from tests.helpers import textured


class CheckBackgroundTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_limits(self):
        self.assertEqual(backgrounds.MAX_FILE_BYTES, 300 * 1024 * 1024)  # Q10
        self.assertEqual((backgrounds.MIN_SIDE, backgrounds.MAX_SIDE), (256, 8000))

    def test_accepts_image_and_returns_rgb(self):
        path = self.root / "gray.png"
        textured(300, 260).convert("L").save(path)
        image, reason = backgrounds.check_background(path)
        self.assertIsNone(reason)
        self.assertEqual((image.size, image.mode), ((300, 260), "RGB"))

    def test_rejects_file_over_limit(self):
        path = self.root / "big.png"
        textured(300, 260).save(path)
        with mock.patch.object(backgrounds, "MAX_FILE_BYTES", path.stat().st_size - 1):
            image, reason = backgrounds.check_background(path)
        self.assertIsNone(image)
        self.assertIn("上限", reason)

    def test_rejects_sides_out_of_range(self):
        for size in [(255, 300), (8001, 256)]:
            path = self.root / f"{size[0]}x{size[1]}.png"
            Image.new("RGB", size, (90, 90, 90)).save(path)
            image, reason = backgrounds.check_background(path)
            self.assertIsNone(image)
            self.assertIn(f"{size[0]}×{size[1]}", reason)

    def test_rejects_truncated_and_unknown_files(self):
        whole = self.root / "whole.png"
        textured(300, 260).save(whole)
        truncated = self.root / "truncated.png"
        truncated.write_bytes(whole.read_bytes()[: whole.stat().st_size // 2])
        notes = self.root / "notes.txt"
        notes.write_text("not an image")
        for path, words in [(truncated, "无法解码"), (notes, "不支持")]:
            image, reason = backgrounds.check_background(path)
            self.assertIsNone(image)
            self.assertIn(words, reason)


class CopyInputsTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.source = self.root / "backgrounds"
        self.source.mkdir()
        textured(300, 260, seed=1).save(self.source / "a.png")
        textured(300, 260, seed=2).save(self.source / "b.png")
        Image.new("RGB", (200, 300)).save(self.source / "small.png")

    def tearDown(self):
        self.temp.cleanup()

    def test_skips_bad_images_and_copies_the_rest(self):
        job = self.root / "job"
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            inputs = _copy_inputs(job, [self.source])
        self.assertEqual([item["base_image"] for item in inputs], ["a.png", "b.png"])
        self.assertIn("跳过 small.png", output.getvalue())
        self.assertEqual(sorted(path.name for path in (job / "inputs").iterdir()), ["a.png", "b.png"])

    def test_too_many_backgrounds(self):
        with mock.patch.object(backgrounds, "MAX_PER_TASK", 1), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit):
                _copy_inputs(self.root / "job", [self.source])
        self.assertFalse((self.root / "job").exists())


if __name__ == "__main__":
    unittest.main()
