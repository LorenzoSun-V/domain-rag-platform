import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from defectgen import annotations as ann
from defectgen import library
from tests.helpers import square, textured, write_labelme, write_yolo_library


class YoloParseTest(unittest.TestCase):
    names = {0: "Dirty", 1: "Line"}

    def parse(self, text, **kwargs):
        return ann.parse_yolo(text, 200, 100, "a.txt", self.names, **kwargs)

    def test_problems(self):
        text = "\n".join([
            "0 0.1 0.1 0.2 0.1 0.2 0.3",      # 1 fine
            "0 0.1 0.1 x 0.1 0.2 0.3",        # 2 non-numeric
            "0 0.1 0.1 0.2 0.1 0.2",          # 3 odd count
            "0 0.1 0.1 0.2 0.1 1.2 0.3",      # 4 outside [0, 1]
            "5 0.1 0.1 0.2 0.1 0.2 0.3",      # 5 id not in the table
            "1 0.5 0.5 0.6 0.5 0.6 0.6",      # 6 another class, skipped when keep={0}
            "0 0.1 0.1 0.101 0.1 0.101 0.101",  # 7 area below 4 px²
        ])
        found, problems, skipped = self.parse(text, keep={0})
        self.assertEqual([item.index for item in found], [1])
        np.testing.assert_allclose(found[0].polygon, [[20, 10], [40, 10], [40, 30]])
        self.assertEqual({p.where for p in problems if p.level == "annotation"},
                         {"第 2 行", "第 3 行", "第 4 行", "第 5 行", "第 7 行"})
        self.assertEqual(skipped, {"Line": 1})

    def test_without_class_table(self):
        found, problems, skipped = self.parse("0 0.1 0.1 0.2 0.1 0.2 0.3\n7 0.1 0.1 0.2 0.1 0.2 0.3",
                                              keep={0}, strict=False)
        self.assertEqual((len(found), problems, skipped), (1, [], {"ID 7": 1}))


class LabelmeTest(unittest.TestCase):
    def test_lookup_and_checks(self):
        with tempfile.TemporaryDirectory() as folder:
            shapes = [
                ("Dirty", square(10, 10, 20), "polygon"),
                ("Dirty", [[0, 0], [10, 0]], "polygon"),                 # 2 too few points
                ("Dirty", [[5, 5], [30, 5], [30, 30]], "rectangle"),     # 3 not a polygon: warning
                ("dirty", [[-0.5, 40], [30, 40], [30, 60]], "polygon"),  # 4 alias, clipped by 0.5 px
                ("Dirty", [[-1.5, 40], [30, 40], [30, 60]], "polygon"),  # 5 1.5 px outside: error
                ("Line", square(50, 50, 10), "polygon"),                 # 6 another class
            ]
            path = write_labelme(folder, "img", (120, 80), shapes, image_path="C:\\data\\shots\\img.png")
            document, image, name = ann.read_labelme(path)
            self.assertEqual((name, image.size), ("img.png", (120, 80)))
            found, problems, skipped = ann.parse_labelme(document, 120, 80, "img.json",
                                                         aliases={"dirty": "Dirty"}, keep={"Dirty"})
            self.assertEqual([item.index for item in found], [1, 4])
            self.assertEqual(found[1].polygon[:, 0].min(), 0)
            levels = {(p.where, p.level) for p in problems}
            self.assertTrue({("第 2 个 shape", "annotation"), ("第 3 个 shape", "warning"),
                             ("第 4 个 shape", "warning"), ("第 5 个 shape", "annotation")} <= levels)
            self.assertEqual(skipped, {"Line": 1})
            _, problems, _ = ann.parse_labelme(document, 121, 80, "img.json")
            self.assertEqual([p.level for p in problems], ["file"])

    def test_embedded_image(self):
        with tempfile.TemporaryDirectory() as folder:
            path = write_labelme(folder, "only", (64, 48), [("Dirty", square(4, 4, 10), "polygon")],
                                 image_path="missing.png", embed=True)
            _, image, name = ann.read_labelme(path)
            self.assertEqual((name, image.size), (None, (64, 48)))

    def test_settle(self):
        problems = [ann.Problem("annotation", "a", "第 1 行", "x")]
        self.assertFalse(ann.settle([], problems, "a"))
        self.assertEqual(problems[-1].level, "file")
        problems = []
        self.assertFalse(ann.settle([], problems, "a"))
        self.assertEqual(problems[-1].level, "warning")


class ScanTest(unittest.TestCase):
    def test_yolo_scan(self):
        with tempfile.TemporaryDirectory() as folder:
            root = write_yolo_library(Path(folder) / "lib", {
                "train/a": ((300, 200), [(0, square(40, 50, 12)), (1, square(100, 100, 60))]),
                "train/b": ((300, 200), [(0, square(10, 10, 8))]),
                "val/c": ((300, 200), [(0, square(10, 10, 8))]),
            })
            (root / "labels" / "train" / "orphan.txt").write_text("0 0.1 0.1 0.2 0.1 0.2 0.2\n")
            cache = Path(folder) / "cache"
            report = library.scan(library.Spec(root, "yolo", ["train"]), cache)
            self.assertEqual(report["defects"], {"Dirty": 2, "Line": 1})
            self.assertEqual([p["file"] for p in report["problems"]], ["labels/train/orphan.txt"])
            records, features = library.load_index(cache)
            self.assertEqual([r["crop_id"] for r in records], ["train_a_001", "train_a_002", "train_b_001"])
            self.assertEqual(features["signature"].shape, (3, 288))
            self.assertEqual(features["context"].shape, (3, 12, 12, 3))
            first = records[0]
            left, top, right, bottom = first["bbox_xyxy"]
            # 6-decimal YOLO coordinates: 40 px may come back as 39.9999 px, whose floor is 39.
            np.testing.assert_allclose(first["bbox_xyxy"], [40, 50, 53, 63], atol=1)
            self.assertEqual(first["size"], [right - left, bottom - top])
            crop = Image.open(cache / "crops" / "train_a_001.png")
            self.assertEqual(crop.mode, "RGBA")
            source = np.asarray(Image.open(root / "images" / "train" / "a.png").convert("RGB"))
            np.testing.assert_array_equal(np.asarray(crop)[..., :3], source[top:bottom, left:right])
            self.assertTrue((cache / "thumbs" / "train_a_001.jpg").exists())

    def test_labelme_append(self):
        with tempfile.TemporaryDirectory() as folder:
            root, cache = Path(folder) / "lib", Path(folder) / "cache"
            write_labelme(root, "one", (128, 96), [("Dirty", square(20, 20, 10), "polygon")])
            library.scan(library.Spec(root, "labelme"), cache)
            write_labelme(root, "two", (128, 96), [("Dirty", square(30, 30, 9), "polygon"),
                                                   ("Line", square(60, 30, 30), "polygon")])
            report = library.scan(library.Spec(root, "labelme"), cache, only=["two.json"])
            records, features = library.load_index(cache)
            self.assertEqual(report["added"], 2)
            self.assertEqual([r["crop_id"] for r in records], ["one_001", "two_001", "two_002"])
            self.assertEqual(len(features["ring"]), 3)
            self.assertEqual(json.loads((cache / "report.json").read_text())["defects"], {"Dirty": 2, "Line": 1})


class ScanFolderTest(unittest.TestCase):
    def test_missing_or_outside_folders(self):
        with tempfile.TemporaryDirectory() as folder:
            root = write_yolo_library(Path(folder) / "lib", {"train/a": ((300, 200), [(0, square(10, 10, 10))])})
            with self.assertRaisesRegex(ValueError, "子目录不存在"):
                library.list_sources(library.Spec(root, "yolo", ["trian"]))
            with self.assertRaisesRegex(ValueError, "不在"):
                library.list_sources(library.Spec(root, "yolo", ["../.."]))
            with self.assertRaisesRegex(ValueError, "目录不存在"):
                library.list_sources(library.Spec(Path(folder) / "nothing", "labelme"))

    def test_images_sharing_a_stem(self):
        with tempfile.TemporaryDirectory() as folder:
            root = write_yolo_library(Path(folder) / "lib", {
                "train/a": ((300, 200), [(0, square(10, 10, 10))]),
                "train/b": ((300, 200), [(0, square(10, 10, 10))]),
            })
            textured(300, 200).save(root / "images" / "train" / "a.jpg")
            sources, problems = library.list_sources(library.Spec(root, "yolo", ["train"]))
            self.assertEqual(sources, ["images/train/b.png"])
            self.assertEqual(sorted(p.file for p in problems), ["images/train/a.jpg", "images/train/a.png"])


if __name__ == "__main__":
    unittest.main()
