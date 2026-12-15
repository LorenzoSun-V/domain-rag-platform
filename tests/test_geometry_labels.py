import unittest

import numpy as np

from defectgen import categories, geometry, labels


class PromptTest(unittest.TestCase):
    def test_check_prompt(self):
        self.assertIsNone(geometry.check_prompt("a thin dark fiber, 120 px long, 45°, 12×3 px"))
        self.assertIn("中文", geometry.check_prompt("a thin 纤维"))
        self.assertIsNotNone(geometry.check_prompt("a thin fiber，dark"))   # full-width comma
        self.assertIsNotNone(geometry.check_prompt("a thin fiber（dark）"))
        self.assertIsNotNone(geometry.check_prompt("   "))

    def test_parse_geometry(self):
        parsed = geometry.parse_geometry("a thin dark curved fiber, 120 px long, 45 degrees")
        self.assertEqual((parsed["length"], parsed["angle"], parsed["aspect"]), (120.0, 45.0, 0.1))
        parsed = geometry.parse_geometry("a scratch 12x3 px")
        self.assertEqual((parsed["length"], parsed["width"]), (12.0, 3.0))
        parsed = geometry.parse_geometry("a tiny round black particle")
        self.assertEqual((parsed["length"], parsed["aspect"], parsed["angle"]), (16, 1.0, None))

    def test_ranges_and_region(self):
        rng = np.random.default_rng(1)
        drawn = geometry.apply_ranges({"length": None, "width": None, "angle": None, "aspect": None},
                                      {"length": (80, 160), "angle": (0, 180)}, rng)
        self.assertTrue(80 <= drawn["length"] <= 160 and 0 <= drawn["angle"] <= 180)
        geo = {"length": 100.0, "width": 10.0, "angle": 30.0}
        center = geometry.place_region(geo, (0, 0), (500, 400))
        polygon = geometry.region_polygon(geo, center)
        self.assertTrue(polygon.min() >= 0 and polygon[:, 0].max() < 500 and polygon[:, 1].max() < 400)
        with self.assertRaises(ValueError):
            geometry.center_range({"length": 900.0, "width": 10.0, "angle": 0.0}, (500, 400))


class CategoryTest(unittest.TestCase):
    def test_names_and_defaults(self):
        self.assertIsNone(categories.check_name("Solder-2"))
        self.assertIsNotNone(categories.check_name("脏污"))
        self.assertIsNotNone(categories.check_name("a" * 33))
        self.assertEqual((categories.default_category("Line").min_size,
                          categories.default_category("Line").seam_radius), (28, 4))
        self.assertEqual(categories.default_category("Scratch").max_size, 320)


class LabelTest(unittest.TestCase):
    def test_class_tables(self):
        self.assertEqual(labels.read_class_table("Dirty\nLine\n"), {0: "Dirty", 1: "Line"})
        self.assertEqual(labels.read_class_table("names:\n  0: Dirty\n  3: Line\n"), {0: "Dirty", 3: "Line"})
        self.assertEqual(labels.parse_class_names("nc: 2\nnames: [Dirty, Line]\n"), ["Dirty", "Line"])
        self.assertEqual(labels.parse_class_names("names: {'1': Line, '0': Dirty}"), ["Dirty", "Line"])
        with self.assertRaises(ValueError):
            labels.parse_class_names("names:\n  0: Dirty\n  2: Line\n")    # gap: not an export table
        with self.assertRaises(ValueError):
            labels.read_class_table("Dirty\nDirty\n")
        self.assertEqual(labels.table_with(["Dirty", "Line"], "Scratch"), (["Dirty", "Line", "Scratch"], 2))
        self.assertEqual(labels.table_with(["Dirty", "Line"], "Line"), (["Dirty", "Line"], 1))

    def test_exports(self):
        label = labels.make_label(200, 100, [("Dirty", [[0, 0], [100, 50], [210, 100]])])
        line = labels.to_yolo(label, {"Dirty": 4}).split()
        self.assertEqual(line[0], "4")
        self.assertEqual([float(value) for value in line[1:]], [0, 0, 0.5, 0.5, 1, 1])   # clipped to 1
        document = labels.to_labelme(label, "x.png")
        self.assertEqual((document["imagePath"], document["imageWidth"], document["imageData"]), ("x.png", 200, None))
        self.assertEqual(document["shapes"][0]["shape_type"], "polygon")


class RangeTest(unittest.TestCase):
    def test_check_ranges(self):
        self.assertIsNone(geometry.check_ranges({"length": (80, 160), "angle": (-10, 10), "width": None}))
        self.assertIn("未知", geometry.check_ranges({"lenght": (80, 160)}))
        self.assertIn("下限大于上限", geometry.check_ranges({"length": (160, 80)}))
        self.assertIn("大于 0", geometry.check_ranges({"width": (0, 3)}))
        self.assertIn("两个数", geometry.check_ranges({"length": (80,)}))

    def test_conflicts_and_size_words(self):
        ranges = {"length": (80, 160)}
        self.assertEqual(geometry.range_conflicts("a short straight dark hair", ranges), ([], ["short"]))
        self.assertEqual(geometry.range_conflicts("a dark hair, 120 px long", ranges), (["length"], ["long"]))
        self.assertEqual(geometry.range_conflicts("a tiny dark dot", ranges)[0], ["length"])   # tiny reads as 16 px
        self.assertEqual(geometry.range_conflicts("a short dark hair", {"angle": (0, 30)}), ([], []))


if __name__ == "__main__":
    unittest.main()
