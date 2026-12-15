import tempfile
import unittest
from pathlib import Path

import numpy as np

from defectgen import library, planning
from defectgen.placement import GAP, TOP_VIEWS, Occupancy, Options, Pool, Target, build_pool, place
from tests.helpers import square, textured, write_yolo_library


def scanned_library(folder, count=6):
    images = {f"train/s{n}": ((400, 300), [(0, square(30 + 40 * n, 60 + 20 * n, 10 + n))]) for n in range(count)}
    root = write_yolo_library(Path(folder) / "lib", images)
    cache = Path(folder) / "cache"
    library.scan(library.Spec(root, "yolo", ["train"]), cache)
    records, features = library.load_index(cache)
    return [("lib", records, features)], cache


def min_distance(first, second, width, height):
    """Smallest pixel distance between two rasterised polygons."""
    import cv2
    from defectgen.patches import polygon_mask
    a = np.asarray(polygon_mask(first, width, height)) > 0
    b = np.asarray(polygon_mask(second, width, height)) > 0
    distance = cv2.distanceTransform((~a).astype(np.uint8), cv2.DIST_L2, 5)
    return float(distance[b].min())


class OccupancyTest(unittest.TestCase):
    def test_gap(self):
        occupancy = Occupancy(300, 300)
        occupancy.add(square(100, 100, 20))
        self.assertFalse(occupancy.free(square(110, 110, 20)))             # overlap
        self.assertFalse(occupancy.free(square(120 + GAP - 6, 100, 20)))   # closer than GAP
        self.assertTrue(occupancy.free(square(120 + GAP + 3, 100, 20)))
        self.assertTrue(occupancy.free(square(10, 10, 20)))


class PlaceTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.libraries, self.cache = scanned_library(self.folder.name)
        rgb = np.asarray(textured(400, 300, seed=9))
        self.target = Target(rgb, library.image_signature(rgb))

    def tearDown(self):
        self.folder.cleanup()

    def test_unused_defects_keep_their_relative_position(self):
        pool = build_pool(self.libraries, "Dirty", Options())
        found = place(pool, self.target, np.random.default_rng(0), Options())
        entry = pool.entries[found.index]
        x0, y0, x1, y1 = entry["bbox_xyxy"]
        self.assertEqual((found.x, found.y), (round((x0 + x1) / 2 - (x1 - x0) / 2), round((y0 + y1) / 2 - (y1 - y0) / 2)))
        self.assertFalse(found.reused)

    def test_reuse_moves_the_defect(self):
        pool = build_pool(self.libraries, "Dirty", Options())
        pool.counts[:] = 1
        rng = np.random.default_rng(0)
        spots = set()
        for _ in range(10):
            found = place(pool, self.target, rng, Options())
            self.assertTrue(found.reused)
            spots.add((found.index, found.x, found.y))
            pool.counts[found.index] += 1
        self.assertGreater(len(spots), 5)

    def test_does_not_fit(self):
        pool = build_pool(self.libraries, "Dirty", Options())
        small = Target(np.zeros((200, 200, 3), np.uint8), self.target.signature)
        self.assertIsNone(place(pool, small, np.random.default_rng(0), Options()))   # window 256 > 200

    def test_size_range_and_scale(self):
        self.assertEqual(len(build_pool(self.libraries, "Dirty", Options(min_size=12, max_size=14))), 3)
        options = Options(min_size=20, max_size=30, scale=(1.5, 2.0), rotation="right")
        pool = build_pool(self.libraries, "Dirty", options)
        found = place(pool, self.target, np.random.default_rng(0), options)
        self.assertTrue(20 <= max(found.size) <= 30 and found.rotation in (0, 90, 180, 270))

    def test_plan_a_several_defects(self):
        options = Options()
        pool = build_pool(self.libraries, "Dirty", options)
        background = Path(self.folder.name) / "bg.png"
        textured(400, 300, seed=5).save(background)
        plan = planning.plan_a([("inputs/bg.png", background, "bg"), ("inputs/bg2.png", background, "bg")], pool, {
            "category": "Dirty", "prompt": "p", "steps": 18, "repeats": 2, "per_image": 3, "radius": 3,
            "options": options}, seed=100)
        names = [item["name"] for item in plan["items"]]
        self.assertEqual(names, ["bg__Dirty__01", "bg__Dirty__02", "bg_2__Dirty__01", "bg_2__Dirty__02"])
        self.assertEqual([item["seed"] for item in plan["items"]], [100, 1100, 2100, 3100])
        for item in plan["items"]:
            defects = item["defects"]
            self.assertEqual(len(defects), 3)
            self.assertEqual([d["seed"] for d in defects], [item["seed"], item["seed"] + 100, item["seed"] + 200])
            self.assertEqual(len({d["crop"] for d in defects}), 3)
            for first in range(3):
                for second in range(first + 1, 3):
                    self.assertGreater(min_distance(defects[first]["polygon_xy"], defects[second]["polygon_xy"],
                                                    400, 300), GAP)
        self.assertEqual(plan["reuse"], {"candidates": 6, "needed": 12, "reuses": 6})
        job = Path(self.folder.name) / "job"
        planning.copy_plan_crops(plan, job, {"lib": self.cache})
        self.assertEqual(len(list((job / "plan_crops").iterdir())), 6)


class PlanBTest(unittest.TestCase):
    def test_without_library(self):
        with tempfile.TemporaryDirectory() as folder:
            background = Path(folder) / "bg.png"
            textured(600, 400).save(background)
            plan = planning.plan_b([("inputs/bg.png", background, "bg")], None, {
                "category": "Line", "prompts": ["a thin dark fiber", "a dark hair, 45 degrees"], "scene": "",
                "repeats": 1, "per_image": 2, "params": {"steps": 28, "guidance": 30.0, "resolution": 768,
                                                         "max_attempts": 3}}, seed=7)
            defects = plan["items"][0]["defects"]
            self.assertEqual([d["prompt"] for d in defects], ["a thin dark fiber", "a dark hair, 45 degrees"])
            self.assertEqual([d["seed"] for d in defects], [7, 107])
            self.assertEqual(defects[1]["target"]["angle"], 45.0)
            self.assertEqual(defects[0]["target"]["length"], 48.0)     # default size without a library
            self.assertEqual(plan["items"][0]["params"]["check"], "strict")
            self.assertGreater(min_distance(defects[0]["region_xy"], defects[1]["region_xy"], 600, 400), GAP)

    def test_names(self):
        self.assertEqual(planning.item_names(["a", "a", "a_2"], "Dirty", 1),
                         [["a__Dirty__01"], ["a_2__Dirty__01"], ["a_2_2__Dirty__01"]])


class SearchBeyondClosestViewsTest(unittest.TestCase):
    def test_small_defect_after_the_closest_views(self):
        """The TOP_VIEWS closest defects are all too large for the image; a farther one fits."""
        rgb = np.asarray(textured(400, 300, seed=9))
        signature = library.image_signature(rgb)
        count, grid = TOP_VIEWS + 5, library.CONTEXT_GRID
        entries, rows = [], []
        for number in range(count):
            side = 280 if number < TOP_VIEWS else 20   # a 280 px patch needs a 376 px window > 300 px
            entries.append({"class": "Dirty", "size": [side, side], "points": square(0, 0, side),
                            "bbox_xyxy": [10, 10, 10 + side, 10 + side], "image_size": [400, 300]})
            rows.append(signature + (0.0 if number < TOP_VIEWS else 5.0))
        pool = Pool(entries, {"signature": np.stack(rows), "context": np.zeros((count, grid, grid, 3)),
                              "ring": np.ones((count, grid, grid), bool)})
        options = Options(rotation="right")   # transforms on: no fits() filter before the search
        found = place(pool, Target(rgb, signature), np.random.default_rng(0), options)
        self.assertIsNotNone(found)
        self.assertGreaterEqual(found.index, TOP_VIEWS)


if __name__ == "__main__":
    unittest.main()
