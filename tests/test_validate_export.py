import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from defectgen import export, labels, library, validate
from defectgen.manifest import append_manifest
from tests.helpers import square, textured, write_labelme, write_yolo_library


class YoloUploadTest(unittest.TestCase):
    def test_batch(self):
        with tempfile.TemporaryDirectory() as folder:
            upload = write_yolo_library(Path(folder) / "up", {
                "good": ((200, 160), [(0, square(20, 20, 10)), (1, square(80, 80, 40))]),
                "big": ((200, 160), [(0, square(20, 20, 120))]),        # 121 px > Dirty 92: warning
                "lines_only": ((200, 160), [(1, square(20, 20, 40))]),  # nothing of Dirty: not imported
            })
            textured(64, 64).save(upload / "images" / "no_label.png")
            (upload / "labels" / "no_image.txt").write_text("0 0.1 0.1 0.2 0.1 0.2 0.2\n")
            report = validate.check_upload(upload, "yolo", "Dirty", size_range=(8, 92))
            self.assertEqual(report.class_id, 0)                   # from classes.txt
            self.assertEqual(sorted(item.image_name for item in report.accepted), ["big.png", "good.png"])
            self.assertEqual(report.skipped, {"Line": 2})
            reasons = {(p.file, p.level): p.reason for p in report.problems}
            self.assertIn(("images/no_label.png", "file"), reasons)
            self.assertIn(("labels/no_image.txt", "file"), reasons)
            self.assertIn(("images/lines_only.png", "warning"), reasons)
            self.assertTrue(any("121 px" in p.reason for p in report.problems))

            target = Path(folder) / "uploaded"
            first = validate.import_accepted(report, target, "Dirty")
            second = validate.import_accepted(report, target, "Dirty")
            self.assertEqual(sorted(first), ["big.json", "good.json"])
            self.assertEqual(sorted(second), ["big_2.json", "good_2.json"])
            document = json.loads((target / "good.json").read_text())
            self.assertEqual([shape["label"] for shape in document["shapes"]], ["Dirty"])
            report = library.scan(library.Spec(target, "labelme"), Path(folder) / "cache", only=first + second)
            self.assertEqual(report["defects"], {"Dirty": 4})

    def test_choose_class_id_without_table(self):
        with tempfile.TemporaryDirectory() as folder:
            upload = write_yolo_library(Path(folder) / "up", {"x": ((100, 100), [(3, square(10, 10, 10))])})
            (upload / "classes.txt").unlink()
            report = validate.check_upload(upload, "yolo", "Scratch")
            self.assertEqual((len(report.accepted), report.skipped), (0, {"ID 3": 1}))
            report = validate.check_upload(upload, "yolo", "Scratch", class_id=3)
            self.assertEqual(len(report.accepted), 1)


class LabelmeUploadTest(unittest.TestCase):
    def test_alias_and_orphans(self):
        with tempfile.TemporaryDirectory() as folder:
            write_labelme(folder, "a", (100, 80), [("脏污", square(10, 10, 10), "polygon")])
            textured(50, 50).save(Path(folder) / "lonely.png")
            report = validate.check_upload(folder, "labelme", "Dirty", aliases={"脏污": "Dirty"})
            self.assertEqual(len(report.accepted), 1)
            self.assertEqual([(p.file, p.level) for p in report.problems], [("lonely.png", "warning")])


class AllLabelsTest(unittest.TestCase):
    def test_labelme_takes_every_label(self):
        with tempfile.TemporaryDirectory() as folder:
            write_labelme(folder, "a", (200, 160), [("Break", square(10, 10, 20), "polygon"),
                                                   ("脏污", square(60, 60, 20), "polygon"),
                                                   ("Glue", square(100, 20, 50), "polygon")])
            write_labelme(folder, "b", (200, 160), [("bad name", square(10, 10, 20), "polygon")])
            ranges = {"Glue": (8, 40)}
            report = validate.check_upload(folder, "labelme", validate.ALL, aliases={"脏污": "Dirty"},
                                           size_range=lambda name: ranges.get(name, (1, 1000)))
            self.assertEqual(report.summary()["classes"], {"Break": 1, "Dirty": 1, "Glue": 1})
            self.assertEqual(report.skipped, {})
            reasons = [(p.file, p.level, p.reason) for p in report.problems]
            self.assertTrue(any(file == "b.json" and level == "annotation" and "bad name" in reason
                                for file, level, reason in reasons), reasons)
            self.assertTrue(any(file == "b.json" and level == "file" for file, level, _ in reasons))
            self.assertTrue(any("51 px" in reason and "Glue" in reason for _, _, reason in reasons), reasons)
            target = Path(folder) / "lib"
            validate.import_accepted(report, target)
            document = json.loads((target / "a.json").read_text())
            self.assertEqual([shape["label"] for shape in document["shapes"]], ["Break", "Dirty", "Glue"])

    def test_yolo_needs_a_table(self):
        with tempfile.TemporaryDirectory() as folder:
            upload = write_yolo_library(Path(folder) / "up", {"x": ((100, 100), [(0, square(10, 10, 10)),
                                                                                 (1, square(50, 50, 20))])})
            report = validate.check_upload(upload, "yolo", validate.ALL, class_id=1)
            self.assertEqual(report.summary()["classes"], {"Dirty": 1, "Line": 1})
            self.assertIsNone(report.class_id)
            (upload / "classes.txt").unlink()
            report = validate.check_upload(upload, "yolo", validate.ALL)
            self.assertEqual(len(report.accepted), 0)
            self.assertEqual([p.level for p in report.problems], ["file"])
            self.assertIn("classes.txt", report.problems[0].reason)


class ExportTest(unittest.TestCase):
    def make_job(self, folder, method):
        job = Path(folder) / "job7"
        (job / "outputs" / "images").mkdir(parents=True)
        (job / "outputs" / "labels").mkdir()
        (job / "plan.json").write_text(json.dumps({"method": method, "category": "Scratch", "items": []}))
        for name, review in (("a__Scratch__01", "keep"), ("b__Scratch__01", "unreviewed"),
                             ("c__Scratch__01", "reject")):
            textured(100, 50).save(job / "outputs" / "images" / f"{name}.png")
            labels.write_json(job / "outputs" / "labels" / f"{name}.json",
                              labels.make_label(100, 50, [("Scratch", square(10, 10, 20))]))
            append_manifest(job, {"id": name, "status": "ok", "class": "Scratch", "method": method, "seed": 1,
                                  "steps": 18, "image": f"outputs/images/{name}.png",
                                  "label": f"outputs/labels/{name}.json", "review": {"status": review},
                                  "defects": []})
        append_manifest(job, {"id": "d__Scratch__01", "status": "failed", "reason": "x"})
        return job

    def test_yolo_package(self):
        with tempfile.TemporaryDirectory() as folder:
            job = self.make_job(folder, "A")
            when = datetime(2026, 12, 9, 18, 0, 0)
            path, files = export.export(job, Path(folder) / "out", "yolo", ["Dirty", "Line"], when=when)
            self.assertEqual(path.name, "job7_Scratch_20261209-180000")
            self.assertEqual(sorted(p.name for p in (path / "images").iterdir()), ["a__Scratch__01.png", "b__Scratch__01.png"])
            self.assertEqual((path / "classes.txt").read_text(), "Dirty\nLine\nScratch\n")
            self.assertEqual((path / "labels" / "a__Scratch__01.txt").read_text().split()[:3], ["2", "0.10000000", "0.20000000"])
            entry = json.loads((path / "manifest.jsonl").read_text().splitlines()[0])
            self.assertEqual((entry["class_id"], entry["label"]), (2, "labels/a__Scratch__01.txt"))
            self.assertEqual(files, 2 * 2 + 3)
            self.assertFalse(any(".partial" in p.name for p in (Path(folder) / "out").iterdir()))
            with self.assertRaises(FileExistsError):
                export.export(job, Path(folder) / "out", "yolo", ["Dirty"], when=when)

    def test_labelme_package_method_b(self):
        with tempfile.TemporaryDirectory() as folder:
            job = self.make_job(folder, "B")
            path, _ = export.export(job, Path(folder) / "out", "labelme")
            names = sorted(p.name for p in (path / "images").iterdir())
            self.assertEqual(names, ["a__Scratch__01.json", "a__Scratch__01.png"])   # only kept results
            document = json.loads((path / "images" / "a__Scratch__01.json").read_text())
            self.assertEqual((document["imagePath"], document["shapes"][0]["label"]), ("a__Scratch__01.png", "Scratch"))
            self.assertNotIn("class_id", json.loads((path / "manifest.jsonl").read_text()))


class YoloClassTableTest(unittest.TestCase):
    def upload(self, folder):
        return write_yolo_library(Path(folder) / "up", {"x": ((300, 200), [(0, square(10, 10, 10))])})

    def test_table_without_the_category(self):
        with tempfile.TemporaryDirectory() as folder:
            upload = self.upload(folder)   # classes.txt: Dirty, Line
            report = validate.check_upload(upload, "yolo", "Scratch")
            self.assertEqual((report.accepted, report.class_id), ([], None))   # never id 0 = Dirty by default
            self.assertEqual([(p.file, p.level) for p in report.problems], [("classes.txt", "file")])
            self.assertIn("class id", report.problems[0].reason)
            report = validate.check_upload(upload, "yolo", "Scratch", class_id=0)
            self.assertEqual((len(report.accepted), report.class_id), (1, 0))

    def test_broken_table(self):
        with tempfile.TemporaryDirectory() as folder:
            upload = self.upload(folder)
            for content in (b"Dirty\nDirty\n", b"", b"\xff\xfe\x00bad"):
                (upload / "classes.txt").write_bytes(content)
                report = validate.check_upload(upload, "yolo", "Dirty")
                self.assertEqual(report.accepted, [], content)
                self.assertTrue(report.problems[0].reason.startswith("类别表无法读取"), report.problems[0].reason)
            report = validate.check_upload(upload, "yolo", "Dirty", class_id=0)
            self.assertEqual(len(report.accepted), 1)

    def test_accepted_items_hold_no_pixels(self):
        with tempfile.TemporaryDirectory() as folder:
            item = validate.check_upload(self.upload(folder), "yolo", "Dirty").accepted[0]
            self.assertEqual((item.size, item.embedded), ((300, 200), None))
            write_labelme(Path(folder) / "lm", "e", (120, 90), [("Dirty", square(10, 10, 10), "polygon")], embed=True)
            item = validate.check_upload(Path(folder) / "lm", "labelme", "Dirty").accepted[0]
            self.assertEqual((item.size, item.embedded.size), ((120, 90), (120, 90)))
            validate.import_accepted(validate.Report(accepted=[item]), Path(folder) / "lib", "Dirty")
            self.assertTrue((Path(folder) / "lib" / "e.png").exists())


class ExportFailureTest(unittest.TestCase):
    def test_nothing_to_export(self):
        with tempfile.TemporaryDirectory() as folder:
            job = Path(folder) / "job"
            job.mkdir()
            (job / "plan.json").write_text(json.dumps({"method": "B", "category": "Line", "items": []}))
            append_manifest(job, {"id": "x", "status": "ok", "review": {"status": "unreviewed"}})
            with self.assertRaisesRegex(ValueError, "复核"):
                export.export(job, Path(folder) / "out", "labelme")
            self.assertFalse((Path(folder) / "out").exists())

    def test_failed_export_leaves_nothing(self):
        with tempfile.TemporaryDirectory() as folder:
            job = ExportTest().make_job(folder, "A")
            (job / "outputs" / "images" / "b__Scratch__01.png").unlink()
            with self.assertRaises(FileNotFoundError):
                export.export(job, Path(folder) / "out", "labelme")
            self.assertEqual(list((Path(folder) / "out").iterdir()), [])


if __name__ == "__main__":
    unittest.main()
