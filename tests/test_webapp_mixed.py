"""Method A, from per-class settings to the labels a training package contains."""

import io
import json
import tempfile
import unittest
import zipfile
from collections import Counter
from copy import deepcopy
from itertools import combinations
from pathlib import Path
from unittest import mock

import numpy as np

from defectgen import annotations, export, labels, planning, render, runner, tasks
from tests.test_placement_planning import min_distance
from tests.test_webapp_flow import Platform
from webapp import catalog, exports, jobs, uploads


class MixedTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.p = Platform(temp.name)
        self.db, self.config = self.p.db, self.p.config
        upload = self.p.upload("s", [("board.png", (640, 480))])[0]
        self.rows = [
            {"category": "Dirty", "count": 2, "library_ids": [self.p.library_id], "size": [8, 128],
             "prompt": "Blend the speck."},
            {"category": "Line", "count": 1, "library_ids": [self.p.library_id], "size": [50, 70],
             "prompt": "Blend the fiber."},
        ]
        self.form = {"method": "A", "mix": {"mode": "fixed", "classes": self.rows},
                     "upload_ids": [upload["id"]], "repeats": 2, "preview_seed": 124}

    def preview(self):
        return jobs.preview(self.db, self.config, "s", self.form)

    def submit(self):
        return jobs.submit(self.db, self.config, "s", self.form)

    def test_long_blending_prompts_grouped_by_text(self):
        with mock.patch("webapp.jobs.tokens.counter", return_value=lambda text: 129):
            separate = [w for w in self.preview()["warnings"] if "token" in w]
            self.assertEqual(len(separate), 2)
            for row, warning in zip(self.rows, separate):
                self.assertIn(row["category"], warning)
                self.assertIn(row["prompt"], warning)
            self.rows[1]["prompt"] = self.rows[0]["prompt"]
            shared = [w for w in self.preview()["warnings"] if "token" in w]
            self.assertEqual(len(shared), 1)
            self.assertIn("Dirty、Line", shared[0])

    def test_fixed_review_export_and_roundtrip(self):
        self.form["repeats"] = 3
        shown = self.preview()
        self.assertEqual((shown["per_image"], shown["estimate_s"]), (3, 22.5))
        self.assertEqual(shown["reuse"]["by_class"]["Dirty"], {"candidates": 5, "needed": 6, "reuses": 1})
        self.assertEqual(shown["reuse"]["reuses"], 1)  # Five other-class candidates cannot fill this gap.
        job_id = self.submit()
        self.p.run_worker()
        job = jobs.job_detail(self.db, self.config, job_id, "s", False)
        self.assertEqual((job["status"], job["ok"], job["failed"]), ("done", 3, 0))
        self.assertEqual(job["settings"]["mix"], shown["mix"])
        self.assertEqual(job["plan"]["reuse"], shown["reuse"])
        self.assertEqual(len(job["libraries"]), 1)
        for name in ("Dirty", "Line"):
            self.assertEqual(jobs.list_jobs(self.db, "s", False, category=name)[0]["id"], job_id)
        self.assertFalse(jobs.list_jobs(self.db, "s", False, category="Dirt"))
        self.assertEqual(jobs.items(self.db, job_id)[0]["classes"], ["Dirty", "Line"])
        item = jobs.item_detail(self.db, self.config, job_id, 0)
        expected = ["Dirty", "Dirty", "Line"]
        self.assertEqual([d["class"] for d in item["record"]["defects"]], expected)
        self.assertEqual([d["radius"] for d in item["record"]["defects"]], [3, 3, 4])
        for a, b in combinations(item["polygons"], 2):
            self.assertGreaterEqual(min_distance(a, b, 640, 480), 15)
        jobs.review(self.db, job_id, "s", False, "reject", [1], reason="其他")
        summary = exports.summary(self.db, job_id)
        self.assertEqual(summary["count"], 2)
        self.assertEqual(summary["class_tables"][-1]["class_ids"], {"Dirty": 0, "Line": 1})
        choice = {"kind": "text", "text": "Line\nOther"}
        name, stream, settle = exports.download(self.db, self.config, job_id, "yolo", choice)
        data = b"".join(stream)
        settle()
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            def read(filename):
                return archive.read(f"{name[:-4]}/{filename}").decode()
            table = labels.read_class_table(read("classes.txt"))
            self.assertEqual(table, {0: "Line", 1: "Other", 2: "Dirty"})
            self.assertEqual(labels.read_class_table(read("data.yaml")), table)
            records = [json.loads(line) for line in read("manifest.jsonl").splitlines()]
            self.assertEqual([r["id"] for r in records], ["board__mixed__01", "board__mixed__03"])
            first = records[0]
            self.assertNotIn("class", first)
            self.assertEqual(first["class_ids"], {"Dirty": 2, "Line": 0})
            self.assertEqual([d["class_id"] for d in first["defects"]], [2, 2, 0])
            yolo, issues, _ = annotations.parse_yolo(read(first["label"]), 640, 480, first["label"], table)
            self.assertFalse(issues)
        saved = exports.save(self.db, self.config, job_id, "labelme", None, "", wait=True)
        folder = Path(exports.wait_for(self.db, saved)["path"])
        document = json.loads((folder / "images/board__mixed__01.json").read_text())
        shapes, issues, _ = annotations.parse_labelme(document, 640, 480, "board.json")
        self.assertFalse(issues)
        for result in (shapes, yolo):
            self.assertEqual([a.name for a in result], expected)
            for annotation, polygon in zip(result, item["polygons"]):
                np.testing.assert_allclose(annotation.polygon, polygon, atol=1e-4)

    def test_weighted_random_plan_matches_confirmation(self):
        self.form.pop("preview_seed")
        self.form.update(repeats=10, per_image=[1, 3])
        self.form["mix"]["mode"] = "weighted"
        for row, weight in zip(self.rows, [1, 2.5]):
            del row["count"]
            row["weight"] = weight
        shown = self.preview()
        self.form["preview_seed"] = shown["preview_seed"]
        job_id = self.submit()
        self.p.run_worker()
        job = jobs.job_detail(self.db, self.config, job_id, "s", False)
        self.assertEqual(job["settings"]["seed"], shown["preview_seed"])
        self.assertEqual(job["ok"], 10)
        self.assertEqual(job["plan"]["reuse"], shown["reuse"])
        records = [json.loads(r["record"]) for r in self.db.all("SELECT record FROM items ORDER BY seq")]
        actual = [[d["class"] for d in rec["defects"]] for rec in records]
        self.assertEqual(Counter(map(len, actual)), shown["count_distribution"])
        self.assertEqual(actual, planning.category_draws(self.form, shown["preview_seed"], 10))
        self.assertEqual(Counter(c for row in actual for c in row),
                         {c: counts["needed"] for c, counts in shown["reuse"]["by_class"].items()})

    def test_per_class_libraries_prompts_and_saved_plan(self):
        second = catalog.register_library(self.db, self.config, "another", self.p.library_root, "yolo", ["train"])
        catalog.run_next_scan(self.db, self.config)
        self.rows[1]["library_ids"] = [second]
        job_id = self.submit()
        job_dir = self.config.jobs_dir / str(job_id)
        settings = json.loads(jobs.get_job(self.db, job_id)["config"])
        plan = json.loads(json.dumps(tasks.make_plan(settings, job_dir)))
        texts = planning.prompt_texts(plan)
        self.assertEqual(set(texts), {row["prompt"] for row in self.rows})
        called = []

        def blend(generator, embed, image, *args):
            called.append(embed)
            return image

        with mock.patch.object(render, "_flux", side_effect=blend):
            record = runner.render_item(job_dir, None, {p: p for p in texts}, plan, plan["items"][0])
        self.assertEqual(record["status"], "ok", record)
        self.assertEqual(called, ["Blend the speck.", "Blend the speck.", "Blend the fiber."])
        self.assertEqual([d["reference"]["library"] for d in record["defects"]],
                         [catalog.library_key(i) for i in (self.p.library_id, self.p.library_id, second)])
        record["defects"][0]["class"] = "Line"
        with self.assertRaisesRegex(ValueError, "不一致"):
            export.package_entries(job_dir, [record], "labelme", plan["category"])

    def test_disable_between_preview_and_submit(self):
        self.preview()
        catalog.update_category(self.db, "Line", {"enabled": False})
        self.assertNotIn("Line", catalog.mix_libraries(self.db)[0]["counts"])
        with self.assertRaisesRegex(catalog.UserError, "停用"):
            self.submit()
        catalog.update_category(self.db, "Line", {"enabled": True})
        catalog.set_library_enabled(self.db, self.p.library_id, False)
        self.assertFalse(catalog.mix_libraries(self.db))
        with self.assertRaisesRegex(catalog.UserError, "底库"):
            self.submit()
        self.assertEqual(len(uploads.list_backgrounds(self.db, "s")), 1)

    def test_no_partial_mixed_images(self):
        original = planning.place
        counter = 0

        def fail_third(*args):
            nonlocal counter
            counter += 1
            return None if counter == 3 else original(*args)

        job_id = self.submit()
        with mock.patch.object(planning, "place", side_effect=fail_third):
            self.p.run_worker()
        first, second = jobs.items(self.db, job_id)
        self.assertEqual((first["status"], first["defects"]), ("failed", 0))
        self.assertIn("Line", first["reason"])
        self.assertEqual((second["status"], second["defects"]), ("ok", 3))
        self.assertEqual(exports.summary(self.db, job_id)["count"], 1)

    def test_invalid_mix_rejected_before_consuming_backgrounds(self):
        initial = deepcopy(self.form)
        for change in ({"count": 0}, {"count": 1.5}, {"count": 5}, {"category": "Line"}, {"library_ids": []},
                       {"library_ids": [9999]}, {"size": [300, 200]}, {"size": [100, 120]}, {"prompt": "中文"}):
            self.form = deepcopy(initial)
            self.form["mix"]["classes"][0].update(change)
            with self.subTest(change=change), self.assertRaises(catalog.UserError):
                self.submit()
        for mode, value in (("random", 1), ("weighted", 0), ("weighted", -1), ("weighted", True)):
            self.form = deepcopy(initial)
            self.form["mix"]["mode"] = mode
            for row in self.form["mix"]["classes"]:
                row["weight"] = value
            with self.assertRaises(catalog.UserError):
                self.preview()
        self.form = initial
        self.form["method"] = "C"
        with self.assertRaisesRegex(catalog.UserError, "方案只能是"):
            self.submit()
        self.form["method"] = "A"
        self.form["mix"]["classes"].pop()
        with self.assertRaises(catalog.UserError):
            self.preview()
        self.assertEqual(len(uploads.list_backgrounds(self.db, "s")), 1)
        self.assertFalse(jobs.list_jobs(self.db, "s", False))
