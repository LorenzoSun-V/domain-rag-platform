"""Multi-class method B, including segmented labels, failed slots and review gates."""

import json
import tempfile
import unittest
from collections import Counter
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import numpy as np

from defectgen import annotations, export, planning, render, runner, tasks, tokens
from tests.test_placement_planning import min_distance
from tests.test_webapp_flow import Platform
from webapp import catalog, exports, jobs, uploads


class MixedBTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.p = Platform(folder.name)
        self.db, self.config = self.p.db, self.p.config
        upload = self.p.upload("owner", [("surface.png", (640, 480))])[0]
        self.rows = [
            {"category": "Dirty", "count": 1, "prompts": ["a dark round dot", "a rough round particle"],
             "scene": "A ceramic surface", "ranges": {"length": [20, 30]}},
            {"category": "Line", "count": 1, "prompts": "a thin fiber", "scene": "",
             "ranges": {"angle": [45, 45], "width": [6, 6]}, "library_ids": [self.p.library_id], "size": [50, 70]}
        ]
        self.body = {"method": "B", "mix": {"mode": "fixed", "classes": self.rows}, "repeats": 2,
                     "upload_ids": [upload["id"]], "resolution": 512, "guidance": 22, "max_attempts": 2,
                     "steps": 16, "preview_seed": 2}

    def preview(self):
        return jobs.preview(self.db, self.config, "owner", self.body)

    def submit(self):
        return jobs.submit(self.db, self.config, "owner", self.body)

    def plan(self):
        job_id = self.submit()
        self.path = self.config.jobs_dir / str(job_id)
        config = json.loads(jobs.get_job(self.db, job_id)["config"])
        return json.loads(json.dumps(tasks.make_plan(config, self.path)))

    def test_references_and_per_class_prompt_cycle(self):
        self.rows[0]["count"] = 2
        self.rows[0]["prompts"].append("an irregular round mark")
        shown = self.preview()
        self.assertEqual(shown["references"], {"Dirty": None, "Line": 5})
        self.assertEqual(shown["class_counts"], {"Dirty": 4, "Line": 2})
        self.assertAlmostEqual(shown["estimate_s"], 6 * 20 * (512 / 768) ** 2)
        plan = self.plan()
        self.assertEqual(plan["class_counts"], shown["class_counts"])
        self.assertEqual(set(planning.prompt_texts(plan)),
                         {tokens.b_prompt_text(p, self.rows[0]["scene"]) for p in self.rows[0]["prompts"]} |
                         {"a thin fiber"})
        for i, item in enumerate(plan["items"]):
            self.assertEqual(item["params"], {"check": "strict", "steps": 16, "resolution": 512,
                                               "guidance": 22, "max_attempts": 2})
            defects = item["defects"]
            self.assertEqual([d["class"] for d in defects], ["Dirty", "Dirty", "Line"])
            for j, dirty in enumerate(defects[:2]):
                self.assertIsNone(dirty["geometry_reference"])
                self.assertEqual(dirty["prompt"], self.rows[0]["prompts"][(2 * i + j) % 3])
                self.assertTrue(20 <= dirty["target"]["length"] <= 30)
            line = defects[-1]
            self.assertEqual(line["geometry_reference"]["library"], catalog.library_key(self.p.library_id))
            self.assertEqual((line["target"]["angle"], line["target"]["width"]), (45, 6))
            for a, b in combinations(defects, 2):
                self.assertGreater(min_distance(a["region_xy"], b["region_xy"], 640, 480), 15)

    def test_real_segmentation_path_and_no_partial_output(self):
        plan = self.plan()
        embeds = {p: p for p in planning.prompt_texts(plan)}
        calls = []

        def draw(generator, text, clean, region, seed, params):
            calls.append(text)
            drawn = clean.astype(np.float32)
            drawn[region > 0] = 0
            return drawn

        with patch.object(render, "_draw", side_effect=draw):
            rec = runner.render_item(self.path, None, embeds, plan, plan["items"][0])
        self.assertEqual(rec["status"], "ok", rec)
        self.assertEqual(set(calls), {"a dark round dot. A ceramic surface", "a thin fiber"})
        self.assertEqual([d["class"] for d in rec["defects"]], ["Dirty", "Line"])
        label = json.loads((self.path / rec["label"]).read_text())
        self.assertEqual([d["class"] for d in label["defects"]], ["Dirty", "Line"])
        for d, polygon in zip(rec["defects"], label["defects"]):
            self.assertEqual(d["polygon_xy"], polygon["polygon"])
            self.assertIn("measured", d)
        with patch.object(render, "draw_defect", return_value=None) as fail:
            failed = runner.render_item(self.path, None, embeds, plan, plan["items"][1])
        self.assertEqual(fail.call_count, 1)
        self.assertEqual(failed["status"], "failed")
        self.assertIn("Dirty", failed["reason"])
        self.assertEqual(len(list((self.path / "outputs/images").iterdir())), 1)

    def test_review_gate_and_exports(self):
        job_id = self.submit()
        self.p.run_worker()
        detail = jobs.job_detail(self.db, self.config, job_id, "owner", False)
        self.assertEqual(detail["ok"], 2, detail["error"])
        self.assertEqual(detail["settings"]["mix"]["classes"][1]["scene"], "")
        self.assertEqual(exports.summary(self.db, job_id)["unreviewed"], 2)
        self.assertEqual(exports.summary(self.db, job_id)["count"], 0)
        jobs.review(self.db, job_id, "owner", False, "keep", [0])
        jobs.review(self.db, job_id, "owner", False, "reject", [1], reason="其他")
        job, records, left = exports.records(self.db, job_id)
        self.assertEqual((len(records), left), (1, 0))
        path = self.config.jobs_dir / str(job_id)
        for fmt in ("yolo", "labelme"):
            files = dict(export.package_entries(path, records, fmt, job["category"], ["Line", "Other"])[0])
            manifest = json.loads(files["manifest.jsonl"])
            self.assertEqual(manifest["classes"], ["Dirty", "Line"])
            self.assertEqual(manifest["review"]["status"], "keep")
            data = files[manifest["label"]]
            if fmt == "yolo":
                self.assertEqual(files["classes.txt"], b"Line\nOther\nDirty\n")
                self.assertEqual([d["class_id"] for d in manifest["defects"]], [2, 0])
                parsed = annotations.parse_yolo(data.decode(), 640, 480, "test.txt", {0: "Line", 2: "Dirty"})
            else:
                parsed = annotations.parse_labelme(json.loads(data), 640, 480, "test.json")
            self.assertFalse(parsed[1])
            self.assertEqual([a.name for a in parsed[0]], ["Dirty", "Line"])

    def test_weighted_without_libraries(self):
        self.body.update(per_image=[1, 3, 5], repeats=10)
        self.body["mix"]["mode"] = "weighted"
        for row, weight in zip(self.rows, [2.5, 1]):
            row.pop("count")
            row.update(library_ids=[], weight=weight)
        self.rows[1]["category"] = "NewFiber"
        shown = self.preview()
        self.assertFalse(self.db.one("SELECT name FROM categories WHERE name='NewFiber'"))
        self.assertEqual(shown["preview_seed"], 2)
        plan = self.plan()
        self.assertTrue(self.db.one("SELECT name FROM categories WHERE name='NewFiber'"))
        self.assertEqual(shown["count_distribution"], Counter(len(i["defects"]) for i in plan["items"]))
        self.assertEqual(shown["class_counts"], Counter(d["class"] for i in plan["items"] for d in i["defects"]))
        self.assertEqual(shown["class_counts"], plan["class_counts"])
        self.assertTrue(all(d["geometry_reference"] is None for i in plan["items"] for d in i["defects"]))

    def test_validation_and_empty_reference_warning(self):
        self.rows[1]["size"] = [150, 200]
        shown = self.preview()
        self.assertEqual(shown["references"]["Line"], 0)
        self.assertTrue(any("Line" in w and "参考" in w for w in shown["warnings"]))
        self.rows[1].update(prompts=["a dark round dot"])
        self.assertTrue(any("相同" in w for w in self.preview()["warnings"]))
        for change in ({"prompts": "a horizontal fiber"}, {"scene": "中文"}, {"ranges": {"width": [3, 1]}},
                       {"prompts": ["okay", 2]}, {"prompts": "带中文"}, {"library_ids": [9999]}):
            with self.subTest(change=change), patch.dict(self.rows[1], change), self.assertRaises(catalog.UserError):
                self.submit()
        self.assertEqual(len(uploads.list_backgrounds(self.db, "owner")), 1)
        self.assertFalse(jobs.list_jobs(self.db, "owner", False))

    def test_generic_prompt_check_agrees_with_confirmation(self):
        prompts = ["a dark dot", " A SMALL   dark surface Defect ", "a small dark surface defect"]
        report = jobs.prompt_report(self.config, "B", prompts)
        self.assertEqual([line["generic"] for line in report["lines"]], [False, True, True])
        self.rows[0].update(prompts=prompts, ranges={})
        generic = [w for w in self.preview()["warnings"] if "通用" in w]
        self.assertEqual(len(generic), 1)
        self.assertIn("Dirty", generic[0])

    def test_unplaceable_or_missing_second_class(self):
        with patch.dict(self.rows[1], {"prompts": "a thin fiber 3000 px long"}):
            job_id = self.submit()
        self.p.run_worker()
        items = jobs.items(self.db, job_id)
        self.assertTrue(all(i["status"] == "failed" and "Line" in i["reason"] for i in items))
        self.assertEqual(exports.summary(self.db, job_id)["count"], 0)

    def test_failed_second_class_cannot_be_reviewed_or_exported(self):
        self.body["preview_seed"] = 4  # 4 + 100 = 104, the fake model misses the second slot.
        job_id = self.submit()
        self.p.run_worker()
        first, second = jobs.items(self.db, job_id)
        self.assertEqual(first["status"], "failed")
        self.assertIn("Line", first["reason"])
        self.assertEqual(second["review"], "unreviewed")
        jobs.review(self.db, job_id, "owner", False, "keep", [0, 1])
        self.assertEqual(exports.summary(self.db, job_id)["count"], 1)
