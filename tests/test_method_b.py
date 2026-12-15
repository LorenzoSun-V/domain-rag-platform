"""M4: method B pages and review (PRD 5.5, 5.7): prompt checks with T5 token counts, batch
review, and reject reasons in the task's manifest. No torch, no GPU; the token counts use a small
tokenizer made here, so the tests do not need the model files."""

import json
import tempfile
import threading
import unittest
from pathlib import Path

try:
    import tokenizers
except ImportError:   # the counts are then not shown; the rest still runs
    tokenizers = None

from defectgen import categories, tasks, tokens
from webapp import exports, jobs, storage
from webapp.catalog import UserError

from tests.test_webapp_flow import Platform

REAL_TOKENIZER = Path("/data01/JJJ/bigmodels/Domain-RAG/model/FLUX.1-Fill-dev/tokenizer_2/tokenizer.json")


def word_tokenizer(model_dir):
    """A tokenizer.json that counts words, plus one for </s> as T5 does."""
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    words = ["<unk>", "</s>"]
    tokenizer = Tokenizer(models.WordLevel({word: number for number, word in enumerate(words)}, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.post_processor = processors.TemplateProcessing(single="$A </s>", special_tokens=[("</s>", 1)])
    folder = Path(model_dir) / "tokenizer_2"
    folder.mkdir(parents=True)
    tokenizer.save(str(folder / "tokenizer.json"))
    return model_dir


class PromptCheckTest(unittest.TestCase):   # F-B-1, F-B-2, F-B-3, F-B-8
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.p = Platform(self.temp.name)
        self.p.config.model_dir = Path(self.temp.name) / "no-model"

    def tearDown(self):
        self.temp.cleanup()

    def test_without_a_tokenizer_there_are_no_counts(self):
        report = jobs.prompt_report(self.p.config, "B", ["a dark hair, 120 px long"], "on a wafer", {})
        self.assertFalse(report["counted"])
        self.assertIsNone(report["lines"][0]["tokens"])
        self.assertEqual(report["lines"][0]["geometry"]["length"], 120)

    @unittest.skipIf(tokenizers is None, "tokenizers is not installed")
    def test_counts_and_limits(self):
        self.p.config.model_dir = word_tokenizer(Path(self.temp.name) / "model")
        report = jobs.prompt_report(self.p.config, "B", "a dark hair\n\nlong scratch 80 px", "on a wafer", {})
        self.assertTrue(report["counted"])
        self.assertEqual(report["limit"], tokens.B_TOKENS)
        # "a dark hair. on a wafer": 6 words, the full stop, and </s>
        self.assertEqual([line["tokens"] for line in report["lines"]], [8, 9])
        report = jobs.prompt_report(self.p.config, "A", ["blend the edge"], "ignored for A")
        self.assertEqual((report["limit"], report["lines"][0]["tokens"]), (tokens.A_TOKENS, 4))

        long = " ".join(["dark"] * 300)
        added = self.p.upload("s1", [("a.png", (400, 300))])
        form = {"method": "B", "category": "Dirty", "prompts": [long], "scene": "",
                "upload_ids": [entry["id"] for entry in added]}
        warnings = jobs.preview(self.p.db, self.p.config, "s1", form)["warnings"]
        self.assertTrue(any("301 个 token" in text and "截断" in text for text in warnings), warnings)

    def test_errors_shown_line_by_line(self):
        report = jobs.prompt_report(self.p.config, "B", ["a dark hair", "一根头发", "a hair 120 px long"],
                                    "晶圆表面", {"length": [80, 160]})
        first, second, third = report["lines"]
        self.assertIsNone(first["error"])
        self.assertIn("中文", second["error"])
        self.assertEqual(third["clash"], ["length"])
        self.assertIn("中文", report["scene_error"])
        self.assertIn("下限大于上限", jobs.prompt_report(self.p.config, "B", ["x"], "", {"angle": [90, 10]})["range_error"])
        self.assertEqual(jobs.prompt_report(self.p.config, "B", ["x"], "", {"length": ["a", 3]})["range_error"], "范围要填数字")

    def test_size_words_read_as_numbers_still_clash(self):   # M1 decision, kept in M4: tiny is a length
        line = jobs.prompt_report(self.p.config, "B", ["a tiny round black particle"], "", {"length": [80, 160]})["lines"][0]
        self.assertEqual((line["clash"], line["size_words"]), (["length"], []))
        line = jobs.prompt_report(self.p.config, "B", ["a short dark hair"], "", {"length": [80, 160]})["lines"][0]
        self.assertEqual((line["clash"], line["size_words"]), ([], ["short"]))   # only a reminder
        with self.assertRaisesRegex(ValueError, "已经指定了长度.*tiny"):
            tasks.build_job("B", categories.default_category("Dirty"), prompts=["a tiny round black particle"],
                            ranges={"length": (80, 160)})

    def test_malformed_ranges_are_messages(self):   # Return a 400 message, not a 500 error
        added = self.p.upload("s1", [("a.png", (400, 300))])
        form = {"method": "B", "category": "Dirty", "prompts": ["a dark hair"], "upload_ids": [entry["id"] for entry in added]}
        for ranges in (["x"], "abc", 5, {"length": 5}, {"length": "80"}, {"length": {"a": 1}}, {"length": [None, 3]},
                       {"length": [float("nan"), 3]}, {"size": [1, 2]}):
            with self.subTest(ranges=ranges):
                self.assertTrue(jobs.prompt_report(self.p.config, "B", ["a dark hair"], "", ranges)["range_error"])
                with self.assertRaises(UserError):
                    jobs.preview(self.p.db, self.p.config, "s1", dict(form, ranges=ranges))
        empty = {"length": [], "width": "", "angle": None}   # boxes left blank: no range
        self.assertIsNone(jobs.prompt_report(self.p.config, "B", ["a dark hair"], "", empty)["range_error"])
        self.assertEqual(jobs.preview(self.p.db, self.p.config, "s1", dict(form, ranges=empty))["total"], 1)

    @unittest.skipIf(tokenizers is None, "tokenizers is not installed")
    def test_a_failed_read_is_tried_again(self):   # Do not cache a failed tokenizer read until restart
        model = Path(self.temp.name) / "model"
        (model / "tokenizer_2").mkdir(parents=True)
        (model / "tokenizer_2" / "tokenizer.json").write_text("{ half written", encoding="utf-8")
        self.assertIsNone(tokens.counter(model))
        (model / "tokenizer_2" / "tokenizer.json").unlink()
        (model / "tokenizer_2").rmdir()
        self.assertEqual(tokens.counter(word_tokenizer(model))("a dark hair"), 4)

    @unittest.skipUnless(REAL_TOKENIZER.is_file() and tokenizers is not None, "no FLUX tokenizer on this machine")
    def test_the_model_s_own_tokenizer(self):   # the same counts as FluxFillPipeline's T5TokenizerFast (M4 check)
        count = tokens.counter(REAL_TOKENIZER.parent.parent)
        self.assertEqual(count("a thin dark hair, 120 px long, 3 px wide"), 18)


class ReviewTest(unittest.TestCase):   # F-RES-5, F-RES-9
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.p = Platform(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def method_b_job(self, repeats=4):
        added = self.p.upload("s1", [("a.png", (400, 300))])
        job_id = jobs.submit(self.p.db, self.p.config, "s1", {
            "method": "B", "category": "Dirty", "prompts": ["a round dark dirt spot", "a small dark smudge"],
            "library_ids": [self.p.library_id], "upload_ids": [entry["id"] for entry in added], "repeats": repeats})
        self.p.run_worker()
        return job_id

    def test_batch_review_and_reasons_in_the_manifest(self):
        job_id = self.method_b_job()
        ok = [row["seq"] for row in self.p.db.all("SELECT seq FROM items WHERE job_id = ? AND status = 'ok'"
                                                    " ORDER BY seq", job_id)]
        self.assertGreaterEqual(len(ok), 2)
        with self.assertRaises(UserError):   # only the submitting session or an admin
            jobs.review(self.p.db, job_id, "s2", False, "keep", ok)
        self.assertEqual(jobs.review(self.p.db, job_id, "s1", False, "reject", ok[:1], reason="看起来不真实"), 1)
        self.assertEqual(jobs.review(self.p.db, job_id, "s1", False, "keep", ok[1:]), len(ok) - 1)
        storage.rebuild_manifest(self.p.db, self.p.config, job_id)
        lines = [json.loads(line) for line in
                 (self.p.config.jobs_dir / str(job_id) / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
        reviews = {line["id"]: line["review"] for line in lines if line["status"] == "ok"}
        self.assertEqual(sorted(review["status"] for review in reviews.values()), ["keep"] * (len(ok) - 1) + ["reject"])
        rejected = next(review for review in reviews.values() if review["status"] == "reject")
        self.assertEqual(rejected["reason"], "看起来不真实")
        self.assertTrue(rejected["time"])
        self.assertEqual(exports.summary(self.p.db, job_id)["count"], len(ok) - 1)   # only what was kept

    def reasons_in_manifest(self, job_id):
        lines = (self.p.config.jobs_dir / str(job_id) / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
        return [json.loads(line)["review"]["reason"] for line in lines if json.loads(line)["status"] == "ok"]

    def test_a_review_during_a_run_reaches_the_manifest_at_once(self):
        # A review made while the task ran, then "stop after this item" put it back
        # in the queue and it was cancelled there; the manifest must reflect the review.
        job_id = self.method_b_job()
        ok = [row["seq"] for row in self.p.db.all("SELECT seq FROM items WHERE job_id = ? AND status = 'ok'", job_id)]
        with self.p.db.write() as connection:
            connection.execute("UPDATE jobs SET status = 'running' WHERE id = ?", (job_id,))
        jobs.review(self.p.db, job_id, "s1", False, "reject", ok[:1], reason="其他")
        storage.rebuild_manifest(self.p.db, self.p.config, job_id)   # what the review route does
        self.assertEqual(self.reasons_in_manifest(job_id).count("其他"), 1)
        with self.p.db.write() as connection:
            connection.execute("UPDATE jobs SET status = 'queued' WHERE id = ?", (job_id,))
        jobs.cancel(self.p.db, job_id, "s1", False)
        self.assertEqual(self.reasons_in_manifest(job_id).count("其他"), 1)

    def test_one_manifest_writer_at_a_time(self):
        # The model service commits an item and appends its line under this lock; a rewrite waits.
        job_id = self.method_b_job()
        done = threading.Event()
        writer = threading.Thread(target=lambda: (storage.rebuild_manifest(self.p.db, self.p.config, job_id), done.set()))
        with storage.manifest_lock(self.p.config):
            writer.start()
            self.assertFalse(done.wait(0.3))   # held back while the lock is taken
        self.assertTrue(done.wait(5))
        writer.join()

    def test_review_through_the_api_rewrites_the_manifest(self):
        try:
            from fastapi.testclient import TestClient
        except ImportError:
            self.skipTest("FastAPI is not installed")
        from webapp.app import create_app
        client = TestClient(create_app(self.p.config, background=False))
        self.addCleanup(client.close)
        client.get("/")   # the session cookie
        session = next(iter(client.cookies.values()))
        added = self.p.upload(session, [("a.png", (400, 300))])
        response = client.post("/api/jobs", json={"method": "B", "category": "Dirty", "prompts": "a dark dirt spot",
                                                  "upload_ids": [entry["id"] for entry in added], "repeats": 3})
        self.assertEqual(response.status_code, 200, response.text)
        job_id = response.json()["id"]
        self.p.run_worker()
        ok = [row["seq"] for row in self.p.db.all("SELECT seq FROM items WHERE job_id = ? AND status = 'ok'", job_id)]
        response = client.post(f"/api/jobs/{job_id}/review", json={"review": "reject", "seqs": ok, "reason": "其他"})
        self.assertEqual(response.json(), {"changed": len(ok)})
        lines = [json.loads(line) for line in
                 (self.p.config.jobs_dir / str(job_id) / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual({line["review"]["reason"] for line in lines if line["status"] == "ok"}, {"其他"})
        bad = client.post(f"/api/jobs/{job_id}/review", json={"review": "reject", "seqs": ok, "reason": "随便"})
        self.assertEqual(bad.status_code, 400)
        check = client.post("/api/prompts/check", json={"method": "B", "prompts": ["一根头发"], "scene": ""}).json()
        self.assertIn("中文", check["lines"][0]["error"])
