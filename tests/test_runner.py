import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

from defectgen import runner
from defectgen.manifest import append_manifest, read_manifest
from tests.helpers import square, textured


def item(name, **extra):
    return {"name": name, "seed": 1, "steps": 18, "background": "inputs/a.png", "defects": [{}], **extra}


class RunTest(unittest.TestCase):
    """runner.run with a fake renderer: no GPU, no torch."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.job = Path(self.temp.name)
        self.calls = []

    def tearDown(self):
        self.temp.cleanup()

    def fake_render(self, job_dir, generator, embeds, plan, entry, load_patch):
        self.calls.append(entry["name"])
        if entry["name"].startswith("boom"):
            raise ValueError("bad patch")
        if entry["name"].startswith("oom"):
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return textured(120, 100), [{"polygon_xy": square(30, 30, 20)}], None

    def run_plan(self, plan, **patches):
        with mock.patch.object(runner, "encode_plan", patches.get("encode", lambda generator, plan: {})), \
                mock.patch.object(runner, "_render", self.fake_render):
            return runner.run(self.job, None, plan, sources={"inputs/a.png": {"base_image": "a.png"}})

    def test_resume_and_failures(self):
        plan = {"method": "A", "category": "Dirty",
                "items": [item("done"), item("ok"), item("boom"), item("planned_fail", error="放不下"), item("ok2")]}
        append_manifest(self.job, {"id": "done", "status": "ok"})
        summary = self.run_plan(plan)
        self.assertEqual(self.calls, ["ok", "boom", "ok2"])   # done is skipped, planned_fail needs no render
        self.assertEqual(summary, {"pending": 4, "rendered": 2, "failed": 2, "stopped": False})
        records = read_manifest(self.job)
        self.assertEqual(records["ok"]["review"], {"status": "keep"})
        self.assertEqual(records["ok"]["base_image"], "a.png")
        self.assertIn("bad patch", records["boom"]["reason"])
        self.assertEqual(records["planned_fail"]["reason"], "放不下")
        for kind, suffix in (("images", "png"), ("labels", "json"), ("previews", "jpg")):
            self.assertTrue((self.job / "outputs" / kind / f"ok.{suffix}").exists())
        with Image.open(self.job / "outputs" / "previews" / "ok.jpg") as preview:
            self.assertEqual(preview.size, (runner.PREVIEW_SIZE, runner.PREVIEW_SIZE))

        self.calls.clear()   # A second run finds every item recorded and renders nothing.
        self.assertEqual(self.run_plan(plan)["pending"], 0)
        self.assertEqual(self.calls, [])

    def test_out_of_memory_stops_the_run(self):
        plan = {"method": "A", "category": "Dirty", "items": [item("ok"), item("oom"), item("ok2")]}
        with self.assertRaises(runner.OutOfMemory):
            self.run_plan(plan)
        self.assertEqual(list(read_manifest(self.job)), ["ok"])   # oom goes back to pending (F-JOB-13)

    def test_out_of_memory_while_encoding(self):
        plan = {"method": "A", "category": "Dirty", "items": [item("ok")]}

        real = runner.encode_plan

        def encode_with(error):   # The real encode_plan, with the text encoder failing.
            def encode(generator, plan):
                with mock.patch.object(runner, "prompt_texts", lambda plan: {"a prompt": 128}), \
                        mock.patch.object(runner.pipeline, "encode_prompts", side_effect=error):
                    return real(generator, plan)
            return encode

        with self.assertRaises(runner.OutOfMemory):   # Raised by encode_plan itself, for the web worker too.
            self.run_plan(plan, encode=encode_with(RuntimeError("CUDA error: out of memory")))
        with self.assertRaises(ValueError):
            self.run_plan(plan, encode=encode_with(ValueError("not memory")))
        self.assertEqual(read_manifest(self.job), {})

    def test_method_b_partial(self):
        entry = item("b1", params={"steps": 28, "max_attempts": 3}, requested=2)
        plan = {"method": "B", "category": "Line", "items": [entry]}

        def render(job_dir, generator, embeds, plan, entry, load_patch):
            return textured(120, 100), [{"polygon_xy": square(30, 30, 20), "drawn": True, "matches_request": False},
                                        {"drawn": False}], None

        with mock.patch.object(runner, "encode_plan", lambda generator, plan: {}), \
                mock.patch.object(runner, "_render", render):
            runner.run(self.job, None, plan)
        record = read_manifest(self.job)["b1"]
        self.assertEqual((record["status"], record["steps"]), ("ok", 28))
        self.assertEqual(record["note"], "实际放了 1 个缺陷，计划 2 个")
        self.assertTrue(record["flagged"])
        self.assertEqual(record["review"], {"status": "unreviewed"})

    def test_stop(self):
        plan = {"method": "A", "category": "Dirty", "items": [item("ok"), item("ok2")]}
        with mock.patch.object(runner, "encode_plan", lambda generator, plan: {}), \
                mock.patch.object(runner, "_render", self.fake_render):
            summary = runner.run(self.job, None, plan, stop=lambda: len(self.calls) == 1)
        self.assertEqual((summary["rendered"], summary["stopped"]), (1, True))


if __name__ == "__main__":
    unittest.main()
