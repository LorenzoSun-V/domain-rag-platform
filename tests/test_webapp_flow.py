"""The platform's service layer end to end, with the fake model service (M2). No web framework."""

import io
import json
import shutil
import tempfile
import threading
import time
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from PIL import Image

from defectgen import library
from webapp import catalog, exports, fake, jobs, service, uploads
from webapp.config import Config
from webapp.db import Database
from webapp.worker import Stop, Worker
from tests.helpers import square, textured, write_labelme, write_yolo_library


class Platform:
    """A data root, a database and a scanned YOLO library in a temporary folder."""

    def __init__(self, folder):
        root = Path(folder)
        self.config = Config(data_root=root / "data", db_path=root / "local" / "platform.db",
                             export_root=root / "export", read_roots=[root / "server"])
        self.config.ensure_dirs()
        self.config.export_root.mkdir()
        self.db = Database(self.config.db_path)
        self.db.init()
        catalog.seed(self.db, self.config)
        images = {f"train/s{n}": ((400, 300), [(0, square(40 + 30 * n, 60 + 10 * n, 12 + 2 * n)),
                                                (1, square(200, 150, 60))]) for n in range(5)}
        self.library_root = write_yolo_library(root / "server" / "lib", images)
        self.library_id = catalog.register_library(self.db, self.config, "testlib", self.library_root, "yolo", ["train"])
        while catalog.run_next_scan(self.db, self.config):
            pass
        self.folder = root

    def upload(self, session, names_sizes):
        files = []
        for number, (name, size) in enumerate(names_sizes):
            path = self.folder / f"incoming_{number}_{name}"
            textured(*size, seed=number).save(path)
            files.append((path, name))
        return uploads.add_backgrounds(self.db, self.config, session, files)

    def worker(self, pid=None):
        """A fake worker that holds the service row (pid 999999 is not a live process)."""
        worker = Worker(self.db, self.config, fake=True, render=fake.render)
        worker.pid = pid or worker.pid
        with self.db.write() as connection:
            connection.execute("UPDATE service SET status = 'running', pid = ?, exit_status = NULL, forced_at = NULL"
                               " WHERE id = 1", (worker.pid,))
        return worker

    def run_worker(self):
        worker = self.worker(999999)
        while True:
            job = worker.claim()
            if job is None:
                return
            worker.run_job(job)


class FlowTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.p = Platform(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_library_scan_and_browse(self):
        row = catalog.get_library(self.p.db, self.p.library_id)
        self.assertEqual(row["status"], "ready")
        listed = catalog.list_libraries(self.p.db, "Dirty")
        self.assertEqual([(entry["name"], entry["category_count"]) for entry in listed], [("testlib", 5)])
        page = catalog.defects(self.p.config, row, "Line", limit=2)
        self.assertEqual((page["total"], len(page["items"])), (5, 2))
        record = catalog.find_defect(self.p.config, row, page["items"][0]["crop_id"])
        self.assertTrue(catalog.source_image(self.p.config, row, record).is_file())
        self.assertEqual(catalog.library_class_names(self.p.db, self.p.config, self.p.library_id), ["Dirty", "Line"])
        with self.assertRaises(catalog.UserError):   # outside the readable roots (F-LIB-2)
            catalog.register_library(self.p.db, self.p.config, "outside", self.p.folder / "data", "yolo")

    def test_method_a_end_to_end(self):
        added = self.p.upload("s1", [("a.png", (400, 300)), ("a.png", (420, 300)), ("small.png", (200, 300))])
        self.assertEqual([entry["error"] is None for entry in added], [True, True, False])
        good = [entry["id"] for entry in added if entry["error"] is None]
        form = {"method": "A", "category": "Dirty", "library_ids": [self.p.library_id], "upload_ids": good,
                "repeats": 2, "per_image": 2, "submitter": "测试"}
        shown = jobs.preview(self.p.db, self.p.config, "s1", form)
        self.assertEqual((shown["images"], shown["total"], shown["reuse"]["needed"]), (2, 4, 8))
        self.assertEqual(shown["estimate_s"], 8 * 2.5)
        with self.assertRaises(catalog.UserError):   # another session cannot use these uploads
            jobs.submit(self.p.db, self.p.config, "s2", form)
        job_id = jobs.submit(self.p.db, self.p.config, "s1", form)
        self.assertEqual(uploads.list_backgrounds(self.p.db, "s1")[0]["name"], "small.png")
        inputs = sorted(path.name for path in (self.p.config.jobs_dir / str(job_id) / "inputs").iterdir())
        self.assertEqual(inputs, ["a.png", "a_2.png"])

        self.p.run_worker()
        detail = jobs.job_detail(self.p.db, self.p.config, job_id, "s1", False)
        self.assertEqual((detail["status"], detail["ok"], detail["failed"]), ("done", 4, 0))
        manifest = (self.p.config.jobs_dir / str(job_id) / "manifest.jsonl").read_text(encoding="utf-8")
        self.assertEqual(len(manifest.splitlines()), 4)   # PRD 7.1: kept by the clean-up (F-DATA-3)
        listed = jobs.items(self.p.db, job_id)
        self.assertEqual([item["name"] for item in listed][:2], ["a__Dirty__01", "a__Dirty__02"])
        self.assertTrue(all(item["review"] == "keep" for item in listed))
        one = jobs.item_detail(self.p.db, self.p.config, job_id, 0)
        self.assertEqual(len(one["polygons"]), 2)
        self.assertEqual(one["size"], [400, 300])

        self.assertEqual(jobs.review(self.p.db, job_id, "s1", False, "reject", [1], reason="看起来不真实"), 1)
        with self.assertRaises(catalog.UserError):   # only the submitting session or an admin
            jobs.review(self.p.db, job_id, "s2", False, "keep", [1])
        info = exports.summary(self.p.db, job_id)
        self.assertEqual(info["count"], 3)
        self.assertEqual(info["class_tables"][0]["kind"], "library")

        name, stream, settle = exports.download(self.p.db, self.p.config, job_id, "yolo",
                                                {"kind": "library", "id": self.p.library_id})
        data = b"".join(stream)
        settle()
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            names = archive.namelist()
            prefix = name[:-4]
            self.assertIn(f"{prefix}/classes.txt", names)
            self.assertEqual(archive.read(f"{prefix}/classes.txt").decode(), "Dirty\nLine\n")
            self.assertEqual(len([n for n in names if n.endswith(".png")]), 3)
            label = archive.read(f"{prefix}/labels/a__Dirty__01.txt").decode().splitlines()
            self.assertEqual([line.split()[0] for line in label], ["0", "0"])
            manifest = [json.loads(line) for line in archive.read(f"{prefix}/manifest.jsonl").decode().splitlines()]
            self.assertEqual(manifest[0]["base_image"], "a.png")
            self.assertEqual(manifest[0]["review"]["status"], "keep")
        self.assertEqual(exports.get_export(self.p.db, 1)["status"], "done")

        (self.p.config.export_root / "team").mkdir(exist_ok=True)
        export_id = exports.save(self.p.db, self.p.config, job_id, "labelme", None, "team", wait=True)
        row = exports.wait_for(self.p.db, export_id)
        self.assertEqual(row["status"], "done", row["error"])
        saved = Path(row["path"])
        self.assertTrue((saved / "images" / "a__Dirty__01.json").is_file())
        with zipfile.ZipFile(io.BytesIO(b"".join(exports.download(self.p.db, self.p.config, job_id, "labelme",
                                                                   None)[1]))) as archive:
            zipped = sorted(n.split("/", 1)[1] for n in archive.namelist())
        self.assertEqual(sorted(str(path.relative_to(saved)) for path in saved.rglob("*") if path.is_file()), zipped)
        (self.p.config.export_root / "team").mkdir(exist_ok=True)
        for bad, reason in (("../x", "绝对路径"), ("/team", "绝对路径"), ("missing", "目录不存在")):
            with self.assertRaises(catalog.UserError) as caught:
                exports.save(self.p.db, self.p.config, job_id, "labelme", None, bad)
            self.assertIn(reason, str(caught.exception), bad)

    def test_method_b_review_and_failures(self):
        added = self.p.upload("s1", [("b.png", (400, 300))])
        form = {"method": "B", "category": "Line", "upload_ids": [added[0]["id"]], "repeats": 10,
                "prompts": "a thin dark straight fiber, 80 px long\na thin dark fiber, 60 px long"}
        job_id = jobs.submit(self.p.db, self.p.config, "s1", form)
        self.p.run_worker()
        listed = jobs.items(self.p.db, job_id)
        self.assertEqual(len(listed), 10)
        self.assertTrue(all(item["review"] == "unreviewed" for item in listed if item["status"] == "ok"))
        self.assertTrue(any(item["flagged"] for item in listed))
        self.assertEqual(exports.summary(self.p.db, job_id)["count"], 0)   # nothing kept yet
        with self.assertRaises(catalog.UserError):
            exports.download(self.p.db, self.p.config, job_id, "labelme", None)
        kept = jobs.review(self.p.db, job_id, "s1", True, "keep", only_unreviewed=True)
        self.assertEqual(exports.summary(self.p.db, job_id)["count"], kept)

    def test_new_category_and_checks(self):
        added = self.p.upload("s1", [("c.png", (400, 300))])
        form = {"method": "B", "category": "Crack_7", "upload_ids": [added[0]["id"]]}
        self.assertEqual(jobs.preview(self.p.db, self.p.config, "s1", form)["category"], "Crack_7")
        self.assertIsNone(self.p.db.one("SELECT 1 FROM categories WHERE name = 'Crack_7'"))
        for bad, words in [({"category": "坏"}, "类别名"), ({"prompts": "一条划痕"}, "英文"),
                           ({"resolution": 2048}, "resolution"), ({"upload_ids": []}, "底图")]:
            with self.assertRaisesRegex(catalog.UserError, words):
                jobs.preview(self.p.db, self.p.config, "s1", form | bad)
        jobs.submit(self.p.db, self.p.config, "s1", form)
        self.assertIsNotNone(self.p.db.one("SELECT 1 FROM categories WHERE name = 'Crack_7'"))

    def test_queue_cancel_stop_and_dead_service(self):
        ids = []
        for number in range(3):
            added = self.p.upload("s1", [(f"q{number}.png", (400, 300))])
            ids.append(jobs.submit(self.p.db, self.p.config, "s1", {
                "method": "A", "category": "Dirty", "library_ids": [self.p.library_id],
                "upload_ids": [added[0]["id"]], "repeats": 3}))
        queue = {job["id"]: job.get("queue_position") for job in jobs.list_jobs(self.p.db, "s1", False)}
        self.assertEqual([queue[job_id] for job_id in ids], [1, 2, 3])
        jobs.cancel(self.p.db, ids[2], "s1", False)
        self.assertEqual(jobs.get_job(self.p.db, ids[2])["status"], "cancelled")

        worker = self.p.worker()
        job = worker.claim()
        self.assertEqual(job["id"], ids[0])
        service.request_stop(self.p.db, "after_item")   # before the first item: back to the head
        with self.assertRaises(Stop):
            worker.run_job(job)
        self.assertEqual(jobs.get_job(self.p.db, ids[0])["status"], "queued")
        with self.assertRaises(Stop):   # claiming honours the stop request (6.4 rule 1)
            worker.claim()
        worker.end()

        with self.p.db.write() as connection:   # a service that died mid-task (F-ADM-8)
            connection.execute("UPDATE service SET status = 'running', pid = 999999, heartbeat_at = '2000-01-01T00:00:00',"
                               " exit_status = NULL WHERE id = 1")
            connection.execute("UPDATE jobs SET status = 'running' WHERE id = ?", (ids[0],))
        self.assertTrue(service.check(self.p.db, self.p.config))
        self.assertEqual(jobs.get_job(self.p.db, ids[0])["status"], "failed")
        jobs.resume(self.p.db, ids[0], "s1", False)
        self.assertEqual(jobs.get_job(self.p.db, ids[0])["status"], "queued")
        self.p.run_worker()
        self.assertEqual([jobs.get_job(self.p.db, job_id)["status"] for job_id in ids], ["done", "done", "cancelled"])


class UploadTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.p = Platform(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def zip_of(self, entries):
        path = self.p.folder / f"upload_{len(entries)}.zip"
        with zipfile.ZipFile(path, "w") as archive:
            for name, data in entries:
                archive.writestr(name, data)
        return path

    def png(self, size):
        buffer = io.BytesIO()
        textured(*size).save(buffer, format="PNG")
        return buffer.getvalue()

    def test_zip_backgrounds(self):
        path = self.zip_of([("dir/a.png", self.png((300, 300))), ("notes.txt", b"x"), ("__MACOSX/._a.png", b"x")])
        added = uploads.add_backgrounds(self.p.db, self.p.config, "s1", [(path, "batch.zip")])
        self.assertEqual([(entry["name"], entry["error"]) for entry in added], [("dir/a.png", None)])
        for bad in ("../evil.png", "/abs.png"):
            path = self.zip_of([(bad, self.png((300, 300)))])
            with self.assertRaisesRegex(catalog.UserError, "整个文件被拒绝"):
                uploads.add_backgrounds(self.p.db, self.p.config, "s1", [(path, "bad.zip")])
        self.p.config.upload_limit = 1000
        path = self.zip_of([("big.png", self.png((300, 300)))])
        with self.assertRaisesRegex(catalog.UserError, "上限"):
            uploads.add_backgrounds(self.p.db, self.p.config, "s1", [(path, "big.zip")])
        self.assertEqual(uploads.sanitize("..\\..\\a b?.PNG"), "a_b.PNG")

    def test_import_flow(self):
        folder = self.p.folder / "batch"
        write_labelme(folder, "x1", (300, 200), [("脏污", square(20, 20, 30), "polygon")])
        write_labelme(folder, "x2", (300, 200), [("Line", square(20, 20, 30), "polygon")])
        archive = self.p.folder / "batch.zip"
        shutil.make_archive(str(archive.with_suffix("")), "zip", folder)
        result = uploads.create_import(self.p.db, self.p.config, "s1", [(archive, "batch.zip")], "labelme", "Dirty",
                                       library_name="mine")
        self.assertEqual(result["summary"]["images"], 0)
        result = uploads.check_import(self.p.db, result["id"], aliases={"脏污": "Dirty"})
        self.assertEqual(result["summary"]["images"], 1)
        self.assertEqual(result["summary"]["skipped_other_classes"], {"Line": 1})
        done = uploads.commit_import(self.p.db, self.p.config, result["id"])
        while catalog.run_next_scan(self.p.db, self.p.config):
            pass
        row = catalog.get_library(self.p.db, done["library_id"])
        self.assertEqual((row["kind"], row["status"], json.loads(row["counts"])), ("upload", "ready", {"Dirty": 1}))
        with self.assertRaises(catalog.UserError):
            uploads.commit_import(self.p.db, self.p.config, result["id"])
        self.assertFalse(Path(self.p.db.one("SELECT folder FROM imports WHERE id = ?", result["id"])[0]).exists())


class ReviewFixTest(unittest.TestCase):
    """Regression tests for upload, cache locking, and task submission edge cases."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.p = Platform(self.temp.name)
        self.form = {"method": "A", "category": "Dirty", "library_ids": [self.p.library_id], "repeats": 2}

    def tearDown(self):
        self.temp.cleanup()

    def submit(self, names=("a.png",)):
        added = self.p.upload("s1", [(name, (400, 300)) for name in names])
        return jobs.submit(self.p.db, self.p.config, "s1", self.form | {"upload_ids": [a["id"] for a in added]})

    def test_task_is_not_claimable_while_its_backgrounds_move(self):   # Bug 1
        worker = self.p.worker()
        seen = []
        real = jobs._sha1

        def sha1(path):
            seen.append(worker.claim())
            return real(path)

        with mock.patch.object(jobs, "_sha1", sha1):
            job_id = self.submit()
        self.assertEqual(seen, [None])
        self.assertEqual(self.p.db.one("SELECT status FROM jobs WHERE id = ?", job_id)[0], "queued")
        with self.p.db.write() as connection:   # as if the web service died during a submit
            connection.execute("UPDATE jobs SET status = 'preparing' WHERE id = ?", (job_id,))
        self.assertEqual(jobs.recover(self.p.db, self.p.config), 1)
        self.assertIsNone(self.p.db.one("SELECT id FROM jobs WHERE id = ?", job_id))
        self.assertFalse((self.p.config.jobs_dir / str(job_id)).exists())

    def test_missing_file_fails_the_task_not_the_service(self):   # Bug 2
        job_id = self.submit()
        for path in (self.p.config.jobs_dir / str(job_id) / "inputs").iterdir():
            path.unlink()   # an OSError, not a ValueError, while planning
        self.p.run_worker()
        row = self.p.db.one("SELECT status, error FROM jobs WHERE id = ?", job_id)
        self.assertEqual(row["status"], "failed")
        self.assertIn("计算生成计划失败", row["error"])

    def test_queued_estimate_counts_finished_items(self):   # review 3.2
        job_id = self.submit(("a.png", "b.png"))
        worker = Worker(self.p.db, self.p.config, fake=True, render=fake.render)
        worker._plan(self.p.db.one("SELECT * FROM jobs WHERE id = ?", job_id))
        with self.p.db.write() as connection:   # stopped after two items, back in the queue
            connection.execute("UPDATE items SET status = 'ok', seconds = 3 WHERE job_id = ? AND seq < 2", (job_id,))
        listed = {job["id"]: job for job in jobs.list_jobs(self.p.db, "s1", False)}
        self.assertEqual(listed[job_id]["remaining_s"], 2 * 3)

    def test_zip_names_that_clean_to_the_same_name(self):   # Bug 3
        path = self.p.folder / "same.zip"
        buffer = io.BytesIO()
        textured(300, 300).save(buffer, format="PNG")
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("a 1.png", buffer.getvalue())
            archive.writestr("a?1.png", buffer.getvalue())
        added = uploads.add_backgrounds(self.p.db, self.p.config, "s1", [(path, "same.zip")])
        self.assertEqual(len(added), 2)
        self.assertEqual(len({Path(row["path"]).name for row in self.p.db.all("SELECT path FROM uploads")}), 2)

    def test_import_is_handled_once(self):   # Bug 4
        folder = self.p.folder / "batch"
        write_labelme(folder, "x1", (300, 200), [("Dirty", square(20, 20, 30), "polygon")])
        files = [(folder / name, name) for name in ("x1.png", "x1.json")]
        result = uploads.create_import(self.p.db, self.p.config, "s1", files, "labelme", "Dirty", library_name="mine")
        with self.p.db.write() as connection:   # a first click is still copying
            connection.execute("UPDATE imports SET status = 'importing' WHERE id = ?", (result["id"],))
        for action in (lambda: uploads.commit_import(self.p.db, self.p.config, result["id"]),
                       lambda: uploads.discard_import(self.p.db, self.p.config, result["id"]),
                       lambda: uploads.check_import(self.p.db, result["id"], class_id=0)):
            with self.assertRaisesRegex(catalog.UserError, "正在处理"):
                action()
        self.assertEqual(uploads.recover(self.p.db, self.p.config), 1)   # a restart frees it
        self.assertEqual(uploads.discard_import(self.p.db, self.p.config, result["id"]), None)

    def test_library_is_not_deleted_during_its_scan(self):   # Bug 4
        catalog.queue_scan(self.p.db, self.p.library_id, None)
        with self.p.db.write() as connection:
            connection.execute("UPDATE scans SET status = 'running' WHERE status = 'queued'")
        with self.assertRaisesRegex(catalog.UserError, "正在扫描"):
            catalog.delete_library(self.p.db, self.p.config, self.p.library_id)

    def test_source_image_link_out_of_the_roots(self):   # Bug 5
        row = catalog.get_library(self.p.db, self.p.library_id)
        record = catalog.find_defect(self.p.config, row, catalog.defects(self.p.config, row)["items"][0]["crop_id"])
        source = Path(row["root"]) / record["image"]
        outside = self.p.folder / "outside.png"
        shutil.copy(source, outside)
        source.unlink()
        source.symlink_to(outside)
        self.assertIsNone(catalog.source_image(self.p.config, row, record))
        self.p.config.builtin_libraries = [{"name": "builtin", "root": str(self.p.folder)}]
        self.assertEqual(catalog.source_image(self.p.config, row, record), source)   # a built-in root counts

    def test_swap_waits_for_a_plan_reading_the_cache(self):   # Bug 4, F-LIB-6
        cache = catalog.cache_dir(self.p.config, self.p.library_id)
        reading, events = threading.Event(), []

        def plan():
            with library.index_lock([cache]):
                library.load_index(cache)   # nested: closing its lock must not release the outer one
                reading.set()
                time.sleep(0.3)
                events.append("plan done")

        thread = threading.Thread(target=plan)
        thread.start()
        reading.wait()
        with library.index_lock([cache], exclusive=True):
            events.append("swap")
        thread.join()
        self.assertEqual(events, ["plan done", "swap"])

    def test_bad_category_edits(self):   # review 3.1
        with self.assertRaisesRegex(catalog.UserError, "没有类别"):
            catalog.update_category(self.p.db, "Nope", {"min_size": 3})
        with self.assertRaisesRegex(catalog.UserError, "整数"):
            catalog.update_category(self.p.db, "Dirty", {"min_size": ""})


if __name__ == "__main__":
    unittest.main()
