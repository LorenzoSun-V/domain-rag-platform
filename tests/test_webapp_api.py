"""The web API with FastAPI's test client (M2). Skipped when FastAPI is not installed."""

import io
import json
import os
import re
import shutil
import tempfile
import unittest
import zipfile
from collections import Counter
from pathlib import Path
from unittest import mock

try:
    from fastapi.testclient import TestClient
except ImportError:   # The CPU-only CI without the web packages.
    TestClient = None

from defectgen import library
from webapp import service
from webapp.db import Database, SCHEMA
from tests.helpers import square, textured, write_labelme
from tests.test_webapp_flow import Platform


def png(size, seed=0):
    buffer = io.BytesIO()
    textured(*size, seed=seed).save(buffer, format="PNG")
    return buffer.getvalue()


class MigrationTest(unittest.TestCase):
    def test_reopening_legacy_jobs(self):
        with tempfile.TemporaryDirectory() as folder:
            db = Database(os.path.join(folder, "old.db"))
            with db.connect() as connection:
                old_schema = "\n".join(line for line in SCHEMA.splitlines() if "    name TEXT," not in line)
                connection.executescript(old_schema)
                self.assertNotIn("name", {row["name"] for row in connection.execute("PRAGMA table_info(jobs)")})
                connection.execute("INSERT INTO jobs (session, category, method, status, queue_order, images,"
                                   " total, estimate_s, created_at, config) VALUES"
                                   " ('s', 'Dirty', 'A', 'done', 1, 1, 1, 2.5, '2026-01-02T10:00:00', '{}')")
            db.init()
            db.init()
            from webapp import jobs
            old = jobs.list_jobs(db, "s", False)[0]
            self.assertEqual(old["name"], "Dirty 贴图融合 · 2026-01-02 10:00:00")
            jobs.rename(db, old["id"], "s", False, "旧任务")
            db.init()
            self.assertEqual(jobs.list_jobs(db, "s", False)[0]["name"], "旧任务")

    def test_imports_gain_source(self):
        with tempfile.TemporaryDirectory() as folder:
            db = Database(os.path.join(folder, "old.db"))
            with db.connect() as connection:
                old_schema = "\n".join(line for line in SCHEMA.splitlines() if "    source TEXT," not in line)
                connection.executescript(old_schema)
                self.assertNotIn("source", {row["name"] for row in connection.execute("PRAGMA table_info(imports)")})
            db.init()
            db.init()
            with db.connect() as connection:
                self.assertIn("source", {row["name"] for row in connection.execute("PRAGMA table_info(imports)")})


@unittest.skipIf(TestClient is None, "FastAPI is not installed")
class ApiTest(unittest.TestCase):
    def setUp(self):
        from webapp.app import create_app

        self.temp = tempfile.TemporaryDirectory()
        self.p = Platform(self.temp.name)
        self.app = create_app(self.p.config, background=False)
        self.client = TestClient(self.app)
        self.other = TestClient(self.app)   # another browser: its own session cookie

    def tearDown(self):
        self.client.close()
        self.other.close()
        self.temp.cleanup()
        library.LOCK_DIR = None   # create_app pointed it into the folder just removed

    def upload(self, client, names):
        files = [("files", (name, png((400, 300), seed=n), "image/png")) for n, name in enumerate(names)]
        response = client.post("/api/backgrounds", files=files)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_pages_and_session_cookie(self):
        versions = set()
        for path in ("/", "/new", "/libraries", "/admin", "/jobs/1", "/libraries/1", "/imports/1"):
            response = self.client.get(path)
            self.assertEqual(response.status_code, 200, path)
            self.assertIn("<html", response.text)
            assets = re.findall(r'/static/[^"]+\.(?:css|js)\?v=(\d+)', response.text)
            self.assertTrue(assets, path)
            versions.update(assets)
        self.assertEqual(len(versions), 1)
        self.assertEqual(self.client.get("/static/common.js").headers["cache-control"], "no-cache")
        cookie = self.client.cookies.get("dg_session")
        self.assertTrue(cookie)
        self.client.get("/api/me")
        self.assertEqual(self.client.cookies.get("dg_session"), cookie)

    def test_weighted_single_slot_copy_and_task_table(self):
        self.assertTrue(self.client.get("/api/me").json()["mixed_a"])
        available = self.client.get("/api/libraries?mix=true").json()
        self.assertEqual(available[0]["counts"], {"Dirty": 5, "Line": 5})
        library = self.p.library_id
        body = {"method": "A", "upload_ids": [self.upload(self.client, ["a.png"])[0]["id"]],
                "per_image": 1, "mix": {"mode": "weighted", "classes": [
                    {"category": "Line", "weight": 0.5, "library_ids": [library], "size": [50, 100]},
                    {"category": "Dirty", "weight": 1, "library_ids": [library], "size": [8, 128]}]}}
        shown = self.client.post("/api/jobs/preview", json=body).json()
        body["preview_seed"] = shown["preview_seed"]
        job_id = self.client.post("/api/jobs", json=body).json()["id"]
        self.p.run_worker()
        url = f"/api/jobs/{job_id}"
        copy = self.client.get(url + "/copy").json()
        self.assertEqual(copy["mix"], shown["mix"])
        self.assertNotIn("libraries", copy["mix"]["classes"][0])
        self.assertIsNone(copy["size"])
        self.assertEqual(self.client.get(url).json()["plan"]["reuse"], shown["reuse"])
        data = {"format": "yolo", "table_kind": "task", "table_id": "0"}
        result = self.client.post(url + "/export/download", data=data)
        self.assertEqual(result.status_code, 200)
        with zipfile.ZipFile(io.BytesIO(result.content)) as archive:
            table = next(n for n in archive.namelist() if n.endswith("/classes.txt"))
            self.assertEqual(archive.read(table), b"Line\nDirty\n")  # Keep even the class not drawn.

    def test_prompt_mix_copy_and_review(self):
        self.assertTrue(self.client.get("/api/me").json()["mixed_b"])
        rows = [{"category": "Dirty", "count": 1, "prompts": "a dark round particle\na dot",
                 "ranges": {"length": [16, 32]}, "scene": "A steel plate"},
                {"category": "Line", "count": 1, "prompts": ["a dark fiber"], "scene": "",
                 "library_ids": [self.p.library_id], "size": [52, 72]}]
        body = {"method": "B", "mix": {"mode": "fixed", "classes": rows}, "preview_seed": 2,
                "upload_ids": [self.upload(self.client, ["b.png"])[0]["id"]]}
        shown = self.client.post("/api/jobs/preview", json=body).json()
        self.assertEqual(shown["class_counts"], {"Dirty": 1, "Line": 1})
        self.assertEqual(shown["references"], {"Dirty": None, "Line": 5})
        job_id = self.client.post("/api/jobs", json=body).json()["id"]
        url = f"/api/jobs/{job_id}"
        self.p.run_worker()
        copied = self.client.get(url + "/copy").json()
        self.assertEqual(copied["mix"], shown["mix"])
        self.assertEqual(copied["mix"]["classes"][0]["prompts"], ["a dark round particle", "a dot"])
        self.assertEqual(copied["mix"]["classes"][1]["scene"], "")
        self.assertEqual(self.client.get(url).json()["settings"]["mix"], shown["mix"])
        self.assertEqual(self.client.get(url + "/items").json()[0]["classes"], ["Dirty", "Line"])
        self.assertEqual(self.client.get(url + "/export").json()["count"], 0)
        copied["upload_ids"] = [self.upload(self.client, ["copy.png"])[0]["id"]]
        self.assertEqual(self.client.post("/api/jobs/preview", json=copied).json()["mix"], shown["mix"])

    def test_task_flow(self):
        added = self.upload(self.client, ["a.png", "b.png"])
        self.assertEqual(len(self.upload(self.other, ["c.png"])), 1)
        self.assertEqual([b["name"] for b in self.client.get("/api/backgrounds").json()], ["a.png", "b.png"])
        body = {"method": "A", "category": "Dirty", "library_ids": [self.p.library_id],
                "upload_ids": [b["id"] for b in added], "repeats": 2}
        shown = self.client.post("/api/jobs/preview", json=body).json()
        self.assertEqual((shown["total"], shown["service_running"]), (4, False))
        refused = self.other.post("/api/jobs", json=body)   # not this browser's uploads
        self.assertEqual(refused.status_code, 400)
        job_id = self.client.post("/api/jobs", json=body).json()["id"]
        self.assertEqual(self.client.get(f"/api/jobs/{job_id}").json()["queue_position"], 1)
        self.p.run_worker()

        detail = self.client.get(f"/api/jobs/{job_id}").json()
        self.assertEqual((detail["status"], detail["ok"], detail["can_manage"]), ("done", 4, True))
        self.assertFalse(self.other.get(f"/api/jobs/{job_id}").json()["can_manage"])
        items = self.client.get(f"/api/jobs/{job_id}/items").json()
        for kind in ("preview", "image", "background"):
            response = self.client.get(f"/files/jobs/{job_id}/items/{items[0]['seq']}/{kind}")
            self.assertEqual(response.status_code, 200, kind)
        self.assertEqual(self.client.get(f"/files/jobs/{job_id}/items/0/..%2F..%2Fplatform.db").status_code, 404)

        refused = self.other.post(f"/api/jobs/{job_id}/review", json={"review": "reject", "seqs": [0]})
        self.assertEqual(refused.status_code, 400)
        self.assertEqual(self.client.post(f"/api/jobs/{job_id}/review", json={"review": "reject", "seqs": [0]})
                         .json()["changed"], 1)
        summary = self.client.get(f"/api/jobs/{job_id}/export").json()
        self.assertEqual(summary["count"], 3)
        table = summary["class_tables"][0]
        response = self.client.post(f"/api/jobs/{job_id}/export/download",
                                    data={"format": "yolo", "table_kind": table["kind"], "table_id": str(table["id"])})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIn("attachment", response.headers["content-disposition"])
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            self.assertEqual(len([n for n in archive.namelist() if n.endswith(".png")]), 3)
        bad = self.client.post(f"/api/jobs/{job_id}/export/download", data={"format": "yolo", "table_kind": "text",
                                                                             "table_text": "names:\n  0: a\n  2: b"})
        self.assertEqual(bad.status_code, 400)
        copied = self.client.get(f"/api/jobs/{job_id}/copy").json()
        self.assertEqual((copied["method"], copied["repeats"], copied["library_ids"]), ("A", 2, [self.p.library_id]))

    def test_background_preview_is_session_scoped(self):
        upload = self.upload(self.client, ["a.png"])[0]
        path = f"/files/backgrounds/{upload['id']}?original=true"
        self.assertEqual(self.other.get(path).status_code, 404)
        response = self.client.get(path)
        self.assertEqual(response.content, png((400, 300)))
        self.assertIn("private", response.headers["cache-control"])
        self.client.delete("/api/backgrounds")
        self.assertEqual(self.client.get(path).status_code, 404)

    def test_random_counts_preview_matches_plan(self):
        for method in ("A", "B"):
            upload = self.upload(self.client, ["a.png"])[0]
            body = {"method": method, "category": "Dirty", "upload_ids": [upload["id"]],
                    "library_ids": [self.p.library_id] if method == "A" else [],
                    "repeats": 6, "per_image": [3, 1]}
            with mock.patch("defectgen.tasks.random.randrange", return_value=71):
                shown = self.client.post("/api/jobs/preview", json=body).json()
            self.assertEqual(shown["per_image"], [1, 3])
            distribution = {int(k): v for k, v in shown["count_distribution"].items()}
            self.assertEqual(set(distribution), {1, 3})
            self.assertEqual(sum(distribution.values()), 6)
            needed = sum(k * v for k, v in distribution.items())
            self.assertEqual(shown["estimate_s"], needed * (2.5 if method == "A" else 20))
            if method == "A":
                self.assertEqual(shown["reuse"]["needed"], needed)
            body["preview_seed"] = shown["preview_seed"]
            job_id = self.client.post("/api/jobs", json=body).json()["id"]
            url = f"/api/jobs/{job_id}"
            self.p.run_worker()
            detail = self.client.get(url).json()
            self.assertEqual(detail["settings"]["seed"], 71)
            self.assertEqual(detail["settings"]["per_image"], [1, 3])
            self.assertEqual(detail["estimate_s"], shown["estimate_s"])
            self.assertEqual(self.client.get(url + "/copy").json()["per_image"], [1, 3])
            rows = self.p.db.all("SELECT plan FROM items WHERE job_id = ? ORDER BY seq", job_id)
            counts = [json.loads(row["plan"])["requested"] for row in rows]
            self.assertEqual(Counter(counts), distribution)
            if method == "A":
                self.assertEqual(detail["plan"]["reuse"], shown["reuse"])
                self.assertEqual([r["defects"] for r in self.client.get(url + "/items").json()], counts)

    def test_invalid_counts_and_seed(self):
        upload = self.upload(self.client, ["a.png"])[0]
        body = {"method": "B", "category": "Dirty", "upload_ids": [upload["id"]]}
        for bad in [[], [2], [1, 1], [1, 6], [0, 3], [1, 2.5], [1, "3"], [True, 2], 0, 6, 2.5, True]:
            self.assertEqual(self.client.post("/api/jobs/preview", json={**body, "per_image": bad}).status_code, 400)
        for bad in [-1, False, 2**32, "seed"]:
            self.assertEqual(self.client.post("/api/jobs", json={**body, "preview_seed": bad}).status_code, 400)
        self.assertEqual(self.client.post("/api/jobs/preview", json={**body, "per_image": "3"}).json()["per_image"], 3)
        # Missing, null and empty keep the old default of 1; text with a leading zero is the number.
        for given, expected in (({}, 1), ({"per_image": None}, 1), ({"per_image": ""}, 1), ({"per_image": "03"}, 3)):
            self.assertEqual(self.client.post("/api/jobs/preview", json={**body, **given}).json()["per_image"], expected)
        for bad in ["0", "6", "x", " "]:
            self.assertEqual(self.client.post("/api/jobs/preview", json={**body, "per_image": bad}).status_code, 400)

    def test_task_size_range(self):
        upload = self.upload(self.client, ["a.png"])[0]
        body = {"method": "A", "category": "Dirty", "library_ids": [self.p.library_id],
                "upload_ids": [upload["id"]]}
        default = self.client.post("/api/jobs/preview", json=body).json()["reuse"]["candidates"]
        wide = self.client.post("/api/jobs/preview", json={**body, "size": [1, 8000]}).json()["reuse"]["candidates"]
        narrow = self.client.post("/api/jobs/preview", json={**body, "size": [1, 2]})
        self.assertGreaterEqual(wide, default)
        self.assertEqual(narrow.status_code, 400)   # no Dirty defect that small
        self.assertIn("1～2 px", narrow.json()["error"])
        self.assertEqual(self.client.post("/api/jobs/preview", json={**body, "size": ["", ""]}).json()["reuse"]
                         ["candidates"], default)
        for bad in [[0, 10], [50, 10], [1, 9000], ["a", 10], [10]]:
            self.assertEqual(self.client.post("/api/jobs/preview", json={**body, "size": bad}).status_code, 400, bad)
        job_id = self.client.post("/api/jobs", json={**body, "size": ["10", "500"]}).json()["id"]
        self.assertEqual(self.client.get(f"/api/jobs/{job_id}").json()["settings"]["size"], [10, 500])
        self.assertEqual(self.client.get(f"/api/jobs/{job_id}/copy").json()["size"], [10, 500])

    def test_single_size_requires_a_pair(self):
        body = {"method": "B", "category": "Dirty", "upload_ids": [self.upload(self.client, ["a.png"])[0]["id"]]}
        for bad in ("19", {"1": 1, "9": 9}, [], [""], [None, None, None]):
            for path in ("/api/jobs/preview", "/api/jobs"):
                result = self.client.post(path, json={**body, "size": bad})
                self.assertEqual(result.status_code, 400, bad)
                self.assertIn("最长边", result.json()["error"])
        self.assertEqual(len(self.client.get("/api/backgrounds").json()), 1)

    def test_copy_legacy_and_preparing_job(self):
        body = {"method": "B", "category": "Dirty", "size": [8, 128],
                "upload_ids": [self.upload(self.client, ["a.png"])[0]["id"]]}
        job_id = self.client.post("/api/jobs", json=body).json()["id"]
        url = f"/api/jobs/{job_id}/copy"
        job = json.loads(self.p.db.one("SELECT config FROM jobs WHERE id = ?", job_id)["config"])
        del job["size"]
        with self.p.db.write() as connection:
            connection.execute("UPDATE jobs SET config = ? WHERE id = ?", (json.dumps(job), job_id))
        self.assertEqual(self.client.get(url).json()["size"], [8, 128])
        with self.p.db.write() as connection:
            connection.execute("UPDATE jobs SET status = 'preparing', config = '{}' WHERE id = ?", (job_id,))
        response = self.client.get(url)
        self.assertEqual(response.status_code, 400)
        self.assertIn("稍后", response.json()["error"])
        for invalid in ({}, {"mix": {"mode": "fixed", "classes": []}, "library_tables": []},
                        {"mix": {"mode": "fixed", "classes": [{}]}}):
            with self.p.db.write() as connection:
                connection.execute("UPDATE jobs SET status = 'failed', config = ? WHERE id = ?",
                                   (json.dumps(invalid), job_id))
            self.assertEqual(self.client.get(url).status_code, 400)

    def test_task_names_and_permissions(self):
        upload = self.upload(self.client, ["a.png"])[0]
        body = {"method": "A", "category": "Dirty", "library_ids": [self.p.library_id],
                "upload_ids": [upload["id"]]}
        for invalid in ["长" * 65, "两\n行", ["name"]]:
            for path in ["/api/jobs/preview", "/api/jobs"]:
                self.assertEqual(self.client.post(path, json={**body, "name": invalid}).status_code, 400)
        self.assertTrue(self.client.post("/api/jobs/preview", json=body).json()["name"].startswith("Dirty 贴图融合"))
        body["name"] = "  玻璃 / 污渍 2  "
        self.assertEqual(self.client.post("/api/jobs/preview", json=body).json()["name"], "玻璃 / 污渍 2")
        job_id = self.client.post("/api/jobs", json=body).json()["id"]
        url = f"/api/jobs/{job_id}"
        self.assertEqual(self.client.get(url).json()["name"], "玻璃 / 污渍 2")
        self.assertEqual(self.other.post(url + "/rename", json={"name": "修改"}).status_code, 400)
        self.assertEqual(self.client.post(url + "/rename", json={"name": "  "}).status_code, 400)
        self.assertEqual(self.client.post(url + "/rename", json={"name": "  实验 3 "}).json()["name"], "实验 3")
        self.assertEqual(self.client.get(url + "/copy").json()["name"], "实验 3")
        self.assertEqual(self.client.get(url).json()["queue_position"], 1)
        self.p.run_worker()
        with mock.patch.dict(os.environ, {"DEFECTGEN_ADMIN_PASSWORD": "temporary"}):
            self.other.post("/api/admin/login", json={"password": "temporary"})
        self.assertEqual(self.other.post(url + "/rename", json={"name": "已完成组"}).status_code, 200)
        index = self.other.get("/api/jobs?compact=true").json()[0]
        self.assertEqual((index["name"], index["preview_seq"], index["ok"]), ("已完成组", 0, 1))
        self.assertNotIn("session", index)
        self.assertNotIn("config", index)
        candidates = self.other.get("/api/admin/storage/candidates?start=2000-01-01&end=2099-12-31").json()
        self.assertEqual(candidates["jobs"][0]["name"], index["name"])
        with self.p.db.write() as connection:
            connection.execute("UPDATE service SET job_id = ?", (job_id,))
            connection.execute("UPDATE jobs SET cleaned_at = created_at WHERE id = ?", (job_id,))
        self.assertEqual(self.other.get("/api/admin/service").json()["job_name"], index["name"])
        self.assertNotIn("preview_seq", self.client.get("/api/jobs?compact=true").json()[0])

    def test_compact_index_includes_older_jobs(self):
        with self.p.db.write() as connection:
            connection.executemany("INSERT INTO jobs (session, name, category, method, status, queue_order, images,"
                                   " total, estimate_s, created_at, config) VALUES"
                                   " ('s', ?, 'Line', 'B', 'done', 1, 1, 1, 20, '2026-01-02T10:00:00', '{}')",
                                   [(f"样本 {n}",) for n in range(210)])
        self.assertEqual(len(self.client.get("/api/jobs").json()), 200)
        names = [j["name"] for j in self.client.get("/api/jobs?compact=true").json()]
        self.assertEqual(len(names), 210)
        self.assertIn("样本 0", names)

    def test_admin(self):
        self.assertEqual(self.client.post("/api/admin/class-tables", json={"name": "x", "text": "A"}).status_code, 403)
        with mock.patch.dict(os.environ, {"DEFECTGEN_ADMIN_PASSWORD": "secret-pass"}):
            self.assertEqual(self.client.post("/api/admin/login", json={"password": "wrong"}).status_code, 403)
            self.assertEqual(self.client.post("/api/admin/login", json={"password": "secret-pass"}).status_code, 200)
        self.assertTrue(self.client.get("/api/me").json()["admin"])
        self.assertFalse(self.other.get("/api/me").json()["admin"])
        response = self.client.post("/api/admin/class-tables", json={"name": "two", "text": "Dirty\nLine\nScratch"})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(self.client.post("/api/admin/categories/Dirty", json={"min_size": 10, "max_size": 5})
                         .status_code, 400)
        self.assertEqual(self.client.post("/api/admin/categories/Dirty", json={"min_size": 10}).status_code, 200)
        cats = {c["name"]: c for c in self.client.get("/api/categories").json()}
        self.assertEqual(cats["Dirty"]["min_size"], 10)
        response = self.client.post("/api/admin/libraries", json={"name": "outside", "root": "/etc", "format": "yolo"})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(self.client.post("/api/admin/service/stop", json={"mode": "after_item"}).status_code, 400)
        with mock.patch.object(service, "gpus", lambda db=None, config=None: []):
            self.assertEqual(self.client.get("/api/admin/gpus").json(), [])
            self.assertEqual(self.client.post("/api/admin/service/start", json={"gpu_uuid": "GPU-x"}).status_code, 400)
        self.assertEqual(self.client.post("/api/admin/service/force-stop").status_code, 400)
        self.assertIn("disks", self.client.get("/api/admin/storage").json())
        self.assertEqual(self.client.get("/api/admin/storage/candidates?start=x&end=y").status_code, 400)
        self.assertIn("cmdline", self.client.get("/api/admin/service").json())
        self.assertEqual(set(self.other.get("/api/me").json()["service"]), {"status", "fake", "job_id"})
        for path in ("/api/admin/gpus", "/api/admin/storage", "/api/admin/service/log", "/api/admin/service"):   # admins only
            self.assertEqual(self.other.get(path).status_code, 403, path)
        self.assertEqual(self.other.post("/api/admin/service/force-stop").status_code, 403)
        self.client.post("/api/admin/logout")
        self.assertFalse(self.client.get("/api/me").json()["admin"])

    def test_library_browse_and_import(self):
        listed = self.client.get("/api/libraries?category=Line").json()
        self.assertEqual(listed[0]["category_count"], 5)
        page = self.client.get(f"/api/libraries/{self.p.library_id}/defects?category=Dirty&limit=3").json()
        crop = page["items"][0]["crop_id"]
        for kind in ("thumb", "crop", "source"):
            response = self.client.get(f"/files/libraries/{self.p.library_id}/{kind}/{crop}")
            self.assertEqual(response.status_code, 200, kind)
        self.assertEqual(self.client.get(f"/files/libraries/{self.p.library_id}/crop/nope").status_code, 400)

        folder = self.p.folder / "batch"
        write_labelme(folder, "x1", (300, 200), [("dirty", square(20, 20, 30), "polygon")])
        files = [("files", (name, (folder / name).read_bytes(), "application/octet-stream"))
                 for name in ("x1.json", "x1.png")]
        response = self.client.post("/api/imports", files=files, data={
            "format": "labelme", "category": "Dirty", "aliases": "dirty=Dirty", "library_name": "mine"})
        self.assertEqual(response.status_code, 200, response.text)
        report = response.json()
        self.assertEqual(report["summary"]["defects"], 1)
        self.assertEqual(self.other.get(f"/api/imports/{report['id']}").status_code, 403)
        done = self.client.post(f"/api/imports/{report['id']}/commit").json()
        self.assertEqual(done["status"], "imported")
        self.assertEqual(done["target_name"], "mine")

    def test_server_folder_all_labels(self):
        source = self.p.folder / "server" / "raw_data"
        write_labelme(source, "s1", (300, 200), [("Glue", square(20, 20, 30), "polygon"),
                                                 ("Break", square(120, 60, 30), "polygon")])
        write_labelme(source / "sub", "s2", (300, 200), [("Glue", square(40, 40, 30), "polygon")])
        before = sorted((path.relative_to(source), path.stat().st_mtime_ns) for path in source.rglob("*"))
        form = {"format": "labelme", "all_labels": "1", "library_name": "coc"}
        for bad, message in (("raw_data", "绝对路径"), (str(source / "nope"), "没有")):
            response = self.client.post("/api/imports", data={**form, "source": bad})
            self.assertEqual(response.status_code, 400)
            self.assertIn(message, response.json()["error"])
        self.assertEqual(self.client.post("/api/imports", data={**form, "all_labels": ""}).status_code, 400)

        report = self.client.post("/api/imports", data={**form, "source": str(source)}).json()
        self.assertTrue(report["all_labels"])
        self.assertEqual(report["source"], str(source))
        self.assertEqual(report["summary"]["classes"], {"Glue": 2, "Break": 1})
        done = self.client.post(f"/api/imports/{report['id']}/commit").json()
        self.assertEqual(done["status"], "imported")
        names = {row["name"] for row in self.client.get("/api/categories").json()}
        self.assertTrue({"Glue", "Break"} <= names)
        self.assertEqual(sorted((path.relative_to(source), path.stat().st_mtime_ns) for path in source.rglob("*")),
                         before)   # read in place, never changed

        again = self.client.post("/api/imports", data={**form, "source": str(source), "library_name": "coc2"}).json()
        self.assertEqual(self.client.post(f"/api/imports/{again['id']}/discard").status_code, 200)
        self.assertTrue((source / "s1.json").exists() and (source / "sub" / "s2.png").exists())

    def test_server_folder_disabled_category_and_broken_link(self):
        source = self.p.folder / "server2"
        write_labelme(source, "s1", (300, 200), [("Glue", square(20, 20, 30), "polygon"),
                                                 ("Break", square(120, 60, 30), "polygon")])
        (source / "gone.png").symlink_to(source / "nowhere.png")   # not a permission problem
        from webapp import catalog
        catalog.get_category(self.p.db, "Glue", create=True)
        with self.p.db.write() as connection:
            connection.execute("UPDATE categories SET enabled = 0 WHERE name = 'Glue'")
        response = self.client.post("/api/imports", data={"format": "labelme", "all_labels": "1",
                                                         "library_name": "c3", "source": str(source)})
        self.assertEqual(response.status_code, 200, response.text)
        report = response.json()
        self.assertEqual(report["summary"]["classes"], {"Break": 1})
        self.assertTrue(any("Glue 已停用" in problem["reason"] for problem in report["problems"]))
        done = self.client.post(f"/api/imports/{report['id']}/commit")
        self.assertEqual(done.status_code, 200, done.text)

    def test_failed_server_check_leaves_no_record(self):
        source = self.p.folder / "server3"
        write_labelme(source, "s1", (300, 200), [("Glue", square(20, 20, 30), "polygon")])
        with mock.patch("webapp.uploads.check_import", side_effect=RuntimeError("boom")):
            with self.assertRaises(RuntimeError):
                self.client.post("/api/imports", data={"format": "labelme", "all_labels": "1",
                                                      "library_name": "c4", "source": str(source)})
        self.assertIsNone(self.p.db.one("SELECT 1 FROM imports WHERE library_name = 'c4'"))

    @unittest.skipIf(os.geteuid() == 0, "root reads everything")
    def test_server_folder_access_revoked_before_commit(self):
        source = self.p.folder / "server4"
        write_labelme(source / "sub", "s1", (300, 200), [("Glue", square(20, 20, 30), "polygon")])
        report = self.client.post("/api/imports", data={"format": "labelme", "all_labels": "1",
                                                       "library_name": "c5", "source": str(source)}).json()
        (source / "sub").chmod(0)
        try:
            response = self.client.post(f"/api/imports/{report['id']}/commit")
        finally:
            (source / "sub").chmod(0o755)
        self.assertEqual(response.status_code, 400)
        self.assertIn("chmod -R o+rX", response.json()["error"])
        self.assertEqual(self.client.get(f"/api/imports/{report['id']}").json()["status"], "checked")

    def test_backgrounds_from_server_folder(self):
        source = self.p.folder / "bg_server"
        (source / "sub").mkdir(parents=True)
        textured(400, 300, seed=1).save(source / "a.png")
        textured(400, 300, seed=2).save(source / "sub" / "b.jpg")
        textured(100, 100, seed=3).save(source / "small.png")   # under 256 px: kept with a reason
        (source / "notes.txt").write_text("x")
        before = sorted((path.relative_to(source), path.stat().st_mtime_ns) for path in source.rglob("*"))
        response = self.client.post("/api/backgrounds", data={"source": str(source)})
        self.assertEqual(response.status_code, 200, response.text)
        added = {row["name"]: row["error"] for row in response.json()}
        self.assertEqual(set(added), {"a.png", "b.jpg", "small.png"})
        self.assertIsNone(added["a.png"])
        self.assertTrue(added["small.png"])
        self.assertEqual(sorted((path.relative_to(source), path.stat().st_mtime_ns) for path in source.rglob("*")),
                         before)   # copied, never moved
        self.assertEqual(len(self.client.get("/api/backgrounds").json()), 3)
        self.assertEqual(self.other.get("/api/backgrounds").json(), [])
        empty = self.p.folder / "bg_empty"
        empty.mkdir()
        for bad in (str(empty), "relative/path"):
            self.assertEqual(self.client.post("/api/backgrounds", data={"source": bad}).status_code, 400)
        self.assertEqual(self.client.post("/api/backgrounds", data={}).status_code, 400)

    @mock.patch("webapp.uploads.backgrounds.MAX_PER_TASK", 2)
    def test_server_limit_before_copy_counts_only_usable_session_images(self):
        source = self.p.folder / "boards"
        (source / "sub").mkdir(parents=True)
        textured(400, 300).save(source / "a.jpg")
        textured(400, 300).save(source / "sub" / "b.jpg")
        self.upload(self.client, ["existing.png"])
        self.client.post("/api/backgrounds", files={"files": ("small.png", png((100, 100)), "image/png")})
        before = self.client.get("/api/backgrounds").json()
        with mock.patch("webapp.uploads.shutil.copyfile", wraps=shutil.copyfile) as copy:
            response = self.client.post("/api/backgrounds", data={"source": str(source)})
            self.assertEqual(response.status_code, 400)
            self.assertIn("最多 2 张", response.json()["error"])
            copy.assert_not_called()
        self.assertEqual(self.client.get("/api/backgrounds").json(), before)
        self.assertEqual(self.other.post("/api/backgrounds", data={"source": str(source)}).status_code, 200)
        self.assertEqual(self.client.post("/api/backgrounds", data={"source": str(source / "sub")}).status_code, 200)

    def test_server_image_disappears_while_copying(self):
        source = self.p.folder / "boards"
        source.mkdir()
        for name in ("a.jpg", "b.jpg"):
            textured(400, 300).save(source / name)
        copy = shutil.copyfile

        def vanishing(src, dest):
            if src.name == "b.jpg":
                raise FileNotFoundError("file disappeared")
            return copy(src, dest)

        with mock.patch("webapp.uploads.shutil.copyfile", side_effect=vanishing):
            response = self.client.post("/api/backgrounds", data={"source": str(source)})
        self.assertEqual(response.status_code, 400)
        self.assertIn("b.jpg", response.json()["error"])
        self.assertFalse(list((self.p.config.data_root / "tmp").glob("server_*")))
        self.assertEqual(self.client.get("/api/backgrounds").json(), [])

    def test_server_image_stat_failure_and_oversized_folder(self):
        source = self.p.folder / "boards"
        source.mkdir()
        image = source / "a.jpg"
        image.touch()
        original_stat = Path.stat

        def failing_stat(path, *args, **kwargs):
            if path == image:
                raise OSError("stale file handle")
            return original_stat(path, *args, **kwargs)

        with mock.patch.object(Path, "stat", failing_stat):
            response = self.client.post("/api/backgrounds", data={"source": str(source)})
        self.assertEqual(response.status_code, 400)
        self.assertIn("a.jpg", response.json()["error"])
        for i in range(200):
            (source / f"{i}.jpg").touch()
        with mock.patch("webapp.uploads.shutil.copyfile") as copy:
            response = self.client.post("/api/backgrounds", data={"source": str(source)})
            copy.assert_not_called()
        self.assertEqual(response.status_code, 400)
        self.assertIn("最多 200 张", response.json()["error"])
        self.assertEqual(self.client.get("/api/backgrounds").json(), [])

    @mock.patch("webapp.uploads.backgrounds.MAX_PER_TASK", 1)
    def test_other_tab_takes_last_place_during_server_copy(self):
        source = self.p.folder / "boards"
        source.mkdir()
        textured(400, 300).save(source / "a.jpg")
        self.client.get("/api/me")
        session = self.client.cookies.get("dg_session")
        copy = shutil.copyfile

        def competing_upload(src, dest):
            self.p.upload(session, [("first.png", (400, 300))])
            return copy(src, dest)

        with mock.patch("webapp.uploads.shutil.copyfile", side_effect=competing_upload):
            response = self.client.post("/api/backgrounds", data={"source": str(source)})
        self.assertEqual(response.status_code, 400)
        self.assertEqual([b["name"] for b in self.client.get("/api/backgrounds").json()], ["first.png"])
        folder = self.p.config.uploads_dir
        self.assertEqual(len(list(folder.glob("*/files/*"))), 1)
        self.assertEqual(len(list(folder.glob("*/thumbs/*"))), 1)

    @unittest.skipIf(os.geteuid() == 0, "root reads everything")
    def test_server_folder_without_read_access(self):
        source = self.p.folder / "locked"
        write_labelme(source, "s1", (300, 200), [("Glue", square(20, 20, 30), "polygon")])
        (source / "s1.json").chmod(0)
        try:
            added = self.client.post("/api/backgrounds", data={"source": str(source)})
            self.assertEqual(added.status_code, 200, added.text)
            response = self.client.post("/api/imports", data={"format": "labelme", "all_labels": "1",
                                                             "library_name": "x", "source": str(source)})
        finally:
            (source / "s1.json").chmod(0o644)
        self.assertEqual(response.status_code, 400)
        error = response.json()["error"]
        self.assertIn("s1.json", error)
        self.assertIn(f"chmod -R o+rX {source}", error)
        self.assertIn("setfacl -R -m u:", error)


if __name__ == "__main__":
    unittest.main()
