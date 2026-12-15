"""M3: starting, watching and stopping the model service (PRD 5.9, 6.1, 6.2, F-JOB-11..13), and
disk usage and clean-up (5.10). The model service runs as a real subprocess with the fake
renderer; nvidia-smi is replaced, so this runs without a GPU."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

from webapp import exports, jobs, service, storage, worker as worker_module
from webapp.catalog import UserError
from webapp.config import load
from webapp.db import loads, now
from webapp.worker import Stop

from tests.test_webapp_flow import Platform

GPU = {"index": 0, "uuid": "GPU-test-0000", "name": "Test GPU", "used_mib": 1000.0, "free_mib": 40000.0,
       "total_mib": 46000.0, "utilization": 0.0, "processes": []}


def wait_for(condition, timeout=30, step=0.1):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = condition()
        if value:
            return value
        time.sleep(step)
    raise AssertionError("timed out")


class ServiceTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.p = Platform(self.temp.name)
        path = Path(self.temp.name) / "config.json"
        path.write_text(json.dumps({
            "data_root": str(self.p.config.data_root), "db_path": str(self.p.config.db_path),
            "read_roots": [str(root) for root in self.p.config.read_roots], "builtin_libraries": [],
            "worker_args": ["--fake", "--item-seconds", "0.4"], "kill_after": 3, "heartbeat_timeout": 30,
            "model_dir": "/models/flux-fill"}))
        self.config = load(str(path))
        self.patches = [mock.patch.object(service, "gpus", lambda db=None, config=None: [GPU]),
                        mock.patch.object(service, "compute_apps", lambda: [])]
        for patch in self.patches:
            patch.start()

    def tearDown(self):
        row = self.p.db.one("SELECT * FROM service WHERE id = 1")
        for pid in service.service_pids(row):
            os.kill(pid, 9)
        for patch in self.patches:
            patch.stop()
        self.temp.cleanup()

    def row(self):
        return self.p.db.one("SELECT * FROM service WHERE id = 1")

    def submit(self, repeats=4):
        added = self.p.upload("s1", [("a.png", (400, 300))])
        return jobs.submit(self.p.db, self.config, "s1", {
            "method": "A", "category": "Dirty", "library_ids": [self.p.library_id],
            "upload_ids": [added[0]["id"]], "repeats": repeats})

    def settle(self, status):
        """Run the monitor until the service reaches status."""
        return wait_for(lambda: (service.check(self.p.db, self.config) or True) and self.row()["status"] == status)

    def start(self):
        result = service.start(self.p.db, self.config, GPU["uuid"])
        wait_for(lambda: self.row()["status"] == "running")
        return result["pid"]

    def test_start_and_stop_after_the_task(self):   # F-ADM-2, F-ADM-5, F-ADM-7, 6.1
        job_id = self.submit(2)
        pid = self.start()
        row = self.row()
        self.assertEqual((row["pid"], row["own_session"], row["gpu_uuid"]), (pid, 1, GPU["uuid"]))
        self.assertEqual(row["pid_start"], service.proc_info(pid)["start"])
        with open(f"/proc/{pid}/environ", "rb") as stream:   # the chosen GPU, by UUID
            environment = dict(part.split(b"=", 1) for part in stream.read().split(b"\0") if b"=" in part)
        self.assertEqual(environment[b"CUDA_VISIBLE_DEVICES"], GPU["uuid"].encode())
        self.assertEqual(environment[b"CUDA_DEVICE_ORDER"], b"PCI_BUS_ID")
        self.assertEqual(environment[b"HF_HUB_OFFLINE"], b"1")   # PRD 8.2 (review M3 Bug 1)
        self.assertEqual(environment[b"DEFECTGEN_FLUX_FILL"], b"/models/flux-fill")
        with self.assertRaises(UserError):   # one model service at a time
            service.start(self.p.db, self.config, GPU["uuid"])
        wait_for(lambda: jobs.get_job(self.p.db, job_id)["status"] == "running")
        service.request_stop(self.p.db, "after_job")
        self.settle("stopped")
        self.assertEqual(jobs.get_job(self.p.db, job_id)["status"], "done")
        self.assertIsNone(self.row()["pid"])
        self.assertFalse(service.pid_alive(pid))
        self.assertIn("启动模型服务", service.log_tail(self.config))

    def test_not_stopped_while_the_gpu_still_lists_it(self):   # F-ADM-7
        pid = self.start()
        service.request_stop(self.p.db, "after_job")
        wait_for(lambda: not service.pid_alive(pid))
        with mock.patch.object(service, "compute_apps", lambda: [(pid, GPU["uuid"], 20000.0)]):
            self.assertFalse(service.check(self.p.db, self.config))
            self.assertEqual(self.row()["status"], "stopping")
        self.settle("stopped")

    def test_low_memory_asks_first(self):   # F-ADM-2
        low = dict(GPU, free_mib=10 * 1024.0)
        with mock.patch.object(service, "gpus", lambda db=None, config=None: [low]):
            self.assertIn("可能显存不足", service.start(self.p.db, self.config, low["uuid"])["warning"])
            self.assertEqual(self.row()["status"], "stopped")
            service.start(self.p.db, self.config, low["uuid"], confirm=True)
        wait_for(lambda: self.row()["status"] == "running")

    def test_force_stop_and_resume(self):   # F-ADM-12, F-JOB-11
        job_id = self.submit(6)
        self.start()
        wait_for(lambda: self.p.db.one("SELECT COUNT(*) FROM items WHERE job_id = ? AND status = 'ok'", job_id)[0] >= 1)
        service.force_stop(self.p.db, self.config, wait=True)
        row = jobs.get_job(self.p.db, job_id)
        self.assertEqual((row["status"], row["error"]), ("failed", "被强制停止"))
        self.assertEqual(self.p.db.one("SELECT COUNT(*) FROM items WHERE job_id = ? AND status = 'running'", job_id)[0], 0)
        self.settle("stopped")
        done = {r["name"] for r in self.p.db.all("SELECT name FROM items WHERE job_id = ? AND status = 'ok'", job_id)}
        jobs.resume(self.p.db, job_id, "s1", False)
        self.start()
        wait_for(lambda: jobs.get_job(self.p.db, job_id)["status"] == "done")
        manifest = (self.config.jobs_dir / str(job_id) / "manifest.jsonl").read_text().splitlines()
        names = [json.loads(line)["id"] for line in manifest]
        self.assertEqual(len(names), 6)   # each item rendered once: the finished ones were skipped
        self.assertTrue(done <= set(names))

    def test_killed_process_fails_its_task(self):   # acceptance 8, F-ADM-8
        job_id = self.submit(6)
        pid = self.start()
        wait_for(lambda: jobs.get_job(self.p.db, job_id)["status"] == "running")
        os.kill(pid, 9)
        self.settle("error")
        self.assertIn("意外退出", self.row()["message"])
        self.assertIn("启动模型服务", self.row()["message"])   # with the end of the log (F-ADM-4)
        row = jobs.get_job(self.p.db, job_id)
        self.assertEqual(row["status"], "failed")
        jobs.resume(self.p.db, job_id, "s1", False)
        self.start()   # 'error' with no process left may start again
        wait_for(lambda: jobs.get_job(self.p.db, job_id)["status"] == "done")
        names = [json.loads(line)["id"] for line in
                 (self.config.jobs_dir / str(job_id) / "manifest.jsonl").read_text().splitlines()]
        self.assertEqual(len(names), len(set(names)))

    def test_stop_after_item_returns_to_the_head(self):   # F-ADM-6, F-JOB-4
        first, second = self.submit(6), self.submit(1)
        self.start()
        wait_for(lambda: self.p.db.one("SELECT COUNT(*) FROM items WHERE job_id = ? AND status = 'ok'", first)[0] >= 1)
        service.request_stop(self.p.db, "after_item")
        self.settle("stopped")
        self.assertEqual(jobs.get_job(self.p.db, first)["status"], "queued")
        listed = {job["id"]: job.get("queue_position") for job in jobs.list_jobs(self.p.db, "s1", False)}
        self.assertEqual((listed[first], listed[second]), (1, 2))

    def test_lost_heartbeat_then_force_stop(self):   # F-ADM-3, F-ADM-8, F-ADM-12
        job_id = self.submit(6)
        pid = self.start()
        wait_for(lambda: jobs.get_job(self.p.db, job_id)["status"] == "running")
        with self.p.db.write() as connection:   # as if the process hung for a minute
            connection.execute("UPDATE service SET heartbeat_at = '2000-01-01T00:00:00' WHERE id = 1")
        self.assertTrue(service.check(self.p.db, self.config))
        self.assertEqual(self.row()["status"], "error")
        self.assertEqual(jobs.get_job(self.p.db, job_id)["status"], "failed")
        # The worker notices it lost the row before its next item and leaves by itself.
        wait_for(lambda: (service.check(self.p.db, self.config) or True) and not service.pid_alive(pid))
        wait_for(lambda: (service.check(self.p.db, self.config) or True) and self.row()["pid"] is None)
        self.assertIn(self.row()["status"], ("error", "stopped"))
        self.assertEqual(jobs.get_job(self.p.db, job_id)["status"], "failed")

    def test_web_service_restart_keeps_watching(self):   # acceptance 9, 6.1
        job_id = self.submit(4)
        pid = self.start()
        handles = dict(service._children)
        service._children.clear()   # a restarted web service has no handle on the process
        self.assertFalse(service.check(self.p.db, self.config))
        self.assertEqual(self.row()["status"], "running")
        wait_for(lambda: jobs.get_job(self.p.db, job_id)["status"] == "done")
        service.request_stop(self.p.db, "after_job")
        wait_for(lambda: service.proc_info(pid) is None or service.proc_info(pid)["state"] == "Z")
        for process in handles.values():   # this test process is the parent: reap it as init would
            process.wait()
        self.settle("stopped")


class ProcessCheckTest(unittest.TestCase):
    """Identity checks before any signal (F-ADM-12) and the start timeout (F-ADM-4)."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.p = Platform(self.temp.name)
        self.p.config.start_timeout, self.p.config.kill_after = 1, 2
        self.patch = mock.patch.object(service, "compute_apps", lambda: [])
        self.patch.start()

    def tearDown(self):
        self.patch.stop()
        self.temp.cleanup()

    def spawn(self, *argv):
        process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", *argv],
                                   start_new_session=True)
        self.addCleanup(lambda: (process.kill(), process.wait()))
        service._children[process.pid] = process
        wait_for(lambda: service.proc_info(process.pid) and "time.sleep" in service.proc_info(process.pid)["cmdline"])
        return process

    def hold(self, process, status="running", **values):
        info = service.proc_info(process.pid)
        values = {"status": status, "pid": process.pid, "pid_start": info["start"], "cmdline": info["cmdline"],
                  "own_session": 1, "heartbeat_at": now(), "started_at": now(), "exit_status": None,
                  "forced_at": None} | values
        with self.p.db.write() as connection:
            connection.execute(f"UPDATE service SET {', '.join(f'{key} = ?' for key in values)} WHERE id = 1",
                               tuple(values.values()))

    def test_reused_pid_is_never_signalled(self):
        process = self.spawn("webapp.worker")
        self.hold(process, pid_start="1")   # same number, different start time: not ours
        self.assertEqual(service.service_pids(self.p.db.one("SELECT * FROM service WHERE id = 1")), set())
        service.force_stop(self.p.db, self.p.config, wait=True)
        self.assertIsNone(process.poll())
        service.check(self.p.db, self.p.config)
        self.assertEqual(self.p.db.one("SELECT status FROM service WHERE id = 1")[0], "stopped")

    def test_reused_pid_leading_another_session(self):   # review M3 Bug 2.1
        code = "import subprocess, time; subprocess.Popen(['sleep', '60']); time.sleep(60)"
        process = subprocess.Popen([sys.executable, "-c", code, "webapp.worker"], start_new_session=True)
        self.addCleanup(lambda: (os.killpg(process.pid, 9), process.wait()))
        wait_for(lambda: any(service.proc_info(int(e.name)) and service.proc_info(int(e.name))["session"] == process.pid
                             and int(e.name) != process.pid for e in Path("/proc").iterdir() if e.name.isdigit()))
        self.hold(process, pid_start="1")   # our service had this PID long ago; now another session leads with it
        self.assertEqual(service.service_pids(self.p.db.one("SELECT * FROM service WHERE id = 1")), set())
        service.force_stop(self.p.db, self.p.config, wait=True)
        self.assertIsNone(process.poll())

    def test_gpu_list_unknown_or_reused(self):   # review M3 Bug 2.2
        process = self.spawn("webapp.worker")
        self.hold(process, status="stopping", exit_status="stopped")
        row = dict(self.p.db.one("SELECT * FROM service WHERE id = 1"), pid=process.pid)
        with mock.patch.object(service, "compute_apps", lambda: None):   # nvidia-smi did not answer
            self.assertTrue(service._on_gpu(row))
        with mock.patch.object(service, "compute_apps", lambda: [(process.pid, "GPU-x", 100.0)]):
            self.assertTrue(service._on_gpu(row))
            self.assertFalse(service._on_gpu(dict(row, pid_start="1")))   # the listed PID is a newer process
        with mock.patch.object(service, "_nvidia_smi", mock.Mock(side_effect=FileNotFoundError)):
            self.assertEqual(service.compute_apps(), [])
            with self.assertRaises(UserError):
                service.gpus(self.p.db, self.p.config)
            self.p.config.worker_args = ["--fake"]
            self.assertEqual(service.gpus(self.p.db, self.p.config)[0]["uuid"], "GPU-fake")

    def test_force_stop_of_an_error_without_process(self):   # review M3 Bug 2.3
        with self.p.db.write() as connection:
            connection.execute("UPDATE service SET status = 'error', pid = NULL, message = 'x' WHERE id = 1")
        with self.assertRaises(UserError):
            service.force_stop(self.p.db, self.p.config)
        self.assertEqual(self.p.db.one("SELECT status FROM service WHERE id = 1")[0], "error")

    def test_foreign_command_line_is_refused(self):
        process = self.spawn()
        self.hold(process)
        with self.assertRaises(UserError):
            service.force_stop(self.p.db, self.p.config)
        self.assertIsNone(process.poll())

    def test_start_timeout_kills_and_reports(self):
        process = self.spawn("webapp.worker")
        self.hold(process, status="starting", heartbeat_at=None, started_at="2000-01-01T00:00:00")
        self.assertTrue(service.check(self.p.db, self.p.config))
        wait_for(lambda: process.poll() is not None)
        wait_for(lambda: (service.check(self.p.db, self.p.config) or True) and
                 self.p.db.one("SELECT status FROM service WHERE id = 1")[0] == "error")
        self.assertIn("启动超时", self.p.db.one("SELECT message FROM service WHERE id = 1")[0])

    def test_missing_model_files(self):   # F-ADM-4
        environment = dict(os.environ, DEFECTGEN_FLUX_FILL=str(Path(self.temp.name) / "no-model"),
                           DEFECTGEN_DATA_ROOT=str(self.p.config.data_root), DEFECTGEN_DB=str(self.p.config.db_path))
        environment.pop("DEFECTGEN_CONFIG", None)
        result = subprocess.run([sys.executable, "-m", "webapp.worker"], env=environment, capture_output=True,
                                text=True, cwd=service.REPO, timeout=120)
        self.assertEqual(result.returncode, worker_module.MISSING_MODEL, result.stderr)
        row = self.p.db.one("SELECT * FROM service WHERE id = 1")
        self.assertEqual(row["exit_status"], "error")
        self.assertIn("模型文件缺失", row["message"])
        service.check(self.p.db, self.p.config)   # shown at once ...
        service.check(self.p.db, self.p.config)   # ... the PID goes once the GPU does not list it
        row = self.p.db.one("SELECT * FROM service WHERE id = 1")
        self.assertEqual((row["status"], row["pid"]), ("error", None))
        self.assertIn("模型文件缺失", row["message"])

    def test_out_of_memory_while_loading(self):   # F-ADM-4, F-JOB-13
        from defectgen import pipeline

        def load(*args, **kwargs):
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")

        with mock.patch.dict(os.environ, {"DEFECTGEN_DATA_ROOT": str(self.p.config.data_root),
                                          "DEFECTGEN_DB": str(self.p.config.db_path)}), \
                mock.patch.object(worker_module, "_missing_model", lambda path: None), \
                mock.patch.object(pipeline, "load_pipeline", load), \
                mock.patch("signal.signal"):
            os.environ.pop("DEFECTGEN_CONFIG", None)
            with self.assertRaises(SystemExit) as raised:
                worker_module.main([])
        self.assertEqual(raised.exception.code, 3)
        row = self.p.db.one("SELECT * FROM service WHERE id = 1")
        self.assertEqual(row["exit_status"], "error")
        self.assertIn("显存不足", row["message"])

    def test_worker_leaves_when_the_service_was_taken_away(self):
        worker = self.p.worker()
        with self.p.db.write() as connection:
            connection.execute("UPDATE service SET status = 'error' WHERE id = 1")
        with self.assertRaises(Stop):
            worker.claim()

    def test_idle_stop(self):   # F-ADM-10
        self.p.config.idle_stop_minutes = 0.0001
        worker = self.p.worker()
        with mock.patch.object(worker_module, "IDLE_S", 0.01):
            worker.run()
        row = self.p.db.one("SELECT * FROM service WHERE id = 1")
        self.assertEqual((row["status"], row["exit_status"]), ("stopping", "stopped"))
        self.assertIn("空闲", row["message"])


class StorageTest(unittest.TestCase):
    """F-DATA-2..4 and 6.4 rule 4."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.p = Platform(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def finished_job(self):
        added = self.p.upload("s1", [("a.png", (400, 300))])
        job_id = jobs.submit(self.p.db, self.p.config, "s1", {
            "method": "A", "category": "Dirty", "library_ids": [self.p.library_id],
            "upload_ids": [added[0]["id"]], "repeats": 2})
        self.p.run_worker()
        self.assertEqual(jobs.get_job(self.p.db, job_id)["status"], "done")
        return job_id

    def test_usage_matches_the_files(self):
        job_id = self.finished_job()
        usage = storage.usage(self.p.db, self.p.config)
        job_dir = self.p.config.jobs_dir / str(job_id)
        on_disk = sum(path.stat().st_size for path in job_dir.rglob("*") if path.is_file()
                      and path.name != "manifest.jsonl")
        self.assertEqual(usage["jobs"]["bytes"], on_disk)
        self.assertEqual(usage["jobs"]["months"][0]["jobs"], 1)
        self.assertGreater(usage["library_cache"], 0)
        self.assertEqual({disk["name"] for disk in usage["disks"]}, {"平台数据目录", "导出根目录", "数据库所在的本机盘"})

    def test_clean_jobs(self):
        cleaned, exporting = self.finished_job(), self.finished_job()
        today = now()[:10]
        found = storage.candidates(self.p.db, today, today)
        self.assertEqual([job["id"] for job in found["jobs"]], [cleaned, exporting])
        with self.p.db.write() as connection:   # an export still running keeps its task (6.4 rule 4)
            connection.execute("INSERT INTO exports (job_id, created_at, mode, format, count, status)"
                               " VALUES (?, ?, 'download', 'yolo', 1, 'running')", (exporting, now()))
        result = storage.clean_jobs(self.p.db, self.p.config, [cleaned, exporting], wait=True)
        self.assertEqual((result["marked"], result["skipped"]), ([cleaned], [exporting]))
        job_dir = self.p.config.jobs_dir / str(cleaned)
        self.assertEqual([path.name for path in job_dir.iterdir()], ["manifest.jsonl"])
        self.assertTrue(any((self.p.config.jobs_dir / str(exporting)).rglob("*.png")))
        row = self.p.db.one("SELECT * FROM cleanups WHERE id = ?", result["cleanup_id"])
        self.assertEqual((row["status"], loads(row["jobs"])), ("done", [cleaned]))
        self.assertGreater(row["freed"], 0)
        self.assertEqual(storage.candidates(self.p.db, today, today)["jobs"][0]["id"], exporting)
        with self.assertRaises(UserError):
            exports.summary(self.p.db, cleaned)
        with self.assertRaises(UserError):
            exports._record(self.p.db, cleaned, "download", "yolo")
        with self.p.db.write() as connection:
            connection.execute("UPDATE jobs SET status = 'failed' WHERE id = ?", (cleaned,))
        with self.assertRaises(UserError):
            jobs.resume(self.p.db, cleaned, "s1", False)
        self.assertEqual(storage.usage(self.p.db, self.p.config)["jobs"]["months"][0]["cleaned"], 1)

    def test_running_tasks_are_never_cleaned(self):
        added = self.p.upload("s1", [("a.png", (400, 300))])
        job_id = jobs.submit(self.p.db, self.p.config, "s1", {
            "method": "A", "category": "Dirty", "library_ids": [self.p.library_id],
            "upload_ids": [added[0]["id"]], "repeats": 1})
        self.assertEqual(storage.clean_jobs(self.p.db, self.p.config, [job_id], wait=True)["skipped"], [job_id])
        self.assertTrue(any((self.p.config.jobs_dir / str(job_id) / "inputs").iterdir()))

    def test_cleanup_edges(self):   # review M3 Bug 3, minor 2
        with self.assertRaises(UserError):
            storage.clean_jobs(self.p.db, self.p.config, ["x"])
        added = self.p.upload("s1", [("a.png", (400, 300))])
        queued = jobs.submit(self.p.db, self.p.config, "s1", {
            "method": "A", "category": "Dirty", "library_ids": [self.p.library_id],
            "upload_ids": [added[0]["id"]], "repeats": 1})
        self.assertEqual(storage.clean_jobs(self.p.db, self.p.config, [queued]),
                         {"cleanup_id": None, "marked": [], "skipped": [queued]})
        self.assertEqual(self.p.db.one("SELECT COUNT(*) FROM cleanups")[0], 0)
        first, second = self.finished_job(), self.finished_job()
        real = storage._empty_folder
        calls = []

        def fail_second(folder):
            calls.append(folder)
            if len(calls) == 2:
                raise OSError("disk went away")
            return real(folder)

        with mock.patch.object(storage, "_empty_folder", fail_second), \
                mock.patch("threading.excepthook"):   # the error is the point: keep it off the test output
            result = storage.clean_jobs(self.p.db, self.p.config, [first, second], wait=True)
        row = self.p.db.one("SELECT * FROM cleanups WHERE id = ?", result["cleanup_id"])
        self.assertEqual(row["status"], "interrupted")
        self.assertTrue(any((self.p.config.jobs_dir / str(second)).rglob("*.png")))
        storage.retry(self.p.db, self.p.config, result["cleanup_id"], wait=True)
        self.assertEqual(self.p.db.one("SELECT status FROM cleanups WHERE id = ?", result["cleanup_id"])[0], "done")
        self.assertEqual([path.name for path in (self.p.config.jobs_dir / str(second)).iterdir()], ["manifest.jsonl"])

    def test_bad_dates(self):
        with self.assertRaises(UserError):
            storage.candidates(self.p.db, "12/01", "2026-12-09")
        with self.assertRaises(UserError):
            storage.candidates(self.p.db, "2026-12-09", "2026-12-01")

    def test_stale_uploads(self):
        old, new = self.p.upload("s1", [("old.png", (300, 300)), ("new.png", (300, 300))])
        with self.p.db.write() as connection:
            connection.execute("UPDATE uploads SET created_at = '2000-01-01T00:00:00' WHERE id = ?", (old["id"],))
        pending = storage.pending_uploads(self.p.db)
        self.assertEqual([row["id"] for row in pending["backgrounds"]], [old["id"]])
        path = Path(self.p.db.one("SELECT path FROM uploads WHERE id = ?", old["id"])[0])
        result = storage.clean_uploads(self.p.db, self.p.config)
        self.assertEqual((result["backgrounds"], result["imports"]), (1, 0))
        self.assertFalse(path.exists())
        self.assertEqual([row["id"] for row in self.p.db.all("SELECT id FROM uploads")], [new["id"]])

    def test_interrupted_cleanup_is_marked(self):
        with self.p.db.write() as connection:
            connection.execute("INSERT INTO cleanups (kind, created_at, status) VALUES ('jobs', ?, 'running')", (now(),))
        self.assertEqual(storage.recover(self.p.db), 1)


if __name__ == "__main__":
    unittest.main()


class ServiceRegressionTest(unittest.TestCase):
    """Regression tests for model service lifecycle and state transitions."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.p = Platform(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def submit(self, repeats=2, names=(("a.png", (400, 300)),)):
        added = self.p.upload("s1", list(names))
        return jobs.submit(self.p.db, self.p.config, "s1", {
            "method": "A", "category": "Dirty", "library_ids": [self.p.library_id],
            "upload_ids": [entry["id"] for entry in added], "repeats": repeats})

    def test_given_up_worker_cannot_finish_a_failed_task(self):   # 1
        from webapp import fake
        job_id = self.submit(1)
        worker = self.p.worker(999999)

        def render(*args, **kwargs):   # the monitor gives up on the process while it renders
            with self.p.db.write() as connection:
                connection.execute("UPDATE service SET status = 'error' WHERE id = 1")
                service._fail_task(connection, "模型服务异常退出")
            return fake.render(*args, **kwargs)

        worker.render = render
        with self.assertRaises(Stop):
            worker.run_job(worker.claim())
        self.assertEqual(jobs.get_job(self.p.db, job_id)["status"], "failed")
        self.assertEqual(self.p.db.one("SELECT status FROM items WHERE job_id = ?", job_id)[0], "pending")

    def test_cancel_during_the_last_item(self):   # 1
        from webapp import fake
        job_id = self.submit(1)
        worker = self.p.worker(999999)

        def render(*args, **kwargs):
            jobs.cancel(self.p.db, job_id, "s1", False)
            return fake.render(*args, **kwargs)

        worker.render = render
        worker.run_job(worker.claim())
        self.assertEqual(jobs.get_job(self.p.db, job_id)["status"], "cancelled")

    def test_dead_process_fails_its_task_when_nvidia_smi_does_not_answer(self):   # 2
        job_id = self.submit(1)
        with self.p.db.write() as connection:
            connection.execute("UPDATE service SET status = 'running', pid = 999999, exit_status = NULL WHERE id = 1")
            connection.execute("UPDATE jobs SET status = 'running' WHERE id = ?", (job_id,))
        with mock.patch.object(service, "compute_apps", lambda: None):
            self.assertTrue(service.check(self.p.db, self.p.config))
            row = self.p.db.one("SELECT * FROM service WHERE id = 1")
            self.assertEqual((row["status"], row["pid"]), ("error", 999999))   # PID kept until the GPU lets go
            self.assertEqual(jobs.get_job(self.p.db, job_id)["status"], "failed")
            self.assertTrue(service._on_gpu(row))   # unknown: a new start waits (service.start checks this)
        with mock.patch.object(service, "compute_apps", lambda: []):
            service.check(self.p.db, self.p.config)
        self.assertIsNone(self.p.db.one("SELECT pid FROM service WHERE id = 1")[0])

    def test_stopped_waits_for_the_gpu_but_the_task_does_not(self):   # 2
        job_id = self.submit(1)
        with self.p.db.write() as connection:
            connection.execute("UPDATE service SET status = 'stopping', pid = 999999, exit_status = 'stopped'"
                               " WHERE id = 1")
            connection.execute("UPDATE jobs SET status = 'running' WHERE id = ?", (job_id,))
        with mock.patch.object(service, "compute_apps", lambda: None):
            service.check(self.p.db, self.p.config)
        self.assertEqual(self.p.db.one("SELECT status FROM service WHERE id = 1")[0], "stopping")
        self.assertEqual(jobs.get_job(self.p.db, job_id)["status"], "failed")

    def test_library_ids_are_not_reused_and_tables_are_kept(self):   # 3
        job_id = self.submit(1)
        self.p.run_worker()
        before = exports.class_table_options(self.p.db, jobs.get_job(self.p.db, job_id))[0]
        self.assertEqual((before["id"], before["names"]), (self.p.library_id, ["Dirty", "Line"]))
        catalog_module = __import__("webapp.catalog", fromlist=["catalog"])
        catalog_module.delete_library(self.p.db, self.p.config, self.p.library_id)
        root = self.p.folder / "server" / "lib2"
        from tests.helpers import write_yolo_library, square
        write_yolo_library(root, {"train/t": ((300, 300), [(0, square(50, 50, 20))])})
        (root / "classes.txt").write_text("Line\nDirty\n")
        new_id = catalog_module.register_library(self.p.db, self.p.config, "testlib", root, "yolo", ["train"])
        self.assertNotEqual(new_id, self.p.library_id)
        after = exports.class_table_options(self.p.db, jobs.get_job(self.p.db, job_id))[0]
        self.assertEqual((after["names"], after["class_id"]), (["Dirty", "Line"], 0))

    def test_two_saves_with_the_same_name(self):   # 4; F-EXP-5 after the second review
        job_id = self.submit(1)
        self.p.run_worker()
        choice = {"kind": "library", "id": self.p.library_id}
        with mock.patch("defectgen.export.package_name", lambda *args, **kwargs: "same"):
            first = exports.save(self.p.db, self.p.config, job_id, "yolo", choice, "")
            with self.assertRaisesRegex(UserError, "请稍后重试"):   # writing or written: refused, not overwritten
                exports.save(self.p.db, self.p.config, job_id, "yolo", choice, "")
            self.assertEqual(exports.wait_for(self.p.db, first)["status"], "done")
            with self.assertRaisesRegex(UserError, "已经存在"):
                exports.save(self.p.db, self.p.config, job_id, "yolo", choice, "")
        self.assertEqual(sorted(path.name for path in self.p.config.export_root.iterdir()), ["same"])

    def test_import_into_a_new_library_can_be_retried(self):   # 5
        from tests.helpers import write_labelme, square
        from webapp import catalog
        folder = self.p.folder / "batch"
        write_labelme(folder, "x1", (300, 200), [("Dirty", square(20, 20, 30), "polygon")])
        files = [(folder / name, name) for name in ("x1.png", "x1.json")]
        result = uploads_module().create_import(self.p.db, self.p.config, "s1", files, "labelme", "Dirty",
                                                library_name="mine")
        with mock.patch.object(catalog, "queue_scan", mock.Mock(side_effect=OSError("queue went away"))):
            with self.assertRaises(OSError):
                uploads_module().commit_import(self.p.db, self.p.config, result["id"])
        row = self.p.db.one("SELECT * FROM imports WHERE id = ?", result["id"])
        self.assertEqual(row["status"], "checked")
        self.assertIsNotNone(row["library_id"])
        done = uploads_module().commit_import(self.p.db, self.p.config, result["id"])
        self.assertEqual(done["library_id"], row["library_id"])
        library_dir = self.p.config.libraries_dir / str(row["library_id"])
        self.assertEqual(sorted(path.name for path in library_dir.iterdir() if path.is_file()), ["x1.json", "x1.png"])

    def test_long_names_that_collide(self):   # 6
        long = "n" * 150 + ".png"
        sources = []
        for number in range(3):
            path = self.p.folder / f"long_{number}.png"
            from tests.helpers import textured
            textured(400, 300, seed=number).save(path)
            sources.append((path, f"dir{number}/{long}"))
        added = uploads_module().add_backgrounds(self.p.db, self.p.config, "s1", sources)
        job_id = jobs.submit(self.p.db, self.p.config, "s1", {
            "method": "A", "category": "Dirty", "library_ids": [self.p.library_id],
            "upload_ids": [entry["id"] for entry in added], "repeats": 1})
        names = sorted(path.name for path in (self.p.config.jobs_dir / str(job_id) / "inputs").iterdir())
        self.assertEqual(len(set(names)), 3)
        self.assertTrue(all(len(Path(name).stem) <= 100 for name in names))
        self.assertEqual(jobs.get_job(self.p.db, job_id)["status"], "queued")

    def test_download_never_started_leaves_no_running_record(self):   # extra 1
        job_id = self.submit(1)
        self.p.run_worker()
        _, _, settle = exports.download(self.p.db, self.p.config, job_id, "labelme", None)
        self.assertEqual(self.p.db.one("SELECT COUNT(*) FROM exports WHERE status = 'running'")[0], 1)
        settle()   # what the response's finally does when the client left at once
        self.assertEqual(self.p.db.one("SELECT status FROM exports")[0], "interrupted")
        self.assertEqual(storage.clean_jobs(self.p.db, self.p.config, [job_id], wait=True)["marked"], [job_id])

    def test_stale_upload_that_cannot_be_deleted(self):   # extra 2
        added = self.p.upload("s1", [("old.png", (300, 300))])
        with self.p.db.write() as connection:
            connection.execute("UPDATE uploads SET created_at = '2000-01-01T00:00:00'")
        real = Path.unlink

        def unlink(path, missing_ok=False):
            if path.suffix == ".png" and "incoming" not in path.name:
                raise PermissionError("busy")
            return real(path, missing_ok=missing_ok)

        with mock.patch.object(Path, "unlink", unlink):
            result = storage.clean_uploads(self.p.db, self.p.config)
        self.assertEqual((result["backgrounds"], result["freed"], result["left"]), (0, 0, 1))
        self.assertEqual([row["id"] for row in self.p.db.all("SELECT id FROM uploads")], [added[0]["id"]])
        self.assertEqual(storage.clean_uploads(self.p.db, self.p.config)["backgrounds"], 1)

    def test_manifest_has_one_line_per_item(self):   # extra 3
        job_id = self.submit(2)
        self.p.run_worker()
        job_dir = self.p.config.jobs_dir / str(job_id)
        line = (job_dir / "manifest.jsonl").read_text().splitlines()[0]
        with (job_dir / "manifest.jsonl").open("a") as stream:   # appended just before a crash, not committed
            stream.write(line + "\n")
        with self.p.db.write() as connection:
            connection.execute("UPDATE items SET status = 'pending' WHERE job_id = ? AND seq = 0", (job_id,))
            connection.execute("UPDATE jobs SET status = 'queued' WHERE id = ?", (job_id,))
        self.p.run_worker()
        names = [json.loads(text)["id"] for text in (job_dir / "manifest.jsonl").read_text().splitlines()]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(len(names), 2)

    def test_scan_stays_inside_the_read_roots(self):   # extra 5
        from tests.helpers import write_yolo_library, square
        from webapp import catalog
        outside = write_yolo_library(self.p.folder / "outside", {"train/o": ((300, 300), [(0, square(50, 50, 20))])})
        root = write_yolo_library(self.p.folder / "server" / "lib3", {"train/in": ((300, 300), [(0, square(50, 50, 20))])})
        (root / "images" / "train" / "o.png").symlink_to(outside / "images" / "train" / "o.png")
        (root / "labels" / "train" / "o.txt").symlink_to(outside / "labels" / "train" / "o.txt")
        library_id = catalog.register_library(self.p.db, self.p.config, "lib3", root, "yolo", ["train"])
        while catalog.run_next_scan(self.p.db, self.p.config):
            pass
        row = catalog.get_library(self.p.db, library_id)
        self.assertEqual(json.loads(row["counts"]), {"Dirty": 1})
        self.assertIn("不在允许读取的目录内", row["problems"])



class SecondReviewTest(unittest.TestCase):
    """Regression tests for service fault injection (no GPU)."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.p = Platform(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    submit = ServiceRegressionTest.submit

    def batch(self, folder, entries):
        """A checked LabelMe batch: entries {relative stem: (width, height)}."""
        from defectgen import validate
        from tests.helpers import write_labelme, square
        for stem, size in entries.items():
            write_labelme(Path(folder) / Path(stem).parent, Path(stem).name, size,
                          [("Dirty", square(20, 20, 30), "polygon")])
        report = validate.check_upload(folder, "labelme", "Dirty")
        self.assertEqual(len(report.accepted), len(entries))
        return report

    @staticmethod
    def sizes(library_dir):
        return {path.name: (json.loads(path.read_text())["imageWidth"]) for path in Path(library_dir).glob("*.json")}

    def test_retry_keeps_two_files_of_the_same_name_apart(self):   # 1
        from defectgen import validate
        report = self.batch(self.p.folder / "b1", {"sub1/x": (300, 200), "sub2/x": (310, 200)})
        target, ledger = self.p.folder / "lib", self.p.folder / "lib" / ".imports" / "1.jsonl"
        real, calls = validate.shutil.copyfile, []

        def copy(*args):   # interrupted while copying the second image
            calls.append(args)
            if len(calls) == 2:
                raise OSError("cut")
            return real(*args)

        with mock.patch.object(validate.shutil, "copyfile", copy):
            with self.assertRaises(OSError):
                validate.import_accepted(report, target, "Dirty", ledger=ledger)
        added = validate.import_accepted(report, target, "Dirty", ledger=ledger)
        self.assertEqual(sorted(added), ["x.json", "x_2.json"])
        self.assertEqual(self.sizes(target), {"x.json": 300, "x_2.json": 310})

    def test_another_batch_never_takes_a_name_of_an_interrupted_one(self):   # 1
        from defectgen import validate
        mine = self.batch(self.p.folder / "a", {"x": (300, 200)})
        theirs = self.batch(self.p.folder / "b", {"x": (320, 200)})
        target = self.p.folder / "lib"
        with mock.patch.object(validate.shutil, "copyfile", mock.Mock(side_effect=OSError("cut"))):
            with self.assertRaises(OSError):
                validate.import_accepted(mine, target, "Dirty", ledger=target / ".imports" / "1.jsonl")
        self.assertEqual(validate.import_accepted(theirs, target, "Dirty", ledger=target / ".imports" / "2.jsonl"),
                         ["x_2.json"])
        self.assertEqual(validate.import_accepted(mine, target, "Dirty", ledger=target / ".imports" / "1.jsonl"),
                         ["x.json"])
        self.assertEqual(self.sizes(target), {"x.json": 300, "x_2.json": 320})

    def test_new_library_and_its_import_in_one_transaction(self):   # 1
        from webapp import catalog

        def link(connection, library_id):
            raise OSError("cut")

        with self.assertRaises(OSError):
            catalog.register_library(self.p.db, self.p.config, "mine", "", "labelme", check_root=False,
                                     kind="upload", link=link)
        self.assertIsNone(self.p.db.one("SELECT id FROM libraries WHERE name = 'mine'"))

    def test_monitor_leaves_the_task_of_a_new_process_alone(self):   # 2
        job_id = self.submit(1)
        with self.p.db.write() as connection:
            connection.execute("UPDATE service SET status = 'running', pid = 999999, pid_start = 'old',"
                               " exit_status = NULL WHERE id = 1")
        swapped = []

        def pids(row):   # a new process takes the service and a task right after the monitor's read
            if not swapped:
                swapped.append(1)
                with self.p.db.write() as connection:
                    connection.execute("UPDATE service SET pid = 999998, pid_start = 'new' WHERE id = 1")
                    connection.execute("UPDATE jobs SET status = 'running' WHERE id = ?", (job_id,))
            return set()

        with mock.patch.object(service, "service_pids", pids), mock.patch.object(service, "compute_apps", lambda: []):
            self.assertFalse(service.check(self.p.db, self.p.config))
        self.assertEqual(jobs.get_job(self.p.db, job_id)["status"], "running")
        self.assertEqual(tuple(self.p.db.one("SELECT status, pid FROM service WHERE id = 1")), ("running", 999998))

    def test_item_is_not_started_for_a_task_no_longer_running(self):   # 2
        job_id = self.submit(1)
        worker = self.p.worker(999999)
        job = worker.claim()
        with self.p.db.write() as connection:
            service._fail_task(connection, "模型服务异常退出")
        with self.assertRaises(Stop):
            worker.run_job(job)
        self.assertEqual(self.p.db.one("SELECT status FROM items WHERE job_id = ?", job_id)[0], "pending")

    def test_start_asks_nvidia_smi_outside_the_write_transaction(self):   # other 2
        with self.p.db.write() as connection:
            connection.execute("UPDATE service SET status = 'error', pid = 999999 WHERE id = 1")
        other = []

        def apps():   # another request writes while nvidia-smi is slow
            with self.p.db.write() as connection:
                connection.execute("UPDATE service SET message = message WHERE id = 1")
            other.append(1)
            return [(999999, GPU["uuid"], 20000.0)]

        with mock.patch.object(service, "gpus", lambda db, config: [GPU]), \
                mock.patch.object(service, "compute_apps", apps):
            with self.assertRaisesRegex(UserError, "还没释放"):
                service.start(self.p.db, self.p.config, GPU["uuid"])
        self.assertEqual(other, [1])

    def test_stale_upload_put_back_while_new_uploads_arrive(self):   # 3
        old = self.p.upload("s1", [("old.png", (300, 300))])
        with self.p.db.write() as connection:
            connection.execute("UPDATE uploads SET created_at = '2000-01-01T00:00:00'")
        real, new = Path.unlink, []

        def unlink(path, missing_ok=False):
            if path.suffix == ".png" and "incoming" not in path.name and not new:
                new.extend(self.p.upload("s1", [("new.png", (300, 300))]))   # takes no old id
                raise PermissionError("busy")
            return real(path, missing_ok=missing_ok)

        with mock.patch.object(Path, "unlink", unlink):
            result = storage.clean_uploads(self.p.db, self.p.config)
        self.assertEqual(result["left"], 1)
        ids = sorted(row[0] for row in self.p.db.all("SELECT id FROM uploads"))
        self.assertEqual(ids, sorted([old[0]["id"], new[0]["id"]]))

    def test_kept_upload_keeps_its_thumbnail(self):   # 3, third review 2
        added = self.p.upload("s1", [("a.png", (300, 300)), ("b.png", (300, 300))])
        with self.p.db.write() as connection:
            connection.execute("UPDATE uploads SET created_at = '2000-01-01T00:00:00'")
        real = Path.unlink
        first = self.p.db.one("SELECT * FROM uploads WHERE id = ?", added[0]["id"])

        def unlink(path, missing_ok=False):
            if path == Path(first["path"]):
                raise PermissionError("busy")
            return real(path, missing_ok=missing_ok)

        with mock.patch.object(Path, "unlink", unlink):
            result = storage.clean_uploads(self.p.db, self.p.config)
        self.assertEqual((result["backgrounds"], result["left"]), (1, 1))
        self.assertEqual([row[0] for row in self.p.db.all("SELECT id FROM uploads")], [added[0]["id"]])
        self.assertTrue(Path(first["path"]).exists())
        self.assertTrue(__import__("webapp.uploads", fromlist=["x"]).thumb_path(self.p.config, first).exists())

    def test_package_folder_appears_only_when_whole(self):   # 4
        from defectgen import export as package
        job_id = self.submit(1)
        self.p.run_worker()
        real, seen = package.write_entries, []

        def write(entries, folder, exists=False):
            real(entries, folder, exists)
            seen.append(sorted(path.name for path in self.p.config.export_root.iterdir()))

        with mock.patch("defectgen.export.package_name", lambda *args, **kwargs: "pkg"), \
                mock.patch.object(package, "write_entries", write):
            export_id = exports.save(self.p.db, self.p.config, job_id, "yolo",
                                     {"kind": "library", "id": self.p.library_id}, "", wait=True)
        self.assertEqual(seen, [["pkg.partial"]])
        self.assertEqual(sorted(path.name for path in self.p.config.export_root.iterdir()), ["pkg"])
        self.assertEqual(exports.get_export(self.p.db, export_id)["status"], "done")

    def test_restart_after_the_rename_finds_the_package_done(self):   # 4
        from defectgen import export as package
        job_id = self.submit(1)
        self.p.run_worker()
        export_id = exports._record(self.p.db, job_id, "server", "yolo")
        name = package.package_name(job_id, "Dirty", export_id=export_id)
        final, partial = package.reserve_package(self.p.config.export_root, name)
        exports._update(self.p.db, export_id, path=str(partial))
        package.save_package([("a.txt", b"x"), ("b/c.txt", b"y")], None, None, reserved=(final, partial))
        exports.recover(self.p.db)   # the web service stopped before writing 'done'
        row = exports.get_export(self.p.db, export_id)
        self.assertEqual((row["status"], row["path"], row["files"]), ("done", str(final), 2))
        self.assertTrue(final.name.endswith(f"_exp{export_id}"))

    def test_zip_of_a_task_cleaned_first_is_an_error(self):   # 5
        try:
            from fastapi.testclient import TestClient
        except ImportError:
            self.skipTest("FastAPI is not installed")
        from webapp.app import create_app
        job_id = self.submit(1)
        self.p.run_worker()
        client = TestClient(create_app(self.p.config, background=False))
        self.addCleanup(client.close)
        form = {"format": "labelme"}
        response = client.post(f"/api/jobs/{job_id}/export/download", data=form)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.p.db.one("SELECT status FROM exports ORDER BY id DESC")[0], "done")
        with self.p.db.write() as connection:   # a clean-up marks it just after the page's checks
            connection.execute("UPDATE jobs SET cleaned_at = ? WHERE id = ?", (now(), job_id))
        response = client.post(f"/api/jobs/{job_id}/export/download", data=form)
        self.assertEqual(response.status_code, 400)
        self.assertIn("已经清理", response.text)

    def test_clean_up_rebuilds_the_manifest_first(self):   # other 1
        job_id = self.submit(2)
        self.p.run_worker()
        path = self.p.config.jobs_dir / str(job_id) / "manifest.jsonl"
        path.write_text(path.read_text().splitlines()[0] + "\n")   # a crash after a commit, before its line
        storage.clean_jobs(self.p.db, self.p.config, [job_id], wait=True)
        self.assertEqual(len(path.read_text().splitlines()), 2)

    def test_files_outside_the_read_roots_are_never_read(self):   # other 3
        from defectgen import annotations as ann
        from tests.helpers import write_labelme, write_yolo_library, square, textured
        from webapp import catalog
        outside = self.p.folder / "outside"
        outside.mkdir()
        textured(300, 200).save(outside / "a.png")
        (outside / "classes.txt").write_text("Dirty\n")
        root = self.p.folder / "server" / "lm"
        write_labelme(root, "a", (300, 200), [("Dirty", square(20, 20, 30), "polygon")])
        (root / "a.png").unlink()
        (root / "a.png").symlink_to(outside / "a.png")
        real, read = ann.read_image, []
        with mock.patch.object(ann, "read_image", lambda path: read.append(Path(path)) or real(path)):
            library_id = catalog.register_library(self.p.db, self.p.config, "lm", root, "labelme")
            while catalog.run_next_scan(self.p.db, self.p.config):
                pass
        self.assertNotIn(root / "a.png", read)
        self.assertIn("不在允许读取的目录内", catalog.get_library(self.p.db, library_id)["problems"])
        yolo = write_yolo_library(self.p.folder / "server" / "y", {"train/t": ((300, 300), [(0, square(50, 50, 20))])})
        (yolo / "classes.txt").unlink(missing_ok=True)
        (yolo / "classes.txt").symlink_to(outside / "classes.txt")
        library_id = catalog.register_library(self.p.db, self.p.config, "y", yolo, "yolo", ["train"])
        while catalog.run_next_scan(self.p.db, self.p.config):
            pass
        self.assertIn("不在允许读取的目录内", catalog.get_library(self.p.db, library_id)["error"] or "")



class ThirdReviewTest(unittest.TestCase):
    """Regression tests for concurrency and clean-up fault injection (no GPU)."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.p = Platform(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    submit = ServiceRegressionTest.submit

    def scan_all(self):
        from webapp import catalog
        while catalog.run_next_scan(self.p.db, self.p.config):
            pass

    def test_discarded_import_takes_back_what_it_copied(self):   # 1
        from tests.helpers import write_labelme, square
        from webapp import catalog
        folder = self.p.folder / "batch"
        write_labelme(folder, "x1", (300, 200), [("Dirty", square(20, 20, 30), "polygon")])
        files = [(folder / name, name) for name in ("x1.png", "x1.json")]
        result = uploads_module().create_import(self.p.db, self.p.config, "s1", files, "labelme", "Dirty",
                                                library_name="mine")
        with mock.patch.object(catalog, "queue_scan", mock.Mock(side_effect=OSError("queue went away"))):
            with self.assertRaises(OSError):
                uploads_module().commit_import(self.p.db, self.p.config, result["id"])
        library_id = self.p.db.one("SELECT library_id FROM imports WHERE id = ?", result["id"])[0]
        library_dir = self.p.config.libraries_dir / str(library_id)
        self.assertTrue((library_dir / "x1.png").exists())   # copied before the failure
        catalog.queue_scan(self.p.db, library_id)   # a rescan finds it meanwhile
        self.scan_all()
        self.assertEqual(json.loads(catalog.get_library(self.p.db, library_id)["counts"]), {"Dirty": 1})
        uploads_module().discard_import(self.p.db, self.p.config, result["id"])
        self.scan_all()
        self.assertEqual(sorted(path.name for path in library_dir.iterdir() if path.is_file()), [])
        self.assertEqual(json.loads(catalog.get_library(self.p.db, library_id)["counts"]), {})

    def test_upload_clean_up_cut_short_by_an_exit(self):   # 2
        added = self.p.upload("s1", [("old.png", (300, 300))])
        with self.p.db.write() as connection:
            connection.execute("UPDATE uploads SET created_at = '2000-01-01T00:00:00'")
        config = self.p.config
        script = (
            "import os, sys; from pathlib import Path; sys.path.insert(0, sys.argv[1])\n"
            "from webapp.config import Config; from webapp.db import Database; from webapp import storage\n"
            "config = Config(data_root=Path(sys.argv[2]), db_path=Path(sys.argv[3]))\n"
            "Path.unlink = lambda *args, **kwargs: os._exit(9)   # the process dies before deleting anything\n"
            "storage.clean_uploads(Database(config.db_path), config)\n")
        code = subprocess.run([sys.executable, "-c", script, str(Path(__file__).resolve().parents[1]),
                               str(config.data_root), str(config.db_path)]).returncode
        self.assertEqual(code, 9)
        self.assertIsNone(self.p.db.one("SELECT id FROM uploads"))
        storage.recover(self.p.db)   # the web service starts again
        self.assertEqual([row[0] for row in self.p.db.all("SELECT id FROM uploads")], [added[0]["id"]])
        self.assertEqual(self.p.db.one("SELECT status FROM cleanups")[0], "interrupted")

    def test_last_manifest_is_written_before_the_task_ends(self):   # 3
        job_id = self.submit(1)
        seen, real = [], storage.rebuild_manifest

        def rebuild(db, config, number):
            seen.append(db.one("SELECT status FROM jobs WHERE id = ?", number)[0])
            return real(db, config, number)

        with mock.patch.object(storage, "rebuild_manifest", rebuild):
            self.p.run_worker()
        self.assertEqual(set(seen), {"running"})
        self.assertEqual(jobs.get_job(self.p.db, job_id)["status"], "done")

    def test_manual_worker_fails_the_task_left_running(self):   # 4
        job_id = self.submit(1)
        with self.p.db.write() as connection:
            connection.execute("UPDATE service SET status = 'running', pid = 999999, exit_status = NULL WHERE id = 1")
            connection.execute("UPDATE jobs SET status = 'running' WHERE id = ?", (job_id,))
        worker = worker_module.Worker(self.p.db, self.p.config, fake=True)
        worker.begin()
        worker.beating.clear()
        self.assertEqual(jobs.get_job(self.p.db, job_id)["status"], "failed")
        self.assertEqual(self.p.db.one("SELECT pid FROM service WHERE id = 1")[0], worker.pid)

    def test_export_holds_off_a_clean_up_while_it_reads(self):   # 5
        job_id = self.submit(1)
        self.p.run_worker()
        real, cleaned = exports._entries, []

        def entries(*args):
            cleaned.append(storage.clean_jobs(self.p.db, self.p.config, [job_id], wait=True)["marked"])
            return real(*args)

        with mock.patch.object(exports, "_entries", entries):
            _, stream, settle = exports.download(self.p.db, self.p.config, job_id, "labelme", None)
        self.assertEqual(cleaned, [[]])   # the record came first
        b"".join(stream)
        settle()
        self.assertEqual(self.p.db.one("SELECT status FROM exports")[0], "done")

    def test_bad_choice_leaves_no_record(self):   # 5
        job_id = self.submit(1)
        self.p.run_worker()
        with self.assertRaises(UserError):
            exports.download(self.p.db, self.p.config, job_id, "yolo", {"kind": "preset", "id": 12345})
        self.assertIsNone(self.p.db.one("SELECT id FROM exports"))

    def test_restart_never_takes_another_export_s_package(self):   # 6; fourth review 1
        from defectgen import export as package
        job_id = self.submit(1)
        self.p.run_worker()
        choice = {"kind": "library", "id": self.p.library_id}
        first = exports._record(self.p.db, job_id, "server", "labelme")
        name = package.package_name(job_id, "Dirty", export_id=first)
        final, partial = package.reserve_package(self.p.config.export_root, name)
        exports._update(self.p.db, first, path=str(partial))
        partial.rmdir()   # its write failed and cleaned up; the web service stopped before the record
        second = exports.save(self.p.db, self.p.config, job_id, "yolo", choice, "", wait=True)
        exports.recover(self.p.db)
        self.assertEqual(exports.get_export(self.p.db, first)["status"], "interrupted")
        row = exports.get_export(self.p.db, second)
        self.assertEqual(row["status"], "done")
        self.assertNotEqual(Path(row["path"]).name, final.name)   # never the same name, whatever the inode
        self.assertTrue((Path(row["path"]) / "classes.txt").exists())

    def test_class_table_outside_the_read_roots_is_not_read(self):   # other
        from webapp import catalog
        outside = self.p.folder / "outside.txt"
        outside.write_text("Dirty\nLine\n")
        (self.p.library_root / "classes.txt").unlink()
        (self.p.library_root / "classes.txt").symlink_to(outside)
        self.assertIsNone(catalog.library_class_names(self.p.db, self.p.config, self.p.library_id))

    def test_cancel_during_a_last_item_that_fails(self):   # other, F-JOB-7
        job_id = self.submit(1)
        worker = self.p.worker(999999)

        def render_item(*args, **kwargs):
            jobs.cancel(self.p.db, job_id, "s1", False)
            return {"status": "failed", "reason": "画不出缺陷", "id": "x"}

        with mock.patch.object(worker_module.runner, "render_item", render_item):
            worker.run_job(worker.claim())
        self.assertEqual(jobs.get_job(self.p.db, job_id)["status"], "cancelled")



class FourthReviewTest(unittest.TestCase):
    """Regression tests for export and import recovery fault injection (no GPU)."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.p = Platform(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    submit = ServiceRegressionTest.submit
    scan_all = ThirdReviewTest.scan_all

    def failed_import(self):
        """A batch copied into a new library whose commit failed afterwards; returns (import id,
        library id, library folder)."""
        from tests.helpers import write_labelme, square
        from webapp import catalog
        folder = self.p.folder / "batch"
        write_labelme(folder, "x1", (300, 200), [("Dirty", square(20, 20, 30), "polygon")])
        files = [(folder / name, name) for name in ("x1.png", "x1.json")]
        result = uploads_module().create_import(self.p.db, self.p.config, "s1", files, "labelme", "Dirty",
                                                library_name="mine")
        with mock.patch.object(catalog, "queue_scan", mock.Mock(side_effect=OSError("queue went away"))):
            with self.assertRaises(OSError):
                uploads_module().commit_import(self.p.db, self.p.config, result["id"])
        library_id = self.p.db.one("SELECT library_id FROM imports WHERE id = ?", result["id"])[0]
        return result["id"], library_id, self.p.config.libraries_dir / str(library_id)

    def test_recover_leaves_a_partial_it_never_took(self):   # 2
        job_id = self.submit(1)
        self.p.run_worker()
        export_id = exports._record(self.p.db, job_id, "server", "yolo")
        from defectgen import export as package
        mine = package.partial_path(self.p.config.export_root / package.package_name(job_id, "Dirty",
                                                                                      export_id=export_id))
        exports._update(self.p.db, export_id, path=str(mine))   # stopped before its mkdir
        other = self.p.config.export_root / f"{package.package_name(job_id, 'Dirty')}.partial"
        other.mkdir()   # another writer's folder, same task and second
        exports.recover(self.p.db)
        self.assertTrue(other.is_dir())
        self.assertEqual(exports.get_export(self.p.db, export_id)["status"], "interrupted")

    def test_discard_during_a_running_rescan(self):   # 3
        from defectgen import library
        from webapp import catalog
        import_id, library_id, library_dir = self.failed_import()
        catalog.queue_scan(self.p.db, library_id)
        real = library.scan

        def scan(*args, **kwargs):   # the batch is discarded after the scan read the files
            report = real(*args, **kwargs)
            if kwargs.get("only") is None:
                uploads_module().discard_import(self.p.db, self.p.config, import_id)
            return report

        with mock.patch.object(library, "scan", scan):
            self.assertTrue(catalog.run_next_scan(self.p.db, self.p.config))
        self.assertEqual(json.loads(catalog.get_library(self.p.db, library_id)["counts"]), {})   # not published
        self.assertEqual(self.p.db.one("SELECT COUNT(*) FROM scans WHERE library_id = ? AND status = 'queued'",
                                       library_id)[0], 1)   # one that starts after the removal
        self.scan_all()
        self.assertEqual(json.loads(catalog.get_library(self.p.db, library_id)["counts"]), {})
        self.assertEqual([path.name for path in library_dir.iterdir() if path.is_file()], [])

    def test_discard_cut_short_is_finished_at_start_up(self):   # 4
        from webapp import catalog
        import_id, library_id, library_dir = self.failed_import()
        row = self.p.db.one("SELECT * FROM imports WHERE id = ?", import_id)
        with self.p.db.write() as connection:   # the clean-up of stale uploads stopped after the folder went
            connection.execute("UPDATE imports SET status = 'discarded' WHERE id = ?", (import_id,))
            connection.execute("INSERT INTO cleanups (kind, created_at, status, pending) VALUES"
                               " ('uploads', ?, 'running', ?)", (now(), json.dumps({"backgrounds": [],
                                                                                  "imports": [import_id]})))
        __import__("shutil").rmtree(row["folder"])
        self.assertTrue((library_dir / "x1.png").exists())
        storage.recover(self.p.db)
        uploads_module().recover(self.p.db, self.p.config)
        self.assertEqual(self.p.db.one("SELECT status FROM imports WHERE id = ?", import_id)[0], "discarded")
        self.assertEqual([path.name for path in library_dir.iterdir() if path.is_file()], [])
        self.scan_all()
        self.assertEqual(json.loads(catalog.get_library(self.p.db, library_id)["counts"]), {})

    def test_zip_settles_after_a_failed_write(self):   # 5
        try:
            from fastapi.testclient import TestClient
        except ImportError:
            self.skipTest("FastAPI is not installed")
        from webapp.app import create_app
        job_id = self.submit(1)
        self.p.run_worker()
        client = TestClient(create_app(self.p.config, background=False))
        self.addCleanup(client.close)
        real, calls = exports._finish, []

        def finish(*args, **kwargs):   # the first write of the record fails (a locked database)
            calls.append(1)
            if len(calls) == 1:
                raise OSError("database is locked")
            return real(*args, **kwargs)

        with mock.patch.object(exports, "_finish", finish), mock.patch.object(exports, "SETTLE_RETRY_S", (0.05,)):
            response = client.post(f"/api/jobs/{job_id}/export/download", data={"format": "labelme"})
            self.assertEqual(response.status_code, 200)
            wait_for(lambda: self.p.db.one("SELECT status FROM exports")[0] == "done", timeout=10, step=0.05)
        self.assertEqual(len(calls), 2)
        self.assertEqual(storage.clean_jobs(self.p.db, self.p.config, [job_id], wait=True)["marked"], [job_id])


def uploads_module():
    from webapp import uploads
    return uploads
