"""The model service process (PRD 9.1, 6.1, 6.2, 6.4, F-JOB-4, F-JOB-11..13).

    python -m webapp.worker --fake          # no model, no GPU
    python -m webapp.worker                 # FLUX Fill on cuda:0, i.e. the GPU in CUDA_VISIBLE_DEVICES

The admin page starts it (webapp.service.start) with CUDA_VISIBLE_DEVICES set to the chosen
GPU's UUID; starting it by hand works too.

Loop: claim the task at the head of the queue, compute its plan if it has none yet (one
transaction writes all items), render the items without a result one by one, and commit each
one in a short transaction after its files are in place. A heartbeat thread starts first.
"""

import argparse
import os
from pathlib import Path
import signal
import sys
import threading
import time

from defectgen import library, runner, tasks
from defectgen.manifest import append_manifest

from . import config as config_module, storage
from .catalog import folder_bytes
from .db import Database, dumps, loads, now

HEARTBEAT_S = 5
IDLE_S = 2


class Stop(Exception):
    """Leave the loop: a stop request or running out of GPU memory."""


class Worker:
    def __init__(self, db, config, fake=False, item_seconds=0.0, generator=None, render=None):
        self.db, self.config, self.fake = db, config, fake
        self.item_seconds = item_seconds
        self.generator = generator
        self.render = render
        self.pid = os.getpid()
        self.beating = threading.Event()
        self.idle_since = None

    # ------------------------------------------------------------ service row

    def _service(self, **values):
        with self.db.write() as connection:
            connection.execute(f"UPDATE service SET {', '.join(f'{key} = ?' for key in values)} WHERE id = 1",
                               tuple(values.values()))

    def begin(self):
        """Take the service row; refuse when another live service holds it (6.1). Started from
        the admin page the row is already 'starting' with this PID (or none yet): keep its GPU,
        start time and a stop request made meanwhile."""
        from .service import _fail_task, own_identity, service_pids

        start, cmdline = own_identity()
        with self.db.write() as connection:
            row = connection.execute("SELECT * FROM service WHERE id = 1").fetchone()
            if row["pid"] and row["pid"] != self.pid and service_pids(row):
                raise SystemExit(f"已经有模型服务在运行（PID {row['pid']}）")
            # No other service process is alive, so a task still marked running was left by one
            # that exited before the monitor saw it (a manual restart, say): it fails here, in
            # the transaction that takes the row, and its submitter can continue it (6.2).
            _fail_task(connection, "模型服务异常退出")
            launched = row["status"] == "starting" and row["pid"] in (None, self.pid) and row["own_session"]
            if launched:
                connection.execute(
                    "UPDATE service SET pid = ?, pid_start = ?, cmdline = ?, fake = ?, heartbeat_at = ?, step = ?,"
                    " step_started_at = ? WHERE id = 1", (self.pid, start, cmdline, int(self.fake), now(),
                                                          "加载模型（通常需要 1～2 分钟）", now()))
            else:
                connection.execute(
                    "UPDATE service SET status = 'starting', pid = ?, pid_start = ?, cmdline = ?, own_session = ?,"
                    " gpu_uuid = ?, gpu_label = ?, exit_status = NULL, forced_at = NULL, fake = ?, started_at = ?,"
                    " heartbeat_at = ?, job_id = NULL, step = ?, step_started_at = ?, stop_request = NULL,"
                    " message = NULL WHERE id = 1",
                    (self.pid, start, cmdline, int(os.getsid(0) == self.pid), os.environ.get("CUDA_VISIBLE_DEVICES"),
                     "命令行启动", int(self.fake), now(), now(), "加载模型（通常需要 1～2 分钟）", now()))
        self.beating.set()
        threading.Thread(target=self._heartbeat, name="heartbeat", daemon=True).start()

    def _heartbeat(self):
        while self.beating.is_set():
            try:
                with self.db.write() as connection:
                    connection.execute("UPDATE service SET heartbeat_at = ? WHERE id = 1 AND pid = ?",
                                       (now(), self.pid))
            except Exception as error:   # A locked database must not end the heartbeat thread.
                print(f"心跳写入失败：{error}", file=sys.stderr, flush=True)
            time.sleep(HEARTBEAT_S)

    def end(self, message=None, status="stopped"):
        """Report how the process leaves. The web service's monitor sets the final status once
        the process is gone and off the GPU (F-ADM-7); a forced stop reported first wins."""
        self.beating.clear()
        with self.db.write() as connection:
            if status == "error":   # The task in hand fails; the person decides to continue (6.2).
                connection.execute("UPDATE items SET status = 'pending' WHERE status = 'running' AND job_id IN"
                                   " (SELECT job_id FROM service WHERE id = 1 AND pid = ?)", (self.pid,))
                connection.execute("UPDATE jobs SET status = 'failed', error = ?, finished_at = ? WHERE status ="
                                   " 'running' AND id IN (SELECT job_id FROM service WHERE id = 1 AND pid = ?)",
                                   (message, now(), self.pid))
            connection.execute(
                "UPDATE service SET status = CASE WHEN status = 'error' THEN 'error' ELSE 'stopping' END,"
                " message = CASE WHEN exit_status IS NULL AND status != 'error' THEN ? ELSE message END,"
                " exit_status = COALESCE(exit_status, ?), job_id = NULL, step = '正在退出', step_started_at = ?,"
                " stop_request = NULL WHERE id = 1 AND pid = ?", (message, status, now(), self.pid))

    # ------------------------------------------------------------ queue (6.4 rule 1)

    def claim(self):
        """Return the claimed job row, None when the queue is empty; raise Stop on a stop request."""
        with self.db.write() as connection:
            service = connection.execute("SELECT * FROM service WHERE id = 1").fetchone()
            self._check_still_ours(service)
            if service["stop_request"]:
                raise Stop("stop request")
            row = connection.execute("SELECT * FROM jobs WHERE status = 'queued' ORDER BY queue_order, id"
                                     " LIMIT 1").fetchone()
            if row is None:
                return None
            connection.execute("UPDATE jobs SET status = 'running', started_at = COALESCE(started_at, ?),"
                               " cancel_requested = 0 WHERE id = ? AND status = 'queued'", (now(), row["id"]))
            connection.execute("UPDATE items SET status = 'pending' WHERE job_id = ? AND status = 'running'",
                               (row["id"],))
            connection.execute("UPDATE service SET job_id = ? WHERE id = 1", (row["id"],))
        return self.db.one("SELECT * FROM jobs WHERE id = ?", row["id"])

    def _check_still_ours(self, service):
        """The monitor may have given up on this process (no heartbeat for too long, or a forced
        stop): its task has failed already, so stop instead of carrying on with it."""
        if service["pid"] != self.pid or service["status"] == "error" or service["forced_at"]:
            raise Stop("service taken away")

    def _idle(self):
        minutes = self.config.idle_stop_minutes
        self.idle_since = self.idle_since or time.monotonic()
        if minutes and time.monotonic() - self.idle_since > minutes * 60:   # F-ADM-10
            raise Stop(f"空闲超过 {minutes} 分钟，自动停止")

    def run(self):
        with self.db.write() as connection:
            connection.execute("UPDATE service SET status = 'running', step = NULL, step_started_at = NULL"
                               " WHERE id = 1 AND pid = ? AND status = 'starting'", (self.pid,))
        try:
            while True:
                job = self.claim()
                if job is None:
                    self._idle()
                    time.sleep(IDLE_S)
                    continue
                self.idle_since = None
                self.run_job(job)
                if self.db.one("SELECT stop_request FROM service WHERE id = 1")[0] == "after_job":
                    raise Stop("after_job")
        except Stop as stop:
            message = str(stop) if str(stop).startswith("显存不足") else None
            self.end(message or (str(stop) if str(stop).startswith("空闲") else None), "error" if message else "stopped")
            return message

    # ------------------------------------------------------------ one task

    def _plan(self, job):
        job_dir = self.config.jobs_dir / str(job["id"])
        self._service(step="计算生成计划", step_started_at=now())
        plan = tasks.make_plan(loads(job["config"]), job_dir)
        items = plan.pop("items")
        with self.db.write() as connection:   # All items in one transaction (F-JOB-12).
            connection.execute("DELETE FROM items WHERE job_id = ?", (job["id"],))
            connection.executemany(
                "INSERT INTO items (job_id, seq, name, plan, status) VALUES (?, ?, ?, ?, 'pending')",
                [(job["id"], seq, item["name"], dumps(item)) for seq, item in enumerate(items)])
            connection.execute("UPDATE jobs SET plan = ?, total = ?, crop_bytes = ? WHERE id = ?",
                               (dumps(plan), len(items), folder_bytes(job_dir / "plan_crops"), job["id"]))
        return plan

    # A task belongs to this process while the task is running and the service row is still
    # this process's, not given up by the monitor or a forced stop. Every write that ends an item
    # or a task checks it in the same transaction: a process the monitor gave up on must not turn
    # a failed task back into a finished one.
    OWNED = ("(SELECT status FROM jobs WHERE id = :job) = 'running' AND EXISTS (SELECT 1 FROM service WHERE id = 1"
             " AND pid = :pid AND status != 'error' AND forced_at IS NULL)")

    def _finish_job(self, job_id, status, error=None, cancellable=None):
        """End the task. F-JOB-7: when every item was handled (done, or all failed), a cancel
        accepted meanwhile wins. Returns False when the task was no longer this process's."""
        cancellable = status == "done" if cancellable is None else cancellable
        # The last manifest is written while the task is still running: once it has ended, a
        # clean-up may empty the folder (6.4 rule 4).
        self._write_manifest(job_id)
        with self.db.write() as connection:
            changed = connection.execute(
                "UPDATE jobs SET status = CASE WHEN :cancellable AND cancel_requested THEN 'cancelled'"
                " ELSE :status END, error = CASE WHEN :cancellable AND cancel_requested THEN NULL ELSE :error END,"
                " finished_at = :now, cancel_requested = 0"
                f" WHERE id = :job AND {self.OWNED}",
                {"status": status, "error": error, "now": now(), "job": job_id, "pid": self.pid,
                 "cancellable": int(cancellable)}).rowcount
            if changed:
                connection.execute("UPDATE service SET job_id = NULL, step = NULL, step_started_at = NULL"
                                   " WHERE id = 1 AND pid = ?", (self.pid,))
        return bool(changed)

    def _write_manifest(self, job_id):
        """The task folder keeps manifest.jsonl through the clean-up (F-DATA-3). The database
        holds the record; a manifest that cannot be written (a clean-up of a task taken away from
        this process, say) must not end the model service, and the clean-up writes its own."""
        try:
            storage.rebuild_manifest(self.db, self.config, job_id)
        except OSError as error:
            print(f"任务 {job_id} 的来源清单没写成：{error}", file=sys.stderr, flush=True)

    def run_job(self, job):
        job_dir = self.config.jobs_dir / str(job["id"])
        try:
            plan = loads(job["plan"]) or self._plan(job)
        except (ValueError, OSError) as error:   # A library cache or a background that is gone, for example.
            self._finish_job(job["id"], "failed", f"计算生成计划失败：{error}")
            return
        for leftover in (job_dir / "outputs").rglob("*.tmp"):   # a process killed while writing (6.4 rule 2)
            leftover.unlink(missing_ok=True)
        self._write_manifest(job["id"])   # drop a line appended just before a crash, before the commit
        config = loads(job["config"])
        sources = {entry["file"]: entry for entry in config["inputs"]}
        try:
            embeds = {} if self.generator is None else runner.encode_plan(
                self.generator, plan | {"items": [loads(row["plan"]) for row in self.db.all(
                    "SELECT plan FROM items WHERE job_id = ? ORDER BY seq", job["id"])]})
        except runner.OutOfMemory as error:
            self._out_of_memory(job, error)
        load_patch = runner._patch_loader(job_dir)
        rows = self.db.all("SELECT seq, plan FROM items WHERE job_id = ? AND status IN ('pending', 'running')"
                           " ORDER BY seq", job["id"])
        for row in rows:
            item = loads(row["plan"])
            # Checks and the start of the item in one transaction: a process that lost the
            # service after a separate read must not mark an item of a failed task running.
            started = requeued = False
            with self.db.write() as connection:
                state = connection.execute("SELECT jobs.cancel_requested, service.* FROM jobs, service"
                                           " WHERE jobs.id = ? AND service.id = 1", (job["id"],)).fetchone()
                self._check_still_ours(state)   # raises before anything is written
                if state["stop_request"] == "after_item" and not state["cancel_requested"]:
                    # Back to the head of the queue (F-ADM-6).
                    first = connection.execute("SELECT COALESCE(MIN(queue_order), 1) - 1 FROM jobs").fetchone()[0]
                    connection.execute("UPDATE jobs SET status = 'queued', queue_order = ? WHERE id = ? AND"
                                       " status = 'running'", (first, job["id"]))
                    connection.execute("UPDATE service SET job_id = NULL WHERE id = 1 AND pid = ?", (self.pid,))
                    requeued = True
                elif not state["cancel_requested"]:
                    started = connection.execute(
                        "UPDATE items SET status = 'running' WHERE job_id = :job AND seq = :seq AND"
                        f" status IN ('pending', 'running') AND {self.OWNED}",
                        {"job": job["id"], "seq": row["seq"], "pid": self.pid}).rowcount
                if started:
                    connection.execute("UPDATE service SET step = ?, step_started_at = ? WHERE id = 1 AND pid = ?",
                                       (f"生成 {item['name']}", now(), self.pid))
            if requeued:
                raise Stop("after_item")
            if state["cancel_requested"]:
                self._finish_job(job["id"], "cancelled")
                return
            if not started:   # the task is no longer running here
                raise Stop("service taken away")
            try:
                record = runner.render_item(job_dir, self.generator, embeds, plan, item, sources, load_patch,
                                            render=self.render)
            except runner.OutOfMemory as error:
                self._out_of_memory(job, error, row["seq"])
            self._commit(job, row["seq"], record)
            if self.item_seconds:
                time.sleep(self.item_seconds)
        counts = dict(self.db.all("SELECT status, COUNT(*) FROM items WHERE job_id = ? GROUP BY status", job["id"]))
        if counts.get("ok", 0) == 0 and counts.get("failed", 0):
            self._finish_job(job["id"], "failed", "所有结果项都失败了", cancellable=True)
        else:
            self._finish_job(job["id"], "done")

    def _out_of_memory(self, job, error, seq=None):
        """F-JOB-13: the item goes back to pending, the task fails, the process exits (code 3)."""
        if seq is not None:
            with self.db.write() as connection:
                connection.execute("UPDATE items SET status = 'pending' WHERE job_id = :job AND seq = :seq AND"
                                   f" status = 'running' AND {self.OWNED}", {"job": job["id"], "seq": seq,
                                                                            "pid": self.pid})
        self._finish_job(job["id"], "failed", "显存不足，可能被其他进程挤占")
        raise Stop(f"显存不足，可能被其他进程挤占：{error}") from error

    def _commit(self, job, seq, record):
        """6.4 rule 2: the files are in place (written and renamed by render_item); one short
        transaction marks the item. PRD 7.4: committed first, then recorded in the task folder; a
        crash in between loses at most this line, which _write_manifest restores from the
        database. Both under the manifest lock, so a rewrite after a review falls before the
        commit or after the line, never in between."""
        ok = record["status"] == "ok"
        job_dir = self.config.jobs_dir / str(job["id"])
        size = sum((job_dir / record[key]).stat().st_size for key in ("image", "label", "preview") if ok)
        review = ("keep" if job["method"] == "A" else "unreviewed") if ok else "unreviewed"
        with storage.manifest_lock(self.config):
            with self.db.write() as connection:
                changed = connection.execute(
                    "UPDATE items SET status = :status, reason = :reason, record = :record, review = :review,"
                    " flagged = :flagged, seconds = :seconds, bytes = :bytes, finished_at = :now"
                    f" WHERE job_id = :job AND seq = :seq AND status = 'running' AND {self.OWNED}",
                    {"status": "ok" if ok else "failed", "reason": record.get("reason"), "record": dumps(record),
                     "review": review, "flagged": int(bool(record.get("flagged"))), "seconds": record.get("seconds"),
                     "bytes": size, "now": now(), "job": job["id"], "seq": seq, "pid": self.pid}).rowcount
            if not changed:   # the monitor or a forced stop took the task away meanwhile
                raise Stop("service taken away")
            append_manifest(job_dir, record)


MISSING_MODEL = 4


def _missing_model(model_dir):
    """F-ADM-4: name what is missing before spending a minute on loading."""
    model_dir = Path(model_dir)
    for part in ("model_index.json", "transformer", "vae", "text_encoder", "text_encoder_2", "tokenizer",
                 "tokenizer_2", "scheduler"):
        if not (model_dir / part).exists():
            return model_dir / part
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m webapp.worker", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", help="配置文件（JSON），默认读环境变量 DEFECTGEN_CONFIG")
    parser.add_argument("--fake", action="store_true", help="不加载模型，用假渲染走通流程")
    parser.add_argument("--item-seconds", type=float, default=0.5, help="假模型服务每张多等几秒，方便看进度")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--strategy", choices=("cpu", "gpu"), default="cpu", help="显存方案，M1 定为 cpu（9.3）")
    args = parser.parse_args(argv)
    config = config_module.load(args.config)
    config.ensure_dirs()   # Either service may start first.
    library.LOCK_DIR = config.lock_dir
    db = Database(config.db_path)
    db.init()
    worker = Worker(db, config, fake=args.fake, item_seconds=args.item_seconds if args.fake else 0.0)
    worker.begin()   # Heartbeat first, then the model (F-ADM-8).
    print(f"{now()} 模型服务 PID {worker.pid}，CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}",
          flush=True)

    def terminate(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, terminate)
    try:
        if args.fake:
            from . import fake
            worker.render = fake.render
        else:
            from defectgen import pipeline
            model_dir = config.model_dir or pipeline.DEFAULT_MODEL
            missing = _missing_model(model_dir)
            if missing:
                worker.end(f"启动失败：模型文件缺失（{missing}）", "error")
                print(f"模型文件缺失：{missing}", file=sys.stderr, flush=True)
                raise SystemExit(MISSING_MODEL)
            try:
                worker.generator = pipeline.load_pipeline(args.device, args.strategy, model_dir=str(model_dir))
            except Exception as error:
                if not runner.is_out_of_memory(error):
                    raise
                worker.end(f"启动失败：显存不足，可能被其他进程挤占（{error}）", "error")
                print(f"加载模型时显存不足：{error}", file=sys.stderr, flush=True)
                raise SystemExit(3)
            import torch
            print(f"{now()} 模型已加载，用时 {worker.generator.timings['load_s']:.0f} 秒，"
                  f"显卡 {torch.cuda.get_device_name(worker.generator.device)}", flush=True)
        message = worker.run()
    except SystemExit:
        worker.end("模型服务异常退出", "error")
        raise
    except BaseException as error:
        worker.end(f"模型服务异常退出：{type(error).__name__}: {error}", "error")
        raise
    if message:
        print(message, file=sys.stderr)
        raise SystemExit(3)


if __name__ == "__main__":
    main()
