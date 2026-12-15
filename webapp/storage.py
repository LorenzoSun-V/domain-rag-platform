"""Disk usage and clean-up (PRD 5.10, F-DATA-2..4, 6.4 rule 4). No torch.

The platform never deletes on its own (Q7). Sizes come from the database, recorded when the
files were written (task inputs at submit, plan crops at planning, each result at commit,
libraries after each scan, imports when checked): walking NFS on every page view is too slow.
Exported packages under the export root are never touched.
"""

from contextlib import contextmanager
from datetime import datetime, timedelta
import os
from pathlib import Path
import shutil
import threading

from defectgen.manifest import write_manifest

from . import jobs, uploads
from .catalog import UserError
from .db import dumps, loads, now

ENDED = ("done", "failed", "cancelled")
GB = 1024 ** 3
KEEP = "manifest.jsonl"     # F-DATA-3: the task folder keeps its record of sources

JOB_BYTES = "(jobs.input_bytes + jobs.crop_bytes + COALESCE((SELECT SUM(bytes) FROM items WHERE items.job_id = jobs.id), 0))"


def _disk(path):
    path = Path(path)
    while not path.exists() and path != path.parent:
        path = path.parent
    stat = os.statvfs(path)
    return stat.f_bavail * stat.f_frsize, stat.f_blocks * stat.f_frsize


def usage(db, config):
    """F-DATA-2: the platform's data by kind, free space on the three disks, past clean-ups."""
    months = [dict(row) for row in db.all(
        f"SELECT substr(created_at, 1, 7) AS month, COUNT(*) AS jobs, SUM({JOB_BYTES}) AS bytes,"
        " SUM(cleaned_at IS NOT NULL) AS cleaned FROM jobs WHERE status != 'preparing'"
        " GROUP BY month ORDER BY month DESC")]
    libraries = db.one("SELECT COALESCE(SUM(CASE WHEN kind = 'upload' THEN bytes END), 0) AS uploaded,"
                       " COALESCE(SUM(cache_bytes), 0) AS cache FROM libraries")
    pending = pending_uploads(db, older_than_hours=0)
    disks = []
    for name, path in (("平台数据目录", config.data_root), ("导出根目录", config.export_root),
                       ("数据库所在的本机盘", config.db_path.parent)):
        if path is None:
            continue
        try:
            free, total = _disk(path)
        except OSError as error:
            disks.append({"name": name, "path": str(path), "error": str(error)})
            continue
        disks.append({"name": name, "path": str(path), "free": free, "total": total,
                      "low": free < config.disk_warn_gb * GB})
    jobs_total = sum(month["bytes"] or 0 for month in months)
    return {
        "total": jobs_total + libraries["uploaded"] + libraries["cache"] + pending["bytes"],
        "jobs": {"bytes": jobs_total, "months": months},
        "libraries": libraries["uploaded"], "library_cache": libraries["cache"],
        "pending": {"bytes": pending["bytes"], "count": len(pending["backgrounds"]) + len(pending["imports"])},
        "disks": disks, "warn_gb": config.disk_warn_gb,
        "cleanups": [cleanup_dict(row) for row in db.all("SELECT * FROM cleanups ORDER BY id DESC LIMIT 20")],
    }


def cleanup_dict(row):
    data = dict(row)
    data["jobs"], data["leftovers"] = loads(row["jobs"], []), loads(row["leftovers"], [])
    return data


# ---------------------------------------------------------------- task data (F-DATA-3)

def _day(text, what):
    try:
        return datetime.strptime(str(text).strip(), "%Y-%m-%d")
    except ValueError:
        raise UserError(f"{what}要写成 2026-12-01 这样的日期") from None


def candidates(db, start, end):
    """Ended, not yet cleaned tasks submitted between start and end (both days included)."""
    first, last = _day(start, "开始日期"), _day(end, "结束日期") + timedelta(days=1)
    if last <= first:
        raise UserError("结束日期不能早于开始日期")
    rows = db.all(
        f"SELECT id, name, submitter, category, method, status, created_at, {JOB_BYTES} AS bytes,"
        " (SELECT MAX(COALESCE(finished_at, created_at)) FROM exports WHERE exports.job_id = jobs.id) AS last_export"
        " FROM jobs WHERE status IN ('done', 'failed', 'cancelled') AND cleaned_at IS NULL"
        " AND created_at >= ? AND created_at < ? ORDER BY id",
        first.isoformat(timespec="seconds"), last.isoformat(timespec="seconds"))
    entries = [dict(row, name=jobs.display_name(row)) for row in rows]
    return {"jobs": entries, "bytes": sum(job["bytes"] for job in entries)}


def clean_jobs(db, config, job_ids, wait=False):
    """6.4 rule 4: mark in one transaction the tasks that are still ended, not cleaned and not
    being exported; delete the files of the marked ones only, in the background. Returns
    {"cleanup_id", "marked", "skipped"}."""
    try:
        ids = sorted({int(job_id) for job_id in job_ids or []})
    except (TypeError, ValueError):
        raise UserError("任务编号要是整数") from None
    if not ids:
        raise UserError("没有选任务")
    marked, skipped = [], []
    with db.write() as connection:
        stamp = now()
        for job_id in ids:
            done = connection.execute(
                "UPDATE jobs SET cleaned_at = ? WHERE id = ? AND status IN ('done', 'failed', 'cancelled')"
                " AND cleaned_at IS NULL AND NOT EXISTS (SELECT 1 FROM exports WHERE exports.job_id = jobs.id"
                " AND exports.status = 'running')", (stamp, job_id)).rowcount
            (marked if done else skipped).append(job_id)
        if not marked:   # nothing to delete: no record, no thread
            return {"cleanup_id": None, "marked": [], "skipped": skipped}
        cleanup_id = connection.execute(
            "INSERT INTO cleanups (kind, created_at, jobs, status) VALUES ('jobs', ?, ?, 'running')",
            (stamp, dumps(marked))).lastrowid
    thread = threading.Thread(target=_delete_jobs, args=(db, config, cleanup_id, marked), name="clean-jobs",
                              daemon=True)
    thread.start()
    if wait:
        thread.join()
    return {"cleanup_id": cleanup_id, "marked": marked, "skipped": skipped}


def retry(db, config, cleanup_id, wait=False):
    """Delete again what a clean-up left behind (.nfs files of files open at the time)."""
    with db.write() as connection:
        row = connection.execute("SELECT * FROM cleanups WHERE id = ?", (cleanup_id,)).fetchone()
        if row is None or row["kind"] != "jobs":
            raise UserError("没有这次清理")
        if row["status"] == "running":
            raise UserError("这次清理还在进行")
        connection.execute("UPDATE cleanups SET status = 'running', finished_at = NULL WHERE id = ?", (cleanup_id,))
    thread = threading.Thread(target=_delete_jobs, args=(db, config, cleanup_id, loads(row["jobs"], []), row["freed"]),
                              name="clean-jobs", daemon=True)
    thread.start()
    if wait:
        thread.join()


def _delete_jobs(db, config, cleanup_id, job_ids, freed=0):
    """Ends 'done' only when every task was handled; an unexpected error leaves 'interrupted',
    which the admin can retry (the marked tasks keep their mark either way)."""
    leftovers, finished = [], False
    try:
        for job_id in job_ids:
            size = db.one(f"SELECT {JOB_BYTES} FROM jobs WHERE id = ?", job_id)[0] or 0
            rebuild_manifest(db, config, job_id)   # the one file kept says what the database has
            left = _empty_folder(config.jobs_dir / str(job_id))
            leftovers += left
            with db.write() as connection:
                connection.execute("UPDATE jobs SET input_bytes = 0, crop_bytes = 0 WHERE id = ?", (job_id,))
                connection.execute("UPDATE items SET bytes = 0 WHERE job_id = ?", (job_id,))
            freed += size
        finished = True
    finally:
        with db.write() as connection:
            connection.execute("UPDATE cleanups SET status = ?, finished_at = ?, freed = ?, leftovers = ? WHERE id = ?",
                               ("done" if finished else "interrupted", now(), freed, dumps(leftovers[:1000]),
                                cleanup_id))


@contextmanager
def manifest_lock(config):
    """One writer of manifest.jsonl at a time, across threads and across the web and model
    service processes. The model service commits an item and appends its line under this lock, so
    a rewrite (after a review, say) never reads the database before a commit and writes the file
    after its append, or the other way round: no line is dropped or written twice. The lock file
    is on the local disk next to the database, like the cache locks (defectgen.library)."""
    import fcntl

    config.lock_dir.mkdir(parents=True, exist_ok=True)
    with open(config.lock_dir / "manifest.lock", "a+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)   # released on close; every holder opens it anew
        yield


def rebuild_manifest(db, config, job_id):
    """PRD 7.1, 7.4: manifest.jsonl as the database has it, one line per finished item, with the
    review as it stands (status, reject reason, time: F-RES-9). A line a crash kept from being
    appended after its commit comes back; none is written twice."""
    job_dir = config.jobs_dir / str(job_id)
    if not job_dir.is_dir():
        return
    with manifest_lock(config):
        records = []
        for row in db.all("SELECT record, review, review_reason, reviewed_at FROM items WHERE job_id = ?"
                          " AND record IS NOT NULL ORDER BY seq", job_id):
            record = loads(row["record"])
            if record.get("status") == "ok":
                record["review"] = {"status": row["review"], "reason": row["review_reason"],
                                    "time": row["reviewed_at"]}
            records.append(record)
        write_manifest(job_dir, records)


def _empty_folder(folder):
    """Delete everything in a task folder but manifest.jsonl; return what could not be deleted."""
    left = []
    if not folder.is_dir():
        return left
    for entry in folder.iterdir():
        if entry.name == KEEP and entry.is_file():
            continue
        if entry.is_dir() and not entry.is_symlink():
            shutil.rmtree(entry, onerror=lambda function, path, info: left.append(path))
        else:
            try:
                entry.unlink()
            except FileNotFoundError:
                pass
            except OSError:
                left.append(str(entry))
    for root, dirs, files in os.walk(folder):   # NFS leaves .nfs* files behind for files still open
        left += [os.path.join(root, name) for name in files if name != KEEP or root != str(folder)]
    return sorted(set(left))


def recover(db):
    """At start-up: a clean-up a restart cut short is 'interrupted'; the admin can run it again.
    Uploads it took out whose files are still there come back (their ids were never reused), and
    imports whose folder is still there go back to 'checked'. An import whose folder is gone
    stays 'discarded': uploads.recover, run after this, takes back what it copied."""
    with db.write() as connection:
        for row in connection.execute("SELECT * FROM cleanups WHERE status = 'running' AND kind = 'uploads'"
                                      " AND pending IS NOT NULL").fetchall():
            pending = loads(row["pending"], {})
            for upload in pending.get("backgrounds", []):
                if Path(upload["path"]).exists():
                    _put_back(connection, upload)
            for import_id in pending.get("imports", []):
                folder = connection.execute("SELECT folder FROM imports WHERE id = ?", (import_id,)).fetchone()
                if folder and folder[0] and Path(folder[0]).exists():
                    connection.execute("UPDATE imports SET status = 'checked' WHERE id = ? AND status = 'discarded'",
                                       (import_id,))
        return connection.execute("UPDATE cleanups SET status = 'interrupted', finished_at = ?, pending = NULL"
                                  " WHERE status = 'running'", (now(),)).rowcount


# ---------------------------------------------------------------- uploads never used (F-DATA-4)

def pending_uploads(db, older_than_hours=24):
    limit = (datetime.now() - timedelta(hours=older_than_hours)).isoformat(timespec="seconds")
    backgrounds = [dict(row) for row in db.all(
        "SELECT id, session, name, size, created_at FROM uploads WHERE created_at <= ? ORDER BY id", limit)]
    imports = [dict(row) for row in db.all(
        "SELECT id, session, category, library_name, bytes, created_at FROM imports WHERE status = 'checked'"
        " AND created_at <= ? ORDER BY id", limit)]
    return {"backgrounds": backgrounds, "imports": imports,
            "bytes": sum(row["size"] for row in backgrounds) + sum(row["bytes"] for row in imports)}


def clean_uploads(db, config, older_than_hours=24):
    """Remove backgrounds not in a task and imports never confirmed, older than the limit. The
    rows go in one transaction first, so a submit racing with this finds them gone and says so;
    the same transaction keeps them in the clean-up record, so a restart before they are settled
    puts back those whose files are still there (recover). Each row is then settled on its own:
    what cannot be deleted gets its row back (upload ids are never reused), to be cleaned again;
    only what went is counted."""
    limit = (datetime.now() - timedelta(hours=older_than_hours)).isoformat(timespec="seconds")
    with db.write() as connection:
        backgrounds = connection.execute("SELECT * FROM uploads WHERE created_at <= ?", (limit,)).fetchall()
        connection.execute("DELETE FROM uploads WHERE created_at <= ?", (limit,))
        imports = connection.execute("SELECT * FROM imports WHERE status = 'checked' AND created_at <= ?",
                                     (limit,)).fetchall()
        connection.execute("UPDATE imports SET status = 'discarded' WHERE status = 'checked' AND created_at <= ?",
                           (limit,))
        cleanup_id = connection.execute(
            "INSERT INTO cleanups (kind, created_at, status, pending) VALUES ('uploads', ?, 'running', ?)",
            (now(), dumps({"backgrounds": [dict(row) for row in backgrounds],
                           "imports": [row["id"] for row in imports]}))).lastrowid
    kept_backgrounds, kept_imports, leftovers, freed = list(backgrounds), list(imports), [], 0
    try:   # a row leaves its kept list only once its files are gone
        for row in backgrounds:
            try:
                Path(row["path"]).unlink(missing_ok=True)   # the image first: a kept row keeps its thumbnail
            except OSError:
                leftovers.append(row["path"])
                continue
            kept_backgrounds.remove(row)
            freed += row["size"]
            try:
                uploads.thumb_path(config, row).unlink(missing_ok=True)
            except OSError:
                leftovers.append(str(uploads.thumb_path(config, row)))
        for row in imports:
            left = []
            if row["folder"]:
                shutil.rmtree(row["folder"], onerror=lambda function, path, info: left.append(path))
            leftovers += left
            if not left:
                kept_imports.remove(row)
                freed += row["bytes"]
                uploads.take_back(db, config, row)
    finally:
        with db.write() as connection:
            for row in kept_backgrounds:
                _put_back(connection, dict(row))
            for row in kept_imports:
                connection.execute("UPDATE imports SET status = 'checked' WHERE id = ? AND status = 'discarded'",
                                   (row["id"],))
            connection.execute("UPDATE cleanups SET status = 'done', finished_at = ?, freed = ?, leftovers = ?,"
                               " pending = NULL WHERE id = ?", (now(), freed, dumps(leftovers[:1000]), cleanup_id))
    return {"backgrounds": len(backgrounds) - len(kept_backgrounds), "imports": len(imports) - len(kept_imports),
            "freed": freed, "left": len(kept_backgrounds) + len(kept_imports)}


def _put_back(connection, row):
    connection.execute(f"INSERT OR IGNORE INTO uploads ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})",
                       tuple(row.values()))
