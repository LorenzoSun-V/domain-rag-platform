"""Training packages from the web (PRD 5.8, F-CAT-6, 6.4 rules 3 and 4). No torch.

Both ways of exporting take the same entries from defectgen.export.package_entries, so a
downloaded ZIP and a package saved on the server hold the same files (F-EXP-1). The file list
is read from the database first and the read transaction ends before any file is packed.
"""

from datetime import datetime
import os
import itertools
import shutil
import sys
import threading
import time
import zipfile
from pathlib import Path

from defectgen import export as package
from defectgen import labels

from . import catalog
from .catalog import UserError
from .db import loads, now

FREE_MARGIN = 1024 ** 3          # F-EXP-4: keep 1 GB free beyond the package
CHUNK = 1 << 20


def records(db, job_id):
    """F-EXP-2: method A every item not rejected, method B only the kept ones. Returns
    (job row, records, number of unreviewed method B items left out)."""
    job = db.one("SELECT * FROM jobs WHERE id = ?", job_id)
    if job is None:
        raise UserError("没有这个任务")
    if job["cleaned_at"]:
        raise UserError("这个任务的数据已经清理，不能导出")
    rows = db.all("SELECT * FROM items WHERE job_id = ? AND status = 'ok' ORDER BY seq", job_id)
    chosen, unreviewed = [], 0
    for row in rows:
        if row["review"] == "reject":
            continue
        if job["method"] == "B" and row["review"] != "keep":
            unreviewed += 1
            continue
        record = loads(row["record"])
        record["review"] = {"status": row["review"], "reason": row["review_reason"], "time": row["reviewed_at"]}
        chosen.append(record)
    return job, chosen, unreviewed


def summary(db, job_id):
    """What the export dialog shows: N to export, M unreviewed that will not be (F-EXP-2), and the
    class tables to choose from (F-CAT-6)."""
    job, chosen, unreviewed = records(db, job_id)
    return {"count": len(chosen), "unreviewed": unreviewed, "method": job["method"], "category": job["category"],
            "class_tables": class_table_options(db, job)}


def class_table_options(db, job):
    """F-CAT-6: the YOLO libraries of the task first (the first one is the default), then the
    presets; without a YOLO library the built-in XC table comes first."""
    options = []
    # F-CAT-6: the snapshot taken at submit; the libraries are not read again here.
    for entry in loads(job["config"], {}).get("library_tables") or []:
        if entry["names"]:
            options.append({"kind": "library", "id": entry["id"], "name": f"底库 {entry['name']}",
                            "names": entry["names"]})
    for table in catalog.list_class_tables(db):
        options.append({"kind": "preset", "id": table["id"], "name": table["name"], "names": table["names"]})
    mixed = "+" in job["category"]
    if mixed:
        options.append({"kind": "task", "id": 0, "name": "仅本任务的类别", "names": job["category"].split("+")})
    for option in options:
        names, ids = labels.task_table(option["names"], job["category"])
        option.update({"result": names, "class_id": ids.get(job["category"])})
        if mixed:
            option["class_ids"] = ids
    return options


def class_names(db, job, choice):
    """The export table from the dialog: library, preset, task classes, or custom text."""
    kind = (choice or {}).get("kind")
    if kind == "text":
        try:
            return labels.parse_class_names(choice.get("text") or "")
        except ValueError as error:
            raise UserError(str(error)) from None
    try:
        wanted = int(choice.get("id", -1))
    except (TypeError, ValueError):
        raise UserError("请选择类别-ID 映射表") from None
    for option in class_table_options(db, job):
        if option["kind"] == kind and option["id"] == wanted:
            return option["names"]
    raise UserError("请选择类别-ID 映射表")


def _entries(db, config, job_id, fmt, choice):
    job, chosen, _ = records(db, job_id)
    if not chosen:
        hint = "；方案 B 只导出复核为保留的结果" if job["method"] == "B" else ""
        raise UserError(f"没有可导出的结果{hint}")
    names = class_names(db, job, choice) if fmt == "yolo" else None
    try:
        entries, _ = package.package_entries(config.jobs_dir / str(job_id), chosen, fmt, job["category"], names)
    except ValueError as error:
        raise UserError(str(error)) from None
    return job, entries


def _record(db, job_id, mode, fmt):
    """The running export record, made before any file of the task is read. Checked against
    the clean-up mark in the same transaction (6.4 rule 4): a clean-up that marked the task first
    wins, otherwise it skips the task until this record is settled."""
    with db.write() as connection:
        job = connection.execute("SELECT cleaned_at FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if job is None:
            raise UserError("没有这个任务")
        if job["cleaned_at"]:
            raise UserError("这个任务的数据已经清理，不能导出")
        return connection.execute(
            "INSERT INTO exports (job_id, created_at, mode, format, count, status) VALUES (?, ?, ?, ?, 0, 'running')",
            (job_id, now(), mode, fmt)).lastrowid


def _update(db, export_id, **values):
    with db.write() as connection:
        connection.execute(f"UPDATE exports SET {', '.join(f'{key} = ?' for key in values)} WHERE id = ?",
                           (*values.values(), export_id))


def _prepared(db, config, export_id, job_id, fmt, choice):
    """_entries for a recorded export. A check that fails (a bad table, nothing to export)
    removes the record, as if never started; any other failure settles it as interrupted."""
    try:
        job, entries = _entries(db, config, job_id, fmt, choice)
    except UserError:
        with db.write() as connection:
            connection.execute("DELETE FROM exports WHERE id = ?", (export_id,))
        raise
    except BaseException as error:
        _finish(db, export_id, "interrupted", f"{type(error).__name__}: {error}")
        raise
    images = sum(1 for entry, _ in entries if entry.startswith("images/") and entry.endswith(".png"))
    _update(db, export_id, count=images)
    return job, entries


def _finish(db, export_id, status, error=None, path=None, files=None):
    with db.write() as connection:
        connection.execute("UPDATE exports SET status = ?, error = ?, finished_at = ?, path = COALESCE(?, path),"
                           " files = COALESCE(?, files) WHERE id = ?",
                           (status, error, now(), str(path) if path else None, files, export_id))


SETTLE_RETRY_S = (1, 2, 5, 10, 30)   # then every 30 s


def _retry(attempt):
    for number in itertools.count():
        time.sleep(SETTLE_RETRY_S[min(number, len(SETTLE_RETRY_S) - 1)])
        try:
            attempt()
            return
        except Exception as error:
            print(f"导出记录仍没写成：{error}", file=sys.stderr, flush=True)


class _Sink:
    """A write-only stream for zipfile: collects bytes until the generator takes them."""

    def __init__(self):
        self.parts, self.position = [], 0

    def write(self, data):
        self.parts.append(bytes(data))
        self.position += len(data)
        return len(data)

    def tell(self):
        raise OSError("not seekable")   # zipfile then writes data descriptors and counts itself

    def flush(self):
        pass

    def take(self):
        data, self.parts = b"".join(self.parts), []
        return data


def download(db, config, job_id, fmt, choice):
    """F-EXP-9: (file name, generator of ZIP bytes, settle). Stored, not compressed; nothing is
    kept on disk. The export record is made here, before any byte or header goes out: a task a
    clean-up marked first gets an error instead of an empty file, and a clean-up waits for the
    download (6.4 rule 4). The caller must call settle() once the response has ended, however
    it ended (app.py does it in the response's finally)."""
    export_id = _record(db, job_id, "download", fmt)
    job, entries = _prepared(db, config, export_id, job_id, fmt, choice)
    name = package.package_name(str(job_id), job["category"], export_id=export_id)
    state = {"finished": False, "settled": False, "retrying": False}

    def stream():
        sink = _Sink()
        stamp = datetime.now().timetuple()[:6]
        with zipfile.ZipFile(sink, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
            for arcname, source in entries:
                info = zipfile.ZipInfo(f"{name}/{arcname}", date_time=stamp)
                if isinstance(source, bytes):
                    archive.writestr(info, source)
                else:
                    with open(source, "rb") as reader, archive.open(info, "w", force_zip64=True) as writer:
                        for block in iter(lambda: reader.read(CHUNK), b""):
                            writer.write(block)
                            yield sink.take()
                yield sink.take()
        yield sink.take()
        state["finished"] = True

    def attempt():
        finished = state["finished"]
        _finish(db, export_id, "done" if finished else "interrupted", None if finished else "下载中断",
                files=len(entries) if finished else None)
        state["settled"] = True   # only once the database has it

    def settle():
        """Called once by the response, whatever happened. Never raises: a failed write (a
        locked database, say) is tried again in the background until it goes in, so the record
        does not stay 'running' and hold off clean-ups (a restart settles it too: recover)."""
        if state["settled"] or state["retrying"]:
            return
        try:
            attempt()
        except Exception as error:
            state["retrying"] = True
            print(f"导出 {export_id} 的记录没写成，稍后重试：{error}", file=sys.stderr, flush=True)
            threading.Thread(target=_retry, args=(attempt,), name=f"settle-{export_id}", daemon=True).start()

    return f"{name}.zip", stream(), settle


def check_target(config, subpath, name, size):
    """F-EXP-4: the folder the package goes into, or UserError with the reason. The package
    name itself is reserved by save() (F-EXP-5: a taken name is refused)."""
    if config.export_root is None:
        raise UserError("没有配置共享导出根目录，只能下载 ZIP")
    root = Path(config.export_root).resolve()
    if not root.is_dir():
        raise UserError(f"共享导出根目录不存在：{root}")
    relative = Path(str(subpath or "").strip())
    if relative.is_absolute() or ".." in relative.parts:
        raise UserError("子路径不能是绝对路径，也不能含 ..")
    parent = (root / relative).resolve()
    if not parent.is_relative_to(root):
        raise UserError(f"{parent} 不在共享导出根目录 {root} 下")
    if not parent.is_dir():
        raise UserError(f"目录不存在：{parent}")
    if not os.access(parent, os.W_OK | os.X_OK):
        raise UserError(f"没有写入权限：{parent}")
    free = shutil.disk_usage(parent).free
    if free < size + FREE_MARGIN:
        raise UserError(f"磁盘剩余 {free / 1024**3:.1f} GB，不够写 {size / 1024**3:.1f} GB 的包")
    return parent


def save(db, config, job_id, fmt, choice, subpath, wait=False):
    """F-EXP-3..6: write the package under the export root in a background thread. Returns the
    export record id; the record says when it is done, with the path and file count."""
    export_id = _record(db, job_id, "server", fmt)
    job, entries = _prepared(db, config, export_id, job_id, fmt, choice)
    name = package.package_name(str(job_id), job["category"], export_id=export_id)
    try:
        size = sum(len(source) if isinstance(source, bytes) else Path(source).stat().st_size
                   for _, source in entries)
        parent = check_target(config, subpath, name, size)
        # The path goes in first, so a restart finds the folder even if it came to exist only
        # just before. No other export has this name, so what is there is this export's.
        _update(db, export_id, path=str(package.partial_path(parent / name)))
        try:
            final, partial = package.reserve_package(parent, name)
        except FileExistsError as error:   # made by hand, say: never overwritten (F-EXP-5)
            raise UserError(str(error)) from None
        except OSError as error:
            raise UserError(f"不能在 {parent} 下建包目录：{error}") from None
    except UserError:   # refused before anything was written: no record
        with db.write() as connection:
            connection.execute("DELETE FROM exports WHERE id = ?", (export_id,))
        raise
    except BaseException as error:
        _finish(db, export_id, "interrupted", f"{type(error).__name__}: {error}")
        raise

    def work():
        try:
            package.save_package(entries, parent, name, reserved=(final, partial))
        except Exception as error:
            _finish(db, export_id, "interrupted", f"{type(error).__name__}: {error}")
            return
        _finish(db, export_id, "done", path=final, files=len(entries))

    thread = threading.Thread(target=work, name=f"export-{export_id}", daemon=True)
    thread.start()
    if wait:
        thread.join()
    return export_id


def get_export(db, export_id):
    row = db.one("SELECT * FROM exports WHERE id = ?", export_id)
    if row is None:
        raise UserError("没有这次导出")
    return {key: row[key] for key in row.keys()}


def recover(db):
    """F-EXP-10: at start-up, settle the exports left running. The package name carries the
    export id, so the .partial folder and the package of a record are its own: a .partial still
    there is removed and the export is interrupted; a package already renamed into place (the
    restart came between the rename and the record) is done."""
    rows = db.all("SELECT * FROM exports WHERE status = 'running'")
    for row in rows:
        final = None
        if row["mode"] == "server" and row["path"] and Path(row["path"]).name.endswith(package.PARTIAL):
            if Path(row["path"]).is_dir():
                shutil.rmtree(row["path"], ignore_errors=True)
            else:
                final = package.published(row["path"])
        if final is not None:
            _finish(db, row["id"], "done", path=final,
                    files=sum(1 for path in final.rglob("*") if path.is_file()))
        else:
            _finish(db, row["id"], "interrupted", "网页服务重启时中断")
    return len(rows)


def wait_for(db, export_id, timeout=60):
    """Tests: wait until a background export finishes."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        row = get_export(db, export_id)
        if row["status"] != "running":
            return row
        time.sleep(0.05)
    raise TimeoutError(export_id)

