"""Categories, class tables and libraries (PRD 5.1, 5.2). No torch.

Library scans run one at a time in a background thread of the web service (F-LIB-3, F-IMP-2):
the scans table is the queue, so a scan that a restart interrupted runs again.
"""

import json
import os
import shutil
import threading
from pathlib import Path

from defectgen import categories as cat
from defectgen import labels, library

from .db import dumps, loads, now

PRESET_XC = ("XC Surface", ["Dirty", "Line"])


class UserError(ValueError):
    """A request the user can fix; the message is shown on the page."""


# ---------------------------------------------------------------- categories (5.1)

def seed(db, config):
    """First start: quick categories (F-CAT-1), the XC preset class table (F-CAT-6) and the
    built-in libraries (F-LIB-4)."""
    with db.write() as connection:
        for name in cat.QUICK_NAMES:
            _insert_category(connection, name, builtin=True)
        connection.execute("INSERT OR IGNORE INTO class_tables (name, names, builtin) VALUES (?, ?, 1)",
                           (PRESET_XC[0], dumps(PRESET_XC[1])))
    for spec in config.builtin_libraries:
        if db.one("SELECT id FROM libraries WHERE name = ?", spec["name"]) is None and Path(spec["root"]).is_dir():
            register_library(db, config, spec["name"], spec["root"], spec.get("format", "yolo"),
                             spec.get("subdirs", []), check_root=False)


def _insert_category(connection, name, builtin=False):
    default = cat.default_category(name)
    connection.execute(
        "INSERT OR IGNORE INTO categories (name, builtin, min_size, max_size, seam_radius, a_prompt, b_prompt,"
        " scene, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (name, int(builtin), default.min_size, default.max_size, default.seam_radius, default.a_prompt,
         default.b_prompt, default.scene, now()))


def category_dict(row):
    return {key: row[key] for key in row.keys()} | {"builtin": bool(row["builtin"]), "enabled": bool(row["enabled"])}


def list_categories(db, include_disabled=False):
    rows = db.all("SELECT * FROM categories" + ("" if include_disabled else " WHERE enabled = 1") +
                  " ORDER BY builtin DESC, name")
    return [category_dict(row) for row in rows]


def get_category(db, name, create=False):
    """The category's configuration as a defectgen Category. A new valid name gets the defaults
    (F-CAT-4) when create is set."""
    error = cat.check_name(name)
    if error:
        raise UserError(error)
    row = db.one("SELECT * FROM categories WHERE name = ?", name)
    if row is None:
        if not create:
            raise UserError(f"没有类别 {name}")
        with db.write() as connection:
            _insert_category(connection, name)
        row = db.one("SELECT * FROM categories WHERE name = ?", name)
    if not row["enabled"]:
        raise UserError(f"类别 {name} 已停用")
    return cat.Category(row["name"], row["min_size"], row["max_size"], row["seam_radius"],
                        row["a_prompt"], row["b_prompt"], row["scene"])


def update_category(db, name, values):
    """Admin edit of F-CAT-4 settings."""
    from defectgen.geometry import check_prompt

    allowed = {"min_size": int, "max_size": int, "seam_radius": int, "a_prompt": str, "b_prompt": str,
               "scene": str, "enabled": bool}
    row = db.one("SELECT min_size, max_size FROM categories WHERE name = ?", name)
    if row is None:
        raise UserError(f"没有类别 {name}")
    try:
        changes = {key: allowed[key](value) for key, value in values.items() if key in allowed}
    except (TypeError, ValueError):
        raise UserError("尺寸和接缝宽度要填整数") from None
    if "min_size" in changes or "max_size" in changes:
        low, high = changes.get("min_size", row["min_size"]), changes.get("max_size", row["max_size"])
        if not 1 <= low <= high:
            raise UserError("尺寸范围要满足 1 ≤ 下限 ≤ 上限")
    if "seam_radius" in changes and not 1 <= changes["seam_radius"] <= 16:
        raise UserError("接缝宽度要在 1～16 px 之内")
    for key in ("a_prompt", "b_prompt", "scene"):
        if key in changes and (changes[key].strip() or key != "scene"):
            error = check_prompt(changes[key])
            if error:
                raise UserError(f"{key}：{error}")
    if not changes:
        return
    with db.write() as connection:
        found = connection.execute(
            f"UPDATE categories SET {', '.join(f'{key} = ?' for key in changes)} WHERE name = ?",
            (*changes.values(), name)).rowcount
    if not found:
        raise UserError(f"没有类别 {name}")


# ---------------------------------------------------------------- class tables (F-CAT-6)

def list_class_tables(db):
    return [{"id": row["id"], "name": row["name"], "names": loads(row["names"]), "builtin": bool(row["builtin"])}
            for row in db.all("SELECT * FROM class_tables ORDER BY builtin DESC, name")]


def add_class_table(db, name, text):
    if not name.strip():
        raise UserError("映射表需要名称")
    try:
        names = labels.parse_class_names(text)
    except ValueError as error:
        raise UserError(str(error)) from None
    with db.write() as connection:
        if connection.execute("SELECT 1 FROM class_tables WHERE name = ?", (name,)).fetchone():
            raise UserError(f"已经有名为 {name} 的映射表")
        connection.execute("INSERT INTO class_tables (name, names) VALUES (?, ?)", (name, dumps(names)))


def delete_class_table(db, table_id):
    with db.write() as connection:
        if not connection.execute("DELETE FROM class_tables WHERE id = ? AND builtin = 0", (table_id,)).rowcount:
            raise UserError("内置的映射表不能删除")


def library_class_names(db, config, library_id):
    """The class table of a YOLO library as an export table (ids 0..n-1), or None. Read only
    inside the read roots (PRD 8.2), like a scan."""
    row = db.one("SELECT * FROM libraries WHERE id = ?", library_id)
    if row is None or row["format"] != "yolo":
        return None
    try:
        table, _ = library.class_table(_spec(row, config))
    except (ValueError, OSError):
        return None
    if list(table) != list(range(len(table))):
        return None
    return list(table.values())


# ---------------------------------------------------------------- libraries (5.2)

def cache_dir(config, library_id):
    return config.index_dir / str(library_id)


def library_key(library_id):
    """Key of a library inside a task and its file names (defectgen.tasks)."""
    return f"L{library_id}"


def readable_roots(config):
    """PRD 8.2: where library files may resolve to: the configured read roots, the uploaded
    libraries and the built-in ones (registered without the read-root check)."""
    return [*config.read_roots, config.libraries_dir, *(spec["root"] for spec in config.builtin_libraries)]


def _spec(row, config=None):
    table = loads(row["class_table"])
    return library.Spec(Path(row["root"]), row["format"], loads(row["subdirs"], []),
                        {int(key): value for key, value in table.items()} if table else None,
                        loads(row["aliases"], {}) or None, readable_roots(config) if config else None)


def inside(path, roots):
    """F-LIB-2, 8.2: the resolved path lies under one of the resolved roots."""
    resolved = Path(path).resolve()
    return any(resolved.is_relative_to(Path(root).resolve()) for root in roots)


def register_library(db, config, name, root, fmt, subdirs=(), class_table=None, aliases=None, check_root=True,
                     kind="server", link=None):
    """F-LIB-2: register a server folder and queue its scan. Returns the library id.
    link(connection, library_id) runs in the same transaction (an import records its new library)."""
    error = cat.check_name(name)
    if error:
        raise UserError(f"底库名：{error}")
    if fmt not in ("yolo", "labelme"):
        raise UserError("格式只能是 yolo 或 labelme")
    root = Path(root)
    if check_root and not inside(root, config.read_roots):
        raise UserError(f"{root} 不在允许读取的根目录下")
    if kind == "server" and not root.is_dir():
        raise UserError(f"目录不存在：{root}")
    subdirs = [str(sub).strip("/") for sub in subdirs if str(sub).strip("/")]
    with db.write() as connection:
        if connection.execute("SELECT 1 FROM libraries WHERE name = ?", (name,)).fetchone():
            raise UserError(f"已经有名为 {name} 的底库")
        library_id = connection.execute(
            "INSERT INTO libraries (name, kind, format, root, subdirs, class_table, aliases, status, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, 'scanning', ?)",
            (name, kind, fmt, str(root), dumps(subdirs), dumps(class_table) if class_table else None,
             dumps(aliases or {}), now())).lastrowid
        if kind == "upload":
            connection.execute("UPDATE libraries SET root = ?, status = 'ready' WHERE id = ?",
                               (str(config.libraries_dir / str(library_id)), library_id))
        else:
            _queue_scan(connection, library_id, None)
        if link:
            link(connection, library_id)
    if kind == "upload":
        (config.libraries_dir / str(library_id)).mkdir(parents=True, exist_ok=True)
        cache_dir(config, library_id).mkdir(parents=True, exist_ok=True)
    return library_id


def _queue_scan(connection, library_id, only):
    connection.execute("INSERT INTO scans (library_id, only, status, created_at) VALUES (?, ?, 'queued', ?)",
                       (library_id, dumps(only) if only is not None else None, now()))


def queue_scan(db, library_id, only=None, then=None, after_running=False):
    """Queue a full rescan (F-LIB-6) or a scan of new files only (F-IMP-2). then(connection)
    runs in the same transaction (an import is marked imported together with its scan).

    A full rescan is not queued twice. after_running: the files changed, so a scan already
    running may have read them as they were; queue one anyway unless one is still waiting, and
    the running one is dropped instead of published (run_next_scan)."""
    with db.write() as connection:
        row = connection.execute("SELECT status FROM libraries WHERE id = ?", (library_id,)).fetchone()
        if row is None:
            raise UserError("没有这个底库")
        waiting = "('queued')" if after_running else "('queued', 'running')"
        if only is None and connection.execute(
                f"SELECT 1 FROM scans WHERE library_id = ? AND only IS NULL AND status IN {waiting}",
                (library_id,)).fetchone():
            raise UserError("这个底库已经在排队扫描")
        _queue_scan(connection, library_id, only)
        if row["status"] == "failed" and only is None:
            connection.execute("UPDATE libraries SET status = 'scanning', error = NULL WHERE id = ?", (library_id,))
        if then:
            then(connection)


def run_next_scan(db, config):
    """Run the oldest queued scan; return False when there is none."""
    with db.write() as connection:
        row = connection.execute("SELECT * FROM scans WHERE status = 'queued' ORDER BY id LIMIT 1").fetchone()
        if row is None:
            return False
        connection.execute("UPDATE scans SET status = 'running' WHERE id = ?", (row["id"],))
    library_row = db.one("SELECT * FROM libraries WHERE id = ?", row["library_id"])
    only = loads(row["only"])

    def superseded():
        return db.one("SELECT 1 FROM scans WHERE library_id = ? AND only IS NULL AND status = 'queued' AND id > ?",
                      row["library_id"], row["id"]) is not None

    try:
        report = _scan(config, library_row, only, superseded)
    except Exception as error:   # Any failure is the library's state, shown on its page.
        message = f"{type(error).__name__}: {error}" if not isinstance(error, ValueError) else str(error)
        with db.write() as connection:
            connection.execute("UPDATE scans SET status = 'failed' WHERE id = ?", (row["id"],))
            if only is None:
                connection.execute("UPDATE libraries SET status = CASE WHEN scanned_at IS NULL THEN 'failed'"
                                   " ELSE 'ready' END, error = ? WHERE id = ?", (message, row["library_id"]))
            else:
                connection.execute("UPDATE libraries SET error = ? WHERE id = ?", (message, row["library_id"]))
        return True
    if report is None:   # a newer full scan is queued and publishes instead
        with db.write() as connection:
            connection.execute("UPDATE scans SET status = 'done' WHERE id = ?", (row["id"],))
        return True
    problems = report.pop("problems")
    # F-DATA-2: sizes are measured here, in the background, so the usage page never walks NFS.
    cache_bytes = folder_bytes(cache_dir(config, row["library_id"]))
    files_bytes = folder_bytes(config.libraries_dir / str(row["library_id"])) if library_row["kind"] == "upload" else 0
    with db.write() as connection:
        connection.execute("UPDATE scans SET status = 'done' WHERE id = ?", (row["id"],))
        connection.execute(
            "UPDATE libraries SET status = 'ready', error = NULL, counts = ?, report = ?, problems = ?, scanned_at = ?,"
            " cache_bytes = ?, bytes = ? WHERE id = ?",
            (dumps(report["defects"]), dumps(report),
             dumps(problems if only is None else loads(library_row["problems"], []) + problems), now(),
             cache_bytes, files_bytes, row["library_id"]))
    return True


def folder_bytes(folder):
    """Bytes of the files under folder (0 when it is missing)."""
    total = 0
    for root, _, names in os.walk(folder):
        for name in names:
            try:
                total += os.lstat(os.path.join(root, name)).st_size
            except OSError:
                pass
    return total


def _scan(config, row, only, superseded=lambda: False):
    """Scan into the cache. A full scan returns None without publishing when superseded() says
    a newer full scan is waiting: the files changed after this one read them."""
    spec, cache = _spec(row, config), cache_dir(config, row["id"])
    if only is not None:
        records, _ = library.load_index(cache)
        done = {record["source"] for record in records}
        cache.mkdir(parents=True, exist_ok=True)
        return library.scan(spec, cache, only=[name for name in only if name not in done])
    # F-LIB-6: scan into a new directory; the old cache stays in use until the swap.
    fresh = cache.with_name(cache.name + ".new")
    shutil.rmtree(fresh, ignore_errors=True)
    try:
        report = library.scan(spec, fresh)
    except BaseException:
        shutil.rmtree(fresh, ignore_errors=True)
        raise
    if superseded():
        shutil.rmtree(fresh, ignore_errors=True)
        return None
    old = cache.with_name(cache.name + ".old")
    shutil.rmtree(old, ignore_errors=True)
    with library.index_lock([cache], exclusive=True):   # Waits for plans reading the old cache.
        if cache.exists():
            cache.rename(old)
        fresh.rename(cache)
    shutil.rmtree(old, ignore_errors=True)
    return report


class Scanner:
    """Background thread that runs queued scans one after another."""

    def __init__(self, db, config):
        self.db, self.config = db, config
        self.wake = threading.Event()
        self.stopped = False
        self.thread = threading.Thread(target=self._loop, name="library-scanner", daemon=True)

    def start(self):
        with self.db.write() as connection:   # Scans a restart interrupted run again.
            connection.execute("UPDATE scans SET status = 'queued' WHERE status = 'running'")
        self.thread.start()

    def poke(self):
        self.wake.set()

    def stop(self):
        self.stopped = True
        self.wake.set()

    def _loop(self):
        while not self.stopped:
            while not self.stopped and run_next_scan(self.db, self.config):
                pass
            self.wake.wait(5)
            self.wake.clear()


def library_dict(row, config=None):
    data = {key: row[key] for key in ("id", "name", "kind", "format", "root", "status", "error", "created_at",
                                      "scanned_at")}
    data.update({"subdirs": loads(row["subdirs"], []), "counts": loads(row["counts"], {}),
                 "enabled": bool(row["enabled"]), "report": loads(row["report"])})
    return data


def list_libraries(db, category=None, include_disabled=False):
    """F-LIB-10: libraries with their defect counts; with a category, only those that have it."""
    rows = db.all("SELECT * FROM libraries" + ("" if include_disabled else " WHERE enabled = 1") + " ORDER BY name")
    result = [library_dict(row) for row in rows]
    if category:
        result = [entry | {"category_count": entry["counts"].get(category, 0)}
                  for entry in result if entry["counts"].get(category, 0)]
    return result


def mix_libraries(db):
    """Only the fields needed to choose reference libraries for each class."""
    disabled = {row["name"] for row in db.all("SELECT name FROM categories WHERE enabled = 0")}
    result = []
    for row in db.all("SELECT id, name, counts FROM libraries WHERE enabled = 1 AND status = 'ready' ORDER BY name"):
        counts = {name: n for name, n in loads(row["counts"], {}).items()
                  if n and name not in disabled and not cat.check_name(name)}
        if counts:
            result.append({"id": row["id"], "name": row["name"], "counts": counts})
    return result


def get_library(db, library_id):
    row = db.one("SELECT * FROM libraries WHERE id = ?", library_id)
    if row is None:
        raise UserError("没有这个底库")
    return row


def set_library_enabled(db, library_id, enabled):
    with db.write() as connection:
        connection.execute("UPDATE libraries SET enabled = ? WHERE id = ?", (int(enabled), library_id))


def delete_library(db, config, library_id):
    """F-LIB-7, 6.4 rule 5: not while a queued or running task uses it. A server folder is never
    touched; an upload library's own files are removed."""
    with db.write() as connection:
        row = connection.execute("SELECT * FROM libraries WHERE id = ?", (library_id,)).fetchone()
        if row is None:
            raise UserError("没有这个底库")
        for job in connection.execute("SELECT id, library_ids FROM jobs WHERE status IN ('preparing', 'queued',"
                                      " 'running')"):
            if library_id in loads(job["library_ids"], []):
                raise UserError(f"任务 {job['id']} 正在排队或生成，用到了这个底库，不能删除")
        if connection.execute("SELECT 1 FROM scans WHERE library_id = ? AND status = 'running'",
                              (library_id,)).fetchone():
            raise UserError("这个底库正在扫描，扫完再删除")
        connection.execute("DELETE FROM scans WHERE library_id = ?", (library_id,))
        connection.execute("DELETE FROM libraries WHERE id = ?", (library_id,))
    shutil.rmtree(cache_dir(config, library_id), ignore_errors=True)
    library.lock_path(cache_dir(config, library_id)).unlink(missing_ok=True)
    if row["kind"] == "upload":
        shutil.rmtree(config.libraries_dir / str(library_id), ignore_errors=True)


def defects(config, row, category=None, offset=0, limit=60, min_size=None, max_size=None):
    """F-LIB-11, F-LIB-12: one page of defect records of a library."""
    records, _ = library.load_index(cache_dir(config, row["id"]))
    if category:
        records = [record for record in records if record["class"] == category]
    if min_size is not None:
        records = [record for record in records if max(record["size"]) >= min_size]
    if max_size is not None:
        records = [record for record in records if max(record["size"]) <= max_size]
    page = records[offset:offset + limit]
    return {"total": len(records), "offset": offset, "items": [_defect_view(record) for record in page]}


def _defect_view(record):
    x0, y0 = record["bbox_xyxy"][:2]
    return {"crop_id": record["crop_id"], "class": record["class"], "source": record["source"],
            "line": record["line"], "size": record["size"], "image_size": record["image_size"],
            "bbox_xyxy": record["bbox_xyxy"], "polygon": [[x + x0, y + y0] for x, y in record["points"]]}


def find_defect(config, row, crop_id):
    records, _ = library.load_index(cache_dir(config, row["id"]))
    for record in records:
        if record["crop_id"] == crop_id:
            return record
    raise UserError("没有这个缺陷")


def source_image(config, row, record):
    """Path of the defect's source image, or None when it was moved or deleted (F-LIB-11).
    8.2: a symbolic link that leads out of the readable roots is not served."""
    relative = record.get("image")   # None for a LabelMe image embedded as imageData
    if not relative:
        return None
    path = Path(row["root"]) / relative
    if not path.is_file() or not inside(path, readable_roots(config)):
        return None
    return path


def report_problems(row, limit=200):
    return loads(row["problems"], [])[:limit]


def to_json(value):
    return json.loads(dumps(value))
