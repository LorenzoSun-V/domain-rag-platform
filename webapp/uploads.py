"""Uploads: backgrounds for tasks (PRD 5.3) and batches of defects to import (5.2.3). No torch.

The web layer saves each uploaded file to a temporary path; the functions here take it from
there. File names from the browser are never used as paths unchecked (8.2), and ZIP entries
with ".." or an absolute path refuse the whole archive.
"""

import getpass
import hashlib
import os
import re
import shlex
import shutil
import stat
import uuid
import zipfile
from pathlib import Path, PurePosixPath

from PIL import Image

from defectgen import annotations, backgrounds, validate

from . import catalog
from .catalog import UserError
from .db import dumps, loads, now

THUMB = 256
_UNSAFE = re.compile(r"[^\w.\-]+")


STEM_LIMIT = 100


def sanitize(name, number=1):
    """A safe file name from a browser-supplied one: last path part, no odd characters, the stem
    cut to 100 characters. number > 1 adds _<number> after the cut, so it always survives."""
    base = PurePosixPath(str(name).replace("\\", "/")).name
    stem, dot, suffix = base.rpartition(".")
    if not dot:
        stem, suffix = base, ""
    stem = _UNSAFE.sub("_", stem).strip("._") or "file"
    tag = f"_{number}" if number > 1 else ""
    stem = stem[:STEM_LIMIT - len(tag)] + tag
    suffix = _UNSAFE.sub("", suffix)[:10]
    return f"{stem}.{suffix}" if suffix else stem


def session_dir(config, session):
    return config.uploads_dir / hashlib.sha1(session.encode()).hexdigest()[:16]


class Budget:
    """8.2: one upload, unpacked, stays within the configured limit."""

    def __init__(self, limit):
        self.limit, self.used = limit, 0

    def take(self, size):
        self.used += size
        if self.used > self.limit:
            raise UserError(f"这次上传解压后超过 {self.limit / 2**30:.0f} GB 的上限")


def extract_zip(path, folder, budget):
    """Unpack a ZIP into folder; return the files, as paths. Refuses unsafe entries."""
    try:
        archive = zipfile.ZipFile(path)
    except zipfile.BadZipFile:
        raise UserError(f"{Path(path).name} 不是有效的 ZIP 文件") from None
    files = []
    with archive:
        for info in archive.infolist():
            name = info.filename.replace("\\", "/")
            parts = PurePosixPath(name).parts
            if name.startswith("/") or re.match(r"^[A-Za-z]:", name) or ".." in parts:
                raise UserError(f"ZIP 里的条目 {info.filename!r} 含 .. 或绝对路径，整个文件被拒绝")
            if info.is_dir() or not parts or parts[0] == "__MACOSX" or parts[-1].startswith("._"):
                continue
            target = unique_path(Path(folder).joinpath(*[sanitize(part) for part in parts]))
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                with archive.open(info) as source, open(target, "wb") as stream:
                    # Counted as written: zipfile also stops at the header size and then fails the CRC.
                    for block in iter(lambda: source.read(1 << 20), b""):
                        budget.take(len(block))
                        stream.write(block)
            except (zipfile.BadZipFile, zipfile.LargeZipFile, EOFError, NotImplementedError) as error:
                raise UserError(f"ZIP 里的 {info.filename!r} 读不出来：{error}") from None
            files.append(target)
    return files


def unique_path(target):
    """target, or target with _2, _3 ... before the suffix when that name is taken."""
    candidate, count = Path(target), 1
    while candidate.exists():
        count += 1
        candidate = candidate.with_name(f"{Path(target).stem}_{count}{Path(target).suffix}")
    return candidate


def _unpack(files, folder, budget):
    """files: [(temporary path, browser name)]. Moves plain files and unpacks ZIPs into folder."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    result = []
    for temporary, name in files:
        if str(name).lower().endswith(".zip"):
            result += extract_zip(temporary, folder / f"zip_{uuid.uuid4().hex[:8]}", budget)
            Path(temporary).unlink(missing_ok=True)
            continue
        budget.take(Path(temporary).stat().st_size)
        target = unique_path(folder / sanitize(name))
        shutil.move(str(temporary), target)
        result.append(target)
    return result


# ---------------------------------------------------------------- backgrounds (5.3)

def _usable_count(connection, session):
    return connection.execute("SELECT COUNT(*) FROM uploads WHERE session = ? AND error IS NULL",
                              (session,)).fetchone()[0]


def _check_room(existing, incoming):
    if existing + incoming > backgrounds.MAX_PER_TASK:
        raise UserError(f"每个任务最多 {backgrounds.MAX_PER_TASK} 张底图，当前已有 {existing} 张合规底图。"
                        "请指定图片更少的子目录，或先移除部分底图。")


def add_backgrounds(db, config, session, files, *, from_server=False):
    """F-BG-1..4: store uploaded backgrounds of a session. Invalid ones are kept with a reason
    (shown in red) and never enter a task. Returns the new rows as dicts."""
    folder = session_dir(config, session)
    staging = folder / f"incoming_{uuid.uuid4().hex[:8]}"
    pending, created, added = [], [], []
    try:
        paths = _unpack(files, staging, Budget(config.upload_limit))
        for path in paths:
            if not annotations.is_image(path):
                continue   # Other files inside a ZIP are ignored.
            image, reason = backgrounds.check_background(path)
            key = uuid.uuid4().hex[:12]
            stored = folder / "files" / f"{key}_{path.name}"
            stored.parent.mkdir(parents=True, exist_ok=True)
            size = path.stat().st_size
            created.append(stored)
            shutil.move(str(path), stored)
            if image is not None:
                thumb = image.copy()
                thumb.thumbnail((THUMB, THUMB), Image.Resampling.LANCZOS)
                (folder / "thumbs").mkdir(exist_ok=True)
                thumbnail = folder / "thumbs" / f"{key}.jpg"
                created.append(thumbnail)
                thumb.save(thumbnail, quality=85)
            pending.append((session, str(stored), _browser_name(path, staging), size,
                            image.width if image else None, image.height if image else None, reason, now()))
        # Decode outside the write lock. Commit the batch together in case another tab
        # has used up the remaining places while we were copying the server folder.
        with db.write() as connection:
            if from_server:
                _check_room(_usable_count(connection, session), len(pending))
            for values in pending:
                added.append(connection.execute(
                    "INSERT INTO uploads (session, path, name, size, width, height, error, created_at)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?)", values).lastrowid)
    except Exception:
        for path in created:
            path.unlink(missing_ok=True)
        raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return [background_dict(row) for row in db.all(
        f"SELECT * FROM uploads WHERE id IN ({','.join('?' * len(added))})", *added)] if added else []


def add_server_backgrounds(db, config, session, source):
    """F-BG-1 from a server folder: its images (subfolders included) are copied, never moved,
    and then checked like uploaded ones. The folder is only read."""
    with db.read() as connection:
        existing = _usable_count(connection, session)
    images = []
    budget = Budget(config.upload_limit)

    def collect(path):
        try:
            info = path.stat()
        except OSError as error:
            raise UserError(f"无法读取底图 {path}，请检查文件和权限后重试。") from error
        if stat.S_ISREG(info.st_mode):
            _check_room(existing, len(images) + 1)
            budget.take(info.st_size)
            images.append(path)

    source = check_source(source, on_image=collect)
    if not images:
        raise UserError(f"{source} 下没有图片")
    staging = config.data_root / "tmp" / f"server_{uuid.uuid4().hex}"
    try:
        staging.mkdir(parents=True)
        files = []
        for number, path in enumerate(sorted(images)):
            target = staging / f"{number:05d}"
            try:
                shutil.copyfile(path, target)
            except OSError as error:
                raise UserError(f"无法复制底图 {path}，请检查文件、权限和剩余空间后重试。") from error
            files.append((target, path.name))
        return add_backgrounds(db, config, session, files, from_server=True)
    except OSError as error:
        raise UserError("保存底图失败，请检查服务器存储空间和目录权限后重试。") from error
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _browser_name(path, staging):
    parts = path.relative_to(staging).parts
    return "/".join(parts[1:]) if parts[0].startswith("zip_") else parts[-1]


def background_dict(row):
    return {"id": row["id"], "name": row["name"], "size": row["size"], "width": row["width"],
            "height": row["height"], "error": row["error"], "created_at": row["created_at"]}


def thumb_path(config, row):
    key = Path(row["path"]).name.split("_", 1)[0]
    return session_dir(config, row["session"]) / "thumbs" / f"{key}.jpg"


def list_backgrounds(db, session):
    return [background_dict(row) for row in db.all("SELECT * FROM uploads WHERE session = ? ORDER BY id", session)]


def delete_backgrounds(db, config, session, ids=None):
    """F-BG-4: remove some (or all) uploads of the session."""
    rows = db.all("SELECT * FROM uploads WHERE session = ?", session)
    rows = [row for row in rows if ids is None or row["id"] in set(ids)]
    with db.write() as connection:
        for row in rows:
            connection.execute("DELETE FROM uploads WHERE id = ?", (row["id"],))
    for row in rows:
        Path(row["path"]).unlink(missing_ok=True)
        thumb_path(config, row).unlink(missing_ok=True)
    return len(rows)


def usable_backgrounds(db, session, ids):
    """The rows a task may take: of this session, without an error, in the given order."""
    rows = {row["id"]: row for row in db.all("SELECT * FROM uploads WHERE session = ?", session)}
    missing = [upload_id for upload_id in ids if upload_id not in rows]
    if missing:
        raise UserError("有底图已经不在上传列表里，请刷新页面")
    bad = [rows[upload_id]["name"] for upload_id in ids if rows[upload_id]["error"]]
    if bad:
        raise UserError(f"这些底图不合规，不能进入任务：{', '.join(bad[:5])}")
    if not ids:
        raise UserError("至少要选一张底图")
    if len(ids) > backgrounds.MAX_PER_TASK:
        raise UserError(f"每个任务最多 {backgrounds.MAX_PER_TASK} 张底图")
    return [rows[upload_id] for upload_id in ids]


# ---------------------------------------------------------------- imports (5.2.3)

def import_folder(config, import_id):
    return config.uploads_dir / "imports" / str(import_id)


SOURCE_FILE_LIMIT = 200_000
_READ = {".json", ".txt", ".yaml", ".yml"}


def _access_help(path, unreadable):
    """The message for a server folder the service account cannot read, with commands for the
    folder's owner. The first parent the account cannot enter is named too."""
    user, quoted = getpass.getuser(), shlex.quote(str(path))
    blocked = next((parent for parent in reversed(Path(path).parents) if not os.access(parent, os.X_OK)), None)
    where = (f"{path} 本身" if unreadable in ([str(path)], ["."]) else
             f"{path} 下的 {len(unreadable)} 处（例如 {', '.join(unreadable[:3])}）")
    lines = [f"服务以账号 {user} 运行，读不到 {where}。请让这些文件的所有者给 {user} 开读权限，任选一种：",
             f"  setfacl -R -m u:{user}:rX {quoted}      # 只给 {user}（文件系统需支持 ACL）",
             f"  chmod -R o+rX {quoted}                  # 所有账号都能读"]
    if blocked is not None:
        lines.append(f"上级目录 {blocked} 也进不去，还需要：setfacl -m u:{user}:x {shlex.quote(str(blocked))}"
                     f"  或  chmod o+x {shlex.quote(str(blocked))}（其下每一级上级目录同理）")
    return "\n".join(lines)


def check_source(path, *, on_image=None):
    """Check a readable server folder. Imports need images and annotations. For backgrounds,
    visit only the images with on_image during the same walk, before copying any files."""
    text = str(path or "").strip()
    if not text:
        raise UserError("请填服务器上的目录路径")
    if not os.path.isabs(text):
        raise UserError("服务器路径要写绝对路径，例如 /data01/.../raw_data")
    path = Path(os.path.normpath(text))
    try:
        info = os.stat(path)
    except PermissionError:
        raise UserError(_access_help(path, [str(path)])) from None
    except OSError:
        raise UserError(f"服务器上没有 {path}") from None
    if not stat.S_ISDIR(info.st_mode):
        raise UserError(f"{path} 不是目录")
    unreadable, count = [], 0

    def refused(error):
        unreadable.append(str(Path(error.filename).relative_to(path)) if error.filename != str(path) else ".")

    if not os.access(path, os.R_OK | os.X_OK):
        raise UserError(_access_help(path, ["."]))
    for root, folders, names in os.walk(path, onerror=refused):
        for folder in folders:
            if not os.access(Path(root) / folder, os.R_OK | os.X_OK):
                unreadable.append(str((Path(root) / folder).relative_to(path)))
        folders[:] = [folder for folder in folders if os.access(Path(root) / folder, os.R_OK | os.X_OK)]
        count += len(names) + len(folders)
        if count > SOURCE_FILE_LIMIT:
            raise UserError(f"{path} 下的文件和目录超过 {SOURCE_FILE_LIMIT} 个，请指定更具体的子目录")
        for name in names:
            file = Path(root) / name
            if not annotations.is_image(file) and (on_image is not None or file.suffix.lower() not in _READ):
                continue
            if not os.access(file, os.R_OK):
                if file.is_symlink() and not file.exists():
                    continue   # Ignore broken links.
                unreadable.append(str(file.relative_to(path)))
            elif on_image is not None:
                on_image(file)
    if unreadable:
        raise UserError(_access_help(path, sorted(unreadable)))
    return path


def create_import(db, config, session, files, fmt, category, class_id=None, aliases=None,
                  library_id=None, library_name=None, source=None):
    """F-IMP-1, F-IMP-3: save a batch and check all of it. Nothing is imported yet.

    source: a server folder to check in place instead of uploaded files; it is only read, and
    only what passes is copied (at commit). category validate.ALL imports every label, each
    as its own category."""
    if fmt not in ("yolo", "labelme"):
        raise UserError("格式只能是 yolo 或 labelme")
    if category != validate.ALL:
        catalog.get_category(db, category, create=True)
    if source is not None:
        source = check_source(source)
    if library_id is not None:
        row = catalog.get_library(db, library_id)
        if row["kind"] != "upload":
            raise UserError("只能导入到上传底库；登记的服务器目录由管理员维护")
    else:
        error = catalog.cat.check_name(library_name or "")
        if error:
            raise UserError(f"新底库的名称：{error}")
        if db.one("SELECT 1 FROM libraries WHERE name = ?", library_name):
            raise UserError(f"已经有名为 {library_name} 的底库")
    with db.write() as connection:
        import_id = connection.execute(
            "INSERT INTO imports (session, library_id, library_name, format, category, class_id, aliases, folder,"
            " source, status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, '', ?, 'checked', ?)",
            (session, library_id, library_name, fmt, category, class_id, dumps(aliases or {}),
             str(source) if source else None, now())).lastrowid
    if source is not None:   # nothing to save: the folder stays empty
        try:
            return check_import(db, import_id)
        except BaseException:
            with db.write() as connection:
                connection.execute("DELETE FROM imports WHERE id = ?", (import_id,))
            raise
    folder = import_folder(config, import_id)
    budget = Budget(config.upload_limit)
    try:
        _unpack(files, folder, budget)
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        with db.write() as connection:
            connection.execute("DELETE FROM imports WHERE id = ?", (import_id,))
        raise
    with db.write() as connection:
        connection.execute("UPDATE imports SET folder = ?, bytes = ? WHERE id = ?", (str(folder), budget.used, import_id))
    return check_import(db, import_id)


def _size_range(db, name):
    """The size range of a category, or the defaults it would get; None for a bad name."""
    row = db.one("SELECT min_size, max_size FROM categories WHERE name = ?", name)
    if row is not None:
        return row["min_size"], row["max_size"]
    default = catalog.cat.default_category(name)
    return default.min_size, default.max_size


def _disabled(db, name):
    row = db.one("SELECT enabled FROM categories WHERE name = ?", name)
    return f"类别 {name} 已停用，这些标注不导入（管理员可在管理页启用）" if row is not None and not row["enabled"] else None


def _report(db, row):
    refuse = None
    if row["category"] == validate.ALL:
        size_range, refuse = (lambda name: _size_range(db, name)), (lambda name: _disabled(db, name))
    else:
        category = catalog.get_category(db, row["category"], create=True)
        size_range = (category.min_size, category.max_size)
    class_id = row["class_id"] if row["format"] == "yolo" else None
    # A server folder is checked again on every report: access may have changed since.
    folder = check_source(row["source"]) if row["source"] else row["folder"]
    return validate.check_upload(folder, row["format"], row["category"], class_id,
                                 loads(row["aliases"], {}) or None, size_range, refuse)


def check_import(db, import_id, class_id=None, aliases=None):
    """Check (again, with a new class id or aliases: F-IMP-7) and store the report."""
    if get_import(db, import_id)["status"] != "checked":
        raise UserError("这次导入正在处理或已经处理过了")
    if class_id is not None or aliases is not None:
        with db.write() as connection:
            if class_id is not None:
                connection.execute("UPDATE imports SET class_id = ? WHERE id = ?", (int(class_id), import_id))
            if aliases is not None:
                connection.execute("UPDATE imports SET aliases = ? WHERE id = ?", (dumps(aliases), import_id))
    row = get_import(db, import_id)
    report = _report(db, row)
    with db.write() as connection:
        connection.execute("UPDATE imports SET summary = ?, problems = ? WHERE id = ?",
                           (dumps(report.summary()), dumps([problem.as_dict() for problem in report.problems]),
                            import_id))
    return import_dict(get_import(db, import_id))


def get_import(db, import_id):
    row = db.one("SELECT imports.*, libraries.name AS target_name FROM imports"
                 " LEFT JOIN libraries ON libraries.id = imports.library_id WHERE imports.id = ?", import_id)
    if row is None:
        raise UserError("没有这次导入")
    return row


def import_dict(row):
    return {"id": row["id"], "format": row["format"], "category": row["category"], "class_id": row["class_id"],
            "all_labels": row["category"] == validate.ALL, "source": row["source"],
            "aliases": loads(row["aliases"], {}), "library_id": row["library_id"],
            "library_name": row["library_name"], "target_name": row["target_name"],
            "status": row["status"], "summary": loads(row["summary"]),
            "problems": loads(row["problems"], []), "added": loads(row["added"]), "created_at": row["created_at"]}


def commit_import(db, config, import_id, scanner=None):
    """F-IMP-4 "只导入通过的": copy what passed into the upload library and queue a scan of the
    new files only (F-IMP-2). Returns the import as a dict."""
    row = _take_import(db, import_id, "importing")   # A second click finds it taken.
    try:
        report = _report(db, row)
        if not report.accepted:
            raise UserError("没有通过校验的缺陷可以导入")
        for name in report.summary()["classes"]:   # all labels: each becomes a category (F-CAT-4 defaults)
            catalog.get_category(db, name, create=True)
        library_id = row["library_id"]
        if library_id is None:
            # Recorded in the same transaction: a retry after an interruption uses this library.
            library_id = catalog.register_library(
                db, config, row["library_name"], "", "labelme", check_root=False, kind="upload",
                link=lambda connection, new_id: connection.execute(
                    "UPDATE imports SET library_id = ? WHERE id = ?", (new_id, import_id)))
        library_dir = config.libraries_dir / str(library_id)
        added = validate.import_accepted(report, library_dir, ledger=library_dir / ".imports" / f"{import_id}.jsonl")
        # Imported and its scan queued in one transaction: either both, or the batch is still
        # 'checked' and a discard takes back what was copied (discard_import).
        catalog.queue_scan(db, library_id, added, then=lambda connection: connection.execute(
            "UPDATE imports SET status = 'imported', library_id = ?, added = ? WHERE id = ?",
            (library_id, dumps(added), import_id)))
    except BaseException:
        with db.write() as connection:
            connection.execute("UPDATE imports SET status = 'checked' WHERE id = ?", (import_id,))
        raise
    if row["folder"]:   # a server folder (source) is never touched
        shutil.rmtree(row["folder"], ignore_errors=True)
    if scanner:
        scanner.poke()
    return import_dict(get_import(db, import_id))


def discard_import(db, config, import_id):
    """F-IMP-4 "全部放弃". An import cut short may have copied files into its library already
    (they are in its ledger): they go too, and a full rescan drops them from the cache should a
    rescan have found them meanwhile."""
    row = _take_import(db, import_id, "discarded")
    if row["folder"]:
        shutil.rmtree(row["folder"], ignore_errors=True)
    take_back(db, config, row)


def take_back(db, config, row):
    """Remove what a discarded import copied into its library before it was cut short. Its
    ledger goes last, so a restart in between does it again (recover)."""
    if row["library_id"] is None:
        return
    library_dir = config.libraries_dir / str(row["library_id"])
    ledger = library_dir / ".imports" / f"{row['id']}.jsonl"
    if not ledger.exists():
        return
    validate.remove_imported(library_dir, ledger)
    try:   # a scan that starts after the removal; one running now is not published
        catalog.queue_scan(db, row["library_id"], after_running=True)
    except UserError:   # one is waiting already (it starts after the removal), or the library is gone
        pass
    ledger.unlink(missing_ok=True)


def recover(db, config):
    """At start-up: an import a restart cut short goes back to checked, so it can be imported
    again (to the names its ledger took) or discarded (which removes what it copied). A discard
    a restart cut short (by a person or the clean-up of stale uploads) is finished: its upload
    folder goes, and what it copied into its library (its ledger is still there)."""
    with db.write() as connection:
        reset = connection.execute("UPDATE imports SET status = 'checked' WHERE status = 'importing'").rowcount
    for row in db.all("SELECT * FROM imports WHERE status = 'discarded'"):
        if row["folder"]:
            shutil.rmtree(row["folder"], ignore_errors=True)
        take_back(db, config, row)
    return reset


def _take_import(db, import_id, status):
    """Move a checked import to status in one transaction, so only one request handles it."""
    with db.write() as connection:
        taken = connection.execute("UPDATE imports SET status = ? WHERE id = ? AND status = 'checked'",
                                   (status, import_id)).rowcount
    row = get_import(db, import_id)
    if not taken:
        raise UserError("这次导入正在处理或已经处理过了")
    return row
