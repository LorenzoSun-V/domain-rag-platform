"""The web service (PRD 9.1): FastAPI, plain HTML and JS pages, JSON API. Never imports torch.

    DEFECTGEN_CONFIG=/path/to/config.json python -m webapp.app            # port 28765
"""

from contextlib import asynccontextmanager, contextmanager
from datetime import datetime, timedelta
import hmac
import secrets
import shutil
import sys
import threading
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from defectgen import library, validate

from . import catalog, config as config_module, exports, jobs, service, storage, uploads
from .catalog import UserError
from .db import Database, loads, now

STATIC = Path(__file__).parent / "static"
SESSION_COOKIE, ADMIN_COOKIE = "dg_session", "dg_admin"
SESSION_DAYS, ADMIN_HOURS = 30, 12
PAGES = {"/": "index.html", "/new": "new.html", "/libraries": "libraries.html", "/admin": "admin.html"}


class Forbidden(Exception):
    pass


class _Download(StreamingResponse):
    """A ZIP download whose export record is settled however the response ends: finished,
    client gone, or an error while streaming (F-EXP-10, 6.4 rule 4)."""

    def __init__(self, content, settle, **kwargs):
        super().__init__(content, **kwargs)
        self.settle = settle

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:   # synchronous on purpose: an await here would be cancelled with the response
            self.settle()


def create_app(config=None, background=True):
    config = config or config_module.load()
    config.ensure_dirs()
    library.LOCK_DIR = config.lock_dir
    # Multipart bodies spool to the process temp dir: set TMPDIR to a data disk when deploying.
    (config.data_root / "tmp").mkdir(parents=True, exist_ok=True)
    db = Database(config.db_path)
    db.init()
    catalog.seed(db, config)
    exports.recover(db)
    jobs.recover(db, config)
    storage.recover(db)          # first: a cut-short clean-up puts back what is still there,
    uploads.recover(db, config)  # then discards cut short are finished
    scanner = catalog.Scanner(db, config)
    stop_monitor = threading.Event()

    def monitor():
        while not stop_monitor.wait(5):
            try:
                service.check(db, config)
            except Exception as error:   # Keep watching; the next round may succeed.
                print(f"模型服务状态检查失败：{error}", flush=True)

    @asynccontextmanager
    async def lifespan(app):
        if background:
            scanner.start()
            threading.Thread(target=monitor, name="service-monitor", daemon=True).start()
        yield
        scanner.stop()
        stop_monitor.set()

    app = FastAPI(title="工业缺陷图生成平台", lifespan=lifespan, docs_url=None, redoc_url=None)
    app.state.db, app.state.config, app.state.scanner = db, config, scanner
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    # ------------------------------------------------------------ sessions (PRD 3)

    @app.middleware("http")
    async def sessions(request: Request, call_next):
        token = request.cookies.get(SESSION_COOKIE)
        fresh = not token or len(token) < 20
        if fresh:
            token = secrets.token_urlsafe(24)
        request.state.session = token
        admin_token = request.cookies.get(ADMIN_COOKIE)
        request.state.admin = bool(admin_token) and db.one(
            "SELECT 1 FROM admin_sessions WHERE token = ? AND expires_at > ?", admin_token, now()) is not None
        if request.url.path.startswith("/api/admin/") and request.url.path != "/api/admin/login" \
                and not request.state.admin:
            response = JSONResponse({"error": "需要管理员登录"}, status_code=403)
        else:
            response = await call_next(request)
        if request.url.path.startswith("/static/"):
            # HTML always revalidates. Revalidate its JS and CSS too to avoid mixing releases.
            response.headers["Cache-Control"] = "no-cache"
        if fresh:
            response.set_cookie(SESSION_COOKIE, token, max_age=SESSION_DAYS * 86400, httponly=True, samesite="lax")
        return response

    @app.exception_handler(UserError)
    async def user_error(request, error):
        return JSONResponse({"error": str(error)}, status_code=400)

    @app.exception_handler(Forbidden)
    async def forbidden(request, error):
        return JSONResponse({"error": str(error) or "没有权限"}, status_code=403)

    def session(request):
        return request.state.session

    def admin(request):
        return request.state.admin

    # ------------------------------------------------------------ pages

    for path, name in PAGES.items():
        app.add_api_route(path, _page(name), methods=["GET"], include_in_schema=False)
    app.add_api_route("/jobs/{job_id}", _page("job.html"), methods=["GET"], include_in_schema=False)
    app.add_api_route("/libraries/{library_id}", _page("library.html"), methods=["GET"], include_in_schema=False)
    app.add_api_route("/imports/{import_id}", _page("import.html"), methods=["GET"], include_in_schema=False)

    # ------------------------------------------------------------ me, admin login

    @app.get("/api/me")
    def me(request: Request):
        state = service.status(db, config)
        # Everyone sees whether the model service runs; the PID, command line and messages
        # (which may carry the end of its log) stay on the admin page.
        return {"admin": admin(request), "service": {key: state[key] for key in ("status", "fake", "job_id")},
                "service_running": jobs.service_running(db, config), "mixed_a": True, "mixed_b": True,
                "export_root": str(config.export_root) if config.export_root else None}

    @app.post("/api/admin/login")
    def login(body: dict):
        try:
            password = config.admin_password()
        except PermissionError as error:
            raise UserError(str(error)) from None
        if not password:
            raise UserError("没有配置管理员密码（环境变量 DEFECTGEN_ADMIN_PASSWORD 或权限 600 的密码文件）")
        if not hmac.compare_digest(str(body.get("password", "")).encode(), password.encode()):
            raise Forbidden("密码不对")
        token = secrets.token_urlsafe(32)
        expires = (datetime.now() + timedelta(hours=ADMIN_HOURS)).isoformat(timespec="seconds")
        with db.write() as connection:
            connection.execute("DELETE FROM admin_sessions WHERE expires_at < ?", (now(),))
            connection.execute("INSERT INTO admin_sessions (token, expires_at) VALUES (?, ?)", (token, expires))
        response = JSONResponse({"ok": True})
        response.set_cookie(ADMIN_COOKIE, token, max_age=ADMIN_HOURS * 3600, httponly=True, samesite="lax")
        return response

    @app.post("/api/admin/logout")
    def logout(request: Request):
        with db.write() as connection:
            connection.execute("DELETE FROM admin_sessions WHERE token = ?", (request.cookies.get(ADMIN_COOKIE),))
        response = JSONResponse({"ok": True})
        response.delete_cookie(ADMIN_COOKIE)
        return response

    # ------------------------------------------------------------ categories and class tables

    @app.get("/api/categories")
    def categories(request: Request, all: bool = False):
        return catalog.list_categories(db, include_disabled=all and admin(request))

    @app.post("/api/admin/categories/{name}")
    def update_category(name: str, body: dict):
        catalog.update_category(db, name, body)
        return {"ok": True}

    @app.get("/api/class-tables")
    def class_tables():
        return catalog.list_class_tables(db)

    @app.post("/api/admin/class-tables")
    def add_class_table(body: dict):
        catalog.add_class_table(db, body.get("name", ""), body.get("text", ""))
        return {"ok": True}

    @app.delete("/api/admin/class-tables/{table_id}")
    def delete_class_table(table_id: int):
        catalog.delete_class_table(db, table_id)
        return {"ok": True}

    @app.post("/api/prompts/check")
    def check_prompts(body: dict):
        """F-B-1, F-B-2, F-B-3, F-B-8: the live check under the prompt boxes."""
        method = body.get("method") if body.get("method") in ("A", "B") else "B"
        return jobs.prompt_report(config, method, body.get("prompts") or [], body.get("scene"), body.get("ranges"))

    # ------------------------------------------------------------ libraries (5.2)

    @app.get("/api/libraries")
    def libraries(request: Request, category: str = None, all: bool = False, mix: bool = False):
        if mix:
            return catalog.mix_libraries(db)
        return catalog.list_libraries(db, category, include_disabled=all and admin(request))

    @app.get("/api/libraries/{library_id}")
    def library_detail(library_id: int):
        row = catalog.get_library(db, library_id)
        return catalog.library_dict(row) | {"problems": catalog.report_problems(row),
                                           "class_names": catalog.library_class_names(db, config, library_id)}

    @app.get("/api/libraries/{library_id}/defects")
    def library_defects(library_id: int, category: str = None, offset: int = 0, limit: int = 60,
                        min_size: int = None, max_size: int = None):
        row = catalog.get_library(db, library_id)
        return catalog.defects(config, row, category, offset, min(limit, 200), min_size, max_size)

    @app.get("/files/libraries/{library_id}/{kind}/{crop_id}")
    def library_file(library_id: int, kind: str, crop_id: str):
        row = catalog.get_library(db, library_id)
        record = catalog.find_defect(config, row, crop_id)   # crop_id must be in the index: no free paths
        cache = catalog.cache_dir(config, library_id)
        if kind == "thumb":
            return FileResponse(cache / "thumbs" / f"{record['crop_id']}.jpg")
        if kind == "crop":
            return FileResponse(cache / "crops" / f"{record['crop_id']}.png")
        if kind == "source":
            path = catalog.source_image(config, row, record)
            if path is None:
                return JSONResponse({"error": "原图不可用"}, status_code=404)
            return _image_response(path)
        raise UserError("未知的文件类型")

    @app.post("/api/admin/libraries")
    def register_library(body: dict):
        table = body.get("class_table") or None
        if isinstance(table, str) and table.strip():
            from defectgen.labels import read_class_table
            try:
                table = read_class_table(table)
            except ValueError as error:
                raise UserError(str(error)) from None
        library_id = catalog.register_library(
            db, config, (body.get("name") or "").strip(), (body.get("root") or "").strip(), body.get("format"),
            body.get("subdirs") or [], table or None, body.get("aliases") or None)
        scanner.poke()
        return {"id": library_id}

    @app.post("/api/admin/libraries/{library_id}/rescan")
    def rescan(library_id: int):
        catalog.queue_scan(db, library_id)
        scanner.poke()
        return {"ok": True}

    @app.post("/api/admin/libraries/{library_id}/enabled")
    def library_enabled(library_id: int, body: dict):
        catalog.set_library_enabled(db, library_id, bool(body.get("enabled")))
        return {"ok": True}

    @app.delete("/api/admin/libraries/{library_id}")
    def delete_library(library_id: int):
        catalog.delete_library(db, config, library_id)
        return {"ok": True}

    # ------------------------------------------------------------ imports (5.2.3)

    @app.post("/api/imports")
    def create_import(request: Request, files: list[UploadFile] = File(None), format: str = Form(...),
                      category: str = Form(""), class_id: str = Form(""), aliases: str = Form(""),
                      library_id: str = Form(""), library_name: str = Form(""), source: str = Form(""),
                      all_labels: str = Form("")):
        """Uploaded files, or a server folder (source) checked in place. all_labels=1 takes
        every label as its own category instead of one category."""
        category = validate.ALL if all_labels in ("1", "true") else category.strip()
        if category != validate.ALL and not category:
            raise UserError("请选择或输入归属类别")
        arguments = (format, category, _integer(class_id, "class id"), _aliases(aliases),
                     _integer(library_id, "底库"), library_name.strip() or None)
        if source.strip():
            return uploads.create_import(db, config, session(request), [], *arguments, source=source)
        if not files:
            raise UserError("请选择要上传的文件，或填服务器路径")
        with _saved_uploads(config, files) as saved:
            return uploads.create_import(db, config, session(request), saved, *arguments)

    def _own_import(request, import_id):
        row = uploads.get_import(db, import_id)
        if row["session"] != session(request) and not admin(request):
            raise Forbidden("这次导入属于另一个浏览器")
        return row

    @app.get("/api/imports/{import_id}")
    def get_import(request: Request, import_id: int):
        return uploads.import_dict(_own_import(request, import_id))

    @app.post("/api/imports/{import_id}/check")
    def recheck_import(request: Request, import_id: int, body: dict):
        _own_import(request, import_id)
        class_id = body.get("class_id")
        return uploads.check_import(db, import_id, _integer(class_id, "class id"),
                                    _aliases(body["aliases"]) if "aliases" in body else None)

    @app.post("/api/imports/{import_id}/commit")
    def commit_import(request: Request, import_id: int):
        _own_import(request, import_id)
        return uploads.commit_import(db, config, import_id, scanner)

    @app.post("/api/imports/{import_id}/discard")
    def discard_import(request: Request, import_id: int):
        _own_import(request, import_id)
        uploads.discard_import(db, config, import_id)
        return {"ok": True}

    # ------------------------------------------------------------ backgrounds (5.3)

    @app.post("/api/backgrounds")
    def add_backgrounds(request: Request, files: list[UploadFile] = File(None), source: str = Form("")):
        """Uploaded files, or the images of a server folder (source), copied in."""
        if source.strip():
            return uploads.add_server_backgrounds(db, config, session(request), source)
        if not files:
            raise UserError("请选择要上传的图片，或填服务器路径")
        with _saved_uploads(config, files) as saved:
            return uploads.add_backgrounds(db, config, session(request), saved)

    @app.get("/api/backgrounds")
    def list_backgrounds(request: Request):
        return uploads.list_backgrounds(db, session(request))

    @app.delete("/api/backgrounds")
    def delete_all_backgrounds(request: Request):
        return {"deleted": uploads.delete_backgrounds(db, config, session(request))}

    @app.delete("/api/backgrounds/{upload_id}")
    def delete_background(request: Request, upload_id: int):
        return {"deleted": uploads.delete_backgrounds(db, config, session(request), [upload_id])}

    @app.get("/files/backgrounds/{upload_id}")
    def background_image(request: Request, upload_id: int, original: bool = False):
        row = db.one("SELECT * FROM uploads WHERE id = ? AND session = ?", upload_id, session(request))
        if row is None or row["error"]:
            return Response(status_code=404)
        path = Path(row["path"]) if original else uploads.thumb_path(config, row)
        if not path.is_file():
            return Response(status_code=404)
        response = _image_response(path) if original else FileResponse(path)
        response.headers["Cache-Control"] = "private, no-cache"
        return response

    # ------------------------------------------------------------ tasks (5.6, 5.7)

    @app.post("/api/jobs/preview")
    def preview(request: Request, body: dict):
        return jobs.preview(db, config, session(request), body)

    @app.post("/api/jobs")
    def submit(request: Request, body: dict):
        return {"id": jobs.submit(db, config, session(request), body)}

    @app.get("/api/jobs")
    def list_jobs(request: Request, submitter: str = None, category: str = None, status: str = None,
                  compact: bool = False):
        return jobs.list_jobs(db, session(request), admin(request), submitter, category, status, compact=compact)

    @app.get("/api/jobs/{job_id}")
    def job(request: Request, job_id: int):
        return jobs.job_detail(db, config, job_id, session(request), admin(request))

    @app.post("/api/jobs/{job_id}/rename")
    def rename(request: Request, job_id: int, body: dict):
        return {"name": jobs.rename(db, job_id, session(request), admin(request), body.get("name"))}

    @app.get("/api/jobs/{job_id}/copy")
    def copy_job(job_id: int):
        """F-JOB-9: the settings of a task, to fill in the submit page."""
        row = jobs.get_job(db, job_id)
        if row["status"] == "preparing":
            raise UserError("任务正在准备底图，请稍后再复制。")
        job = loads(row["config"])
        try:
            mix = jobs.mix_settings(job)
        except (KeyError, TypeError, ValueError) as error:
            raise UserError("原任务的混合配置不完整，无法复制。") from error
        if mix and len(mix["classes"]) < 2:
            raise UserError("原任务的混合配置不完整，无法复制。")
        size = None if mix else job.get("size")
        if not mix and not size:
            # Tasks created before per-job size overrides kept the range in category_config.
            category = job.get("category_config") or {}
            if "min_size" not in category or "max_size" not in category:
                raise UserError("原任务的参数不完整，无法复制。")
            size = [category["min_size"], category["max_size"]]
        return {"name": jobs.display_name(row), "method": row["method"], "category": row["category"],
                "library_ids": loads(row["library_ids"]),
                **{key: job.get(key) for key in ("prompts", "scene", "ranges", "repeats", "per_image", "scale",
                                                 "rotation", "steps", "guidance", "resolution", "max_attempts")},
                "mix": mix, "size": size,
                "submitter": row["submitter"]}

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel(request: Request, job_id: int):
        jobs.cancel(db, job_id, session(request), admin(request))
        return {"ok": True}

    @app.post("/api/jobs/{job_id}/resume")
    def resume(request: Request, job_id: int):
        jobs.resume(db, job_id, session(request), admin(request))
        return {"ok": True}

    @app.get("/api/jobs/{job_id}/items")
    def items(job_id: int):
        return jobs.items(db, job_id)

    @app.get("/api/jobs/{job_id}/items/{seq}")
    def item(job_id: int, seq: int):
        return jobs.item_detail(db, config, job_id, seq)

    @app.post("/api/jobs/{job_id}/review")
    def review(request: Request, job_id: int, body: dict):
        changed = jobs.review(db, job_id, session(request), admin(request), body.get("review"), body.get("seqs"),
                              bool(body.get("only_unreviewed")), body.get("reason") or None)
        if changed:   # F-RES-9: the reasons go into the task's manifest.jsonl, which outlives a clean-up
            try:
                storage.rebuild_manifest(db, config, job_id)
            except OSError as error:   # the database has it; a clean-up rebuilds the file anyway
                print(f"任务 {job_id} 的来源清单没写成：{error}", file=sys.stderr, flush=True)
        return {"changed": changed}

    @app.get("/files/jobs/{job_id}/items/{seq}/{kind}")
    def item_file(job_id: int, seq: int, kind: str):
        row = jobs.item_row(db, job_id, seq)
        if jobs.get_job(db, job_id)["cleaned_at"]:   # F-DATA-3
            return Response(status_code=404)
        record, plan = loads(row["record"], {}), loads(row["plan"])
        job_dir = config.jobs_dir / str(job_id)
        relative = {"image": record.get("image"), "preview": record.get("preview"),
                    "background": plan.get("background")}.get(kind)
        if not relative:
            return Response(status_code=404)
        path = job_dir / relative
        if not path.resolve().is_relative_to(job_dir.resolve()) or not path.is_file():
            return Response(status_code=404)
        return _image_response(path)

    # ------------------------------------------------------------ export (5.8)

    @app.get("/api/jobs/{job_id}/export")
    def export_summary(job_id: int):
        return exports.summary(db, job_id)

    @app.post("/api/jobs/{job_id}/export/download")
    def export_download(job_id: int, format: str = Form(...), table_kind: str = Form(""), table_id: str = Form(""),
                        table_text: str = Form("")):
        choice = {"kind": table_kind, "id": table_id or -1, "text": table_text}
        name, stream, settle = exports.download(db, config, job_id, format, choice)
        return _Download(stream, settle, media_type="application/zip",
                         headers={"Content-Disposition": f'attachment; filename="{name}"'})

    @app.post("/api/jobs/{job_id}/export/save")
    def export_save(job_id: int, body: dict):
        return {"id": exports.save(db, config, job_id, body.get("format"), body.get("table"), body.get("subpath"))}

    @app.get("/api/exports/{export_id}")
    def export_status(export_id: int):
        return exports.get_export(db, export_id)

    # ------------------------------------------------------------ model service (5.9, 6.1)

    @app.get("/api/admin/service")
    def service_status():
        state = service.status(db, config)
        if state["job_id"]:
            current = db.one("SELECT name, category, method, created_at FROM jobs WHERE id = ?", state["job_id"])
            state["job_name"] = jobs.display_name(current) if current else None
        return state

    @app.post("/api/admin/service/stop")
    def service_stop(body: dict):
        service.request_stop(db, body.get("mode"))
        return {"ok": True}

    @app.get("/api/admin/gpus")
    def gpu_list():
        return service.gpus(db, config)

    @app.post("/api/admin/service/start")
    def service_start(body: dict):
        return service.start(db, config, body.get("gpu_uuid"), confirm=bool(body.get("confirm")))

    @app.post("/api/admin/service/force-stop")
    def service_force_stop():
        row = db.one("SELECT status FROM service WHERE id = 1")
        if row["status"] == "starting":   # F-ADM-11
            service.force_stop(db, config, "已取消启动", task_reason="被强制停止")
        else:
            service.force_stop(db, config)
        return {"ok": True}

    # ------------------------------------------------------------ disk usage and clean-up (5.10)

    @app.get("/api/admin/storage")
    def storage_usage():
        return storage.usage(db, config)

    @app.get("/api/admin/storage/candidates")
    def clean_candidates(start: str, end: str):
        return storage.candidates(db, start, end)

    @app.post("/api/admin/storage/clean")
    def clean_jobs(body: dict):
        return storage.clean_jobs(db, config, body.get("job_ids"))

    @app.post("/api/admin/storage/cleanups/{cleanup_id}/retry")
    def clean_retry(cleanup_id: int):
        storage.retry(db, config, cleanup_id)
        return {"ok": True}

    @app.get("/api/admin/storage/uploads")
    def stale_uploads():
        return storage.pending_uploads(db)

    @app.post("/api/admin/storage/uploads/clean")
    def clean_uploads():
        return storage.clean_uploads(db, config)

    @app.get("/api/admin/service/log")
    def service_log(lines: int = 200):
        return {"text": service.log_tail(config, max(1, min(lines, 2000)))}

    return app


def _page(name):
    def page():
        return FileResponse(STATIC / name, headers={"Cache-Control": "no-cache"})
    return page


BROWSER_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}


def _image_response(path):
    """Browsers show png, jpg and webp; bmp and tif are converted to png on the fly."""
    suffix = Path(path).suffix.lower()
    if suffix in BROWSER_TYPES:
        return FileResponse(path, media_type=BROWSER_TYPES[suffix])
    import io
    from PIL import Image
    with Image.open(path) as image:
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, format="PNG", compress_level=1)
    # Converted on every request: let the browser keep it while paging through results.
    return Response(buffer.getvalue(), media_type="image/png", headers={"Cache-Control": "private, max-age=3600"})


@contextmanager
def _saved_uploads(config, files):
    """Uploaded files copied out of the request into a temporary folder under the data root,
    removed afterwards (the upload functions move what they keep)."""
    folder = config.data_root / "tmp" / f"upload_{uuid.uuid4().hex}"
    folder.mkdir(parents=True)
    try:
        saved, budget = [], uploads.Budget(config.upload_limit)
        for number, upload in enumerate(files):
            target = folder / f"{number:05d}"
            with open(target, "wb") as stream:
                for block in iter(lambda: upload.file.read(1 << 20), b""):
                    budget.take(len(block))
                    stream.write(block)
            saved.append((target, upload.filename or f"file_{number}"))
        yield saved
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def _integer(value, what):
    """An optional whole number from a form or JSON field; empty means None."""
    if value is None or str(value).strip() == "":
        return None
    try:
        return int(str(value).strip())
    except ValueError:
        raise UserError(f"{what}要填整数，收到的是 {value!r}") from None


def _aliases(text):
    """"脏污=Dirty, dirty=Dirty" or a dict -> {label: category}."""
    if isinstance(text, dict):
        return text
    result = {}
    for part in str(text or "").replace("，", ",").split(","):
        if "=" in part:
            key, value = part.split("=", 1)
            if key.strip() and value.strip():
                result[key.strip()] = value.strip()
    return result


def main():
    import uvicorn

    config = config_module.load()
    uvicorn.run(create_app(config), host="0.0.0.0", port=config.port, log_level="info")


if __name__ == "__main__":
    main()
