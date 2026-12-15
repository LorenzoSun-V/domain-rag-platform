"""Tasks: confirmation, submission, queue, progress, cancel, continue and review (PRD 5.6, 5.7, 6.2).
No torch. The model service (webapp.worker) claims queued tasks from the same tables.
"""

import hashlib
import os
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path

from defectgen import categories as cat
from defectgen import geometry, planning, tasks, tokens

from . import catalog, uploads
from .catalog import UserError
from .db import dumps, loads, now

REVIEWS = ("keep", "reject")
REJECT_REASONS = ("轮廓不贴合缺陷", "缺陷不符合描述", "看起来不真实", "其他")   # F-RES-9


def _name(value):
    if value is None:
        return ""
    if not isinstance(value, str):
        raise UserError("任务名称必须是文本")
    value = value.strip()
    if len(value) > 64 or not value.isprintable():
        raise UserError("任务名称请使用 64 个字符以内的单行文本")
    return value


def display_name(row):
    """Fallback for unnamed tasks, including tasks submitted before the name column existed."""
    method = "贴图融合" if row["method"] == "A" else "提示词生成"
    category = row["category"]
    if len(category) > 36:
        category = f"混合 {len(category.split('+'))} 类"
    return row["name"] or f"{category} {method} · {row['created_at'].replace('T', ' ')}"


def _category(db, name, create):
    try:
        return catalog.get_category(db, name, create=create)
    except UserError:
        if create or cat.check_name(name) or db.one("SELECT 1 FROM categories WHERE name = ?", name):
            raise
        return cat.default_category(name)   # A new name: defaults until the task is submitted.


def _per_image(form):
    """A list (random counts) or one count; missing, null or empty means 1, as before the
    random counts. A number given as text ("3", also "03") is read as that number."""
    value = form.get("per_image")
    if value is None or value == "":
        return 1
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return value


def _number(form, key, default, kind=int):
    value = form.get(key)
    if value in (None, ""):
        return default
    try:
        return kind(value)
    except (TypeError, ValueError):
        raise UserError(f"{key} 不是有效的数字") from None


def _mixed_parts(db, config, mix, rows, method):
    if not isinstance(mix, dict) or not isinstance(mix.get("classes"), list):
        raise UserError("请设置混合任务的类别")
    parts = []
    for spec in mix["classes"]:
        if not isinstance(spec, dict) or not isinstance(spec.get("category"), str):
            raise UserError("请填写有效的缺陷类别")
        category = _category(db, spec["category"].strip(), create=False)
        ids = spec.get("library_ids", [])
        if not isinstance(ids, list) or any(type(i) is not int or not 0 < i < 2**63 for i in ids):
            raise UserError(f"{category.name} 的参考底库无效")
        if method == "A" and not ids:
            raise UserError(f"{category.name} 至少需要一个有效的参考底库")
        paths = {}
        for i in ids:
            if i not in rows:
                rows[i] = catalog.get_library(db, i)
            row = rows[i]
            if not row["enabled"] or row["status"] != "ready" or not loads(row["counts"], {}).get(category.name):
                raise UserError(f"{category.name} 不能使用底库 {row['name']}，请刷新底库后重新选择")
            paths[catalog.library_key(i)] = str(catalog.cache_dir(config, i))
        parts.append((category, paths, spec))
    return parts


def mix_settings(job, libraries=None):
    """Return the per-class choices for the form. Never expose cache paths."""
    mix = job.get("mix")
    if not mix:
        return None
    rows = job["library_tables"] if libraries is None else libraries
    ids = {catalog.library_key(row["id"]): row["id"] for row in rows}
    classes = []
    for spec in mix["classes"]:
        entry = dict(spec)
        entry["library_ids"] = [ids[key] for key in entry.pop("libraries")]
        classes.append(entry)
    return {"mode": mix["mode"], "classes": classes}


def _prepare(db, config, session, form, create):
    method = form.get("method")
    mix = form.get("mix")
    if method not in ("A", "B"):
        raise UserError("方案只能是 A 或 B")
    prompts = form.get("prompts") or []
    if isinstance(prompts, str):
        prompts = prompts.splitlines()
    scale = form.get("scale") or [1.0, 1.0]
    # A confirmed random batch uses the exact draws shown before submission.
    seed = form.get("preview_seed")
    if seed is not None and (type(seed) is not int or not 1 <= seed < tasks.SEED_LIMIT):
        raise UserError("生成计划无效，请重新确认")
    rows = {}
    try:
        common = dict(repeats=_number(form, "repeats", 1), per_image=_per_image(form), seed=seed,
                      scale=[float(value) for value in scale], rotation=form.get("rotation") or "none",
                      steps=_number(form, "steps", None), guidance=_number(form, "guidance", 30.0, float),
                      resolution=_number(form, "resolution", 768), max_attempts=_number(form, "max_attempts", 3))
        if mix is not None:
            parts = _mixed_parts(db, config, mix, rows, method)
            if method == "B" and "scene" in form:
                common["scene"] = form["scene"]
            job, warnings = tasks.build_mixed_job(mix.get("mode"), parts, method=method, **common)
        else:
            category = _category(db, (form.get("category") or "").strip(), create)
            for library_id in form.get("library_ids") or []:
                row = catalog.get_library(db, int(library_id))
                if row["status"] != "ready" or not row["enabled"]:
                    raise UserError(f"底库 {row['name']} 现在不可用（{row['status']}）")
                rows[row["id"]] = row
            job, warnings = tasks.build_job(
                method, category, prompts=prompts, scene=form.get("scene"), ranges=form.get("ranges"),
                libraries={catalog.library_key(i): str(catalog.cache_dir(config, i)) for i in rows},
                size=form.get("size"), **common)
    except (ValueError, OverflowError, TypeError) as error:
        raise UserError(str(error)) from None
    backgrounds = uploads.usable_backgrounds(db, session, [int(value) for value in form.get("upload_ids") or []])
    return job, warnings, list(rows.values()), backgrounds


def _mixed_plan(job, images):
    """Estimate per-class counts with the same draws used by the worker."""
    try:
        if job["method"] == "A":
            return {"reuse": tasks.mixed_reuse(job, images)}
        sources = tasks.b_sources(job, tasks.load_libraries(job))
        draws = planning.category_draws(job, job["seed"], tasks.item_count(job, images))
        return {"class_counts": planning.class_counts(sources, draws),
                "references": {name: len(src.pool) if src.pool is not None else None
                               for name, src in sources.items()}}
    except (ValueError, OSError) as error:
        raise UserError(str(error)) from None


def _prompt_key(prompt):
    return " ".join(prompt.casefold().split())


_GENERIC_PROMPT = _prompt_key(cat.B_PROMPT_DEFAULT)


def prompt_report(config, method, prompts, scene=None, ranges=None):
    """F-B-1, F-B-2, F-B-3, F-B-8: what the page shows under the prompt boxes, one entry per
    prompt line: the English check, for method B the parsed geometry and the clashes with the
    ranges, and the T5 token count (method B: with the scene description) against its limit.
    Counts are None when the tokenizer cannot be read on this machine."""
    count = tokens.counter(config.model_dir)
    scene = (scene or "").strip() if method == "B" else ""
    scene_error = geometry.check_prompt(scene) if scene else None
    ranges, range_error = geometry.read_ranges(ranges) if method == "B" else ({}, None)
    lines = []
    for prompt in prompts if isinstance(prompts, list) else str(prompts or "").splitlines():
        prompt = str(prompt).strip()
        if not prompt:
            continue
        line = {"prompt": prompt, "error": geometry.check_prompt(prompt), "tokens": None}
        if method == "B" and not line["error"]:
            clash, words = geometry.range_conflicts(prompt, ranges)
            line.update(geometry=geometry.parse_geometry(prompt), clash=clash, size_words=words,
                        generic=_prompt_key(prompt) == _GENERIC_PROMPT)
        if count and not line["error"] and not scene_error:
            line["tokens"] = count(tokens.b_prompt_text(prompt, scene) if method == "B" else prompt)
        lines.append(line)
    return {"lines": lines, "scene_error": scene_error, "range_error": range_error,
            "limit": tokens.A_TOKENS if method == "A" else tokens.B_TOKENS, "counted": count is not None}


def token_warnings(config, job):
    """F-B-8: a prompt longer than the T5 limit is cut, not refused: say so before submitting."""
    if job.get("mix") and job["method"] == "B":
        warnings, seen = [], {}
        for spec in job["mix"]["classes"]:
            name = spec["category"]
            warnings.extend(f"{name}：{w}" for w in token_warnings(config, {**spec, "method": "B"}))
            for key in dict.fromkeys(_prompt_key(prompt) for prompt in spec["prompts"]):
                if key == _GENERIC_PROMPT:
                    warnings.append(f"{name} 使用了通用缺陷描述，建议写清该类别的外观特征。")
                other = seen.setdefault(key, name)
                if other != name:
                    warnings.append(f"{other} 和 {name} 的缺陷提示词相同，生成结果可能难以区分。")
        return warnings
    # Several classes can share the same edge-blending prompt. Count and warn once.
    categories = {}
    if job.get("mix"):
        for spec in job["mix"]["classes"]:
            categories.setdefault(spec["prompt"].strip(), []).append(spec["category"])
    report = prompt_report(config, job["method"], list(categories) or job["prompts"], job["scene"])
    what = "加上场景描述" if job["method"] == "B" and job["scene"] else ""
    warnings = []
    for line in report["lines"]:
        if line["tokens"] is not None and line["tokens"] > report["limit"]:
            prefix = "、".join(categories[line["prompt"]]) + "：" if categories else ""
            warnings.append(f"{prefix}提示词 {line['prompt']!r} {what}共 {line['tokens']} 个 token，"
                            f"超过上限 {report['limit']}，超出的部分会被截断（F-B-8）")
    return warnings


def preview(db, config, session, form):
    """F-JOB-1, F-JOB-10, F-A-9: what the confirmation page shows. Creates nothing."""
    name = _name(form.get("name"))
    job, warnings, rows, backgrounds = _prepare(db, config, session, form, create=False)
    images = len(backgrounds)
    total = tasks.item_count(job, images)
    counts = tasks.planned_counts(job, images)
    estimate = tasks.estimate_seconds(job, images)
    result = {
        "name": display_name({"name": name, "method": job["method"], "category": job["category"], "created_at": now()}),
        "method": job["method"], "category": job["category"], "images": images, "total": total,
        "per_image": job["per_image"], "prompts": job["prompts"],
        "scene": job["scene"] if job["method"] == "B" and not job.get("mix") else None,
        "libraries": [{"id": row["id"], "name": row["name"],
                       "count": sum(loads(row["counts"], {}).get(c, 0) for c in job["category"].split("+"))}
                      for row in rows],
        "estimate_s": estimate, "long": estimate > config.long_task_seconds,
        "warnings": warnings + token_warnings(config, job),
        "service_running": service_running(db, config),
    }
    if isinstance(job["per_image"], list):
        result.update(preview_seed=job["seed"], count_distribution=dict(Counter(counts)))
    if job.get("mix"):
        result.update(preview_seed=job["seed"], mix=mix_settings(job, rows), **_mixed_plan(job, images))
        for category, count in result.get("references", {}).items():
            if count == 0:
                result["warnings"].append(f"{category} 没有符合尺寸的参考缺陷，将使用提示词、取值范围和默认值。")
    elif job["method"] == "A":
        found = tasks.candidates(job, tasks.load_libraries(job))
        needed = sum(counts)
        result["reuse"] = {"candidates": found, "needed": needed, "reuses": max(needed - found, 0)}
        if not found:
            raise UserError(f"所选底库里没有尺寸在 {job['category_config']['min_size']}～"
                            f"{job['category_config']['max_size']} px 的 {job['category']} 缺陷")
    return result


def _sha1(path):
    digest = hashlib.sha1()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def submit(db, config, session, form):
    """F-JOB-2: store the task and move its backgrounds into the task directory. Returns its id."""
    name = _name(form.get("name"))
    job, _, rows, backgrounds = _prepare(db, config, session, form, create=True)
    images = len(backgrounds)
    if job.get("mix"):
        _mixed_plan(job, images)   # Recheck before consuming uploads, even for direct API submissions.
        for spec in job["mix"]["classes"]:
            # A server library may introduce a valid class without a category row yet.
            catalog.get_category(db, spec["category"], create=True)
    with db.write() as connection:
        order = connection.execute("SELECT COALESCE(MAX(queue_order), 0) + 1 FROM jobs").fetchone()[0]
        job_id = connection.execute(
            "INSERT INTO jobs (session, name, submitter, method, category, config, library_ids, status, queue_order,"
            " images, total, estimate_s, created_at) VALUES (?, ?, ?, ?, ?, '{}', ?, 'preparing', ?, ?, ?, ?, ?)",
            (session, name or None, (form.get("submitter") or "").strip()[:64], job["method"], job["category"],
             dumps([row["id"] for row in rows]), order, images, tasks.item_count(job, images),
             tasks.estimate_seconds(job, images), now())).lastrowid
        # Only this session's rows are deleted, so a second submit with the same uploads fails.
        found = connection.execute(
            f"DELETE FROM uploads WHERE session = ? AND id IN ({','.join('?' * images)})",
            (session, *[row["id"] for row in backgrounds])).rowcount
        if found != images:
            raise UserError("有底图已经被另一个任务用掉了，请刷新页面")
    job_dir = config.jobs_dir / str(job_id)
    moved, inputs, taken = [], [], set()
    try:
        (job_dir / "inputs").mkdir(parents=True)
        for row in backgrounds:
            source = Path(row["path"])
            original = Path(row["name"]).name
            stem, suffix = Path(original).stem, source.suffix
            name, count = uploads.sanitize(f"{stem}{suffix}"), 1
            while name in taken:
                count += 1
                name = uploads.sanitize(f"{stem}{suffix}", count)
            taken.add(name)
            target = job_dir / "inputs" / name
            os.replace(source, target)   # Same file system: a rename, even for 300 MB files.
            moved.append((target, source))
            inputs.append({"file": f"inputs/{name}", "stem": Path(original).stem, "base_image": original,
                           "base_sha1": _sha1(target)})
            uploads.thumb_path(config, row).unlink(missing_ok=True)
    except BaseException:
        for target, source in moved:
            os.replace(target, source)
        shutil.rmtree(job_dir, ignore_errors=True)
        with db.write() as connection:
            connection.execute("DELETE FROM jobs WHERE id = ?", (job_id,))
            for row in backgrounds:
                connection.execute("INSERT INTO uploads (id, session, path, name, size, width, height, error,"
                                   " created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", tuple(row))
        raise
    job["inputs"] = inputs
    # F-CAT-6: the class tables of the libraries as they are now. A library deleted and
    # registered again later must not change the IDs this task exports with by default.
    job["library_tables"] = [{"id": row["id"], "name": row["name"], "names": catalog.library_class_names(db, config, row["id"])}
                             for row in rows]
    with db.write() as connection:   # Claimable only now, with its config complete.
        connection.execute("UPDATE jobs SET config = ?, status = 'queued', input_bytes = ? WHERE id = ?",
                           (dumps(job), sum(row["size"] for row in backgrounds), job_id))
    return job_id


def recover(db, config):
    """At start-up: a submit cut short by a restart left a 'preparing' task without a usable
    config. It is removed with its folder; the user uploads the backgrounds again."""
    rows = db.all("SELECT id FROM jobs WHERE status = 'preparing'")
    for row in rows:
        shutil.rmtree(config.jobs_dir / str(row["id"]), ignore_errors=True)
    with db.write() as connection:
        connection.execute("DELETE FROM jobs WHERE status = 'preparing'")
    return len(rows)


# ---------------------------------------------------------------- reading

def service_running(db, config):
    row = db.one("SELECT status, heartbeat_at FROM service WHERE id = 1")
    if row["status"] not in ("running", "starting") or not row["heartbeat_at"]:
        return False
    age = (datetime.now() - datetime.fromisoformat(row["heartbeat_at"])).total_seconds()
    return age <= config.heartbeat_timeout


def get_job(db, job_id):
    row = db.one("SELECT * FROM jobs WHERE id = ?", job_id)
    if row is None:
        raise UserError("没有这个任务")
    return row


def can_manage(row, session, admin):
    """PRD 3: the submitting session or an admin may cancel and review."""
    return admin or row["session"] == session


def _counts(connection, job_id):
    counts = dict(connection.execute("SELECT status, COUNT(*) FROM items WHERE job_id = ? GROUP BY status",
                                     (job_id,)).fetchall())
    reviews = dict(connection.execute("SELECT review, COUNT(*) FROM items WHERE job_id = ? AND status = 'ok'"
                                      " GROUP BY review", (job_id,)).fetchall())
    seconds = connection.execute("SELECT AVG(seconds) FROM items WHERE job_id = ? AND status IN ('ok', 'failed')"
                                 " AND seconds IS NOT NULL", (job_id,)).fetchone()[0]
    return counts, reviews, seconds


def _remaining(row, counts, seconds):
    """Estimated GPU seconds left: measured time per item when there is one, else F-JOB-10."""
    left = row["total"] - counts.get("ok", 0) - counts.get("failed", 0)
    per_item = seconds if seconds else row["estimate_s"] / max(row["total"], 1)
    return max(left, 0) * per_item


def list_jobs(db, session, admin, submitter=None, category=None, status=None, limit=200, compact=False):
    """The UI sorts the full, lightweight index with the browser's Chinese natural collation.
    Keep the original list API's shape and most-recent limit for existing callers."""
    fields = "*"
    if compact:
        # One indexed lookup per job with a preview, keeping the progress scan below on
        # the covering items_status index (no reads of the full plan and result records).
        fields = ("id, name, session, submitter, method, category, status, queue_order, cancel_requested,"
                  " total, estimate_s, created_at, cleaned_at, CASE WHEN cleaned_at IS NULL THEN"
                  " (SELECT MIN(seq) FROM items WHERE job_id = jobs.id AND status = 'ok') END AS preview_seq")
    with db.read() as connection:
        rows = connection.execute(f"SELECT {fields} FROM jobs ORDER BY created_at DESC, id DESC").fetchall()
        progress = {}
        for job_id, state, count in connection.execute(
                "SELECT job_id, status, COUNT(*) FROM items GROUP BY job_id, status"):
            progress.setdefault(job_id, {})[state] = count
        timings = dict(connection.execute(
            "SELECT job_id, AVG(seconds) FROM items WHERE status IN ('ok','failed') AND job_id IN"
            " (SELECT id FROM jobs WHERE status IN ('queued','running')) GROUP BY job_id"))
    summaries = {row["id"]: (progress.get(row["id"], {}), {}, timings.get(row["id"])) for row in rows
                 if row["status"] in ("queued", "running")}
    queue = _queue(rows, summaries)
    result = []
    for row in rows:
        if (submitter and submitter not in row["submitter"]) or (category and category not in row["category"].split("+")) or \
                (status and row["status"] != status):
            continue
        counts = progress.get(row["id"], {})
        item = _summary(row, session, admin, queue.get(row["id"]), compact)
        item.update(ok=counts.get("ok", 0), failed=counts.get("failed", 0))
        if compact and row["preview_seq"] is not None:
            item["preview_seq"] = row["preview_seq"]
        result.append(item)
    return result if compact else result[:limit]


def _queue(rows, summaries):
    """{job id: (position, seconds until it starts, seconds it takes)} for running and queued tasks."""
    queue, wait = {}, 0.0
    running = [row for row in rows if row["status"] == "running"]
    queued = sorted((row for row in rows if row["status"] == "queued"), key=lambda row: row["queue_order"])
    for row in running:
        counts, _, seconds = summaries[row["id"]]
        left = _remaining(row, counts, seconds)
        queue[row["id"]] = (0, 0.0, left)
        wait += left
    for position, row in enumerate(queued, start=1):
        counts, _, seconds = summaries[row["id"]]
        left = _remaining(row, counts, seconds)   # A task stopped after an item has some done.
        queue[row["id"]] = (position, wait, left)
        wait += left
    return queue


def _summary(row, session, admin, queue, compact=False):
    data = {key: row[key] for key in ("id", "submitter", "method", "category", "status", "total",
                                      "created_at", "cleaned_at")}
    data.update(name=display_name(row), cancel_requested=bool(row["cancel_requested"]),
                can_manage=can_manage(row, session, admin), mine=row["session"] == session)
    if not compact:
        config = loads(row["config"], {})
        data.update({key: row[key] for key in ("error", "images", "estimate_s", "started_at", "finished_at")})
        data.update(per_image=config.get("per_image"), repeats=config.get("repeats"))
    if queue:
        data.update({"queue_position": queue[0], "starts_in_s": queue[1], "remaining_s": queue[2]})
    return data


def job_detail(db, config, job_id, session, admin):
    with db.read() as connection:
        rows = connection.execute("SELECT * FROM jobs WHERE status IN ('queued', 'running')").fetchall()
        summaries = {row["id"]: _counts(connection, row["id"]) for row in rows}
        row = connection.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if row is None:
            raise UserError("没有这个任务")
        counts, reviews, seconds = summaries.get(job_id) or _counts(connection, job_id)
        exports = connection.execute("SELECT * FROM exports WHERE job_id = ? ORDER BY id DESC", (job_id,)).fetchall()
    data = _summary(row, session, admin, _queue(rows, summaries).get(job_id))
    job = loads(row["config"], {})
    names = {catalog.library_key(r["id"]): r["name"] for r in db.all("SELECT id, name FROM libraries")}
    names.update({catalog.library_key(r["id"]): r["name"] for r in job.get("library_tables", [])})
    data.update({
        "ok": counts.get("ok", 0), "failed": counts.get("failed", 0),
        "pending": row["total"] - counts.get("ok", 0) - counts.get("failed", 0),
        "planned": row["plan"] is not None, "reviews": reviews,
        "remaining_s": _remaining(row, counts, seconds) if row["status"] in ("queued", "running") else 0,
        "service_running": service_running(db, config),
        "plan": loads(row["plan"]),
        "settings": {key: job.get(key) for key in ("prompts", "scene", "ranges", "scale", "rotation", "steps", "size",
                                                   "guidance", "resolution", "max_attempts", "repeats",
                                                   "per_image", "seed")},
        "libraries": [{"key": key, "name": names.get(key, "已删除的底库")} for key in job.get("libraries", {})],
        "exports": [{key: export[key] for key in export.keys()} for export in exports],
    })
    if job.get("mix"):
        data["settings"]["mix"] = mix_settings(job)
    return data


def items(db, job_id):
    """Every result item of a task, compact, in plan order (F-RES-2, F-RES-7)."""
    result = []
    for row in db.all("SELECT * FROM items WHERE job_id = ? ORDER BY seq", job_id):
        record, plan = loads(row["record"], {}), loads(row["plan"])
        result.append({
            "seq": row["seq"], "name": row["name"], "status": row["status"], "reason": row["reason"],
            "review": row["review"], "review_reason": row["review_reason"], "flagged": bool(row["flagged"]),
            "note": record.get("note") or plan.get("note"), "seconds": row["seconds"],
            "classes": record.get("classes"),
            "defects": len([d for d in record.get("defects", []) if d.get("drawn", True)]) if record else
            len(plan.get("defects", [])),
        })
    return result


def item_row(db, job_id, seq):
    row = db.one("SELECT * FROM items WHERE job_id = ? AND seq = ?", job_id, seq)
    if row is None:
        raise UserError("没有这个结果项")
    return row


def item_detail(db, config, job_id, seq):
    """F-RES-3, F-RES-4: the item with its record and the label polygons."""
    row = item_row(db, job_id, seq)
    record, plan = loads(row["record"], {}), loads(row["plan"])
    polygons, size = [], None
    if row["status"] == "ok" and record.get("label"):
        label_path = config.jobs_dir / str(job_id) / record["label"]
        if label_path.is_file():
            label = loads(label_path.read_text(encoding="utf-8"))
            polygons = [defect["polygon"] for defect in label["defects"]]
            size = [label["width"], label["height"]]
    return {"seq": row["seq"], "name": row["name"], "status": row["status"], "reason": row["reason"],
            "review": row["review"], "review_reason": row["review_reason"], "flagged": bool(row["flagged"]),
            "record": record, "plan": plan, "polygons": polygons, "size": size}


# ---------------------------------------------------------------- changes

def _check_manage(row, session, admin):
    if not can_manage(row, session, admin):
        raise UserError("只有提交这个任务的浏览器或管理员可以这样做")


def rename(db, job_id, session, admin, value):
    name = _name(value)
    if not name:
        raise UserError("请输入任务名称")
    with db.write() as connection:
        row = connection.execute("SELECT session FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if row is None:
            raise UserError("没有这个任务")
        _check_manage(row, session, admin)
        connection.execute("UPDATE jobs SET name = ? WHERE id = ?", (name, job_id))
    return name


def cancel(db, job_id, session, admin):
    """F-JOB-7: a queued task stops at once; a running one after the current item."""
    with db.write() as connection:
        row = connection.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if row is None:
            raise UserError("没有这个任务")
        _check_manage(row, session, admin)
        if row["status"] == "queued":
            connection.execute("UPDATE jobs SET status = 'cancelled', finished_at = ? WHERE id = ? AND status = 'queued'",
                               (now(), job_id))
        elif row["status"] == "running":
            connection.execute("UPDATE jobs SET cancel_requested = 1 WHERE id = ?", (job_id,))
        else:
            raise UserError("任务已经结束，不能取消")


def resume(db, job_id, session, admin):
    """继续生成 (F-JOB-11, F-ADM-8): a failed task goes to the end of the queue and only does
    the items without a result."""
    with db.write() as connection:
        row = connection.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if row is None:
            raise UserError("没有这个任务")
        _check_manage(row, session, admin)
        if row["status"] != "failed":
            raise UserError("只有失败的任务可以继续生成")
        if row["cleaned_at"]:
            raise UserError("这个任务的数据已经清理，不能继续生成")
        order = connection.execute("SELECT COALESCE(MAX(queue_order), 0) + 1 FROM jobs").fetchone()[0]
        connection.execute("UPDATE items SET status = 'pending' WHERE job_id = ? AND status = 'running'", (job_id,))
        connection.execute("UPDATE jobs SET status = 'queued', queue_order = ?, error = NULL, cancel_requested = 0,"
                           " finished_at = NULL WHERE id = ?", (order, job_id))


def review(db, job_id, session, admin, review_status, seqs=None, only_unreviewed=False, reason=None):
    """F-RES-5, F-RES-6, F-RES-9: mark successful items keep or reject. seqs None = every item
    (with only_unreviewed: the "全部标为保留" button). Returns the number changed."""
    if review_status not in REVIEWS:
        raise UserError("复核结果只能是保留或剔除")
    if review_status == "reject" and reason and reason not in REJECT_REASONS:
        raise UserError(f"剔除原因只能是：{'、'.join(REJECT_REASONS)}")
    with db.write() as connection:
        row = connection.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if row is None:
            raise UserError("没有这个任务")
        _check_manage(row, session, admin)
        if row["cleaned_at"]:
            raise UserError("这个任务的数据已经清理")
        sql = "UPDATE items SET review = ?, review_reason = ?, reviewed_at = ? WHERE job_id = ? AND status = 'ok'"
        args = [review_status, reason if review_status == "reject" else None, now(), job_id]
        if only_unreviewed:
            sql += " AND review = 'unreviewed'"
        if seqs is not None:
            seqs = [int(seq) for seq in seqs]
            if not seqs:
                return 0
            sql += f" AND seq IN ({','.join('?' * len(seqs))})"
            args += seqs
        return connection.execute(sql, args).rowcount
