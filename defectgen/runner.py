"""Run a planned task (PRD F-JOB-6, F-JOB-11, F-JOB-13, 7.1, 7.4).

Renders every plan item that has no record in manifest.jsonl yet, so an interrupted task resumes
where it stopped and never writes a name twice. A failed item is recorded with its reason and the
run goes on; CUDA running out of memory stops the whole run instead (F-JOB-13).
"""

import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from . import labels, pipeline
from .manifest import append_manifest, read_manifest
from .patches import transform_patch
from .planning import prompt_texts
from .render import render_a, render_b

PNG_LEVEL = 1        # M1: about half the save time of the default level 6, files 12-20 % larger.
PREVIEW_SIZE = 256
OOM_MARKERS = ("CUDA out of memory", "CUDA error: out of memory", "CUBLAS_STATUS_ALLOC_FAILED")


class OutOfMemory(RuntimeError):
    """CUDA ran out of memory. The process should exit to release the GPU (F-JOB-13)."""


def is_out_of_memory(error):
    try:
        import torch
        if isinstance(error, torch.cuda.OutOfMemoryError):
            return True
    except ImportError:
        pass
    return isinstance(error, RuntimeError) and any(marker in str(error) for marker in OOM_MARKERS)


def save_png(image, path):
    temporary = path.with_name(path.name + ".tmp")
    image.save(temporary, format="PNG", compress_level=PNG_LEVEL)
    temporary.replace(path)


def save_preview(image, polygons, path):
    """Zoomed view of the first defect with every outline drawn (F-RES-2)."""
    points = np.asarray(polygons[0], dtype=float)
    low, high = points.min(axis=0), points.max(axis=0)
    side = int(min(max(96, 3 * float((high - low).max())), image.width, image.height))
    left = int(np.clip((low[0] + high[0] - side) / 2, 0, image.width - side))
    top = int(np.clip((low[1] + high[1] - side) / 2, 0, image.height - side))
    view = image.crop((left, top, left + side, top + side)).resize((PREVIEW_SIZE, PREVIEW_SIZE),
                                                                   Image.Resampling.LANCZOS)
    draw, scale = ImageDraw.Draw(view), PREVIEW_SIZE / side
    for polygon in polygons:
        outline = [((x - left) * scale, (y - top) * scale) for x, y in polygon]
        draw.line(outline + outline[:1], fill=(0, 255, 0), width=1)
    temporary = path.with_name(path.name + ".tmp")
    view.save(temporary, format="JPEG", quality=90)
    temporary.replace(path)


def _patch_loader(job_dir):
    crops = {}

    def load(defect):
        if defect["crop"] not in crops:
            with Image.open(Path(job_dir) / defect["crop"]) as crop:
                crops[defect["crop"]] = crop.convert("RGBA")
        patch, moved = transform_patch(crops[defect["crop"]], defect["points"], defect["scale"], defect["rotation"])
        if not np.allclose(moved + defect["position_xy"], defect["polygon_xy"], atol=1e-6):
            raise ValueError("缺陷块变换后的多边形和计划不一致")
        return patch

    return load


def _render(job_dir, generator, embeds, plan, item, load_patch):
    """Return (image or None, defect records, reason when nothing was drawn)."""
    with Image.open(Path(job_dir) / item["background"]) as image:
        background = image.convert("RGB")
    if plan["method"] == "A":
        image, details = render_a(generator, embeds, background, item, load_patch)
        defects = [{key: defect[key] for key in ("reference", "position_xy", "scale", "rotation", "reused")}
                   | {"polygon_xy": info["polygon_xy"], "roi_xyxy": info["roi_xyxy"]}
                   for defect, info in zip(item["defects"], details)]
        return image, defects, None
    image, details = render_b(generator, embeds, background, item)
    defects = []
    for defect, info in zip(item["defects"], details):
        entry = {key: defect[key] for key in ("prompt", "scene", "target", "geometry_reference", "seed")}
        entry.update(info)
        defects.append(entry)
    attempts = item["params"]["max_attempts"]
    return image, defects, None if image is not None else f"每个缺陷都尝试了 {attempts} 次，没有画出缺陷"


def render_item(job_dir, generator, embeds, plan, item, sources=None, load_patch=None, render=None):
    """Render one plan item, write its files and return its manifest record.

    render replaces _render with the same signature; the fake model service of the web platform
    uses it to draw without FLUX while files and records are written exactly as here.
    """
    job_dir, started = Path(job_dir), time.perf_counter()
    source = (sources or {}).get(item["background"], {})
    record = {"id": item["name"], "class": plan["category"], "method": plan["method"], "seed": item["seed"],
              "steps": item["steps"] if plan["method"] == "A" else item["params"]["steps"],
              "base_image": source.get("base_image"), "base_sha1": source.get("base_sha1")}
    if "requested_classes" in item:
        del record["class"]
        record["classes"] = list(dict.fromkeys(item["requested_classes"]))
    if item.get("error"):
        return {**record, "status": "failed", "reason": item["error"], "defects": []}
    try:
        image, defects, reason = (render or _render)(job_dir, generator, embeds, plan, item,
                                                     load_patch or _patch_loader(job_dir))
        if "requested_classes" in item:
            if [d["class"] for d in item["defects"]] != item["requested_classes"]:
                raise ValueError("混合任务的缺陷类别或数量与计划不一致")
            if len(defects) > len(item["defects"]):
                raise ValueError("生成的缺陷数量超出计划")
            for planned, actual in zip(item["defects"], defects):
                keys = ("class", "prompt", "radius") if plan["method"] == "A" else ("class", "prompt", "scene")
                actual.update({key: planned[key] for key in keys})
            missing = [name for i, name in enumerate(item["requested_classes"])
                       if i >= len(defects) or not defects[i].get("drawn", True)]
            if missing:
                image = None
                reason = f"{missing[0]} 未成功生成，未保留不完整的混合图"
    except Exception as error:
        if is_out_of_memory(error):
            raise OutOfMemory(str(error)) from error
        return {**record, "status": "failed", "reason": f"生成出错：{type(error).__name__}: {error}",
                "defects": [], "seconds": round(time.perf_counter() - started, 2)}
    if image is None:
        return {**record, "status": "failed", "reason": reason, "defects": defects,
                "seconds": round(time.perf_counter() - started, 2)}

    drawn = [defect for defect in defects if defect.get("drawn", True)]
    polygons = [defect["polygon_xy"] for defect in drawn]
    names = {kind: job_dir / "outputs" / kind for kind in ("images", "labels", "previews")}
    for folder in names.values():
        folder.mkdir(parents=True, exist_ok=True)
    save_png(image, names["images"] / f"{item['name']}.png")
    label = labels.make_label(image.width, image.height,
                              [(d.get("class", plan["category"]), d["polygon_xy"]) for d in drawn])
    labels.write_json(names["labels"] / f"{item['name']}.json", label)
    save_preview(image, polygons, names["previews"] / f"{item['name']}.jpg")

    note = item.get("note")
    if len(drawn) < len(defects):
        note = f"实际放了 {len(drawn)} 个缺陷，计划 {item['requested']} 个"
    record.update({
        "status": "ok", "image": f"outputs/images/{item['name']}.png",
        "label": f"outputs/labels/{item['name']}.json", "preview": f"outputs/previews/{item['name']}.jpg",
        "defects": defects, "note": note,
        # Method B needs a review before export; method A is kept unless rejected (F-RES-5, F-RES-6).
        "review": {"status": "keep" if plan["method"] == "A" else "unreviewed"},
        "flagged": plan["method"] == "B" and any(not defect.get("matches_request", True) for defect in drawn),
        "seconds": round(time.perf_counter() - started, 2),
    })
    return record


def encode_plan(generator, plan):
    """Encode every prompt of the task once, before the first item (PRD 9.2, 9.3)."""
    texts, embeds = prompt_texts(plan), {}
    try:   # Moves the embeddings to the GPU, so it can run out too (F-JOB-13).
        for tokens in sorted(set(texts.values())):
            embeds.update(pipeline.encode_prompts(generator, [t for t, n in texts.items() if n == tokens], tokens))
    except Exception as error:
        if is_out_of_memory(error):
            raise OutOfMemory(str(error)) from error
        raise
    return embeds


def run(job_dir, generator, plan, sources=None, stop=None, on_record=None):
    """Render the items without a record. stop() is asked before each item (F-ADM-6, F-JOB-7)."""
    job_dir = Path(job_dir)
    done = read_manifest(job_dir)
    pending = [item for item in plan["items"] if item["name"] not in done]
    summary = {"pending": len(pending), "rendered": 0, "failed": 0, "stopped": False}
    if not pending:
        return summary
    embeds = encode_plan(generator, plan)
    load_patch = _patch_loader(job_dir)
    for item in pending:
        if stop is not None and stop():
            summary["stopped"] = True
            break
        record = render_item(job_dir, generator, embeds, plan, item, sources, load_patch)
        append_manifest(job_dir, record)
        summary["rendered" if record["status"] == "ok" else "failed"] += 1
        if on_record:
            on_record(record)
    return summary
