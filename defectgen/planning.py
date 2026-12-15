"""Generation plans (PRD F-JOB-12, 7.2, 5.4, 5.5). CPU only; a plan is plain JSON.

A plan fixes everything a result item needs: file name, background, reference defects, positions,
geometry and seeds. Rendering and resuming read only the plan and the task directory.

Seeds: item i uses seed + 1000 * i; defect d of an item uses the item seed + 100 * d; method B
attempts add 0, 1, 2 ... With one defect per image this is the seed of the original scripts.
"""

import random
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from . import geometry
from .library import image_signature
from .placement import Occupancy, Options, Pool, Target, place

ITEM_STRIDE = 1000
DEFECT_STRIDE = 100
MAX_ATTEMPTS = 10    # Must stay below DEFECT_STRIDE.
B_RETRIES = 20       # Random centres tried when a B region comes too close to an earlier one.


def defect_counts(per_image, seed, total):
    """One target per output, including repeats. Keep placement RNGs independent of counts."""
    if isinstance(per_image, int):
        return [per_image] * total
    return random.Random(f"counts:{seed}").choices(per_image, k=total)


def item_names(stems, category, repeats):
    """7.2: <stem>__<class>__<NN>, NN from 01. A repeated stem becomes stem_2, stem_3 ..."""
    taken, names = set(), []
    for stem in stems:
        unique, count = stem, 1
        while unique in taken:
            count += 1
            unique = f"{stem}_{count}"
        taken.add(unique)
        names.append([f"{unique}__{category}__{repeat + 1:02d}" for repeat in range(repeats)])
    return names


def _target(path):
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"))
    return Target(rgb, image_signature(rgb))


def _reference(entry):
    return {"library": entry["library"], "source": entry["source"], "line": entry["line"],
            "crop_id": entry["crop_id"]}


def _finish(item, placed, requested, empty_reason):
    if not placed:
        item["error"] = empty_reason
    elif placed < requested:
        item["note"] = f"只放下 {placed} 个缺陷，少于要求的 {requested} 个"
    return item


@dataclass
class SourceA:
    pool: Pool
    options: Options
    prompt: str
    radius: int


def category_draws(settings, seed, total):
    """Use separate streams for counts, class choices and placement. Repeated for preview."""
    counts = defect_counts(settings["per_image"], seed, total)
    mix = settings.get("mix")
    if not mix:
        return [[settings["category"]] * n for n in counts]
    specs = mix["classes"]
    if mix["mode"] == "fixed":
        pattern = [s["category"] for s in specs for _ in range(s["count"])]
        return [pattern] * total
    rng = random.Random(f"classes:{seed}")
    names = [s["category"] for s in specs]
    weights = [s["weight"] for s in specs]
    return [rng.choices(names, weights=weights, k=n) for n in counts]


def reuse_by_class(sources, draws):
    """A surplus of one class cannot compensate for a shortage of another."""
    needed = Counter(name for seq in draws for name in seq)
    per_class = {name: {"candidates": len(src.pool), "needed": needed[name],
                        "reuses": max(0, needed[name] - len(src.pool))} for name, src in sources.items()}
    totals = {key: sum(row[key] for row in per_class.values()) for key in ("candidates", "needed", "reuses")}
    if len(sources) > 1:
        totals["by_class"] = per_class
    return totals


def plan_a(backgrounds, pool, settings, seed, progress=None):
    """Single-class entry point used by the CLI parity tools and existing callers."""
    source = SourceA(pool, settings["options"], settings["prompt"], settings["radius"])
    return plan_a_sources(backgrounds, {settings["category"]: source}, settings, seed, progress)


def plan_a_sources(backgrounds, sources, settings, seed, progress=None):
    """Share one occupancy mask across every class on an image.

    backgrounds: [(path relative to the task directory, absolute path, stem)].
    sources: {class name: SourceA}, one independent pool per category.
    """
    repeats = settings["repeats"]
    draws = category_draws(settings, seed, len(backgrounds) * repeats)
    mixed = bool(settings.get("mix"))
    names = item_names([stem for _, _, stem in backgrounds], "mixed" if mixed else settings["category"], repeats)
    for source in sources.values():
        source.pool.counts[:] = 0
    items, crops = [], {}
    for number, (relative, path, _) in enumerate(backgrounds):
        target = _target(path)
        for repeat in range(repeats):
            index = number * repeats + repeat
            requested = draws[index]
            item_seed = seed + ITEM_STRIDE * index
            rng = np.random.default_rng([seed, index])
            occupancy = Occupancy(target.width, target.height)
            defects, reservations = [], []
            reason = None
            for slot, category in enumerate(requested):
                source = sources[category]
                pool = source.pool
                found = place(pool, target, rng, source.options, occupancy)
                if found is None:
                    reason = "底库里没有这个类别的可用缺陷" if not len(pool) else "底图放不下任何候选缺陷（F-A-8）"
                    if mixed:
                        # Never silently export a partial combination as a successful sample.
                        reason = f"{category} 放置失败，未生成完整组合：{reason}"
                        for reserved, pos in reservations:
                            reserved.counts[pos] -= 1
                        defects.clear()
                    break
                pool.counts[found.index] += 1
                reservations.append((pool, found.index))
                occupancy.add(found.polygon)
                entry = pool.entries[found.index]
                crop = f"plan_crops/{entry['library']}__{entry['crop_id']}.png"
                defects.append({
                    "crop": crop, "points": entry["points"], "scale": found.scale, "rotation": found.rotation,
                    "position_xy": [found.x, found.y], "polygon_xy": found.polygon.tolist(),
                    "radius": source.radius, "seed": item_seed + DEFECT_STRIDE * slot,
                    "reused": found.reused, "score": float(found.score), "reference": _reference(entry),
                })
                if mixed:
                    defects[-1].update({"class": category, "prompt": source.prompt})
            for defect in defects:
                ref = defect["reference"]
                crops[defect["crop"]] = [ref["library"], ref["crop_id"]]
            prompt = {"requested_classes": requested} if mixed else {"prompt": sources[settings["category"]].prompt}
            items.append(_finish({
                "name": names[number][repeat], "background": relative, "seed": item_seed,
                **prompt, "steps": settings["steps"], "requested": len(requested), "defects": defects,
            }, len(defects), len(requested), reason))
        if progress:
            progress(number + 1, len(backgrounds))
    return {"method": "A", "category": settings["category"], "seed": seed, "items": items, "crops": crops,
            "reuse": reuse_by_class(sources, draws)}


def _free_region(geo, center, size, occupancy, rng):
    """The region at center, or at a random centre when it comes too close to an earlier defect."""
    region = geometry.region_polygon(geo, center)
    if occupancy.free(region):
        return region
    low, high = geometry.center_range(geo, size)
    for _ in range(B_RETRIES):
        region = geometry.region_polygon(geo, rng.uniform(low, high))
        if occupancy.free(region):
            return region
    return None


@dataclass
class SourceB:
    pool: Pool | None
    options: Options
    prompts: list
    scene: str
    ranges: dict | None


def class_counts(sources, draws):
    counts = Counter(name for row in draws for name in row)
    return {name: counts[name] for name in sources}


def plan_b(backgrounds, pool, settings, seed, progress=None):
    """Method B plan.

    settings: category, prompts (used in turn, F-B-6), scene, ranges ({key: (low, high)}, F-B-3),
    repeats, per_image, params (steps, guidance, resolution, max_attempts), min_size, max_size.
    pool may be None: then positions are random in the middle 60 % and the size defaults to
    48 x 34 px (F-B-4).
    """
    options = Options(settings.get("min_size", 8), settings.get("max_size", 320))
    source = SourceB(pool, options, settings["prompts"], settings["scene"], settings.get("ranges"))
    return plan_b_sources(backgrounds, {settings["category"]: source}, settings, seed, progress)


def plan_b_sources(backgrounds, sources, settings, seed, progress=None):
    """Prompts cycle separately per class. All redraw regions share the same occupancy."""
    repeats = settings["repeats"]
    mixed = bool(settings.get("mix"))
    draws = category_draws(settings, seed, len(backgrounds) * repeats)
    if not 1 <= settings["params"]["max_attempts"] <= MAX_ATTEMPTS:
        raise ValueError(f"最多尝试次数必须在 1～{MAX_ATTEMPTS} 之间")
    names = item_names([stem for _, _, stem in backgrounds], "mixed" if mixed else settings["category"], repeats)
    for source in sources.values():
        if source.pool is not None:
            source.pool.counts[:] = 0
    items, turns = [], Counter()
    for number, (relative, path, _) in enumerate(backgrounds):
        target = _target(path)
        size = (target.width, target.height)
        for repeat in range(repeats):
            index = number * repeats + repeat
            classes = draws[index]
            item_seed = seed + ITEM_STRIDE * index
            rng = np.random.default_rng([seed, index])
            occupancy = Occupancy(target.width, target.height)
            defects, problems, reservations = [], [], []
            for slot, name in enumerate(classes):
                source = sources[name]
                prompt = source.prompts[turns[name] % len(source.prompts)]
                turns[name] += 1
                pool = source.pool
                center, reference, ref = rng.uniform(0.2, 0.8, 2) * size, None, None
                found = place(pool, target, rng, source.options) if pool is not None else None
                if found is not None:
                    pool.counts[found.index] += 1
                    reservations.append((pool, found.index))
                    center = np.array([found.x, found.y]) + np.array(found.size) / 2
                    reference = geometry.measure(pool.points[found.index])
                    ref = _reference(pool.entries[found.index])
                requested = geometry.apply_ranges(geometry.parse_geometry(prompt), source.ranges, rng)
                geo = geometry.resolve_geometry(requested, reference, rng)
                try:
                    center = geometry.place_region(geo, center, size)
                    region = _free_region(geo, center, size, occupancy, rng)
                    if region is None:
                        raise ValueError("和已放的缺陷靠得太近")
                except ValueError as error:
                    problems.append(f"{name} 放置失败，未生成完整组合：{error}" if mixed else str(error))
                    continue
                occupancy.add(region)
                defects.append({"prompt": prompt, "scene": source.scene, "target": geo,
                                "region_xy": region.tolist(), "seed": item_seed + DEFECT_STRIDE * slot,
                                "geometry_reference": ref})
                if mixed:
                    defects[-1]["class"] = name
            if mixed and problems:
                for pool, pos in reservations:
                    pool.counts[pos] -= 1
                defects.clear()
            item = _finish({
                "name": names[number][repeat], "background": relative, "seed": item_seed,
                "params": {"check": "strict", **settings["params"]}, "requested": len(classes), "defects": defects,
            }, len(defects), len(classes), "；".join(dict.fromkeys(problems)) or "放不下缺陷")
            if mixed:
                item["requested_classes"] = classes
            items.append(item)
        if progress:
            progress(number + 1, len(backgrounds))
    plan = {"method": "B", "category": settings["category"], "seed": seed, "items": items}
    if mixed:
        plan["class_counts"] = class_counts(sources, draws)
    return plan


def copy_plan_crops(plan, job_dir, cache_dirs):
    """F-JOB-12: copy each method A crop used by the plan into the task, once.

    cache_dirs maps library ids to their cache directories.
    """
    job_dir = Path(job_dir)
    (job_dir / "plan_crops").mkdir(parents=True, exist_ok=True)
    for name, (library, crop_id) in plan.get("crops", {}).items():
        destination = job_dir / name
        if not destination.exists():
            temporary = destination.with_name(destination.name + ".tmp")
            shutil.copyfile(Path(cache_dirs[library]) / "crops" / f"{crop_id}.png", temporary)
            temporary.replace(destination)


def prompt_texts(plan):
    """Every text the task must encode, with its T5 limit: {text: max_sequence_length}."""
    from .tokens import A_TOKENS, B_TOKENS, b_prompt_text

    texts = {}
    for item in plan["items"]:
        if plan["method"] == "A":
            if "prompt" in item:  # Single-class plans, including plans saved before mixed jobs.
                texts[item["prompt"]] = A_TOKENS
            else:
                for defect in item["defects"]:
                    texts[defect["prompt"]] = A_TOKENS
        else:
            for defect in item["defects"]:
                texts[b_prompt_text(defect["prompt"], defect["scene"])] = B_TOKENS
    return texts
