"""Task settings, checks, plans and time estimates (PRD 5.4-5.6, F-JOB-10, F-JOB-12). No torch.

Shared by the command line, the web service (checks and estimates when a task is submitted) and
the model service (the plan, after it claims a task).

A task ("job") is a plain dict, stored as job.json by the CLI and in the database by the web:
method, category, seed, repeats, per_image, libraries {key: cache dir}, prompts, steps, scale,
rotation, scene, ranges, resolution, guidance, max_attempts, category_config, and inputs (the
backgrounds copied into the task directory). per_image is a fixed integer or a list of
distinct counts sampled independently, with equal probability, for each output.
"""

import math
import random

from . import geometry, library, planning
from .categories import check_name
from .placement import ROTATIONS, Options, build_pool

A_STEPS, B_STEPS = 18, 28
A_SECONDS = 2.5            # F-JOB-10: GPU time per defect, method A.
B_SECONDS_768 = 20.0       # Method B at resolution 768; other resolutions scale with the area.
RANGE_LIMITS = {"repeats": (1, 10), "max_attempts": (1, planning.MAX_ATTEMPTS),
                "resolution": (512, 1024)}
SEED_LIMIT = 2**31 - 2**25


def _per_image(value):
    if isinstance(value, list):
        if (not 2 <= len(value) <= 5 or any(type(n) is not int or not 1 <= n <= 5 for n in value)
                or len(set(value)) != len(value)):
            raise ValueError("随机数量请从 1～5 中选择至少两个不同的整数")
        return sorted(value)
    if isinstance(value, str) and value in ("1", "2", "3", "4", "5"):
        value = int(value)
    if type(value) is not int or not 1 <= value <= 5:
        raise ValueError("单图缺陷数必须是 1～5 的整数")
    return value


SIZE_LIMIT = 8000   # longest side, px: the largest background (F-BG-3)


def build_job(method, category, *, prompts=None, scene=None, ranges=None, libraries=None, seed=None,
              repeats=1, per_image=1, scale=(1.0, 1.0), rotation="none", steps=None, guidance=30.0,
              resolution=768, max_attempts=3, size=None):
    """Check the settings and return (job without inputs, warnings). Raises ValueError with a
    message for the user when a setting is not allowed.

    category: a categories.Category holding the category's configuration (F-CAT-4).
    libraries: {key: cache dir}; the key appears in file names, so it follows the category-name rule.
    size: (low, high) longest side in px of the library defects the task may use; None takes the
    category's default range.
    """
    if method not in ("A", "B"):
        raise ValueError("方案只能是 A 或 B")
    error = check_name(category.name)
    if error:
        raise ValueError(error)
    prompts = [text.strip() for text in (prompts or []) if text and text.strip()]
    prompts = prompts or [category.a_prompt if method == "A" else category.b_prompt]
    if method == "A":
        prompts = prompts[:1]   # One edge-blending prompt (F-A-6).
    scene = category.scene if scene is None else scene.strip()
    for text in prompts + ([scene] if scene else []):
        error = geometry.check_prompt(text)
        if error:
            raise ValueError(f"{text!r}：{error}")

    ranges, error = geometry.read_ranges(ranges)
    if error:
        raise ValueError(error)
    warnings = []
    if method == "B":
        for prompt in prompts:
            clash, words = geometry.range_conflicts(prompt, ranges)
            if clash:
                names = "、".join(geometry.RANGE_NAMES[key] for key in clash)
                raise ValueError(f"提示词 {prompt!r} 里已经指定了{names}（数值，或 tiny、horizontal 这类会读成数值的词），"
                                 "又设置了范围：二选一（F-B-3）")
            if words:
                warnings.append(f"提示词 {prompt!r} 里有描述尺寸的词 {', '.join(words)}，和设置的范围可能矛盾（F-B-3）")
    elif ranges:
        raise ValueError("取值范围只用于方案 B")

    values = {"repeats": repeats, "max_attempts": max_attempts, "resolution": resolution}
    for key, (low, high) in RANGE_LIMITS.items():
        if not low <= int(values[key]) <= high:
            raise ValueError(f"{key} 要在 {low}～{high} 之内")
    low, high = (float(value) for value in scale)
    if not 0.5 <= low <= high <= 2.0:
        raise ValueError("缩放范围要在 0.5～2.0 之内，且下限不大于上限（F-A-4）")
    if rotation not in ROTATIONS:
        raise ValueError(f"旋转只能是 {', '.join(ROTATIONS)}")
    if steps is not None and int(steps) < 1:
        raise ValueError("步数至少为 1")
    if float(guidance) <= 0:
        raise ValueError("引导强度要大于 0")
    libraries = dict(libraries or {})
    for key in libraries:
        if check_name(key):
            raise ValueError(f"底库名 {key!r} 只能用字母、数字、_ 和 -，长度 1～32（它会出现在文件名里）")
    if method == "A" and not libraries:
        raise ValueError("方案 A 至少要选一个底库")
    if size is not None and (not isinstance(size, (list, tuple)) or len(size) != 2):
        raise ValueError("缺陷最长边范围要填两个整数")
    if size is None or all(value in (None, "") for value in size):
        size = (category.min_size, category.max_size)
    try:
        size_low, size_high = (int(str(value).strip()) for value in size)
    except (TypeError, ValueError):
        raise ValueError("缺陷最长边范围要填两个整数") from None
    if not 1 <= size_low <= size_high <= SIZE_LIMIT:
        raise ValueError(f"缺陷最长边范围要在 1～{SIZE_LIMIT} px 之内，且下限不大于上限")

    job = {
        "method": method, "category": category.name,
        "seed": int(seed) if seed is not None else random.randrange(1, SEED_LIMIT),
        "repeats": int(repeats), "per_image": _per_image(per_image), "libraries": libraries, "prompts": prompts,
        "steps": int(steps) if steps is not None else None, "scale": [low, high], "rotation": rotation,
        "scene": scene, "ranges": ranges, "resolution": int(resolution), "guidance": float(guidance),
        "max_attempts": int(max_attempts),
        "size": [size_low, size_high],
        "category_config": {"min_size": size_low, "max_size": size_high, "seam_radius": category.seam_radius},
    }
    return job, warnings


def build_mixed_job(mode, parts, *, method="A", **common):
    """Build one job from (Category, library paths, class settings) tuples.

    Each part goes through the same validation as its single-category equivalent.
    Only the union of library paths is stored; parts refer to them by key.
    """
    if mode not in ("fixed", "weighted") or len(parts) < 2:
        raise ValueError("多类别混合需要至少两个类别，并选择固定组合或按权重随机")
    names = [category.name for category, _, _ in parts]
    if len(set(names)) != len(names):
        raise ValueError("混合任务中的类别不能重复")
    key = "count" if mode == "fixed" else "weight"
    amounts = [spec.get(key) for _, _, spec in parts]
    if mode == "fixed":
        if any(type(n) is not int or not 1 <= n <= 5 for n in amounts) or sum(amounts) > 5:
            raise ValueError("固定组合中每类至少 1 个，每张图合计不能超过 5 个")
        common["per_image"] = sum(amounts)
    elif (any(type(n) not in (int, float) or n <= 0 for n in amounts)
          or not math.isfinite(sum(amounts))):
        raise ValueError("每个类别的权重都应为正数")
    classes, paths, warnings = [], {}, []
    job = None
    for category, libraries, spec in parts:
        size = spec.get("size")
        prompts = spec.get("prompt", "")
        settings = dict(common)
        if method == "B":
            prompts = spec.get("prompts", prompts)
            if isinstance(prompts, str):
                prompts = prompts.splitlines()
            scene = spec.get("scene", common.get("scene"))
            if scene is not None and not isinstance(scene, str):
                raise ValueError(f"{category.name} 的场景描述必须是英文文本")
            settings.update(scene=scene, ranges=spec.get("ranges"))
        else:
            prompts = [prompts]
        if not isinstance(prompts, list) or not all(isinstance(p, str) for p in prompts):
            raise ValueError(f"{category.name} 的提示词格式不正确")
        try:
            part, notes = build_job(method, category, libraries=libraries, prompts=prompts, size=size, **settings)
        except ValueError as error:
            raise ValueError(f"{category.name}：{error}") from None
        if job is None:
            job = part
            common["seed"] = job["seed"]
        paths.update(libraries)
        warnings.extend(f"{category.name}：{note}" for note in notes)
        entry = {"category": category.name, "libraries": list(libraries), "size": part["size"], key: spec[key]}
        if method == "A":
            entry.update(prompt=part["prompts"][0], radius=category.seam_radius)
        else:
            entry.update(prompts=part["prompts"], scene=part["scene"], ranges=part["ranges"])
        classes.append(entry)
    # '+' cannot occur in a valid class name. Keep the indexed, human-readable job field
    # separate from the per-instance class names used in annotations.
    job.update(category="+".join(names), libraries=paths, mix={"mode": mode, "classes": classes},
               prompts=[c["prompt"] for c in classes] if method == "A" else [],
               category_config=None, size=None, scene="", ranges={})
    return job, warnings


def item_count(job, images):
    return images * job["repeats"]


def planned_counts(job, images):
    return planning.defect_counts(job["per_image"], job["seed"], item_count(job, images))


def estimate_seconds(job, images):
    """F-JOB-10: expected GPU time of a task with this many backgrounds."""
    defects = sum(planned_counts(job, images))
    if job["method"] == "A":
        return defects * A_SECONDS
    return defects * B_SECONDS_768 * (job["resolution"] / 768) ** 2


def load_libraries(job):
    """[(key, records, features)] for the planner. Raises ValueError for a library not scanned."""
    libraries = []
    for key, cache in job["libraries"].items():
        records, features = library.load_index(cache)
        if features is None:
            raise ValueError(f"底库 {key} 还没有扫描：{cache}")
        libraries.append((key, records, features))
    return libraries


def candidates(job, libraries):
    """F-A-9 confirmation: how many library defects the task may use."""
    return sum(len(source.pool) for source in a_sources(job, libraries).values())


def a_sources(job, libraries):
    specs = job["mix"]["classes"] if job.get("mix") else [{
        "category": job["category"], "libraries": job["libraries"], "prompt": job["prompts"][0],
        "size": [job["category_config"][key] for key in ("min_size", "max_size")],
        "radius": job["category_config"]["seam_radius"],
    }]
    result = {}
    for spec in specs:
        options = Options(*spec["size"], tuple(job["scale"]), job["rotation"])
        selected = [lib for lib in libraries if lib[0] in spec["libraries"]]
        pool = build_pool(selected, spec["category"], options)
        result[spec["category"]] = planning.SourceA(pool, options, spec["prompt"], spec["radius"])
    return result


def mixed_reuse(job, images):
    sources = a_sources(job, load_libraries(job))
    for spec in job["mix"]["classes"]:
        if not len(sources[spec["category"]].pool):
            low, high = spec["size"]
            raise ValueError(f"{spec['category']} 没有可用的参考缺陷，请检查底库、最长边 {low}～{high} px 和缩放范围")
    draws = planning.category_draws(job, job["seed"], item_count(job, images))
    return planning.reuse_by_class(sources, draws)


def b_sources(job, libraries):
    """A class can take geometry from its own libraries or run entirely from its prompts."""
    sources = {}
    for spec in job["mix"]["classes"]:
        options = Options(*spec["size"])
        selected = [lib for lib in libraries if lib[0] in spec["libraries"]]
        pool = build_pool(selected, spec["category"], options) if selected else None
        sources[spec["category"]] = planning.SourceB(pool, options, spec["prompts"], spec["scene"], spec["ranges"])
    return sources


def make_plan(job, job_dir, progress=None):
    """F-JOB-12: the plan of a task whose backgrounds are in job_dir; method A crops are copied in."""
    # F-LIB-6: a rescanned cache is not swapped in while this plan reads it and copies its crops.
    with library.index_lock(job["libraries"].values()):
        return _make_plan(job, job_dir, progress)


def _make_plan(job, job_dir, progress):
    config = job["category_config"]
    libraries = load_libraries(job)
    backgrounds = [(entry["file"], job_dir / entry["file"], entry["stem"]) for entry in job["inputs"]]
    if job["method"] == "A":
        plan = planning.plan_a_sources(backgrounds, a_sources(job, libraries),
                                       {**job, "steps": job["steps"] or A_STEPS}, job["seed"], progress)
        planning.copy_plan_crops(plan, job_dir, job["libraries"])
        return plan
    params = {"steps": job["steps"] or B_STEPS, "guidance": job["guidance"],
              "resolution": job["resolution"], "max_attempts": job["max_attempts"]}
    if job.get("mix"):
        return planning.plan_b_sources(backgrounds, b_sources(job, libraries),
                                       {**job, "params": params}, job["seed"], progress)
    pool = None
    if libraries:
        pool = build_pool(libraries, job["category"], Options(config["min_size"], config["max_size"]))
    return planning.plan_b(backgrounds, pool, {
        "category": job["category"], "prompts": job["prompts"], "scene": job["scene"],
        "ranges": job["ranges"] or None, "repeats": job["repeats"], "per_image": job["per_image"],
        "params": params,
        "min_size": config["min_size"], "max_size": config["max_size"]}, job["seed"], progress)
