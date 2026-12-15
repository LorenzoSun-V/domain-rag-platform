"""Command line for defectgen: the M1 deliverable that runs methods A and B without the web pages.

    python -m defectgen scan --root /data01/XXC/XC-CB2.0/XC_Surface/Yolo --format yolo --subdir train \\
        --cache /data02/.../library_index/xc_surface
    python -m defectgen run --job /data02/.../jobs/demo --method A --category Dirty \\
        --backgrounds /path/to/clean --library xc_surface=/data02/.../library_index/xc_surface --device cuda:0
    python -m defectgen export --job /data02/.../jobs/demo --format yolo --classes classes.txt --out /data02/.../exports
    python -m defectgen check-upload --upload /path/to/unpacked --format labelme --category Dirty

`run` creates the task directory on the first call (job.json, inputs/, plan.json, plan_crops/) and
renders; calling it again on the same directory resumes from job.json and plan.json.
"""

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

from . import annotations, backgrounds, categories, labels, library, tasks, validate
from .placement import ROTATIONS


def _pairs(values, kind=str):
    result = {}
    for value in values or []:
        key, _, item = value.partition("=")
        if not item:
            raise SystemExit(f"格式应为 键=值：{value}")
        result[key] = kind(item)
    return result


def cmd_scan(args):
    table = None
    if args.classes:
        table = {int(key): name for key, name in (part.split(":", 1) for part in args.classes.split(","))}
    spec = library.Spec(Path(args.root), args.format, args.subdir or [], table, _pairs(args.alias))
    cache = Path(args.cache)
    if cache.exists() and any(cache.iterdir()):
        raise SystemExit(f"{cache} 不是空目录；重新扫描请换一个新目录（F-LIB-6）")
    try:
        report = library.scan(spec, cache, progress=lambda done, total: print(f"\r{done}/{total}", end="", flush=True))
    except ValueError as error:   # Missing folder, subdir outside the root, no class table.
        raise SystemExit(f"扫描失败：{error}")
    print()
    print(json.dumps({key: value for key, value in report.items() if key != "problems"}, ensure_ascii=False, indent=1))
    for problem in report["problems"][:20]:
        print(f"  [{problem['level']}] {problem['file']} {problem['where']} {problem['reason']}")


def cmd_check_upload(args):
    if args.import_to and not args.cache:
        raise SystemExit("--import-to 需要同时给出 --cache（上传底库的缓存目录）")
    category = categories.default_category(args.category)
    report = validate.check_upload(Path(args.upload), args.format, args.category, args.class_id,
                                   _pairs(args.alias), (category.min_size, category.max_size))
    print(validate.report_json(report))
    if args.import_to:
        added = validate.import_accepted(report, Path(args.import_to), args.category)
        spec = library.Spec(Path(args.import_to), "labelme")
        scan = library.scan(spec, Path(args.cache), only=added)
        print(f"导入 {len(added)} 张图，底库缓存现有缺陷：{scan['defects']}")


def _sha1(path):
    digest = hashlib.sha1()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _copy_inputs(job_dir, sources):
    """Copy backgrounds into inputs/ (F-BG-5) and record their original names and SHA-1."""
    files = []
    for source in sources:
        source = Path(source)
        files += sorted(path for path in source.iterdir() if annotations.is_image(path)) if source.is_dir() else [source]
    valid = []
    for path in files:
        _, reason = backgrounds.check_background(path)
        if reason:
            print(f"跳过 {path.name}：{reason}（F-BG-3）")
        else:
            valid.append(path)
    if not valid:
        raise SystemExit("没有可用的底图")
    if len(valid) > backgrounds.MAX_PER_TASK:
        raise SystemExit(f"每个任务最多 {backgrounds.MAX_PER_TASK} 张底图，这里有 {len(valid)} 张")
    (job_dir / "inputs").mkdir(parents=True, exist_ok=True)
    inputs, taken = [], set()
    for path in valid:
        name, count = path.name, 1
        while name in taken:
            count += 1
            name = f"{path.stem}_{count}{path.suffix}"
        taken.add(name)
        shutil.copyfile(path, job_dir / "inputs" / name)
        inputs.append({"file": f"inputs/{name}", "stem": path.stem, "base_image": path.name, "base_sha1": _sha1(path)})
    return inputs


def _new_job(args, job_dir):
    try:
        ranges = {key: tuple(map(float, value.split(","))) for key, value in _pairs(args.range).items()}
    except ValueError:
        raise SystemExit("--range 的格式应为 键=下限,上限，如 length=80,160") from None
    try:
        job, warnings = tasks.build_job(
            args.method, categories.default_category(args.category), prompts=args.prompt, scene=args.scene,
            ranges=ranges, libraries=_pairs(args.library), seed=args.seed, repeats=args.repeats,
            per_image=args.per_image[0] if len(args.per_image) == 1 else args.per_image,
            scale=args.scale, rotation=args.rotation, steps=args.steps,
            guidance=args.guidance, resolution=args.resolution, max_attempts=args.attempts)
    except ValueError as error:   # Refused before anything is copied or written.
        raise SystemExit(str(error))
    for warning in warnings:
        print(f"提醒：{warning}")
    job_dir.mkdir(parents=True, exist_ok=True)
    job["inputs"] = _copy_inputs(job_dir, args.backgrounds)
    labels.write_json(job_dir / "job.json", job)
    return job


def _plan(job, job_dir):
    try:
        plan = tasks.make_plan(job, job_dir)
    except ValueError as error:
        raise SystemExit(str(error))
    labels.write_json(job_dir / "plan.json", plan)
    return plan


def cmd_run(args):
    from . import pipeline, runner

    job_dir = Path(args.job)
    if (job_dir / "job.json").exists():
        job = json.loads((job_dir / "job.json").read_text(encoding="utf-8"))
        print(f"按 {job_dir / 'job.json'} 继续")
    else:
        if not (args.method and args.category and args.backgrounds):
            raise SystemExit("新任务需要 --method、--category 和 --backgrounds")
        job = _new_job(args, job_dir)
    plan_path, started = job_dir / "plan.json", time.perf_counter()
    plan = json.loads(plan_path.read_text(encoding="utf-8")) if plan_path.exists() else _plan(job, job_dir)
    failed = sum(1 for item in plan["items"] if item.get("error"))
    print(f"计划（{time.perf_counter() - started:.1f} 秒）：{len(plan['items'])} 张，其中 {failed} 张放不下缺陷" + (
        f"；候选 {plan['reuse']['candidates']} 个，需要 {plan['reuse']['needed']} 个，将复用 {plan['reuse']['reuses']} 次"
        if plan["method"] == "A" else ""))
    if args.plan_only:
        return
    generator = pipeline.load_pipeline(args.device, args.strategy)
    sources = {entry["file"]: entry for entry in job["inputs"]}
    total, finished = len(plan["items"]), [len(runner.read_manifest(job_dir))]

    def report(record):
        finished[0] += 1
        state = "完成" if record["status"] == "ok" else f"失败：{record['reason']}"
        print(f"[{finished[0]}/{total}] {record['id']} {state} {record.get('seconds', 0)} s", flush=True)

    try:
        summary = runner.run(job_dir, generator, plan, sources, on_record=report)
    except runner.OutOfMemory as error:
        print(f"失败：显存不足，可能被其他进程挤占（F-JOB-13）。{error}", file=sys.stderr)
        raise SystemExit(3)
    print(json.dumps(summary, ensure_ascii=False))


def cmd_export(args):
    from . import export

    names = None
    try:
        if args.classes:
            names = labels.parse_class_names(Path(args.classes).read_text(encoding="utf-8"))
        path, files = export.export(Path(args.job), Path(args.out), args.format, names, args.b_unreviewed)
    except (ValueError, FileExistsError) as error:
        raise SystemExit(f"导出失败：{error}")
    print(f"已导出：{path.resolve()}，{files} 个文件")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m defectgen", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    scan = commands.add_parser("scan", help="扫描底库，生成缓存（F-LIB-3）")
    scan.add_argument("--root", required=True)
    scan.add_argument("--format", choices=("yolo", "labelme"), required=True)
    scan.add_argument("--subdir", action="append", help="YOLO：images/ 下的子目录；LabelMe：根目录下的子目录")
    scan.add_argument("--classes", help="没有 classes.txt/data.yaml 时的类别表，如 0:Dirty,1:Line")
    scan.add_argument("--alias", action="append", help="LabelMe 的 label 别名，如 脏污=Dirty")
    scan.add_argument("--cache", required=True)
    scan.set_defaults(func=cmd_scan)

    check = commands.add_parser("check-upload", help="校验一批上传的缺陷（F-IMP-3），可选导入")
    check.add_argument("--upload", required=True, help="解压后的上传目录")
    check.add_argument("--format", choices=("yolo", "labelme"), required=True)
    check.add_argument("--category", required=True)
    check.add_argument("--class-id", type=int)
    check.add_argument("--alias", action="append")
    check.add_argument("--import-to", help="上传底库目录；给出时导入通过的部分")
    check.add_argument("--cache", help="上传底库的缓存目录（与 --import-to 一起用）")
    check.set_defaults(func=cmd_check_upload)

    run = commands.add_parser("run", help="创建任务、算计划并生成；再次运行同一目录则断点续跑")
    run.add_argument("--job", required=True)
    run.add_argument("--method", choices=("A", "B"))
    run.add_argument("--category")
    run.add_argument("--backgrounds", nargs="+")
    run.add_argument("--library", action="append", help="底库名=缓存目录，可重复")
    run.add_argument("--repeats", type=int, default=1, choices=range(1, 11), metavar="1-10")
    run.add_argument("--per-image", type=int, nargs="+", default=[1], choices=range(1, 6), metavar="1-5",
                     help="单图缺陷数，填写多个值时逐张随机抽取，例如 --per-image 1 3")
    run.add_argument("--prompt", action="append", help="方案 A：边缘融合提示词；方案 B：缺陷提示词，可重复")
    run.add_argument("--scene", help="方案 B 的场景描述，默认取类别配置；空字符串表示不加")
    run.add_argument("--range", action="append", help="方案 B 的几何范围，如 length=80,160")
    run.add_argument("--scale", type=float, nargs=2, default=[1.0, 1.0])
    run.add_argument("--rotation", choices=ROTATIONS, default="none")
    run.add_argument("--steps", type=int)
    run.add_argument("--guidance", type=float, default=30.0)
    run.add_argument("--resolution", type=int, default=768)
    run.add_argument("--attempts", type=int, default=3)
    run.add_argument("--seed", type=int)
    run.add_argument("--device", default="cuda:0")
    run.add_argument("--strategy", choices=("cpu", "gpu"), default="cpu")
    run.add_argument("--plan-only", action="store_true")
    run.set_defaults(func=cmd_run)

    export = commands.add_parser("export", help="导出训练增量包（7.3）")
    export.add_argument("--job", required=True)
    export.add_argument("--format", choices=("yolo", "labelme"), required=True)
    export.add_argument("--classes", help="classes.txt 或 data.yaml（YOLO 必填）")
    export.add_argument("--out", required=True)
    export.add_argument("--b-unreviewed", action="store_true", help="命令行没有复核，方案 B 也导出未复核的结果")
    export.set_defaults(func=cmd_export)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
