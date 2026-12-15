"""Training packages (PRD F-EXP-1..5, 7.3, 7.4).

A package is written into <name>.partial next to its final place and renamed when complete, so a
directory without .partial is always whole. Nothing that exists is overwritten.
"""

import json
import shutil
from datetime import datetime
from pathlib import Path

import yaml

from . import labels
from .manifest import read_manifest

PARTIAL = ".partial"


def selected(records, method, include_unreviewed=False):
    """F-EXP-2: method A exports what is not rejected; method B only what was kept."""
    chosen = []
    for record in records:
        if record.get("status") != "ok":
            continue
        review = record.get("review", {}).get("status", "unreviewed")
        if review == "reject":
            continue
        if method == "B" and review != "keep" and not include_unreviewed:
            continue
        chosen.append(record)
    return chosen


def package_name(job_id, category, when=None, export_id=None):
    """F-EXP-3: <task>_<category>_<export time>. The web service adds _exp<export id>: no two of
    its exports share a name, so a package and its .partial folder belong to one export record."""
    tag = "mixed" if "+" in category else category
    name = f"{job_id}_{tag}_{(when or datetime.now()).strftime('%Y%m%d-%H%M%S')}"
    return f"{name}_exp{export_id}" if export_id is not None else name


def package_entries(job_dir, records, fmt, category, class_names=None):
    """Everything a package holds, as [(path inside the package, source Path or bytes)].

    Writing these to a directory and streaming them into a ZIP give the same content (F-EXP-1).
    YOLO needs class_names (F-CAT-6); the category is appended when the table lacks it.
    Returns (entries, class id of the category or None).
    """
    job_dir = Path(job_dir)
    class_id = None
    if fmt == "yolo":
        if not class_names:
            raise ValueError("导出 YOLO 格式必须指定类别-ID 映射表")
        class_names, class_ids = labels.task_table(class_names, category)
        class_id = class_ids.get(category)
    elif fmt != "labelme":
        raise ValueError(f"未知的标签格式 {fmt}")
    if not records:
        raise ValueError("没有可导出的结果")
    entries, manifest = [], []
    for record in records:
        name = record["id"]
        label = json.loads((job_dir / record["label"]).read_text(encoding="utf-8"))
        entries.append((f"images/{name}.png", job_dir / record["image"]))
        entry = {key: record.get(key) for key in ("id", "class", "method", "seed", "steps", "review",
                                                 "defects", "base_image", "base_sha1")}
        entry["image"] = f"images/{name}.png"
        if "+" in category:
            actual = [d["class"] for d in label["defects"]]
            if (not actual or not set(actual).issubset(category.split("+"))
                    or actual != [d.get("class") for d in record["defects"]]):
                raise ValueError(f"{name} 的类别标注与生成记录不一致，无法导出")
            entry.pop("class")
            entry["classes"] = list(dict.fromkeys(actual))
        if fmt == "yolo":
            entries.append((f"labels/{name}.txt", labels.to_yolo(label, class_ids).encode("utf-8")))
            entry["label"] = f"labels/{name}.txt"
            if class_id is None:
                entry["class_ids"] = class_ids
                entry["defects"] = [dict(d, class_id=class_ids[d["class"]]) for d in record["defects"]]
            else:
                entry["class_id"] = class_id
        else:
            document = labels.to_labelme(label, f"{name}.png")
            entries.append((f"images/{name}.json",
                            (json.dumps(document, ensure_ascii=False, indent=1) + "\n").encode("utf-8")))
            entry["label"] = f"images/{name}.json"
        manifest.append(json.dumps(entry, ensure_ascii=False))
    entries.append(("manifest.jsonl", ("\n".join(manifest) + "\n").encode("utf-8")))
    if fmt == "yolo":
        entries.append(("classes.txt", ("\n".join(class_names) + "\n").encode("utf-8")))
        entries.append(("data.yaml", yaml.safe_dump({"nc": len(class_names), "names": list(class_names)},
                                                    allow_unicode=True, sort_keys=False).encode("utf-8")))
    return entries, class_id


def write_entries(entries, folder, exists=False):
    """Write package entries under folder (which must not exist yet, or be empty with exists)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=exists)
    for name, source in entries:
        target = folder / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(source, bytes):
            target.write_bytes(source)
        else:
            shutil.copyfile(source, target)


def partial_path(final):
    return final.with_name(f"{final.name}{PARTIAL}")


def published(partial):
    """The final folder of a writing folder that is gone: the package was renamed into place."""
    partial = Path(partial)
    if not partial.name.endswith(PARTIAL) or partial.exists():
        return None
    final = partial.with_name(partial.name[:-len(PARTIAL)])
    return final if final.is_dir() else None


def reserve_package(out_root, name):
    """F-EXP-3, F-EXP-5: take the package name by creating its writing folder <name>.partial.
    mkdir either creates it or fails, so of two exports of one name at the same moment one gets
    it; the final folder appears only when the package is whole. A taken name raises
    FileExistsError. Returns (final, partial)."""
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    final = out_root / name
    partial = partial_path(final)
    try:
        partial.mkdir()
    except FileExistsError:
        raise FileExistsError(f"{final} 正在写入，请稍后重试") from None
    if final.exists() or final.is_symlink():
        partial.rmdir()
        raise FileExistsError(f"{final} 已经存在，请稍后重试")
    return final, partial


def save_package(entries, out_root, name, reserved=None):
    """Write the package into its reserved .partial folder, then rename it into place. Never
    overwrites; a failed write removes only this export's folder. Returns the final path."""
    final, partial = reserved or reserve_package(out_root, name)
    try:
        write_entries(entries, partial, exists=True)
        if final.exists() or final.is_symlink():   # made by hand meanwhile: leave it alone
            raise FileExistsError(f"{final} 已经存在")
        partial.rename(final)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    return final


def export(job_dir, out_root, fmt, class_names=None, include_unreviewed=False, when=None):
    """Command line export: write a package under out_root and return (path, file count)."""
    job_dir, out_root = Path(job_dir), Path(out_root)
    plan = json.loads((job_dir / "plan.json").read_text(encoding="utf-8"))
    category, method = plan["category"], plan["method"]
    records = selected(read_manifest(job_dir).values(), method, include_unreviewed)
    if not records and fmt in ("yolo", "labelme"):
        hint = "；方案 B 只导出复核为保留的结果" if method == "B" and not include_unreviewed else ""
        raise ValueError(f"没有可导出的结果{hint}")
    entries, _ = package_entries(job_dir, records, fmt, category, class_names)
    final = save_package(entries, out_root, package_name(job_dir.name, category, when))
    return final, len(entries)
