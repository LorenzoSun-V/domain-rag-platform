"""Check an uploaded batch of defects and import it into an upload library (PRD F-IMP-1..7, 5.2.3).

The whole batch is checked first; the caller then imports only what passed, or nothing. Imported
defects are stored in the upload library in LabelMe layout (image plus same-name JSON with class
names and pixel polygons), so an upload library never needs a class-ID table (F-CAT-3).
"""

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import json
import os
import shutil
from pathlib import Path

from . import annotations as ann
from .categories import check_name
from .labels import make_label, read_class_table, to_labelme, write_json

ALL = "*"   # category of a batch that imports every label, each as its own category


@dataclass
class Accepted:
    image: Path          # File in the upload folder, or the JSON itself when the image is embedded.
    image_name: str      # File name to store the image under.
    size: tuple          # (width, height)
    annotations: list
    embedded: object = None   # PIL image decoded from imageData; files are copied, not kept in memory.
    key: str = ""        # The annotation file, relative to the batch: one per accepted item.


@dataclass
class Report:
    accepted: list = field(default_factory=list)
    problems: list = field(default_factory=list)
    skipped: Counter = field(default_factory=Counter)   # Other classes: count per class (F-IMP-1).
    class_id: int = None                                # YOLO id taken as the category (F-IMP-7).

    def summary(self):
        levels = Counter(problem.level for problem in self.problems)
        return {"images": len(self.accepted), "defects": sum(len(item.annotations) for item in self.accepted),
                "file_errors": levels["file"], "annotation_errors": levels["annotation"],
                "warnings": levels["warning"], "skipped_other_classes": dict(self.skipped),
                "class_id": self.class_id,
                "classes": dict(Counter(annotation.name for item in self.accepted for annotation in item.annotations))}


def _relative(path, folder):
    return str(Path(path).relative_to(folder))


def _by_stem(paths, folder, problems, kind):
    """Pair files by stem; a stem used twice is a file-level error for each copy."""
    groups = defaultdict(list)
    for path in paths:
        groups[path.stem].append(path)
    single = {}
    for stem, group in groups.items():
        if len(group) == 1:
            single[stem] = group[0]
        else:
            for path in group:
                problems.append(ann.Problem("file", _relative(path, folder), "", f"有 {len(group)} 个同名{kind}"))
    return single


def _yolo_table(files):
    """Return (table or None, the table file or None, reason when it cannot be read)."""
    tables = [path for path in files if path.name in ("classes.txt", "data.yaml", "data.yml")]
    tables.sort(key=lambda path: (path.name != "classes.txt", len(path.parts)))
    if not tables:
        return None, None, None
    try:
        return read_class_table(tables[0].read_text(encoding="utf-8")), tables[0], None
    except UnicodeDecodeError:
        return None, tables[0], "不是文本文件"
    except (ValueError, OSError) as error:
        return None, tables[0], str(error)


def _size_warnings(item, file, unit, category_range, problems):
    """category_range: (low, high), or a function of the class name giving it."""
    if category_range is None:
        return
    for annotation in item.annotations:
        low, high = category_range(annotation.name) if callable(category_range) else category_range
        left, top, right, bottom = ann.crop_box(annotation.polygon, *item.size)
        longest = max(right - left, bottom - top)
        if not low <= longest <= high:
            problems.append(ann.Problem(
                "warning", file, f"第 {annotation.index} {unit}",
                f"缺陷块最长边 {longest} px，超出 {annotation.name} 的默认范围 {low}～{high} px：能导入；"
                f"任务默认不用它，新建任务时调大「缺陷最长边」即可用上"))


def _named(found, file, unit, problems, refuse=None):
    """All-labels batches: a label that cannot be a category name, or that refuse(name) gives a
    reason against (such as a disabled category), is an annotation error."""
    kept = []
    for annotation in found:
        error = check_name(annotation.name)
        reason = (f"标签 {annotation.name!r} 不能做类别名（{error}），请用别名或类别表改名" if error else
                  refuse(annotation.name) if refuse else None)
        if reason:
            problems.append(ann.Problem("annotation", file, f"第 {annotation.index} {unit}", reason))
        else:
            kept.append(annotation)
    return kept


def check_upload(folder, fmt, category, class_id=None, aliases=None, size_range=None, refuse=None):
    """Check every file under folder (an unpacked upload, or a server folder read in place) and
    return a Report. category ALL takes every label, each as its own category.

    YOLO: class_id is the id of the category (F-IMP-7). Without it the id comes from classes.txt or
    data.yaml when one is included, else 0. A table that lacks the category or cannot be read is a
    file error, and nothing is accepted until class_id is given. LabelMe: aliases maps labels such as lower-case or
    Chinese names to the category. With ALL, YOLO needs a class table and class_id is not used,
    and refuse(name) may give a reason to drop the annotations of a class.
    """
    if category != ALL and check_name(category):
        raise ValueError(check_name(category))
    folder = Path(folder)
    files = sorted(path for path in folder.rglob("*") if path.is_file())
    report = Report()
    if fmt == "yolo":
        _check_yolo(folder, files, category, class_id, size_range, report, refuse)
    elif fmt == "labelme":
        _check_labelme(folder, files, category, aliases, size_range, report, refuse)
    else:
        raise ValueError(f"未知的格式 {fmt}")
    return report


def _check_yolo(folder, files, category, class_id, size_range, report, refuse=None):
    table, table_file, error = _yolo_table(files)
    every = category == ALL
    if every:
        if table is None:
            report.problems.append(ann.Problem("file", table_file and _relative(table_file, folder) or ".", "",
                                               f"类别表无法读取：{error}" if error else
                                               "导入所有标签需要 classes.txt 或 data.yaml 写明每个 class id 的类别名"))
            return
        class_id = None
    elif error:
        report.problems.append(ann.Problem("file", _relative(table_file, folder), "", f"类别表无法读取：{error}"))
        if class_id is None:
            return   # Which id is the category is unknown; nothing is accepted until the user says.
        table = None
    if class_id is None and not every:
        if table is None:
            class_id = 0   # F-IMP-7: no table, the default is 0.
        elif category in table.values():
            class_id = next(key for key, name in table.items() if name == category)
        else:
            report.problems.append(ann.Problem(
                "file", _relative(table_file, folder), "",
                f"类别表里没有 {category}（有 {', '.join(table.values())}），请指定 {category} 对应的 class id"))
            return
    report.class_id = class_id
    names = dict(table) if table is not None else {}
    if not every:
        names[class_id] = category  # The user's choice wins over the name in the table.
    images = _by_stem([path for path in files if ann.is_image(path)], folder, report.problems, "图片")
    label_files = [path for path in files if path.suffix == ".txt" and path.name != "classes.txt"]
    texts = _by_stem(label_files, folder, report.problems, " .txt")
    for stem in sorted(set(texts) - set(images)):
        report.problems.append(ann.Problem("file", _relative(texts[stem], folder), "", "没有同名图片"))
    for stem, path in sorted(images.items()):
        file = _relative(path, folder)
        if stem not in texts:
            report.problems.append(ann.Problem("file", file, "", "没有同名 .txt 标注"))
            continue
        try:
            image = ann.read_image(path)
            text = texts[stem].read_text(encoding="utf-8")
        except UnicodeDecodeError:
            report.problems.append(ann.Problem("file", _relative(texts[stem], folder), "", "标注不是文本文件"))
            continue
        except (ValueError, OSError) as error:
            report.problems.append(ann.Problem("file", file, "", str(error)))
            continue
        found, problems, skipped = ann.parse_yolo(text, image.width, image.height, _relative(texts[stem], folder),
                                                  names, keep=None if every else {class_id},
                                                  strict=table is not None)
        if every:
            found = _named(found, _relative(texts[stem], folder), "行", problems, refuse)
        report.skipped.update(skipped)
        if ann.settle(found, problems, file):
            item = Accepted(path, path.name, image.size, found, key=_relative(texts[stem], folder))
            _size_warnings(item, _relative(texts[stem], folder), "行", size_range, problems)
            report.accepted.append(item)
        report.problems.extend(problems)


def _check_labelme(folder, files, category, aliases, size_range, report, refuse=None):
    used_images = set()
    for path in [path for path in files if path.suffix.lower() == ".json"]:
        file = _relative(path, folder)
        try:
            document, image, image_name = ann.read_labelme(path)
        except (ValueError, OSError) as error:
            report.problems.append(ann.Problem("file", file, "", str(error)))
            continue
        if image_name:
            used_images.add(path.parent / image_name)
        found, problems, skipped = ann.parse_labelme(document, image.width, image.height, file,
                                                     aliases=aliases, keep=None if category == ALL else {category})
        if category == ALL:
            found = _named(found, file, "个 shape", problems, refuse)
        report.skipped.update(skipped)
        if ann.settle(found, problems, file):
            source = path.parent / image_name if image_name else path
            item = Accepted(source, image_name or f"{path.stem}.png", image.size, found,
                            None if image_name else image, key=file)
            _size_warnings(item, file, "个 shape", size_range, problems)
            report.accepted.append(item)
        report.problems.extend(problems)
    for path in files:
        if ann.is_image(path) and path not in used_images:
            report.problems.append(ann.Problem("warning", _relative(path, folder), "", "没有对应的 .json，未导入"))


def import_accepted(report, library_dir, category=None, ledger=None):
    """Copy the accepted images into an upload library with LabelMe JSON (F-IMP-2).

    A name that exists already gets _2, _3 ... Returns the new JSON files, relative to library_dir,
    to scan with library.scan(..., only=...).

    A name is taken by creating its JSON exclusively (O_EXCL), so two batches never get the same
    name, and kept in ledger (a .jsonl file, one line per item of the batch, keyed by its
    annotation file) right after. A second run of the batch writes each item to the name it took
    before instead of adding a copy; no other batch can have that name.
    """
    library_dir = Path(library_dir)
    library_dir.mkdir(parents=True, exist_ok=True)
    taken = {}
    if ledger is not None:
        ledger = Path(ledger)
        ledger.parent.mkdir(parents=True, exist_ok=True)
        if ledger.exists():
            for line in ledger.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    entry = json.loads(line)
                    taken[entry["key"]] = entry["name"]
    added = []
    for item in report.accepted:
        stem, suffix = Path(item.image_name).stem, Path(item.image_name).suffix.lower()
        key = item.key or str(item.image)
        name = taken.get(key)
        if name is None:
            name = _claim(library_dir, stem, suffix)
            if ledger is not None:
                with ledger.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps({"key": key, "name": name, "image": f"{name}{suffix}"},
                                            ensure_ascii=False) + "\n")
                taken[key] = name
        image_path = library_dir / f"{name}{suffix}"
        if item.embedded is not None:
            item.embedded.save(image_path)
        else:
            shutil.copyfile(item.image, image_path)
        # The class each annotation was read as: the category, or its own label with ALL.
        polygons = [(annotation.name, annotation.polygon.tolist()) for annotation in item.annotations]
        label = make_label(*item.size, polygons)
        write_json(library_dir / f"{name}.json", to_labelme(label, image_path.name))
        added.append(f"{name}.json")
    return added


def remove_imported(library_dir, ledger):
    """Take back what an unfinished batch wrote into library_dir (its ledger lists it). The
    ledger stays: the caller removes it once the rest of its clean-up is done. Returns the
    number of files removed."""
    ledger, removed = Path(ledger), 0
    if not ledger.exists():
        return 0
    for line in ledger.read_text(encoding="utf-8").splitlines():
        if line.strip():
            entry = json.loads(line)
            for name in (entry["image"], f"{entry['name']}.json"):
                path = Path(library_dir) / name
                if path.exists():
                    path.unlink()
                    removed += 1
    return removed


def _claim(library_dir, stem, suffix):
    """Take stem, stem_2, ... by creating the (empty) JSON with O_EXCL; it is written last."""
    count = 1
    while True:
        name = stem if count == 1 else f"{stem}_{count}"
        count += 1
        if (library_dir / f"{name}{suffix}").exists():
            continue
        try:
            os.close(os.open(library_dir / f"{name}.json", os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644))
        except FileExistsError:
            continue
        return name


def report_json(report):
    return json.dumps({"summary": report.summary(), "problems": [problem.as_dict() for problem in report.problems]},
                      ensure_ascii=False, indent=1)
