"""Internal labels and the two export formats (PRD F-CAT-6, 7.1, 7.3).

Internal labels keep pixel coordinates (floats) plus the image size, one polygon per defect.
YOLO export normalises and clips to [0, 1]; LabelMe export writes the pixel coordinates as is.
"""

import json
import re

import numpy as np

LABELME_VERSION = "5.5.0"


def make_label(width, height, defects):
    """defects: iterable of (class_name, polygon) with polygon as [[x, y], ...] in pixels."""
    return {
        "width": int(width),
        "height": int(height),
        "defects": [{"class": name, "polygon": [[float(x), float(y)] for x, y in polygon]}
                    for name, polygon in defects],
    }


def to_yolo(label, class_ids):
    """Return the text of a YOLO segmentation label: one line per defect."""
    size = np.array([label["width"], label["height"]], dtype=float)
    lines = []
    for defect in label["defects"]:
        points = np.clip(np.asarray(defect["polygon"], dtype=float) / size, 0, 1)
        values = " ".join(f"{value:.8f}" for value in points.flat)
        lines.append(f"{class_ids[defect['class']]} {values}")
    return "\n".join(lines) + "\n"


def to_labelme(label, image_name):
    """Return a LabelMe JSON document that sits next to the image (imageData is not embedded)."""
    shapes = [{
        "label": defect["class"],
        "points": defect["polygon"],
        "group_id": None,
        "description": "",
        "shape_type": "polygon",
        "flags": {},
        "mask": None,
    } for defect in label["defects"]]
    return {
        "version": LABELME_VERSION,
        "flags": {},
        "shapes": shapes,
        "imagePath": image_name,
        "imageData": None,
        "imageHeight": label["height"],
        "imageWidth": label["width"],
    }


def read_class_table(text):
    """Read classes.txt content or data.yaml into {id: name} (F-LIB-1). Gaps in ids are allowed.

    `names` may be a list or a dict such as {0: Dirty, 1: Line}.
    """
    import yaml

    stripped = text.strip()
    if not stripped:
        raise ValueError("类别表为空")
    names = None
    if re.search(r"^\s*names\s*:", stripped, re.M):
        try:
            document = yaml.safe_load(stripped)
        except yaml.YAMLError as error:
            raise ValueError(f"data.yaml 无法解析：{error}") from None
        names = document.get("names") if isinstance(document, dict) else None
        if names is None:
            raise ValueError("data.yaml 里没有 names")
    if names is None:
        names = [line.strip() for line in stripped.splitlines() if line.strip()]
    if isinstance(names, dict):
        table = {}
        for key, name in names.items():
            try:
                table[int(key)] = str(name)
            except (TypeError, ValueError):
                raise ValueError("names 的键必须是整数 ID") from None
    elif isinstance(names, list):
        table = {index: str(name) for index, name in enumerate(names)}
    else:
        raise ValueError("names 必须是列表或字典")
    if len(set(table.values())) != len(table):
        raise ValueError("类别表里有重复的类别名")
    return dict(sorted(table.items()))


def parse_class_names(text):
    """Read a class table for export (F-CAT-6): ids must run from 0 without gaps, because
    classes.txt encodes the id as the line number. Returns the names in id order."""
    table = read_class_table(text)
    ids = list(table)
    if ids != list(range(len(ids))):
        raise ValueError(f"类别 ID 必须从 0 开始连续，实际是 {ids}")
    return list(table.values())


def table_with(names, category):
    """Append the task's category when the table lacks it; return (names, id of the category)."""
    names = list(names)
    if category not in names:
        names.append(category)
    return names, names.index(category)


def task_table(names, category):
    """Preserve existing training IDs and append missing classes in task order."""
    result, ids = list(names), {}
    for name in category.split("+"):
        result, ids[name] = table_with(result, name)
    return result, ids


def write_json(path, document):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(document, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    temporary.replace(path)
