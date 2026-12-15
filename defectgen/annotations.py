"""Read YOLO segmentation and LabelMe polygon annotations with the checks of PRD 5.2.3.

The library scan (F-LIB-3) and the upload import (F-IMP-3) share these readers. A problem has one
of three levels: "file" (the image and its annotation are dropped), "annotation" (one line or shape
is dropped) and "warning" (handled as the PRD table says, listed in the report).
"""

from collections import Counter
from dataclasses import dataclass
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_EXTENSIONS = (".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp")
CLIP_TOLERANCE = 1.0  # LabelMe points up to this far outside the image are clipped (px).
MIN_AREA = 4.0        # Smallest polygon area after clipping (px²).


@dataclass
class Problem:
    level: str   # "file", "annotation" or "warning"
    file: str
    where: str   # "第 3 行", "第 2 个 shape" or ""
    reason: str

    def as_dict(self):
        return {"level": self.level, "file": self.file, "where": self.where, "reason": self.reason}


@dataclass
class Annotation:
    index: int            # YOLO line number or LabelMe shape number, from 1.
    name: str             # Class name.
    polygon: np.ndarray   # Pixel coordinates, shape (N, 2).


def is_image(path):
    return Path(path).suffix.lower() in IMAGE_EXTENSIONS


def polygon_area(points):
    x, y = points[:, 0], points[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def read_image(path):
    """Return an RGB image, or raise ValueError with a readable reason."""
    if not is_image(path):
        raise ValueError(f"不支持的图片格式 {Path(path).suffix}")
    try:
        with Image.open(path) as image:
            return image.convert("RGB")
    except Exception as error:  # PIL raises many types for broken files.
        raise ValueError(f"图片无法解码：{error}") from None


def _checked(points, width, height, file, where, problems, tolerance):
    """Clip a polygon to the image and check its area; return it, or None after a problem."""
    low, high = points.min(axis=0), points.max(axis=0)
    outside = max(float(-low.min()), float(high[0] - width), float(high[1] - height), 0.0)
    if outside > tolerance:
        problems.append(Problem("annotation", file, where, f"坐标超出图片范围 {outside:.1f} px"))
        return None
    if outside > 0:
        problems.append(Problem("warning", file, where, f"坐标超出图片 {outside:.2f} px，已裁到边界"))
        points = np.clip(points, 0, [width, height])
    if polygon_area(points) < MIN_AREA:
        problems.append(Problem("annotation", file, where, f"多边形面积小于 {MIN_AREA:g} px²"))
        return None
    return points


def parse_yolo(text, width, height, file, names, keep=None, strict=True):
    """Read one YOLO segmentation label.

    names maps class ids to class names. With strict, an id missing from names is an annotation
    error (the upload came with a class table); without it, such lines count as other classes.
    keep lists the ids to read; lines of other ids are skipped before their coordinates are checked
    and counted per class in the returned Counter (F-IMP-1). keep=None reads every id in names.
    """
    annotations, problems, skipped = [], [], Counter()
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        where = f"第 {number} 行"
        fields = line.split()
        try:
            class_id, values = int(fields[0]), [float(value) for value in fields[1:]]
        except ValueError:
            problems.append(Problem("annotation", file, where, "有非数字的内容"))
            continue
        if class_id not in names:
            if strict:
                problems.append(Problem("annotation", file, where, f"类别 ID {class_id} 不在类别表里"))
            else:
                skipped[f"ID {class_id}"] += 1
            continue
        if keep is not None and class_id not in keep:
            skipped[names[class_id]] += 1
            continue
        if len(values) < 6 or len(values) % 2:
            problems.append(Problem("annotation", file, where, "坐标个数必须是偶数，且至少 3 个点"))
            continue
        points = np.asarray(values, dtype=float).reshape(-1, 2)
        if not np.isfinite(points).all() or np.any((points < 0) | (points > 1)):
            problems.append(Problem("annotation", file, where, "坐标必须是 [0, 1] 内的有限数"))
            continue
        points = _checked(points * [width, height], width, height, file, where, problems, 0.0)
        if points is not None:
            annotations.append(Annotation(number, names[class_id], points))
    return annotations, problems, skipped


def read_labelme(path, readable=None):
    """Return (document, RGB image, image file name or None when taken from imageData).

    The image is looked up as PRD 5.2.3 says: imagePath with '\\' turned into '/', file name only,
    in the folder of the JSON; then an image with the same stem; then the embedded imageData.
    readable(path) -> message or None checks a file before it is read (PRD 8.2 read roots).
    Raises ValueError (unreadable) or FileNotFoundError (no image).
    """
    path = Path(path)
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"JSON 无法解析：{error}") from None
    except OSError as error:   # For example no read permission, or a broken NFS file.
        raise ValueError(f"无法读取：{error}") from None
    if not isinstance(document, dict):
        raise ValueError("JSON 顶层不是对象")
    image_path = str(document.get("imagePath") or "").replace("\\", "/")
    candidates = [path.parent / image_path.rsplit("/", 1)[-1]] if image_path.strip("/") else []
    candidates += [path.with_suffix(suffix) for suffix in IMAGE_EXTENSIONS]
    candidates += [path.with_suffix(suffix.upper()) for suffix in IMAGE_EXTENSIONS]
    for candidate in candidates:
        if candidate.is_file() and is_image(candidate):
            refused = readable and readable(candidate)
            if refused:
                raise ValueError(f"{candidate.name}：{refused}")
            return document, read_image(candidate), candidate.name
    if document.get("imageData"):
        try:
            with Image.open(io.BytesIO(base64.b64decode(document["imageData"]))) as image:
                return document, image.convert("RGB"), None
        except Exception as error:
            raise ValueError(f"imageData 无法解码：{error}") from None
    raise FileNotFoundError("找不到对应的图片")


def parse_labelme(document, width, height, file, aliases=None, keep=None):
    """Read the polygons of a LabelMe document.

    aliases maps raw labels to class names (F-IMP-7). keep lists the class names to read; shapes
    of other labels are skipped and counted per raw label. keep=None reads every polygon.
    """
    annotations, problems, skipped = [], [], Counter()
    declared = (document.get("imageWidth"), document.get("imageHeight"))
    if declared != (width, height):
        problems.append(Problem("file", file, "",
                                f"imageWidth/imageHeight 是 {declared[0]}×{declared[1]}，实际图片是 {width}×{height}"))
        return annotations, problems, skipped
    for number, shape in enumerate(document.get("shapes") or [], start=1):
        where = f"第 {number} 个 shape"
        if not isinstance(shape, dict):
            problems.append(Problem("annotation", file, where, "shape 格式不对"))
            continue
        label = str(shape.get("label", ""))
        name = (aliases or {}).get(label, label)
        if keep is not None and name not in keep:
            skipped[label] += 1
            continue
        kind = shape.get("shape_type") or "polygon"
        if kind != "polygon":
            problems.append(Problem("warning", file, where, f"shape_type 是 {kind}，已跳过"))
            continue
        try:
            points = np.asarray(shape.get("points") or [], dtype=float).reshape(-1, 2)
        except (TypeError, ValueError):
            problems.append(Problem("annotation", file, where, "points 格式不对"))
            continue
        if len(points) < 3:
            problems.append(Problem("annotation", file, where, "points 少于 3 个点"))
            continue
        if not np.isfinite(points).all():
            problems.append(Problem("annotation", file, where, "坐标必须是有限数"))
            continue
        points = _checked(points, width, height, file, where, problems, CLIP_TOLERANCE)
        if points is not None:
            annotations.append(Annotation(number, name, points))
    return annotations, problems, skipped


def settle(annotations, problems, file):
    """Per-image rules of PRD 5.2.3: return False when the image is not used.

    No annotation of the wanted classes is a warning (empty label); wanted annotations that all
    failed make a file-level error. A file-level problem already present also drops the image.
    """
    if any(problem.level == "file" for problem in problems):
        return False
    if annotations:
        return True
    if any(problem.level == "annotation" for problem in problems):
        problems.append(Problem("file", file, "", "这张图的标注全部不合格"))
    else:
        problems.append(Problem("warning", file, "", "没有归属类别的标注，这张图不导入"))
    return False


def crop_box(points, width, height):
    """Integer crop around a polygon, the way the original scripts cut defect crops."""
    left, top = np.floor(points.min(axis=0)).astype(int)
    right, bottom = np.ceil(points.max(axis=0)).astype(int) + 1
    return max(int(left), 0), max(int(top), 0), min(int(right), width), min(int(bottom), height)
