"""Library scan (PRD F-LIB-1, F-LIB-3, F-IMP-2): cut defect crops and placement features once.

A scan writes into a cache directory:

    crops/<crop_id>.png     RGBA defect crop, alpha = polygon (as the original scripts cut it)
    thumbs/<crop_id>.jpg    the defect with some surrounding context, for the library grid
    index.jsonl             one record per defect, in the row order of features.npz
    features.npz            signature (N, 288), context (N, 12, 12, 3), ring (N, 12, 12)
    report.json             counts, skipped labels and problems of the last scan

Generation only reads this cache, never the library images (F-LIB-3).
"""

from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
import hashlib
from dataclasses import dataclass, field
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageFilter

from . import annotations as ann
from .categories import check_name
from .labels import read_class_table
from .patches import polygon_mask

INDEX, FEATURES, REPORT = "index.jsonl", "features.npz", "report.json"
CONTEXT_PAD = 8      # Surroundings used by the placement score (px), as in the original scripts.
CONTEXT_GRID = 12
THUMB_SIZE = 128


@dataclass
class Spec:
    """A registered library (F-LIB-1, F-LIB-2)."""
    root: Path
    format: str                       # "yolo" or "labelme"
    subdirs: list = field(default_factory=list)  # YOLO: under images/; LabelMe: under root. [] = all.
    class_table: dict = None          # YOLO {id: name}, only when there is no classes.txt/data.yaml
    aliases: dict = None              # LabelMe raw label -> class name
    read_roots: list = None           # web service (PRD 8.2): files must resolve under one of these


def image_signature(rgb):
    """Camera-view signature: HSV histogram of the whole image (copied from the XC script)."""
    small = cv2.resize(rgb, (96, 96), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [12, 4, 6], [0, 180, 0, 256, 0, 256])
    return np.sqrt(hist.ravel() / hist.sum())


def local_context(image, bbox, points):
    """12x12 colours around a defect and the cells that are not covered by it (copied)."""
    x0, y0, x1, y1 = bbox
    pad = CONTEXT_PAD
    crop = np.asarray(image.crop((x0 - pad, y0 - pad, x1 + pad, y1 + pad)))
    grid = (CONTEXT_GRID, CONTEXT_GRID)
    context = cv2.resize(crop, grid, interpolation=cv2.INTER_AREA).astype(np.float32)
    region = polygon_mask(np.asarray(points) + pad, crop.shape[1], crop.shape[0])
    ring = np.asarray(region.filter(ImageFilter.MaxFilter(5)))
    coverage = cv2.resize(ring, grid, interpolation=cv2.INTER_AREA)
    ring = coverage < 128
    return context, ring if ring.any() else coverage == coverage.min()


def thumbnail(image, bbox):
    """The defect centred in a square view at least 64 px wide, at most THUMB_SIZE px."""
    x0, y0, x1, y1 = bbox
    side = min(max(64, 2 * max(x1 - x0, y1 - y0)), image.width, image.height)
    left = int(np.clip((x0 + x1 - side) // 2, 0, image.width - side))
    top = int(np.clip((y0 + y1 - side) // 2, 0, image.height - side))
    view = image.crop((left, top, left + side, top + side))
    view.thumbnail((THUMB_SIZE, THUMB_SIZE), Image.Resampling.LANCZOS)
    return view


def class_table(spec):
    """{id: name} of a YOLO library: classes.txt, then data.yaml, then the table given at registration."""
    for name in ("classes.txt", "data.yaml", "data.yml"):
        path = spec.root / name
        if path.is_file():
            if not _readable(spec, path):
                raise ValueError(f"{name}：{OUTSIDE}")
            return read_class_table(path.read_text(encoding="utf-8")), name
    if spec.class_table:
        return {int(key): str(value) for key, value in spec.class_table.items()}, "登记时填写"
    raise ValueError("YOLO 底库没有 classes.txt 或 data.yaml，登记时必须填写类别 ID 与类别名的对应关系")


def _files(folder, accept):
    return sorted(path for path in folder.rglob("*") if path.is_file() and accept(path))


def _folders(base, subdirs):
    """base, or base/sub for each sub. Raises ValueError for a missing folder or one outside base:
    rglob on a missing folder finds nothing, which would look like an empty library."""
    if not base.is_dir():
        raise ValueError(f"目录不存在：{base}")
    tops = []
    for sub in subdirs or [""]:
        top = base / sub
        if not top.resolve().is_relative_to(base.resolve()):
            raise ValueError(f"子目录 {sub} 不在 {base} 下")
        if not top.is_dir():
            raise ValueError(f"子目录不存在：{top}")
        tops.append(top)
    return tops


def list_sources(spec):
    """Files to scan: YOLO images, or LabelMe JSON files, relative to the root, sorted.

    Also returns file-level problems for YOLO labels without an image, and for images that share
    a stem (a.png and a.jpg would both take labels/a.txt; neither is scanned).
    """
    root, problems = spec.root, []
    if spec.format == "yolo":
        image_root, label_root = root / "images", root / "labels"
        found = [path for top in _folders(image_root, spec.subdirs) for path in _files(top, ann.is_image)]
        groups = defaultdict(list)
        for path in found:
            groups[path.relative_to(image_root).with_suffix("")].append(path)
        sources = []   # Same order as before the duplicate check, so crop ids and plans do not move.
        for path in found:
            group = groups[path.relative_to(image_root).with_suffix("")]
            if len(group) == 1:
                sources.append(path)
            else:
                problems.append(ann.Problem("file", str(path.relative_to(root)), "",
                                            f"有 {len(group)} 张同名图片，共用一个 .txt 标注，都没有扫描"))
        stems = set(groups)
        label_tops = [label_root / sub for sub in spec.subdirs] if spec.subdirs else [label_root]
        for top in label_tops:
            for label in _files(top, lambda path: path.suffix == ".txt"):
                if label.relative_to(label_root).with_suffix("") not in stems:
                    problems.append(ann.Problem("file", str(label.relative_to(root)), "", "没有同名图片"))
    elif spec.format == "labelme":
        sources = [path for top in _folders(root, spec.subdirs)
                   for path in _files(top, lambda path: path.suffix.lower() == ".json")]
    else:
        raise ValueError(f"未知的底库格式 {spec.format}")
    return [str(path.relative_to(root)) for path in sources], problems


def crop_id_for(relative, number, taken):
    """Stable id from the source path and the line or shape number, e.g. train_SZXC_1_001."""
    path = Path(relative)
    if path.parts and path.parts[0] == "images":
        path = path.relative_to("images")
    base = "_".join(path.with_suffix("").parts) + f"_{number:03d}"
    crop_id, count = base, 1
    while crop_id in taken:
        count += 1
        crop_id = f"{base}-{count}"
    taken.add(crop_id)
    return crop_id


OUTSIDE = "文件（或它指向的位置）不在允许读取的目录内，跳过"


def _readable(spec, path):
    """PRD 8.2: with read_roots set, a file (a symbolic link followed) must stay inside them."""
    if spec.read_roots is None:
        return True
    resolved = Path(path).resolve()
    return any(resolved.is_relative_to(Path(root).resolve()) for root in spec.read_roots)


def _read_source(spec, relative, names):
    """Return (image, image path or None, label path, annotations, problems, skipped)."""
    path = spec.root / relative
    if not _readable(spec, path):
        return None, None, relative, [], [ann.Problem("file", relative, "", OUTSIDE)], Counter()
    if spec.format == "yolo":
        label = (spec.root / "labels" / Path(relative).relative_to("images")).with_suffix(".txt")
        label_name = str(label.relative_to(spec.root))
        if not label.is_file():
            return None, None, label_name, [], [ann.Problem("file", relative, "", "没有同名 .txt 标注")], Counter()
        if not _readable(spec, label):
            return None, None, label_name, [], [ann.Problem("file", label_name, "", OUTSIDE)], Counter()
        try:
            image = ann.read_image(path)
            text = label.read_text(encoding="utf-8")
        except (ValueError, OSError) as error:   # UnicodeDecodeError is a ValueError.
            return None, None, label_name, [], [ann.Problem("file", relative, "", str(error))], Counter()
        found, problems, skipped = ann.parse_yolo(text, image.width, image.height, relative, names)
        return image, relative, label_name, found, problems, skipped
    try:   # the image is checked before it is read, like the JSON above
        document, image, image_name = ann.read_labelme(
            path, readable=lambda candidate: None if _readable(spec, candidate) else OUTSIDE)
    except (ValueError, OSError) as error:
        return None, None, relative, [], [ann.Problem("file", relative, "", str(error))], Counter()
    image_path = str(Path(relative).with_name(image_name)) if image_name else None
    found, problems, skipped = ann.parse_labelme(document, image.width, image.height, relative,
                                                 aliases=spec.aliases)
    return image, image_path, relative, found, problems, skipped


def scan(spec, out_dir, only=None, progress=None):
    """Scan a library into out_dir and return the report.

    only: relative source files to add to an existing cache (F-IMP-2); the rest of the cache is
    kept as it is. Without only, out_dir must be new or empty (F-LIB-6 scans into a new directory).
    """
    started = time.perf_counter()
    out_dir = Path(out_dir)
    (out_dir / "crops").mkdir(parents=True, exist_ok=True)
    (out_dir / "thumbs").mkdir(exist_ok=True)
    records, features = load_index(out_dir) if only is not None else ([], None)
    taken = {record["crop_id"] for record in records}
    names, table_source = class_table(spec) if spec.format == "yolo" else (None, None)

    if only is None:
        sources, problems = list_sources(spec)
    else:
        sources, problems = sorted(only), []
    skipped, new_rows = Counter(), {"signature": [], "context": [], "ring": []}
    used_images = 0
    for number, relative in enumerate(sources, start=1):
        image, image_path, label_path, found, found_problems, found_skipped = _read_source(spec, relative, names)
        skipped.update(found_skipped)
        keep = []
        for item in found:
            if check_name(item.name) is None:
                keep.append(item)
            else:
                skipped[item.name] += 1
        if image is not None and not ann.settle(keep, found_problems, relative):
            keep = []
        problems.extend(found_problems)
        if keep:
            used_images += 1
            signature = image_signature(np.asarray(image))
        for item in keep:
            bbox = ann.crop_box(item.polygon, image.width, image.height)
            points = item.polygon - bbox[:2]
            crop_id = crop_id_for(relative, item.index, taken)
            crop = image.crop(bbox).convert("RGBA")
            crop.putalpha(polygon_mask(points, crop.width, crop.height))
            crop.save(out_dir / "crops" / f"{crop_id}.png")
            thumbnail(image, bbox).save(out_dir / "thumbs" / f"{crop_id}.jpg", quality=90)
            context, ring = local_context(image, bbox, points)
            records.append({
                "crop_id": crop_id, "class": item.name, "source": relative, "image": image_path,
                "label": label_path, "line": item.index, "image_size": [image.width, image.height],
                "bbox_xyxy": [int(value) for value in bbox], "size": [crop.width, crop.height],
                "points": points.tolist(),
            })
            new_rows["signature"].append(signature)
            new_rows["context"].append(context)
            new_rows["ring"].append(ring)
        if progress:
            progress(number, len(sources))

    stacked = {key: np.stack(rows) if rows else None for key, rows in new_rows.items()}
    if features is not None and stacked["signature"] is not None:
        features = {key: np.concatenate([features[key], stacked[key]]) for key in features}
    elif features is None:
        features = stacked
    _write_index(out_dir, records, features)
    report = {
        "scanned_files": len(sources), "used_images": used_images,
        "defects": dict(Counter(record["class"] for record in records)),
        "added": len(new_rows["signature"]),
        "skipped": dict(skipped), "class_table": table_source,
        "problems": [problem.as_dict() for problem in problems],
        "seconds": round(time.perf_counter() - started, 2),
    }
    (out_dir / REPORT).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    return report


def _write_index(out_dir, records, features):
    temporary = out_dir / (INDEX + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for record in records:
            print(json.dumps(record, ensure_ascii=False), file=stream)
    if features.get("signature") is None:
        features = {"signature": np.zeros((0, 288), np.float32),
                    "context": np.zeros((0, CONTEXT_GRID, CONTEXT_GRID, 3), np.float32),
                    "ring": np.zeros((0, CONTEXT_GRID, CONTEXT_GRID), bool)}
    with (out_dir / (FEATURES + ".tmp")).open("wb") as stream:
        np.savez(stream, **features)
    # An incremental scan rewrites a cache in use: readers must not see new features with the old index.
    with index_lock([out_dir], exclusive=True) if (out_dir / INDEX).exists() else ExitStack():
        (out_dir / (FEATURES + ".tmp")).replace(out_dir / FEATURES)
        temporary.replace(out_dir / INDEX)


# Where index_lock keeps its lock files. The web and model services set it to a folder on the
# local disk (next to the SQLite file): flock on NFS turns into a per-process POSIX lock, which
# closing any descriptor of the file releases, so nested or concurrent holders would drop it.
# None (the CLI): next to each cache.
LOCK_DIR = None


def lock_path(cache):
    cache = os.path.abspath(cache)   # Not resolve(): the same name before and after a swap.
    if LOCK_DIR is None:
        return Path(cache + ".lock")
    return Path(LOCK_DIR) / (hashlib.sha1(cache.encode()).hexdigest()[:16] + ".lock")


@contextmanager
def index_lock(caches, exclusive=False):
    """F-LIB-6: readers of a cache (planning, previews) hold a shared lock; replacing a cache or
    its index takes it exclusively, across the web and model service processes. Where the lock
    file cannot be created (a read-only folder used from the CLI) the cache is read unlocked."""
    import fcntl

    with ExitStack() as stack:
        for path in sorted({str(lock_path(cache)) for cache in caches}):
            try:
                stream = stack.enter_context(open(path, "a+"))
            except OSError:
                continue
            fcntl.flock(stream, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)   # Released on close.
        yield


def load_index(out_dir):
    """Return (records, features); empty when the cache has no index yet."""
    out_dir = Path(out_dir)
    with index_lock([out_dir]):
        if not (out_dir / INDEX).is_file():
            return [], None
        records = [json.loads(line) for line in (out_dir / INDEX).read_text(encoding="utf-8").splitlines() if line]
        with np.load(out_dir / FEATURES) as data:
            features = {key: data[key] for key in ("signature", "context", "ring")}
    if len(features["signature"]) != len(records):
        raise ValueError(f"{out_dir} 的索引和特征行数不一致")
    return records, features
