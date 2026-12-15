"""Choose library defects and positions (PRD F-A-2, F-A-3, F-A-8, F-A-9, F-B-4). CPU only.

Unused defects are placed as the original script placed them: the 30 closest camera views are
scored at the defect's original relative position, and the lowest score wins. With one defect per
image and no scaling or rotation this gives exactly the original choices. When every defect has
been used, the least-used ones are reused at new positions: REUSE_POSITIONS random positions are
scored and one of the REUSE_BEST lowest is picked at random (F-A-9). When none of the 30 closest
views can be placed at its own position, the random positions are tried for every defect of the
group in view order, so a crowded or small image fails only when no defect at all can be placed.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from .library import CONTEXT_GRID, CONTEXT_PAD
from .patches import EDGE_MARGIN, fits, polygon_mask, transform_polygon

VIEW_WEIGHT = 0.55     # F-A-3: weight of the camera-view difference.
TOP_VIEWS = 30         # Defects compared by colour, as in the original script.
REUSE_POSITIONS = 32   # F-A-9: random positions sampled for a reused defect.
REUSE_BEST = 8         # F-A-9: the pick is random among this many best positions.
GAP = 16               # F-A-2: smallest distance between two defects on one image (px).
ROTATIONS = ("none", "any", "right")


@dataclass
class Options:
    """Placement settings of a method A task (F-A-4, F-A-5) and the category limits (F-CAT-4)."""
    min_size: int = 8
    max_size: int = 320
    scale: tuple = (1.0, 1.0)
    rotation: str = "none"

    @property
    def transforms(self):
        return tuple(self.scale) != (1.0, 1.0) or self.rotation != "none"


@dataclass
class Placement:
    index: int            # Row in the pool.
    x: int
    y: int
    scale: float
    rotation: float
    points: np.ndarray    # Polygon relative to the transformed patch.
    size: tuple           # Transformed patch size.
    score: float
    reused: bool

    @property
    def polygon(self):
        return self.points + [self.x, self.y]


class Pool:
    """The library defects of one class that a task may use, with their use counts."""

    def __init__(self, entries, features):
        """entries: index records (with "library" added); features: arrays in the same order."""
        self.entries = entries
        self.signature = np.asarray(features["signature"], dtype=np.float32)
        self.context = np.asarray(features["context"], dtype=np.float32)
        self.ring = np.asarray(features["ring"], dtype=bool)
        self.sizes = np.array([entry["size"] for entry in entries], dtype=int).reshape(-1, 2)
        self.points = [np.asarray(entry["points"], dtype=float) for entry in entries]
        self.centers = np.array([[(entry["bbox_xyxy"][0] + entry["bbox_xyxy"][2]) / (2 * entry["image_size"][0]),
                                  (entry["bbox_xyxy"][1] + entry["bbox_xyxy"][3]) / (2 * entry["image_size"][1])]
                                 for entry in entries], dtype=float).reshape(-1, 2)
        self.counts = np.zeros(len(entries), dtype=int)

    def __len__(self):
        return len(self.entries)


def build_pool(libraries, category, options):
    """libraries: [(library id, records, features)]. Keep defects of the category whose size can be
    brought into the allowed range by the task's scale range (rotation is checked per draw)."""
    entries, rows = [], {"signature": [], "context": [], "ring": []}
    low, high = options.scale
    for library_id, records, features in libraries:
        for row, record in enumerate(records):
            if record["class"] != category:
                continue
            longest = max(record["size"])
            if longest * high < options.min_size or longest * low > options.max_size:
                continue
            entries.append({**record, "library": library_id})
            for key in rows:
                rows[key].append(features[key][row])
    features = {key: np.stack(value) if value else np.zeros((0,)) for key, value in rows.items()}
    return Pool(entries, features)


class Occupancy:
    """Defects already placed on one image, grown by `gap` pixels (F-A-2, F-B-9)."""

    def __init__(self, width, height, gap=GAP):
        self.width, self.height, self.gap = width, height, gap
        self.grown = []   # (left, top, bool mask)

    @staticmethod
    def _box(polygon, margin, width, height):
        low = np.floor(polygon.min(axis=0)).astype(int) - margin
        high = np.ceil(polygon.max(axis=0)).astype(int) + 1 + margin
        return max(low[0], 0), max(low[1], 0), min(high[0], width), min(high[1], height)

    def add(self, polygon):
        polygon = np.asarray(polygon, dtype=float)
        left, top, right, bottom = self._box(polygon, self.gap + 1, self.width, self.height)
        mask = np.asarray(polygon_mask(polygon - [left, top], right - left, bottom - top)) > 0
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * self.gap + 1, 2 * self.gap + 1))
        self.grown.append((left, top, cv2.dilate(mask.astype(np.uint8), kernel) > 0))

    def free(self, polygon):
        polygon = np.asarray(polygon, dtype=float)
        left, top, right, bottom = self._box(polygon, 0, self.width, self.height)
        for g_left, g_top, grown in self.grown:
            g_right, g_bottom = g_left + grown.shape[1], g_top + grown.shape[0]
            x0, y0, x1, y1 = max(left, g_left), max(top, g_top), min(right, g_right), min(bottom, g_bottom)
            if x0 >= x1 or y0 >= y1:
                continue
            mask = np.asarray(polygon_mask(polygon - [x0, y0], x1 - x0, y1 - y0)) > 0
            if np.any(mask & grown[y0 - g_top:y1 - g_top, x0 - g_left:x1 - g_left]):
                return False
        return True


class Target:
    """One background image prepared for scoring."""

    def __init__(self, rgb, signature):
        self.rgb = np.asarray(rgb)
        self.height, self.width = self.rgb.shape[:2]
        self.signature = np.asarray(signature, dtype=np.float32)

    def context(self, x, y, width, height):
        pad = CONTEXT_PAD
        crop = self.rgb[y - pad:y + height + pad, x - pad:x + width + pad]
        return cv2.resize(crop, (CONTEXT_GRID, CONTEXT_GRID), interpolation=cv2.INTER_AREA).astype(np.float32)


def _draw_transform(pool, index, options, rng):
    """Scale and rotation for one use of a defect, or None when the category range rules it out."""
    if not options.transforms:
        return 1.0, 0.0
    if options.rotation == "any":
        rotation = float(rng.uniform(0, 360))
    elif options.rotation == "right":
        rotation = float(rng.choice([0, 90, 180, 270]))
    else:
        rotation = 0.0
    width, height = pool.sizes[index]
    _, size = transform_polygon(pool.points[index], width, height, 1.0, rotation)
    low = max(options.scale[0], options.min_size / max(size))
    high = min(options.scale[1], options.max_size / max(size))
    if low > high:
        return None
    return (float(rng.uniform(low, high)) if high > low else float(low)), rotation


def _shape(pool, index, scale, rotation, target, options):
    """Transformed polygon and size, or None if it breaks F-A-8 or the size range."""
    width, height = pool.sizes[index]
    points, size = transform_polygon(pool.points[index], width, height, scale, rotation)
    if options.transforms and not options.min_size <= max(size) <= options.max_size:
        return None
    if not fits(size[0], size[1], target.width, target.height):
        return None
    return points, size


def _score(pool, index, view, target, x, y, size, rotation):
    """F-A-3 in float32, as the original computes it, so that near ties resolve the same way."""
    turns = int(round(rotation / 90)) % 4
    source, ring = np.rot90(pool.context[index], turns), np.rot90(pool.ring[index], turns)
    found = target.context(x, y, size[0], size[1])
    return VIEW_WEIGHT * view[index] + np.abs(source[ring] - found[ring]).mean() / 255


def _at_origin(pool, group, view, target, occupancy, rng, options):
    """Original placement: each of the closest views at its own relative position; best score wins."""
    ranked = group[np.argsort(view[group], kind="stable")][:TOP_VIEWS]
    best = None
    for index in ranked:
        transform = _draw_transform(pool, index, options, rng)
        shape = transform and _shape(pool, index, *transform, target, options)
        if not shape:
            continue
        points, (pw, ph) = shape
        x, y = np.round(pool.centers[index] * [target.width, target.height] - [pw / 2, ph / 2]).astype(int)
        x = int(np.clip(x, EDGE_MARGIN, target.width - pw - EDGE_MARGIN))
        y = int(np.clip(y, EDGE_MARGIN, target.height - ph - EDGE_MARGIN))
        if occupancy is not None and not occupancy.free(points + [x, y]):
            continue
        score = _score(pool, index, view, target, x, y, (pw, ph), transform[1])
        if best is None or score < best.score:
            best = Placement(int(index), x, y, transform[0], transform[1], points, (pw, ph), score, False)
    return best


def _at_random(pool, group, view, target, occupancy, rng, options):
    """F-A-9: sample positions for the closest view that can be placed; pick among the best few.

    Goes through the whole group, not only the TOP_VIEWS closest: with scaling, rotation or other
    defects already on the image, the closest views may all be unplaceable while others fit.
    """
    for index in group[np.argsort(view[group], kind="stable")]:
        transform = _draw_transform(pool, index, options, rng)
        shape = transform and _shape(pool, index, *transform, target, options)
        if not shape:
            continue
        points, (pw, ph) = shape
        xs = rng.integers(EDGE_MARGIN, target.width - pw - EDGE_MARGIN, size=REUSE_POSITIONS, endpoint=True)
        ys = rng.integers(EDGE_MARGIN, target.height - ph - EDGE_MARGIN, size=REUSE_POSITIONS, endpoint=True)
        scored = []
        for x, y in zip(xs.tolist(), ys.tolist()):
            if occupancy is None or occupancy.free(points + [x, y]):
                scored.append((_score(pool, index, view, target, x, y, (pw, ph), transform[1]), x, y))
        if not scored:
            continue
        scored.sort(key=lambda entry: entry[0])
        score, x, y = scored[int(rng.integers(min(REUSE_BEST, len(scored))))]
        return Placement(int(index), x, y, transform[0], transform[1], points, (pw, ph), score,
                         bool(pool.counts[index] > 0))
    return None


def place(pool, target, rng, options, occupancy=None):
    """Choose a defect and its position on target; None when nothing can be placed (F-A-8).

    Does not change the use counts; the caller adds 1 to pool.counts[placement.index].
    """
    if not len(pool):
        return None
    # One 1-D norm per defect, like the original; a batched norm sums in another order.
    view = np.array([np.linalg.norm(row - target.signature) for row in pool.signature], dtype=np.float32)
    every = np.arange(len(pool))
    if not options.transforms:
        every = every[[fits(w, h, target.width, target.height) for w, h in pool.sizes]]
        if not len(every):
            return None
    counts = pool.counts[every]
    for level in np.unique(counts):
        group = every[counts == level]
        found = _at_origin(pool, group, view, target, occupancy, rng, options) if level == 0 else None
        if found is None:
            found = _at_random(pool, group, view, target, occupancy, rng, options)
        if found is not None:
            return found
    return None


def reuse_estimate(candidates, needed):
    """F-A-9 confirmation text: candidates N, needed M, M - N reuses."""
    return {"candidates": candidates, "needed": needed, "reuses": max(needed - candidates, 0)}
