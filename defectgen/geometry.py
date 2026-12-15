"""Prompt checks and defect geometry for method B (PRD F-B-1, F-B-2).

parse_geometry, measure, resolve_geometry, region_polygon and place_region are copied from
generate_xc_surface_defects_with_prompt.py without behavioural changes. This module does not
import torch, so the web service can call parse_geometry for the live preview.
"""

import math
import re

import cv2
import numpy as np

SIZE_WORDS = {"tiny": 16, "small": 32, "medium": 64, "large": 128}
DIRECTION_WORDS = {"horizontal": 0, "vertical": 90, "diagonal": 45}
ROUND_WORDS = r"\b(round|circular|circle|dot|disc|spherical)\b"
THIN_WORDS = r"\b(thin|elongated|slender|linear|line|fiber|fibre|hair|scratch|crack)\b"

# CJK ideographs, CJK symbols and punctuation, and full-width forms (，；（）！ ...).
# The degree sign and the multiplication sign are outside these ranges and stay allowed.
_NON_ENGLISH = re.compile(r"[　-〿㐀-鿿豈-﫿＀-￯]")


def check_prompt(text):
    """Return an error message, or None when the prompt can be given to FLUX (F-B-1)."""
    if not text or not text.strip():
        return "提示词为空"
    found = _NON_ENGLISH.search(text)
    if found:
        return (f"提示词必须是英文，第 {found.start() + 1} 个字符 {found.group()!r} 是中文或全角符号："
                "FLUX 的文本编码器不理解中文")
    return None


def first_word(text, words):
    match = re.search(r"\b(" + "|".join(words) + r")(?:ly)?\b", text)
    return words[match.group(1)] if match else None


def parse_geometry(prompt):
    """Return length, width (px), angle (degrees) and aspect; None where the prompt is silent."""
    text = prompt.lower()
    number, unit = r"(\d+(?:\.\d+)?)", r"[\s-]*(?:px|pixels?)\b"
    length = width = None
    pair = re.search(number + r"(?:" + unit + r")?\s*[x×]\s*" + number + unit, text)
    if pair:
        length, width = sorted(map(float, pair.groups()), reverse=True)
    else:
        for match in re.finditer(number + unit + r"[\s-]*(in diameter|diameter|wide|thick|in width)?", text):
            value, kind = float(match.group(1)), match.group(2)
            if kind and "diameter" in kind:
                length = width = value
            elif kind:
                width = value if width is None else width
            elif length is None:
                length = value
    if length is None:
        length = first_word(text, SIZE_WORDS)

    degrees = re.search(r"(-?\d+(?:\.\d+)?)[\s-]*(?:°|degrees?\b|deg\b)", text)
    angle = float(degrees.group(1)) if degrees else first_word(text, DIRECTION_WORDS)
    aspect = None
    if re.search(ROUND_WORDS, text):
        aspect = 1.0
    elif re.search(THIN_WORDS, text):
        aspect = 0.1
    return {"length": length, "width": width, "angle": angle, "aspect": aspect}


def measure(points):
    """Length, width and direction of a point set, using the same convention as the prompt."""
    (_, _), (w, h), angle = cv2.minAreaRect(np.asarray(points, dtype=np.float32))
    if w < h:
        w, h, angle = h, w, angle + 90
    return {"length": float(w), "width": float(h), "angle": float(-angle % 180)}


def resolve_geometry(requested, reference, rng):
    """Fill attributes missing from the prompt with those of the reference defect."""
    length, width, angle, aspect = (requested[key] for key in ("length", "width", "angle", "aspect"))
    if reference is None:
        reference = {"length": 48.0, "width": 34.0, "angle": float(rng.uniform(0, 180))}
    if aspect is None:
        aspect = reference["width"] / max(reference["length"], 1.0)
        if angle is not None:
            aspect = min(aspect, 0.4)  # A direction is only visible on an elongated defect.
    if length is None:
        length = max(reference["length"], width or 0)
    if width is None:
        width = length * aspect
    width = max(width, 2.0)
    if width > length:
        length, width = width, length
    return {"length": float(length), "width": float(width),
            "angle": float(reference["angle"] if angle is None else angle) % 180}


RANGE_KEYS = ("length", "width", "angle")
RANGE_NAMES = {"length": "长度", "width": "宽度", "angle": "角度"}
# Words that describe a size without a number. parse_geometry reads SIZE_WORDS as a length; these
# it cannot read, yet FLUX follows them: in M1 "a short straight dark hair" with a length range of
# 80-160 px came out 22-72 px long.
SIZE_HINTS = r"\b(short|long|big|huge|little|mini|minute|massive|wide|narrow)\b"


def read_ranges(raw):
    """F-B-3: ranges as the command line, the form or the API give them, {key: [low, high]} (an
    empty value = no range). Returns ({key: (low, high)}, None) or ({}, a message for the user)."""
    if not raw:
        return {}, None
    if not isinstance(raw, dict):
        return {}, '范围的格式不对，要写成 {"length": [80, 160]}'
    ranges = {}
    for key, bounds in raw.items():
        if bounds is None or bounds == "" or bounds == []:
            continue
        if not isinstance(bounds, (list, tuple)):
            return {}, f"{key} 的范围要写两个数，如 {key}=80,160"
        try:
            values = tuple(float(value) for value in bounds)
        except (TypeError, ValueError):
            return {}, "范围要填数字"
        if not all(math.isfinite(value) for value in values):
            return {}, "范围要填数字"
        ranges[key] = values
    error = check_ranges(ranges)
    return ({}, error) if error else (ranges, None)


def check_ranges(ranges):
    """Return an error message, or None when every range is {key: (low, high)} as F-B-3 allows."""
    for key, bounds in (ranges or {}).items():
        if key not in RANGE_KEYS:
            return f"未知的范围 {key}，只能是 {'、'.join(RANGE_KEYS)}"
        if bounds is None:
            continue
        if len(bounds) != 2:
            return f"{key} 的范围要写两个数，如 {key}=80,160"
        low, high = bounds
        if low > high:
            return f"{key} 的范围 {low:g}～{high:g}：下限大于上限"
        if key != "angle" and low <= 0:
            return f"{key} 的范围要大于 0"
    return None


def range_conflicts(prompt, ranges):
    """F-B-3: (keys set both in the prompt and as a range, size words to warn about).

    A key in both places is an error; a size word with a length or width range is only a warning,
    because the word may describe something else.
    """
    parsed = parse_geometry(prompt)
    active = [key for key, bounds in (ranges or {}).items() if bounds is not None]
    clash = [key for key in active if parsed.get(key) is not None]
    words = []
    if {"length", "width"} & set(active):
        words = sorted(set(re.findall(SIZE_HINTS, prompt.lower())))
    return clash, words


def apply_ranges(requested, ranges, rng):
    """Replace prompt values with random draws from user ranges (F-B-3), one draw per defect."""
    result = dict(requested)
    for key, bounds in (ranges or {}).items():
        if bounds is not None:
            low, high = bounds
            result[key] = float(rng.uniform(low, high))
    return result


def region_polygon(geometry, center):
    """Repaint region: slightly larger than the defect so that FLUX can draw its own outline."""
    length = geometry["length"] * 1.15 + 4
    width = max(geometry["width"] * 1.3 + 4, geometry["length"] * 0.25)
    return cv2.boxPoints((tuple(map(float, center)), (length, width), -geometry["angle"]))


def center_range(geometry, size):
    """Lowest and highest region centers that keep the region inside an image of this size."""
    corners = region_polygon(geometry, (0, 0))
    low, high = 2 - corners.min(axis=0), np.array(size) - 3 - corners.max(axis=0)
    if np.any(low > high):
        raise ValueError(f"a {geometry['length']:.0f} px defect does not fit in a {size[0]}x{size[1]} image")
    return low, high


def place_region(geometry, center, size):
    """Move the region inside the image if needed."""
    low, high = center_range(geometry, size)
    return np.clip(center, low, high)


def crop_box(polygon, size):
    """Square context around the region, limited by the image."""
    low, high = polygon.min(axis=0), polygon.max(axis=0)
    side = max(128, math.ceil(float((high - low).max()) * 2))
    box = []
    for middle, limit in zip((low + high) / 2, size):
        extent = min(side, limit)
        start = int(np.clip(round(middle - extent / 2), 0, limit - extent))
        box.append((start, start + extent))
    return box[0][0], box[1][0], box[0][1], box[1][1]
