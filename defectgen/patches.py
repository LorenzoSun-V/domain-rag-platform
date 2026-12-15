"""Defect patches and blending masks for method A (PRD F-A-4, F-A-5, F-A-8, 5.4).

CPU only. The planner and the renderer both use transform_patch and window_size, so the fit check
at planning time and the window used at render time cannot disagree.
"""

import math

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

WINDOW_MARGIN = 48   # Context kept on each side of a patch in the FLUX window (px).
WINDOW_MIN = 256     # Smallest FLUX window side (px).
EDGE_MARGIN = 12     # Smallest distance between a patch and the image border (px).


def polygon_mask(points, width, height):
    """Binary L-mode mask (0/255) of one polygon, rasterised by PIL like the original scripts."""
    mask = Image.new("L", (int(width), int(height)), 0)
    flat = [(float(x), float(y)) for x, y in np.asarray(points, dtype=float).reshape(-1, 2)]
    if len(flat) >= 3:
        ImageDraw.Draw(mask).polygon(flat, fill=255)
    return mask


def band_mask(fg_mask, band_width):
    """Seam band = dilate(mask, r) AND NOT erode(mask, r); copied from foreground_background_compose."""
    arr = np.array(fg_mask)
    nonzero = arr > 0
    if not nonzero.any():
        return Image.new("L", fg_mask.size, 0)
    if band_width <= 0:
        return Image.fromarray((nonzero.astype(np.uint8) * 255), "L")
    r = max(1, int(band_width))
    rows = np.any(nonzero, axis=1)
    cols = np.any(nonzero, axis=0)
    min_dim = min(int(np.count_nonzero(rows)), int(np.count_nonzero(cols)))
    while r > 1 and min_dim < 4 * r:
        r = r // 2
    ksize = 2 * r + 1
    dilated = np.array(fg_mask.filter(ImageFilter.MaxFilter(ksize))) > 0
    eroded = np.array(fg_mask.filter(ImageFilter.MinFilter(ksize))) > 0
    band = dilated & (~eroded)
    return Image.fromarray((band.astype(np.uint8) * 255), "L")


def window_size(patch_width, patch_height):
    """FLUX window around a patch: the patch plus a margin on each side, a multiple of 16."""
    def side(value):
        return max(WINDOW_MIN, math.ceil((value + 2 * WINDOW_MARGIN) / 16) * 16)
    return side(patch_width), side(patch_height)


def fits(patch_width, patch_height, image_width, image_height):
    """F-A-8: the whole window must lie inside the image. The patch then fits with its edge margin."""
    window_width, window_height = window_size(patch_width, patch_height)
    return window_width <= image_width and window_height <= image_height


def position_range(patch_width, patch_height, image_width, image_height):
    """Allowed top-left corners of a patch: (x_low, x_high, y_low, y_high), inclusive."""
    return (EDGE_MARGIN, image_width - patch_width - EDGE_MARGIN,
            EDGE_MARGIN, image_height - patch_height - EDGE_MARGIN)


def tight_box(points, width, height):
    """Bounding box of a polygon in whole pixels, the same way the library scan crops labels."""
    left, top = np.maximum(np.floor(points.min(axis=0)).astype(int), 0)
    right, bottom = np.ceil(points.max(axis=0)).astype(int) + 1
    return int(left), int(top), int(min(right, width)), int(min(bottom, height))


def _layout(points, width, height, scale, rotation):
    """Where transform_patch moves the polygon: (how, moved points, size before the tight crop)."""
    turns = (rotation / 90) % 4
    if scale == 1.0 and turns == 0:
        return None, points, (width, height)
    if scale == 1.0 and turns == int(turns):
        moved = points.copy()
        for _ in range(int(turns)):
            moved = np.stack([moved[:, 1], width - moved[:, 0]], axis=1)
            width, height = height, width
        return int(turns), moved, (width, height)
    # cv2 puts pixel centres on integers; label polygons put pixel edges on integers.
    matrix = cv2.getRotationMatrix2D(((width - 1) / 2, (height - 1) / 2), rotation, scale)
    corners = np.array([[0, 0], [width, 0], [width, height], [0, height]], dtype=float)
    bounds = (corners - 0.5) @ matrix[:, :2].T + matrix[:, 2] + 0.5
    low, high = np.floor(bounds.min(axis=0)), np.ceil(bounds.max(axis=0))
    matrix[:, 2] -= low
    moved = (points - 0.5) @ matrix[:, :2].T + matrix[:, 2] + 0.5
    return matrix, moved, (int(high[0] - low[0]), int(high[1] - low[1]))


def transform_polygon(points, width, height, scale=1.0, rotation=0.0):
    """Polygon relative to the transformed patch, and the patch size, without touching pixels.

    width and height are the size of the untransformed crop. Planning uses this to check the fit
    (F-A-8) and to write the label; transform_patch gives the same polygon at render time.
    """
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    how, moved, (out_width, out_height) = _layout(points, width, height, scale, rotation)
    if how is None:
        return moved, (width, height)
    left, top, right, bottom = tight_box(moved, out_width, out_height)
    return moved - [left, top], (right - left, bottom - top)


def transform_patch(crop, points, scale=1.0, rotation=0.0):
    """Scale and rotate a defect crop; return (RGBA patch, polygon relative to the patch).

    The alpha channel is rasterised again from the transformed polygon instead of interpolating the
    old mask, so the patch never gets semi-transparent edges (PRD 5.4). Rotation is in degrees,
    counter-clockwise as displayed. Multiples of 90 degrees at scale 1 are exact pixel moves.
    """
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    how, moved, size = _layout(points, crop.width, crop.height, scale, rotation)
    if how is None:
        return crop, points
    rgb = np.asarray(crop.convert("RGB"))
    if isinstance(how, int):
        rgb = np.rot90(rgb, how)
    else:
        rgb = cv2.warpAffine(np.ascontiguousarray(rgb), how, size, flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)
    left, top, right, bottom = tight_box(moved, size[0], size[1])
    rgb, moved = rgb[top:bottom, left:right], moved - [left, top]
    patch = Image.fromarray(np.ascontiguousarray(rgb)).convert("RGBA")
    patch.putalpha(polygon_mask(moved, patch.width, patch.height))
    return patch, moved
