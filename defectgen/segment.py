"""Find the defect FLUX drew and check it against the request (method B).

Copied from generate_xc_surface_defects_with_prompt.py without behavioural changes.
"""

import math

import cv2
import numpy as np

MIN_DELTA = 8.0  # Smallest Lab distance that counts as a visible defect.
MIN_AREA = 12  # Pixels.


def to_lab(rgb):
    return cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)


def strongest_component(mask, delta):
    count, labels = cv2.connectedComponents(mask, connectivity=8)
    if count < 2:
        return None
    strength = np.bincount(labels.ravel(), weights=delta.ravel(), minlength=count)
    strength[0] = 0
    return (labels == strength.argmax()).astype(np.uint8)


def segment_defect(clean, drawn, region, length):
    """Return the mask of the drawn defect, or None when nothing visible was drawn."""
    drawn_lab = to_lab(drawn)
    delta = np.linalg.norm(drawn_lab - to_lab(clean), axis=2)
    delta = cv2.GaussianBlur(delta, (3, 3), 0)
    inside = region > 0
    outside = cv2.dilate(region, np.ones((9, 9), np.uint8)) == 0
    # Outside the region only VAE reconstruction error remains. It sets the noise floor.
    noise = float(np.percentile(delta[outside], 98)) if outside.any() else 0.0
    values = np.clip(delta[inside], 0, 255).astype(np.uint8).reshape(-1, 1)
    otsu, _ = cv2.threshold(values, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = ((delta > max(MIN_DELTA, noise, min(otsu, 25))) & inside).astype(np.uint8)
    main_part = strongest_component(mask, delta)
    if main_part is None:
        return None
    # A dark defect crossing a dark trace barely changes the image there, which splits the mask.
    # Bridge such gaps only where the drawn pixels have the color of the defect.
    size = int(np.clip(length * 0.2, 3, 31)) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    color = np.median(drawn_lab[main_part > 0], axis=0)
    same_color = np.linalg.norm(drawn_lab - color, axis=2) < 20
    bridged = (cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel) > 0) & same_color & inside
    mask = mask | bridged.astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    mask = strongest_component(mask, delta)
    if mask.sum() < MIN_AREA:
        return None
    # Polygon labels cannot express holes, so fill them.
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, contours, -1, 1, cv2.FILLED)
    return filled


def mask_to_polygon(mask):
    """Trace pixel borders at 4x scale so that one-pixel-wide parts keep their area."""
    scale = 4
    large = np.kron(mask, np.ones((scale, scale), np.uint8))
    contours, _ = cv2.findContours(large, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = cv2.approxPolyDP(max(contours, key=cv2.contourArea), scale * 0.4, True)
    return (contour.reshape(-1, 2) + 0.5) / scale


def compare_geometry(target, measured):
    """Return (error, accepted). Direction only matters for elongated targets."""
    ratio = measured["length"] / target["length"]
    error, accepted = abs(math.log(ratio)), 0.6 <= ratio <= 1.6
    if target["width"] / target["length"] <= 0.5:
        difference = abs(target["angle"] - measured["angle"]) % 180
        difference = min(difference, 180 - difference)
        error += difference / 45
        accepted = accepted and difference <= 25 and measured["width"] / measured["length"] <= 0.75
    return error, accepted


def compare_geometry_strict(target, measured):
    """Stricter check chosen in M1 (PRD F-RES-5): also limits width and aspect.

    On the 20 trial results it flags the two whose outline does not fit the drawn defect
    (SZXC_0811_Surface__OK_10 and 260919_045939_1, both Line) and passes the other 18.
    """
    ratio = measured["length"] / target["length"]
    width_ratio = measured["width"] / max(target["width"], 1e-6)
    aspect = measured["width"] / max(measured["length"], 1e-6)
    target_aspect = target["width"] / target["length"]
    error = abs(math.log(ratio)) + 0.5 * abs(math.log(max(width_ratio, 1e-6)))
    accepted = 0.7 <= ratio <= 1.5
    if target_aspect <= 0.5:
        difference = abs(target["angle"] - measured["angle"]) % 180
        difference = min(difference, 180 - difference)
        error += difference / 45
        accepted = accepted and difference <= 25 and aspect <= 0.5 and width_ratio <= 2.0
    else:
        accepted = accepted and aspect >= target_aspect / 2
    return error, accepted


CHECKS = {"original": compare_geometry, "strict": compare_geometry_strict}
