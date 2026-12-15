"""Fake renderer for the model service in M2 (PRD 11): no FLUX, no GPU, no torch.

It has the signature of defectgen.runner._render, so runner.render_item writes images, labels,
previews and records exactly as with the real model. Method A pastes the planned defect crops
with their alpha; method B darkens a rotated box of the requested size inside the planned
region. Plans are the real ones. Some method B defects are marked as not matching the request,
and a few are not drawn, so review marks and failed items show up on the pages.
"""

import cv2
import numpy as np
from PIL import Image

from defectgen import geometry


def render(job_dir, generator, embeds, plan, item, load_patch):
    with Image.open(job_dir / item["background"]) as image:
        result = image.convert("RGB")
    if plan["method"] == "A":
        defects = []
        for defect in item["defects"]:
            patch = load_patch(defect)
            x, y = defect["position_xy"]
            result.paste(patch.convert("RGB"), (int(x), int(y)), patch.getchannel("A"))
            defects.append({key: defect[key] for key in ("reference", "position_xy", "scale", "rotation", "reused")}
                           | {"polygon_xy": defect["polygon_xy"],
                              "roi_xyxy": [int(x), int(y), int(x) + patch.width, int(y) + patch.height]})
        return result, defects, None

    pixels, details = np.asarray(result).astype(np.float32), []
    for defect in item["defects"]:
        if defect["seed"] % 13 == 0:
            details.append({"drawn": False})
            continue
        target = defect["target"]
        center = np.asarray(defect["region_xy"], dtype=float).mean(axis=0)
        box = cv2.boxPoints((tuple(center), (target["length"], max(target["width"], 2.0)), -target["angle"]))
        mask = np.zeros(pixels.shape[:2], np.uint8)
        cv2.fillPoly(mask, [np.round(box).astype(np.int32)], 1)
        pixels[mask > 0] *= 0.35
        measured = geometry.measure(box)
        details.append({"drawn": True, "polygon_xy": box.tolist(), "measured": measured,
                        "matches_request": (defect["seed"] // 1000) % 4 != 1, "attempts": 1})
    if not any(detail["drawn"] for detail in details):
        attempts = item["params"]["max_attempts"]
        return None, details, f"每个缺陷都尝试了 {attempts} 次，没有画出缺陷"
    return Image.fromarray(pixels.clip(0, 255).astype(np.uint8)), [
        {key: defect[key] for key in ("prompt", "scene", "target", "geometry_reference", "seed")} | detail
        for defect, detail in zip(item["defects"], details)], None
