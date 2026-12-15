"""Render one result item with FLUX Fill (PRD 9.2: render_a, render_b).

Both renderers only read the plan item and files in the task directory, never the library cache
(F-JOB-12). A result item may hold several defects; they are rendered one after another on the
same image. The per-defect code is copied from the XC scripts without behavioural changes.
"""

import cv2
import numpy as np
from PIL import Image, ImageChops, ImageFilter

from . import geometry, segment
from .tokens import b_prompt_text  # noqa: F401  (also importable from here)
from .patches import band_mask, window_size

SEAM_OPACITY = 0.55
A_GUIDANCE = 20.0


def _flux(generator, embeds, image, mask, width, height, guidance, steps, seed):
    import torch

    prompt_embeds, pooled = embeds
    with torch.inference_mode():
        return generator.pipe(
            image=image, mask_image=mask, height=height, width=width,
            prompt_embeds=prompt_embeds, pooled_prompt_embeds=pooled,
            strength=1.0, guidance_scale=guidance, num_inference_steps=steps,
            generator=torch.Generator("cpu").manual_seed(seed),
        ).images[0]


def paste_with_seam(generator, embeds, background, patch, x, y, radius, seed, steps):
    """Paste an RGBA patch and let FLUX repaint only the exterior seam. Modifies background."""
    pw, ph = patch.size
    width, height = window_size(pw, ph)
    left = min(max(0, x + (pw - width) // 2), background.width - width)
    top = min(max(0, y + (ph - height) // 2), background.height - height)
    if left < 0 or top < 0:
        raise ValueError(f"{pw}x{ph} patch needs a {width}x{height} window, image is "
                         f"{background.width}x{background.height}")
    source = background.crop((left, top, left + width, top + height)).convert("RGBA")
    source.alpha_composite(patch, (x - left, y - top))
    pasted = source.convert("RGB")
    polygon = Image.new("L", pasted.size)
    polygon.paste(patch.getchannel("A"), (x - left, y - top))
    band = band_mask(polygon, radius)
    filled = _flux(generator, embeds, pasted, band, width, height, A_GUIDANCE, steps, seed)
    # Keep donor pixels and use the diffusion output only along the exterior seam.
    exterior = ImageChops.subtract(band, polygon)
    opacity = ImageChops.multiply(exterior, exterior.filter(ImageFilter.GaussianBlur(1.0)))
    opacity = opacity.point(lambda value: int(value * SEAM_OPACITY))
    background.paste(Image.composite(filled, pasted, opacity), (left, top))
    return [left, top, left + width, top + height]


def render_a(generator, embeds, background, item, load_patch):
    """Method A. load_patch(defect) returns the transformed RGBA patch of one planned defect.

    Returns (image, per-defect details). The labels are the planned polygons.
    """
    result = background.copy()
    details = []
    for defect in item["defects"]:
        patch = load_patch(defect)
        x, y = defect["position_xy"]
        prompt = defect.get("prompt") or item["prompt"]
        roi = paste_with_seam(generator, embeds[prompt], result, patch, int(x), int(y),
                              defect["radius"], defect["seed"], item["steps"])
        details.append({"polygon_xy": defect["polygon_xy"], "roi_xyxy": roi})
    return result, details


def _draw(generator, embeds, clean, region, seed, params):
    """Repaint the region at a higher resolution and return the crop at its original size."""
    height, width = clean.shape[:2]
    scale = params["resolution"] / max(width, height)
    gen_w, gen_h = (max(256, round(value * scale / 16) * 16) for value in (width, height))
    drawn = _flux(
        generator, embeds,
        Image.fromarray(clean).resize((gen_w, gen_h), Image.Resampling.LANCZOS),
        Image.fromarray(region * 255).resize((gen_w, gen_h), Image.Resampling.NEAREST),
        gen_w, gen_h, params["guidance"], params["steps"], seed,
    ).convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
    drawn = np.asarray(drawn).astype(np.float32)
    # Remove the global color shift introduced by the VAE.
    outside = region == 0
    drawn -= np.median(drawn[outside] - clean[outside], axis=0)
    return np.clip(drawn, 0, 255)


def draw_defect(generator, embeds, image, defect, params):
    """Draw one defect into a copy of image; return (image, details) or None if nothing was drawn."""
    polygon = np.array(defect["region_xy"])
    left, top, right, bottom = geometry.crop_box(polygon, image.size)
    clean = np.asarray(image.crop((left, top, right, bottom)))
    region = np.zeros(clean.shape[:2], np.uint8)
    cv2.fillPoly(region, [np.round(polygon - [left, top]).astype(np.int32)], 1)

    # "original" reproduces the XC script; plans of new tasks ask for "strict" (M1, F-RES-5).
    check = segment.CHECKS[params.get("check", "original")]
    best = None
    for attempt in range(params["max_attempts"]):
        seed = defect["seed"] + attempt
        drawn = _draw(generator, embeds, clean, region, seed, params)
        mask = segment.segment_defect(clean, drawn, region, defect["target"]["length"])
        if mask is None:
            continue
        outline = segment.mask_to_polygon(mask)
        measured = geometry.measure(outline)
        error, accepted = check(defect["target"], measured)
        if best is None or (accepted, -error) > (best["accepted"], -best["error"]):
            best = {"accepted": accepted, "error": error, "seed": seed, "attempts": attempt + 1,
                    "measured": measured, "outline": outline, "drawn": drawn, "mask": mask}
        if accepted:
            break
    if best is None:
        return None

    # Blend only the labelled defect, with a soft edge of about two pixels.
    solid = cv2.dilate(best["mask"], np.ones((3, 3), np.uint8)).astype(np.float32)
    alpha = np.maximum(cv2.GaussianBlur(solid, (5, 5), 0), best["mask"])[..., None]
    blended = np.round(best["drawn"] * alpha + clean * (1 - alpha)).astype(np.uint8)
    result = image.copy()
    result.paste(Image.fromarray(blended), (left, top))
    return result, {
        "matches_request": bool(best["accepted"]),
        "measured": best["measured"],
        "used_seed": best["seed"],
        "attempts": best["attempts"],
        "polygon_xy": (best["outline"] + [left, top]).tolist(),
        "roi_xyxy": [left, top, right, bottom],
    }


def render_b(generator, embeds, background, item):
    """Method B. Only single-class jobs allow partial results (F-B-9).

    Returns (image, per-defect details), with image None when no defect was drawn at all.
    """
    result, details = background, []
    for defect in item["defects"]:
        text = b_prompt_text(defect["prompt"], defect["scene"])
        outcome = draw_defect(generator, embeds[text], result, defect, item["params"])
        if outcome is None:
            details.append({"drawn": False})
            if "requested_classes" in item:
                # A mixed output needs every instance. Avoid spending GPU time on unused slots.
                return None, details
            continue
        result, info = outcome
        details.append({"drawn": True, **info})
    if not any(info["drawn"] for info in details):
        return None, details
    return result, details
