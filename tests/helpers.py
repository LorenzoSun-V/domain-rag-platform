"""Small synthetic images and libraries for the tests."""

import json
from pathlib import Path

import numpy as np
from PIL import Image


def textured(width, height, seed=0):
    """An RGB image with some texture, so that colour scores are not all equal."""
    rng = np.random.default_rng(seed)
    base = rng.integers(60, 200, size=(height // 8 + 1, width // 8 + 1, 3), dtype=np.uint8)
    image = Image.fromarray(base).resize((width, height), Image.Resampling.BILINEAR)
    noise = rng.integers(-6, 7, size=(height, width, 3))
    return Image.fromarray(np.clip(np.asarray(image).astype(int) + noise, 0, 255).astype(np.uint8))


def write_yolo_library(root, images):
    """images: {relative stem under images/: (size, [(class_id, [[x, y], ...] in pixels)])}."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    (root / "classes.txt").write_text("Dirty\nLine\n")
    for number, (stem, (size, shapes)) in enumerate(images.items()):
        image_path = root / "images" / f"{stem}.png"
        label_path = root / "labels" / f"{stem}.txt"
        image_path.parent.mkdir(parents=True, exist_ok=True)
        label_path.parent.mkdir(parents=True, exist_ok=True)
        textured(*size, seed=number).save(image_path)
        lines = []
        for class_id, points in shapes:
            values = (np.asarray(points, dtype=float) / size).ravel()
            lines.append(f"{class_id} " + " ".join(f"{value:.6f}" for value in values))
        label_path.write_text("\n".join(lines) + "\n")
    return root


def write_labelme(folder, stem, size, shapes, image_path=None, embed=False):
    """shapes: [(label, [[x, y], ...], shape_type)]."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    image = textured(*size, seed=len(stem))
    document = {
        "version": "5.5.0", "flags": {}, "imageHeight": size[1], "imageWidth": size[0],
        "shapes": [{"label": label, "points": points, "shape_type": kind, "group_id": None, "flags": {}}
                   for label, points, kind in shapes],
        "imagePath": image_path if image_path is not None else f"{stem}.png", "imageData": None,
    }
    if embed:
        import base64
        import io
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        document["imageData"] = base64.b64encode(buffer.getvalue()).decode()
    else:
        image.save(folder / f"{stem}.png")
    (folder / f"{stem}.json").write_text(json.dumps(document))
    return folder / f"{stem}.json"


def square(x, y, side):
    return [[x, y], [x + side, y], [x + side, y + side], [x, y + side]]
