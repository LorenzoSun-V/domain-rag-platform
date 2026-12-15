"""Checks for uploaded backgrounds (PRD F-BG-2, F-BG-3; Q3, Q10). No torch."""

from pathlib import Path

from PIL import Image

from .annotations import is_image

MIN_SIDE = 256                       # px, every side (F-BG-3)
MAX_SIDE = 8000                      # px, every side (Q3, confirmed in M1)
MAX_FILE_BYTES = 300 * 1024 * 1024   # Q10: room for an 8000 x 8000 BMP (183 MB) and larger files
MAX_PER_TASK = 200                   # Q3


def check_background(path):
    """Return (RGB image, None), or (None, reason) when the file cannot be a background."""
    path = Path(path)
    if not is_image(path):
        return None, f"不支持的图片格式 {path.suffix}"
    size = path.stat().st_size
    if size > MAX_FILE_BYTES:
        return None, f"文件 {size / 2**20:.0f} MB，超过单个文件 {MAX_FILE_BYTES // 2**20} MB 的上限"
    try:
        with Image.open(path) as image:
            width, height = image.size   # Read from the header, before decoding the pixels.
            if min(width, height) < MIN_SIDE or max(width, height) > MAX_SIDE:
                return None, f"尺寸 {width}×{height}，每边要在 {MIN_SIDE}～{MAX_SIDE} px 之间"
            return image.convert("RGB"), None
    except Exception as error:  # PIL raises many types for broken files.
        return None, f"图片无法解码：{error}"
