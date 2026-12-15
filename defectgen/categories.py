"""Per-category defaults (PRD F-CAT-1, F-CAT-2, F-CAT-4).

The platform keeps editable copies of these settings; the values here seed new categories and
reproduce the behaviour of the original XC scripts for Dirty and Line.
"""

from dataclasses import dataclass
import re

QUICK_NAMES = ("Dirty", "Line", "Scratch", "Break", "Solder")
NAME_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,32}")

# Method B appends this scene description to every defect prompt (F-B-7).
SCENE_XC = (
    "Industrial AOI micrograph of a semiconductor surface, the defect lies on the surface, "
    "matching the surrounding optical focus, illumination and sensor noise."
)

# Method A edge-blending prompts, copied from generate_xc_surface_defects.py.
A_PROMPTS = {
    "Dirty": (
        "Industrial AOI micrograph of the same semiconductor surface. One tiny irregular speck "
        "of foreign particulate residue, with a granular edge and a faint contact shadow. "
        "Match the existing optical focus, illumination, and local surface texture. Preserve "
        "the surrounding metal traces, bond pads, bond wires and substrate geometry."
    ),
    "Line": (
        "Industrial AOI micrograph of the same semiconductor surface. One thin stray fiber "
        "lying on the surface, with slight waviness, subtle width changes and soft local contrast. "
        "Follow the visible fiber path. Match the fixed inspection lighting and keep the "
        "surrounding metal traces, bond pads and bonded wires intact."
    ),
}
A_PROMPT_DEFAULT = (
    "Industrial AOI micrograph of the same surface. One small surface defect. Match the existing "
    "optical focus, illumination and local surface texture. Preserve the surrounding structures."
)

# Method B defect prompts used in the 2026-12-09 trial.
B_PROMPTS = {
    "Dirty": "a tiny round black particle with a rough granular surface",
    "Line": "a thin dark curved fiber, 120 px long, 45 degrees",
}
B_PROMPT_DEFAULT = "a small dark surface defect"


@dataclass(frozen=True)
class Category:
    name: str
    min_size: int = 8          # Longest side of a usable defect crop, method A (px).
    max_size: int = 320
    seam_radius: int = 3       # Half width of the repainted seam around a pasted defect (px).
    a_prompt: str = A_PROMPT_DEFAULT
    b_prompt: str = B_PROMPT_DEFAULT
    scene: str = SCENE_XC

    def accepts_size(self, longest_side):
        return self.min_size <= longest_side <= self.max_size


def check_name(name):
    """Return an error message, or None when the category name is valid (F-CAT-2)."""
    if not NAME_PATTERN.fullmatch(name or ""):
        return "类别名只能用字母、数字、_ 和 -，长度 1～32"
    return None


def default_category(name):
    """Defaults for a category; Dirty and Line keep the values hard-coded in the XC scripts."""
    error = check_name(name)
    if error:
        raise ValueError(f"{name!r}: {error}")
    if name == "Dirty":
        return Category(name, 8, 92, 3, A_PROMPTS["Dirty"], B_PROMPTS["Dirty"])
    if name == "Line":
        return Category(name, 28, 320, 4, A_PROMPTS["Line"], B_PROMPTS["Line"])
    return Category(name)
