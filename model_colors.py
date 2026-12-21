"""Neutral display palette for model geometry; source CAD colors take priority."""
import math

# These are display colors. They do not identify the actual material or medium.
MODEL_COLORS = {
    "pipe": (170, 176, 181), "bend": (170, 176, 181),
    "beam": (117, 125, 131), "column": (126, 134, 140),
    "shell": (165, 165, 159), "wall": (184, 180, 168),
    "slab": (151, 150, 143), "member": (155, 159, 161),
}


def color_for(obj):
    color = obj.get("cad", {}).get("color")
    if color is not None and len(color) == 3 and all(math.isfinite(x) and 0 <= x <= 1 for x in color):
        return tuple(float(x) for x in color)
    return tuple(x / 255 for x in MODEL_COLORS.get(obj["type"], (155, 159, 161)))
