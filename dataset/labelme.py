"""Rasterise labelme annotations into class-id label maps.

The class names/ids come from :mod:`dataset.classes`; this module only handles
labelme geometry.  Supported ``shape_type`` values:

* ``polygon``   -- any number of points >= 3 (labelme's default);
* ``rectangle`` -- two opposite corners;
* ``circle``    -- centre + a point on the circle (labelme stores 2 points);
* ``points`` / ``linestrip`` -- no area, skipped.

labelme's ``circle`` is common for small WAAM defects and used to be dropped by
polygon-only rasterisers.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from dataset.classes import ClassConfig


def _scaled_points(shape: dict, sx: float, sy: float):
    return [
        (float(x) * sx, float(y) * sy)
        for x, y in shape.get("points", [])
    ]


def _draw_shape(draw: ImageDraw.ImageDraw, shape: dict,
                sx: float, sy: float, fill: int) -> None:
    pts = _scaled_points(shape, sx, sy)
    if not pts:
        return
    shape_type = str(shape.get("shape_type", "polygon")).lower()

    if shape_type == "circle" and len(pts) >= 2:
        (cx, cy), (px, py) = pts[0], pts[1]
        r = math.hypot(px - cx, py - cy)
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=fill)
    elif shape_type == "rectangle" and len(pts) >= 2:
        (x0, y0), (x1, y1) = pts[0], pts[1]
        draw.rectangle(
            [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)], fill=fill
        )
    elif len(pts) >= 3:
        draw.polygon(pts, fill=fill)
    # points / linestrip / malformed shapes have no fill area.


def render_labelme(
    json_path: str | Path,
    width: int,
    height: int,
    size: int | tuple[int, int],
    cfg: ClassConfig,
) -> np.ndarray:
    """Render labelme shapes to ``uint8[H,W]`` class ids.

    ``size`` may be an int (square output) or ``(out_width, out_height)``.
    For native-resolution output pass ``(width, height)``; no scaling occurs.

    Background is class 0.  Classes are painted in ascending priority, so a
    higher-priority class (e.g. defect) overwrites a lower one (e.g. bead).
    """
    if isinstance(size, (tuple, list)):
        out_w, out_h = int(size[0]), int(size[1])
    else:
        out_w = out_h = int(size)
    canvas = Image.new("L", (out_w, out_h), 0)
    if json_path is None or not str(json_path):
        return np.asarray(canvas)
    path = Path(json_path)
    if not path.is_file():
        raise FileNotFoundError(f"labelme JSON not found: {path}")

    data = json.loads(path.read_text(encoding="utf-8"))
    shapes = data.get("shapes", [])
    sx, sy = out_w / float(width), out_h / float(height)
    draw = ImageDraw.Draw(canvas)
    unknown = sorted({
        str(shape.get("label"))
        for shape in shapes
        if cfg.map_labelme_name(shape.get("label")) is None
    })
    if unknown:
        import warnings

        warnings.warn(
            f"labelme labels not in classes.yaml are ignored: {unknown}",
            RuntimeWarning,
        )

    for cdef in cfg.sorted_by_priority():
        if cdef.id == 0:
            continue
        for shape in shapes:
            if cfg.map_labelme_name(shape.get("label")) != cdef.id:
                continue
            _draw_shape(draw, shape, sx, sy, cdef.id)
    return np.asarray(canvas)
