"""Class definitions loaded from ``configs/classes.yaml``.

This module is intentionally free of torch so the data-preparation scripts can
import it without the training environment.

The YAML file is the single source of truth for:

* class names and contiguous ids;
* preview colors;
* point-cloud ``Classification`` value -> class id;
* labelme ``"label"`` string -> class id;
* rasterisation priority (defect over bead over background);
* the ``ignore`` id/color.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import numpy as np

DEFAULT_PATH = Path(__file__).resolve().parents[1] / "configs" / "classes.yaml"


@dataclass(frozen=True)
class ClassDef:
    name: str
    id: int
    color: Tuple[int, int, int]
    priority: int


@dataclass
class ClassConfig:
    classes: Dict[int, ClassDef]
    ignore_id: int
    ignore_color: Tuple[int, int, int]
    point_value_map: Dict[float, int]
    labelme_name_map: Dict[str, int]
    source: Optional[Path] = None

    @property
    def num_classes(self) -> int:
        return len(self.classes)

    def sorted_by_priority(self) -> list[ClassDef]:
        """Lowest priority first; later writes win during rasterisation."""
        return sorted(self.classes.values(), key=lambda c: (c.priority, c.id))

    def class_ids(self) -> list[int]:
        return sorted(self.classes)

    def name_of(self, class_id: int) -> str:
        cdef = self.classes.get(int(class_id))
        if cdef is not None:
            return cdef.name
        if int(class_id) == int(self.ignore_id):
            return "ignore"
        return f"class_{int(class_id)}"

    def color_of(self, class_id: int) -> Tuple[int, int, int]:
        cdef = self.classes.get(int(class_id))
        if cdef is not None:
            return cdef.color
        if int(class_id) == int(self.ignore_id):
            return self.ignore_color
        return (0, 0, 0)

    def color_lut(self) -> np.ndarray:
        """``uint8[256,3]`` palette for previews."""
        lut = np.zeros((256, 3), dtype=np.uint8)
        for cdef in self.classes.values():
            lut[cdef.id] = cdef.color
        lut[int(self.ignore_id) % 256] = self.ignore_color
        return lut

    def map_point_values(self, raw: np.ndarray) -> np.ndarray:
        """Map point-cloud Classification values to model class ids."""
        raw = np.asarray(raw).reshape(-1)
        labels = np.zeros(raw.shape[0], dtype=np.uint8)
        for src_value, class_id in self.point_value_map.items():
            labels[raw == float(src_value)] = int(class_id)
        return labels

    def map_labelme_name(self, name: object) -> Optional[int]:
        """Map a labelme ``"label"`` string to a class id, or None."""
        return self.labelme_name_map.get(str(name))


def _as_color(value, field: str) -> Tuple[int, int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{field} must be [R,G,B], got {value!r}")
    out = tuple(int(v) for v in value)
    if any(v < 0 or v > 255 for v in out):
        raise ValueError(f"{field} components must be 0..255, got {value!r}")
    return out  # type: ignore[return-value]


def load_classes(path: str | Path | None = None) -> ClassConfig:
    """Load and validate the class definition YAML."""
    import yaml

    path = Path(path) if path else DEFAULT_PATH
    if not path.is_file():
        raise FileNotFoundError(f"class config not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"class config must be a mapping: {path}")

    raw_classes = data.get("classes")
    if not isinstance(raw_classes, list) or not raw_classes:
        raise ValueError("class config needs a non-empty 'classes' list")

    classes: Dict[int, ClassDef] = {}
    for item in raw_classes:
        if not isinstance(item, dict):
            raise ValueError(f"invalid class entry: {item!r}")
        name = str(item.get("name", "")).strip()
        if not name:
            raise ValueError(f"class entry is missing 'name': {item!r}")
        class_id = int(item["id"])
        if class_id in classes:
            raise ValueError(f"duplicate class id {class_id}")
        classes[class_id] = ClassDef(
            name=name,
            id=class_id,
            color=_as_color(item.get("color", [0, 0, 0]), f"{name}.color"),
            priority=int(item.get("priority", class_id)),
        )

    ids = sorted(classes)
    if ids != list(range(len(ids))):
        raise ValueError(f"class ids must be contiguous from 0, got {ids}")
    if 0 not in classes:
        raise ValueError("class id 0 must exist (background)")

    ignore_id = int(data.get("ignore_id", 255))
    if ignore_id in classes:
        raise ValueError(f"ignore_id {ignore_id} must not be a class id")
    ignore_color = _as_color(
        data.get("ignore_color", [128, 128, 128]), "ignore_color"
    )

    point_value_map: Dict[float, int] = {}
    for key, value in (data.get("point_value_map") or {}).items():
        class_id = int(value)
        if class_id not in classes:
            raise ValueError(
                f"point_value_map[{key!r}]={class_id} is not a class id"
            )
        point_value_map[float(key)] = class_id

    labelme_name_map: Dict[str, int] = {}
    for key, value in (data.get("labelme_name_map") or {}).items():
        class_id = int(value)
        if class_id not in classes:
            raise ValueError(
                f"labelme_name_map[{key!r}]={class_id} is not a class id"
            )
        labelme_name_map[str(key)] = class_id

    return ClassConfig(
        classes=classes,
        ignore_id=ignore_id,
        ignore_color=ignore_color,
        point_value_map=point_value_map,
        labelme_name_map=labelme_name_map,
        source=path,
    )
