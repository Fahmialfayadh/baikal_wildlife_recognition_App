"""Deterministic geometry transforms shared by materialization and tests."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any

from PIL import Image

_EPS = 1e-9


@dataclass(frozen=True)
class Box:
    """Normalized ``[0, 1]`` bounding box."""

    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0

    @property
    def area(self) -> float:
        return max(0.0, self.width) * max(0.0, self.height)

    def is_valid(self) -> bool:
        return self.width > _EPS and self.height > _EPS


def as_list(value: Any) -> list[Any]:
    """Normalize a JSON column value (string, list, tuple, ndarray) to a list."""
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        return json.loads(text) if text else []
    if hasattr(value, "tolist"):
        return list(value.tolist())
    return list(value)


def parse_boxes(value: Any) -> list[Box]:
    """Parse stage-1 animal_xyxy values into valid, clamped bounding boxes."""

    boxes: list[Box] = []

    items = as_list(value)

    for item in items:
        if item is None:
            continue

        try:
            coords = list(item)
        except TypeError:
            continue

        if len(coords) != 4:
            continue

        try:
            x0 = float(coords[0])
            y0 = float(coords[1])
            x1 = float(coords[2])
            y1 = float(coords[3])
        except (TypeError, ValueError):
            continue

        coordinates = (x0, y0, x1, y1)

        if not all(math.isfinite(coord) for coord in coordinates):
            continue

        x0 = _clamp01(x0)
        y0 = _clamp01(y0)
        x1 = _clamp01(x1)
        y1 = _clamp01(y1)

        box = Box(x0, y0, x1, y1)
        boxes.append(box)

    return boxes


def parse_confs(value: Any) -> list[float]:
    """Parse a stage-1 ``animal_confs`` value into floats."""
    confs: list[float] = []
    for item in as_list(value):
        try:
            conf = float(item)
        except (TypeError, ValueError):
            continue
        if math.isfinite(conf):
            confs.append(conf)
    return confs


def select_dominant_index(boxes: list[Box], confs: list[float], conf_floor: float) -> int | None:
    """Return the index of the highest ``area * confidence`` box above the floor."""
    best_index: int | None = None
    best_score = -1.0
    for index in range(min(len(boxes), len(confs))):
        box = boxes[index]
        conf = confs[index]
        if conf < conf_floor or not box.is_valid():
            continue
        score = box.area * conf
        if score > best_score:
            best_index = index
            best_score = score
    return best_index


def expand_box(box: Box, margin: float) -> Box:
    """Expand a box by ``margin`` of its own width/height, clamped to the frame."""
    dx = box.width * margin
    dy = box.height * margin
    return Box(
        _clamp01(box.x0 - dx),
        _clamp01(box.y0 - dy),
        _clamp01(box.x1 + dx),
        _clamp01(box.y1 + dy),
    )


def box_to_pixels(box: Box, width: int, height: int) -> tuple[int, int, int, int]:
    """Convert a normalized box to integer pixels, always at least 1x1."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image size: {width}x{height}")

    x0 = max(0, min(width - 1, math.floor(box.x0 * width)))
    y0 = max(0, min(height - 1, math.floor(box.y0 * height)))
    x1 = max(x0 + 1, min(width, math.ceil(box.x1 * width)))
    y1 = max(y0 + 1, min(height, math.ceil(box.y1 * height)))
    return x0, y0, x1, y1


def crop_with_box(img: Image.Image, box: Box) -> Image.Image:
    """Crop ``img`` with a normalized box."""
    x0, y0, x1, y1 = box_to_pixels(box, img.width, img.height)
    return img.crop((x0, y0, x1, y1))


def strip_bottom(img: Image.Image, ratio: float) -> Image.Image:
    """Remove the bottom ``ratio`` of the frame (camera banner/timestamp area)."""
    if not 0.0 <= ratio < 1.0:
        raise ValueError(f"strip ratio must be in [0, 1): {ratio}")
    keep = max(1, int(round(img.height * (1.0 - ratio))))
    return img.crop((0, 0, img.width, keep))


def resize_square(
    img: Image.Image,
    size: int,
    *,
    mode: str = "letterbox",
    pad_value: int = 114,
) -> Image.Image:
    """Resize to ``size x size`` using ``letterbox`` (aspect preserved) or ``stretch``."""
    rgb = img.convert("RGB")
    if mode == "stretch":
        return rgb.resize((size, size), Image.Resampling.LANCZOS)
    if mode != "letterbox":
        raise ValueError(f"Unknown resize mode: {mode}")

    scale = min(size / rgb.width, size / rgb.height)
    new_size = (
        max(1, int(round(rgb.width * scale))),
        max(1, int(round(rgb.height * scale))),
    )
    resized = rgb.resize(new_size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size, size), (pad_value, pad_value, pad_value))
    offset = ((size - new_size[0]) // 2, (size - new_size[1]) // 2)
    canvas.paste(resized, offset)
    return canvas


def feature_resize(img: Image.Image, short_side: int) -> Image.Image:
    """Resize so the shortest side equals ``short_side`` (keeps aspect ratio)."""
    if short_side <= 0:
        raise ValueError(f"short_side must be positive: {short_side}")
    rgb = img.convert("RGB")
    scale = short_side / min(rgb.width, rgb.height)
    new_size = (
        max(1, int(round(rgb.width * scale))),
        max(1, int(round(rgb.height * scale))),
    )
    return rgb.resize(new_size, Image.Resampling.LANCZOS)


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))
