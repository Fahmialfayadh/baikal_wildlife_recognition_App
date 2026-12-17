"""Image-quality and stage-1 tabular features stored alongside each sample.

All features are computed from the original image (before JPEG re-encoding) and
must be finite. ``feature_valid`` marks rows whose geometry could not be trusted
so downstream consumers can drop them explicitly instead of handling NaN.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from PIL import Image

from src.data.geometry import Box, feature_resize


@dataclass(frozen=True)
class QualityFeatures:
    is_path_a: bool
    num_detections: int
    det_conf_raw: float
    det_conf_effective: float
    bbox_xyxy: list[float] | None
    bbox_area_ratio: float
    bbox_aspect_ratio: float
    bbox_edge_margin: float
    is_ir_grayscale: bool
    mean_luminance: float
    laplacian_sharpness: float
    local_contrast: float
    feature_valid: bool

    def to_json(self) -> str:
        return json.dumps(asdict(self), separators=(",", ":"))


def compute_quality_features(
    img: Image.Image,
    *,
    box: Box | None,
    num_detections: int,
    is_path_a: bool,
    det_conf_raw: float,
    det_conf_effective: float,
    sharpness_size: int = 256,
    ir_saturation_threshold: float = 5.0,
) -> QualityFeatures:
    """Compute geometry and quality features for one decoded image."""
    rgb = img.convert("RGB")
    width, height = rgb.size
    valid = width > 0 and height > 0

    rgb_arr = np.asarray(rgb, dtype=np.float32) if valid else np.zeros((1, 1, 3), np.float32)
    gray = np.asarray(rgb.convert("L"), dtype=np.float32) if valid else np.zeros((1, 1), np.float32)

    is_ir = False
    if valid:
        channel_delta = (
            np.abs(rgb_arr[..., 0] - rgb_arr[..., 1])
            + np.abs(rgb_arr[..., 1] - rgb_arr[..., 2])
            + np.abs(rgb_arr[..., 0] - rgb_arr[..., 2])
        ) / 3.0
        is_ir = bool(float(channel_delta.mean()) < ir_saturation_threshold)

    mean_luminance = _finite(float(gray.mean()))

    sharpness = 0.0
    contrast = 0.0
    if valid:
        feature_img = feature_resize(rgb, sharpness_size)
        feature_gray = np.asarray(feature_img.convert("L"), dtype=np.float32)
        sharpness = _laplacian_variance(feature_gray)
        contrast = _region_contrast(feature_gray, box, feature_img.size)

    area_ratio = 0.0
    aspect_ratio = 0.0
    edge_margin = 0.0
    bbox_xyxy: list[float] | None = None

    if box is not None:
        bbox_xyxy = [float(box.x0), float(box.y0), float(box.x1), float(box.y1)]
        area_ratio = _finite(max(0.0, box.area))
        pixel_width = max(0.0, box.width) * width
        pixel_height = max(0.0, box.height) * height
        aspect_ratio = _finite(pixel_width / pixel_height) if pixel_height > 0.0 else 0.0
        edge_margin = _finite(min(box.x0, box.y0, 1.0 - box.x1, 1.0 - box.y1))
        if not box.is_valid():
            valid = False

    return QualityFeatures(
        is_path_a=bool(is_path_a),
        num_detections=max(0, int(num_detections)),
        det_conf_raw=_finite(det_conf_raw),
        det_conf_effective=_finite(det_conf_effective),
        bbox_xyxy=bbox_xyxy,
        bbox_area_ratio=area_ratio,
        bbox_aspect_ratio=aspect_ratio,
        bbox_edge_margin=edge_margin,
        is_ir_grayscale=is_ir,
        mean_luminance=mean_luminance,
        laplacian_sharpness=sharpness,
        local_contrast=contrast,
        feature_valid=bool(valid),
    )


def _region_contrast(
    feature_gray: np.ndarray,
    box: Box | None,
    feature_size: tuple[int, int],
) -> float:
    """Standard deviation of the box region on the standardized feature image."""
    region = feature_gray
    if box is not None:
        width, height = feature_size
        x0 = max(0, min(width - 1, int(round(box.x0 * width))))
        y0 = max(0, min(height - 1, int(round(box.y0 * height))))
        x1 = max(x0 + 1, min(width, int(round(box.x1 * width))))
        y1 = max(y0 + 1, min(height, int(round(box.y1 * height))))
        candidate = feature_gray[y0:y1, x0:x1]
        if candidate.size:
            region = candidate
    return _finite(float(region.std()))


def _laplacian_variance(gray: np.ndarray) -> float:
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    center = -4.0 * gray[1:-1, 1:-1]
    laplacian = (
        center
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    return _finite(float(laplacian.var()))


def _finite(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default
