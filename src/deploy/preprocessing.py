"""Dual-path image preprocessing and tensor/tabular conversion for deployment."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps

from src.common.config import Config
from src.data.features import QualityFeatures, compute_quality_features
from src.data.geometry import Box, box_to_pixels, crop_with_box, expand_box, resize_square, strip_bottom
from src.stage2.data import TABULAR_FEATURE_COLUMNS


@dataclass(frozen=True)
class PreprocessedFrame:
    """Processed image representations and quality/tabular metadata for one frame."""

    original_rgb: Image.Image
    preview_original: Image.Image
    letterbox_384: Image.Image
    route: str
    is_path_a: bool
    box: Box | None
    det_conf: float
    quality: QualityFeatures
    tabular_vector: np.ndarray


def _extract_tabular_row(quality: QualityFeatures) -> np.ndarray:
    mapping = {
        "is_path_a": float(quality.is_path_a),
        "det_conf_raw": float(quality.det_conf_raw),
        "det_conf_effective": float(quality.det_conf_effective),
        "bbox_area_ratio": float(quality.bbox_area_ratio),
        "bbox_aspect_ratio": float(quality.bbox_aspect_ratio),
        "bbox_edge_margin": float(quality.bbox_edge_margin),
        "is_ir_grayscale": float(quality.is_ir_grayscale),
        "mean_luminance": float(quality.mean_luminance),
        "laplacian_sharpness": float(quality.laplacian_sharpness),
        "local_contrast": float(quality.local_contrast),
    }
    return np.asarray([mapping[col] for col in TABULAR_FEATURE_COLUMNS], dtype=np.float32)


def draw_box_preview(rgb: Image.Image, box: Box | None) -> Image.Image:
    """Return a copy of ``rgb`` with a crisp monochrome bounding box overlay if ``box`` exists."""
    canvas = rgb.copy()
    if box is None or not box.is_valid():
        return canvas
    x0, y0, x1, y1 = box_to_pixels(box, canvas.width, canvas.height)
    draw = ImageDraw.Draw(canvas)
    stroke = max(2, min(canvas.width, canvas.height) // 180)
    draw.rectangle((x0, y0, x1, y1), outline=(255, 255, 255), width=stroke + 2)
    draw.rectangle((x0, y0, x1, y1), outline=(10, 10, 10), width=stroke)
    return canvas


def preprocess_pil_image(
    img: Image.Image,
    *,
    prep_cfg: Config,
    box: Box | None = None,
    det_conf: float = 0.0,
    num_detections: int = 0,
    force_path_b: bool = False,
) -> PreprocessedFrame:
    """Apply Stage 1-consistent Path_A / Path_B geometry and quality extraction."""
    rgb = ImageOps.exif_transpose(img).convert("RGB")
    geom = prep_cfg.geometry
    feat_cfg = prep_cfg.features

    use_path_a = (
        not force_path_b
        and box is not None
        and box.is_valid()
        and float(det_conf) >= float(geom.route_conf_floor)
    )

    if use_path_a and box is not None:
        expanded = expand_box(box, geom.path_a_margin)
        cropped = crop_with_box(rgb, expanded)
        letterbox_384 = resize_square(
            cropped,
            geom.output_size,
            mode=geom.resize_mode.path_a,
            pad_value=geom.pad_value,
        )
        route = "Path_A"
        active_box: Box | None = box
        active_conf = float(det_conf)
        active_dets = max(1, int(num_detections))
    else:
        stripped = strip_bottom(rgb, geom.path_b_bottom_strip)
        letterbox_384 = resize_square(
            stripped,
            geom.output_size,
            mode=geom.resize_mode.path_b,
            pad_value=geom.pad_value,
        )
        route = "Path_B"
        active_box = None
        active_conf = 0.0
        active_dets = 0

    quality = compute_quality_features(
        rgb,
        box=active_box,
        num_detections=active_dets,
        is_path_a=use_path_a,
        det_conf_raw=active_conf,
        det_conf_effective=active_conf,
        sharpness_size=feat_cfg.sharpness_size,
        ir_saturation_threshold=feat_cfg.ir_saturation_threshold,
    )
    tabular_vector = _extract_tabular_row(quality)
    preview_original = draw_box_preview(rgb, active_box)

    return PreprocessedFrame(
        original_rgb=rgb,
        preview_original=preview_original,
        letterbox_384=letterbox_384,
        route=route,
        is_path_a=use_path_a,
        box=active_box,
        det_conf=active_conf,
        quality=quality,
        tabular_vector=tabular_vector,
    )


def image_to_tensor(
    img_384: Image.Image,
    *,
    img_size: int,
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
) -> torch.Tensor:
    """Convert a ``384x384`` RGB PIL image into a normalized ``(1, 3, H, W)`` float32 tensor."""
    if img_384.width != img_size or img_384.height != img_size:
        img_resized = img_384.resize((int(img_size), int(img_size)), resample=Image.BILINEAR)
    else:
        img_resized = img_384

    arr = np.asarray(img_resized, dtype=np.uint8)
    chw = arr.astype(np.float32).transpose(2, 0, 1) / 255.0
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(3, 1, 1)
    std_arr = np.asarray(std, dtype=np.float32).reshape(3, 1, 1)
    normed = (chw - mean_arr) / std_arr
    return torch.from_numpy(np.ascontiguousarray(normed)).unsqueeze(0)
