"""Automatic animal detection using MegaDetector V6 (MDV6-yolov10-e)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image, ImageOps

from src.data.geometry import Box, select_dominant_index

_LETTERBOX_PAD = (114, 114, 114)


@dataclass(frozen=True)
class DetectionOutcome:
    """Dominant animal bounding box and confidence returned by MegaDetector V6."""

    box: Box | None
    conf: float
    num_detections: int


def _is_animal_detection(cls_id: int, names: dict[int, str] | list[str]) -> bool:
    if isinstance(names, dict):
        label = str(names.get(cls_id, "")).strip().lower()
    elif 0 <= cls_id < len(names):
        label = str(names[cls_id]).strip().lower()
    else:
        label = ""
    return label == "animal" or (not label and cls_id == 0)


def _letterbox_rgb(
    rgb: Image.Image,
    target_hw: tuple[int, int],
) -> tuple[np.ndarray, tuple[float, float], tuple[int, int]]:
    """Resize and pad ``rgb`` using Ultralytics-compatible letterbox geometry."""
    target_h, target_w = target_hw
    orig_w, orig_h = rgb.size
    gain = min(target_h / orig_h, target_w / orig_w)
    new_w = max(int(round(orig_w * gain)), 1)
    new_h = max(int(round(orig_h * gain)), 1)
    gain_x = new_w / orig_w
    gain_y = new_h / orig_h
    pad_x = int(round((target_w - new_w) / 2.0 - 0.1))
    pad_y = int(round((target_h - new_h) / 2.0 - 0.1))

    resized = rgb if (orig_w, orig_h) == (new_w, new_h) else rgb.resize(
        (new_w, new_h), resample=Image.Resampling.BILINEAR
    )
    canvas = Image.new("RGB", (target_w, target_h), _LETTERBOX_PAD)
    canvas.paste(resized, (pad_x, pad_y))
    return np.asarray(canvas, dtype=np.uint8), (gain_x, gain_y), (pad_x, pad_y)


class AnimalDetector:
    """Pre-fused, ZeroGPU-safe batched wrapper around ``MDV6-yolov10-e.pt``."""

    def __init__(
        self,
        weights_path: str | Path,
        *,
        device: str = "cpu",
        raw_conf_threshold: float = 0.05,
        imgsz: int = 640,
    ) -> None:
        from ultralytics import YOLO

        self.weights_path = Path(weights_path)
        self.device = device
        self.raw_conf_threshold = float(raw_conf_threshold)
        self.imgsz = int(imgsz)

        yolo = YOLO(str(self.weights_path))
        module = yolo.model
        if hasattr(module, "fuse"):
            module = module.fuse(verbose=False)
        for param in module.parameters():
            param.requires_grad_(False)
        module.float().eval().to(self.device)

        self.module = module
        self.names: dict[int, str] | list[str] = getattr(module, "names", {}) or {}
        self.end2end: bool = bool(getattr(module, "end2end", True))
        stride_attr = getattr(module, "stride", 32)
        if hasattr(stride_attr, "max"):
            self.stride = max(int(stride_attr.max()), 32)
        else:
            self.stride = max(int(stride_attr), 32)

    def _resolve_target_hw(self, rgb_images: Sequence[Image.Image]) -> tuple[int, int]:
        if len(rgb_images) == 1:
            orig_w, orig_h = rgb_images[0].size
            gain = min(self.imgsz / orig_h, self.imgsz / orig_w)
            new_w = max(int(round(orig_w * gain)), 1)
            new_h = max(int(round(orig_h * gain)), 1)
            target_w = max(self.stride, ((new_w + self.stride - 1) // self.stride) * self.stride)
            target_h = max(self.stride, ((new_h + self.stride - 1) // self.stride) * self.stride)
            return min(target_h, self.imgsz), min(target_w, self.imgsz)
        return self.imgsz, self.imgsz

    def detect_batch(
        self,
        images: Sequence[Image.Image],
        *,
        conf_floor: float = 0.15,
    ) -> list[DetectionOutcome]:
        """Detect animals across a batch of images and return dominant boxes."""
        if not images:
            return []

        try:
            from ultralytics.utils.nms import non_max_suppression
        except ImportError:  # Ultralytics < 8.3.200
            from ultralytics.utils.ops import non_max_suppression

        rgb_images = [
            img if img.mode == "RGB" and not img.getexif().get(274) else ImageOps.exif_transpose(img).convert("RGB")
            for img in images
        ]
        target_hw = self._resolve_target_hw(rgb_images)

        arrs: list[np.ndarray] = []
        transforms: list[tuple[int, int, float, float, int, int]] = []
        for rgb in rgb_images:
            arr, (gain_x, gain_y), (pad_x, pad_y) = _letterbox_rgb(rgb, target_hw)
            arrs.append(arr)
            transforms.append((rgb.width, rgb.height, gain_x, gain_y, pad_x, pad_y))

        batch_hwc = np.stack(arrs, axis=0)
        batch_tensor = (
            torch.from_numpy(np.ascontiguousarray(batch_hwc.transpose(0, 3, 1, 2)))
            .to(self.device)
            .float()
            .div_(255.0)
        )

        with torch.inference_mode():
            preds = self.module(batch_tensor)
            if isinstance(preds, (list, tuple)):
                preds = preds[0]
            filtered = non_max_suppression(
                preds,
                conf_thres=self.raw_conf_threshold,
                iou_thres=0.7,
                max_det=300,
                end2end=self.end2end,
            )

        outcomes: list[DetectionOutcome] = []
        for det_tensor, (orig_w, orig_h, gain_x, gain_y, pad_x, pad_y) in zip(filtered, transforms):
            if det_tensor is None or len(det_tensor) == 0:
                outcomes.append(DetectionOutcome(box=None, conf=0.0, num_detections=0))
                continue

            rows = det_tensor.detach().cpu().numpy()
            animal_boxes: list[Box] = []
            animal_confs: list[float] = []
            for row in rows:
                x1, y1, x2, y2, conf_val, cls_val = row[:6]
                if not _is_animal_detection(int(cls_val), self.names):
                    continue
                nx0 = max(0.0, min(1.0, ((float(x1) - pad_x) / gain_x) / orig_w))
                ny0 = max(0.0, min(1.0, ((float(y1) - pad_y) / gain_y) / orig_h))
                nx1 = max(0.0, min(1.0, ((float(x2) - pad_x) / gain_x) / orig_w))
                ny1 = max(0.0, min(1.0, ((float(y2) - pad_y) / gain_y) / orig_h))
                box = Box(nx0, ny0, nx1, ny1)
                if box.is_valid():
                    animal_boxes.append(box)
                    animal_confs.append(float(conf_val))

            if not animal_boxes:
                outcomes.append(DetectionOutcome(box=None, conf=0.0, num_detections=0))
                continue

            dom_idx = select_dominant_index(
                animal_boxes, animal_confs, conf_floor=float(conf_floor)
            )
            if dom_idx is None:
                outcomes.append(
                    DetectionOutcome(box=None, conf=0.0, num_detections=len(animal_boxes))
                )
            else:
                outcomes.append(
                    DetectionOutcome(
                        box=animal_boxes[dom_idx],
                        conf=float(animal_confs[dom_idx]),
                        num_detections=len(animal_boxes),
                    )
                )
        return outcomes

    def detect(self, img: Image.Image, *, conf_floor: float = 0.15) -> DetectionOutcome:
        """Detect animals in ``img`` and select the dominant box above ``conf_floor``."""
        return self.detect_batch([img], conf_floor=conf_floor)[0]
