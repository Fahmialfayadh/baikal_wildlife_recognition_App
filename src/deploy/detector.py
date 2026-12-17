"""Automatic animal detection using MegaDetector V6 (MDV6-yolov10-e)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageOps

from src.data.geometry import Box, select_dominant_index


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


class AnimalDetector:
    """CPU/CUDA wrapper around Ultralytics ``MDV6-yolov10-e.pt``."""

    def __init__(
        self,
        weights_path: str | Path,
        *,
        device: str = "cpu",
        raw_conf_threshold: float = 0.05,
    ) -> None:
        from ultralytics import YOLO

        self.weights_path = Path(weights_path)
        self.device = device
        self.raw_conf_threshold = float(raw_conf_threshold)
        self.model = YOLO(str(self.weights_path))

    def detect(self, img: Image.Image, *, conf_floor: float = 0.15) -> DetectionOutcome:
        """Detect animals in ``img`` and select the dominant box above ``conf_floor``."""
        rgb = ImageOps.exif_transpose(img).convert("RGB")
        results = self.model.predict(
            source=rgb,
            device=self.device,
            conf=self.raw_conf_threshold,
            verbose=False,
        )
        if not results:
            return DetectionOutcome(box=None, conf=0.0, num_detections=0)

        result = results[0]
        raw_boxes = getattr(result, "boxes", None)
        if raw_boxes is None or len(raw_boxes) == 0:
            return DetectionOutcome(box=None, conf=0.0, num_detections=0)

        names = getattr(result, "names", {}) or {}
        xyxyn = raw_boxes.xyxyn.cpu().tolist()
        confs_all = raw_boxes.conf.cpu().tolist()
        cls_all = raw_boxes.cls.cpu().tolist()

        animal_boxes: list[Box] = []
        animal_confs: list[float] = []
        for coords, conf_val, cls_val in zip(xyxyn, confs_all, cls_all):
            if not _is_animal_detection(int(cls_val), names):
                continue
            box = Box(
                max(0.0, min(1.0, float(coords[0]))),
                max(0.0, min(1.0, float(coords[1]))),
                max(0.0, min(1.0, float(coords[2]))),
                max(0.0, min(1.0, float(coords[3]))),
            )
            if box.is_valid():
                animal_boxes.append(box)
                animal_confs.append(float(conf_val))

        if not animal_boxes:
            return DetectionOutcome(box=None, conf=0.0, num_detections=0)

        dom_idx = select_dominant_index(animal_boxes, animal_confs, conf_floor=float(conf_floor))
        if dom_idx is None:
            return DetectionOutcome(box=None, conf=0.0, num_detections=len(animal_boxes))

        return DetectionOutcome(
            box=animal_boxes[dom_idx],
            conf=float(animal_confs[dom_idx]),
            num_detections=len(animal_boxes),
        )
