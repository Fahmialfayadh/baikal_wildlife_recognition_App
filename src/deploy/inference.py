"""End-to-end Stage 2 + Stage 3 inference orchestration for single or burst images."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
import torch
from PIL import Image

from src.data.geometry import Box
from src.deploy.model_loader import ModelBundle
from src.deploy.preprocessing import PreprocessedFrame, image_to_tensor, preprocess_pil_image
from src.stage3.aggregation import SimpleSequenceAggregator

LOGGER = logging.getLogger(__name__)
RARE_SPECIES: frozenset[str] = frozenset({"wolf", "lynx", "badger", "hare"})


@dataclass
class FrameInferenceResult:
    """Calibrated per-model and fused predictions for a single frame."""

    filename: str
    preprocessed: PreprocessedFrame
    model_probs: dict[str, np.ndarray]
    frame_probs: np.ndarray
    pred_class: str
    confidence: float


@dataclass
class BurstInferenceResult:
    """Aggregated Stage 3 prediction across one or more frames."""

    frames: list[FrameInferenceResult]
    burst_probs: np.ndarray
    pred_class: str
    pred_class_idx: int
    confidence: float
    status: str
    is_rare_species: bool
    models_agree: bool


def _evaluate_review_status(
    pred_class: str,
    confidence: float,
    models_agree: bool,
) -> str:
    if pred_class == "no_animals":
        return "Tidak Terdeteksi Satwa"
    if confidence >= 0.75 and models_agree:
        return "Keyakinan Tinggi"
    return "Perlu Verifikasi Manual"


def _infer_single_frame(
    filename: str,
    img: Image.Image,
    bundle: ModelBundle,
    aggregator: SimpleSequenceAggregator,
    *,
    force_path_b: bool,
    box: Box | None,
    det_conf: float,
    frame_index: int,
    frame_count: int,
    num_detections: int = 0,
) -> tuple[FrameInferenceResult, dict[str, np.ndarray]]:
    stage_started = time.perf_counter()
    prep = preprocess_pil_image(
        img,
        prep_cfg=bundle.prep_cfg,
        box=box,
        det_conf=det_conf,
        num_detections=num_detections,
        force_path_b=force_path_b,
    )
    LOGGER.info(
        "Frame %d/%d preprocessing completed in %.1f ms",
        frame_index,
        frame_count,
        (time.perf_counter() - stage_started) * 1000.0,
    )

    frame_item: dict[str, np.ndarray] = {}
    with torch.no_grad():
        stage_started = time.perf_counter()
        mean_a, std_a = bundle.m2a_norm
        t_a = image_to_tensor(
            prep.letterbox_384, img_size=bundle.m2a_img_size, mean=mean_a, std=std_a
        ).to(bundle.device)
        logits_dl1 = bundle.m2a_model(t_a).squeeze(0).cpu().numpy().astype(np.float64)
        frame_item["logits_dl1"] = logits_dl1
        LOGGER.info(
            "Frame %d/%d ConvNeXt inference completed in %.1f ms",
            frame_index,
            frame_count,
            (time.perf_counter() - stage_started) * 1000.0,
        )

        if not bundle.lite_mode and bundle.m2b_model is not None and bundle.m2b_norm is not None:
            stage_started = time.perf_counter()
            mean_b, std_b = bundle.m2b_norm
            t_b = image_to_tensor(
                prep.letterbox_384, img_size=bundle.m2b_img_size, mean=mean_b, std=std_b
            ).to(bundle.device)
            logits_dl2 = bundle.m2b_model(t_b).squeeze(0).cpu().numpy().astype(np.float64)
            frame_item["logits_dl2"] = logits_dl2
            LOGGER.info(
                "Frame %d/%d DINOv2 classifier inference completed in %.1f ms",
                frame_index,
                frame_count,
                (time.perf_counter() - stage_started) * 1000.0,
            )

        if (
            not bundle.lite_mode
            and bundle.m1_backbone is not None
            and bundle.m1_norm is not None
            and bundle.m1_scaler is not None
            and bundle.m1_pca is not None
            and bundle.m1_xgb is not None
        ):
            stage_started = time.perf_counter()
            mean_m1, std_m1 = bundle.m1_norm
            if bundle.m2b_norm == bundle.m1_norm and bundle.m2b_img_size == bundle.m1_img_size:
                t_m1 = t_b
            else:
                t_m1 = image_to_tensor(
                    prep.letterbox_384, img_size=bundle.m1_img_size, mean=mean_m1, std=std_m1
                ).to(bundle.device)

            emb = bundle.m1_backbone(t_m1).cpu().numpy().astype(np.float32)
            emb_pca = bundle.m1_pca.transform(bundle.m1_scaler.transform(emb)).astype(np.float32)
            x_m1 = np.hstack([emb_pca, prep.tabular_vector.reshape(1, -1)]).astype(np.float32)
            probs_xgb = np.asarray(bundle.m1_xgb.predict_proba(x_m1)[0], dtype=np.float64)
            frame_item["probs_xgb"] = probs_xgb
            LOGGER.info(
                "Frame %d/%d XGBoost feature and classifier inference completed in %.1f ms",
                frame_index,
                frame_count,
                (time.perf_counter() - stage_started) * 1000.0,
            )

    calibrated = aggregator.calibrate_frame_row(frame_item)
    model_probs: dict[str, np.ndarray] = {}
    if "p_dl1" in calibrated:
        model_probs["M2a ConvNeXtV2"] = calibrated["p_dl1"]
    if "p_dl2" in calibrated:
        model_probs["M2b DINOv2"] = calibrated["p_dl2"]
    if "p_xgb" in calibrated:
        model_probs["M1 XGBoost"] = calibrated["p_xgb"]

    p_frame = calibrated["p_frame_avg"]
    pred_idx = int(np.argmax(p_frame))
    frame_res = FrameInferenceResult(
        filename=filename,
        preprocessed=prep,
        model_probs=model_probs,
        frame_probs=p_frame,
        pred_class=bundle.classes[pred_idx],
        confidence=float(p_frame[pred_idx]),
    )
    return frame_res, frame_item


def predict_frames(
    images: Sequence[tuple[str, Image.Image]],
    bundle: ModelBundle,
    *,
    routing_mode: str = "auto",
    force_path_b: bool = False,
    boxes: Sequence[tuple[Box | None, float]] | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> BurstInferenceResult:
    """Run Stage 1 detection (optional) + Stage 2 inference + Stage 3 sequence pooling."""
    if not images:
        raise ValueError("Minimal satu gambar harus diberikan untuk inference.")

    effective_mode = "path_b" if force_path_b else routing_mode
    if effective_mode not in {"auto", "path_b", "manual"}:
        raise ValueError(f"routing_mode tidak valid: {routing_mode}")

    aggregator = SimpleSequenceAggregator(
        temperature_a=bundle.temp_a,
        temperature_b=bundle.temp_b,
        num_classes=len(bundle.classes),
    )

    frame_results: list[FrameInferenceResult] = []
    agg_items: list[dict[str, np.ndarray]] = []
    total = len(images)
    conf_floor = float(bundle.prep_cfg.geometry.route_conf_floor)

    for idx, (filename, img) in enumerate(images):
        if effective_mode == "path_b":
            box, det_conf, num_dets, frame_force_b = None, 0.0, 0, True
        elif effective_mode == "manual":
            box, det_conf = boxes[idx] if boxes is not None else (None, 0.0)
            num_dets = 1 if box is not None else 0
            frame_force_b = False
        elif bundle.detector is not None:
            stage_started = time.perf_counter()
            LOGGER.info("Frame %d/%d running MegaDetector", idx + 1, total)
            det = bundle.detector.detect(img, conf_floor=conf_floor)
            box, det_conf, num_dets = det.box, det.conf, det.num_detections
            frame_force_b = False
            LOGGER.info(
                "Frame %d/%d MegaDetector completed in %.1f ms",
                idx + 1,
                total,
                (time.perf_counter() - stage_started) * 1000.0,
            )
        else:
            box, det_conf, num_dets, frame_force_b = None, 0.0, 0, True

        res, item = _infer_single_frame(
            filename,
            img,
            bundle,
            aggregator,
            force_path_b=frame_force_b,
            box=box,
            det_conf=det_conf,
            frame_index=idx + 1,
            frame_count=total,
            num_detections=num_dets,
        )
        frame_results.append(res)
        agg_items.append(item)
        if progress_callback is not None:
            progress_callback(idx + 1, total)

    burst_agg = aggregator.aggregate_burst(agg_items)
    burst_probs = burst_agg["aggregated_probs"]
    pred_idx = int(burst_agg["pred_class_idx"])
    pred_class = bundle.classes[pred_idx]
    confidence = float(burst_agg["confidence"])

    top_votes = {
        int(np.argmax(probs))
        for frame in frame_results
        for probs in frame.model_probs.values()
    }
    models_agree = len(top_votes) == 1
    status = _evaluate_review_status(pred_class, confidence, models_agree)

    return BurstInferenceResult(
        frames=frame_results,
        burst_probs=burst_probs,
        pred_class=pred_class,
        pred_class_idx=pred_idx,
        confidence=confidence,
        status=status,
        is_rare_species=pred_class in RARE_SPECIES,
        models_agree=models_agree,
    )
