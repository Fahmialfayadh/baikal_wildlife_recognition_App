"""End-to-end Stage 2 + Stage 3 inference orchestration for single or burst images."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
import torch
from PIL import Image

from src.data.geometry import Box
from src.deploy.model_loader import CPUModelBundle, GPUModelBundle, ModelBundle
from src.deploy.preprocessing import (
    PreprocessedFrame,
    ensure_rgb,
    images_to_batch_tensor,
    preprocess_pil_image,
)
from src.stage3.aggregation import SimpleSequenceAggregator

RARE_SPECIES: frozenset[str] = frozenset({"wolf", "lynx", "badger", "hare"})
DEFAULT_INFER_BATCH_SIZE = 8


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


def run_gpu_stage(
    gpu_bundle: GPUModelBundle | ModelBundle,
    crops_384: Sequence[Image.Image],
    *,
    lite_mode: bool = False,
    batch_size: int = DEFAULT_INFER_BATCH_SIZE,
) -> dict[str, np.ndarray]:
    """Run batched PyTorch Stage 2 forward passes (M2a, M2b, M1 backbone) only."""
    if not crops_384:
        raise ValueError("Minimal satu gambar harus diberikan untuk inference.")

    run_full = not lite_mode and not gpu_bundle.lite_mode
    logits1_chunks: list[np.ndarray] = []
    logits2_chunks: list[np.ndarray] = []
    emb_chunks: list[np.ndarray] = []

    mean_a, std_a = gpu_bundle.m2a_norm
    run_m2b = (
        run_full
        and gpu_bundle.m2b_model is not None
        and gpu_bundle.m2b_norm is not None
    )
    run_m1 = (
        run_full
        and gpu_bundle.m1_backbone is not None
        and gpu_bundle.m1_norm is not None
    )

    with torch.inference_mode():
        for start in range(0, len(crops_384), batch_size):
            chunk = crops_384[start : start + batch_size]
            batch_a = images_to_batch_tensor(
                chunk,
                img_size=gpu_bundle.m2a_img_size,
                mean=mean_a,
                std=std_a,
            ).to(gpu_bundle.device)
            logits1_chunks.append(
                gpu_bundle.m2a_model(batch_a).detach().float().cpu().numpy()
            )

            batch_b: torch.Tensor | None = None
            if run_m2b and gpu_bundle.m2b_model is not None and gpu_bundle.m2b_norm is not None:
                mean_b, std_b = gpu_bundle.m2b_norm
                batch_b = images_to_batch_tensor(
                    chunk,
                    img_size=gpu_bundle.m2b_img_size,
                    mean=mean_b,
                    std=std_b,
                ).to(gpu_bundle.device)
                logits2_chunks.append(
                    gpu_bundle.m2b_model(batch_b).detach().float().cpu().numpy()
                )

            if run_m1 and gpu_bundle.m1_backbone is not None and gpu_bundle.m1_norm is not None:
                mean_m1, std_m1 = gpu_bundle.m1_norm
                if (
                    batch_b is not None
                    and gpu_bundle.m2b_norm == gpu_bundle.m1_norm
                    and gpu_bundle.m2b_img_size == gpu_bundle.m1_img_size
                ):
                    batch_m1 = batch_b
                else:
                    batch_m1 = images_to_batch_tensor(
                        chunk,
                        img_size=gpu_bundle.m1_img_size,
                        mean=mean_m1,
                        std=std_m1,
                    ).to(gpu_bundle.device)
                emb_chunks.append(
                    gpu_bundle.m1_backbone(batch_m1).detach().float().cpu().numpy()
                )

    outputs: dict[str, np.ndarray] = {
        "logits_dl1": np.concatenate(logits1_chunks, axis=0).astype(np.float64),
    }
    if logits2_chunks:
        outputs["logits_dl2"] = np.concatenate(logits2_chunks, axis=0).astype(np.float64)
    if emb_chunks:
        outputs["embeddings"] = np.concatenate(emb_chunks, axis=0).astype(np.float32)
    return outputs


def finalize_stage3_from_gpu(
    filenames: Sequence[str],
    preps: Sequence[PreprocessedFrame],
    gpu_outputs: dict[str, np.ndarray],
    cpu_bundle: CPUModelBundle | ModelBundle,
    *,
    lite_mode: bool = False,
) -> BurstInferenceResult:
    """Run CPU-side XGBoost head, calibration, and Stage 3 pooling."""
    logits_dl1 = gpu_outputs["logits_dl1"]
    logits_dl2 = gpu_outputs.get("logits_dl2")
    embeddings = gpu_outputs.get("embeddings")

    probs_xgb_all: np.ndarray | None = None
    if (
        not lite_mode
        and not cpu_bundle.lite_mode
        and embeddings is not None
        and cpu_bundle.m1_scaler is not None
        and cpu_bundle.m1_pca is not None
        and cpu_bundle.m1_xgb is not None
    ):
        emb_pca = cpu_bundle.m1_pca.transform(
            cpu_bundle.m1_scaler.transform(embeddings.astype(np.float32))
        ).astype(np.float32)
        tabular_mat = np.stack([prep.tabular_vector for prep in preps], axis=0).astype(np.float32)
        x_m1 = np.hstack([emb_pca, tabular_mat]).astype(np.float32)
        probs_xgb_all = np.asarray(cpu_bundle.m1_xgb.predict_proba(x_m1), dtype=np.float64)
        if probs_xgb_all.ndim == 1:
            probs_xgb_all = probs_xgb_all.reshape(len(preps), -1)

    aggregator = SimpleSequenceAggregator(
        temperature_a=cpu_bundle.temp_a,
        temperature_b=cpu_bundle.temp_b,
        num_classes=len(cpu_bundle.classes),
    )

    frame_results: list[FrameInferenceResult] = []
    agg_items: list[dict[str, np.ndarray]] = []
    for idx, (filename, prep) in enumerate(zip(filenames, preps)):
        frame_item: dict[str, np.ndarray] = {"logits_dl1": logits_dl1[idx]}
        if logits_dl2 is not None:
            frame_item["logits_dl2"] = logits_dl2[idx]
        if probs_xgb_all is not None:
            frame_item["probs_xgb"] = probs_xgb_all[idx]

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
        frame_results.append(
            FrameInferenceResult(
                filename=filename,
                preprocessed=prep,
                model_probs=model_probs,
                frame_probs=p_frame,
                pred_class=cpu_bundle.classes[pred_idx],
                confidence=float(p_frame[pred_idx]),
            )
        )
        agg_items.append(frame_item)

    burst_agg = aggregator.aggregate_burst(agg_items)
    burst_probs = burst_agg["aggregated_probs"]
    pred_idx = int(burst_agg["pred_class_idx"])
    pred_class = cpu_bundle.classes[pred_idx]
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


def predict_frames(
    images: Sequence[tuple[str, Image.Image]],
    bundle: ModelBundle,
    *,
    routing_mode: str = "auto",
    force_path_b: bool = False,
    boxes: Sequence[tuple[Box | None, float]] | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> BurstInferenceResult:
    """Run Stage 1 detection (optional) + batched Stage 2 inference + Stage 3 sequence pooling."""
    if not images:
        raise ValueError("Minimal satu gambar harus diberikan untuk inference.")

    effective_mode = "path_b" if force_path_b else routing_mode
    if effective_mode not in {"auto", "path_b", "manual"}:
        raise ValueError(f"routing_mode tidak valid: {routing_mode}")

    total = len(images)
    conf_floor = float(bundle.prep_cfg.geometry.route_conf_floor)
    filenames = [filename for filename, _ in images]
    rgb_images = [ensure_rgb(img) for _, img in images]

    if effective_mode == "auto" and bundle.detector is not None:
        det_outcomes = bundle.detector.detect_batch(rgb_images, conf_floor=conf_floor)
    else:
        det_outcomes = []

    preps: list[PreprocessedFrame] = []
    for idx, rgb in enumerate(rgb_images):
        if effective_mode == "path_b":
            box, det_conf, num_dets, frame_force_b = None, 0.0, 0, True
        elif effective_mode == "manual":
            box, det_conf = boxes[idx] if boxes is not None else (None, 0.0)
            num_dets = 1 if box is not None else 0
            frame_force_b = False
        elif det_outcomes:
            det = det_outcomes[idx]
            box, det_conf, num_dets, frame_force_b = det.box, det.conf, det.num_detections, False
        else:
            box, det_conf, num_dets, frame_force_b = None, 0.0, 0, True

        preps.append(
            preprocess_pil_image(
                rgb,
                prep_cfg=bundle.prep_cfg,
                box=box,
                det_conf=det_conf,
                num_detections=num_dets,
                force_path_b=frame_force_b,
            )
        )

    gpu_outputs = run_gpu_stage(
        bundle,
        [prep.letterbox_384 for prep in preps],
        lite_mode=bundle.lite_mode,
    )
    result = finalize_stage3_from_gpu(
        filenames,
        preps,
        gpu_outputs,
        bundle,
        lite_mode=bundle.lite_mode,
    )
    if progress_callback is not None:
        progress_callback(total, total)
    return result
