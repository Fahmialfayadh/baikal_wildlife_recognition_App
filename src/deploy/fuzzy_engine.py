"""TSK Fuzzy (AdaBoost.R2) inference & Human Triage engine for deployment."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.deploy.inference import RARE_SPECIES, BurstInferenceResult
from src.kk.downstream import fuse_frame_probabilities, run_downstream_pipeline
from src.kk.features import (
    AntiLeakageMinMaxScaler,
    FuzzyFeatureBundle,
    build_raw_features,
    compute_reliability_target,
    extract_probability_matrices,
)
from src.kk.tsk_adaboost import TSKAdaBoostEnsemble


@dataclass
class FuzzyBundle:
    """Val-calibrated scaler and TSK AdaBoost.R2 champion model for KK mode."""

    scaler: AntiLeakageMinMaxScaler
    model: TSKAdaBoostEnsemble
    classes: tuple[str, ...]
    star_rules_df: pd.DataFrame


@dataclass
class FuzzyFrameDetail:
    """Fuzzy features, reliability weight, and fused prediction for one frame."""

    filename: str
    margin_dl: float
    margin_xgb: float
    cosine_sim: float
    w_fuzzy: float
    pred_class: str
    confidence: float


@dataclass
class FuzzyBurstResult:
    """Aggregated KK TSK Fuzzy burst prediction and Human Triage routing."""

    frames: list[FuzzyFrameDetail]
    burst_probs: np.ndarray
    pred_class: str
    pred_class_idx: int
    confidence: float
    mean_reliability: float
    triage_score: float
    triage_status: str
    is_rare_species: bool
    star_rules_df: pd.DataFrame


def _resolve_val_parquet(root: Path) -> Path:
    candidates = (
        root / "outputs" / "datmin_stage3" / "val_predictions.parquet",
        root / "data" / "val_predictions.parquet",
    )
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        "File kalibrasi Val tidak ditemukan untuk melatih TSK Fuzzy "
        "(outputs/datmin_stage3/val_predictions.parquet)."
    )


def load_fuzzy_bundle(repo_root: str | Path | None = None) -> FuzzyBundle:
    """Fit AntiLeakageMinMaxScaler and TSKAdaBoostEnsemble strictly on Stage 3 Val split."""
    root = Path(repo_root) if repo_root else Path(__file__).resolve().parents[2]
    val_df = pd.read_parquet(_resolve_val_parquet(root))

    p_dl_val, p_xgb_val, class_names = extract_probability_matrices(
        val_df, dl_prefix="p_dl_", xgb_prefix="p_xgb_"
    )
    X_val_raw = build_raw_features(p_dl_val, p_xgb_val)
    scaler = AntiLeakageMinMaxScaler()
    X_val_scaled = scaler.fit_transform(X_val_raw)

    y_val = val_df["y_true"].to_numpy(dtype=np.int64)
    Y_val = compute_reliability_target(p_dl_val, p_xgb_val, y_val)

    model = TSKAdaBoostEnsemble(
        n_mfs=3,
        lambda_reg=1e-2,
        sigma_init=0.20,
        max_iter=27,
        weight_by_firing=True,
    ).fit(X_val_scaled, Y_val)

    return FuzzyBundle(
        scaler=scaler,
        model=model,
        classes=tuple(class_names),
        star_rules_df=model.get_star_rules_dataframe(),
    )


def run_fuzzy_inference(
    stage3_result: BurstInferenceResult,
    fuzzy_bundle: FuzzyBundle,
    classes: tuple[str, ...],
) -> FuzzyBurstResult:
    """Compute fuzzy reliability weights, burst pooling, and Human Triage from Stage 2+3 frames."""
    p_dl_rows: list[np.ndarray] = []
    p_xgb_rows: list[np.ndarray] = []

    for frame in stage3_result.frames:
        dl_parts = [
            frame.model_probs[name]
            for name in ("M2a ConvNeXtV2", "M2b DINOv2")
            if name in frame.model_probs
        ]
        p_dl = np.mean(dl_parts, axis=0) if dl_parts else frame.frame_probs
        p_xgb = frame.model_probs.get("M1 XGBoost", p_dl)
        p_dl_rows.append(p_dl)
        p_xgb_rows.append(p_xgb)

    P_dl = np.vstack(p_dl_rows).astype(np.float64)
    P_xgb = np.vstack(p_xgb_rows).astype(np.float64)

    X_raw = build_raw_features(P_dl, P_xgb)
    X_scaled = fuzzy_bundle.scaler.transform(X_raw)
    w_fuzzy = fuzzy_bundle.model.predict(X_scaled)

    bundle = FuzzyFeatureBundle(
        X_raw=X_raw,
        X_scaled=X_scaled,
        Y_target=None,
        P_dl=P_dl,
        P_xgb=P_xgb,
        y_true=None,
        burst_id=np.array(["uploaded_burst"] * len(stage3_result.frames)),
        frame_id=np.array([f.filename for f in stage3_result.frames]),
    )
    downstream = run_downstream_pipeline(
        bundle=bundle,
        w_fuzzy=w_fuzzy,
        min_frame_weight=0.05,
        critical_thresh=65.0,
        standard_thresh=30.0,
    )

    P_fused = fuse_frame_probabilities(
        P_dl=P_dl,
        P_xgb=P_xgb,
        x1_margin_dl=X_raw[:, 0],
        x2_margin_xgb=X_raw[:, 1],
    )

    frame_details: list[FuzzyFrameDetail] = []
    for idx, frame in enumerate(stage3_result.frames):
        f_idx = int(np.argmax(P_fused[idx]))
        frame_details.append(
            FuzzyFrameDetail(
                filename=frame.filename,
                margin_dl=float(X_raw[idx, 0]),
                margin_xgb=float(X_raw[idx, 1]),
                cosine_sim=float(X_raw[idx, 2]),
                w_fuzzy=float(w_fuzzy[idx]),
                pred_class=classes[f_idx],
                confidence=float(P_fused[idx, f_idx]),
            )
        )

    pred_idx = int(downstream.y_pred_seq[0])
    pred_class = classes[pred_idx]
    return FuzzyBurstResult(
        frames=frame_details,
        burst_probs=downstream.P_seq[0],
        pred_class=pred_class,
        pred_class_idx=pred_idx,
        confidence=float(downstream.conf_seq[0]),
        mean_reliability=float(np.mean(w_fuzzy)),
        triage_score=float(downstream.triage_score[0]),
        triage_status=str(downstream.triage_status[0]),
        is_rare_species=pred_class in RARE_SPECIES,
        star_rules_df=fuzzy_bundle.star_rules_df,
    )
