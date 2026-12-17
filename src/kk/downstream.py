from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import numpy as np
import pandas as pd
from src.kk.features import EPS, FuzzyFeatureBundle

@dataclass
class BurstDownstreamResult:
    """Kontainer hasil agregasi level burst/sequence dan routing triage."""

    burst_ids: np.ndarray        # Shape: (B,) -> ID unik tiap burst
    P_seq: np.ndarray            # Shape: (B, C) -> distribusi probabilitas level sequence
    y_pred_seq: np.ndarray       # Shape: (B,) -> prediksi kelas spesies level sequence
    y_true_seq: Optional[np.ndarray]  # Shape: (B,) -> label ground-truth sequence (jika ada)
    conf_seq: np.ndarray         # Shape: (B,) -> max probability level sequence
    triage_score: np.ndarray     # Shape: (B,) -> skor prioritas review [0, 100]
    triage_status: np.ndarray    # Shape: (B,) -> "AUTO_ACCEPT" | "STANDARD_REVIEW" | "CRITICAL_REVIEW"

def fuse_frame_probabilities(
    P_dl: np.ndarray,
    P_xgb: np.ndarray,
    x1_margin_dl: np.ndarray,
    x2_margin_xgb: np.ndarray,
    eps: float = EPS,
) -> np.ndarray:
    """
    Menggabungkan distribusi probabilitas frame dari DL dan XGBoost secara dinamis
    berdasarkan rasio margin keyakinan relatif masing-masing model:
    gamma_t = margin_dl / (margin_dl + margin_xgb + eps)
    """
    P_dl = np.asarray(P_dl, dtype=np.float64)
    P_xgb = np.asarray(P_xgb, dtype=np.float64)
    x1 = np.asarray(x1_margin_dl, dtype=np.float64)
    x2 = np.asarray(x2_margin_xgb, dtype=np.float64)

    gamma = x1 / (x1 + x2 + eps)
    # Fallback ke rata-rata seimbang (0.5) jika margin keduanya sama-sama 0
    zero_mask = (x1 + x2) <= eps
    gamma = np.where(zero_mask, 0.5, gamma)

    P_fused = gamma[:, None] * P_dl + (1.0 - gamma[:, None]) * P_xgb
    # Pastikan distribusi tetap ternormalisasi
    P_fused /= np.sum(P_fused, axis=1, keepdims=True) + eps
    return P_fused

def assign_triage_status(
    triage_scores: np.ndarray,
    critical_thresh: float = 65.0,
    standard_thresh: float = 30.0,
) -> np.ndarray:
    """Memetakan skor triage [0, 100] ke dalam 3 kategori aksi kurator."""
    statuses = np.full(len(triage_scores), "AUTO_ACCEPT", dtype=object)
    statuses[triage_scores >= standard_thresh] = "STANDARD_REVIEW"
    statuses[triage_scores >= critical_thresh] = "CRITICAL_REVIEW"
    return statuses

def run_downstream_pipeline(
    bundle: FuzzyFeatureBundle,
    w_fuzzy: Optional[np.ndarray] = None,
    min_frame_weight: float = 0.05,
    critical_thresh: float = 65.0,
    standard_thresh: float = 30.0,
    eps: float = EPS,
) -> BurstDownstreamResult:
    """
    Menjalankan Algorithm 4 (Downstream Fusion, Burst Aggregation & Human Triage):
    - Jika w_fuzzy is None: menjalankan Baseline Non-Fuzzy (uniform burst averaging).
    - Jika w_fuzzy diberikan: menjalankan Fuzzy-Weighted Burst Pooling & Triage.
    """
    n_samples = bundle.P_dl.shape[0]

    # 1. Fusi probabilitas level frame
    if w_fuzzy is None:
        # Baseline Non-Fuzzy: rata-rata seimbang DL + XGBoost
        P_fused = 0.5 * (bundle.P_dl + bundle.P_xgb)
        frame_weights = np.ones(n_samples, dtype=np.float64)
        # Untuk baseline, proxy reliabilitas memakai max confidence rata-rata
        raw_reliability = np.max(P_fused, axis=1)
    else:
        w_arr = np.asarray(w_fuzzy, dtype=np.float64).ravel()
        if len(w_arr) != n_samples:
            raise ValueError(f"Panjang w_fuzzy ({len(w_arr)}) tidak sama dengan N ({n_samples}).")

        P_fused = fuse_frame_probabilities(
            P_dl=bundle.P_dl,
            P_xgb=bundle.P_xgb,
            x1_margin_dl=bundle.X_raw[:, 0],
            x2_margin_xgb=bundle.X_raw[:, 1],
            eps=eps,
        )
        frame_weights = np.maximum(w_arr, min_frame_weight)
        raw_reliability = np.clip(w_arr, 0.0, 1.0)

    # 2. Kelompokkan berdasarkan burst_id secara terurut
    df_meta = pd.DataFrame({
        "row_idx": np.arange(n_samples),
        "burst_id": bundle.burst_id,
    })
    grouped = df_meta.groupby("burst_id", sort=False)

    burst_ids_list = []
    P_seq_list = []
    y_true_seq_list = []
    triage_score_list = []

    for b_id, group in grouped:
        idx = group["row_idx"].to_numpy(dtype=np.int64)
        w_sub = frame_weights[idx]
        p_sub = P_fused[idx]

        p_seq = np.sum(w_sub[:, None] * p_sub, axis=0) / (np.sum(w_sub) + eps)
        p_seq /= np.sum(p_seq) + eps

        w_bar_b = float(np.mean(raw_reliability[idx]))
        s_b = 100.0 * (1.0 - w_bar_b)

        burst_ids_list.append(b_id)
        P_seq_list.append(p_seq)
        triage_score_list.append(s_b)

        if bundle.y_true is not None:
            # Ground-truth spesies konsisten dalam satu burst
            vals, counts = np.unique(bundle.y_true[idx], return_counts=True)
            y_true_seq_list.append(int(vals[np.argmax(counts)]))

    burst_ids_arr = np.array(burst_ids_list)
    P_seq_arr = np.vstack(P_seq_list)
    y_pred_seq_arr = np.argmax(P_seq_arr, axis=1)
    conf_seq_arr = np.max(P_seq_arr, axis=1)
    triage_score_arr = np.clip(np.array(triage_score_list, dtype=np.float64), 0.0, 100.0)
    triage_status_arr = assign_triage_status(
        triage_score_arr,
        critical_thresh=critical_thresh,
        standard_thresh=standard_thresh,
    )
    y_true_seq_arr = np.array(y_true_seq_list, dtype=np.int64) if bundle.y_true is not None else None

    return BurstDownstreamResult(
        burst_ids=burst_ids_arr,
        P_seq=P_seq_arr,
        y_pred_seq=y_pred_seq_arr,
        y_true_seq=y_true_seq_arr,
        conf_seq=conf_seq_arr,
        triage_score=triage_score_arr,
        triage_status=triage_status_arr,
    )