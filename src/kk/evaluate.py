from __future__ import annotations

from typing import Optional
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, mean_absolute_error, mean_squared_error, recall_score
from src.kk.downstream import BurstDownstreamResult

def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    """Menghitung Expected Calibration Error (ECE) multiclass."""
    probs = np.asarray(probs, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)

    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_true).astype(np.float64)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n_total = len(y_true)

    for b in range(n_bins):
        low, high = bin_boundaries[b], bin_boundaries[b + 1]
        if b == 0:
            in_bin = (confidences >= low) & (confidences <= high)
        else:
            in_bin = (confidences > low) & (confidences <= high)

        prop_in_bin = np.sum(in_bin) / max(n_total, 1)
        if prop_in_bin > 0:
            acc_in_bin = np.mean(accuracies[in_bin])
            conf_in_bin = np.mean(confidences[in_bin])
            ece += prop_in_bin * abs(acc_in_bin - conf_in_bin)

    return float(ece)

def compute_multiclass_brier(probs: np.ndarray, y_true: np.ndarray) -> float:
    """Menghitung multiclass Brier Score (semakin kecil semakin baik)."""
    probs = np.asarray(probs, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)
    n_samples, n_classes = probs.shape

    one_hot = np.zeros((n_samples, n_classes), dtype=np.float64)
    one_hot[np.arange(n_samples), y_true] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))

def compute_error_capture_rate(
    y_true_seq: np.ndarray,
    y_pred_seq: np.ndarray,
    triage_score: np.ndarray,
    review_budget_ratio: float = 0.25,
) -> float:
    """
    Menghitung Error Capture Rate (@review_budget_ratio):
    Persentase kesalahan prediksi sequence yang berhasil tertangkap di top-K% skor triage tertinggi.
    """
    errors = (y_true_seq != y_pred_seq).astype(np.int64)
    total_errors = int(np.sum(errors))
    if total_errors == 0:
        return 1.0

    n_bursts = len(y_true_seq)
    k_review = max(1, int(round(review_budget_ratio * n_bursts)))
    # Urutkan burst dari skor triage tertinggi ke terendah
    top_review_idx = np.argsort(-triage_score)[:k_review]
    captured_errors = int(np.sum(errors[top_review_idx]))
    return float(captured_errors / total_errors)

def evaluate_experiment_variant(
    variant_name: str,
    downstream_res: BurstDownstreamResult,
    class_names: list[str],
    rare_classes: Optional[list[str]] = None,
    y_target_frame: Optional[np.ndarray] = None,
    y_pred_frame: Optional[np.ndarray] = None,
) -> dict[str, float | str]:
    """Menghitung seluruh metrik evaluasi untuk satu varian eksperimen."""
    if downstream_res.y_true_seq is None:
        raise ValueError("y_true_seq tidak tersedia untuk evaluasi.")

    y_true = downstream_res.y_true_seq
    y_pred = downstream_res.y_pred_seq
    P_seq = downstream_res.P_seq

    # 1. Metrik Internal Fuzzy (jika y_target & y_pred tersedia)
    if y_target_frame is not None and y_pred_frame is not None:
        rmse_fuzzy = float(np.sqrt(mean_squared_error(y_target_frame, y_pred_frame)))
        mae_fuzzy = float(mean_absolute_error(y_target_frame, y_pred_frame))
    else:
        rmse_fuzzy = np.nan
        mae_fuzzy = np.nan

    # 2. Metrik Klasifikasi Level Burst
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    # Recall khusus spesies langka (misal wolf, lynx, badger, hare)
    if rare_classes:
        rare_indices = [class_names.index(c) for c in rare_classes if c in class_names]
        if rare_indices:
            per_class_recall = recall_score(
                y_true, y_pred, labels=rare_indices, average="macro", zero_division=0
            )
            rare_macro_recall = float(per_class_recall)
        else:
            rare_macro_recall = np.nan
    else:
        rare_macro_recall = np.nan

    # 3. Kalibrasi Probabilitas
    ece = compute_ece(P_seq, y_true, n_bins=10)
    brier = compute_multiclass_brier(P_seq, y_true)

    # 4. Efisiensi Human Triage (@25% budget review)
    ecr_25 = compute_error_capture_rate(
        y_true, y_pred, downstream_res.triage_score, review_budget_ratio=0.25
    )

    return {
        "Method": variant_name,
        "Fuzzy_RMSE": round(rmse_fuzzy, 4) if not np.isnan(rmse_fuzzy) else np.nan,
        "Fuzzy_MAE": round(mae_fuzzy, 4) if not np.isnan(mae_fuzzy) else np.nan,
        "Burst_Macro_F1": round(macro_f1, 4),
        "Burst_Weighted_F1": round(weighted_f1, 4),
        "Rare_Class_Recall": round(rare_macro_recall, 4) if not np.isnan(rare_macro_recall) else np.nan,
        "ECE": round(ece, 4),
        "Brier_Score": round(brier, 4),
        "Error_Capture@25%": round(ecr_25, 4),
    }

def build_comparison_table(results: list[dict[str, float | str]]) -> pd.DataFrame:
    """Menyusun DataFrame perbandingan 4 varian dan menandai model pemenang (Champion)."""
    df = pd.DataFrame(results)
    # Pilih pemenang berdasarkan Burst_Macro_F1 tertinggi, lalu ECE terendah sebagai tie-breaker
    best_idx = df.sort_values(
        by=["Burst_Macro_F1", "ECE"], ascending=[False, True]
    ).index[0]
    df["Is_Champion"] = False
    df.loc[best_idx, "Is_Champion"] = True
    return df