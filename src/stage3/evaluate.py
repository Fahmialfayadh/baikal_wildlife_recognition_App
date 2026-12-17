from __future__ import annotations

from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    recall_score,
)


def compute_brier_multiclass(probs: np.ndarray, y_true: np.ndarray) -> float:
    n_samples, n_classes = probs.shape
    one_hot = np.zeros((n_samples, n_classes), dtype=np.float64)
    one_hot[np.arange(n_samples), y_true] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def evaluate_single_predictor(
    model_name: str,
    granularity: str,
    probs: np.ndarray,
    y_true: np.ndarray,
    class_names: list[str],
    rare_classes: list[str],
) -> dict[str, float | str]:
    """Menghitung metrik lengkap untuk satu titik banding ablation study."""
    y_pred = np.argmax(probs, axis=1)
    labels_all = list(range(len(class_names)))

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    rare_idx = [class_names.index(c) for c in rare_classes if c in class_names]
    if rare_idx:
        rare_f1 = float(f1_score(y_true, y_pred, labels=rare_idx, average="macro", zero_division=0))
        rare_recall = float(recall_score(y_true, y_pred, labels=rare_idx, average="macro", zero_division=0))
    else:
        rare_f1 = np.nan
        rare_recall = np.nan

    m_logloss = float(log_loss(y_true, probs, labels=labels_all))
    brier = compute_brier_multiclass(probs, y_true)

    return {
        "Model / Variant": model_name,
        "Level": granularity,
        "Accuracy": round(acc, 4),
        "Macro_F1": round(macro_f1, 4),
        "Weighted_F1": round(weighted_f1, 4),
        "Rare_Macro_F1": round(rare_f1, 4),
        "Rare_Macro_Recall": round(rare_recall, 4),
        "Log_Loss": round(m_logloss, 4),
        "Brier_Score": round(brier, 4),
    }


def run_stage3_evaluation_from_aggregator(
    df_bursts: pd.DataFrame,
    df_frames_export: pd.DataFrame,
    class_names: list[str],
    rare_classes: Optional[list[str]] = None,
    output_dir: str | Path = "outputs/datmin_stage3",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Mengevaluasi output langsung dari SimpleSequenceAggregator.aggregate_dataset():
    - df_bursts: DataFrame hasil agregasi burst (berisi kolom list probabilitas)
    - df_frames_export: DataFrame frame-level terkalibrasi (p_dl_*, p_xgb_*)
    """
    if "y_true" not in df_bursts.columns:
        raise ValueError("Kolom 'y_true' wajib ada pada df_bursts untuk evaluasi.")

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    rare_list = rare_classes if rare_classes is not None else ["wolf", "lynx", "badger", "hare"]

    y_true_b = df_bursts["y_true"].to_numpy(dtype=np.int64)
    P_burst_avg = np.vstack(df_bursts["aggregated_probs"].to_numpy())

    ablation_configs: list[tuple[str, str, np.ndarray, np.ndarray]] = []

    # 1. Model tunggal level burst (jika kolomnya tersedia di df_bursts)
    if "burst_probs_dl1" in df_bursts.columns:
        P_b_dl1 = np.vstack(df_bursts["burst_probs_dl1"].to_numpy())
        ablation_configs.append(("1. DL Model 1 Only (Calibrated)", "Burst", P_b_dl1, y_true_b))
    else:
        P_b_dl1 = None

    if "burst_probs_dl2" in df_bursts.columns:
        P_b_dl2 = np.vstack(df_bursts["burst_probs_dl2"].to_numpy())
        ablation_configs.append(("2. DL Model 2 Only (Calibrated)", "Burst", P_b_dl2, y_true_b))
    else:
        P_b_dl2 = None

    if "burst_probs_xgb" in df_bursts.columns:
        P_b_xgb = np.vstack(df_bursts["burst_probs_xgb"].to_numpy())
        ablation_configs.append(("3. XGBoost Metadata Only", "Burst", P_b_xgb, y_true_b))
    else:
        P_b_xgb = None

    if P_b_dl1 is not None and P_b_dl2 is not None:
        ablation_configs.append(("4. DL1 + DL2 Simple Avg", "Burst", 0.5 * (P_b_dl1 + P_b_dl2), y_true_b))

    # 2. Frame-level Simple Average (dari df_frames_export)
    if "y_true" in df_frames_export.columns:
        dl_cols = [f"p_dl_{c}" for c in class_names]
        xgb_cols = [f"p_xgb_{c}" for c in class_names]
        P_f_dl = df_frames_export[dl_cols].to_numpy(dtype=np.float64)
        P_f_xgb = df_frames_export[xgb_cols].to_numpy(dtype=np.float64)
        # Bobot frame: (2/3 * P_dl_avg + 1/3 * P_xgb) == (P_dl1 + P_dl2 + P_xgb) / 3
        P_f_avg = (2.0 * P_f_dl + P_f_xgb) / 3.0 if (P_b_dl1 is not None and P_b_dl2 is not None) else 0.5 * (P_f_dl + P_f_xgb)
        y_true_f = df_frames_export["y_true"].to_numpy(dtype=np.int64)
        ablation_configs.append(("5. Frame Simple Avg (All Models)", "Frame", P_f_avg, y_true_f))

    # 3. Burst-level Simple Average (Output utama Stage 3)
    ablation_configs.append(("6. Burst Simple Avg (Stage 3 Final)", "Burst", P_burst_avg, y_true_b))

    df_ablation = pd.DataFrame([
        evaluate_single_predictor(name, lvl, probs, y_gt, class_names, rare_list)
        for name, lvl, probs, y_gt in ablation_configs
    ])
    df_ablation.to_csv(out_path / "stage3_ablation_metrics.csv", index=False)

    # 4. Perbandingan Per-Class F1 & Recall
    preds_map = {"Simple_Avg_Burst": np.argmax(P_burst_avg, axis=1)}
    if P_b_dl1 is not None:
        preds_map["DL1"] = np.argmax(P_b_dl1, axis=1)
    if P_b_dl2 is not None:
        preds_map["DL2"] = np.argmax(P_b_dl2, axis=1)
    if P_b_xgb is not None:
        preds_map["XGB"] = np.argmax(P_b_xgb, axis=1)

    per_class_rows = []
    for c_idx, cname in enumerate(class_names):
        row: dict[str, object] = {
            "Species": cname,
            "Is_Rare": cname in rare_list,
            "Burst_Support": int(np.sum(y_true_b == c_idx)),
        }
        single_f1s = []
        for m_key, y_p in preds_map.items():
            f1_c = float(f1_score(y_true_b, y_p, labels=[c_idx], average="macro", zero_division=0))
            rec_c = float(recall_score(y_true_b, y_p, labels=[c_idx], average="macro", zero_division=0))
            row[f"F1_{m_key}"] = round(f1_c, 4)
            row[f"Recall_{m_key}"] = round(rec_c, 4)
            if m_key != "Simple_Avg_Burst":
                single_f1s.append(f1_c)

        if single_f1s:
            row["F1_Gain_vs_Best_Single"] = round(row["F1_Simple_Avg_Burst"] - max(single_f1s), 4)
        per_class_rows.append(row)

    df_per_class = pd.DataFrame(per_class_rows)
    df_per_class.to_csv(out_path / "stage3_per_class_comparison.csv", index=False)

    # 5. Classification Report & Plot Confusion Matrix
    report_txt = classification_report(
        y_true_b,
        preds_map["Simple_Avg_Burst"],
        target_names=class_names,
        digits=4,
        zero_division=0,
    )
    (out_path / "stage3_classification_report.txt").write_text(report_txt, encoding="utf-8")

    cm = confusion_matrix(y_true_b, preds_map["Simple_Avg_Burst"], normalize="true")
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_xlabel("Predicted Species (Burst Simple Average)")
    ax.set_ylabel("True Species")
    ax.set_title("Normalized Confusion Matrix — Stage 3 Burst Simple Average")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(out_path / "stage3_confusion_matrix.png", dpi=200)
    plt.close(fig)

    return df_ablation, df_per_class