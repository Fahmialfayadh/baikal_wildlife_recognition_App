"""Stage 3: Sequence Aggregation using Simple Average (Uniform Weighting).
Supports route-specific temperature scaling for DL logits and multi-model
fusion (DL1 + DL2 + XGBoost) across burst groups.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
try:
    import torch
except ImportError:
    torch = None


EPS = 1e-8


def apply_temperature_scaling(
    logits: np.ndarray | list[float] | object,
    temperature: float = 1.0,
) -> np.ndarray:
    """Apply temperature scaling to raw logits (1D or 2D array)."""
    if torch is not None and isinstance(logits, torch.Tensor):
        logits_np = logits.detach().cpu().numpy().astype(np.float64)
    else:
        logits_np = np.asarray(logits, dtype=np.float64)

    if temperature <= 0:
        raise ValueError("Temperature must be greater than 0.")

    scaled = logits_np / temperature
    exp_logits = np.exp(scaled - np.max(scaled, axis=-1, keepdims=True))
    probs = exp_logits / (np.sum(exp_logits, axis=-1, keepdims=True) + EPS)
    return probs


class SimpleSequenceAggregator:
    """Aggregates frame-level predictions (calibrated DL logits & XGBoost probs)
    within each burst group using simple average pooling (uniform weighting).
    """

    def __init__(
        self,
        temperature_a: float = 1.0,
        temperature_b: float = 1.0,
        num_classes: int = 8,
    ) -> None:
        self.temp_a = temperature_a
        self.temp_b = temperature_b
        self.num_classes = num_classes

    def calibrate_frame_row(self, frame: dict) -> dict[str, np.ndarray]:
        """Convert raw logits/probs of a single frame into calibrated probability vectors."""
        out: dict[str, np.ndarray] = {}

        # Mode A: Multi-model parallel scores dalam 1 dict frame (untuk evaluasi & handoff KK)
        if "logits_dl1" in frame and frame["logits_dl1"] is not None:
            out["p_dl1"] = apply_temperature_scaling(frame["logits_dl1"], self.temp_a)
        if "logits_dl2" in frame and frame["logits_dl2"] is not None:
            out["p_dl2"] = apply_temperature_scaling(frame["logits_dl2"], self.temp_b)
        if "probs_xgb" in frame and frame["probs_xgb"] is not None:
            xgb_raw = frame["probs_xgb"]
            p_xgb = xgb_raw.detach().cpu().numpy() if (torch is not None and isinstance(xgb_raw, torch.Tensor)) else np.asarray(xgb_raw, dtype=np.float64)
            out["p_xgb"] = p_xgb / (np.sum(p_xgb) + EPS)

        # Mode B: Single-route fallback (menjaga kompatibilitas penuh dengan struktur lamamu)
        if not out and "scores" in frame:
            scores = frame["scores"]
            if frame.get("is_dl", True):
                route = frame.get("route", "Path_A")
                temp = self.temp_a if route == "Path_A" else self.temp_b
                out["p_single"] = apply_temperature_scaling(scores, temperature=temp)
            else:
                p_s = scores.detach().cpu().numpy() if (torch is not None and isinstance(scores, torch.Tensor)) else np.asarray(scores, dtype=np.float64)
                out["p_single"] = p_s / (np.sum(p_s) + EPS)

        # Hitung Simple Average tingkat frame dari seluruh model yang tersedia di frame ini
        model_probs = list(out.values())
        if not model_probs:
            raise ValueError("Tidak ada logits atau probabilitas valid pada frame dict.")
        out["p_frame_avg"] = np.mean(np.stack(model_probs, axis=0), axis=0)
        return out

    def aggregate_burst(self, frame_preds: list[dict]) -> dict:
        """Aggregate predictions of all frames belonging to a single burst group."""
        if not frame_preds:
            raise ValueError("frame_preds list cannot be empty for a burst group.")

        frame_avg_list = []
        dl1_list, dl2_list, xgb_list = [], [], []

        for frame in frame_preds:
            cal = self.calibrate_frame_row(frame)
            frame_avg_list.append(cal["p_frame_avg"])
            if "p_dl1" in cal:
                dl1_list.append(cal["p_dl1"])
            if "p_dl2" in cal:
                dl2_list.append(cal["p_dl2"])
            if "p_xgb" in cal:
                xgb_list.append(cal["p_xgb"])

        mean_probs = np.mean(np.stack(frame_avg_list, axis=0), axis=0)
        mean_probs /= np.sum(mean_probs) + EPS

        pred_class_idx = int(np.argmax(mean_probs))
        confidence = float(mean_probs[pred_class_idx])

        result = {
            "aggregated_probs": mean_probs,
            "pred_class_idx": pred_class_idx,
            "confidence": confidence,
            "frame_count": len(frame_preds),
        }
        if dl1_list:
            result["burst_probs_dl1"] = np.mean(np.stack(dl1_list, axis=0), axis=0)
        if dl2_list:
            result["burst_probs_dl2"] = np.mean(np.stack(dl2_list, axis=0), axis=0)
        if xgb_list:
            result["burst_probs_xgb"] = np.mean(np.stack(xgb_list, axis=0), axis=0)
        return result

    def aggregate_dataset(
        self,
        df_frames: pd.DataFrame,
        group_col: str = "burst_group_id",
        class_names: list[str] | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Batch aggregate dataframe frame-level menjadi:
        1. df_bursts: hasil prediksi tingkat burst untuk evaluasi Datmin.
        2. df_frames_export: probabilitas terkalibrasi per frame (p_dl_*, p_xgb_*)
           yang siap di-export ke Parquet untuk handoff ke proyek KK.
        """
        burst_results = []
        frame_export_rows = []

        for burst_id, group in df_frames.groupby(group_col, sort=False):
            frame_preds = []
            for idx, row in group.iterrows():
                item = {
                    "logits_dl1": row.get("logits_dl1", None),
                    "logits_dl2": row.get("logits_dl2", None),
                    "probs_xgb": row.get("probs_xgb", None),
                    "scores": row.get("scores", None),
                    "route": row.get("route", "Path_A"),
                    "is_dl": row.get("is_dl", True),
                }
                frame_preds.append(item)

                # Simpan baris terkalibrasi level frame untuk handoff ke KK
                cal = self.calibrate_frame_row(item)
                f_row = {
                    "frame_id": row.get("frame_id", idx),
                    group_col: burst_id,
                }
                if "y_true" in row:
                    f_row["y_true"] = int(row["y_true"])

                # Rata-rata 2 model DL sebagai p_dl_* untuk input fitur x1 & x3 di KK
                dl_models = [cal[k] for k in ("p_dl1", "p_dl2") if k in cal]
                p_dl_combined = np.mean(np.stack(dl_models, axis=0), axis=0) if dl_models else cal["p_frame_avg"]
                p_xgb_vec = cal.get("p_xgb", cal["p_frame_avg"])

                names = class_names or [f"c{c}" for c in range(len(p_dl_combined))]
                for c_idx, cname in enumerate(names):
                    f_row[f"p_dl_{cname}"] = float(p_dl_combined[c_idx])
                    f_row[f"p_xgb_{cname}"] = float(p_xgb_vec[c_idx])
                frame_export_rows.append(f_row)

            agg = self.aggregate_burst(frame_preds)
            b_row = {
                group_col: burst_id,
                "pred_class_idx": agg["pred_class_idx"],
                "confidence": agg["confidence"],
                "frame_count": agg["frame_count"],
                "aggregated_probs": agg["aggregated_probs"].tolist(),
            }
            if "y_true" in group.columns:
                b_row["y_true"] = int(group["y_true"].mode().iloc[0])
            if "burst_probs_dl1" in agg:
                b_row["burst_probs_dl1"] = agg["burst_probs_dl1"].tolist()
            if "burst_probs_dl2" in agg:
                b_row["burst_probs_dl2"] = agg["burst_probs_dl2"].tolist()
            if "burst_probs_xgb" in agg:
                b_row["burst_probs_xgb"] = agg["burst_probs_xgb"].tolist()

            burst_results.append(b_row)

        return pd.DataFrame(burst_results), pd.DataFrame(frame_export_rows)