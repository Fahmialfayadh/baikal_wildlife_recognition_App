from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import numpy as np
import pandas as pd

EPS = 1e-8

@dataclass
class FuzzyFeatureBundle:
    """Kontainer hasil ekstraksi fitur untuk satu split data (Val atau Test)."""

    X_raw: np.ndarray          # Shape: (N, 3) -> [margin_dl, margin_xgb, cosine_sim]
    X_scaled: np.ndarray       # Shape: (N, 3) -> ternormalisasi [0, 1] via Val scaler
    Y_target: Optional[np.ndarray]  # Shape: (N,) -> target reliabilitas [0, 1] (jika label tersedia)
    P_dl: np.ndarray           # Shape: (N, C) -> matriks probabilitas model DL
    P_xgb: np.ndarray          # Shape: (N, C) -> matriks probabilitas model XGBoost
    y_true: Optional[np.ndarray]    # Shape: (N,) -> label kelas ground-truth (int)
    burst_id: np.ndarray       # Shape: (N,) -> ID sekuens/burst tiap frame
    frame_id: np.ndarray       # Shape: (N,) -> ID unik frame

class AntiLeakageMinMaxScaler:
    """Min-Max Scaler [0, 1] yang hanya di-fit pada data Val untuk mencegah data leakage."""

    def __init__(self, eps: float = EPS) -> None:
        self.eps = eps
        self.min_: Optional[np.ndarray] = None
        self.max_: Optional[np.ndarray] = None

    def fit(self, X_val: np.ndarray) -> AntiLeakageMinMaxScaler:
        X_val = np.asarray(X_val, dtype=np.float64)
        self.min_ = np.min(X_val, axis=0)
        self.max_ = np.max(X_val, axis=0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.min_ is None or self.max_ is None:
            raise RuntimeError("Scaler belum di-fit. Panggil fit(X_val) terlebih dahulu.")
        X = np.asarray(X, dtype=np.float64)
        denom = (self.max_ - self.min_) + self.eps
        X_scaled = (X - self.min_) / denom
        return np.clip(X_scaled, 0.0, 1.0)

    def fit_transform(self, X_val: np.ndarray) -> np.ndarray:
        return self.fit(X_val).transform(X_val)

def compute_top2_margin(probs: np.ndarray) -> np.ndarray:
    """Menghitung selisih probabilitas top-1 dan top-2 untuk setiap baris (N, C)."""
    probs = np.asarray(probs, dtype=np.float64)
    if probs.ndim != 2 or probs.shape[1] < 2:
        raise ValueError("Matriks probabilitas harus berdimensi (N, C) dengan C >= 2.")
    sorted_probs = np.sort(probs, axis=1)
    top1 = sorted_probs[:, -1]
    top2 = sorted_probs[:, -2]
    return np.clip(top1 - top2, 0.0, 1.0)

def compute_cosine_similarity(p_dl: np.ndarray, p_xgb: np.ndarray, eps: float = EPS) -> np.ndarray:
    """Menghitung cosine similarity antar distribusi probabilitas DL dan XGBoost per sampel."""
    p_dl = np.asarray(p_dl, dtype=np.float64)
    p_xgb = np.asarray(p_xgb, dtype=np.float64)
    if p_dl.shape != p_xgb.shape:
        raise ValueError(f"Shape P_dl {p_dl.shape} tidak sama dengan P_xgb {p_xgb.shape}.")

    dot_prod = np.sum(p_dl * p_xgb, axis=1)
    norm_dl = np.linalg.norm(p_dl, axis=1)
    norm_xgb = np.linalg.norm(p_xgb, axis=1)
    cos_sim = dot_prod / (norm_dl * norm_xgb + eps)
    return np.clip(cos_sim, 0.0, 1.0)

def compute_reliability_target(
    p_dl: np.ndarray,
    p_xgb: np.ndarray,
    y_true: np.ndarray,
) -> np.ndarray:
    """
    Menghitung target reliabilitas kontinu Y_i in [0, 1] untuk pelatihan TSK di Val:
    Y_i = 0.5 * (I(y_hat_dl == y*) * p_dl[y*] + I(y_hat_xgb == y*) * p_xgb[y*])
    """
    p_dl = np.asarray(p_dl, dtype=np.float64)
    p_xgb = np.asarray(p_xgb, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)

    n_samples = len(y_true)
    row_idx = np.arange(n_samples)

    pred_dl = np.argmax(p_dl, axis=1)
    pred_xgb = np.argmax(p_xgb, axis=1)

    correct_dl = (pred_dl == y_true).astype(np.float64) * p_dl[row_idx, y_true]
    correct_xgb = (pred_xgb == y_true).astype(np.float64) * p_xgb[row_idx, y_true]

    y_target = 0.5 * (correct_dl + correct_xgb)
    return np.clip(y_target, 0.0, 1.0)

def extract_probability_matrices(
    df: pd.DataFrame,
    dl_prefix: str = "p_dl_",
    xgb_prefix: str = "p_xgb_",
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Mengekstrak kolom probabilitas DL dan XGBoost dari DataFrame secara terurut
    berdasarkan nama kelas.
    """
    dl_cols = sorted([c for c in df.columns if c.startswith(dl_prefix)])
    xgb_cols = sorted([c for c in df.columns if c.startswith(xgb_prefix)])

    if not dl_cols or not xgb_cols:
        raise ValueError(
            f"Kolom probabilitas tidak ditemukan. Pastikan terdapat kolom berawalan "
            f"'{dl_prefix}' dan '{xgb_prefix}'."
        )

    dl_classes = [c[len(dl_prefix):] for c in dl_cols]
    xgb_classes = [c[len(xgb_prefix):] for c in xgb_cols]

    if dl_classes != xgb_classes:
        raise ValueError(
            f"Urutan/daftar kelas DL {dl_classes} tidak cocok dengan XGBoost {xgb_classes}."
        )

    p_dl = df[dl_cols].to_numpy(dtype=np.float64)
    p_xgb = df[xgb_cols].to_numpy(dtype=np.float64)
    return p_dl, p_xgb, dl_classes

def build_raw_features(p_dl: np.ndarray, p_xgb: np.ndarray) -> np.ndarray:
    """Menyusun matriks fitur mentah X_raw = [x1_margin_dl, x2_margin_xgb, x3_cosine_sim]."""
    x1_margin_dl = compute_top2_margin(p_dl)
    x2_margin_xgb = compute_top2_margin(p_xgb)
    x3_cosine_sim = compute_cosine_similarity(p_dl, p_xgb)
    return np.column_stack([x1_margin_dl, x2_margin_xgb, x3_cosine_sim])

def prepare_fuzzy_datasets(
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    dl_prefix: str = "p_dl_",
    xgb_prefix: str = "p_xgb_",
    label_col: str = "y_true",
    burst_col: str = "burst_group_id",
    frame_col: str = "frame_id",
) -> tuple[FuzzyFeatureBundle, FuzzyFeatureBundle, AntiLeakageMinMaxScaler, list[str]]:
    """
    Pipeline utama persiapan fitur untuk split Val dan Test:
    1. Mengekstrak matriks probabilitas P_dl dan P_xgb.
    2. Menghitung 3 fitur input TSK (margin_dl, margin_xgb, cosine_sim).
    3. Melakukan fit Min-Max Scaler HANYA di Val, lalu transform Val & Test.
    4. Menghitung target reliabilitas Y_i.
    """
    p_dl_val, p_xgb_val, class_names = extract_probability_matrices(val_df, dl_prefix, xgb_prefix)
    p_dl_test, p_xgb_test, test_classes = extract_probability_matrices(test_df, dl_prefix, xgb_prefix)

    if class_names != test_classes:
        raise ValueError("Daftar kelas pada val_df dan test_df berbeda.")

    X_val_raw = build_raw_features(p_dl_val, p_xgb_val)
    X_test_raw = build_raw_features(p_dl_test, p_xgb_test)

    scaler = AntiLeakageMinMaxScaler()
    X_val_scaled = scaler.fit_transform(X_val_raw)
    X_test_scaled = scaler.transform(X_test_raw)

    y_val_true = val_df[label_col].to_numpy(dtype=np.int64)
    Y_val_target = compute_reliability_target(p_dl_val, p_xgb_val, y_val_true)

    if label_col in test_df.columns and not test_df[label_col].isna().any():
        y_test_true = test_df[label_col].to_numpy(dtype=np.int64)
        Y_test_target = compute_reliability_target(p_dl_test, p_xgb_test, y_test_true)
    else:
        y_test_true = None
        Y_test_target = None

    val_burst = val_df[burst_col].to_numpy() if burst_col in val_df.columns else np.arange(len(val_df))
    test_burst = test_df[burst_col].to_numpy() if burst_col in test_df.columns else np.arange(len(test_df))

    val_frame = val_df[frame_col].to_numpy() if frame_col in val_df.columns else np.arange(len(val_df))
    test_frame = test_df[frame_col].to_numpy() if frame_col in test_df.columns else np.arange(len(test_df))

    val_bundle = FuzzyFeatureBundle(
        X_raw=X_val_raw,
        X_scaled=X_val_scaled,
        Y_target=Y_val_target,
        P_dl=p_dl_val,
        P_xgb=p_xgb_val,
        y_true=y_val_true,
        burst_id=val_burst,
        frame_id=val_frame,
    )

    test_bundle = FuzzyFeatureBundle(
        X_raw=X_test_raw,
        X_scaled=X_test_scaled,
        Y_target=Y_test_target,
        P_dl=p_dl_test,
        P_xgb=p_xgb_test,
        y_true=y_test_true,
        burst_id=test_burst,
        frame_id=test_frame,
    )

    return val_bundle, test_bundle, scaler, class_names