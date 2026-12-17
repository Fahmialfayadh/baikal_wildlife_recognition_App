"""Non-DL M1 Baseline: Frozen DL embeddings + Stage 1 tabular features -> XGBoost."""

from __future__ import annotations

import logging
import os
import pickle
from pathlib import Path
from typing import Any, Sequence

import numpy as np

try:
    import pandas as pd
except ImportError:  # pragma: no cover - optional in lightweight local test env
    pd = None  # type: ignore[assignment]

try:
    import xgboost as xgb
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
except ImportError:  # pragma: no cover - optional in lightweight local test env
    xgb = None  # type: ignore[assignment]
    PCA = None  # type: ignore[assignment]
    StandardScaler = None  # type: ignore[assignment]

from src.stage2.data import TABULAR_FEATURE_COLUMNS, build_predictions_dataframe
from src.stage2.evaluate import save_evaluation_bundle
from src.stage2.losses import compute_class_sample_weights

LOGGER = logging.getLogger(__name__)


def extract_tabular_matrix(df: Any) -> np.ndarray:
    """Convert the 10 persisted Stage 1 & ROI quality columns into a finite float32 matrix."""
    missing = [col for col in TABULAR_FEATURE_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing tabular feature columns: {missing}")

    cols = [df[col].astype(np.float32).to_numpy() for col in TABULAR_FEATURE_COLUMNS]
    matrix = np.column_stack(cols).astype(np.float32)
    if not np.isfinite(matrix).all():
        raise ValueError("Tabular feature matrix contains non-finite values")
    return matrix


def train_frozen_embedding_xgboost(
    *,
    embeddings: dict[str, np.ndarray],
    index_df: Any,
    output_dir: str | Path,
    classes: Sequence[str],
    pca_components: int = 128,
    sample_weight_power: float = 0.5,
    max_depth: int = 6,
    learning_rate: float = 0.05,
    n_estimators: int = 600,
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
    early_stopping_rounds: int = 30,
    seed: int = 42,
    use_gpu: bool = True,
) -> dict[str, Any]:
    """Train M1 XGBoost on train-fit PCA(frozen embeddings) + Stage 1 tabular features."""
    if xgb is None or PCA is None or StandardScaler is None or pd is None:
        raise ImportError(
            "xgboost, scikit-learn, and pandas are required for train_frozen_embedding_xgboost"
        )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    split_dfs = {
        split: index_df.loc[index_df["split"] == split].reset_index(drop=True)
        for split in ("train", "val", "test")
    }

    for split in ("train", "val", "test"):
        expected_names = split_dfs[split]["image_name"].astype(str).to_numpy()
        emb_names = embeddings[f"{split}_image_name"].astype(str)
        if not np.array_equal(expected_names, emb_names):
            raise ValueError(f"Alignment mismatch between index_df and embeddings for {split}")

    # Fit StandardScaler + PCA strictly on the train split (no val/test leakage).
    train_emb = embeddings["train_emb"].astype(np.float32)
    scaler = StandardScaler()
    train_emb_scaled = scaler.fit_transform(train_emb)

    n_pca = min(int(pca_components), train_emb_scaled.shape[0], train_emb_scaled.shape[1])
    pca = PCA(n_components=n_pca, random_state=int(seed))
    train_pca = pca.fit_transform(train_emb_scaled).astype(np.float32)

    features: dict[str, np.ndarray] = {}
    labels: dict[str, np.ndarray] = {}
    for split in ("train", "val", "test"):
        emb_pca = (
            train_pca
            if split == "train"
            else pca.transform(scaler.transform(embeddings[f"{split}_emb"].astype(np.float32))).astype(
                np.float32
            )
        )
        tab = extract_tabular_matrix(split_dfs[split])
        features[split] = np.hstack([emb_pca, tab]).astype(np.float32)
        labels[split] = split_dfs[split]["class_idx"].astype(np.int64).to_numpy()

    sample_weights = compute_class_sample_weights(
        labels["train"], len(classes), power=float(sample_weight_power)
    )

    xgb_params: dict[str, Any] = {
        "objective": "multi:softprob",
        "num_class": len(classes),
        "eval_metric": "mlogloss",
        "max_depth": int(max_depth),
        "learning_rate": float(learning_rate),
        "n_estimators": int(n_estimators),
        "subsample": float(subsample),
        "colsample_bytree": float(colsample_bytree),
        "tree_method": "hist",
        "early_stopping_rounds": int(early_stopping_rounds),
        "random_state": int(seed),
        "n_jobs": -1,
    }
    if use_gpu:
        xgb_params["device"] = "cuda"

    try:
        clf = xgb.XGBClassifier(**xgb_params)
        clf.fit(
            features["train"],
            labels["train"],
            sample_weight=sample_weights,
            eval_set=[(features["val"], labels["val"])],
            verbose=50,
        )
    except Exception as exc:
        if use_gpu:
            LOGGER.warning("XGBoost CUDA failed (%s); falling back to CPU hist", exc)
            xgb_params.pop("device", None)
            clf = xgb.XGBClassifier(**xgb_params)
            clf.fit(
                features["train"],
                labels["train"],
                sample_weight=sample_weights,
                eval_set=[(features["val"], labels["val"])],
                verbose=50,
            )
        else:
            raise

    # Persist model & PCA pipeline atomically.
    clf.save_model(str(out_dir / "xgb_model.json"))
    tmp_pca = out_dir / "visual_pca.pkl.tmp"
    with open(tmp_pca, "wb") as handle:
        pickle.dump({"scaler": scaler, "pca": pca}, handle)
    os.replace(tmp_pca, out_dir / "visual_pca.pkl")

    # Feature importance summary (visual PCA total vs individual Stage 1 tabular features).
    feature_names = [f"pca_{i}" for i in range(n_pca)] + list(TABULAR_FEATURE_COLUMNS)
    booster = clf.get_booster()
    gain_scores = booster.get_score(importance_type="gain")
    # Map either f0..fN or explicit feature names.
    resolved_gains: list[tuple[str, float]] = []
    for idx, fname in enumerate(feature_names):
        score = float(gain_scores.get(fname, gain_scores.get(f"f{idx}", 0.0)))
        resolved_gains.append((fname, score))

    visual_gain = sum(score for name, score in resolved_gains if name.startswith("pca_"))
    tab_rows = [
        {"feature": name, "gain": score, "group": "stage1_tabular"}
        for name, score in resolved_gains
        if not name.startswith("pca_")
    ]
    tab_rows.append({"feature": f"visual_pca_sum_{n_pca}d", "gain": visual_gain, "group": "visual_pca"})
    importance_df = pd.DataFrame(tab_rows).sort_values("gain", ascending=False).reset_index(drop=True)
    importance_df.to_csv(out_dir / "feature_importance.csv", index=False)

    results: dict[str, Any] = {
        "model_key": "M1_XGBoost",
        "pca_components": n_pca,
        "pca_explained_variance": float(pca.explained_variance_ratio_.sum()),
        "best_iteration": int(getattr(clf, "best_iteration", n_estimators)),
        "feature_importance": importance_df,
        "output_dir": str(out_dir),
    }

    for split_name in ("val", "test"):
        x_split = features[split_name]
        probs = np.asarray(clf.predict_proba(x_split), dtype=np.float64)
        margins = np.asarray(clf.predict(x_split, output_margin=True), dtype=np.float64)
        if margins.shape != probs.shape:
            margins = np.log(np.clip(probs, 1e-12, 1.0))

        pred_df = build_predictions_dataframe(split_dfs[split_name], margins, probs, classes)
        pred_df.to_parquet(out_dir / f"{split_name}_predictions.parquet", index=False)

        metrics = save_evaluation_bundle(
            out_dir,
            prefix=f"M1_XGBoost_{split_name}",
            y_true=labels[split_name],
            y_pred=pred_df["pred_idx"].to_numpy(),
            classes=classes,
            probs=probs,
            is_path_a=pred_df["is_path_a"].to_numpy(),
            is_ir_grayscale=pred_df["is_ir_grayscale"].to_numpy(),
            title=f"M1 (Frozen Embedding + Stage 1 Tabular → XGBoost) — {split_name.upper()} Split",
        )
        results[f"{split_name}_predictions"] = pred_df
        results[f"{split_name}_metrics"] = metrics

    return results
