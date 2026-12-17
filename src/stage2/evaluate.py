"""Evaluation metrics, slice analysis, and confusion matrix visualizations."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np

TAIL_CLASSES: tuple[str, ...] = ("badger", "hare", "lynx", "wolf")


def compute_confusion_matrix(
    y_true: np.ndarray | Sequence[int],
    y_pred: np.ndarray | Sequence[int],
    num_classes: int,
) -> np.ndarray:
    """Compute an ``(C, C)`` integer confusion matrix (rows=true, cols=pred)."""
    if num_classes <= 0:
        raise ValueError(f"num_classes must be positive, got {num_classes}")
    yt = np.asarray(y_true, dtype=np.int64).ravel()
    yp = np.asarray(y_pred, dtype=np.int64).ravel()
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true {yt.shape} vs y_pred {yp.shape}")
    if yt.size == 0:
        return np.zeros((num_classes, num_classes), dtype=np.int64)
    if (yt < 0).any() or (yt >= num_classes).any():
        raise ValueError(f"y_true contains indices outside [0, {num_classes - 1}]")
    if (yp < 0).any() or (yp >= num_classes).any():
        raise ValueError(f"y_pred contains indices outside [0, {num_classes - 1}]")

    flat_idx = yt * num_classes + yp
    cm = np.bincount(flat_idx, minlength=num_classes * num_classes)
    return cm.reshape((num_classes, num_classes)).astype(np.int64)


def normalize_confusion_matrix(
    cm: np.ndarray,
    mode: str = "true",
) -> np.ndarray:
    """Normalize a confusion matrix safely without producing NaNs.

    Args:
        cm: Integer or float ``(C, C)`` confusion matrix.
        mode: ``"true"`` (row-normalized recall), ``"pred"`` (col-normalized precision),
            or ``"all"`` (normalized by total sample count).
    """
    matrix = np.asarray(cm, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"Confusion matrix must be square 2D, got shape {matrix.shape}")

    if mode == "true":
        denom = matrix.sum(axis=1, keepdims=True)
    elif mode == "pred":
        denom = matrix.sum(axis=0, keepdims=True)
    elif mode == "all":
        denom = np.array([[matrix.sum()]], dtype=np.float64)
    else:
        raise ValueError(f"Invalid normalization mode {mode!r}; expected 'true', 'pred', or 'all'")

    out = np.zeros_like(matrix, dtype=np.float64)
    np.divide(matrix, denom, out=out, where=denom > 0.0)
    return out


def _top_confusions(
    cm: np.ndarray,
    classes: Sequence[str],
    top_k: int = 10,
) -> list[dict[str, Any]]:
    row_totals = cm.sum(axis=1)
    entries: list[dict[str, Any]] = []
    num_classes = len(classes)
    for i in range(num_classes):
        support = int(row_totals[i])
        for j in range(num_classes):
            if i == j:
                continue
            count = int(cm[i, j])
            if count <= 0:
                continue
            entries.append(
                {
                    "true_class": str(classes[i]),
                    "pred_class": str(classes[j]),
                    "count": count,
                    "rate_of_true_class": float(count / support) if support > 0 else 0.0,
                }
            )
    entries.sort(key=lambda item: (-item["count"], -item["rate_of_true_class"], item["true_class"]))
    return entries[:top_k]


def compute_classification_metrics(
    y_true: np.ndarray | Sequence[int],
    y_pred: np.ndarray | Sequence[int],
    classes: Sequence[str],
    probs: np.ndarray | None = None,
    *,
    tail_classes: Sequence[str] = TAIL_CLASSES,
    top_k_confusions: int = 10,
) -> dict[str, Any]:
    """Compute Macro-F1, Balanced Accuracy, Weighted-F1, Tail Macro-F1, and confusion matrices."""
    class_list = [str(c) for c in classes]
    num_classes = len(class_list)
    yt = np.asarray(y_true, dtype=np.int64).ravel()
    yp = np.asarray(y_pred, dtype=np.int64).ravel()

    cm = compute_confusion_matrix(yt, yp, num_classes)
    cm_norm = normalize_confusion_matrix(cm, mode="true")

    tp = np.diag(cm).astype(np.float64)
    row_sum = cm.sum(axis=1).astype(np.float64)
    col_sum = cm.sum(axis=0).astype(np.float64)
    total = int(cm.sum())

    precision = np.zeros(num_classes, dtype=np.float64)
    recall = np.zeros(num_classes, dtype=np.float64)
    f1 = np.zeros(num_classes, dtype=np.float64)

    np.divide(tp, col_sum, out=precision, where=col_sum > 0.0)
    np.divide(tp, row_sum, out=recall, where=row_sum > 0.0)
    denom_f1 = precision + recall
    np.divide(2.0 * precision * recall, denom_f1, out=f1, where=denom_f1 > 0.0)

    present_mask = row_sum > 0.0
    macro_f1 = float(f1[present_mask].mean()) if present_mask.any() else 0.0
    balanced_accuracy = float(recall[present_mask].mean()) if present_mask.any() else 0.0
    weighted_f1 = float((f1 * row_sum).sum() / total) if total > 0 else 0.0
    accuracy = float(tp.sum() / total) if total > 0 else 0.0

    per_class: list[dict[str, Any]] = []
    f1_by_class: dict[str, float] = {}
    for idx, cname in enumerate(class_list):
        f1_by_class[cname] = float(f1[idx])
        per_class.append(
            {
                "class": cname,
                "precision": float(precision[idx]),
                "recall": float(recall[idx]),
                "f1": float(f1[idx]),
                "support": int(row_sum[idx]),
                "predicted_count": int(col_sum[idx]),
            }
        )

    tail_scores = [
        f1_by_class[cname]
        for cname in tail_classes
        if cname in f1_by_class and row_sum[class_list.index(cname)] > 0
    ]
    tail_macro_f1 = float(np.mean(tail_scores)) if tail_scores else 0.0

    nll: float | None = None
    if probs is not None and total > 0:
        p = np.asarray(probs, dtype=np.float64)
        if p.shape != (yt.shape[0], num_classes):
            raise ValueError(f"probs shape {p.shape} != expected {(yt.shape[0], num_classes)}")
        row_probs = np.clip(p[np.arange(total), yt], 1e-12, 1.0)
        nll = float(-np.mean(np.log(row_probs)))

    result: dict[str, Any] = {
        "n_samples": total,
        "macro_f1": macro_f1,
        "balanced_accuracy": balanced_accuracy,
        "weighted_f1": weighted_f1,
        "accuracy": accuracy,
        "tail_macro_f1": tail_macro_f1,
        "per_class": per_class,
        "top_confusions": _top_confusions(cm, class_list, top_k=top_k_confusions),
        "confusion_matrix_counts": cm.tolist(),
        "confusion_matrix_normalized": np.round(cm_norm, 6).tolist(),
    }
    if nll is not None:
        result["nll"] = nll
    return result


def compute_slice_metrics(
    y_true: np.ndarray | Sequence[int],
    y_pred: np.ndarray | Sequence[int],
    classes: Sequence[str],
    is_path_a: np.ndarray | Sequence[bool],
    is_ir_grayscale: np.ndarray | Sequence[bool],
) -> dict[str, dict[str, Any]]:
    """Compute summary metrics broken down by route (Path_A / Path_B) and sensor (RGB / IR)."""
    yt = np.asarray(y_true, dtype=np.int64).ravel()
    yp = np.asarray(y_pred, dtype=np.int64).ravel()
    path_a = np.asarray(is_path_a, dtype=bool).ravel()
    ir_flag = np.asarray(is_ir_grayscale, dtype=bool).ravel()

    slices = {
        "Path_A": path_a,
        "Path_B": ~path_a,
        "RGB": ~ir_flag,
        "IR_grayscale": ir_flag,
    }
    output: dict[str, dict[str, Any]] = {}
    for name, mask in slices.items():
        n = int(mask.sum())
        if n == 0:
            output[name] = {
                "n_samples": 0,
                "macro_f1": 0.0,
                "balanced_accuracy": 0.0,
                "accuracy": 0.0,
                "tail_macro_f1": 0.0,
            }
            continue
        m = compute_classification_metrics(yt[mask], yp[mask], classes)
        output[name] = {
            "n_samples": m["n_samples"],
            "macro_f1": m["macro_f1"],
            "balanced_accuracy": m["balanced_accuracy"],
            "accuracy": m["accuracy"],
            "tail_macro_f1": m["tail_macro_f1"],
        }
    return output


def _draw_cm_axis(
    ax: plt.Axes,
    matrix: np.ndarray,
    classes: Sequence[str],
    *,
    normalized: bool,
    counts: np.ndarray | None = None,
    panel_title: str = "",
    cmap: str = "Blues",
    fontsize: int = 8,
    show_ylabel: bool = True,
) -> Any:
    if normalized:
        display_mat = matrix * 100.0
        im = ax.imshow(display_mat, interpolation="nearest", cmap=cmap, vmin=0.0, vmax=100.0)
        vmax = 100.0
    else:
        display_mat = matrix
        vmax = float(matrix.max()) if matrix.size and matrix.max() > 0 else 1.0
        im = ax.imshow(display_mat, interpolation="nearest", cmap=cmap, vmin=0.0, vmax=vmax)

    n_cls = len(classes)
    ticks = np.arange(n_cls)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(classes, rotation=40, ha="right", fontsize=fontsize + 1)
    if show_ylabel:
        ax.set_yticklabels(classes, fontsize=fontsize + 1)
        ax.set_ylabel("True Class", fontsize=fontsize + 2)
    else:
        ax.set_yticklabels([])
    ax.set_xlabel("Predicted Class", fontsize=fontsize + 2)
    if panel_title:
        ax.set_title(panel_title, fontsize=fontsize + 3, pad=8)

    thresh = vmax * 0.55
    for i in range(n_cls):
        for j in range(n_cls):
            val = display_mat[i, j]
            color = "white" if val > thresh else "#111111"
            if normalized:
                cnt = int(counts[i, j]) if counts is not None else 0
                label = f"{val:.1f}%\n({cnt})" if cnt > 0 or i == j else "0%"
            else:
                label = f"{int(val)}"
            ax.text(
                j,
                i,
                label,
                ha="center",
                va="center",
                color=color,
                fontsize=fontsize,
                fontweight="bold" if i == j else "normal",
            )
    return im


def plot_confusion_matrix(
    cm: np.ndarray,
    classes: Sequence[str],
    title: str,
    *,
    metrics: dict[str, Any] | None = None,
    save_path: str | Path | None = None,
    figsize: tuple[float, float] = (16.0, 6.8),
) -> plt.Figure:
    """Render a dual-panel confusion matrix figure (Counts + Row-Normalized Recall %)."""
    cm_arr = np.asarray(cm, dtype=np.int64)
    cm_norm = normalize_confusion_matrix(cm_arr, mode="true")

    fig, axes = plt.subplots(1, 2, figsize=figsize)
    im0 = _draw_cm_axis(
        axes[0],
        cm_arr,
        classes,
        normalized=False,
        panel_title="Raw Counts",
        cmap="Blues",
        fontsize=8,
        show_ylabel=True,
    )
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    im1 = _draw_cm_axis(
        axes[1],
        cm_norm,
        classes,
        normalized=True,
        counts=cm_arr,
        panel_title="Row-Normalized Recall (%)",
        cmap="YlGnBu",
        fontsize=7.5,
        show_ylabel=True,
    )
    cbar1 = fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
    cbar1.set_label("Recall (%)", fontsize=9)

    suptitle = title
    if metrics is not None:
        suptitle += (
            f"\nMacro-F1: {metrics['macro_f1']:.4f}  |  "
            f"Balanced Acc: {metrics['balanced_accuracy']:.4f}  |  "
            f"Tail Macro-F1: {metrics['tail_macro_f1']:.4f}  |  "
            f"N={metrics['n_samples']:,}"
        )
    fig.suptitle(suptitle, fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")

    return fig


def plot_confusion_matrix_comparison(
    cm_map: dict[str, np.ndarray],
    classes: Sequence[str],
    title: str,
    *,
    metrics_map: dict[str, dict[str, Any]] | None = None,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Render side-by-side row-normalized confusion matrices across multiple models."""
    if not cm_map:
        raise ValueError("cm_map must contain at least one model")

    names = list(cm_map.keys())
    n_models = len(names)
    ncols = min(3, n_models)
    nrows = math.ceil(n_models / ncols)
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(6.0 * ncols, 5.6 * nrows),
        squeeze=False,
    )

    last_im = None
    for idx, name in enumerate(names):
        r, c = divmod(idx, ncols)
        ax = axes[r][c]
        cm_arr = np.asarray(cm_map[name], dtype=np.int64)
        cm_norm = normalize_confusion_matrix(cm_arr, mode="true")
        panel_title = name
        if metrics_map and name in metrics_map:
            m = metrics_map[name]
            panel_title = (
                f"{name}\nMacro-F1={m['macro_f1']:.3f} | Tail-F1={m['tail_macro_f1']:.3f}"
            )
        last_im = _draw_cm_axis(
            ax,
            cm_norm,
            classes,
            normalized=True,
            counts=cm_arr,
            panel_title=panel_title,
            cmap="YlGnBu",
            fontsize=7,
            show_ylabel=(c == 0),
        )

    for idx in range(n_models, nrows * ncols):
        r, c = divmod(idx, ncols)
        axes[r][c].axis("off")

    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02)
    if last_im is not None:
        fig.tight_layout(rect=[0.0, 0.0, 0.94, 0.98])
        cbar_ax = fig.add_axes([0.95, 0.15, 0.015, 0.7])
        cbar = fig.colorbar(last_im, cax=cbar_ax)
        cbar.set_label("Recall (%)", fontsize=10)
    else:
        fig.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")

    return fig


def _write_matrix_csv(
    path: Path,
    matrix: np.ndarray,
    classes: Sequence[str],
    *,
    is_float: bool,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true\\pred", *[str(c) for c in classes]])
        for i, cname in enumerate(classes):
            row_vals = [
                f"{float(matrix[i, j]):.6f}" if is_float else str(int(matrix[i, j]))
                for j in range(len(classes))
            ]
            writer.writerow([str(cname), *row_vals])


def save_evaluation_bundle(
    output_dir: str | Path,
    prefix: str,
    y_true: np.ndarray | Sequence[int],
    y_pred: np.ndarray | Sequence[int],
    classes: Sequence[str],
    *,
    probs: np.ndarray | None = None,
    is_path_a: np.ndarray | Sequence[bool] | None = None,
    is_ir_grayscale: np.ndarray | Sequence[bool] | None = None,
    title: str | None = None,
    close_figure: bool = True,
) -> dict[str, Any]:
    """Compute metrics + slices and persist JSON, CSVs, and confusion matrix PNG."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics = compute_classification_metrics(y_true, y_pred, classes, probs=probs)
    if is_path_a is not None and is_ir_grayscale is not None:
        metrics["slices"] = compute_slice_metrics(
            y_true, y_pred, classes, is_path_a=is_path_a, is_ir_grayscale=is_ir_grayscale
        )

    metrics_path = out_dir / f"{prefix}_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=False), encoding="utf-8")

    per_class_path = out_dir / f"{prefix}_per_class.csv"
    with open(per_class_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["class", "precision", "recall", "f1", "support", "predicted_count"],
        )
        writer.writeheader()
        writer.writerows(metrics["per_class"])

    cm_counts = np.asarray(metrics["confusion_matrix_counts"], dtype=np.int64)
    cm_norm = np.asarray(metrics["confusion_matrix_normalized"], dtype=np.float64)
    _write_matrix_csv(out_dir / f"{prefix}_cm_counts.csv", cm_counts, classes, is_float=False)
    _write_matrix_csv(out_dir / f"{prefix}_cm_normalized.csv", cm_norm, classes, is_float=True)

    fig_path = out_dir / f"{prefix}_confusion_matrix.png"
    fig = plot_confusion_matrix(
        cm_counts,
        classes,
        title=title or f"Confusion Matrix — {prefix}",
        metrics=metrics,
        save_path=fig_path,
    )
    if close_figure:
        plt.close(fig)

    return metrics
