"""Stage 2 model training, evaluation, and augmentation utilities."""

from __future__ import annotations

from src.stage2.evaluate import (
    TAIL_CLASSES,
    compute_classification_metrics,
    compute_confusion_matrix,
    compute_slice_metrics,
    normalize_confusion_matrix,
    plot_confusion_matrix,
    plot_confusion_matrix_comparison,
    save_evaluation_bundle,
)
from src.stage2.losses import (
    LogitAdjustmentLoss,
    apply_logit_adjustment_np,
    compute_class_priors,
    compute_class_sample_weights,
)

__all__ = [
    "LogitAdjustmentLoss",
    "TAIL_CLASSES",
    "apply_logit_adjustment_np",
    "compute_class_priors",
    "compute_class_sample_weights",
    "compute_classification_metrics",
    "compute_confusion_matrix",
    "compute_slice_metrics",
    "normalize_confusion_matrix",
    "plot_confusion_matrix",
    "plot_confusion_matrix_comparison",
    "save_evaluation_bundle",
]

try:
    from src.stage2.augmentation import build_train_augmentation

    __all__.append("build_train_augmentation")
except ImportError:  # pragma: no cover - optional when albumentations is absent locally
    pass
