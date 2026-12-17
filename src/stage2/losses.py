"""Long-tail losses, class priors, and sample weighting for Stage 2."""

from __future__ import annotations

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - optional in lightweight local test env
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]


def compute_class_priors(
    labels: np.ndarray,
    num_classes: int,
    eps: float = 1e-12,
) -> np.ndarray:
    """Compute normalized empirical class priors ``pi_c`` from training labels."""
    if num_classes <= 0:
        raise ValueError(f"num_classes must be positive, got {num_classes}")
    arr = np.asarray(labels, dtype=np.int64).ravel()
    if arr.size == 0:
        raise ValueError("labels must not be empty")
    if (arr < 0).any() or (arr >= num_classes).any():
        raise ValueError(f"labels must be in [0, {num_classes - 1}]")

    counts = np.bincount(arr, minlength=num_classes).astype(np.float64)
    priors = np.maximum(counts, eps)
    priors /= priors.sum()
    return priors.astype(np.float64)


def compute_class_sample_weights(
    labels: np.ndarray,
    num_classes: int,
    power: float = 0.5,
) -> np.ndarray:
    """Compute per-sample inverse-frequency weights ``propto (1 / n_c)^power``.

    Normalized so ``weights.mean() == 1.0``.
    """
    if power < 0.0:
        raise ValueError(f"power must be non-negative, got {power}")
    arr = np.asarray(labels, dtype=np.int64).ravel()
    if arr.size == 0:
        raise ValueError("labels must not be empty")
    if (arr < 0).any() or (arr >= num_classes).any():
        raise ValueError(f"labels must be in [0, {num_classes - 1}]")

    counts = np.bincount(arr, minlength=num_classes).astype(np.float64)
    safe_counts = np.maximum(counts, 1.0)
    class_weights = np.where(counts > 0, (1.0 / safe_counts) ** power, 0.0)
    sample_weights = class_weights[arr]
    mean_weight = float(sample_weights.mean())
    if mean_weight > 0.0:
        sample_weights = sample_weights / mean_weight
    return sample_weights.astype(np.float32)


def apply_logit_adjustment_np(
    logits: np.ndarray,
    priors: np.ndarray,
    tau: float,
    eps: float = 1e-12,
) -> np.ndarray:
    """Apply Logit Adjustment offset ``z + tau * log(pi + eps)`` in NumPy."""
    z = np.asarray(logits, dtype=np.float64)
    pi = np.asarray(priors, dtype=np.float64)
    if z.ndim != 2 or z.shape[1] != pi.shape[0]:
        raise ValueError(f"Shape mismatch: logits {z.shape} vs priors {pi.shape}")
    adjustment = float(tau) * np.log(np.maximum(pi, eps))
    return z + adjustment[None, :]


if nn is not None:

    class LogitAdjustmentLoss(nn.Module):
        """Logit Adjustment Cross-Entropy Loss (Menon et al., ICLR 2021).

        Computes ``CrossEntropy(z + tau * log(pi + eps), y)`` using training priors.
        """

        def __init__(
            self,
            priors: np.ndarray | list[float],
            tau: float = 0.75,
            label_smoothing: float = 0.0,
            eps: float = 1e-12,
        ) -> None:
            super().__init__()
            pi = np.asarray(priors, dtype=np.float32)
            if pi.ndim != 1 or pi.size == 0:
                raise ValueError(f"priors must be a 1D non-empty array, got shape {pi.shape}")
            adjustment = float(tau) * np.log(np.maximum(pi, eps))
            self.register_buffer("logit_adjustment", torch.from_numpy(adjustment))
            self.tau = float(tau)
            self.label_smoothing = float(label_smoothing)

        def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            adjusted = logits + self.logit_adjustment.to(dtype=logits.dtype)
            return F.cross_entropy(
                adjusted,
                targets,
                label_smoothing=self.label_smoothing,
            )

else:

    class LogitAdjustmentLoss:  # pragma: no cover - fallback when torch is absent
        """Placeholder raising ImportError if instantiated without PyTorch."""

        def __init__(self, *args: object, **kwargs: object) -> None:
            raise ImportError("PyTorch is required to instantiate LogitAdjustmentLoss.")
