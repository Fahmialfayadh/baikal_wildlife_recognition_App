from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Optional
import numpy as np

EPS = 1e-8
LINGUISTIC_LABELS = ("Low", "Medium", "High")
FEATURE_NAMES = ("margin_dl", "margin_xgb", "cosine_sim")

@dataclass
class TSKRuleDescriptor:
    """Deskripsi human-readable untuk setiap aturan fuzzy ke-r."""

    rule_id: int
    mf_indices: tuple[int, ...]
    premise_text: str

class FirstOrderTSKModel:
    """
    First-Order Takagi-Sugeno-Kang (TSK) Fuzzy System (Summation Baseline).
    - 3 fitur input, masing-masing 3 Gaussian MF (Low, Medium, High) -> 3^3 = 27 aturan.
    - Estimasi parameter konsekuen linear via Ridge Least Squares.
    """

    def __init__(
        self,
        n_mfs: int = 3,
        lambda_reg: float = 1e-2,
        sigma_init: float = 0.20,
        mf_init_mode: str = "fixed",  # "fixed" atau "quantile"
        eps: float = EPS,
    ) -> None:
        self.n_mfs = n_mfs
        self.lambda_reg = lambda_reg
        self.sigma_init = sigma_init
        self.mf_init_mode = mf_init_mode
        self.eps = eps

        self.centers_: Optional[np.ndarray] = None      # Shape: (n_features, n_mfs)
        self.sigmas_: Optional[np.ndarray] = None       # Shape: (n_features, n_mfs)
        self.rule_combos_: list[tuple[int, ...]] = []
        self.rules_info_: list[TSKRuleDescriptor] = []
        self.consequents_: Optional[np.ndarray] = None  # Shape: (n_rules, n_features + 1)

    def fit_mf(self, X: np.ndarray, rng: Optional[np.random.Generator] = None, jitter_std: float = 0.0) -> None:
        """Menentukan pusat (c_{j,m}) dan lebar (sigma_{j,m}) fungsi keanggotaan Gaussian."""
        X = np.asarray(X, dtype=np.float64)
        n_features = X.shape[1]

        centers = np.zeros((n_features, self.n_mfs), dtype=np.float64)
        sigmas = np.full((n_features, self.n_mfs), self.sigma_init, dtype=np.float64)

        if self.mf_init_mode == "quantile":
            quantiles = np.linspace(0.15, 0.85, self.n_mfs)
            for j in range(n_features):
                centers[j] = np.quantile(X[:, j], quantiles)
        else:
            default_centers = np.linspace(0.15, 0.85, self.n_mfs)
            for j in range(n_features):
                centers[j] = default_centers

        if rng is not None and jitter_std > 0.0:
            centers = np.clip(centers + rng.normal(0.0, jitter_std, size=centers.shape), 0.0, 1.0)
            sigmas = np.clip(sigmas + rng.normal(0.0, jitter_std * 0.5, size=sigmas.shape), 0.08, 0.45)

        self.centers_ = centers
        self.sigmas_ = sigmas

        # Generate kombinasi penuh aturan (mis. 3^3 = 27 aturan)
        self.rule_combos_ = list(product(range(self.n_mfs), repeat=n_features))
        self.rules_info_ = []
        for idx, combo in enumerate(self.rule_combos_):
            parts = []
            for j, m_idx in enumerate(combo):
                fname = FEATURE_NAMES[j] if j < len(FEATURE_NAMES) else f"x{j+1}"
                lname = LINGUISTIC_LABELS[m_idx] if m_idx < len(LINGUISTIC_LABELS) else f"MF{m_idx}"
                parts.append(f"{fname} IS {lname}")
            premise = "IF " + " AND ".join(parts)
            self.rules_info_.append(TSKRuleDescriptor(rule_id=idx, mf_indices=combo, premise_text=premise))

    def compute_normalized_firing_strengths(
        self,
        X: np.ndarray,
        active_rule_indices: Optional[list[int] | np.ndarray] = None,
    ) -> np.ndarray:
        """
        Menghitung matriks normalized firing strength F_bar dengan shape (N, R_active).
        """
        if self.centers_ is None or self.sigmas_ is None:
            raise RuntimeError("MF belum di-fit. Panggil fit_mf() atau fit() terlebih dahulu.")

        X = np.asarray(X, dtype=np.float64)
        n_samples, n_features = X.shape

        # Hitung derajat keanggotaan Gaussian: shape (N, n_features, n_mfs)
        mu = np.zeros((n_samples, n_features, self.n_mfs), dtype=np.float64)
        for j in range(n_features):
            diff = X[:, j : j + 1] - self.centers_[j : j + 1, :]
            mu[:, j, :] = np.exp(-0.5 * (diff / (self.sigmas_[j : j + 1, :] + self.eps)) ** 2)

        combos = (
            self.rule_combos_
            if active_rule_indices is None
            else [self.rule_combos_[r] for r in active_rule_indices]
        )

        firing = np.ones((n_samples, len(combos)), dtype=np.float64)
        for r_idx, combo in enumerate(combos):
            for j, m_idx in enumerate(combo):
                firing[:, r_idx] *= mu[:, j, m_idx]

        row_sums = np.sum(firing, axis=1, keepdims=True) + self.eps
        return firing / row_sums

    @staticmethod
    def build_augmented_inputs(X: np.ndarray) -> np.ndarray:
        """Membentuk Z = [1, x_1, x_2, x_3] dengan shape (N, n_features + 1)."""
        X = np.asarray(X, dtype=np.float64)
        ones = np.ones((X.shape[0], 1), dtype=np.float64)
        return np.hstack([ones, X])

    def build_design_matrix(
        self,
        X: np.ndarray,
        active_rule_indices: Optional[list[int] | np.ndarray] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Membentuk matriks desain Phi dengan shape (N, R_active * (n_features + 1))
        dan mengembalikan (Phi, F_bar).
        """
        F_bar = self.compute_normalized_firing_strengths(X, active_rule_indices=active_rule_indices)
        Z = self.build_augmented_inputs(X)
        # Outer product per sampel antara F_bar (N, R) dan Z (N, D+1) -> (N, R, D+1) -> (N, R*(D+1))
        Phi = (F_bar[:, :, None] * Z[:, None, :]).reshape(X.shape[0], -1)
        return Phi, F_bar

    def fit(
        self,
        X_val: np.ndarray,
        Y_val: np.ndarray,
        sample_weights: Optional[np.ndarray] = None,
        active_rule_indices: Optional[list[int] | np.ndarray] = None,
        rng: Optional[np.random.Generator] = None,
        jitter_std: float = 0.0,
    ) -> FirstOrderTSKModel:
        """Melatih parameter konsekuen linear B menggunakan Weighted Ridge Regression."""
        X_val = np.asarray(X_val, dtype=np.float64)
        Y_val = np.asarray(Y_val, dtype=np.float64).ravel()

        self.fit_mf(X_val, rng=rng, jitter_std=jitter_std)
        Phi, _ = self.build_design_matrix(X_val, active_rule_indices=active_rule_indices)

        n_params = Phi.shape[1]
        reg_matrix = self.lambda_reg * np.eye(n_params, dtype=np.float64)

        if sample_weights is not None:
            w = np.asarray(sample_weights, dtype=np.float64).ravel()
            w = w / (np.mean(w) + self.eps)
            Phi_w = Phi * w[:, None]
            A = Phi_w.T @ Phi + reg_matrix
            b = Phi_w.T @ Y_val
        else:
            A = Phi.T @ Phi + reg_matrix
            b = Phi.T @ Y_val

        B_flat = np.linalg.solve(A, b)
        n_active_rules = len(self.rule_combos_) if active_rule_indices is None else len(active_rule_indices)
        self.consequents_ = B_flat.reshape(n_active_rules, X_val.shape[1] + 1)
        return self

    def predict_rule_outputs(self, X: np.ndarray) -> np.ndarray:
        """
        Menghasilkan prediksi lokal y_r(x_i) untuk setiap aturan r secara terpisah.
        Return shape: (N, R_active).
        """
        if self.consequents_ is None:
            raise RuntimeError("Model belum dilatih. Panggil fit() terlebih dahulu.")
        Z = self.build_augmented_inputs(X)
        return Z @ self.consequents_.T

    def predict(
        self,
        X: np.ndarray,
        active_rule_indices: Optional[list[int] | np.ndarray] = None,
    ) -> np.ndarray:
        """Inferensi TSK Standar (Summation / Weighted Average firing strength)."""
        if self.consequents_ is None:
            raise RuntimeError("Model belum dilatih. Panggil fit() terlebih dahulu.")
        Phi, _ = self.build_design_matrix(X, active_rule_indices=active_rule_indices)
        B_flat = self.consequents_.reshape(-1)
        y_pred = Phi @ B_flat
        return np.clip(y_pred, 0.0, 1.0)