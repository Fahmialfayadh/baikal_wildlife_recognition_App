from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from src.kk.tsk_base import FirstOrderTSKModel

@dataclass
class BaggedTSKEstimator:
    """Satu anggota estimator dalam ensemble Bagging TSK."""

    model: FirstOrderTSKModel
    active_rule_indices: np.ndarray

class TSKBaggingEnsemble:
    """
    TSK + Bagging Rule Aggregation (Wang et al., 2025):
    - Melakukan bootstrap sampling pada data Val.
    - Melakukan perturbasi MF (jitter) & sub-sampling subset aturan aktif pada tiap estimator.
    - Mengagregasi keluaran seluruh estimator bootstrap secara merata.
    """

    def __init__(
        self,
        n_estimators: int = 25,
        sample_ratio: float = 0.80,
        sub_rule_ratio: float = 0.85,
        mf_jitter_std: float = 0.03,
        n_mfs: int = 3,
        lambda_reg: float = 1e-2,
        sigma_init: float = 0.20,
        random_state: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.sample_ratio = sample_ratio
        self.sub_rule_ratio = sub_rule_ratio
        self.mf_jitter_std = mf_jitter_std
        self.n_mfs = n_mfs
        self.lambda_reg = lambda_reg
        self.sigma_init = sigma_init
        self.random_state = random_state

        self.estimators_: list[BaggedTSKEstimator] = []

    def fit(self, X_val: np.ndarray, Y_val: np.ndarray) -> TSKBaggingEnsemble:
        X_val = np.asarray(X_val, dtype=np.float64)
        Y_val = np.asarray(Y_val, dtype=np.float64).ravel()

        n_samples, n_features = X_val.shape
        total_rules = self.n_mfs ** n_features
        n_boot_samples = max(10, int(round(self.sample_ratio * n_samples)))
        n_sub_rules = max(3, int(round(self.sub_rule_ratio * total_rules)))

        rng = np.random.default_rng(self.random_state)
        self.estimators_ = []

        for _ in range(self.n_estimators):
            # 1. Bootstrap indeks sampel dengan pengembalian
            boot_idx = rng.choice(n_samples, size=n_boot_samples, replace=True)
            X_boot = X_val[boot_idx]
            Y_boot = Y_val[boot_idx]

            # 2. Pilih acak subset aturan aktif S_k
            active_rules = np.sort(rng.choice(total_rules, size=n_sub_rules, replace=False))

            # 3. Latih TSK pada sampel bootstrap + jitter MF + subset aturan
            base_tsk = FirstOrderTSKModel(
                n_mfs=self.n_mfs,
                lambda_reg=self.lambda_reg,
                sigma_init=self.sigma_init,
            )
            base_tsk.fit(
                X_boot,
                Y_boot,
                active_rule_indices=active_rules,
                rng=rng,
                jitter_std=self.mf_jitter_std,
            )
            self.estimators_.append(BaggedTSKEstimator(model=base_tsk, active_rule_indices=active_rules))

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.estimators_:
            raise RuntimeError("TSKBaggingEnsemble belum dilatih. Panggil fit() terlebih dahulu.")

        X = np.asarray(X, dtype=np.float64)
        preds = np.zeros((len(self.estimators_), X.shape[0]), dtype=np.float64)

        for idx, est in enumerate(self.estimators_):
            preds[idx] = est.model.predict(X, active_rule_indices=est.active_rule_indices)

        y_bagged = np.mean(preds, axis=0)
        return np.clip(y_bagged, 0.0, 1.0)