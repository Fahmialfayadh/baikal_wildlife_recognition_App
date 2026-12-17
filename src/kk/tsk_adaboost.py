from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import numpy as np
import pandas as pd
from src.kk.tsk_base import EPS, FirstOrderTSKModel

@dataclass
class BoostedRuleEntry:
    """Aturan TSK terpilih beserta bobot suara (voting strength) hasil AdaBoost.R2."""

    iteration: int
    rule_id: int
    premise_text: str
    weighted_error: float
    beta: float
    voting_strength: float  # alpha_t = ln(1 / beta_t)

class TSKAdaBoostEnsemble:
    """
    TSK + AdaBoost.R2 Rule Aggregation (Wang et al., 2025):
    - Memperlakukan setiap aturan TSK r = 1..R sebagai weak learner.
    - Menghitung error aturan berbobot distribusi sampel D_t dan firing strength.
    - Menentukan voting strength alpha_t = ln(1 / beta_t) serta ranking star rules.
    """

    def __init__(
        self,
        n_mfs: int = 3,
        lambda_reg: float = 1e-2,
        sigma_init: float = 0.20,
        max_iter: Optional[int] = None,
        weight_by_firing: bool = True,
        eps: float = EPS,
    ) -> None:
        self.n_mfs = n_mfs
        self.lambda_reg = lambda_reg
        self.sigma_init = sigma_init
        self.max_iter = max_iter
        self.weight_by_firing = weight_by_firing
        self.eps = eps

        self.base_tsk_: Optional[FirstOrderTSKModel] = None
        self.selected_rules_: list[BoostedRuleEntry] = []

    def fit(self, X_val: np.ndarray, Y_val: np.ndarray) -> TSKAdaBoostEnsemble:
        X_val = np.asarray(X_val, dtype=np.float64)
        Y_val = np.asarray(Y_val, dtype=np.float64).ravel()
        n_samples = X_val.shape[0]

        # 1. Latih 27 aturan TSK dasar pada (X_val, Y_val)
        self.base_tsk_ = FirstOrderTSKModel(
            n_mfs=self.n_mfs,
            lambda_reg=self.lambda_reg,
            sigma_init=self.sigma_init,
            eps=self.eps,
        )
        self.base_tsk_.fit(X_val, Y_val)

        # Prediksi lokal tiap aturan y_r(x_i) dan firing strength f_bar_r(x_i)
        rule_preds_val = np.clip(self.base_tsk_.predict_rule_outputs(X_val), 0.0, 1.0)  # (N, R)
        F_bar_val = self.base_tsk_.compute_normalized_firing_strengths(X_val)            # (N, R)

        n_rules = rule_preds_val.shape[1]
        n_steps = n_rules if self.max_iter is None else min(self.max_iter, n_rules)

        # 2. Inisialisasi bobot sampel seragam D_1
        D = np.full(n_samples, 1.0 / n_samples, dtype=np.float64)
        available_rules = set(range(n_rules))
        self.selected_rules_ = []

        for t in range(n_steps):
            if not available_rules:
                break

            best_rule = -1
            best_loss = np.inf
            best_rel_errors: Optional[np.ndarray] = None

            # 3. Evaluasi tiap kandidat aturan sebagai weak learner
            for r in available_rules:
                abs_err = np.abs(Y_val - rule_preds_val[:, r])
                max_err = np.max(abs_err) + self.eps
                rel_err = abs_err / max_err  # Linear loss AdaBoost.R2 dalam [0, 1]

                if self.weight_by_firing:
                    # Relevansi sampel terhadap wilayah aktivasi aturan r
                    sample_relevance = D * (F_bar_val[:, r] + 0.1)
                    sample_relevance /= np.sum(sample_relevance) + self.eps
                    loss_r = float(np.sum(sample_relevance * rel_err))
                else:
                    loss_r = float(np.sum(D * rel_err))

                if loss_r < best_loss:
                    best_loss = loss_r
                    best_rule = r
                    best_rel_errors = rel_err

            # Hentikan jika aturan terbaik tidak lebih baik dari batas error 0.5
            if best_rule == -1 or best_loss >= 0.5 or best_rel_errors is None:
                break

            # 4. Hitung beta_t dan voting strength alpha_t = ln(1 / beta_t)
            eps_t = max(best_loss, 1e-6)
            beta_t = eps_t / (1.0 - eps_t + self.eps)
            alpha_t = float(np.log(1.0 / (beta_t + self.eps)))

            # 5. Update distribusi bobot sampel D_{t+1}
            D = D * np.power(beta_t, 1.0 - best_rel_errors)
            D_sum = np.sum(D)
            if D_sum <= self.eps:
                D = np.full(n_samples, 1.0 / n_samples, dtype=np.float64)
            else:
                D = D / D_sum

            premise = self.base_tsk_.rules_info_[best_rule].premise_text
            self.selected_rules_.append(
                BoostedRuleEntry(
                    iteration=t + 1,
                    rule_id=best_rule,
                    premise_text=premise,
                    weighted_error=eps_t,
                    beta=beta_t,
                    voting_strength=alpha_t,
                )
            )
            available_rules.remove(best_rule)

        # Fallback jika seluruh aturan terfilter (sangat jarang)
        if not self.selected_rules_:
            for r in range(n_rules):
                premise = self.base_tsk_.rules_info_[r].premise_text
                self.selected_rules_.append(
                    BoostedRuleEntry(
                        iteration=r + 1,
                        rule_id=r,
                        premise_text=premise,
                        weighted_error=0.5,
                        beta=1.0,
                        voting_strength=1.0,
                    )
                )

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Inferensi menggunakan aturan terpilih berbobot (alpha_t * firing_strength)."""
        if self.base_tsk_ is None or not self.selected_rules_:
            raise RuntimeError("TSKAdaBoostEnsemble belum dilatih. Panggil fit() terlebih dahulu.")

        X = np.asarray(X, dtype=np.float64)
        rule_outputs = np.clip(self.base_tsk_.predict_rule_outputs(X), 0.0, 1.0)  # (N, R)
        F_bar = self.base_tsk_.compute_normalized_firing_strengths(X)              # (N, R)

        selected_ids = [entry.rule_id for entry in self.selected_rules_]
        alphas = np.array([entry.voting_strength for entry in self.selected_rules_], dtype=np.float64)

        # Bobot kombinasi per sampel & aturan terpilih: w_{i, t} = alpha_t * f_bar_{r*}(x_i)
        F_sel = F_bar[:, selected_ids]               # (N, K_sel)
        Y_sel = rule_outputs[:, selected_ids]        # (N, K_sel)
        weights = F_sel * alphas[None, :]            # (N, K_sel)

        numerator = np.sum(weights * Y_sel, axis=1)
        denominator = np.sum(weights, axis=1) + self.eps
        y_boosted = numerator / denominator
        return np.clip(y_boosted, 0.0, 1.0)

    def get_star_rules_dataframe(self) -> pd.DataFrame:
        """Mengembalikan tabel peringkat aturan (star rules) berdasarkan voting strength."""
        if not self.selected_rules_:
            return pd.DataFrame(
                columns=["rank", "iteration", "rule_id", "premise_text", "weighted_error", "beta", "voting_strength"]
            )

        rows = [
            {
                "iteration": e.iteration,
                "rule_id": e.rule_id,
                "premise_text": e.premise_text,
                "weighted_error": e.weighted_error,
                "beta": e.beta,
                "voting_strength": e.voting_strength,
            }
            for e in self.selected_rules_
        ]
        df = pd.DataFrame(rows).sort_values(by="voting_strength", ascending=False).reset_index(drop=True)
        df.insert(0, "rank", np.arange(1, len(df) + 1))
        return df