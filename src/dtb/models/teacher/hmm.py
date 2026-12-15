"""HMM öğretmen — YALNIZCA offline eğitim hedefi üretir (CLAUDE.md kural 2).

Bu modül features/, execution/, risk/, sizing/, deployment/ veya model paketine girmez.

- Scaler ve HMM yalnız verilen eğitim gözlemlerine fit edilir.
- Sınırlı ufuklu hedef: q(t) = P(z_t | x_1:t+h)
    log q(t) ∝ log α_t + log β_t^(h),   β^(h): t+1..t+h gözlemleriyle geriye özyineleme.
  t + h veri sonunu aşarsa hedef geçersizdir (valid = False) ve eğitimden çıkarılır.
- Durumlar `order_states_by` gözleminin (ölçeksiz) ortalamasına göre artan sıralanır;
  rejim numarası yine de fold'lar arasında sabit anlam taşımaz.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from hmmlearn.hmm import GaussianHMM
from scipy.special import logsumexp
from sklearn.preprocessing import StandardScaler

from dtb.models.settings import TeacherSettings

F64 = npt.NDArray[np.float64]
_LOG_2PI = math.log(2 * math.pi)


def _check(x: F64, name: str) -> None:
    if x.ndim != 2 or x.shape[0] == 0:
        raise ValueError(f"{name}: (n, d) boyutlu boş olmayan dizi gerekli")
    if not np.isfinite(x).all():
        raise ValueError(f"{name}: NaN/Inf içeriyor")


@dataclass
class TeacherHMM:
    settings: TeacherSettings
    scaler: StandardScaler
    model: GaussianHMM
    order: npt.NDArray[np.int64]  # sıralı durum k → ham durum order[k]

    @staticmethod
    def fit(
        x_train: F64, settings: TeacherSettings, seed: int, lengths: list[int] | None = None
    ) -> TeacherHMM:
        """lengths: art arda verilen bağımsız dizilerin (ör. sembol başına) uzunlukları."""
        _check(x_train, "x_train")
        if lengths is not None and sum(lengths) != x_train.shape[0]:
            raise ValueError("lengths toplamı satır sayısına eşit olmalı")
        if settings.order_states_by not in settings.observations:
            raise ValueError("order_states_by gözlemlerden biri olmalı")
        scaler = StandardScaler().fit(x_train)
        xs = scaler.transform(x_train)
        model = GaussianHMM(
            n_components=settings.n_states,
            covariance_type=settings.covariance_type,
            n_iter=settings.n_iter,
            tol=settings.tol,
            random_state=seed,
        )
        model.fit(xs, lengths)
        col = settings.observations.index(settings.order_states_by)
        order = np.argsort(model.means_[:, col], kind="stable").astype(np.int64)
        return TeacherHMM(settings, scaler, model, order)

    def _log_emissions(self, xs: F64) -> F64:
        means = self.model.means_  # (K, d)
        var = np.stack([np.diag(c) for c in self.model.covars_])  # (K, d)
        diff = xs[:, None, :] - means[None, :, :]
        out: F64 = -0.5 * (
            np.sum(diff * diff / var[None], axis=2)
            + np.sum(np.log(var), axis=1)[None, :]
            + xs.shape[1] * _LOG_2PI
        )
        return out

    def filtered_posteriors(self, x: F64) -> F64:
        """P(z_t | x_1..x_t): yalnız geçmişe bakan (nedensel) rejim olasılıkları (kol C)."""
        return self.bounded_posteriors(x, horizon=0)[0]

    def bounded_posteriors(
        self, x: F64, horizon: int | None = None
    ) -> tuple[F64, npt.NDArray[np.bool_]]:
        """(q, valid): q[t] = P(z_t | x_1..x_{t+h}), sıralı durum düzeninde."""
        _check(x, "x")
        h = self.settings.horizon_hours if horizon is None else horizon
        xs = self.scaler.transform(x)
        log_b = self._log_emissions(xs)
        with np.errstate(divide="ignore"):  # sıfır olasılık → −inf, logsumexp doğru işler
            log_a = np.log(self.model.transmat_)
            log_pi = np.log(self.model.startprob_)
        n, k = log_b.shape
        alpha = np.empty((n, k))
        alpha[0] = log_pi + log_b[0]
        for t in range(1, n):
            alpha[t] = logsumexp(alpha[t - 1][:, None] + log_a, axis=0) + log_b[t]
        beta = np.zeros((n, k))
        valid = np.arange(n) + h <= n - 1
        # j = h..1: β_t ← logsumexp_k'(A[k,k'] + b_{t+j}(k') + β_t(k')), tüm t için vektörel.
        for j in range(h, 0, -1):
            idx = np.minimum(np.arange(n) + j, n - 1)
            beta = logsumexp(log_a[None, :, :] + (log_b[idx] + beta)[:, None, :], axis=2)
        log_q = alpha + beta
        log_q -= logsumexp(log_q, axis=1, keepdims=True)
        q = np.exp(log_q)[:, self.order]
        return q, valid
