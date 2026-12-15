"""Olasılık kalibrasyonu: Platt (referans) ve isotonic. Fit verisi model fit verisinden AYRIDIR
(CLAUDE.md kural 4); bu modül yalnız kendisine verilen kalibrasyon dilimini görür.

Platt: p = σ(a·logit(s) + b), lojistik regresyon (C büyük → düzenlileştirme yok denecek kadar az).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

F64 = npt.NDArray[np.float64]
_EPS = 1e-6


def _logit(s: F64) -> F64:
    c = np.clip(s, _EPS, 1 - _EPS)
    out: F64 = np.log(c / (1 - c))
    return out


def _check(s: F64, y: npt.NDArray[np.int_] | None = None) -> None:
    if not np.isfinite(s).all() or (s < 0).any() or (s > 1).any():
        raise ValueError("skorlar [0,1] aralığında ve sonlu olmalı")
    if y is not None:
        if y.shape != s.shape:
            raise ValueError("skor ve etiket boyutu farklı")
        if not np.isin(y, (0, 1)).all() or len(np.unique(y)) < 2:
            raise ValueError("etiketler 0/1 ve iki sınıflı olmalı")


@dataclass
class Calibrator:
    method: Literal["platt", "isotonic"]
    model: LogisticRegression | IsotonicRegression

    @staticmethod
    def fit(
        scores: F64, y: npt.NDArray[np.int_], method: Literal["platt", "isotonic"]
    ) -> Calibrator:
        _check(scores, y)
        if method == "platt":
            lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
            lr.fit(_logit(scores).reshape(-1, 1), y)
            return Calibrator(method, lr)
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        iso.fit(scores, y)
        return Calibrator(method, iso)

    def predict(self, scores: F64) -> F64:
        _check(scores)
        if isinstance(self.model, LogisticRegression):
            out: F64 = self.model.predict_proba(_logit(scores).reshape(-1, 1))[:, 1]
        else:
            out = np.asarray(self.model.predict(scores), dtype=np.float64)
        return out


def brier(p: F64, y: npt.NDArray[np.int_]) -> float:
    return float(np.mean((p - y) ** 2))


def log_loss(p: F64, y: npt.NDArray[np.int_]) -> float:
    c = np.clip(p, _EPS, 1 - _EPS)
    return float(-np.mean(y * np.log(c) + (1 - y) * np.log(1 - c)))


def calibration_curve(
    p: F64, y: npt.NDArray[np.int_], n_bins: int
) -> list[tuple[float, float, int]]:
    """(ortalama tahmin, gözlenen oran, örnek sayısı), eşit genişlikli kutular; boş kutu atlanır."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    out = []
    for b in range(n_bins):
        m = idx == b
        if m.any():
            out.append((float(p[m].mean()), float(y[m].mean()), int(m.sum())))
    return out
