"""Tek LightGBM öğrenci: K rejimin her biri için [0,1] hedefli native cross_entropy modeli.

Çıktılar satır toplamı 1 olacak şekilde normalize edilir; sıfır/geçersiz toplam reddedilir.
Standart multiclass'a soft vektör verilmez (plan Bölüm 04).
"""

from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import numpy.typing as npt

from dtb.models.settings import LgbmSettings

F64 = npt.NDArray[np.float64]


class InvalidRegimeOutputError(ValueError):
    """Öğrenci çıktısının satır toplamı sıfır veya sonlu değil."""


@dataclass
class StudentLGBM:
    boosters: list[lgb.Booster]
    feature_names: list[str]

    @staticmethod
    def fit(
        x: F64, q: F64, feature_names: list[str], settings: LgbmSettings, seed: int
    ) -> StudentLGBM:
        if q.ndim != 2 or q.shape[0] != x.shape[0]:
            raise ValueError("q (n, K) ve x ile aynı satır sayısında olmalı")
        if not np.isfinite(q).all() or (q < 0).any() or (q > 1).any():
            raise ValueError("q [0,1] aralığında ve sonlu olmalı")
        boosters = []
        for k in range(q.shape[1]):
            ds = lgb.Dataset(x, label=q[:, k], feature_name=feature_names, free_raw_data=False)
            boosters.append(
                lgb.train(
                    settings.params("cross_entropy", seed + k),
                    ds,
                    num_boost_round=settings.num_boost_round,
                )
            )
        return StudentLGBM(boosters, feature_names)

    def predict(self, x: F64) -> F64:
        raw = np.column_stack([b.predict(x) for b in self.boosters]).astype(np.float64)
        total = raw.sum(axis=1, keepdims=True)
        if not np.isfinite(raw).all() or (total <= 0).any():
            raise InvalidRegimeOutputError("öğrenci çıktısı geçersiz (sıfır toplam veya NaN)")
        out: F64 = raw / total
        return out
