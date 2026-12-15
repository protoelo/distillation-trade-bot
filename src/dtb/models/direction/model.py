"""Long/short yön modelleri: triple-barrier net sonucunun pozitif olma skorunu tahmin eder.

Girdi: yalnız geçmiş özellikler ve OOF öğrenci rejim tahminleri. Öğretmen olasılığı asla girdi
değildir. Skor kalibre olasılık değildir; kalibrasyon meta katmanında ayrı veriyle yapılır.
"""

from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import numpy.typing as npt

from dtb.models.settings import LgbmSettings

F64 = npt.NDArray[np.float64]


@dataclass
class DirectionModel:
    booster: lgb.Booster
    feature_names: list[str]

    @staticmethod
    def fit(
        x: F64, y: npt.NDArray[np.int_], feature_names: list[str], settings: LgbmSettings, seed: int
    ) -> DirectionModel:
        if y.shape[0] != x.shape[0]:
            raise ValueError("x ve y satır sayısı farklı")
        if not np.isin(y, (0, 1)).all():
            raise ValueError("y yalnız 0/1 olabilir")
        if len(np.unique(y)) < 2:
            raise ValueError("y tek sınıf içeriyor")
        if any(n.startswith("teacher") for n in feature_names):
            raise ValueError("öğretmen çıktısı yön modeline girdi olamaz")
        ds = lgb.Dataset(x, label=y, feature_name=feature_names, free_raw_data=False)
        booster = lgb.train(
            settings.params("binary", seed), ds, num_boost_round=settings.num_boost_round
        )
        return DirectionModel(booster, feature_names)

    def score(self, x: F64) -> F64:
        out: F64 = np.asarray(self.booster.predict(x), dtype=np.float64)
        return out
