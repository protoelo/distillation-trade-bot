"""Purged walk-forward fold'lar ve holdout koruması (plan Bölüm 07).

- Zaman sınırları iki sembol için ortaktır.
- Holdout (holdout_start ve sonrası) hiçbir fold'a girmez; bir olayın etiket ufku holdout'a
  taşıyorsa o olay da araştırma verisinden çıkarılır.
- Purge (sonuçtan bağımsız): bir olay, sınırdan önce kullanılabilmesi için
  decision_time + max(azami etiket süresi, öğretmen ufku h) < sınır koşulunu sağlamalıdır.
  Azami etiket süresi (label_span) çağıran tarafından verilir ve gerçek etiket bitişlerinin üst
  sınırıdır; gerçek label_end_time ayrıca güvenlik kontrolü olarak da sınırdan önce olmalıdır.
  Gerçek etiket bitişine göre purge, sınırdan önce erken kapanan işlemleri tutup zaman aşımına
  gidenleri attığı için seçim yanlılığı yaratır; bu yüzden karar yalnız karar zamanına bağlıdır.
  Aynı kural dış bölme, iç bölme, iç OOF birleştirme, meta/kalibrasyon ve holdout için ortaktır.
- Embargo: eğitim testten SONRA da yer alıyorsa (CSCV/PBO kombinasyonları), test bitişinden
  sonraki `embargo_hours` içinde başlayan olaylar eğitimden çıkarılır. Saf ileri yürüyüşte
  eğitim her zaman testten önce olduğu için purge yeterlidir.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Annotated

import polars as pl
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class ValidationSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    research_start: date
    holdout_start: date
    outer_folds: Annotated[int, Field(ge=2)]
    min_train_days: Annotated[int, Field(ge=30)]
    inner_folds: Annotated[int, Field(ge=2)]
    embargo_hours: Annotated[int, Field(ge=0)]
    teacher_horizon_hours: Annotated[int, Field(ge=0)]
    seeds: tuple[int, ...] = Field(min_length=5)
    initial_equity_usdt: Annotated[int, Field(gt=0)] = 10_000

    @model_validator(mode="after")
    def _check(self) -> ValidationSettings:
        if self.holdout_start <= self.research_start:
            raise ValueError("holdout_start > research_start olmalı")
        return self


def load_validation_settings(path: Path) -> ValidationSettings:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: kök YAML nesnesi bir sözlük olmalı")
    return ValidationSettings.model_validate(raw)


def _utc(d: date) -> datetime:
    return datetime(d.year, d.month, d.day, tzinfo=UTC)


@dataclass(frozen=True, slots=True)
class Fold:
    index: int
    train_start: datetime
    test_start: datetime
    test_end: datetime  # hariç


def usable_before(
    rows: pl.DataFrame, boundary: datetime, s: ValidationSettings, *, label_span: timedelta
) -> pl.DataFrame:
    """Sınırdan önce sonucu kesinleşmiş sayılabilecek satırlar (sonuçtan bağımsız kural)."""
    reach = max(label_span, timedelta(hours=s.teacher_horizon_hours))
    return rows.filter(
        (pl.col("decision_time") + reach < boundary) & (pl.col("label_end_time") < boundary)
    )


def research_events(
    events: pl.DataFrame, s: ValidationSettings, *, label_span: timedelta
) -> pl.DataFrame:
    """Holdout'a dokunmayan olaylar: azami etiket ufku holdout_start'tan önce biter."""
    h = _utc(s.holdout_start)
    ev = events.filter(pl.col("decision_time") >= _utc(s.research_start))
    reach = label_span  # holdout için öğretmen ufku değil, etiket ufku bağlayıcıdır
    return ev.filter((pl.col("decision_time") + reach < h) & (pl.col("label_end_time") < h))


def outer_folds(s: ValidationSettings) -> list[Fold]:
    """min_train_days sonrası eşit test blokları; eğitim penceresi genişler."""
    start = _utc(s.research_start)
    first_test = start + timedelta(days=s.min_train_days)
    end = _utc(s.holdout_start)
    if first_test >= end:
        raise ValueError("min_train_days araştırma dönemini aşıyor")
    span = (end - first_test) / s.outer_folds
    return [
        Fold(
            index=i,
            train_start=start,
            test_start=first_test + span * i,
            test_end=end if i == s.outer_folds - 1 else first_test + span * (i + 1),
        )
        for i in range(s.outer_folds)
    ]


def split(
    events: pl.DataFrame, fold: Fold, s: ValidationSettings, *, label_span: timedelta
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(eğitim, test). Eğitim yalnız test başlangıcından önce kesinleşen (purge'lı) olaylar."""
    ev = research_events(events, s, label_span=label_span)
    train = usable_before(
        ev.filter(pl.col("decision_time") >= fold.train_start),
        fold.test_start,
        s,
        label_span=label_span,
    )
    test = ev.filter(
        (pl.col("decision_time") >= fold.test_start) & (pl.col("decision_time") < fold.test_end)
    )
    return train, test


def inner_splits(
    train: pl.DataFrame, n: int, s: ValidationSettings, *, label_span: timedelta
) -> list[tuple[pl.DataFrame, pl.DataFrame]]:
    """Eğitim içi walk-forward: zaman ekseninde n+1 eşit parça; k. doğrulama parçasında eğitim
    önceki tüm parçalardır (purge'lı). OOF tahminleri ve eşik seçimi için."""
    if train.height == 0:
        raise ValueError("boş eğitim seti")
    t0 = train["decision_time"].min()
    t1 = train["decision_time"].max()
    if not isinstance(t0, datetime) or not isinstance(t1, datetime):
        raise TypeError("decision_time datetime olmalı")
    step = (t1 - t0) / (n + 1)
    out = []
    for k in range(1, n + 1):
        v0 = t0 + step * k
        v1 = t0 + step * (k + 1) if k < n else t1 + timedelta(microseconds=1)
        tr = usable_before(train, v0, s, label_span=label_span)
        va = train.filter((pl.col("decision_time") >= v0) & (pl.col("decision_time") < v1))
        out.append((tr, va))
    return out


def apply_embargo(train: pl.DataFrame, tests: list[Fold], hours: int) -> pl.DataFrame:
    """Verilen test bloklarının bitişinden sonraki `hours` içinde başlayan olayları çıkarır."""
    out = train
    for f in tests:
        out = out.filter(
            ~(
                (pl.col("decision_time") >= f.test_end)
                & (pl.col("decision_time") < f.test_end + timedelta(hours=hours))
            )
        )
    return out
