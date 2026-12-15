"""Feature engine: kapanmış 1h mumlardan ve t'de bilinen funding'den özellikler.

Kurallar (CLAUDE.md kural 1):
- Satır t = mumun available_at'i. Her özellik yalnız bu mum ve öncesini kullanır
  (rolling/shift yalnız geriye bakar). Funding, available_at <= t olan son kayıttır (asof).
- Öğretmen (HMM) olasılıkları burada ASLA kullanılmaz.
- Fit gerektiren dönüşüm yok (scaler yok); ölçekleme gerekiyorsa fold içinde yapılır.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Annotated, Any

import polars as pl
import yaml
from pydantic import BaseModel, ConfigDict, Field

Window = Annotated[int, Field(ge=1, le=24 * 365)]


class FeatureSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    version: Annotated[int, Field(ge=1)]
    return_windows: tuple[Window, ...]
    volatility_windows: tuple[Window, ...]
    range_window: Window
    extreme_windows: tuple[Window, ...]
    volume_z_window: Window
    ema_spans: tuple[Window, ...]
    include_calendar: bool
    include_funding: bool


def load_feature_settings(path: Path) -> FeatureSettings:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: kök YAML nesnesi bir sözlük olmalı")
    return FeatureSettings.model_validate(raw)


KEY_COLUMNS = ("symbol", "decision_time")


def _bar_features(s: FeatureSettings) -> list[pl.Expr]:
    lc = pl.col("close").cast(pl.Float64).log()
    lr = lc.diff()
    exprs: list[pl.Expr] = []
    for w in s.return_windows:
        exprs.append((lc - lc.shift(w)).alias(f"ret_{w}h"))
    for w in s.volatility_windows:
        exprs.append(lr.rolling_std(w, min_samples=w).alias(f"vol_{w}h"))
    hi = pl.col("high").cast(pl.Float64)
    lo = pl.col("low").cast(pl.Float64)
    close = pl.col("close").cast(pl.Float64)
    w = s.range_window
    exprs.append(
        ((hi.rolling_max(w, min_samples=w) - lo.rolling_min(w, min_samples=w)) / close).alias(
            f"range_{w}h"
        )
    )
    for w in s.extreme_windows:
        exprs.append((lc - hi.rolling_max(w, min_samples=w).log()).alias(f"from_high_{w}h"))
        exprs.append((lc - lo.rolling_min(w, min_samples=w).log()).alias(f"from_low_{w}h"))
    lv = (pl.col("volume").cast(pl.Float64) + 1.0).log()
    w = s.volume_z_window
    exprs.append(
        ((lv - lv.rolling_mean(w, min_samples=w)) / lv.rolling_std(w, min_samples=w)).alias(
            f"volume_z_{w}h"
        )
    )
    vol = pl.col("volume").cast(pl.Float64)
    taker = pl.col("taker_buy_base").cast(pl.Float64)
    # Hacim sıfırsa oran tanımsız: null kalır, uydurulmaz.
    exprs.append(pl.when(vol > 0).then(taker / vol).otherwise(None).alias("taker_buy_ratio_1h"))
    for span in s.ema_spans:
        exprs.append(
            (lc - close.ewm_mean(span=span, adjust=False, min_samples=span).log()).alias(
                f"ema_gap_{span}h"
            )
        )
    return exprs


def _calendar(t: pl.Expr) -> list[pl.Expr]:
    hour = t.dt.hour().cast(pl.Float64)
    dow = t.dt.weekday().cast(pl.Float64)
    two_pi = 2 * math.pi
    return [
        (hour * two_pi / 24).sin().alias("hour_sin"),
        (hour * two_pi / 24).cos().alias("hour_cos"),
        (dow * two_pi / 7).sin().alias("dow_sin"),
        (dow * two_pi / 7).cos().alias("dow_cos"),
    ]


def build_features(
    bars_1h: pl.DataFrame, funding: pl.DataFrame | None, s: FeatureSettings
) -> pl.DataFrame:
    """Tek sembol için özellik tablosu. Anahtar: (symbol, decision_time = available_at)."""
    if bars_1h["symbol"].n_unique() > 1:
        raise ValueError("build_features tek sembol bekler")
    b = bars_1h.sort("open_time")
    out = b.select(
        pl.col("symbol"),
        pl.col("available_at").alias("decision_time"),
        *_bar_features(s),
    )
    if s.include_calendar:
        out = out.with_columns(_calendar(pl.col("decision_time")))
    if s.include_funding:
        if funding is None:
            raise ValueError("include_funding açık ama funding verilmedi")
        f = funding.sort("available_at").select(
            pl.col("available_at").alias("f_at"),
            pl.col("funding_rate").cast(pl.Float64).alias("funding_rate_last"),
            pl.col("funding_interval_hours").cast(pl.Float64).alias("funding_interval_h"),
        )
        out = out.join_asof(f, left_on="decision_time", right_on="f_at", strategy="backward")
        out = out.with_columns(
            ((pl.col("decision_time") - pl.col("f_at")).dt.total_minutes() / 60.0).alias(
                "hours_since_funding"
            )
        ).drop("f_at")
    return out


def feature_columns(df: pl.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in KEY_COLUMNS]


def feature_schema(df: pl.DataFrame, s: FeatureSettings) -> dict[str, Any]:
    cols = {c: str(df.schema[c]) for c in feature_columns(df)}
    settings = s.model_dump(mode="json")
    digest = hashlib.sha256(
        json.dumps({"columns": cols, "settings": settings}, sort_keys=True).encode()
    ).hexdigest()
    return {"version": s.version, "columns": cols, "settings": settings, "schema_hash": digest}


def write_feature_schema(schema: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(schema, indent=2, ensure_ascii=False), encoding="utf-8")


def check_schema(df: pl.DataFrame, schema: dict[str, Any]) -> None:
    """Model paketiyle gelen şema ile canlı/backtest özellikleri birebir aynı olmalı."""
    cols = {c: str(df.schema[c]) for c in feature_columns(df)}
    if cols != schema["columns"]:
        raise ValueError("feature şeması uyuşmuyor")
