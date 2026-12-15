"""Parquet okuma/yazma ve zaman noktası sorgusu (as_of)."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import polars as pl


def write_parquet(df: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(path, compression="zstd", statistics=True)


def read_parquet(path: Path) -> pl.DataFrame:
    return pl.read_parquet(path)


def as_of(df: pl.DataFrame, t: datetime) -> pl.DataFrame:
    """t anında bilinen satırlar: available_at <= t. Her karar hesabı bu filtreden geçer."""
    if t.tzinfo is None or t.utcoffset() != timedelta(0):
        raise ValueError("timezone-aware UTC datetime gerekli")
    if "available_at" not in df.columns:
        raise ValueError("tabloda available_at kolonu yok")
    return df.filter(pl.col("available_at") <= t)
