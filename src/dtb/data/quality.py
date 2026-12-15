"""Veri kalite kontrolleri. Her ihlal DataError ile döner; düzeltme yapılmaz."""

from __future__ import annotations

from datetime import timedelta

import polars as pl

from dtb.contracts.enums import Interval
from dtb.data.errors import DataError, DataErrorReason
from dtb.data.parse import INTERVAL_MS

_ONE_MS = timedelta(milliseconds=1)


def _first_index(mask: pl.Series) -> int:
    return int(mask.arg_true()[0])


def check_bars(df: pl.DataFrame, interval: Interval, *, allow_gaps: bool = False) -> None:
    """Kline tablosu kontrolü.

    - open_time kesin artan (tekrar yok, sıra doğru)
    - close_time = open_time + interval - 1 ms
    - ardışık mumlar arasında boşluk yok (allow_gaps=False iken)
    - high >= max(open, close, low), low <= min(open, close), fiyat > 0, volume >= 0 (varsa)
    """
    if df.height == 0:
        return
    if df["symbol"].n_unique() != 1:
        raise DataError(DataErrorReason.SYMBOL_MISMATCH, "tabloda birden fazla sembol var")
    step = timedelta(milliseconds=INTERVAL_MS[interval])
    diffs = df["open_time"].diff().drop_nulls()
    if (diffs == timedelta(0)).any():
        i = _first_index(diffs == timedelta(0)) + 1
        raise DataError(DataErrorReason.DUPLICATE, f"satır {i}: open_time tekrar ediyor")
    if (diffs < timedelta(0)).any():
        i = _first_index(diffs < timedelta(0)) + 1
        raise DataError(DataErrorReason.UNSORTED, f"satır {i}: open_time geri gidiyor")
    if not allow_gaps and (diffs != step).any():
        i = _first_index(diffs != step) + 1
        raise DataError(
            DataErrorReason.GAP, f"satır {i}: {df['open_time'][i - 1]} → {df['open_time'][i]}"
        )
    bad_close = df["close_time"] != df["open_time"] + step - _ONE_MS
    if bad_close.any():
        raise DataError(DataErrorReason.BAD_CLOSE_TIME, f"satır {_first_index(bad_close)}")
    o, h, lo, c = df["open"], df["high"], df["low"], df["close"]
    non_pos = (o <= 0) | (h <= 0) | (lo <= 0) | (c <= 0)
    if non_pos.any():
        raise DataError(DataErrorReason.NON_POSITIVE_PRICE, f"satır {_first_index(non_pos)}")
    bad = (h < o) | (h < c) | (h < lo) | (lo > o) | (lo > c)
    if bad.any():
        raise DataError(DataErrorReason.OHLC_INCONSISTENT, f"satır {_first_index(bad)}")
    if "volume" in df.columns:
        neg = df["volume"] < 0
        if neg.any():
            raise DataError(DataErrorReason.NEGATIVE_VOLUME, f"satır {_first_index(neg)}")


def find_gaps(df: pl.DataFrame, interval: Interval) -> pl.DataFrame:
    """Boşlukları raporlar: önceki ve sonraki open_time ile eksik mum sayısı."""
    step_ms = INTERVAL_MS[interval]
    out = (
        df.select(
            pl.col("open_time").shift(1).alias("prev_open_time"),
            pl.col("open_time"),
        )
        .with_columns(
            (
                (pl.col("open_time") - pl.col("prev_open_time")).dt.total_milliseconds() // step_ms
                - 1
            ).alias("missing_bars")
        )
        .filter(pl.col("missing_bars") > 0)
    )
    return out


def check_funding(df: pl.DataFrame) -> None:
    """funding_time kesin artan; available_at = funding_time."""
    if df.height == 0:
        return
    diffs = df["funding_time"].diff().drop_nulls()
    if (diffs == timedelta(0)).any():
        raise DataError(DataErrorReason.DUPLICATE, "funding_time tekrar ediyor")
    if (diffs < timedelta(0)).any():
        raise DataError(DataErrorReason.UNSORTED, "funding_time geri gidiyor")
    if (df["available_at"] != df["funding_time"]).any():
        raise DataError(DataErrorReason.SCHEMA_MISMATCH, "funding available_at != funding_time")
