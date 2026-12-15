"""σ_t yalnız t anına kadar kapanmış 1h mumlarla hesaplanır: gelecek eklenince değişmez."""

from __future__ import annotations

import polars as pl

from dtb.contracts.enums import Interval
from dtb.data.parse import parse_klines
from dtb.labeling.triple_barrier import LabelSettings, hourly_volatility
from tests.data.helpers import kline_row

S = LabelSettings(
    vol_ewm_span_hours=3,
    vol_min_periods=2,
    stop_mult=1.0,
    take_profit_mult=1.0,
    max_hold_hours=1,
    price_int_scale=100,
)


def test_sigma_unchanged_by_future_bars() -> None:
    closes = ["100", "103", "99", "104", "98", "120", "80"]
    rows = [kline_row(i, Interval.H1, o=c, h=c, lo=c, c=c) for i, c in enumerate(closes)]
    full = hourly_volatility(parse_klines(rows, "X1", Interval.H1, scale=10, publish_lag_ms=0), S)
    for k in range(2, len(rows)):
        part = parse_klines(rows[: k + 1], "X1", Interval.H1, scale=10, publish_lag_ms=0)
        sig_part = hourly_volatility(part, S)["sigma"][-1]
        assert sig_part == full["sigma"][k]
    assert full.filter(pl.col("sigma").is_not_null()).height == len(rows) - 2
