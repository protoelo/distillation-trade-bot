"""Her özellik t'de yalnız geçmişe bakar: gelecekteki mumlar eklenince eski satırlar değişmez."""

from __future__ import annotations

import random
from pathlib import Path

import polars as pl
from polars.testing import assert_frame_equal

from dtb.contracts.enums import Interval
from dtb.data.parse import parse_funding_archive, parse_klines
from dtb.features.engine import build_features, load_feature_settings
from tests.data.helpers import T0_MS, kline_row

ROOT = Path(__file__).resolve().parents[2]


def synthetic(n: int, seed: int = 7) -> list[list[object]]:
    rng = random.Random(seed)
    price = 100.0
    rows = []
    for i in range(n):
        o = price
        c = round(o * (1 + rng.gauss(0, 0.01)), 2)
        h = round(max(o, c) * (1 + abs(rng.gauss(0, 0.003))), 2)
        lo = round(min(o, c) * (1 - abs(rng.gauss(0, 0.003))), 2)
        v = round(rng.uniform(1, 100), 3)
        r = kline_row(i, Interval.H1, o=f"{o:.2f}", h=f"{h:.2f}", lo=f"{lo:.2f}", c=f"{c:.2f}")
        r[5] = f"{v:.3f}"
        r[9] = f"{v / 2:.4f}"
        rows.append(r)
        price = c
    return rows


def test_prefix_invariance() -> None:
    s = load_feature_settings(ROOT / "config" / "features.yaml")
    rows = synthetic(400)
    fund = parse_funding_archive(
        [[str(T0_MS + k * 8 * 3_600_000), "8", "0.0001"] for k in range(60)], "X1", scale=10
    )
    full = build_features(
        parse_klines(rows, "X1", Interval.H1, scale=10, publish_lag_ms=0), fund, s
    )
    for cut in (180, 250, 399):
        part_bars = parse_klines(rows[:cut], "X1", Interval.H1, scale=10, publish_lag_ms=0)
        # Funding da yalnız kesim anına kadar bilinenle sınırlandırılır.
        t_cut = part_bars["available_at"].max()
        part = build_features(part_bars, fund.filter(pl.col("available_at") <= t_cut), s)
        assert_frame_equal(part, full.head(cut))
