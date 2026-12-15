from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import polars as pl

from dtb.costs.model import CostModel, CostSettings
from dtb.engine.instruments import InstrumentSpec

T0 = datetime(2024, 1, 1, tzinfo=UTC)
D = Decimal

# Test değerleri: gerçek komisyon/filtre değil, el hesabı için seçilmiş yuvarlak sayılar.
SETTINGS = CostSettings(
    maker_fee=D("0.0002"),
    taker_fee=D("0.0005"),
    half_spread_bps=D("1"),
    slippage_bps=D("2"),
    latency_ms=2000,
    stress_multipliers=(D(1), D("1.5"), D(2)),
)
SPEC = InstrumentSpec(
    symbol="BTCUSDT",
    tick_size=D("0.1"),
    step_size=D("0.001"),
    min_qty=D("0.001"),
    min_notional=D("100"),
)


def zero_cost() -> CostModel:
    s = SETTINGS.model_copy(
        update={"maker_fee": D(0), "taker_fee": D(0), "half_spread_bps": D(0), "slippage_bps": D(0)}
    )
    return CostModel(s)


def bars(ohlc: list[tuple[str, str, str, str]], start: datetime = T0) -> pl.DataFrame:
    """1m mumlar: (open, high, low, close)."""
    dec = pl.Decimal(38, 10)
    return pl.DataFrame(
        {
            "open_time": [start + timedelta(minutes=i) for i in range(len(ohlc))],
            "open": pl.Series([D(o) for o, _, _, _ in ohlc], dtype=dec),
            "high": pl.Series([D(h) for _, h, _, _ in ohlc], dtype=dec),
            "low": pl.Series([D(lo) for _, _, lo, _ in ohlc], dtype=dec),
            "close": pl.Series([D(c) for _, _, _, c in ohlc], dtype=dec),
        }
    ).with_columns(pl.col("open_time").dt.cast_time_unit("ms"))
