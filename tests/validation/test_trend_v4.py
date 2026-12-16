"""Trend v4: göstergeler, ölçekleme, gelecek sızıntısı ve simülasyon el hesapları."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from dtb.validation.run_trend_v4 import load_inputs
from dtb.validation.trend_v4 import (
    SimResult,
    TrendV4Settings,
    daily_trend,
    ema,
    load_trend_settings,
    prev_highest,
    resample,
    rma,
    scale,
    signals,
    simulate,
)

T0 = datetime(2024, 1, 1, tzinfo=UTC)
ROOT = Path(__file__).resolve().parents[2]
S = TrendV4Settings(
    timeframes_hours=(4,),
    htf_ema_days=5,
    trend_hours=48,
    breakout_hours=12,
    adx_hours=56,
    adx_min=0,
    sl_mult_4h=2.0,
    ch_mult_4h=3.0,
    risk_per_trade=0.02,
    max_notional_frac=0.98,
    allow_shorts=True,
    in_sample_end=date(2024, 6, 1),
)
NO_FUNDING = pl.DataFrame(
    {
        "funding_time": pl.Series([], dtype=pl.Datetime("ms", "UTC")),
        "funding_rate": pl.Series([], dtype=pl.Float64),
    }
)


def hourly(closes: np.ndarray, start: datetime = T0) -> pl.DataFrame:
    """Kapanışlardan 1h mumlar: açılış = önceki kapanış, high/low ±%0,2."""
    c = closes.astype(np.float64)
    o = np.concatenate(([c[0]], c[:-1]))
    t = [start + timedelta(hours=i) for i in range(c.size)]
    return pl.DataFrame(
        {
            "open_time": t,
            "open": o,
            "high": np.maximum(o, c) * 1.002,
            "low": np.minimum(o, c) * 0.998,
            "close": c,
            "available_at": [x + timedelta(hours=1) for x in t],
        }
    ).with_columns(pl.col("open_time", "available_at").dt.cast_time_unit("ms"))


def sim_frame(rows: list[tuple[float, float, float, float, float, bool, bool]]) -> pl.DataFrame:
    """(open, high, low, close, atr, long_sig, short_sig) → 4h simülasyon girdisi."""
    o, h, lo, c, a, ls, ss = (list(x) for x in zip(*rows, strict=True))

    def fl(v: list[float]) -> pl.Series:
        return pl.Series([float(x) for x in v], dtype=pl.Float64)

    return pl.DataFrame(
        {
            "open": fl(o),
            "high": fl(h),
            "low": fl(lo),
            "close": fl(c),
            "atr": fl(a),
            "long_sig": ls,
            "short_sig": ss,
            "available_at": [T0 + timedelta(hours=4 * (i + 1)) for i in range(len(rows))],
        }
    ).with_columns(pl.col("available_at").dt.cast_time_unit("ms"))


def run(
    frame: pl.DataFrame, funding: pl.DataFrame = NO_FUNDING, fee: float = 0.0, adv: float = 0.0
) -> SimResult:
    return simulate(frame, funding, S, 4, fee_rate=fee, adverse=adv, initial_equity=10_000.0)


# ───────── göstergeler ─────────


def test_ema_and_rma_sma_seed_hand_calc() -> None:
    x = np.array([1.0, 2, 3, 4, 5])
    e = ema(x, 3)  # α = 0,5; tohum = (1+2+3)/3 = 2
    assert np.isnan(e[:2]).all()
    assert e[2:] == pytest.approx([2.0, 3.0, 4.0])
    r = rma(x, 3)  # α = 1/3: 2 → (4 + 2·2)/3 = 8/3 → (5 + 2·8/3)/3 = 31/9
    assert r[2:] == pytest.approx([2.0, 8 / 3, 31 / 9])


def test_prev_highest_excludes_current_bar() -> None:
    out = prev_highest(np.array([1.0, 5, 2, 9, 3]), 2)
    assert np.isnan(out[:2]).all()
    assert out[2:] == pytest.approx([5.0, 5.0, 9.0])


def test_scale_hours_to_bars_and_atr_mult() -> None:
    four, one = scale(S, 4), scale(S, 1)
    assert (four.trend_len, four.breakout_len, four.adx_len) == (12, 3, 14)
    assert (four.sl_mult, four.ch_mult) == pytest.approx((2.0, 3.0))
    assert (one.trend_len, one.breakout_len, one.adx_len) == (48, 12, 56)
    assert (one.sl_mult, one.ch_mult) == pytest.approx((4.0, 6.0))


def test_config_file_loads() -> None:
    s = load_trend_settings(ROOT / "config" / "trend_v4.yaml")
    assert scale(s, 4).trend_len == 200
    assert scale(s, 1).trend_len == 800


def test_resample_ohlc_and_drops_partial_group() -> None:
    b = hourly(np.arange(1.0, 11.0))  # 10 saat → 4h: 2 tam grup, 2 saatlik yarım grup atılır
    r = resample(b, 4)
    assert r.height == 2
    first = r.row(0, named=True)
    assert first["open"] == pytest.approx(1.0)
    assert first["close"] == pytest.approx(4.0)
    assert first["high"] == pytest.approx(4.0 * 1.002)
    assert first["available_at"] == T0 + timedelta(hours=4)


# ───────── gelecek sızıntısı ─────────


def test_htf_uses_only_previous_completed_day() -> None:
    rng = np.random.default_rng(1)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 24 * 12)))
    base = daily_trend(hourly(c), 3)
    c2 = c.copy()
    c2[24 * 10 :] *= 1.5  # 10. günden itibaren fiyatı değiştir
    moved = daily_trend(hourly(c2), 3)
    day10 = (T0 + timedelta(days=10)).date()
    a = base.filter(pl.col("day") <= day10)
    b = moved.filter(pl.col("day") <= day10)
    assert a.equals(b)  # 10. günün mumları yalnız ≤ 9. günü görür


@pytest.mark.parametrize("tf", [1, 4])
def test_signals_do_not_change_when_future_bars_added(tf: int) -> None:
    rng = np.random.default_rng(7)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.008, 24 * 40)))
    full = signals(hourly(c), S, tf)
    cut = signals(hourly(c[: 24 * 25 + 8]), S, tf)
    cols = ["open_time", "atr", "ema_t", "adx", "don_hi", "don_lo", "long_sig", "short_sig"]
    a = full.select(cols).join(cut.select("open_time"), on="open_time", how="semi")
    b = cut.select(cols)
    assert a.height == b.height > 0
    assert a.equals(b)
    assert full["long_sig"].any() or full["short_sig"].any()


# ───────── simülasyon el hesapları (4h: k_sl = 2, k_ch = 3; E = 10 000) ─────────
# Giriş kapanış 100, ATR 1 → stop 98; qty = min(10 000·0,02/2, 10 000·0,98/100) = min(100, 98) = 98.


def test_stop_fills_at_level() -> None:
    f = sim_frame([(100, 100, 99, 100, 1, True, False), (99, 99.5, 97, 97.5, 1, False, False)])
    r = run(f)
    (t,) = r.trades
    assert t.reason == "stop"
    assert t.qty == pytest.approx(98)
    assert t.exit_price == pytest.approx(98)
    assert t.pnl == pytest.approx(98 * (98 - 100))
    assert r.equity[-1] == pytest.approx(10_000 - 196)


def test_gap_through_stop_fills_at_open() -> None:
    f = sim_frame([(100, 100, 99, 100, 1, True, False), (95, 96, 94, 95, 1, False, False)])
    (t,) = run(f).trades
    assert t.exit_price == pytest.approx(95)
    assert t.pnl == pytest.approx(98 * (95 - 100))


def test_chandelier_trails_and_exits() -> None:
    f = sim_frame(
        [
            (100, 100, 99, 100, 1, True, False),
            (101, 110, 101, 109, 1, False, False),  # stop = max(98, 110 − 3) = 107
            (107.5, 108, 106, 106.5, 1, False, False),  # low 106 <= 107 → 107'den çıkış
        ]
    )
    (t,) = run(f).trades
    assert t.exit_price == pytest.approx(107)
    assert t.pnl == pytest.approx(98 * 7)


def test_trailing_never_loosens() -> None:
    f = sim_frame(
        [
            (100, 100, 99, 100, 1, True, False),
            (101, 110, 101, 109, 5, False, False),  # stop = max(98, 110 − 15) = 98 (gevşemez)
            (99, 99, 98.5, 98.6, 1, False, False),  # low 98,5 > 98 → açık kalır
        ]
    )
    r = run(f)
    assert r.trades == []
    assert r.open_position == 1


def test_costs_hand_calc() -> None:
    fee, adv = 0.001, 0.0001
    f = sim_frame([(100, 100, 99, 100, 1, True, False), (99, 99.5, 97, 97.5, 1, False, False)])
    (t,) = run(f, fee=fee, adv=adv).trades
    entry = 100 * (1 + adv)
    exit_ = 98 * (1 - adv)
    expected = 98 * (exit_ - entry) - 98 * entry * fee - 98 * exit_ * fee
    assert t.entry_price == pytest.approx(entry)
    assert t.pnl == pytest.approx(expected)


def test_reverse_closes_at_close_and_opens_short() -> None:
    f = sim_frame([(100, 100, 99, 100, 1, True, False), (100, 102, 99.5, 101, 1, False, True)])
    r = run(f)
    (t,) = r.trades
    assert t.reason == "reverse"
    assert t.exit_price == pytest.approx(101)
    assert t.pnl == pytest.approx(98 * 1)
    assert r.open_position == -1


def test_funding_only_while_position_open() -> None:
    fund = pl.DataFrame(
        {
            "funding_time": [T0 + timedelta(hours=2), T0 + timedelta(hours=6)],
            "funding_rate": [0.01, 0.001],
            "mark_price": [100.0, 100.0],
        }
    ).with_columns(pl.col("funding_time").dt.cast_time_unit("ms"))
    f = sim_frame(
        [
            (100, 100, 99, 100, 1, True, False),  # giriş 04:00; 02:00 funding'i ödenmez
            (100, 101, 99.5, 100, 1, False, False),  # 06:00 funding: −98·100·0,001 = −9,8
            (100, 101, 99.5, 100, 1, False, True),  # ters sinyal → kapanış
        ]
    )
    (t,) = run(f, funding=fund).trades
    assert t.funding == pytest.approx(-9.8)
    assert t.pnl == pytest.approx(-9.8)


def test_load_inputs_cuts_holdout(tmp_path: Path) -> None:
    holdout = T0 + timedelta(hours=5)
    k = tmp_path / "data" / "clean" / "klines"
    fr = tmp_path / "data" / "clean" / "fundingRate"
    k.mkdir(parents=True)
    fr.mkdir(parents=True)
    hourly(np.arange(1.0, 11.0)).write_parquet(k / "BTCUSDT_1h.parquet")
    pl.DataFrame(
        {
            "funding_time": [T0 + timedelta(hours=h) for h in (0, 8)],
            "funding_rate": [0.0001, 0.0001],
        }
    ).with_columns(pl.col("funding_time").dt.cast_time_unit("ms")).write_parquet(
        fr / "BTCUSDT_events.parquet"
    )
    bars, fund = load_inputs(tmp_path, "BTCUSDT", holdout)
    assert bars["available_at"].max() < holdout  # type: ignore[operator]
    assert fund.height == 1
