from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from dtb.contracts.enums import Interval
from dtb.costs.model import CostModel
from dtb.data.parse import parse_funding, parse_klines
from dtb.engine.execution import ExecutionSettings
from dtb.labeling.triple_barrier import (
    FundingArrays,
    LabelSettings,
    MinuteArrays,
    _funding_return,
    label_events,
    load_label_settings,
    scan_barriers,
)
from tests.data.helpers import T0_MS, kline_row
from tests.engine.helpers import SETTINGS, zero_cost

D = Decimal
ROOT = Path(__file__).resolve().parents[2]
T0 = datetime(2024, 1, 1, tzinfo=UTC)
S = LabelSettings(
    vol_ewm_span_hours=2,
    vol_min_periods=2,
    stop_mult=1.0,
    take_profit_mult=1.5,
    max_hold_hours=1,
    price_int_scale=100_000_000,
)


def hourly(closes: list[str]) -> pl.DataFrame:
    rows = [kline_row(i, Interval.H1, o=c, h=c, lo=c, c=c) for i, c in enumerate(closes)]
    return parse_klines(rows, "BTCUSDT", Interval.H1, scale=10, publish_lag_ms=0)


def minutes(prices: list[tuple[str, str, str, str]]) -> pl.DataFrame:
    rows = [
        kline_row(i, Interval.M1, o=o, h=h, lo=lo, c=c) for i, (o, h, lo, c) in enumerate(prices)
    ]
    return parse_klines(rows, "BTCUSDT", Interval.M1, scale=10, publish_lag_ms=0)


def arrays(prices: list[tuple[str, str, str, str]]) -> MinuteArrays:
    return MinuteArrays.from_frame(minutes(prices), 100)


def test_config_loads() -> None:
    s = load_label_settings(ROOT / "config" / "labeling.yaml")
    assert s.max_hold_hours == 24


# --- scan_barriers el hesabı (ölçek 100: 100,00 → 10000) ---


def test_scan_stop_first_and_ambiguous() -> None:
    m = arrays([("100", "100", "100", "100"), ("100", "104", "97", "100")])
    out = scan_barriers(m, 0, long=True, stop=9800, tp=10300, deadline_ms=T0_MS + 10 * 60_000)
    assert (out.reason, out.exit_index, out.exit_ref, out.ambiguous) == ("stop", 1, 9800, True)


def test_scan_gap() -> None:
    m = arrays([("100", "100", "100", "100"), ("95", "96", "94", "95")])
    out = scan_barriers(m, 0, long=True, stop=9800, tp=10300, deadline_ms=T0_MS + 10 * 60_000)
    assert (out.reason, out.exit_ref) == ("stop", 9500)


def test_scan_short_tp() -> None:
    m = arrays([("100", "100", "100", "100"), ("100", "100.5", "96", "97")])
    out = scan_barriers(m, 0, long=False, stop=10200, tp=9700, deadline_ms=T0_MS + 10 * 60_000)
    assert (out.reason, out.exit_ref) == ("take_profit", 9700)


def test_scan_timeout_and_end() -> None:
    m = arrays([("100", "100", "100", "100")] * 3 + [("101", "101", "101", "101")])
    out = scan_barriers(m, 0, long=True, stop=9000, tp=11000, deadline_ms=T0_MS + 3 * 60_000)
    assert (out.reason, out.exit_index, out.exit_ref) == ("timeout", 3, 10100)
    out = scan_barriers(m, 0, long=True, stop=9000, tp=11000, deadline_ms=T0_MS + 99 * 60_000)
    assert (out.reason, out.exit_ref) == ("end_of_data", 10100)


def test_non_integral_price_rejected() -> None:
    with pytest.raises(ValueError, match="tam sayı"):
        MinuteArrays.from_frame(minutes([("100.001", "100.001", "100.001", "100.001")]), 100)


# --- label_events: net getiri el hesabı ---


def scenario() -> pl.DataFrame:
    h = hourly(["100", "101", "100", "101", "100", "101", "100"])
    m = minutes([("100", "100", "100", "100")] * (8 * 60))
    f = parse_funding(
        [
            {
                "symbol": "BTCUSDT",
                "fundingRate": "0.0001",
                "fundingTime": T0_MS + 4 * 3_600_000 + 30 * 60_000,
            }
        ],
        "BTCUSDT",
        scale=10,
    )
    return label_events(h, m, f, S, CostModel(SETTINGS))


def test_label_timeout_net_hand_case() -> None:
    df = scenario()
    ev = df.filter(pl.col("decision_time") == T0 + timedelta(hours=4))
    long = ev.filter(pl.col("direction") == "long").row(0, named=True)
    short = ev.filter(pl.col("direction") == "short").row(0, named=True)
    # Giriş 04:01 (gecikme 2 sn), çıkış 05:01 (H = 1 saat), fiyat düz 100 → zaman aşımı.
    assert long["entry_time"] == T0 + timedelta(hours=4, minutes=1)
    assert long["label_end_time"] == T0 + timedelta(hours=5, minutes=1)
    assert long["exit_reason"] == "timeout"
    # Long: giriş 100,03, çıkış 99,97; brüt −0,06/100,03; komisyon 0,0005 × 200/100,03 = 0,1/100,03;
    # funding 04:30'da oran 0,0001, fiyat 100 → long öder 0,01/100,03. net = −0,17/100,03
    assert long["entry_price"] == D("100.03")
    assert long["exit_price"] == D("99.97")
    assert long["net_ret"] == pytest.approx(D("-0.17") / D("100.03"), abs=D("1e-15"))
    assert long["meta_label"] == 0
    # Short: giriş 99,97, çıkış 100,03; brüt −0,06/99,97; komisyon 0,1/99,97; funding +0,01/99,97
    assert short["net_ret"] == pytest.approx(D("-0.15") / D("99.97"), abs=D("1e-15"))


def test_no_funding_outside_window() -> None:
    df = scenario()
    ev = df.filter(
        (pl.col("decision_time") == T0 + timedelta(hours=5)) & (pl.col("direction") == "long")
    ).row(0, named=True)
    assert ev["funding_ret"] == 0
    assert ev["net_ret"] == pytest.approx(D("-0.16") / D("100.03"), abs=D("1e-15"))


def test_events_only_with_sigma() -> None:
    df = scenario()
    # İlk getiri 2. mumda; min_periods=2 → σ ilk kez 3. mumda (available_at 03:00).
    assert df["decision_time"].min() == T0 + timedelta(hours=3)
    assert set(df["direction"].unique()) == {"long", "short"}


def test_take_profit_long_stop_short() -> None:
    h = hourly(["100", "101", "100", "101"])
    up = [("100", "100", "100", "100")] * (4 * 60 + 2) + [("150", "150", "150", "150")] * 120
    df = label_events(h, minutes(up), parse_funding([], "BTCUSDT", scale=10), S, zero_cost())
    ev = df.filter(pl.col("decision_time") == T0 + timedelta(hours=4))
    long = ev.filter(pl.col("direction") == "long").row(0, named=True)
    short = ev.filter(pl.col("direction") == "short").row(0, named=True)
    assert long["exit_reason"] == "take_profit"
    # TP seviyesinden dolar, gap avantajı sayılmaz: brüt ≈ tp_frac
    assert float(long["gross_ret"]) == pytest.approx(long["tp_frac"], abs=1e-8)
    assert short["exit_reason"] == "stop"
    # Short stop gap ile açılıştan (150) → kayıp 50%
    assert short["gross_ret"] == D("-0.5")
    assert long["meta_label"] == 1 and short["meta_label"] == 0
    assert np.isclose(long["stop_frac"] / long["tp_frac"], 1 / 1.5)


def test_incomplete_horizon_dropped_by_default() -> None:
    h = hourly(["100", "101", "100", "101", "100"])
    m = minutes([("100", "100", "100", "100")] * (4 * 60 + 30))  # veri 04:30'da bitiyor
    f = parse_funding([], "BTCUSDT", scale=10)
    kept = label_events(h, m, f, S, zero_cost(), keep_incomplete=True)
    dropped = label_events(h, m, f, S, zero_cost())
    assert "end_of_data" in kept["exit_reason"].to_list()
    assert "end_of_data" not in dropped["exit_reason"].to_list()
    assert dropped.height < kept.height


# --- limit (maker) giriş ve maker TP ---

LIMIT = ExecutionSettings(
    entry="limit", take_profit="limit", limit_window_minutes=15, limit_offset_bps=D(0)
)


def test_scan_maker_tp_needs_trade_through() -> None:
    touch = arrays([("100", "100", "100", "100"), ("100", "103", "99", "100")])
    out = scan_barriers(
        touch, 0, long=True, stop=9800, tp=10300, deadline_ms=T0_MS + 2 * 60_000, tp_strict=True
    )
    assert out.reason == "end_of_data"  # TP seviyesine dokunmak yetmedi
    through = arrays([("100", "100", "100", "100"), ("100", "103.01", "99", "100")])
    out = scan_barriers(
        through, 0, long=True, stop=9800, tp=10300, deadline_ms=T0_MS + 9 * 60_000, tp_strict=True
    )
    assert (out.reason, out.exit_ref) == ("take_profit", 10300)


def test_limit_entry_fill_and_no_fill_hand_case() -> None:
    h = hourly(["100", "101", "100", "101", "100", "101", "100"])
    flat = ("100", "100", "100", "100")
    m = [flat] * (8 * 60)
    m[5 * 60 + 5] = ("100", "100", "99.9", "100")  # 05:05'te fiyat 100'ün altına iniyor
    df = label_events(
        h,
        minutes(m),
        parse_funding([], "BTCUSDT", scale=10),
        S,
        CostModel(SETTINGS),
        execution=LIMIT,
    )
    ev = df.filter(pl.col("decision_time") == T0 + timedelta(hours=5))
    long = ev.filter(pl.col("direction") == "long").row(0, named=True)
    short = ev.filter(pl.col("direction") == "short").row(0, named=True)
    # Long limit 100 (04:59 kapanışı) → 05:05'te low 99,9 < 100 → 100'den maker dolum.
    assert long["entry_time"] == T0 + timedelta(hours=5, minutes=5)
    assert long["entry_price"] == D(100)
    assert long["exit_reason"] == "timeout"
    assert long["exit_price"] == D("99.97")  # zaman aşımı taker: 3 bps aleyhe
    # brüt −0,0003; komisyon 0,0002 (maker) + 0,0005 × 0,9997 (taker)
    assert long["net_ret"] == D("-0.0003") - D("0.0002") - D("0.0005") * D("0.9997")
    # Short limit 100: high hiç 100'ü kesin geçmiyor → dolum yok, net 0, meta 0.
    assert short["exit_reason"] == "no_fill"
    assert short["net_ret"] == 0 and short["meta_label"] == 0
    assert short["label_end_time"] == T0 + timedelta(hours=5, minutes=15, seconds=2)


def test_scan_intrabar_entry_bar() -> None:
    m = arrays([("101", "103", "99.5", "99.7"), ("99.7",) * 4, ("99.7",) * 4])
    out = scan_barriers(
        m, 0, long=True, stop=9800, tp=10200, deadline_ms=T0_MS + 2 * 60_000, entry_intrabar=True
    )
    assert out.reason == "timeout"  # dolum mumundaki 103 kâr sayılmadı
    m2 = arrays([("101", "103", "97", "99.7"), ("99.7",) * 4])
    out2 = scan_barriers(
        m2, 0, long=True, stop=9800, tp=10200, deadline_ms=T0_MS + 60_000, entry_intrabar=True
    )
    assert (out2.reason, out2.exit_ref, out2.ambiguous) == ("stop", 9800, True)


def test_funding_at_exact_exit_not_counted() -> None:
    m = MinuteArrays.from_frame(minutes([("100", "100", "100", "100")] * 10), 100)
    f = FundingArrays.from_frame(
        parse_funding(
            [{"symbol": "BTCUSDT", "fundingRate": "0.01", "fundingTime": T0_MS + 5 * 60_000}],
            "BTCUSDT",
            scale=10,
        )
    )
    kw = {"entry_ms": T0_MS + 60_000, "direction": 1, "entry_price": D(100)}
    assert _funding_return(f, m, exit_ms=T0_MS + 5 * 60_000, **kw) == 0  # type: ignore[arg-type]
    assert _funding_return(f, m, exit_ms=T0_MS + 6 * 60_000, **kw) == D("-0.01")  # type: ignore[arg-type]


def test_label_prices_match_backtest_tick_rounding() -> None:
    """spec verildiğinde etiket giriş/çıkış fiyatları backtest gibi tick'e aleyhe yuvarlanır."""
    from dtb.engine.instruments import InstrumentSpec  # noqa: PLC0415

    spec = InstrumentSpec(
        symbol="BTCUSDT",
        tick_size=D("0.1"),
        step_size=D("0.001"),
        min_qty=D("0.001"),
        min_notional=D("5"),
    )
    df = scenario_with(spec)
    long = df.filter(
        (pl.col("decision_time") == T0 + timedelta(hours=4)) & (pl.col("direction") == "long")
    ).row(0, named=True)
    # 100 × (1 + 3 bps) = 100,03 → alışta yukarı 100,1; 100 × (1 − 3 bps) = 99,97 → satışta 99,9
    assert long["entry_price"] == D("100.1")
    assert long["exit_price"] == D("99.9")


def scenario_with(spec: object) -> pl.DataFrame:
    h = hourly(["100", "101", "100", "101", "100", "101", "100"])
    m = minutes([("100", "100", "100", "100")] * (8 * 60))
    f = parse_funding([], "BTCUSDT", scale=10)
    return label_events(h, m, f, S, CostModel(SETTINGS), spec=spec)  # type: ignore[arg-type]
