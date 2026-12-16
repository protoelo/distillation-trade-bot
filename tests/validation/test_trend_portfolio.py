"""Trend v4 + bot karar/risk katmanı: boyutlandırma decide() ile, Governor reddi, reduce-only çıkış.

Ayarlar gerçek config dosyalarından (base, decision, costs, instruments) okunur; el hesapları bu
değerlerle yapılmıştır: taker 0,0005, aleyhe 1,5 bps, gap_buffer 0,002, işlem riski 0,0025.
Giriş kapanış 100, 4h ATR 1 → stop_frac = 2·1/100 = 0,02
d_stress = 0,02 + 2·(0,0005 + 0,00015) + 0,002 = 0,0233
notional = 10 000·0,0025 / 0,0233 = 1 072,96 → qty = 10,7296 → lot 0,001'e aşağı: 10,729
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import polars as pl
import pytest

from dtb.config.settings import RiskLimits, load_settings
from dtb.costs.model import CostModel, load_cost_settings
from dtb.engine.decision import load_decision_settings
from dtb.engine.instruments import load_instruments
from dtb.validation.trend_portfolio import (
    PortfolioResult,
    SymbolFeed,
    simulate_portfolio,
    without_loss_limits,
)
from dtb.validation.trend_v4 import TrendV4Settings

ROOT = Path(__file__).resolve().parents[2]
CFG = ROOT / "config"
T0 = datetime(2024, 1, 1, tzinfo=UTC)
BASE = load_settings(CFG / "base.yaml").risk
DS = load_decision_settings(CFG / "decision.yaml")
COST = CostModel(load_cost_settings(CFG / "costs.yaml"))
SPECS = load_instruments(CFG / "instruments.yaml")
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
Row = tuple[float, float, float, float, bool, bool]  # open, high, low, close, long, short


def feed(sym: str, rows: list[Row]) -> SymbolFeed:
    o, h, lo, c, ls, ss = (list(x) for x in zip(*rows, strict=True))
    n = len(rows)
    sig = pl.DataFrame(
        {
            "open": pl.Series(o, dtype=pl.Float64),
            "high": pl.Series(h, dtype=pl.Float64),
            "low": pl.Series(lo, dtype=pl.Float64),
            "close": pl.Series(c, dtype=pl.Float64),
            "atr": pl.Series([1.0] * n, dtype=pl.Float64),
            "sigma": pl.Series([0.01] * n, dtype=pl.Float64),
            "long_sig": ls,
            "short_sig": ss,
            "available_at": [T0 + timedelta(hours=4 * (i + 1)) for i in range(n)],
        }
    ).with_columns(pl.col("available_at").dt.cast_time_unit("ms"))
    return SymbolFeed(sym, sig, NO_FUNDING, SPECS[sym])


def run(feeds: list[SymbolFeed], limits: RiskLimits = BASE) -> PortfolioResult:
    return simulate_portfolio(
        feeds, S, 4, decision=DS, limits=limits, cost=COST, initial_equity=10_000.0
    )


def test_config_values_match_hand_calc_assumptions() -> None:
    assert COST.fee_rate(is_maker=False) == Decimal("0.0005")
    assert COST.adverse_bps() == Decimal("1.5")
    assert DS.sizing.gap_buffer == pytest.approx(0.002)
    assert BASE.trade_risk == Decimal("0.0025")


def test_entry_sized_by_decide_and_stop_from_intent() -> None:
    f = feed("BTCUSDT", [(100, 100, 99, 100, True, False), (100, 100.5, 99.5, 100, False, False)])
    r = run([f])
    assert r.open_positions == {"BTCUSDT": 1}
    assert r.trades == []
    # Stop 98'e değmedi; equity = 10 000 − giriş ücreti + gerçekleşmemiş (100 − giriş dolumu)
    entry = 100 * (1 + 0.00015)
    expected = 10_000 - 10.729 * entry * 0.0005 + 10.729 * (100 - entry)
    assert r.equity[-1] == pytest.approx(expected)


def test_stop_exit_and_qty_hand_calc() -> None:
    f = feed("BTCUSDT", [(100, 100, 99, 100, True, False), (99, 99.5, 97, 97.5, False, False)])
    (t,) = run([f]).trades
    assert t.qty == pytest.approx(10.729)
    assert t.reason == "stop"
    assert t.exit_price == pytest.approx(98.0 * (1 - 0.00015))


def test_drawdown_stop_blocks_entries_but_reverse_close_still_runs() -> None:
    tight = BASE.model_copy(
        update={"drawdown_warn": Decimal("0.0005"), "drawdown_stop": Decimal("0.001")}
    )
    f = feed(
        "BTCUSDT",
        [
            (100, 100, 99, 100, True, False),
            (99.5, 99.6, 98.9, 99, False, True),  # zarar ≈ %0,12 > %0,1: short reddedilir
        ],
    )
    r = run([f], tight)
    (t,) = r.trades
    assert t.reason == "reverse"  # risk azaltan kapanış engellenmedi
    assert r.open_positions == {}
    assert r.halted_at == T0 + timedelta(hours=8)
    assert r.skips.get("risk:drawdown_stop") == 1


def test_same_direction_budget_shared_across_symbols() -> None:
    lim = BASE.model_copy(update={"same_direction_btc_eth_risk": Decimal("0.003")})
    rows: list[Row] = [(100, 100, 99, 100, True, False), (100, 100.5, 99.5, 100, False, False)]
    r = run([feed("BTCUSDT", rows), feed("ETHUSDT", rows)], lim)
    assert r.open_positions == {"BTCUSDT": 1, "ETHUSDT": 1}
    # İkinci (ETH) kalan aynı yön bütçesiyle boyutlanır:
    # (0,003·E − BTC riski) / 0,0233 / 100, BTC riski = 10,729·2 + 1 072,9·0,0033 ≈ 24,999
    r2 = run(
        [
            feed("BTCUSDT", rows),
            feed("ETHUSDT", [(*rows[0][:4], True, False), (100, 100, 97, 97.5, False, False)]),
        ],
        lim,
    )
    eth = next(t for t in r2.trades if t.symbol == "ETHUSDT")
    assert eth.qty == pytest.approx(2.145, abs=0.001)


def test_without_loss_limits_changes_only_loss_limits() -> None:
    off = without_loss_limits(BASE)
    assert off.trade_risk == BASE.trade_risk
    assert off.same_direction_btc_eth_risk == BASE.same_direction_btc_eth_risk
    assert off.max_gross_leverage == BASE.max_gross_leverage
    assert off.drawdown_stop > BASE.drawdown_stop
    assert off.daily_loss_limit > BASE.daily_loss_limit
