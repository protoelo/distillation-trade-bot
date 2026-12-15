from __future__ import annotations

import itertools
from datetime import timedelta
from decimal import Decimal
from pathlib import Path

import polars as pl

from dtb.config import load_settings
from dtb.contracts.enums import Direction
from dtb.costs.model import CostModel
from dtb.engine.backtest import SymbolData, run_backtest
from dtb.engine.decision import load_decision_settings
from dtb.engine.execution import ExecutionSettings
from tests.engine.helpers import SETTINGS, SPEC, T0

D = Decimal
ROOT = Path(__file__).resolve().parents[2]
DS = load_decision_settings(ROOT / "config" / "decision.yaml")
LIMITS = load_settings(ROOT / "config" / "base.yaml").risk


def trend_bars(days: int = 3, step: str = "0.01") -> pl.DataFrame:
    n = days * 1440
    px = [D(100) + D(step) * i for i in range(n)]
    dec = pl.Decimal(38, 10)
    return pl.DataFrame(
        {
            "open_time": [T0 + timedelta(minutes=i) for i in range(n)],
            "open": pl.Series(px, dtype=dec),
            "high": pl.Series([p + D("0.05") for p in px], dtype=dec),
            "low": pl.Series([p - D("0.05") for p in px], dtype=dec),
            "close": pl.Series([p + D(step) for p in px], dtype=dec),
        }
    ).with_columns(pl.col("open_time").dt.cast_time_unit("ms"))


def signals(bars: pl.DataFrame, hours: int, long_score: float) -> pl.DataFrame:
    rows = []
    for h in range(1, hours):
        t = T0 + timedelta(hours=h)
        ref = bars.filter(pl.col("open_time") == t - timedelta(minutes=1))["close"][0]
        rows.append(
            {
                "decision_time": t,
                "score_long": long_score,
                "score_short": 1 - long_score,
                "sigma_1h": 0.01,
                "stop_frac": 0.01,
                "tp_frac": 0.02,
                "reference_price": ref,
            }
        )
    return pl.DataFrame(rows).with_columns(
        pl.col("decision_time").dt.cast_time_unit("ms"),
        pl.col("reference_price").cast(pl.Decimal(38, 10)),
    )


def funding_df(times: list[int], rate: str = "0.0001") -> pl.DataFrame:
    return pl.DataFrame(
        {
            "funding_time": pl.Series(
                [T0 + timedelta(hours=h) for h in times], dtype=pl.Datetime("us", "UTC")
            ),
            "funding_rate": pl.Series([D(rate)] * len(times), dtype=pl.Decimal(38, 10)),
        }
    ).with_columns(pl.col("funding_time").dt.cast_time_unit("ms"))


def run(bars: pl.DataFrame, sig: pl.DataFrame, fund: pl.DataFrame) -> object:
    return run_backtest(
        [SymbolData("BTCUSDT", sig, bars, fund, SPEC)],
        initial_equity=D(10000),
        settings=DS,
        limits=LIMITS,
        cost=CostModel(SETTINGS),
        use_meta=False,
        max_hold=timedelta(hours=24),
    )


def test_uptrend_long_trades_and_accounting_identity() -> None:
    bars = trend_bars()
    res = run(bars, signals(bars, 60, 0.9), funding_df([8, 16, 24, 32, 40, 48]))
    trades = res.trades  # type: ignore[attr-defined]
    assert trades, "en az bir işlem bekleniyordu"
    assert all(tr.direction is Direction.LONG for tr in trades)
    # Pozisyonlar çakışmaz: her giriş önceki çıkıştan sonra.
    for a, b in itertools.pairwise(trades):
        assert b.entry.time >= a.exit.fill.time
    # Muhasebe özdeşliği: son equity = başlangıç + Σ işlem PnL + Σ funding (hepsi kapalıysa).
    eq = res.daily_equity["equity"][-1]  # type: ignore[attr-defined]
    total = sum((tr.pnl + tr.funding for tr in trades), D(0))
    assert abs(D(repr(eq)) - (D(10000) + total)) < D("1e-6")
    # Long, pozitif funding'de öder.
    assert all(tr.funding <= 0 for tr in trades)
    assert any(tr.funding < 0 for tr in trades)


def test_flat_scores_no_trades() -> None:
    bars = trend_bars(1)
    res = run(bars, signals(bars, 20, 0.5), funding_df([8]))
    assert res.trades == []  # type: ignore[attr-defined]
    assert res.skipped["flat_signal"] == 19  # type: ignore[attr-defined]


def test_open_position_blocks_new_entries() -> None:
    bars = trend_bars(1)
    res = run(bars, signals(bars, 20, 0.9), funding_df([]))
    assert res.skipped.get("position_open", 0) > 0  # type: ignore[attr-defined]


def test_funding_between_decision_and_entry_not_charged() -> None:
    """Karar 01:00:00, giriş gecikmeyle 01:01'de; 01:00:00.014'teki funding sayılmaz."""
    bars = trend_bars(days=2)
    sig = signals(bars, 2, 0.9)  # tek karar: T0 + 1h
    fund = pl.DataFrame(
        {
            "funding_time": [T0 + timedelta(hours=1, milliseconds=14)],
            "funding_rate": pl.Series([D("0.01")], dtype=pl.Decimal(38, 10)),
        }
    ).with_columns(pl.col("funding_time").dt.cast_time_unit("ms"))
    res = run(bars, sig, fund)
    trades = res.trades  # type: ignore[attr-defined]
    assert len(trades) == 1
    assert trades[0].entry.time > T0 + timedelta(hours=1)
    assert trades[0].funding == 0


def test_limit_execution_books_maker_entries() -> None:
    bars = trend_bars(days=2)
    res = run_backtest(
        [SymbolData("BTCUSDT", signals(bars, 30, 0.9), bars, funding_df([]), SPEC)],
        initial_equity=D(10000),
        settings=DS,
        limits=LIMITS,
        cost=CostModel(SETTINGS),
        use_meta=False,
        max_hold=timedelta(hours=24),
        execution=ExecutionSettings(
            entry="limit", take_profit="limit", limit_window_minutes=15, limit_offset_bps=D(0)
        ),
    )
    assert res.trades
    for tr in res.trades:
        assert tr.entry.is_maker
        assert tr.entry.price == tr.entry.reference_price


def test_pending_order_reserves_budget_and_hides_future_fill() -> None:
    """Aynı anda iki sembol: ikinci karar ilk emrin dolumunu/komisyonunu görmez, ama bekleyen
    emrin riskini bütçede görür. Gelecekteki mumu değiştirmek ikinci kararı değiştirmez."""
    from dtb.engine import backtest as bt  # noqa: PLC0415

    seen: list[tuple[Decimal, int]] = []
    original = bt.decide  # type: ignore[attr-defined]

    def spy(market, account, **kw):  # type: ignore[no-untyped-def]
        if market.symbol == "ETHUSDT":
            seen.append((account.equity, len(account.exposures)))
        return original(market, account, **kw)

    def run_with(first_open: str) -> tuple[Decimal, int]:
        seen.clear()
        b = trend_bars(days=1)
        b2 = b.with_columns(
            pl.when(pl.col("open_time") == T0 + timedelta(hours=1, minutes=1))
            .then(pl.lit(D(first_open)).cast(pl.Decimal(38, 10)))
            .otherwise(pl.col("open"))
            .alias("open")
        )
        sig = signals(b, 2, 0.9)
        eth = SPEC.model_copy(update={"symbol": "ETHUSDT"})
        import unittest.mock as um  # noqa: PLC0415

        with um.patch.object(bt, "decide", spy):
            run_backtest(
                [
                    SymbolData("BTCUSDT", sig, b2, funding_df([]), SPEC),
                    SymbolData("ETHUSDT", sig, b, funding_df([]), eth),
                ],
                initial_equity=D(10000),
                settings=DS,
                limits=LIMITS,
                cost=CostModel(SETTINGS),
                use_meta=False,
                max_hold=timedelta(hours=24),
            )
        return seen[0]

    a, b = run_with("100.6"), run_with("105")
    assert a == b
    assert a == (D(10000), 1)  # komisyon henüz yok; BTC bekleyen emri bütçede


def test_daily_equity_written_on_exit_day_not_last_decision_day() -> None:
    """Son karardan sonraki günlerde kapanan işlem, kapanış gününün özsermayesine yazılır."""
    bars = trend_bars(days=3)
    res = run_backtest(
        [SymbolData("BTCUSDT", signals(bars, 2, 0.9), bars, funding_df([]), SPEC)],
        initial_equity=D(10000),
        settings=DS,
        limits=LIMITS,
        cost=CostModel(SETTINGS),
        use_meta=False,
        max_hold=timedelta(hours=40),
    )
    tr = res.trades[0]
    dates = res.daily_equity["date"].to_list()
    assert tr.exit.fill.time.date() in dates
    assert dates == sorted(set(dates))
