"""DTB 61c636d için bağımsız kontroller. Yalnız sentetik verilerle çalışır.

Projenin kökünden uv run python -m pytest -q -s /dosya/yolu/test_dtb_denetim.py
komutuyla çalıştırın. Raporun işaretlediği hatalarda testler bilerek kırmızı döner.
"""

from datetime import timedelta
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

import polars as pl
import pytest
from tests.engine.helpers import T0, bars, zero_cost
from tests.engine.test_backtest import DS, LIMITS, funding_df, signals
from tests.validation.test_research import VS, ctx, synthetic_events

from dtb.costs.model import CostModel, load_cost_settings
from dtb.engine import backtest as bt
from dtb.engine.execution import ExecutionSettings
from dtb.engine.instruments import load_instruments
from dtb.labeling.triple_barrier import FundingArrays, MinuteArrays, _funding_return
from dtb.validation import research as r
from dtb.validation.folds import outer_folds
from dtb.validation.run_research import chain


def _flat(price):
    return (price,) * 4


SPECS = load_instruments(Path("config/instruments.yaml"))
COST = CostModel(load_cost_settings(Path("config/costs.yaml")))
BASE = bars([_flat("100")] * 65)
SIGNAL = signals(BASE, 2, 0.9)


def _data(sym, candles, funding=None):
    return bt.SymbolData(
        sym, SIGNAL, candles, funding if funding is not None else funding_df([]), SPECS[sym]
    )


def _run(inputs, cost=COST, **kwargs):
    return bt.run_backtest(
        inputs,
        initial_equity=Decimal(10000),
        settings=DS,
        limits=LIMITS,
        cost=cost,
        use_meta=False,
        max_hold=timedelta(minutes=2),
        **kwargs,
    )


def test_future_btc_open_does_not_change_eth_order():
    """01:01 BTC açılışı, 01:00 ETH kararını etkilememeli."""
    original = bt.decide

    def decision_for(price):
        observed = []

        def spy(market, account, **kwargs):
            result = original(market, account, **kwargs)
            if market.symbol == "ETHUSDT":
                observed.append((account.equity, result.intent.qty if result.intent else None))
            return result

        candles = bars([_flat("100")] * 61 + [_flat(price)] * 4)
        with patch.object(bt, "decide", spy):
            _run([_data("BTCUSDT", candles), _data("ETHUSDT", BASE)])
        assert len(observed) == 1
        return observed[0]

    first, second = decision_for("100"), decision_for("101")
    print("ETH kararında (özsermaye, miktar)", first, second)
    assert first == second, "Gelecekteki BTC açılışı ETH kararını değiştirdi"


def test_maker_entry_has_no_unverified_same_bar_profit():
    """Önce 103, sonra 99,5 gerçekleşmiş olabilir. 100 alıştan sonra 102 kesin değil."""
    settings = ExecutionSettings(
        entry="limit", take_profit="limit", limit_window_minutes=15, limit_offset_bps=Decimal(0)
    )
    candles = bars([_flat("100")] * 61 + [("101", "103", "99.5", "99.7")] + [_flat("99.7")] * 3)
    trades = _run([_data("BTCUSDT", candles)], execution=settings).trades
    for tr in trades:
        print(
            "Giriş, çıkış, sonuç, belirsizlik",
            tr.entry.time,
            tr.exit.fill.time,
            tr.exit.reason,
            tr.exit.ambiguous,
        )
        assert not (
            tr.entry.time == tr.exit.fill.time
            and tr.exit.reason.value == "take_profit"
            and not tr.exit.ambiguous
        ), "Limit giriş mumunda olay sırası bilinmeden kesin kâr yazıldı"


def test_funding_consistent_at_exact_exit():
    """Çıkışla eşzamanlı fonlama için tek kural kullanılmalı."""
    funding = funding_df([1], "0.001").with_columns(pl.col("funding_time") + timedelta(minutes=3))
    trade = _run([_data("BTCUSDT", BASE, funding)], cost=zero_cost()).trades[0]
    assert trade.exit.fill.time == T0 + timedelta(hours=1, minutes=3)
    ratio = _funding_return(
        FundingArrays.from_frame(funding),
        MinuteArrays.from_frame(BASE, 10**8),
        entry_ms=int(trade.entry.time.timestamp() * 1000),
        exit_ms=int(trade.exit.fill.time.timestamp() * 1000),
        direction=1,
        entry_price=trade.entry.price,
    )
    expected = ratio * trade.entry.notional
    print("Etiket ve backtest fonlaması", expected, trade.funding)
    assert expected == trade.funding


@pytest.fixture(scope="module")
def overlaps():
    """Projede mevcut sentetik iki sembollü testi, model sonuçlarını değiştirmeden gözle."""
    seen = {"outer": [], "inner": [], "meta": []}
    fold = outer_folds(VS)[0]
    fit, score, meta = r._fit_dir, r._score, r._fit_meta
    records = {}

    def record_fit(rows, *args):
        model = fit(rows, *args)
        if model is not None:
            records[id(model)] = rows
        return model

    def count(key, train, validation):
        cut = validation["decision_time"].min()
        bad = train.filter(pl.col("label_end_time") >= cut)
        seen[key].append(bad.height)

    def check_score(model, rows, *args):
        key = "outer" if rows["decision_time"].min() >= fold.test_start else "inner"
        count(key, records[id(model)], rows)
        return score(model, rows, *args)

    def check_meta(train, calibration, *args):
        count("meta", r._chosen(train, DS), calibration)
        return meta(train, calibration, *args)

    with (
        patch.object(r, "_fit_dir", record_fit),
        patch.object(r, "_score", check_score),
        patch.object(r, "_fit_meta", check_meta),
    ):
        r.fold_signals(synthetic_events(), fold, VS, DS, ctx())
    return seen


@pytest.mark.parametrize("stage", ["outer", "inner", "meta"])
def test_fit_labels_end_before_prediction(overlaps, stage):
    values = overlaps[stage]
    print("Sınırda veya sonrasında biten etiketler", stage, values)
    assert values and max(values) == 0


def test_chaining_independent_folds_is_not_one_account():
    """Bağımsız altı blok matematiksel olarak nasıl birleşiyor? Bu bir kontrol örneğidir."""
    result = chain([dict(fold=i, daily_equity=[10000, 9250]) for i in range(6)], 10000)
    print("Zincirlenmiş düşüş", result["max_drawdown"])
    assert result["max_drawdown"] == pytest.approx(1 - 0.925**6)
