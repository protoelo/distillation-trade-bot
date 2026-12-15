from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from dtb.config import RiskLimits, load_settings
from dtb.contracts.enums import Direction
from dtb.risk.governor import (
    AccountState,
    Exposure,
    OrderIntent,
    RejectReason,
    RiskWarning,
    evaluate,
    remaining_budgets,
)

D = Decimal
ROOT = Path(__file__).resolve().parents[2]
LONG, SHORT = Direction.LONG, Direction.SHORT


@pytest.fixture(scope="module")
def limits() -> RiskLimits:
    return load_settings(ROOT / "config" / "base.yaml").risk


def state(**over: Any) -> AccountState:
    kw: dict[str, Any] = {
        "equity": D(1000),
        "peak_equity": D(1000),
        "day_start_equity": D(1000),
        "week_start_equity": D(1000),
    }
    kw.update(over)
    return AccountState(**kw)


def order(**over: Any) -> OrderIntent:
    kw: dict[str, Any] = {
        "symbol": "BTCUSDT",
        "direction": LONG,
        "notional": D(200),
        "stressed_risk": D("2.5"),
        "reduce_only": False,
        "has_protective_stop": True,
    }
    kw.update(over)
    return OrderIntent(**kw)


def reasons(lim: RiskLimits, o: OrderIntent, s: AccountState) -> tuple[RejectReason, ...]:
    return evaluate(o, s, lim).reasons


def test_plan_example_approved(limits: RiskLimits) -> None:
    # 1000 USDT, risk 2,5 (= %0,25), notional 200 → tüm limitler içinde
    d = evaluate(order(), state(), limits)
    assert d.approved and d.reasons == ()


def test_trade_risk(limits: RiskLimits) -> None:
    assert reasons(limits, order(stressed_risk=D("2.51")), state()) == (RejectReason.TRADE_RISK,)


def test_same_direction(limits: RiskLimits) -> None:
    # Açık long riskler 2,5 + 2,5 = %0,50 → yeni long yok; short için aynı yön bütçesi boş değil.
    ex = (
        Exposure("BTCUSDT", LONG, D(200), D("2.5")),
        Exposure("ETHUSDT", LONG, D(200), D("2.5")),
    )
    assert reasons(limits, order(), state(exposures=ex)) == (RejectReason.SAME_DIRECTION_RISK,)
    assert evaluate(order(direction=SHORT), state(exposures=ex), limits).approved


def test_portfolio_risk(limits: RiskLimits) -> None:
    # Toplam açık risk 2,5 + 2,5 + 2,5 = 7,5 (= %0,75) → yeni risk yok.
    ex = (
        Exposure("BTCUSDT", LONG, D(200), D("2.5")),
        Exposure("ETHUSDT", SHORT, D(200), D("2.5")),
        Exposure("ETHUSDT", SHORT, D(100), D("2.5")),
    )
    r = reasons(limits, order(), state(exposures=ex))
    assert RejectReason.PORTFOLIO_RISK in r


def test_pending_orders_count(limits: RiskLimits) -> None:
    # Bekleyen emir de Exposure olarak sayılır: 1900 + 200 > 2 × 1000
    ex = (Exposure("ETHUSDT", SHORT, D(1900), D("0.1")),)
    assert reasons(limits, order(), state(exposures=ex)) == (RejectReason.GROSS_LEVERAGE,)


def test_micro_live_leverage(limits: RiskLimits) -> None:
    ex = (Exposure("ETHUSDT", SHORT, D(900), D("0.1")),)
    assert evaluate(order(), state(exposures=ex), limits).approved
    r = reasons(limits, order(), state(exposures=ex, micro_live=True))
    assert r == (RejectReason.GROSS_LEVERAGE,)


def test_drawdown_stop(limits: RiskLimits) -> None:
    s = state(equity=D(900), day_start_equity=D(900), week_start_equity=D(900))
    assert reasons(limits, order(stressed_risk=D(2)), s) == (RejectReason.DRAWDOWN_STOP,)


def test_drawdown_warn_only(limits: RiskLimits) -> None:
    s = state(equity=D(950), day_start_equity=D(950), week_start_equity=D(950))
    d = evaluate(order(stressed_risk=D(2)), s, limits)
    assert d.approved
    assert d.warnings == (RiskWarning.DRAWDOWN_WARN,)


def test_daily_loss_boundary(limits: RiskLimits) -> None:
    # (1000 − 985)/1000 = %1,5 → dur; 986 → devam
    s = state(equity=D(985), peak_equity=D(985), week_start_equity=D(985))
    assert reasons(limits, order(stressed_risk=D(2)), s) == (RejectReason.DAILY_LOSS,)
    s2 = state(equity=D(986), peak_equity=D(986), week_start_equity=D(986))
    assert evaluate(order(stressed_risk=D(2)), s2, limits).approved


def test_weekly_loss(limits: RiskLimits) -> None:
    s = state(equity=D(960), peak_equity=D(960), day_start_equity=D(960))
    assert reasons(limits, order(stressed_risk=D(2)), s) == (RejectReason.WEEKLY_LOSS,)


@pytest.mark.parametrize(
    ("flag", "reason"),
    [
        ({"kill_switch": True}, RejectReason.KILL_SWITCH),
        ({"data_fresh": False}, RejectReason.STALE_DATA),
        ({"reconciled": False}, RejectReason.UNRECONCILED),
    ],
)
def test_state_flags(limits: RiskLimits, flag: dict[str, bool], reason: RejectReason) -> None:
    assert reasons(limits, order(), state(**flag)) == (reason,)


def test_no_protective_stop(limits: RiskLimits) -> None:
    r = reasons(limits, order(has_protective_stop=False), state())
    assert r == (RejectReason.NO_PROTECTIVE_STOP,)


def test_reduce_only_never_blocked(limits: RiskLimits) -> None:
    # Kill switch, drawdown durdurma, bayat veri ve mutabakatsızlık aynı anda olsa bile.
    s = state(
        equity=D(800),
        kill_switch=True,
        data_fresh=False,
        reconciled=False,
        exposures=(Exposure("BTCUSDT", LONG, D(5000), D(100)),),
    )
    d = evaluate(order(reduce_only=True, has_protective_stop=False, notional=D(5000)), s, limits)
    assert d.approved


def test_all_reasons_reported(limits: RiskLimits) -> None:
    r = reasons(limits, order(has_protective_stop=False), state(kill_switch=True))
    assert r == (RejectReason.KILL_SWITCH, RejectReason.NO_PROTECTIVE_STOP)


@pytest.mark.parametrize(
    "o",
    [
        {"notional": D("NaN")},
        {"stressed_risk": D(0)},
        {"notional": D(-1)},
        {"direction": Direction.FLAT},
    ],
)
def test_invalid_input(limits: RiskLimits, o: dict[str, Any]) -> None:
    assert reasons(limits, order(**o), state()) == (RejectReason.INVALID_INPUT,)


def test_invalid_equity(limits: RiskLimits) -> None:
    assert reasons(limits, order(), state(equity=D(0))) == (RejectReason.INVALID_INPUT,)


def test_remaining_budgets(limits: RiskLimits) -> None:
    ex = (Exposure("BTCUSDT", LONG, D(500), D(2)),)
    port, same, notional = remaining_budgets(state(exposures=ex), limits, LONG)
    assert port == D("0.0055")  # 0,0075 − 2/1000
    assert same == D("0.003")  # 0,005 − 2/1000
    assert notional == D(1500)  # 2 × 1000 − 500
