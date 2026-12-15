from __future__ import annotations

import inspect
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from dtb.config import load_settings
from dtb.contracts.enums import Direction, Side
from dtb.costs.model import CostModel
from dtb.engine.decision import MarketInputs, NoTrade, decide, load_decision_settings
from dtb.models.meta.decision import Payoff, wilson_lower
from dtb.risk.governor import AccountState, RejectReason
from dtb.sizing.kelly import half_kelly_fraction
from tests.engine.helpers import SETTINGS, SPEC

D = Decimal
ROOT = Path(__file__).resolve().parents[2]
DS = load_decision_settings(ROOT / "config" / "decision.yaml")
LIMITS = load_settings(ROOT / "config" / "base.yaml").risk
COST = CostModel(SETTINGS)
PAY = Payoff(
    n=1000, p_pos=0.5, p_neg=0.5, p_zero=0.0, gain=0.02, loss=0.015, gain_low=0.019, loss_high=0.016
)


def market(**over: Any) -> MarketInputs:
    kw: dict[str, Any] = {
        "symbol": "BTCUSDT",
        "score_long": 0.62,
        "score_short": 0.50,
        "p_meta_long": 0.6,
        "p_meta_short": 0.4,
        "n_calibration": 1000,
        "payoff_long": PAY,
        "payoff_short": PAY,
        "sigma_1h": 0.01,
        "stop_frac": 0.01,
        "reference_price": D(100),
    }
    kw.update(over)
    return MarketInputs(**kw)


def account(**over: Any) -> AccountState:
    kw: dict[str, Any] = {
        "equity": D(1000),
        "peak_equity": D(1000),
        "day_start_equity": D(1000),
        "week_start_equity": D(1000),
    }
    kw.update(over)
    return AccountState(**kw)


def run(m: MarketInputs | None = None, a: AccountState | None = None, **kw: Any) -> Any:
    params: dict[str, Any] = {
        "settings": DS,
        "limits": LIMITS,
        "cost": COST,
        "spec": SPEC,
        "use_meta": False,
    }
    params.update(kw)
    return decide(m or market(), a or account(), **params)


def test_fixed_risk_hand_case() -> None:
    # d_stress = 0,01 + 2 × (0,0005 + 0,0003) + 0,002 = 0,0136
    # bütçe = 1000 × 0,0025 = 2,5 → hedef notional 183,82…; qty = 1,838 (aşağı)
    # stresli risk = 183,8 × 0,0136 = 2,49968 ≤ 2,5; stop = 100 × 0,99 = 99,0
    r = run()
    i = r.intent
    assert i is not None
    assert i.direction is Direction.LONG and i.entry_side is Side.BUY
    assert i.qty == D("1.838")
    assert i.notional == D("183.8")
    assert i.stressed_risk == D("2.49968")
    assert i.stop_price == D("99.0")
    assert i.f_risk == D("0.0025")


def test_short_stop_above() -> None:
    i = run(market(score_long=0.4, score_short=0.7)).intent
    assert i.direction is Direction.SHORT
    assert i.stop_price == D("101.0")


def test_flat() -> None:
    assert run(market(score_long=0.56, score_short=0.53)).no_trade is NoTrade.FLAT_SIGNAL


def test_meta_no_edge() -> None:
    # EV = 0,5 × 0,02 − 0,5 × 0,03 < 0
    pay = replace(PAY, loss=0.03)
    r = run(market(p_meta_long=0.5, payoff_long=pay), use_meta=True)
    assert r.no_trade is NoTrade.NO_EDGE


def test_meta_positive_edge() -> None:
    # EV = 0,6 × 0,02 − 0,4 × 0,015 = 0,006
    r = run(use_meta=True)
    assert r.intent is not None
    assert r.intent.ev == pytest.approx(0.006)


def test_meta_missing() -> None:
    assert run(market(p_meta_long=None), use_meta=True).no_trade is NoTrade.NO_META


def test_kelly_mode() -> None:
    ds = DS.model_copy(update={"sizing": DS.sizing.model_copy(update={"mode": "kelly"})})
    r = run(settings=ds, use_meta=True)
    p_low = wilson_lower(0.6, 1000, DS.ev.z)
    expected = half_kelly_fraction(D(repr(p_low)), D(repr(PAY.b_low)))
    assert r.intent is not None
    assert r.intent.f_risk == expected
    # f_risk işlem limitinden büyük olsa bile notional işlem limitiyle sınırlı.
    assert r.intent.stressed_risk <= D("2.5")


def test_risk_rejected() -> None:
    r = run(a=account(kill_switch=True))
    assert r.no_trade is NoTrade.RISK_REJECTED
    assert r.risk_reasons == (RejectReason.KILL_SWITCH,)


def test_below_min_notional() -> None:
    eq = D(30)
    r = run(a=account(equity=eq, peak_equity=eq, day_start_equity=eq, week_start_equity=eq))
    assert r.no_trade in {NoTrade.BELOW_MIN, NoTrade.SIZING}


@pytest.mark.parametrize(
    "over", [{"sigma_1h": float("nan")}, {"stop_frac": 0.0}, {"reference_price": D(0)}]
)
def test_invalid_inputs(over: dict[str, Any]) -> None:
    assert run(market(**over)).no_trade is NoTrade.INVALID_INPUT


def test_no_mode_branching_in_signature() -> None:
    # Kural 7: decide() çalışma modunu (backtest/testnet/shadow/canlı) bilmez.
    params = set(inspect.signature(decide).parameters)
    assert not params & {"mode", "live", "run_mode", "is_live", "backtest"}
