from __future__ import annotations

from decimal import Decimal

import pytest

from dtb.sizing.kelly import (
    SizingError,
    SizingReject,
    fixed_risk_fraction,
    half_kelly_fraction,
    size_position,
)

D = Decimal


def test_plan_kelly_example() -> None:
    # Plan Bölüm 05: p_alt = 0,58, b_alt = 1,50 → f_risk = 0,5 × (0,58 − 0,42/1,5) = 0,15
    assert half_kelly_fraction(D("0.58"), D("1.50")) == D("0.15")


def test_no_edge_is_zero() -> None:
    # 0,4 − 0,6/1 < 0 → 0
    assert half_kelly_fraction(D("0.4"), D(1)) == 0


@pytest.mark.parametrize("p", ["0", "1", "1.2", "-0.1", "NaN"])
def test_invalid_probability(p: str) -> None:
    with pytest.raises(SizingError) as ei:
        half_kelly_fraction(D(p), D(1))
    assert ei.value.reason is SizingReject.INVALID_PROBABILITY


@pytest.mark.parametrize("b", ["0", "-1", "Infinity"])
def test_invalid_payoff(b: str) -> None:
    with pytest.raises(SizingError) as ei:
        half_kelly_fraction(D("0.6"), D(b))
    assert ei.value.reason is SizingReject.INVALID_PAYOFF


def base(**over: Decimal) -> dict[str, Decimal]:
    kw = {
        "equity": D(1000),
        "f_risk": D("0.15"),
        "trade_risk_limit": D("0.0025"),
        "remaining_portfolio_risk": D("0.0075"),
        "d_stress": D("0.0125"),
        "remaining_notional": D(2000),
        "volatility_cap": D(10000),
    }
    kw.update(over)
    return kw


def test_plan_sizing_example() -> None:
    # Plan Bölüm 05 tablosu: 1000 × 0,25% = 2,50 USDT; 2,50 / 0,0125 = 200 USDT
    r = size_position(**base())
    assert r.risk_fraction == D("0.0025")
    assert r.risk_budget == D("2.5")
    assert r.notional == D(200)
    assert r.binding == "trade_risk_limit"


def test_kelly_binds_when_smaller() -> None:
    r = size_position(**base(f_risk=D("0.001")))
    assert r.binding == "kelly"
    assert r.notional == D(80)  # 1000 × 0,001 / 0,0125


def test_portfolio_binds() -> None:
    r = size_position(**base(remaining_portfolio_risk=D("0.001")))
    assert r.binding == "portfolio_risk"
    assert r.notional == D(80)


def test_notional_cap_binds() -> None:
    r = size_position(**base(remaining_notional=D(150)))
    assert r.binding == "notional_limit"
    assert r.notional == D(150)


def test_vol_cap_binds() -> None:
    assert size_position(**base(volatility_cap=D(120))).binding == "volatility_cap"


@pytest.mark.parametrize(
    ("over", "reason"),
    [
        ({"d_stress": D(0)}, SizingReject.INVALID_DISTANCE),
        ({"d_stress": D(-1)}, SizingReject.INVALID_DISTANCE),
        ({"d_stress": D("NaN")}, SizingReject.INVALID_DISTANCE),
        ({"equity": D(0)}, SizingReject.INVALID_EQUITY),
        ({"f_risk": D(0)}, SizingReject.NO_EDGE),
        ({"remaining_portfolio_risk": D(0)}, SizingReject.NO_BUDGET),
        ({"remaining_notional": D(0)}, SizingReject.NO_BUDGET),
        ({"volatility_cap": D(-1)}, SizingReject.NO_BUDGET),
    ],
)
def test_rejections(over: dict[str, Decimal], reason: SizingReject) -> None:
    with pytest.raises(SizingError) as ei:
        size_position(**base(**over))
    assert ei.value.reason is reason


def test_fixed_risk() -> None:
    assert fixed_risk_fraction(D("0.0025")) == D("0.0025")
    with pytest.raises(SizingError):
        fixed_risk_fraction(D(0))
