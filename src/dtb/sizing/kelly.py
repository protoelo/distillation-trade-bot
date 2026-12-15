"""Boyutlandırma: ihtiyatlı Half-Kelly ve sabit risk referansı (plan Bölüm 05).

  f_risk      = 0,5 × max(0, p_alt − (1 − p_alt) / b_alt)
  risk_budget = equity × min(f_risk, işlem_risk_limiti, kalan_portföy_riski)
  notional    = min(risk_budget / d_stress, kalan_notional_limiti, volatilite_tavanı)

f_risk bir KAYIP bütçesidir, pozisyon büyüklüğü değildir; notional'a d_stress ile çevrilir.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum

_HALF = Decimal("0.5")


class SizingReject(StrEnum):
    NO_EDGE = "no_edge"
    INVALID_PROBABILITY = "invalid_probability"
    INVALID_PAYOFF = "invalid_payoff"
    INVALID_DISTANCE = "invalid_distance"
    INVALID_EQUITY = "invalid_equity"
    NO_BUDGET = "no_budget"


class SizingError(ValueError):
    def __init__(self, reason: SizingReject, detail: str) -> None:
        super().__init__(f"{reason.value}: {detail}")
        self.reason = reason


def _finite(x: Decimal) -> bool:
    return x.is_finite()


def half_kelly_fraction(p_low: Decimal, b_low: Decimal) -> Decimal:
    """f_risk = 0,5 × max(0, p − (1 − p)/b). p ∈ (0,1), b > 0; aksi istisna."""
    if not _finite(p_low) or not Decimal(0) < p_low < Decimal(1):
        raise SizingError(SizingReject.INVALID_PROBABILITY, f"p_low={p_low}")
    if not _finite(b_low) or b_low <= 0:
        raise SizingError(SizingReject.INVALID_PAYOFF, f"b_low={b_low}")
    return _HALF * max(Decimal(0), p_low - (1 - p_low) / b_low)


@dataclass(frozen=True, slots=True)
class SizeResult:
    f_risk: Decimal
    risk_fraction: Decimal  # min(f_risk, işlem limiti, kalan portföy riski)
    risk_budget: Decimal  # USDT
    notional: Decimal  # USDT, lot yuvarlamasından önce
    binding: str  # hangi sınır bağladı


def size_position(
    *,
    equity: Decimal,
    f_risk: Decimal,
    trade_risk_limit: Decimal,
    remaining_portfolio_risk: Decimal,
    d_stress: Decimal,
    remaining_notional: Decimal,
    volatility_cap: Decimal,
) -> SizeResult:
    """Risk bütçesinden notional üretir. Geçersiz girdi veya sıfır bütçe istisna verir."""
    if not _finite(equity) or equity <= 0:
        raise SizingError(SizingReject.INVALID_EQUITY, f"equity={equity}")
    if not _finite(d_stress) or d_stress <= 0:
        raise SizingError(SizingReject.INVALID_DISTANCE, f"d_stress={d_stress}")
    for name, v in (
        ("f_risk", f_risk),
        ("trade_risk_limit", trade_risk_limit),
        ("remaining_portfolio_risk", remaining_portfolio_risk),
        ("remaining_notional", remaining_notional),
        ("volatility_cap", volatility_cap),
    ):
        if not _finite(v) or v < 0:
            raise SizingError(SizingReject.NO_BUDGET, f"{name}={v}")
    if f_risk == 0:
        raise SizingError(SizingReject.NO_EDGE, "f_risk = 0")
    fractions = {
        "kelly": f_risk,
        "trade_risk_limit": trade_risk_limit,
        "portfolio_risk": remaining_portfolio_risk,
    }
    risk_binding = min(fractions, key=lambda k: fractions[k])
    risk_fraction = fractions[risk_binding]
    if risk_fraction == 0:
        raise SizingError(SizingReject.NO_BUDGET, f"{risk_binding} = 0")
    risk_budget = equity * risk_fraction
    caps = {
        risk_binding: risk_budget / d_stress,
        "notional_limit": remaining_notional,
        "volatility_cap": volatility_cap,
    }
    binding = min(caps, key=lambda k: caps[k])
    notional = caps[binding]
    if notional == 0:
        raise SizingError(SizingReject.NO_BUDGET, f"{binding} = 0")
    return SizeResult(f_risk, risk_fraction, risk_budget, notional, binding)


def fixed_risk_fraction(trade_risk_limit: Decimal) -> Decimal:
    """Sabit risk kolu (ablation A–E): f_risk doğrudan işlem risk limitidir."""
    if not _finite(trade_risk_limit) or trade_risk_limit <= 0:
        raise SizingError(SizingReject.NO_BUDGET, f"trade_risk_limit={trade_risk_limit}")
    return trade_risk_limit
