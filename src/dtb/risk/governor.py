"""Risk Governor: her emir buradan geçer (CLAUDE.md kural 5).

- Reduce-only / risk azaltan emir HİÇBİR limit tarafından engellenmez (kill switch dahil).
- Yeni risk için sırasıyla: kill switch, veri tazeliği, mutabakat, drawdown, günlük/haftalık kayıp,
  koruyucu stop, işlem riski, portföy stresli riski, aynı yön riski, brüt kaldıraç.
- Kayıplar ve drawdown oran olarak equity üzerinden: kayıp = (başlangıç − equity) / başlangıç.
- Bekleyen emirler açık pozisyonlarla birlikte bütçeye dahildir (plan Bölüm 06).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from enum import StrEnum

from dtb.config.settings import RiskLimits
from dtb.contracts.enums import Direction


class RejectReason(StrEnum):
    KILL_SWITCH = "kill_switch"
    STALE_DATA = "stale_data"
    UNRECONCILED = "unreconciled"
    DRAWDOWN_STOP = "drawdown_stop"
    DAILY_LOSS = "daily_loss"
    WEEKLY_LOSS = "weekly_loss"
    NO_PROTECTIVE_STOP = "no_protective_stop"
    TRADE_RISK = "trade_risk"
    PORTFOLIO_RISK = "portfolio_risk"
    SAME_DIRECTION_RISK = "same_direction_risk"
    GROSS_LEVERAGE = "gross_leverage"
    INVALID_INPUT = "invalid_input"


class RiskWarning(StrEnum):
    DRAWDOWN_WARN = "drawdown_warn"


@dataclass(frozen=True, slots=True)
class Exposure:
    """Açık pozisyon veya bekleyen giriş emri."""

    symbol: str
    direction: Direction
    notional: Decimal  # mutlak USDT
    stressed_risk: Decimal  # stop tetiklenirse tahmini kayıp, USDT (maliyet ve tampon dahil)


@dataclass(frozen=True, slots=True)
class AccountState:
    equity: Decimal
    peak_equity: Decimal  # dış nakit hareketlerinden arındırılmış zirve
    day_start_equity: Decimal  # UTC gün başı
    week_start_equity: Decimal  # UTC hafta başı
    exposures: tuple[Exposure, ...] = ()
    kill_switch: bool = False
    data_fresh: bool = True
    reconciled: bool = True
    micro_live: bool = False


@dataclass(frozen=True, slots=True)
class OrderIntent:
    symbol: str
    direction: Direction  # emrin pozisyona etkisi değil, açılacak/arttırılacak yön
    notional: Decimal
    stressed_risk: Decimal
    reduce_only: bool
    has_protective_stop: bool


@dataclass(frozen=True, slots=True)
class Decision:
    approved: bool
    reasons: tuple[RejectReason, ...] = ()
    warnings: tuple[RiskWarning, ...] = field(default_factory=tuple)


def _loss(start: Decimal, equity: Decimal) -> Decimal:
    return (start - equity) / start


def remaining_budgets(
    state: AccountState, limits: RiskLimits, direction: Direction
) -> tuple[Decimal, Decimal, Decimal]:
    """Boyutlandırıcı için kalan (portföy riski oranı, aynı yön riski oranı, notional USDT)."""
    eq = state.equity
    total_risk = sum((e.stressed_risk for e in state.exposures), Decimal(0))
    same_dir = sum(
        (e.stressed_risk for e in state.exposures if e.direction is direction), Decimal(0)
    )
    gross = sum((e.notional for e in state.exposures), Decimal(0))
    lev = limits.micro_live_max_gross_leverage if state.micro_live else limits.max_gross_leverage
    port = max(Decimal(0), limits.portfolio_stressed_open_risk - total_risk / eq)
    same = max(Decimal(0), limits.same_direction_btc_eth_risk - same_dir / eq)
    notional = max(Decimal(0), lev * eq - gross)
    return port, same, notional


def _invalid(order: OrderIntent, state: AccountState) -> bool:
    nums = (state.equity, state.peak_equity, state.day_start_equity, state.week_start_equity)
    return (
        any(not x.is_finite() or x <= 0 for x in nums)
        or not order.notional.is_finite()
        or not order.stressed_risk.is_finite()
        or order.notional <= 0
        or order.stressed_risk <= 0
        or order.direction is Direction.FLAT
    )


def _state_checks(
    state: AccountState, limits: RiskLimits
) -> tuple[list[RejectReason], list[RiskWarning]]:
    reasons: list[RejectReason] = []
    warnings: list[RiskWarning] = []
    flags = (
        (state.kill_switch, RejectReason.KILL_SWITCH),
        (not state.data_fresh, RejectReason.STALE_DATA),
        (not state.reconciled, RejectReason.UNRECONCILED),
    )
    reasons.extend(r for bad, r in flags if bad)
    dd = _loss(state.peak_equity, state.equity)
    if dd >= limits.drawdown_stop:
        reasons.append(RejectReason.DRAWDOWN_STOP)
    elif dd >= limits.drawdown_warn:
        warnings.append(RiskWarning.DRAWDOWN_WARN)
    if _loss(state.day_start_equity, state.equity) >= limits.daily_loss_limit:
        reasons.append(RejectReason.DAILY_LOSS)
    if _loss(state.week_start_equity, state.equity) >= limits.weekly_loss_limit:
        reasons.append(RejectReason.WEEKLY_LOSS)
    return reasons, warnings


def _order_checks(
    order: OrderIntent, state: AccountState, limits: RiskLimits
) -> list[RejectReason]:
    eq = state.equity
    port, same, notional_left = remaining_budgets(state, limits, order.direction)
    checks = (
        (
            limits.require_exchange_stop and not order.has_protective_stop,
            RejectReason.NO_PROTECTIVE_STOP,
        ),
        (order.stressed_risk > limits.trade_risk * eq, RejectReason.TRADE_RISK),
        (order.stressed_risk > port * eq, RejectReason.PORTFOLIO_RISK),
        (order.stressed_risk > same * eq, RejectReason.SAME_DIRECTION_RISK),
        (order.notional > notional_left, RejectReason.GROSS_LEVERAGE),
    )
    return [r for bad, r in checks if bad]


def evaluate(order: OrderIntent, state: AccountState, limits: RiskLimits) -> Decision:
    """Emri onaylar veya tüm ihlal nedenleriyle reddeder."""
    if order.reduce_only:
        # Risk azaltma yolu hiçbir koşulda engellenmez.
        return Decision(True)
    if _invalid(order, state):
        return Decision(False, (RejectReason.INVALID_INPUT,))
    reasons, warnings = _state_checks(state, limits)
    reasons += _order_checks(order, state, limits)
    return Decision(not reasons, tuple(reasons), tuple(warnings))
