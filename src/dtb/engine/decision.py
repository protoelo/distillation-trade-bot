"""Ortak karar fonksiyonu decide(): backtest, testnet, shadow ve canlı aynı kodu çalıştırır
(CLAUDE.md kural 7). Moda göre dallanma yoktur; yalnız girdiler (veri) ve çıktının gönderildiği
adaptör değişir. Saf fonksiyon: G/Ç, saat veya rastgelelik yok.

Akış:
 1. Yön: select_direction(skor_long, skor_short) → flat ise emir yok.
 2. (meta açıksa) p = kalibre P(net>0 | yön); EV_net = p₊·G − p₋·L, p₋ = 1 − p − p₀.
    EV_net <= error_margin → emir yok.
 3. d_stress = stop_frac + 2 × (taker_oranı + ters_bps/10⁴) + gap_buffer
 4. f_risk: sabit → işlem_risk_limiti; kelly → 0,5·max(0, p_alt − (1−p_alt)/b_alt),
    p_alt = Wilson(p, n_cal, z), b_alt = payoff.b_low.
 5. Kalan bütçeler Risk Governor'dan; notional = size_position(...); qty lot'a aşağı yuvarlanır.
 6. Risk Governor nihai onayı verir; stop fiyatı borsa tarafı koruma için tick'e yuvarlanır.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from dtb.config.settings import RiskLimits
from dtb.contracts.enums import Direction, Side
from dtb.costs.model import CostModel
from dtb.engine.instruments import InstrumentSpec
from dtb.models.meta.decision import Payoff, ev_net, select_direction, wilson_lower
from dtb.risk.governor import AccountState, OrderIntent, RejectReason, evaluate, remaining_budgets
from dtb.sizing.kelly import SizingError, fixed_risk_fraction, half_kelly_fraction, size_position

_BPS = Decimal(10_000)


class DirectionSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    min_score: Annotated[float, Field(ge=0, le=1)]
    min_margin: Annotated[float, Field(ge=0, le=1)]


class CalibrationSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    method: Literal["platt", "isotonic"]
    n_bins: Annotated[int, Field(ge=2)]


class EvSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    z: Annotated[float, Field(gt=0)]
    min_samples: Annotated[int, Field(ge=1)]
    error_margin: Annotated[float, Field(ge=0)]


class SizingSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    mode: Literal["fixed", "kelly"]
    gap_buffer: Annotated[float, Field(ge=0, lt=1)]
    vol_cap_daily_target: Annotated[float, Field(gt=0, lt=1)]


class DecisionSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    direction: DirectionSettings
    calibration: CalibrationSettings
    ev: EvSettings
    sizing: SizingSettings


def load_decision_settings(path: Path) -> DecisionSettings:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: kök YAML nesnesi bir sözlük olmalı")
    return DecisionSettings.model_validate(raw)


class NoTrade(StrEnum):
    FLAT_SIGNAL = "flat_signal"
    NO_EDGE = "no_edge"
    NO_META = "no_meta"
    SIZING = "sizing"
    BELOW_MIN = "below_min"
    RISK_REJECTED = "risk_rejected"
    INVALID_INPUT = "invalid_input"


@dataclass(frozen=True, slots=True)
class MarketInputs:
    symbol: str
    score_long: float
    score_short: float
    p_meta_long: float | None  # kalibre; meta kapalıysa None
    p_meta_short: float | None
    n_calibration: int  # kalibrasyon örnek sayısı (Wilson için)
    payoff_long: Payoff | None
    payoff_short: Payoff | None
    sigma_1h: float
    stop_frac: float  # giriş fiyatına göre stop mesafesi (kesir)
    reference_price: Decimal  # son kapanış; dolum fiyatı değil


@dataclass(frozen=True, slots=True)
class TradeIntent:
    symbol: str
    direction: Direction
    entry_side: Side
    qty: Decimal
    stop_price: Decimal
    notional: Decimal
    stressed_risk: Decimal
    f_risk: Decimal
    p_meta: float | None
    ev: float | None


@dataclass(frozen=True, slots=True)
class DecisionResult:
    intent: TradeIntent | None
    no_trade: NoTrade | None = None
    detail: str = ""
    risk_reasons: tuple[RejectReason, ...] = ()


def _skip(reason: NoTrade, detail: str = "", rr: tuple[RejectReason, ...] = ()) -> DecisionResult:
    return DecisionResult(None, reason, detail, rr)


def _d(x: float) -> Decimal:
    return Decimal(repr(x))


@dataclass(frozen=True, slots=True)
class _Edge:
    direction: Direction
    p: float | None
    payoff: Payoff | None
    ev: float | None


def _edge(m: MarketInputs, settings: DecisionSettings, use_meta: bool) -> _Edge | DecisionResult:
    direction = select_direction(
        m.score_long,
        m.score_short,
        min_score=settings.direction.min_score,
        min_margin=settings.direction.min_margin,
    )
    if direction is Direction.FLAT:
        return _skip(NoTrade.FLAT_SIGNAL)
    long = direction is Direction.LONG
    p = m.p_meta_long if long else m.p_meta_short
    payoff = m.payoff_long if long else m.payoff_short
    if not use_meta:
        return _Edge(direction, p, payoff, None)
    if p is None or payoff is None or not 0 < p < 1:
        return _skip(NoTrade.NO_META, "meta olasılığı veya payoff yok")
    p_neg = max(0.0, 1.0 - p - payoff.p_zero)
    ev = ev_net(p, p_neg, payoff.gain, payoff.loss)
    if ev <= settings.ev.error_margin:
        return _skip(NoTrade.NO_EDGE, f"EV={ev:.6f}")
    return _Edge(direction, p, payoff, ev)


def _risk_fraction(
    e: _Edge, m: MarketInputs, settings: DecisionSettings, limits: RiskLimits
) -> Decimal | DecisionResult:
    if settings.sizing.mode == "fixed":
        return fixed_risk_fraction(limits.trade_risk)
    if e.p is None or e.payoff is None:
        return _skip(NoTrade.NO_META, "kelly için meta gerekli")
    p_low = wilson_lower(e.p, m.n_calibration, settings.ev.z)
    if p_low <= 0 or e.payoff.b_low <= 0:
        return _skip(NoTrade.NO_EDGE, "ihtiyatlı p/b sıfır")
    return half_kelly_fraction(_d(p_low), _d(e.payoff.b_low))


def _finalize(  # noqa: PLR0917 — iç yardımcı, tek çağıran decide()
    m: MarketInputs,
    edge: _Edge,
    target_notional: Decimal,
    d_stress: Decimal,
    f_risk: Decimal,
    account: AccountState,
    limits: RiskLimits,
    spec: InstrumentSpec,
) -> DecisionResult:
    long = edge.direction is Direction.LONG
    qty = spec.round_qty_down(target_notional / m.reference_price)
    notional = qty * m.reference_price
    if qty < spec.min_qty or notional < spec.min_notional:
        return _skip(NoTrade.BELOW_MIN, f"qty={qty} notional={notional}")
    stressed_risk = notional * d_stress
    verdict = evaluate(
        OrderIntent(
            symbol=m.symbol,
            direction=edge.direction,
            notional=notional,
            stressed_risk=stressed_risk,
            reduce_only=False,
            has_protective_stop=True,
        ),
        account,
        limits,
    )
    if not verdict.approved:
        return _skip(NoTrade.RISK_REJECTED, "", verdict.reasons)
    stop_raw = m.reference_price * (1 - _d(m.stop_frac) if long else 1 + _d(m.stop_frac))
    # Stop tick'e riski artırmayacak yöne yuvarlanır: long stop yukarı, short stop aşağı.
    stop_price = spec.round_price_adverse(stop_raw, Side.BUY if long else Side.SELL)
    return DecisionResult(
        TradeIntent(
            symbol=m.symbol,
            direction=edge.direction,
            entry_side=Side.BUY if long else Side.SELL,
            qty=qty,
            stop_price=stop_price,
            notional=notional,
            stressed_risk=stressed_risk,
            f_risk=f_risk,
            p_meta=edge.p,
            ev=edge.ev,
        )
    )


def decide(
    m: MarketInputs,
    account: AccountState,
    *,
    settings: DecisionSettings,
    limits: RiskLimits,
    cost: CostModel,
    spec: InstrumentSpec,
    use_meta: bool,
) -> DecisionResult:
    valid = (
        math.isfinite(m.sigma_1h)
        and m.sigma_1h > 0
        and math.isfinite(m.stop_frac)
        and 0 < m.stop_frac < 1
        and m.reference_price > 0
    )
    if not valid:
        return _skip(NoTrade.INVALID_INPUT, "sigma/stop/fiyat geçersiz")
    edge = _edge(m, settings, use_meta)
    if isinstance(edge, DecisionResult):
        return edge
    adverse = cost.adverse_bps() / _BPS
    d_stress = _d(m.stop_frac) + 2 * (cost.fee_rate(is_maker=False) + adverse)
    d_stress += _d(settings.sizing.gap_buffer)
    try:
        f_risk = _risk_fraction(edge, m, settings, limits)
        if isinstance(f_risk, DecisionResult):
            return f_risk
        port, same, notional_left = remaining_budgets(account, limits, edge.direction)
        vol_cap = (
            account.equity
            * _d(settings.sizing.vol_cap_daily_target)
            / _d(m.sigma_1h * math.sqrt(24))
        )
        size = size_position(
            equity=account.equity,
            f_risk=f_risk,
            trade_risk_limit=limits.trade_risk,
            remaining_portfolio_risk=min(port, same),
            d_stress=d_stress,
            remaining_notional=notional_left,
            volatility_cap=vol_cap,
        )
    except SizingError as exc:
        return _skip(NoTrade.SIZING, str(exc))

    return _finalize(m, edge, size.notional, d_stress, f_risk, account, limits, spec)
