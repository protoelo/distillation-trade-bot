"""1 dakikalık mumlarla market giriş ve stop / take-profit / zaman aşımı çıkışı simülasyonu.

Kurallar (plan Bölüm 03):
- Karar t anında kapanmış 1h mumdan verilir; giriş t + gecikme sonrasında açılan ilk 1m mumun
  açılışındandır. Aynı kapanıştan garantili dolum varsayılmaz.
- Aynı 1m mumda hem stop hem TP görülürse stop önce varsayılır ve olay `ambiguous` işaretlenir.
- Fiyat stop seviyesinin ötesinde açılırsa (gap) dolum referansı açılış fiyatıdır.
- Market dolumlar taker; fiyat spread+kayma×stres kadar aleyhe kaydırılır, tick'e aleyhe yuvarlanır.
- Limit giriş (execution.yaml): fiyat limiti kesin geçerse limit fiyatından maker dolum; pencerede
  dolmazsa NO_FILL. Maker TP: TP seviyesi kesin geçilince seviyeden maker dolum.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal
from enum import StrEnum

import polars as pl

from dtb.contracts.enums import Direction, Side
from dtb.costs.model import CostModel
from dtb.engine.instruments import InstrumentSpec


class RejectReason(StrEnum):
    NO_BAR = "no_bar"
    INVALID_QTY = "invalid_qty"
    BELOW_MIN_QTY = "below_min_qty"
    BELOW_MIN_NOTIONAL = "below_min_notional"
    INVALID_STOP = "invalid_stop"
    NO_FILL = "no_fill"


class ExitReason(StrEnum):
    STOP = "stop"
    TAKE_PROFIT = "take_profit"
    TIMEOUT = "timeout"
    END_OF_DATA = "end_of_data"


@dataclass(frozen=True, slots=True)
class SimFill:
    time: datetime
    side: Side
    qty: Decimal
    reference_price: Decimal
    price: Decimal
    commission: Decimal
    is_maker: bool = False

    @property
    def notional(self) -> Decimal:
        return self.qty * self.price


@dataclass(frozen=True, slots=True)
class Rejected:
    reason: RejectReason
    detail: str


@dataclass(frozen=True, slots=True)
class ExitEvent:
    reason: ExitReason
    fill: SimFill
    ambiguous: bool


def _entry_side(direction: Direction) -> Side:
    if direction is Direction.FLAT:
        raise ValueError("FLAT yön için emir yok")
    return Side.BUY if direction is Direction.LONG else Side.SELL


def _exit_side(direction: Direction) -> Side:
    return Side.SELL if _entry_side(direction) is Side.BUY else Side.BUY


def _fill(
    t: datetime, side: Side, qty: Decimal, ref: Decimal, *, spec: InstrumentSpec, cost: CostModel
) -> SimFill:
    price = spec.round_price_adverse(cost.execution_price(ref, side), side)
    return SimFill(t, side, qty, ref, price, cost.commission(qty * price, is_maker=False))


def simulate_market_entry(
    bars_1m: pl.DataFrame,
    decision_time: datetime,
    direction: Direction,
    qty: Decimal,
    *,
    spec: InstrumentSpec,
    cost: CostModel,
) -> SimFill | Rejected:
    """bars_1m: tek sembol, open_time artan; kolonlar open_time, open (Decimal)."""
    side = _entry_side(direction)
    if not qty.is_finite() or qty <= 0:
        return Rejected(RejectReason.INVALID_QTY, f"qty={qty}")
    q = spec.round_qty_down(qty)
    if q < spec.min_qty:
        return Rejected(RejectReason.BELOW_MIN_QTY, f"{q} < {spec.min_qty}")
    earliest = decision_time + timedelta(milliseconds=cost.latency_ms)
    nxt = bars_1m.filter(pl.col("open_time") >= earliest).head(1)
    if nxt.height == 0:
        return Rejected(RejectReason.NO_BAR, f"{earliest} sonrası mum yok")
    row = nxt.row(0, named=True)
    fill = _fill(row["open_time"], side, q, row["open"], spec=spec, cost=cost)
    if fill.notional < spec.min_notional:
        return Rejected(RejectReason.BELOW_MIN_NOTIONAL, f"{fill.notional} < {spec.min_notional}")
    return fill


def simulate_limit_entry(
    bars_1m: pl.DataFrame,
    decision_time: datetime,
    direction: Direction,
    qty: Decimal,
    *,
    limit_price: Decimal,
    window: timedelta,
    spec: InstrumentSpec,
    cost: CostModel,
) -> SimFill | Rejected:
    """Post-only limit giriş. Emir t + gecikmede borsadadır; [t+gecikme, +pencere) içinde açılan
    mumlarda alışta low < limit (satışta high > limit) ilk görüldüğünde limit fiyatından dolar.
    Limit fiyatı tick'e lehte değil, dolumu zorlaştıran yönde yuvarlanır (alış aşağı, satış yukarı).
    """
    side = _entry_side(direction)
    if not qty.is_finite() or qty <= 0:
        return Rejected(RejectReason.INVALID_QTY, f"qty={qty}")
    q = spec.round_qty_down(qty)
    if q < spec.min_qty:
        return Rejected(RejectReason.BELOW_MIN_QTY, f"{q} < {spec.min_qty}")
    buy = side is Side.BUY
    # round_price_adverse(SELL) aşağı, (BUY) yukarı yuvarlar; limit için ters taraf gerekir.
    px = spec.round_price_adverse(limit_price, Side.SELL if buy else Side.BUY)
    if q * px < spec.min_notional:
        return Rejected(RejectReason.BELOW_MIN_NOTIONAL, f"{q * px} < {spec.min_notional}")
    start = decision_time + timedelta(milliseconds=cost.latency_ms)
    win = bars_1m.filter((pl.col("open_time") >= start) & (pl.col("open_time") < start + window))
    if win.height == 0:
        return Rejected(RejectReason.NO_BAR, f"{start} sonrası mum yok")
    hit = win.filter(pl.col("low") < px) if buy else win.filter(pl.col("high") > px)
    if hit.height == 0:
        return Rejected(RejectReason.NO_FILL, f"{window} içinde dolmadı")
    t = hit["open_time"][0]
    return SimFill(t, side, q, px, px, cost.commission(q * px, is_maker=True), is_maker=True)


def _tp_hit(h: Decimal, lo: Decimal, tp: Decimal | None, *, long: bool, strict: bool) -> bool:
    if tp is None:
        return False
    if strict:
        return bool(h > tp) if long else bool(lo < tp)
    return bool(h >= tp) if long else bool(lo <= tp)


def _tp_fill(  # noqa: PLR0917 — iç yardımcı, tek çağıran simulate_exit
    t: datetime,
    side: Side,
    qty: Decimal,
    tp: Decimal,
    maker: bool,
    spec: InstrumentSpec,
    cost: CostModel,
) -> SimFill:
    if not maker:
        return _fill(t, side, qty, tp, spec=spec, cost=cost)
    px = spec.round_price_adverse(tp, side)
    return SimFill(t, side, qty, tp, px, cost.commission(qty * px, is_maker=True), is_maker=True)


def simulate_exit(
    bars_1m: pl.DataFrame,
    entry: SimFill,
    direction: Direction,
    *,
    stop_price: Decimal,
    take_profit: Decimal | None,
    deadline: datetime,
    spec: InstrumentSpec,
    cost: CostModel,
    maker_take_profit: bool = False,
    entry_intrabar: bool = False,
) -> ExitEvent:
    """Girişten sonra ilk tetiklenen çıkış.

    Market girişte giriş mumu dahil taranır (giriş açılışta olduğu için o mumun high/low'u
    girişten sonradır). Mum içi (limit) girişte `entry_intrabar=True`: dolum mumunda TP sayılmaz,
    stop seviyesinden işlenir (TP de görüldüyse ambiguous).
    Zaman aşımı: open_time >= deadline olan ilk mumun açılışından çıkılır.
    """
    long = direction is Direction.LONG
    if long and not stop_price < entry.reference_price:
        raise ValueError("long stop giriş fiyatının altında olmalı")
    if not long and not stop_price > entry.reference_price:
        raise ValueError("short stop giriş fiyatının üstünde olmalı")
    side = _exit_side(direction)
    window = bars_1m.filter(pl.col("open_time") >= entry.time)
    for row in window.iter_rows(named=True):
        t, o, h, lo = row["open_time"], row["open"], row["high"], row["low"]
        if t >= deadline:
            return ExitEvent(
                ExitReason.TIMEOUT, _fill(t, side, entry.qty, o, spec=spec, cost=cost), False
            )
        stop_hit = lo <= stop_price if long else h >= stop_price
        if entry_intrabar and t == entry.time:
            # Dolum mum içinde: high/low'un dolumdan önce mi sonra mı olduğu bilinmez. TP bu mumda
            # kâr sayılmaz (yalnız işaretlenir); stop ihtiyatla seviyesinden işlenir.
            tp_seen = _tp_hit(h, lo, take_profit, long=long, strict=True)
            if stop_hit:
                fill = _fill(t, side, entry.qty, stop_price, spec=spec, cost=cost)
                return ExitEvent(ExitReason.STOP, fill, ambiguous=tp_seen)
            continue
        # Maker TP'de kuyruk ihtiyatı: seviye kesin geçilmeli.
        tp_hit = _tp_hit(h, lo, take_profit, long=long, strict=maker_take_profit)
        if stop_hit:
            gapped = o <= stop_price if long else o >= stop_price
            ref = o if gapped else stop_price
            fill = _fill(t, side, entry.qty, ref, spec=spec, cost=cost)
            return ExitEvent(ExitReason.STOP, fill, ambiguous=tp_hit)
        if tp_hit and take_profit is not None:
            # TP lehte gap'te bile seviyeden dolar (ihtiyatlı: fazladan kazanç sayılmaz).
            fill = _tp_fill(t, side, entry.qty, take_profit, maker_take_profit, spec, cost)
            return ExitEvent(ExitReason.TAKE_PROFIT, fill, ambiguous=False)
    last = window.tail(1) if window.height else bars_1m.tail(1)
    if last.height == 0:
        raise ValueError("çıkış için mum yok")
    r = last.row(0, named=True)
    return ExitEvent(
        ExitReason.END_OF_DATA,
        _fill(r["open_time"], side, entry.qty, r["close"], spec=spec, cost=cost),
        False,
    )
