"""Bar, Signal, Order, Fill, Position sözleşmeleri.

ORTAK alan: iki kişinin onayı olmadan değiştirilmez (CLAUDE.md).
"""

from __future__ import annotations

from decimal import Decimal
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from dtb.contracts._types import (
    FiniteDecimal,
    NonNegDecimal,
    PosDecimal,
    Symbol,
    UtcDatetime,
)
from dtb.contracts.enums import Direction, Interval, OrderType, Side

_PROB_SUM_TOL = Decimal("1e-6")


class _Contract(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=False)


class Bar(_Contract):
    """Tek OHLCV mumu. `available_at`: verinin karar için kullanılabilir olduğu ilk an."""

    symbol: Symbol
    interval: Interval
    open_time: UtcDatetime
    close_time: UtcDatetime
    available_at: UtcDatetime
    open: PosDecimal
    high: PosDecimal
    low: PosDecimal
    close: PosDecimal
    volume: NonNegDecimal
    is_closed: bool

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.close_time <= self.open_time:
            raise ValueError("close_time > open_time olmalı")
        if self.available_at < self.close_time:
            raise ValueError("available_at, close_time'dan önce olamaz (gelecek sızıntısı)")
        if self.high < max(self.open, self.close, self.low):
            raise ValueError("high, open/close/low'dan küçük olamaz")
        if self.low > min(self.open, self.close):
            raise ValueError("low, open/close'dan büyük olamaz")
        return self

    def usable_at(self, t: UtcDatetime) -> bool:
        """Karar anı t'de bu mum kullanılabilir mi: kapanmış ve available_at <= t."""
        return self.is_closed and self.available_at <= t


Probability = Annotated[FiniteDecimal, Field(ge=0, le=1)]


class Signal(_Contract):
    """Karar hattının çıktısı. FLAT için p_meta/ev_net boş olabilir."""

    ts: UtcDatetime
    symbol: Symbol
    direction: Direction
    regime_probs: tuple[Probability, ...]
    p_meta: Probability | None = None
    ev_net: FiniteDecimal | None = None
    model_version: str = Field(min_length=1)
    config_hash: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def _check(self) -> Self:
        if not self.regime_probs:
            raise ValueError("regime_probs boş olamaz")
        total = sum(self.regime_probs, Decimal(0))
        if abs(total - Decimal(1)) > _PROB_SUM_TOL:
            raise ValueError(f"regime_probs toplamı 1 olmalı (toplam={total})")
        if self.direction is not Direction.FLAT and (self.p_meta is None or self.ev_net is None):
            raise ValueError("long/short sinyalde p_meta ve ev_net zorunlu")
        return self


class Order(_Contract):
    """Borsaya gidecek emir. client_order_id kalıcıdır; belirsiz cevapta sorgu anahtarıdır."""

    client_order_id: str = Field(pattern=r"^[A-Za-z0-9._:-]{1,36}$")
    symbol: Symbol
    side: Side
    type: OrderType
    qty: PosDecimal
    price: PosDecimal | None = None
    stop_price: PosDecimal | None = None
    reduce_only: bool
    created_at: UtcDatetime

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.type is OrderType.LIMIT and self.price is None:
            raise ValueError("LIMIT emirde price zorunlu")
        if self.type is not OrderType.LIMIT and self.price is not None:
            raise ValueError("price yalnızca LIMIT emirde verilir")
        if self.type is OrderType.STOP_MARKET and self.stop_price is None:
            raise ValueError("STOP_MARKET emirde stop_price zorunlu")
        if self.type is not OrderType.STOP_MARKET and self.stop_price is not None:
            raise ValueError("stop_price yalnızca STOP_MARKET emirde verilir")
        return self


class Fill(_Contract):
    """Gerçekleşen (veya simüle edilen) tek dolum."""

    client_order_id: str = Field(min_length=1)
    trade_id: str = Field(min_length=1)
    symbol: Symbol
    side: Side
    ts: UtcDatetime
    price: PosDecimal
    qty: PosDecimal
    commission: NonNegDecimal
    commission_asset: str = Field(min_length=1)
    is_maker: bool


class Position(_Contract):
    """Sembol bazında net pozisyon. qty işaretli: + long, - short, 0 flat."""

    symbol: Symbol
    qty: FiniteDecimal
    entry_price: NonNegDecimal
    isolated_margin: NonNegDecimal
    updated_at: UtcDatetime

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.qty == 0 and self.entry_price != 0:
            raise ValueError("flat pozisyonda entry_price 0 olmalı")
        if self.qty != 0 and self.entry_price == 0:
            raise ValueError("açık pozisyonda entry_price > 0 olmalı")
        return self

    @property
    def direction(self) -> Direction:
        if self.qty > 0:
            return Direction.LONG
        if self.qty < 0:
            return Direction.SHORT
        return Direction.FLAT
