"""Muhasebe defteri: nakit (cüzdan bakiyesi), pozisyon, gerçekleşen PnL, komisyon, funding.

Tek marj varlığı USDT. Tüm hesaplar Decimal.
  gerçekleşen PnL (kapanan miktar q) = (fiyat − ort_giriş) × q × yön   (yön: long +1, short −1)
  equity = nakit + Σ qty × (mark − ort_giriş)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from enum import StrEnum

from dtb.contracts.enums import Side
from dtb.contracts.models import Fill, Position
from dtb.costs.model import funding_cashflow


class EntryKind(StrEnum):
    DEPOSIT = "deposit"
    REALIZED_PNL = "realized_pnl"
    COMMISSION = "commission"
    FUNDING = "funding"


@dataclass(frozen=True, slots=True)
class JournalEntry:
    time: datetime
    kind: EntryKind
    symbol: str | None
    amount: Decimal  # nakde etkisi (+ giriş, − çıkış)
    ref: str


@dataclass(slots=True)
class _Pos:
    qty: Decimal = Decimal(0)
    avg: Decimal = Decimal(0)


@dataclass
class Ledger:
    quote_asset: str = "USDT"
    cash: Decimal = Decimal(0)
    journal: list[JournalEntry] = field(default_factory=list)
    _pos: dict[str, _Pos] = field(default_factory=dict)
    _seen_trades: set[tuple[str, str]] = field(default_factory=set)

    def _post(self, e: JournalEntry) -> None:
        self.cash += e.amount
        self.journal.append(e)

    def deposit(self, t: datetime, amount: Decimal, ref: str = "initial") -> None:
        if amount <= 0:
            raise ValueError("yatırım > 0 olmalı")
        self._post(JournalEntry(t, EntryKind.DEPOSIT, None, amount, ref))

    def position(self, symbol: str) -> tuple[Decimal, Decimal]:
        p = self._pos.get(symbol, _Pos())
        return p.qty, p.avg

    def apply_fill(self, fill: Fill) -> Decimal:
        """Dolumu işler; gerçekleşen PnL'i döndürür. Aynı trade_id ikinci kez işlenmez."""
        key = (fill.symbol, fill.trade_id)
        if key in self._seen_trades:
            raise ValueError(f"trade {fill.trade_id} zaten işlendi")
        if fill.commission_asset != self.quote_asset:
            raise ValueError(f"komisyon varlığı {fill.commission_asset} desteklenmiyor")
        self._seen_trades.add(key)
        p = self._pos.setdefault(fill.symbol, _Pos())
        signed = fill.qty if fill.side is Side.BUY else -fill.qty
        realized = Decimal(0)
        if p.qty == 0 or (p.qty > 0) == (signed > 0):
            new_qty = p.qty + signed
            p.avg = (p.avg * abs(p.qty) + fill.price * fill.qty) / abs(new_qty)
            p.qty = new_qty
        else:
            closed = min(abs(p.qty), fill.qty)
            direction = Decimal(1) if p.qty > 0 else Decimal(-1)
            realized = (fill.price - p.avg) * closed * direction
            remaining = fill.qty - closed
            if remaining == 0:
                p.qty += signed
                if p.qty == 0:
                    p.avg = Decimal(0)
            else:  # yön değişimi: kalan miktarla ters pozisyon açılır
                p.qty = remaining if signed > 0 else -remaining
                p.avg = fill.price
        if realized:
            self._post(
                JournalEntry(fill.ts, EntryKind.REALIZED_PNL, fill.symbol, realized, fill.trade_id)
            )
        if fill.commission:
            self._post(
                JournalEntry(
                    fill.ts, EntryKind.COMMISSION, fill.symbol, -fill.commission, fill.trade_id
                )
            )
        return realized

    def apply_funding(
        self, t: datetime, symbol: str, mark_price: Decimal, rate: Decimal, ref: str
    ) -> Decimal:
        qty, _ = self.position(symbol)
        if qty == 0:
            return Decimal(0)
        amount = funding_cashflow(qty, mark_price, rate)
        self._post(JournalEntry(t, EntryKind.FUNDING, symbol, amount, ref))
        return amount

    def unrealized(self, marks: dict[str, Decimal]) -> Decimal:
        total = Decimal(0)
        for sym, p in self._pos.items():
            if p.qty == 0:
                continue
            if sym not in marks:
                raise KeyError(f"{sym} için mark fiyatı yok")
            total += p.qty * (marks[sym] - p.avg)
        return total

    def equity(self, marks: dict[str, Decimal]) -> Decimal:
        return self.cash + self.unrealized(marks)

    def total(self, kind: EntryKind) -> Decimal:
        return sum((e.amount for e in self.journal if e.kind is kind), Decimal(0))

    def snapshot(self, symbol: str, t: datetime) -> Position:
        qty, avg = self.position(symbol)
        return Position(
            symbol=symbol, qty=qty, entry_price=avg, isolated_margin=Decimal(0), updated_at=t
        )
