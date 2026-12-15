"""Enstrüman filtreleri ve yuvarlama (exchangeInfo PRICE_FILTER / LOT_SIZE / MIN_NOTIONAL)."""

from __future__ import annotations

from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict

from dtb.contracts._types import PosDecimal, Symbol
from dtb.contracts.enums import Side


class InstrumentSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    symbol: Symbol
    tick_size: PosDecimal
    step_size: PosDecimal
    min_qty: PosDecimal
    min_notional: PosDecimal

    def round_qty_down(self, qty: Decimal) -> Decimal:
        """Lot her zaman aşağı yuvarlanır (plan Bölüm 05): risk bütçesi aşılmaz."""
        if qty < 0:
            raise ValueError("qty negatif olamaz")
        return (qty / self.step_size).to_integral_value(rounding=ROUND_FLOOR) * self.step_size

    def round_price_adverse(self, price: Decimal, side: Side) -> Decimal:
        """Simülasyonda fiyat bizim aleyhimize yuvarlanır: alışta yukarı, satışta aşağı."""
        rounding = ROUND_CEILING if side is Side.BUY else ROUND_FLOOR
        return (price / self.tick_size).to_integral_value(rounding=rounding) * self.tick_size


class InstrumentsFile(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    instruments: dict[str, InstrumentSpec]


def load_instruments(path: Path) -> dict[str, InstrumentSpec]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))

    def conv(o: object) -> object:
        if isinstance(o, float):
            return Decimal(repr(o))
        if isinstance(o, dict):
            return {k: conv(v) for k, v in o.items()}
        return o

    parsed = InstrumentsFile.model_validate(conv(raw))
    for key, spec in parsed.instruments.items():
        if key != spec.symbol:
            raise ValueError(f"instruments anahtarı {key} != symbol {spec.symbol}")
    return parsed.instruments
