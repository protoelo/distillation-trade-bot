"""Maliyet modeli: komisyon, spread+kayma ve funding nakit akışı.

Stres çarpanı (1, 1.5, 2) komisyon, spread ve kaymaya uygulanır; funding gerçek veridir, çarpılmaz.
"""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Annotated

import yaml
from pydantic import BaseModel, ConfigDict, Field

from dtb.contracts._types import FiniteDecimal
from dtb.contracts.enums import Side

_BPS = Decimal(10_000)

FeeRate = Annotated[FiniteDecimal, Field(ge=0, lt=Decimal("0.01"))]
Bps = Annotated[FiniteDecimal, Field(ge=0, le=1000)]


class CostConfigMissingError(RuntimeError):
    """Komisyon oranları config'te boş."""


class CostSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    maker_fee: FeeRate | None
    taker_fee: FeeRate | None
    half_spread_bps: Bps
    slippage_bps: Bps
    latency_ms: Annotated[int, Field(ge=0)]
    stress_multipliers: tuple[Annotated[FiniteDecimal, Field(ge=1)], ...] = Field(min_length=1)


def _to_decimal_tree(obj: object) -> object:
    # YAML float'ları ikili yuvarlama taşımasın diye metin gösterimi üzerinden Decimal'e çevrilir.
    if isinstance(obj, float):
        return Decimal(repr(obj))
    if isinstance(obj, list):
        return [_to_decimal_tree(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _to_decimal_tree(v) for k, v in obj.items()}
    return obj


def load_cost_settings(path: Path) -> CostSettings:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: kök YAML nesnesi bir sözlük olmalı")
    return CostSettings.model_validate(_to_decimal_tree(raw))


class CostModel:
    """Belirli bir stres çarpanında maliyet hesapları."""

    def __init__(self, settings: CostSettings, stress: Decimal = Decimal(1)) -> None:
        if settings.maker_fee is None or settings.taker_fee is None:
            raise CostConfigMissingError("maker_fee/taker_fee config/costs.yaml içinde boş")
        if not stress.is_finite() or stress < 1:
            raise ValueError("stress >= 1 olmalı")
        self.settings = settings
        self.stress = stress
        self._maker = settings.maker_fee
        self._taker = settings.taker_fee

    @property
    def latency_ms(self) -> int:
        return self.settings.latency_ms

    def fee_rate(self, *, is_maker: bool) -> Decimal:
        return (self._maker if is_maker else self._taker) * self.stress

    def commission(self, notional: Decimal, *, is_maker: bool) -> Decimal:
        """komisyon = |notional| × oran × stres."""
        if notional < 0:
            raise ValueError("notional negatif olamaz")
        return notional * self.fee_rate(is_maker=is_maker)

    def adverse_bps(self) -> Decimal:
        """Tek yön ters fiyat etkisi (bps) = (yarım spread + kayma) × stres."""
        return (self.settings.half_spread_bps + self.settings.slippage_bps) * self.stress

    def execution_price(self, reference: Decimal, side: Side) -> Decimal:
        """Alış: ref × (1 + a), satış: ref × (1 − a); a = adverse_bps / 10000."""
        if reference <= 0:
            raise ValueError("referans fiyat > 0 olmalı")
        a = self.adverse_bps() / _BPS
        return reference * (1 + a) if side is Side.BUY else reference * (1 - a)


def funding_cashflow(position_qty: Decimal, mark_price: Decimal, rate: Decimal) -> Decimal:
    """Funding nakit akışı (hesaba giren +). akış = −qty × mark × oran.

    Oran > 0 iken long öder, short alır; oran < 0 iken tersi.
    """
    if mark_price <= 0:
        raise ValueError("mark fiyat > 0 olmalı")
    return -(position_qty * mark_price * rate)
