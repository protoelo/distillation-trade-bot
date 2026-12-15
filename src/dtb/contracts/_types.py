"""Sözleşmelerde ortak alan tipleri: UTC zaman ve sonlu Decimal."""

from __future__ import annotations

from datetime import datetime, timedelta
from decimal import Decimal
from typing import Annotated

from pydantic import AfterValidator, BeforeValidator, Field


def _require_utc(value: datetime) -> datetime:
    # Naive/UTC dışı zaman sessizce dönüştürülmez; hizalama hatası erken yakalanır.
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("timezone-aware UTC datetime gerekli (naive verildi)")
    if value.utcoffset() != timedelta(0):
        raise ValueError(f"UTC datetime gerekli (offset={value.utcoffset()})")
    return value


def _reject_non_decimal(value: object) -> object:
    # float ikili yuvarlama hatası taşır; para/miktar yalnızca Decimal, str veya int ile girer.
    if isinstance(value, float | bool):
        raise ValueError("float/bool kabul edilmez; Decimal veya str kullan")
    return value


def _require_finite(value: Decimal) -> Decimal:
    if not value.is_finite():
        raise ValueError("NaN veya sonsuz Decimal kabul edilmez")
    return value


UtcDatetime = Annotated[datetime, AfterValidator(_require_utc)]

FiniteDecimal = Annotated[
    Decimal,
    BeforeValidator(_reject_non_decimal),
    AfterValidator(_require_finite),
]
NonNegDecimal = Annotated[FiniteDecimal, Field(ge=0)]
PosDecimal = Annotated[FiniteDecimal, Field(gt=0)]

Symbol = Annotated[str, Field(pattern=r"^[A-Z0-9]{2,20}$")]
