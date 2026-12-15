"""Sözleşme enum'ları."""

from __future__ import annotations

from enum import StrEnum


class Interval(StrEnum):
    M1 = "1m"
    H1 = "1h"


class Direction(StrEnum):
    LONG = "long"
    SHORT = "short"
    FLAT = "flat"


class Side(StrEnum):
    BUY = "BUY"
    SELL = "SELL"


class OrderType(StrEnum):
    MARKET = "MARKET"
    LIMIT = "LIMIT"
    STOP_MARKET = "STOP_MARKET"
