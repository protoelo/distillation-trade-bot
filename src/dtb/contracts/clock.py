"""Saat arayüzü. Kod `datetime.now()` çağırmaz; zamanı Clock'tan alır."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Protocol, runtime_checkable

from dtb.contracts._types import _require_utc


@runtime_checkable
class Clock(Protocol):
    def now(self) -> datetime:
        """Şu anki zaman, timezone-aware UTC."""
        ...


class SystemClock:
    """Gerçek saat; yalnızca kenar katmanda (deployment) kurulur."""

    def now(self) -> datetime:
        return datetime.now(UTC)


class FixedClock:
    """Backtest ve testler için elle ilerletilen saat."""

    def __init__(self, start: datetime) -> None:
        self._now = _require_utc(start)

    def now(self) -> datetime:
        return self._now

    def advance(self, delta: timedelta) -> None:
        if delta < timedelta(0):
            raise ValueError("saat geri alınamaz")
        self._now = self._now + delta
