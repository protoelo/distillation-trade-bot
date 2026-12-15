from __future__ import annotations

from typing import Any

from dtb.contracts.enums import Interval
from dtb.data.parse import INTERVAL_MS

T0_MS = 1_704_067_200_000  # 2024-01-01T00:00:00Z


def kline_row(
    i: int,
    interval: Interval = Interval.H1,
    *,
    o: str = "100.0",
    h: str = "110.0",
    lo: str = "95.0",
    c: str = "105.0",
    v: str = "12.5",
    start_ms: int = T0_MS,
) -> list[Any]:
    step = INTERVAL_MS[interval]
    open_ms = start_ms + i * step
    return [open_ms, o, h, lo, c, v, open_ms + step - 1, "1312.5", 42, "6.0", "630.0", "0"]
