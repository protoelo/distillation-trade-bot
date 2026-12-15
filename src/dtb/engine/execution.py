"""Emir tipi ayarları (config/execution.yaml); etiketleme ve backtest ortak kullanır."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from dtb.contracts._types import FiniteDecimal


class ExecutionSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    entry: Literal["market", "limit"]
    take_profit: Literal["market", "limit"]
    limit_window_minutes: Annotated[int, Field(ge=1, le=60)]
    limit_offset_bps: Annotated[FiniteDecimal, Field(ge=0, le=100)]

    @property
    def limit_entry(self) -> bool:
        return self.entry == "limit"

    @property
    def maker_take_profit(self) -> bool:
        return self.take_profit == "limit"

    def limit_price(self, reference: Decimal, *, buy: bool) -> Decimal:
        off = self.limit_offset_bps / Decimal(10_000)
        return reference * (1 - off) if buy else reference * (1 + off)


MARKET = ExecutionSettings(
    entry="market", take_profit="market", limit_window_minutes=15, limit_offset_bps=Decimal(0)
)


def load_execution_settings(path: Path) -> ExecutionSettings:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: kök YAML nesnesi bir sözlük olmalı")
    if isinstance(raw.get("limit_offset_bps"), float | int):
        raw["limit_offset_bps"] = Decimal(repr(raw["limit_offset_bps"]))
    return ExecutionSettings.model_validate(raw)
