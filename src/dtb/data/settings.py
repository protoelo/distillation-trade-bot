"""Veri katmanı ayarları (config/data.yaml)."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Annotated

import yaml
from pydantic import BaseModel, ConfigDict, Field, HttpUrl

from dtb.contracts._types import Symbol
from dtb.contracts.enums import Interval


class _S(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ArchiveSettings(_S):
    base_url: HttpUrl
    kline_intervals: tuple[Interval, ...] = Field(min_length=1)
    mark_price_intervals: tuple[Interval, ...] = Field(min_length=1)
    timeout_s: Annotated[float, Field(gt=0)]


class RestSettings(_S):
    base_url: HttpUrl
    kline_limit: Annotated[int, Field(ge=1, le=1500)]
    funding_limit: Annotated[int, Field(ge=1, le=1000)]
    timeout_s: Annotated[float, Field(gt=0)]
    max_retries: Annotated[int, Field(ge=0)]
    backoff_initial_ms: Annotated[int, Field(gt=0)]
    backoff_max_ms: Annotated[int, Field(gt=0)]
    min_request_interval_ms: Annotated[int, Field(ge=0)]


class ParsingSettings(_S):
    decimal_scale: Annotated[int, Field(ge=0, le=18)]
    bar_publish_lag_ms: Annotated[int, Field(ge=0)]


class DataSettings(_S):
    symbols: tuple[Symbol, ...] = Field(min_length=1)
    start_date: date
    archive: ArchiveSettings
    rest: RestSettings
    parsing: ParsingSettings


def load_data_settings(path: Path) -> DataSettings:
    with path.open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: kök YAML nesnesi bir sözlük olmalı")
    return DataSettings.model_validate(raw)
