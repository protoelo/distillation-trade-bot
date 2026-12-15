"""Veri manifest'i: her veri dosyasının kaynağı, checksum'ı ve zaman kapsamı."""

from __future__ import annotations

import hashlib
import json
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from dtb.contracts._types import Symbol, UtcDatetime


class DatasetKind(StrEnum):
    KLINES = "klines"
    MARK_PRICE_KLINES = "mark_price_klines"
    FUNDING = "funding"
    EXCHANGE_INFO = "exchange_info"


class AvailableAtRule(StrEnum):
    BAR_CLOSE_PLUS_1MS_PLUS_LAG = "close_time + 1ms + bar_publish_lag_ms"
    FUNDING_TIME = "funding_time"
    SNAPSHOT_TIME = "snapshot_time"


class ManifestEntry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    path: str = Field(min_length=1)
    dataset: DatasetKind
    symbol: Symbol | None
    interval: str | None
    source_urls: tuple[str, ...] = Field(min_length=1)
    source_sha256: tuple[str, ...]
    file_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    rows: int = Field(ge=0)
    min_time: UtcDatetime | None
    max_time: UtcDatetime | None
    available_at_rule: AvailableAtRule
    created_at: UtcDatetime


class Manifest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    entries: tuple[ManifestEntry, ...]

    def manifest_hash(self) -> str:
        """SHA-256(kanonik JSON); deney kaydında veri sürümü olarak kullanılır."""
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest(manifest: Manifest, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")


def read_manifest(path: Path) -> Manifest:
    return Manifest.model_validate_json(path.read_text(encoding="utf-8"))
