from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl

from dtb.contracts.enums import Interval
from dtb.data.manifest import (
    AvailableAtRule,
    DatasetKind,
    Manifest,
    ManifestEntry,
    file_sha256,
    read_manifest,
    write_manifest,
)
from dtb.data.settings import load_data_settings
from dtb.data.store import read_parquet, write_parquet

ROOT = Path(__file__).resolve().parents[2]
T = datetime(2024, 1, 1, tzinfo=UTC)


def entry(rows: int = 10) -> ManifestEntry:
    return ManifestEntry(
        path="data/raw/klines/BTCUSDT/1h/2024-01.parquet",
        dataset=DatasetKind.KLINES,
        symbol="BTCUSDT",
        interval="1h",
        source_urls=("https://example.invalid/a.zip",),
        source_sha256=("a" * 64,),
        file_sha256="b" * 64,
        rows=rows,
        min_time=T,
        max_time=T,
        available_at_rule=AvailableAtRule.BAR_CLOSE_PLUS_1MS_PLUS_LAG,
        created_at=T,
    )


def test_manifest_roundtrip_and_hash(tmp_path: Path) -> None:
    m = Manifest(entries=(entry(),))
    p = tmp_path / "manifest.json"
    write_manifest(m, p)
    back = read_manifest(p)
    assert back == m
    assert back.manifest_hash() == m.manifest_hash()
    assert Manifest(entries=(entry(11),)).manifest_hash() != m.manifest_hash()


def test_parquet_roundtrip_and_file_hash(tmp_path: Path) -> None:
    df = pl.DataFrame({"a": [1, 2]})
    p = tmp_path / "x" / "y.parquet"
    write_parquet(df, p)
    assert read_parquet(p).equals(df)
    assert len(file_sha256(p)) == 64


def test_data_settings() -> None:
    s = load_data_settings(ROOT / "config" / "data.yaml")
    assert s.symbols == ("BTCUSDT", "ETHUSDT")
    assert s.start_date == date(2020, 1, 1)
    assert s.archive.kline_intervals == (Interval.H1, Interval.M1)
    assert s.rest.kline_limit == 1500
    assert s.rest.funding_limit == 1000
    assert str(s.rest.base_url) == "https://fapi.binance.com/"
