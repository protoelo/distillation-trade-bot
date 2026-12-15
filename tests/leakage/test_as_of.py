"""Gelecek sızıntısı: t anında yalnızca available_at <= t satırları görünür."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from dtb.contracts.enums import Interval
from dtb.data.parse import parse_funding, parse_klines
from dtb.data.store import as_of
from tests.data.helpers import T0_MS, kline_row

T0 = datetime(2024, 1, 1, tzinfo=UTC)


def test_bar_visible_only_after_close() -> None:
    df = parse_klines(
        [kline_row(i) for i in range(3)], "BTCUSDT", Interval.H1, scale=10, publish_lag_ms=0
    )
    # 01:00'da yalnız 00:00-01:00 mumu kapanmış ve görünür.
    assert as_of(df, T0 + timedelta(hours=1))["open_time"].to_list() == [T0]
    # Bir ms önce hiçbir mum görünmez.
    assert as_of(df, T0 + timedelta(hours=1) - timedelta(milliseconds=1)).height == 0
    assert as_of(df, T0 + timedelta(hours=3)).height == 3


def test_bar_with_publish_lag() -> None:
    df = parse_klines([kline_row(0)], "BTCUSDT", Interval.H1, scale=10, publish_lag_ms=5000)
    assert as_of(df, T0 + timedelta(hours=1, seconds=4)).height == 0
    assert as_of(df, T0 + timedelta(hours=1, seconds=5)).height == 1


def test_funding_visible_at_real_funding_time() -> None:
    # Funding saati düzensiz (ör. 4 saatlik aralık) olabilir; sabit 8 saat varsayılmaz.
    times = [T0_MS, T0_MS + 4 * 3_600_000]
    recs = [{"symbol": "BTCUSDT", "fundingRate": "0.0001", "fundingTime": t} for t in times]
    df = parse_funding(recs, "BTCUSDT", scale=10)
    assert as_of(df, T0 + timedelta(hours=3, minutes=59)).height == 1
    assert as_of(df, T0 + timedelta(hours=4)).height == 2


def test_naive_time_rejected() -> None:
    df = parse_klines([kline_row(0)], "BTCUSDT", Interval.H1, scale=10, publish_lag_ms=0)
    with pytest.raises(ValueError, match="UTC"):
        as_of(df, datetime(2024, 1, 1))  # noqa: DTZ001
