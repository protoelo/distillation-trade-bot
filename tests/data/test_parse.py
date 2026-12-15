from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import polars as pl
import pytest

from dtb.contracts.enums import Interval
from dtb.data.errors import DataError, DataErrorReason
from dtb.data.parse import (
    ms_to_utc,
    parse_funding,
    parse_klines,
    parse_mark_price_klines,
    to_decimal,
    utc_to_ms,
)
from tests.data.helpers import T0_MS, kline_row

T0 = datetime(2024, 1, 1, tzinfo=UTC)


def test_kline_hand_case() -> None:
    df = parse_klines([kline_row(0)], "BTCUSDT", Interval.H1, scale=10, publish_lag_ms=0)
    r = df.row(0, named=True)
    assert r["open_time"] == T0
    assert r["close_time"] == T0 + timedelta(hours=1) - timedelta(milliseconds=1)
    # available_at = close_time + 1 ms = bir sonraki saatin başı
    assert r["available_at"] == T0 + timedelta(hours=1)
    assert r["open"] == Decimal("100")
    assert r["close"] == Decimal("105")
    assert r["volume"] == Decimal("12.5")
    assert r["trades"] == 42
    assert df.schema["open"] == pl.Decimal(38, 10)
    assert df.schema["open_time"] == pl.Datetime("ms", "UTC")


def test_kline_publish_lag() -> None:
    df = parse_klines([kline_row(0)], "BTCUSDT", Interval.H1, scale=10, publish_lag_ms=2000)
    assert df["available_at"][0] == T0 + timedelta(hours=1, seconds=2)


def test_kline_bad_row_length() -> None:
    with pytest.raises(DataError) as ei:
        parse_klines([[1, 2]], "BTCUSDT", Interval.H1, scale=10, publish_lag_ms=0)
    assert ei.value.reason is DataErrorReason.BAD_ROW_LENGTH


def test_kline_microseconds_rejected() -> None:
    row = kline_row(0)
    row[0] = T0_MS * 1000
    with pytest.raises(DataError) as ei:
        parse_klines([row], "BTCUSDT", Interval.H1, scale=10, publish_lag_ms=0)
    assert ei.value.reason is DataErrorReason.TIME_UNIT


@pytest.mark.parametrize("bad", ["nan", "inf", "abc", ""])
def test_kline_bad_number(bad: str) -> None:
    with pytest.raises(DataError) as ei:
        parse_klines([kline_row(0, c=bad)], "BTCUSDT", Interval.H1, scale=10, publish_lag_ms=0)
    assert ei.value.reason is DataErrorReason.BAD_NUMBER


def test_precision_loss_rejected() -> None:
    with pytest.raises(DataError) as ei:
        to_decimal("1.12345678901", 10, "x")
    assert ei.value.reason is DataErrorReason.PRECISION_LOSS


def test_trailing_zeros_ok() -> None:
    assert to_decimal("1.10000000000000", 10, "x") == Decimal("1.1")


def test_float_rejected() -> None:
    with pytest.raises(DataError):
        to_decimal(1.5, 10, "x")


def test_mark_price_klines() -> None:
    df = parse_mark_price_klines(
        [kline_row(0, Interval.M1)], "ETHUSDT", Interval.M1, scale=10, publish_lag_ms=0
    )
    assert df.columns == [
        "symbol",
        "interval",
        "open_time",
        "close_time",
        "available_at",
        "open",
        "high",
        "low",
        "close",
    ]
    assert df["available_at"][0] == T0 + timedelta(minutes=1)


def funding(t_ms: int, rate: str = "0.00010000", mark: str = "42000.1") -> dict[str, object]:
    return {
        "symbol": "BTCUSDT",
        "fundingRate": rate,
        "fundingTime": t_ms,
        "markPrice": mark,
        "rateType": "Regular",
    }


def test_funding_available_at_is_funding_time() -> None:
    t = T0_MS + 8 * 3_600_000 + 3
    df = parse_funding([funding(t)], "BTCUSDT", scale=10)
    r = df.row(0, named=True)
    assert r["funding_time"] == ms_to_utc(t)
    assert r["available_at"] == r["funding_time"]
    assert r["funding_rate"] == Decimal("0.0001")
    assert r["mark_price"] == Decimal("42000.1")


def test_funding_empty_mark_price_is_null() -> None:
    df = parse_funding([funding(T0_MS, mark="")], "BTCUSDT", scale=10)
    assert df["mark_price"][0] is None


def test_funding_symbol_mismatch() -> None:
    with pytest.raises(DataError) as ei:
        parse_funding([funding(T0_MS)], "ETHUSDT", scale=10)
    assert ei.value.reason is DataErrorReason.SYMBOL_MISMATCH


def test_funding_unknown_key() -> None:
    rec = funding(T0_MS)
    rec["surprise"] = 1
    with pytest.raises(DataError) as ei:
        parse_funding([rec], "BTCUSDT", scale=10)
    assert ei.value.reason is DataErrorReason.SCHEMA_MISMATCH


def test_ms_roundtrip() -> None:
    assert utc_to_ms(ms_to_utc(T0_MS + 123)) == T0_MS + 123
    assert ms_to_utc(T0_MS) == T0


def test_utc_to_ms_naive_rejected() -> None:
    with pytest.raises(ValueError, match="UTC"):
        utc_to_ms(datetime(2024, 1, 1))  # noqa: DTZ001


def test_funding_archive() -> None:
    from dtb.data.parse import parse_funding_archive

    df = parse_funding_archive([[str(T0_MS), "4", "-0.00012359"]], "BTCUSDT", scale=10)
    r = df.row(0, named=True)
    assert r["available_at"] == r["funding_time"] == T0
    assert r["funding_rate"] == Decimal("-0.00012359")
    assert r["funding_interval_hours"] == 4
    assert r["mark_price"] is None
    assert df.columns == parse_funding([funding(T0_MS)], "BTCUSDT", scale=10).columns


def test_funding_archive_bad_hours() -> None:
    from dtb.data.parse import parse_funding_archive

    with pytest.raises(DataError):
        parse_funding_archive([[str(T0_MS), "0", "0.1"]], "BTCUSDT", scale=10)
