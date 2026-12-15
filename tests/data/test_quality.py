from __future__ import annotations

import polars as pl
import pytest

from dtb.contracts.enums import Interval
from dtb.data.errors import DataError, DataErrorReason
from dtb.data.parse import parse_funding, parse_klines
from dtb.data.quality import check_bars, check_funding, find_gaps
from tests.data.helpers import T0_MS, kline_row


def bars(rows: list[list[object]], interval: Interval = Interval.H1) -> pl.DataFrame:
    return parse_klines(rows, "BTCUSDT", interval, scale=10, publish_lag_ms=0)


def reason(df: pl.DataFrame, **kw: bool) -> DataErrorReason:
    with pytest.raises(DataError) as ei:
        check_bars(df, Interval.H1, **kw)
    return ei.value.reason


def test_valid_sequence() -> None:
    check_bars(bars([kline_row(i) for i in range(5)]), Interval.H1)


def test_empty_ok() -> None:
    check_bars(bars([]), Interval.H1)


def test_duplicate() -> None:
    assert reason(bars([kline_row(0), kline_row(0)])) is DataErrorReason.DUPLICATE


def test_unsorted() -> None:
    assert reason(bars([kline_row(1), kline_row(0)])) is DataErrorReason.UNSORTED


def test_gap() -> None:
    assert reason(bars([kline_row(0), kline_row(2)])) is DataErrorReason.GAP


def test_gap_allowed_and_reported() -> None:
    df = bars([kline_row(0), kline_row(3), kline_row(4)])
    check_bars(df, Interval.H1, allow_gaps=True)
    gaps = find_gaps(df, Interval.H1)
    assert gaps.height == 1
    assert gaps["missing_bars"][0] == 2


def test_bad_close_time() -> None:
    row = kline_row(0)
    row[6] = int(row[6]) + 1
    assert reason(bars([row])) is DataErrorReason.BAD_CLOSE_TIME


def test_high_below_close() -> None:
    assert reason(bars([kline_row(0, h="104")])) is DataErrorReason.OHLC_INCONSISTENT


def test_low_above_open() -> None:
    assert reason(bars([kline_row(0, lo="101")])) is DataErrorReason.OHLC_INCONSISTENT


def test_non_positive_price() -> None:
    assert reason(bars([kline_row(0, lo="0")])) is DataErrorReason.NON_POSITIVE_PRICE


def test_negative_volume() -> None:
    assert reason(bars([kline_row(0, v="-1")])) is DataErrorReason.NEGATIVE_VOLUME


def test_mixed_symbols() -> None:
    a = bars([kline_row(0)])
    b = parse_klines([kline_row(1)], "ETHUSDT", Interval.H1, scale=10, publish_lag_ms=0)
    assert reason(pl.concat([a, b])) is DataErrorReason.SYMBOL_MISMATCH


def _f(t: int) -> dict[str, object]:
    return {"symbol": "BTCUSDT", "fundingRate": "0.0001", "fundingTime": t, "markPrice": "1"}


def test_funding_ok() -> None:
    check_funding(parse_funding([_f(T0_MS), _f(T0_MS + 1)], "BTCUSDT", scale=10))


def test_funding_duplicate() -> None:
    with pytest.raises(DataError) as ei:
        check_funding(parse_funding([_f(T0_MS), _f(T0_MS)], "BTCUSDT", scale=10))
    assert ei.value.reason is DataErrorReason.DUPLICATE


def test_funding_unsorted() -> None:
    with pytest.raises(DataError) as ei:
        check_funding(parse_funding([_f(T0_MS + 1), _f(T0_MS)], "BTCUSDT", scale=10))
    assert ei.value.reason is DataErrorReason.UNSORTED
