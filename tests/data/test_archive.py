from __future__ import annotations

import io
import zipfile
from datetime import date

import pytest

from dtb.contracts.enums import Interval
from dtb.data.archive import (
    ArchiveDataset,
    ArchivePeriod,
    archive_file_name,
    archive_url,
    read_zip_csv_rows,
    sha256_hex,
    verify_checksum,
)
from dtb.data.errors import DataError, DataErrorReason

BASE = "https://data.binance.vision/"


def make_zip(text: str, name: str = "BTCUSDT-1h-2024-01.csv") -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(name, text)
    return buf.getvalue()


def test_monthly_url() -> None:
    url = archive_url(
        BASE, ArchiveDataset.KLINES, "btcusdt", Interval.H1, ArchivePeriod.MONTHLY, date(2024, 1, 5)
    )
    assert url == (
        "https://data.binance.vision/data/futures/um/monthly/klines/BTCUSDT/1h/BTCUSDT-1h-2024-01.zip"
    )


def test_daily_mark_price_url() -> None:
    url = archive_url(
        "https://data.binance.vision",
        ArchiveDataset.MARK_PRICE_KLINES,
        "ETHUSDT",
        Interval.M1,
        ArchivePeriod.DAILY,
        date(2024, 3, 7),
    )
    assert url == (
        "https://data.binance.vision/data/futures/um/daily/markPriceKlines/ETHUSDT/1m/"
        "ETHUSDT-1m-2024-03-07.zip"
    )


def test_file_name() -> None:
    assert (
        archive_file_name("ETHUSDT", Interval.M1, ArchivePeriod.DAILY, date(2024, 3, 7))
        == "ETHUSDT-1m-2024-03-07.zip"
    )


def test_checksum_ok() -> None:
    payload = b"abc"
    digest = sha256_hex(payload)
    assert verify_checksum(payload, f"{digest}  X.zip\n", "X.zip") == digest


def test_checksum_mismatch() -> None:
    with pytest.raises(DataError) as ei:
        verify_checksum(b"abc", f"{'0' * 64}  X.zip", "X.zip")
    assert ei.value.reason is DataErrorReason.CHECKSUM_MISMATCH


def test_checksum_wrong_name() -> None:
    with pytest.raises(DataError) as ei:
        verify_checksum(b"abc", f"{sha256_hex(b'abc')}  Y.zip", "X.zip")
    assert ei.value.reason is DataErrorReason.BAD_ARCHIVE


def test_checksum_bad_format() -> None:
    with pytest.raises(DataError):
        verify_checksum(b"abc", "garbage", "X.zip")


def test_zip_without_header() -> None:
    rows = read_zip_csv_rows(make_zip("1,2,3\n4,5,6\n"))
    assert rows == [["1", "2", "3"], ["4", "5", "6"]]


def test_zip_with_header_skipped() -> None:
    rows = read_zip_csv_rows(make_zip("open_time,open\n1,2\n"))
    assert rows == [["1", "2"]]


def test_bad_zip() -> None:
    with pytest.raises(DataError) as ei:
        read_zip_csv_rows(b"not a zip")
    assert ei.value.reason is DataErrorReason.BAD_ARCHIVE


def test_zip_must_have_single_csv() -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("a.csv", "1")
        zf.writestr("b.csv", "2")
    with pytest.raises(DataError):
        read_zip_csv_rows(buf.getvalue())


def test_funding_url() -> None:
    url = archive_url(
        BASE, ArchiveDataset.FUNDING_RATE, "BTCUSDT", None, ArchivePeriod.MONTHLY, date(2024, 1, 1)
    )
    assert url == (
        "https://data.binance.vision/data/futures/um/monthly/fundingRate/BTCUSDT/"
        "BTCUSDT-fundingRate-2024-01.zip"
    )


def test_interval_dataset_mismatch() -> None:
    with pytest.raises(ValueError, match="interval"):
        archive_url(
            BASE, ArchiveDataset.KLINES, "BTCUSDT", None, ArchivePeriod.MONTHLY, date(2024, 1, 1)
        )
