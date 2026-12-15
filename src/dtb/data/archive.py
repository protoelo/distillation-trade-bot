"""data.binance.vision arşivi: yol üretimi, checksum doğrulama, zip içi CSV okuma.

Kurallar `docs/binance/public_data.md` dosyasındandır.
"""

from __future__ import annotations

import csv
import hashlib
import io
import zipfile
from datetime import date
from enum import StrEnum

from dtb.contracts.enums import Interval
from dtb.data.errors import DataError, DataErrorReason


class ArchiveDataset(StrEnum):
    KLINES = "klines"
    MARK_PRICE_KLINES = "markPriceKlines"
    FUNDING_RATE = "fundingRate"


class ArchivePeriod(StrEnum):
    MONTHLY = "monthly"
    DAILY = "daily"


def archive_file_name(
    symbol: str, interval: Interval | None, period: ArchivePeriod, day: date
) -> str:
    """Aylık: SYMBOL-<interval>-YYYY-MM.zip; günlük: SYMBOL-<interval>-YYYY-MM-DD.zip.

    Funding arşivinde interval yerine "fundingRate" yazılır: SYMBOL-fundingRate-YYYY-MM.zip.
    """
    stamp = f"{day.year:04d}-{day.month:02d}"
    if period is ArchivePeriod.DAILY:
        stamp = f"{stamp}-{day.day:02d}"
    middle = ArchiveDataset.FUNDING_RATE.value if interval is None else interval.value
    return f"{symbol.upper()}-{middle}-{stamp}.zip"


def archive_url(  # noqa: PLR0917 — URL bileşenleri sırayla okunur; çağrılar testli
    base_url: str,
    dataset: ArchiveDataset,
    symbol: str,
    interval: Interval | None,
    period: ArchivePeriod,
    day: date,
) -> str:
    """{base}data/futures/um/{period}/{dataset}/{SYMBOL}/[{interval}/]{dosya}.

    Funding arşivi interval klasörü içermez (bkz. docs/binance/public_data.md).
    """
    if (dataset is ArchiveDataset.FUNDING_RATE) != (interval is None):
        raise ValueError("interval yalnızca kline veri setlerinde verilir")
    base = base_url if base_url.endswith("/") else base_url + "/"
    name = archive_file_name(symbol, interval, period, day)
    folder = f"{symbol.upper()}/" if interval is None else f"{symbol.upper()}/{interval.value}/"
    return f"{base}data/futures/um/{period.value}/{dataset.value}/{folder}{name}"


def sha256_hex(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def verify_checksum(payload: bytes, checksum_text: str, expected_file_name: str) -> str:
    """`.CHECKSUM` içeriği "<sha256>  <dosya>" biçimindedir; uyuşmazlık hata verir."""
    parts = checksum_text.strip().split()
    if len(parts) != 2:
        raise DataError(
            DataErrorReason.BAD_ARCHIVE, f"CHECKSUM biçimi beklenmiyor: {checksum_text!r}"
        )
    expected_hash, name = parts[0].lower(), parts[1].lstrip("*")
    if name != expected_file_name:
        raise DataError(
            DataErrorReason.BAD_ARCHIVE, f"CHECKSUM dosya adı {name!r} != {expected_file_name!r}"
        )
    actual = sha256_hex(payload)
    if actual != expected_hash:
        raise DataError(
            DataErrorReason.CHECKSUM_MISMATCH, f"{expected_file_name}: {actual} != {expected_hash}"
        )
    return actual


def read_zip_csv(payload: bytes) -> tuple[list[str] | None, list[list[str]]]:
    """Zip içindeki tek CSV dosyası → (başlık veya None, veri satırları).

    Arşivdeki CSV'lerin bir kısmında başlık satırı var, eski dosyalarda yok (bkz. public_data.md);
    ilk hücresi tam sayı olmayan ilk satır başlıktır. Başka yerde sayı olmayan satır parse
    aşamasında hata verir.
    """
    try:
        with zipfile.ZipFile(io.BytesIO(payload)) as zf:
            names = [n for n in zf.namelist() if not n.endswith("/")]
            if len(names) != 1 or not names[0].endswith(".csv"):
                raise DataError(DataErrorReason.BAD_ARCHIVE, f"tek CSV bekleniyordu: {names}")
            text = zf.read(names[0]).decode("utf-8")
    except zipfile.BadZipFile as exc:
        raise DataError(DataErrorReason.BAD_ARCHIVE, "zip okunamadı") from exc
    rows = [row for row in csv.reader(io.StringIO(text)) if row]
    if rows and not rows[0][0].strip().lstrip("-").isdigit():
        return [c.strip() for c in rows[0]], rows[1:]
    return None, rows


def read_zip_csv_rows(payload: bytes) -> list[list[str]]:
    return read_zip_csv(payload)[1]


def require_header(header: list[str] | None, expected: tuple[str, ...], what: str) -> None:
    """Başlık varsa beklenenle birebir aynı olmalı; yoksa kolon sırası dokümana göre varsayılır."""
    if header is not None and tuple(header) != expected:
        raise DataError(DataErrorReason.SCHEMA_MISMATCH, f"{what} başlığı beklenmiyor: {header}")
