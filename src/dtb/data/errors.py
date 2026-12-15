"""Veri katmanı istisnaları. Geçersiz veri sessizce düzeltilmez."""

from __future__ import annotations

from enum import StrEnum


class DataErrorReason(StrEnum):
    BAD_ROW_LENGTH = "bad_row_length"
    BAD_NUMBER = "bad_number"
    PRECISION_LOSS = "precision_loss"
    TIME_UNIT = "time_unit"
    UNSORTED = "unsorted"
    DUPLICATE = "duplicate"
    GAP = "gap"
    BAD_CLOSE_TIME = "bad_close_time"
    OHLC_INCONSISTENT = "ohlc_inconsistent"
    NEGATIVE_VOLUME = "negative_volume"
    NON_POSITIVE_PRICE = "non_positive_price"
    SCHEMA_MISMATCH = "schema_mismatch"
    CHECKSUM_MISMATCH = "checksum_mismatch"
    BAD_ARCHIVE = "bad_archive"
    SYMBOL_MISMATCH = "symbol_mismatch"


class DataError(ValueError):
    """Veri hatası; `reason` makine tarafından okunabilir neden."""

    def __init__(self, reason: DataErrorReason, detail: str) -> None:
        super().__init__(f"{reason.value}: {detail}")
        self.reason = reason
        self.detail = detail


class RestError(RuntimeError):
    """Borsa REST hatası (4XX/5XX, beklenmeyen gövde)."""

    def __init__(self, status: int, detail: str) -> None:
        super().__init__(f"HTTP {status}: {detail}")
        self.status = status


class IpBannedError(RestError):
    """HTTP 418: IP otomatik yasaklandı. Tekrar denenmez."""
