"""Ham kline ve funding kayıtlarını Polars tablolarına çevirir.

- Fiyat/miktar: string → Decimal → pl.Decimal(38, scale). Ölçekten hassas değer hata verir.
- Zaman: ms → timezone-aware UTC.
- Kline için available_at = close_time + 1 ms + bar_publish_lag_ms (mum kapanmadan kullanılamaz).
- Funding için available_at = fundingTime (gerçek ödeme zamanı; sabit 8 saat varsayılmaz).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal, InvalidOperation
from typing import Any, Final

import polars as pl

from dtb.contracts.enums import Interval
from dtb.data.errors import DataError, DataErrorReason

KLINE_ROW_LEN: Final = 12
# Arşiv CSV başlığı (data.binance.vision; klines ve markPriceKlines aynı başlığı kullanır).
KLINE_ARCHIVE_HEADER: Final = (
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "count",
    "taker_buy_volume",
    "taker_buy_quote_volume",
    "ignore",
)
INTERVAL_MS: Final[Mapping[Interval, int]] = {Interval.M1: 60_000, Interval.H1: 3_600_000}

# ms damgası makul aralıkta mı: 2015-01-01 ile 2100-01-01 arası.
# µs gelirse bu aralığın çok dışında kalır.
_MIN_MS: Final = 1_420_070_400_000
_MAX_MS: Final = 4_102_444_800_000

UTC_MS = pl.Datetime(time_unit="ms", time_zone="UTC")


def decimal_dtype(scale: int) -> pl.Decimal:
    return pl.Decimal(precision=38, scale=scale)


def to_decimal(text: object, scale: int, field: str) -> Decimal:
    """Tek değeri Decimal'e çevirir; NaN/Inf, float ve ölçeği aşan hassasiyet hata verir."""
    if isinstance(text, float | bool):
        raise DataError(DataErrorReason.BAD_NUMBER, f"{field}: float/bool kabul edilmez ({text!r})")
    try:
        value = Decimal(str(text).strip())
    except InvalidOperation as exc:
        raise DataError(DataErrorReason.BAD_NUMBER, f"{field}: {text!r}") from exc
    if not value.is_finite():
        raise DataError(DataErrorReason.BAD_NUMBER, f"{field}: sonlu değil ({text!r})")
    exponent = value.normalize().as_tuple().exponent
    if isinstance(exponent, int) and -exponent > scale:
        raise DataError(
            DataErrorReason.PRECISION_LOSS, f"{field}: {text!r} ölçek {scale} basamağı aşıyor"
        )
    return value


def to_ms(value: object, field: str) -> int:
    """ms zaman damgasını doğrular; µs/ns veya saniye birimi hata verir."""
    if isinstance(value, bool | float):
        raise DataError(DataErrorReason.BAD_NUMBER, f"{field}: tam sayı bekleniyordu ({value!r})")
    try:
        ms = int(str(value).strip())
    except ValueError as exc:
        raise DataError(DataErrorReason.BAD_NUMBER, f"{field}: {value!r}") from exc
    if not _MIN_MS <= ms <= _MAX_MS:
        raise DataError(
            DataErrorReason.TIME_UNIT, f"{field}={ms} ms aralığında değil (µs olabilir)"
        )
    return ms


def _decimal_series(name: str, values: list[Decimal], scale: int) -> pl.Series:
    return pl.Series(name, values, dtype=decimal_dtype(scale))


def _utc_series(name: str, values: list[int]) -> pl.Series:
    return (
        pl.Series(name, values, dtype=pl.Int64).cast(pl.Datetime("ms")).dt.replace_time_zone("UTC")
    )


def parse_klines(
    rows: Sequence[Sequence[Any]],
    symbol: str,
    interval: Interval,
    *,
    scale: int,
    publish_lag_ms: int,
) -> pl.DataFrame:
    """/fapi/v1/klines (veya arşiv klines) satırları → tablo.

    Kolonlar (docs/binance/rest_market_data.md): 0 open_time, 1-4 OHLC, 5 volume, 6 close_time,
    7 quote_volume, 8 trades, 9 taker_buy_base, 10 taker_buy_quote, 11 ignore.
    """
    cols: dict[str, list[Any]] = {
        k: []
        for k in (
            "open_time",
            "close_time",
            "available_at",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "quote_volume",
            "trades",
            "taker_buy_base",
            "taker_buy_quote",
        )
    }
    for i, row in enumerate(rows):
        if len(row) != KLINE_ROW_LEN:
            raise DataError(DataErrorReason.BAD_ROW_LENGTH, f"satır {i}: {len(row)} alan")
        open_ms = to_ms(row[0], "open_time")
        close_ms = to_ms(row[6], "close_time")
        cols["open_time"].append(open_ms)
        cols["close_time"].append(close_ms)
        cols["available_at"].append(close_ms + 1 + publish_lag_ms)
        for idx, name in (
            (1, "open"),
            (2, "high"),
            (3, "low"),
            (4, "close"),
            (5, "volume"),
            (7, "quote_volume"),
            (9, "taker_buy_base"),
            (10, "taker_buy_quote"),
        ):
            cols[name].append(to_decimal(row[idx], scale, name))
        try:
            cols["trades"].append(int(str(row[8])))
        except ValueError as exc:
            raise DataError(DataErrorReason.BAD_NUMBER, f"satır {i}: trades={row[8]!r}") from exc

    n = len(rows)
    return pl.DataFrame(
        [
            pl.Series("symbol", [symbol] * n, dtype=pl.String),
            pl.Series("interval", [interval.value] * n, dtype=pl.String),
            _utc_series("open_time", cols["open_time"]),
            _utc_series("close_time", cols["close_time"]),
            _utc_series("available_at", cols["available_at"]),
            *(
                _decimal_series(k, cols[k], scale)
                for k in ("open", "high", "low", "close", "volume", "quote_volume")
            ),
            pl.Series("trades", cols["trades"], dtype=pl.Int64),
            _decimal_series("taker_buy_base", cols["taker_buy_base"], scale),
            _decimal_series("taker_buy_quote", cols["taker_buy_quote"], scale),
        ]
    )


def parse_mark_price_klines(
    rows: Sequence[Sequence[Any]],
    symbol: str,
    interval: Interval,
    *,
    scale: int,
    publish_lag_ms: int,
) -> pl.DataFrame:
    """/fapi/v1/markPriceKlines satırları → tablo.

    Kullanılan alanlar: 0 open_time, 1-4 OHLC, 6 close_time.
    """
    opens: list[int] = []
    closes: list[int] = []
    ohlc: dict[str, list[Decimal]] = {"open": [], "high": [], "low": [], "close": []}
    for i, row in enumerate(rows):
        if len(row) != KLINE_ROW_LEN:
            raise DataError(DataErrorReason.BAD_ROW_LENGTH, f"satır {i}: {len(row)} alan")
        opens.append(to_ms(row[0], "open_time"))
        closes.append(to_ms(row[6], "close_time"))
        for idx, name in ((1, "open"), (2, "high"), (3, "low"), (4, "close")):
            ohlc[name].append(to_decimal(row[idx], scale, name))
    n = len(rows)
    return pl.DataFrame(
        [
            pl.Series("symbol", [symbol] * n, dtype=pl.String),
            pl.Series("interval", [interval.value] * n, dtype=pl.String),
            _utc_series("open_time", opens),
            _utc_series("close_time", closes),
            _utc_series("available_at", [c + 1 + publish_lag_ms for c in closes]),
            *(_decimal_series(k, v, scale) for k, v in ohlc.items()),
        ]
    )


_FUNDING_KEYS: Final = frozenset({"symbol", "fundingRate", "fundingTime", "markPrice", "rateType"})


def parse_funding(records: Sequence[Mapping[str, Any]], symbol: str, *, scale: int) -> pl.DataFrame:
    """/fapi/v1/fundingRate kayıtları → tablo. available_at = funding_time."""
    times: list[int] = []
    rates: list[Decimal] = []
    marks: list[Decimal | None] = []
    types: list[str | None] = []
    for i, rec in enumerate(records):
        missing = {"symbol", "fundingRate", "fundingTime"} - rec.keys()
        unknown = rec.keys() - _FUNDING_KEYS
        if missing or unknown:
            raise DataError(
                DataErrorReason.SCHEMA_MISMATCH, f"kayıt {i}: eksik={missing} bilinmeyen={unknown}"
            )
        if rec["symbol"] != symbol:
            raise DataError(
                DataErrorReason.SYMBOL_MISMATCH, f"kayıt {i}: {rec['symbol']} != {symbol}"
            )
        times.append(to_ms(rec["fundingTime"], "fundingTime"))
        rates.append(to_decimal(rec["fundingRate"], scale, "fundingRate"))
        mark = rec.get("markPrice")
        # Eski funding kayıtlarında markPrice boş gelebilir;
        # boş değer None olarak saklanır, uydurulmaz.
        marks.append(None if mark in (None, "") else to_decimal(mark, scale, "markPrice"))
        types.append(rec.get("rateType"))
    n = len(records)
    return pl.DataFrame(
        [
            pl.Series("symbol", [symbol] * n, dtype=pl.String),
            _utc_series("funding_time", times),
            _utc_series("available_at", times),
            _decimal_series("funding_rate", rates, scale),
            pl.Series("mark_price", marks, dtype=decimal_dtype(scale)),
            pl.Series("rate_type", types, dtype=pl.String),
            pl.Series("funding_interval_hours", [None] * n, dtype=pl.Int64),
        ]
    )


FUNDING_ARCHIVE_HEADER: Final = ("calc_time", "funding_interval_hours", "last_funding_rate")


def parse_funding_archive(
    rows: Sequence[Sequence[Any]], symbol: str, *, scale: int
) -> pl.DataFrame:
    """data.binance.vision fundingRate CSV → parse_funding ile aynı şema.

    Kolonlar: calc_time (ms), funding_interval_hours, last_funding_rate.
    available_at = funding_time = calc_time. Arşivde mark fiyatı ve rate_type yok (null).
    """
    times: list[int] = []
    hours: list[int] = []
    rates: list[Decimal] = []
    for i, row in enumerate(rows):
        if len(row) != len(FUNDING_ARCHIVE_HEADER):
            raise DataError(DataErrorReason.BAD_ROW_LENGTH, f"satır {i}: {len(row)} alan")
        times.append(to_ms(row[0], "calc_time"))
        try:
            h = int(str(row[1]))
        except ValueError as exc:
            raise DataError(DataErrorReason.BAD_NUMBER, f"satır {i}: {row[1]!r}") from exc
        if h <= 0:
            raise DataError(DataErrorReason.BAD_NUMBER, f"satır {i}: funding_interval_hours={h}")
        hours.append(h)
        rates.append(to_decimal(row[2], scale, "last_funding_rate"))
    n = len(rows)
    return pl.DataFrame(
        [
            pl.Series("symbol", [symbol] * n, dtype=pl.String),
            _utc_series("funding_time", times),
            _utc_series("available_at", times),
            _decimal_series("funding_rate", rates, scale),
            pl.Series("mark_price", [None] * n, dtype=decimal_dtype(scale)),
            pl.Series("rate_type", [None] * n, dtype=pl.String),
            pl.Series("funding_interval_hours", hours, dtype=pl.Int64),
        ]
    )


_EPOCH: Final = datetime(1970, 1, 1, tzinfo=UTC)


def ms_to_utc(ms: int) -> datetime:
    return _EPOCH + timedelta(milliseconds=ms)


def utc_to_ms(t: datetime) -> int:
    if t.tzinfo is None or t.utcoffset() != timedelta(0):
        raise ValueError("timezone-aware UTC datetime gerekli")
    return (t - _EPOCH) // timedelta(milliseconds=1)
