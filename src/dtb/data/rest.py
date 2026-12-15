"""USDⓈ-M public market-data REST istemcisi (yalnızca okuma, anahtar yok).

Uç noktalar ve limitler `docs/binance/rest_market_data.md` ve `general_info.md` dosyalarındandır.
Ağ G/Ç'si `Transport`, bekleme `Sleeper`, saat `Clock` arayüzüyle dışarıdan verilir;
testler ağsızdır.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final, Protocol

import httpx

from dtb.contracts.clock import Clock
from dtb.contracts.enums import Interval
from dtb.data.errors import IpBannedError, RestError
from dtb.data.parse import INTERVAL_MS, KLINE_ROW_LEN, to_ms, utc_to_ms
from dtb.data.settings import RestSettings

KLINES_PATH: Final = "/fapi/v1/klines"
MARK_PRICE_KLINES_PATH: Final = "/fapi/v1/markPriceKlines"
FUNDING_RATE_PATH: Final = "/fapi/v1/fundingRate"
EXCHANGE_INFO_PATH: Final = "/fapi/v1/exchangeInfo"

# general_info.md: bu 503 mesajı kesin başarısızlıktır, tekrar denenebilir.
_SERVICE_UNAVAILABLE: Final = "Service Unavailable."


@dataclass(frozen=True, slots=True)
class HttpResponse:
    status: int
    body: Any
    headers: Mapping[str, str]


class Transport(Protocol):
    def get(self, url: str, params: Mapping[str, str | int]) -> HttpResponse: ...


class Sleeper(Protocol):
    def sleep(self, seconds: float) -> None: ...


class HttpxTransport:
    """Gerçek ağ taşıyıcısı; yalnızca kenar katmanda kurulur, testlerde kullanılmaz."""

    def __init__(self, timeout_s: float) -> None:
        self._client = httpx.Client(timeout=timeout_s)

    def get(self, url: str, params: Mapping[str, str | int]) -> HttpResponse:
        resp = self._client.get(url, params=dict(params))
        try:
            body: Any = resp.json()
        except ValueError:
            body = resp.text
        return HttpResponse(resp.status_code, body, dict(resp.headers))

    def close(self) -> None:
        self._client.close()


class TimeSleeper:
    def sleep(self, seconds: float) -> None:
        import time  # noqa: PLC0415 — G/Ç yalnız burada

        time.sleep(seconds)


class MarketDataClient:
    def __init__(
        self, settings: RestSettings, transport: Transport, sleeper: Sleeper, clock: Clock
    ) -> None:
        self._s = settings
        self._t = transport
        self._sleep = sleeper
        self._clock = clock
        self._base = str(settings.base_url).rstrip("/")
        self._requests = 0

    def _get(self, path: str, params: Mapping[str, str | int]) -> Any:
        """GET + geri çekilme. Yalnızca okuma uç noktaları için; tekrar denemek güvenlidir."""
        backoff_ms = self._s.backoff_initial_ms
        for attempt in range(self._s.max_retries + 1):
            if self._requests and self._s.min_request_interval_ms:
                self._sleep.sleep(self._s.min_request_interval_ms / 1000)
            self._requests += 1
            resp = self._t.get(self._base + path, params)
            if resp.status == 200:
                return resp.body
            if resp.status == 418:
                raise IpBannedError(418, f"{path}: IP yasaklandı, tekrar denenmeyecek")
            retryable = resp.status == 429 or (
                resp.status == 503 and _SERVICE_UNAVAILABLE in str(resp.body)
            )
            if not retryable or attempt == self._s.max_retries:
                raise RestError(resp.status, f"{path}: {resp.body!r}")
            self._sleep.sleep(backoff_ms / 1000)
            backoff_ms = min(backoff_ms * 2, self._s.backoff_max_ms)
        raise AssertionError("ulaşılamaz")  # pragma: no cover

    def _fetch_kline_rows(
        self, path: str, symbol: str, interval: Interval, start_ms: int, end_ms: int
    ) -> list[list[Any]]:
        """[start_ms, end_ms] aralığındaki KAPANMIŞ mumlar; sayfalama open_time ile ilerler."""
        if end_ms < start_ms:
            raise ValueError("end_ms >= start_ms olmalı")
        step = INTERVAL_MS[interval]
        now_ms = utc_to_ms(self._clock.now())
        limit = self._s.kline_limit
        out: list[list[Any]] = []
        cur = start_ms
        while cur <= end_ms:
            body = self._get(
                path,
                {
                    "symbol": symbol,
                    "interval": interval.value,
                    "startTime": cur,
                    "endTime": end_ms,
                    "limit": limit,
                },
            )
            if not isinstance(body, list):
                raise RestError(200, f"{path}: liste bekleniyordu")
            if not body:
                break
            for row in body:
                if not isinstance(row, list) or len(row) != KLINE_ROW_LEN:
                    raise RestError(200, f"{path}: beklenmeyen satır {row!r}")
            last_open = to_ms(body[-1][0], "open_time")
            if last_open < cur:
                raise RestError(200, f"{path}: sayfalama geri gitti ({last_open} < {cur})")
            # Kapanmamış mum (close_time >= şimdi) asla döndürülmez: gelecek sızıntısı kuralı.
            out.extend(r for r in body if to_ms(r[6], "close_time") < now_ms)
            if len(body) < limit:
                break
            cur = last_open + step
        return out

    def fetch_klines(
        self, symbol: str, interval: Interval, start_ms: int, end_ms: int
    ) -> list[list[Any]]:
        return self._fetch_kline_rows(KLINES_PATH, symbol, interval, start_ms, end_ms)

    def fetch_mark_price_klines(
        self, symbol: str, interval: Interval, start_ms: int, end_ms: int
    ) -> list[list[Any]]:
        return self._fetch_kline_rows(MARK_PRICE_KLINES_PATH, symbol, interval, start_ms, end_ms)

    def fetch_funding(self, symbol: str, start_ms: int, end_ms: int) -> list[dict[str, Any]]:
        """[start_ms, end_ms] (iki uç dahil) funding kayıtları; sayfalama fundingTime + 1 ile."""
        if end_ms < start_ms:
            raise ValueError("end_ms >= start_ms olmalı")
        limit = self._s.funding_limit
        out: list[dict[str, Any]] = []
        cur = start_ms
        while cur <= end_ms:
            body = self._get(
                FUNDING_RATE_PATH,
                {"symbol": symbol, "startTime": cur, "endTime": end_ms, "limit": limit},
            )
            if not isinstance(body, list):
                raise RestError(200, f"{FUNDING_RATE_PATH}: liste bekleniyordu")
            if not body:
                break
            if not all(isinstance(r, dict) for r in body):
                raise RestError(200, f"{FUNDING_RATE_PATH}: nesne listesi bekleniyordu")
            out.extend(body)
            last = to_ms(body[-1]["fundingTime"], "fundingTime")
            if last < cur:
                raise RestError(200, f"{FUNDING_RATE_PATH}: sayfalama geri gitti")
            if len(body) < limit:
                break
            cur = last + 1
        return out

    def fetch_exchange_info(self) -> dict[str, Any]:
        body = self._get(EXCHANGE_INFO_PATH, {})
        if not isinstance(body, dict) or "symbols" not in body:
            raise RestError(200, f"{EXCHANGE_INFO_PATH}: beklenmeyen gövde")
        return body
