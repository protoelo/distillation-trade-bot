from __future__ import annotations

from collections.abc import Mapping
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from dtb.contracts import FixedClock
from dtb.contracts.enums import Interval
from dtb.data.errors import IpBannedError, RestError
from dtb.data.parse import ms_to_utc
from dtb.data.rest import (
    FUNDING_RATE_PATH,
    KLINES_PATH,
    HttpResponse,
    MarketDataClient,
)
from dtb.data.settings import RestSettings, load_data_settings
from tests.data.helpers import T0_MS, kline_row

ROOT = Path(__file__).resolve().parents[2]
H = 3_600_000


class FakeTransport:
    """Sıralı cevaplar döndürür ve çağrıları kaydeder. Gerçek ağ yok."""

    def __init__(self, responses: list[HttpResponse]) -> None:
        self.responses = list(responses)
        self.calls: list[tuple[str, dict[str, str | int]]] = []

    def get(self, url: str, params: Mapping[str, str | int]) -> HttpResponse:
        self.calls.append((url, dict(params)))
        if not self.responses:
            raise AssertionError("beklenmeyen istek")
        return self.responses.pop(0)


class FakeSleeper:
    def __init__(self) -> None:
        self.sleeps: list[float] = []

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)


def ok(body: Any) -> HttpResponse:
    return HttpResponse(200, body, {})


def settings(**over: Any) -> RestSettings:
    base = load_data_settings(ROOT / "config" / "data.yaml").rest
    return base.model_copy(update={"min_request_interval_ms": 0, **over})


def client(
    responses: list[HttpResponse], *, now_ms: int = T0_MS + 1000 * H, **over: Any
) -> tuple[MarketDataClient, FakeTransport, FakeSleeper]:
    t, s = FakeTransport(responses), FakeSleeper()
    return MarketDataClient(settings(**over), t, s, FixedClock(ms_to_utc(now_ms))), t, s


def test_kline_pagination() -> None:
    c, t, _ = client(
        [ok([kline_row(0), kline_row(1)]), ok([kline_row(2), kline_row(3)]), ok([kline_row(4)])],
        kline_limit=2,
    )
    rows = c.fetch_klines("BTCUSDT", Interval.H1, T0_MS, T0_MS + 10 * H)
    assert [r[0] for r in rows] == [T0_MS + i * H for i in range(5)]
    assert [p["startTime"] for _, p in t.calls] == [T0_MS, T0_MS + 2 * H, T0_MS + 4 * H]
    url, p = t.calls[0]
    assert url == "https://fapi.binance.com" + KLINES_PATH
    assert p == {
        "symbol": "BTCUSDT",
        "interval": "1h",
        "startTime": T0_MS,
        "endTime": T0_MS + 10 * H,
        "limit": 2,
    }


def test_kline_full_last_page_then_empty() -> None:
    c, t, _ = client([ok([kline_row(0), kline_row(1)]), ok([])], kline_limit=2)
    assert len(c.fetch_klines("BTCUSDT", Interval.H1, T0_MS, T0_MS + 10 * H)) == 2
    assert len(t.calls) == 2


def test_unclosed_bar_dropped() -> None:
    # Şimdi = 2. mumun içi → 2. mum (close_time >= now) dönmemeli.
    c, _, _ = client([ok([kline_row(0), kline_row(1)])], now_ms=T0_MS + H + 30 * 60_000)
    rows = c.fetch_klines("BTCUSDT", Interval.H1, T0_MS, T0_MS + 5 * H)
    assert [r[0] for r in rows] == [T0_MS]


def test_429_backoff_then_success() -> None:
    c, t, s = client(
        [HttpResponse(429, {"code": -1003}, {}), HttpResponse(429, {}, {}), ok([kline_row(0)])]
    )
    assert len(c.fetch_klines("BTCUSDT", Interval.H1, T0_MS, T0_MS)) == 1
    assert s.sleeps == [0.2, 0.4]
    assert len(t.calls) == 3


def test_429_gives_up_after_max_retries() -> None:
    c, _, s = client([HttpResponse(429, {}, {})] * 3, max_retries=2)
    with pytest.raises(RestError) as ei:
        c.fetch_klines("BTCUSDT", Interval.H1, T0_MS, T0_MS)
    assert ei.value.status == 429
    assert len(s.sleeps) == 2


def test_418_not_retried() -> None:
    c, t, s = client([HttpResponse(418, {}, {})])
    with pytest.raises(IpBannedError):
        c.fetch_klines("BTCUSDT", Interval.H1, T0_MS, T0_MS)
    assert len(t.calls) == 1
    assert s.sleeps == []


def test_503_service_unavailable_retried() -> None:
    c, _, s = client([HttpResponse(503, {"msg": "Service Unavailable."}, {}), ok([])])
    assert c.fetch_klines("BTCUSDT", Interval.H1, T0_MS, T0_MS) == []
    assert s.sleeps == [0.2]


def test_503_unknown_not_retried() -> None:
    body = {"msg": "Unknown error, please check your request or try again later."}
    c, t, _ = client([HttpResponse(503, body, {})])
    with pytest.raises(RestError):
        c.fetch_klines("BTCUSDT", Interval.H1, T0_MS, T0_MS)
    assert len(t.calls) == 1


def test_400_raises() -> None:
    c, _, _ = client([HttpResponse(400, {"code": -1121, "msg": "Invalid symbol."}, {})])
    with pytest.raises(RestError, match="Invalid symbol"):
        c.fetch_klines("XXX", Interval.H1, T0_MS, T0_MS)


def test_min_request_interval() -> None:
    t, s = FakeTransport([ok([kline_row(0)]), ok([])]), FakeSleeper()
    c = MarketDataClient(
        settings(min_request_interval_ms=250, kline_limit=1),
        t,
        s,
        FixedClock(ms_to_utc(T0_MS) + timedelta(days=30)),
    )
    c.fetch_klines("BTCUSDT", Interval.H1, T0_MS, T0_MS + 5 * H)
    assert s.sleeps == [0.25]


def test_bad_body_raises() -> None:
    c, _, _ = client([ok({"not": "a list"})])
    with pytest.raises(RestError):
        c.fetch_klines("BTCUSDT", Interval.H1, T0_MS, T0_MS)


def test_end_before_start() -> None:
    c, _, _ = client([])
    with pytest.raises(ValueError, match="end_ms"):
        c.fetch_klines("BTCUSDT", Interval.H1, T0_MS + 1, T0_MS)


def _fund(t: int) -> dict[str, object]:
    return {"symbol": "BTCUSDT", "fundingRate": "0.0001", "fundingTime": t, "markPrice": "1"}


def test_funding_pagination() -> None:
    t8 = 8 * H
    c, t, _ = client(
        [ok([_fund(T0_MS), _fund(T0_MS + t8)]), ok([_fund(T0_MS + 2 * t8)])], funding_limit=2
    )
    recs = c.fetch_funding("BTCUSDT", T0_MS, T0_MS + 10 * t8)
    assert [r["fundingTime"] for r in recs] == [T0_MS, T0_MS + t8, T0_MS + 2 * t8]
    assert t.calls[0][0].endswith(FUNDING_RATE_PATH)
    assert t.calls[1][1]["startTime"] == T0_MS + t8 + 1


def test_exchange_info() -> None:
    c, _, _ = client([ok({"symbols": [], "rateLimits": []})])
    assert c.fetch_exchange_info()["symbols"] == []


def test_exchange_info_bad_body() -> None:
    c, _, _ = client([ok([])])
    with pytest.raises(RestError):
        c.fetch_exchange_info()
