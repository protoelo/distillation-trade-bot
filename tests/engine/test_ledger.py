from __future__ import annotations

from datetime import timedelta
from decimal import Decimal

import pytest

from dtb.contracts.enums import Side
from dtb.contracts.models import Fill
from dtb.engine.ledger import EntryKind, Ledger
from tests.engine.helpers import T0

D = Decimal


def fill(tid: str, side: Side, qty: str, price: str, fee: str, *, sym: str = "BTCUSDT") -> Fill:
    return Fill(
        client_order_id="c" + tid,
        trade_id=tid,
        symbol=sym,
        side=side,
        ts=T0 + timedelta(minutes=int(tid)),
        price=D(price),
        qty=D(qty),
        commission=D(fee),
        commission_asset="USDT",
        is_maker=False,
    )


def funded() -> Ledger:
    led = Ledger()
    led.deposit(T0, D(1000))
    return led


def test_round_trip_hand_case() -> None:
    # Al 0,01 @ 40000 (komisyon 0,2) → sat 0,01 @ 41000 (komisyon 0,205)
    # PnL = (41000 − 40000) × 0,01 = 10; nakit = 1000 − 0,2 + 10 − 0,205 = 1009,595
    led = funded()
    assert led.apply_fill(fill("1", Side.BUY, "0.01", "40000", "0.2")) == 0
    assert led.cash == D("999.8")
    assert led.apply_fill(fill("2", Side.SELL, "0.01", "41000", "0.205")) == D("10")
    assert led.cash == D("1009.595")
    assert led.position("BTCUSDT") == (D(0), D(0))
    assert led.total(EntryKind.COMMISSION) == D("-0.405")


def test_short_round_trip() -> None:
    # Short 0,02 @ 2000, kapat @ 1900 → PnL = (1900 − 2000) × 0,02 × (−1) = +2
    led = funded()
    led.apply_fill(fill("1", Side.SELL, "0.02", "2000", "0", sym="ETHUSDT"))
    assert led.apply_fill(fill("2", Side.BUY, "0.02", "1900", "0", sym="ETHUSDT")) == D(2)


def test_average_entry() -> None:
    # 1 @ 100 + 3 @ 200 → ort = 700 / 4 = 175
    led = funded()
    led.apply_fill(fill("1", Side.BUY, "1", "100", "0"))
    led.apply_fill(fill("2", Side.BUY, "3", "200", "0"))
    assert led.position("BTCUSDT") == (D(4), D(175))


def test_partial_close_keeps_avg() -> None:
    led = funded()
    led.apply_fill(fill("1", Side.BUY, "4", "175", "0"))
    assert led.apply_fill(fill("2", Side.SELL, "1", "185", "0")) == D(10)
    assert led.position("BTCUSDT") == (D(3), D(175))


def test_flip() -> None:
    # long 0,01 @ 100, sat 0,03 @ 110 → PnL 0,1; yeni short 0,02 @ 110
    led = funded()
    led.apply_fill(fill("1", Side.BUY, "0.01", "100", "0"))
    assert led.apply_fill(fill("2", Side.SELL, "0.03", "110", "0")) == D("0.1")
    assert led.position("BTCUSDT") == (D("-0.02"), D(110))


def test_funding_and_equity() -> None:
    # long 0,01 @ 40000; funding oranı 0,0001, mark 40000 → −0,04
    # equity @ mark 40500 = 1000 − 0,04 + 0,01 × 500 = 1004,96
    led = funded()
    led.apply_fill(fill("1", Side.BUY, "0.01", "40000", "0"))
    assert led.apply_funding(T0, "BTCUSDT", D(40000), D("0.0001"), "f1") == D("-0.04")
    assert led.equity({"BTCUSDT": D(40500)}) == D("1004.96")


def test_funding_flat_no_entry() -> None:
    led = funded()
    assert led.apply_funding(T0, "BTCUSDT", D(1), D("0.01"), "f") == 0
    assert len(led.journal) == 1


def test_duplicate_trade_rejected() -> None:
    led = funded()
    led.apply_fill(fill("1", Side.BUY, "0.01", "100", "0"))
    with pytest.raises(ValueError, match="zaten"):
        led.apply_fill(fill("1", Side.BUY, "0.01", "100", "0"))


def test_missing_mark() -> None:
    led = funded()
    led.apply_fill(fill("1", Side.BUY, "0.01", "100", "0"))
    with pytest.raises(KeyError):
        led.equity({})


def test_snapshot_contract() -> None:
    led = funded()
    led.apply_fill(fill("1", Side.SELL, "0.5", "100", "0"))
    p = led.snapshot("BTCUSDT", T0)
    assert p.qty == D("-0.5") and p.entry_price == D(100)
