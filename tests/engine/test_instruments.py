from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pytest

from dtb.contracts.enums import Side
from dtb.engine.instruments import load_instruments
from tests.engine.helpers import SPEC

D = Decimal
ROOT = Path(__file__).resolve().parents[2]


def test_round_qty_down() -> None:
    assert SPEC.round_qty_down(D("0.0049")) == D("0.004")
    assert SPEC.round_qty_down(D("0.005")) == D("0.005")
    assert SPEC.round_qty_down(D("0.0009")) == D("0")


def test_round_price_adverse() -> None:
    assert SPEC.round_price_adverse(D("100.03"), Side.BUY) == D("100.1")
    assert SPEC.round_price_adverse(D("100.03"), Side.SELL) == D("100.0")
    assert SPEC.round_price_adverse(D("100.1"), Side.BUY) == D("100.1")


def test_negative_qty() -> None:
    with pytest.raises(ValueError):
        SPEC.round_qty_down(D("-1"))


def test_base_instruments_match_exchange_info_snapshot() -> None:
    # Beklenen değerler 2026-12-15 exchangeInfo anlık görüntüsünden (config yorumunda).
    inst = load_instruments(ROOT / "config" / "instruments.yaml")
    assert inst["BTCUSDT"].tick_size == D("0.1")
    assert inst["BTCUSDT"].step_size == D("0.001")
    assert inst["BTCUSDT"].min_notional == D("50")
    assert inst["ETHUSDT"].tick_size == D("0.01")
    assert inst["ETHUSDT"].min_notional == D("20")


def test_key_mismatch(tmp_path: Path) -> None:
    p = tmp_path / "i.yaml"
    p.write_text(
        "instruments:\n  ETHUSDT:\n    symbol: BTCUSDT\n    tick_size: '0.1'\n"
        "    step_size: '0.001'\n    min_qty: '0.001'\n    min_notional: '100'\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="anahtar"):
        load_instruments(p)
