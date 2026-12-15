from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pytest

from dtb.contracts.enums import Side
from dtb.costs import CostConfigMissingError, CostModel, funding_cashflow, load_cost_settings
from tests.engine.helpers import SETTINGS

D = Decimal
ROOT = Path(__file__).resolve().parents[2]


def test_base_config_vip0_fees() -> None:
    # Binance USDⓈ-M Regular User (VIP 0) USDT: maker 0,0200%, taker 0,0500% (2026-12-15).
    s = load_cost_settings(ROOT / "config" / "costs.yaml")
    assert s.maker_fee == D("0.0002") and s.taker_fee == D("0.0005")
    assert s.stress_multipliers == (D(1), D("1.5"), D(2))


def test_missing_fees_rejected() -> None:
    s = load_cost_settings(ROOT / "config" / "costs.yaml").model_copy(update={"maker_fee": None})
    with pytest.raises(CostConfigMissingError):
        CostModel(s)


def test_commission_hand_case() -> None:
    # 400 USDT × 0,0005 = 0,2 USDT; maker: 400 × 0,0002 = 0,08
    m = CostModel(SETTINGS)
    assert m.commission(D(400), is_maker=False) == D("0.2")
    assert m.commission(D(400), is_maker=True) == D("0.08")


def test_commission_stressed() -> None:
    # 2× stres: 400 × 0,0005 × 2 = 0,4
    assert CostModel(SETTINGS, D(2)).commission(D(400), is_maker=False) == D("0.4")


def test_execution_price_hand_case() -> None:
    # (1 + 2) bps = 3 bps; 100 × 1,0003 = 100,03 / 100 × 0,9997 = 99,97
    m = CostModel(SETTINGS)
    assert m.execution_price(D(100), Side.BUY) == D("100.03")
    assert m.execution_price(D(100), Side.SELL) == D("99.97")


def test_execution_price_stressed() -> None:
    # 1,5× stres: 4,5 bps → 100,045 / 99,955
    m = CostModel(SETTINGS, D("1.5"))
    assert m.execution_price(D(100), Side.BUY) == D("100.045")
    assert m.execution_price(D(100), Side.SELL) == D("99.955")


def test_invalid_inputs() -> None:
    m = CostModel(SETTINGS)
    with pytest.raises(ValueError):
        m.commission(D(-1), is_maker=False)
    with pytest.raises(ValueError):
        m.execution_price(D(0), Side.BUY)
    with pytest.raises(ValueError):
        CostModel(SETTINGS, D("0.5"))


@pytest.mark.parametrize(
    ("qty", "rate", "expected"),
    [
        # long 0,01 BTC, mark 40000, oran +0,0001 → öder 0,04
        (D("0.01"), D("0.0001"), D("-0.04")),
        # short alır
        (D("-0.01"), D("0.0001"), D("0.04")),
        # negatif oranda long alır
        (D("0.01"), D("-0.0001"), D("0.04")),
    ],
)
def test_funding_cashflow(qty: Decimal, rate: Decimal, expected: Decimal) -> None:
    assert funding_cashflow(qty, D(40000), rate) == expected
