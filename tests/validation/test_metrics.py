from __future__ import annotations

import math

import numpy as np
import pytest

from dtb.validation.metrics import (
    daily_returns,
    max_drawdown,
    profit_factor,
    sharpe,
    sortino,
    summarize,
)


def test_hand_case() -> None:
    e = np.array([100.0, 110.0, 99.0])
    r = daily_returns(e)
    assert r == pytest.approx([0.1, -0.1])
    assert sharpe(r) == pytest.approx(0.0, abs=1e-12)
    assert max_drawdown(e) == pytest.approx(0.1)  # 1 − 99/110


def test_sharpe_sortino_formula() -> None:
    r = np.array([0.02, -0.01, 0.03])
    m = 0.04 / 3
    sd = math.sqrt(((0.02 - m) ** 2 + (-0.01 - m) ** 2 + (0.03 - m) ** 2) / 2)
    assert sharpe(r) == pytest.approx(m / sd * math.sqrt(365))
    dd = math.sqrt(0.01**2 / 3)
    assert sortino(r) == pytest.approx(m / dd * math.sqrt(365))


def test_profit_factor() -> None:
    assert profit_factor(np.array([10.0, -5.0, 5.0])) == pytest.approx(3.0)
    assert profit_factor(np.array([1.0])) == math.inf
    assert profit_factor(np.array([-1.0])) == 0.0


def test_summarize() -> None:
    m = summarize(np.array([100.0, 101.0, 102.01]), np.array([1.0, -0.5, 1.51]))
    assert m.days == 2 and m.trades == 3
    assert m.total_return == pytest.approx(0.0201)
    assert m.win_rate == pytest.approx(2 / 3)


def test_invalid_equity() -> None:
    with pytest.raises(ValueError):
        daily_returns(np.array([100.0]))
    with pytest.raises(ValueError):
        daily_returns(np.array([100.0, -1.0]))
