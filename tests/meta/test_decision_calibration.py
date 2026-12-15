from __future__ import annotations

import math
from decimal import Decimal

import numpy as np
import pytest

from dtb.contracts.enums import Direction
from dtb.models.calibration.calibrate import Calibrator, brier, calibration_curve, log_loss
from dtb.models.meta.decision import (
    PayoffError,
    PayoffReject,
    estimate_payoff,
    ev_net,
    select_direction,
    wilson_lower,
)
from dtb.sizing.kelly import half_kelly_fraction


@pytest.mark.parametrize(
    ("sl", "ss", "expected"),
    [
        (0.62, 0.50, Direction.LONG),
        (0.50, 0.62, Direction.SHORT),
        (0.54, 0.40, Direction.FLAT),  # min_score altında
        (0.60, 0.57, Direction.FLAT),  # fark < 0,05
        (math.nan, 0.9, Direction.FLAT),
    ],
)
def test_select_direction(sl: float, ss: float, expected: Direction) -> None:
    assert select_direction(sl, ss, min_score=0.55, min_margin=0.05) is expected


def test_ev_hand_case() -> None:
    # 0,5 × 0,02 − 0,45 × 0,015 = 0,01 − 0,00675 = 0,00325
    assert ev_net(0.5, 0.45, 0.02, 0.015) == pytest.approx(0.00325)


@pytest.mark.parametrize(
    "args", [(0.6, 0.5, 0.01, 0.01), (-0.1, 0.5, 0.01, 0.01), (0.5, 0.4, -0.01, 0.01)]
)
def test_ev_invalid(args: tuple[float, float, float, float]) -> None:
    with pytest.raises(ValueError):
        ev_net(*args)


def test_payoff_hand_case() -> None:
    # [0,02, 0,04, −0,01, −0,03, 0]: p₊ = p₋ = 0,4, p₀ = 0,2, G = 0,03, L = 0,02
    # s_G = s_L = 0,0141421; z = 1 → G_alt = 0,03 − 0,01 = 0,02; L_üst = 0,02 + 0,01 = 0,03
    p = estimate_payoff(np.array([0.02, 0.04, -0.01, -0.03, 0.0]), z=1.0, min_samples=5)
    assert (p.n, p.p_pos, p.p_neg) == (5, 0.4, 0.4)
    assert p.p_zero == pytest.approx(0.2)
    assert p.gain == pytest.approx(0.03) and p.loss == pytest.approx(0.02)
    assert p.gain_low == pytest.approx(0.02) and p.loss_high == pytest.approx(0.03)
    assert p.b == pytest.approx(1.5) and p.b_low == pytest.approx(2 / 3)


@pytest.mark.parametrize(
    ("r", "reason"),
    [
        ([0.01, -0.01], PayoffReject.TOO_FEW_SAMPLES),
        ([0.01, -0.01, -0.02, -0.03, 0.0], PayoffReject.NO_WINS),
        ([0.01, 0.02, -0.03, 0.01, 0.0], PayoffReject.NO_LOSSES),
        ([0.01, 0.02, -0.03, -0.01, math.nan], PayoffReject.NON_FINITE),
    ],
)
def test_payoff_rejections(r: list[float], reason: PayoffReject) -> None:
    with pytest.raises(PayoffError) as ei:
        estimate_payoff(np.array(r), z=1.0, min_samples=5)
    assert ei.value.reason is reason


def test_wilson_known_value() -> None:
    # p = 0,5, n = 100, z = 1,96 → 0,40383
    assert wilson_lower(0.5, 100, 1.96) == pytest.approx(0.40383, abs=1e-5)
    assert wilson_lower(0.58, 1000, 1.645) < 0.58


def test_conservative_kelly_pipeline_shrinks() -> None:
    # p_alt ve b_alt ile Kelly, nokta tahminli Kelly'den küçük olmalı.
    pay = estimate_payoff(
        np.array([0.02, 0.04, 0.03, -0.01, -0.02, -0.015] * 50), z=1.645, min_samples=100
    )
    f_point = half_kelly_fraction(Decimal(str(pay.p_pos)), Decimal(str(pay.b)))
    p_low = wilson_lower(pay.p_pos, pay.n, 1.645)
    f_low = half_kelly_fraction(Decimal(str(p_low)), Decimal(str(pay.b_low)))
    assert f_low < f_point


def miscalibrated(n: int = 4000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    true_p = rng.uniform(0.2, 0.8, n)
    y = (rng.uniform(size=n) < true_p).astype(int)
    scores = true_p**3  # belirgin biçimde aşağı kaymış skorlar
    return scores, y


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_calibration_improves_brier(method: str) -> None:
    s, y = miscalibrated()
    cal = Calibrator.fit(s[:2000], y[:2000], method)  # type: ignore[arg-type]
    p = cal.predict(s[2000:])
    assert brier(p, y[2000:]) < brier(s[2000:], y[2000:])
    assert log_loss(p, y[2000:]) < log_loss(s[2000:], y[2000:])
    order = np.argsort(s[2000:])
    assert (np.diff(p[order]) >= -1e-12).all()  # monoton


def test_calibration_validation() -> None:
    with pytest.raises(ValueError):
        Calibrator.fit(np.array([0.2, 1.2]), np.array([0, 1]), "platt")
    with pytest.raises(ValueError):
        Calibrator.fit(np.array([0.2, 0.4]), np.array([1, 1]), "platt")


def test_calibration_curve_counts() -> None:
    s, y = miscalibrated(500)
    curve = calibration_curve(s, y, 10)
    assert sum(c for _, _, c in curve) == 500
