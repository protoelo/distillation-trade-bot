from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hmmlearn.hmm import GaussianHMM

from dtb.models.direction.model import DirectionModel
from dtb.models.settings import LgbmSettings, TeacherSettings, load_model_settings
from dtb.models.student_lgbm.model import InvalidRegimeOutputError, StudentLGBM
from dtb.models.teacher.hmm import TeacherHMM
from dtb.validation.folds import load_validation_settings

ROOT = Path(__file__).resolve().parents[2]
MS = load_model_settings(ROOT / "config" / "models.yaml")
FAST = MS.direction.model_copy(update={"num_boost_round": 40, "min_data_in_leaf": 20})
TS = TeacherSettings(
    n_states=2,
    covariance_type="diag",
    n_iter=50,
    tol=1e-4,
    horizon_hours=3,
    observations=("ret", "vol"),
    order_states_by="vol",
)


def regimes(n: int = 600, seed: int = 0) -> np.ndarray:
    """Düşük ve yüksek oynaklık blokları: (ret, vol)."""
    rng = np.random.default_rng(seed)
    blocks = []
    for i in range(n // 100):
        hi = i % 2 == 1
        ret = rng.normal(0, 3.0 if hi else 0.5, 100)
        vol = rng.normal(3.0 if hi else 0.5, 0.1, 100)
        blocks.append(np.column_stack([ret, vol]))
    return np.vstack(blocks)


def test_config_consistency() -> None:
    v = load_validation_settings(ROOT / "config" / "validation.yaml")
    assert MS.teacher.horizon_hours == v.teacher_horizon_hours
    assert MS.teacher.order_states_by in MS.teacher.observations


# --- Öğretmen ---


def test_teacher_posteriors_and_order() -> None:
    x = regimes()
    t = TeacherHMM.fit(x, TS, seed=1)
    q, valid = t.bounded_posteriors(x)
    assert np.allclose(q.sum(axis=1), 1)
    assert valid[:-3].all() and not valid[-3:].any()
    # Sıralı durum 0 = düşük oynaklık: ilk blokta (düşük) baskın.
    assert q[10:90, 0].mean() > 0.9
    assert q[110:190, 1].mean() > 0.9


def test_teacher_matches_reference_smoother() -> None:
    # q(t) = P(z_t | x_1..x_{t+h}) → hmmlearn'ün x[:t+h+1] üzerindeki tam smoothing'i ile aynı.
    x = regimes(300)
    t = TeacherHMM.fit(x, TS, seed=2)
    q, _ = t.bounded_posteriors(x)
    ref_model: GaussianHMM = t.model
    xs = t.scaler.transform(x)
    for i in (5, 50, 150, 250):
        ref = ref_model.predict_proba(xs[: i + TS.horizon_hours + 1])[i][t.order]
        assert np.allclose(q[i], ref, atol=1e-8)


def test_teacher_bounded_horizon_no_further_future() -> None:
    x = regimes(300)
    t = TeacherHMM.fit(x, TS, seed=3)
    q, _ = t.bounded_posteriors(x)
    x2 = x.copy()
    x2[154:] += 50.0  # t=150, h=3 → 154 ve sonrası q(150)'yi etkilememeli
    q2, _ = t.bounded_posteriors(x2)
    assert np.allclose(q[:151], q2[:151])


def test_teacher_deterministic_and_train_only_scaler() -> None:
    x = regimes()
    a = TeacherHMM.fit(x[:400], TS, seed=5)
    b = TeacherHMM.fit(x[:400], TS, seed=5)
    assert np.array_equal(a.bounded_posteriors(x)[0], b.bounded_posteriors(x)[0])
    assert np.allclose(a.scaler.mean_, x[:400].mean(axis=0))


def test_teacher_rejects_nan() -> None:
    x = regimes()
    x[3, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        TeacherHMM.fit(x, TS, seed=1)


# --- Öğrenci ---


def student_data(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(800, 3))
    p = 1 / (1 + np.exp(-3 * x[:, 0]))
    return x, np.column_stack([p, 1 - p])


def test_student_normalized_and_deterministic() -> None:
    x, q = student_data()
    names = ["a", "b", "c"]
    s1 = StudentLGBM.fit(x, q, names, FAST, seed=7)
    s2 = StudentLGBM.fit(x, q, names, FAST, seed=7)
    p1, p2 = s1.predict(x), s2.predict(x)
    assert np.allclose(p1.sum(axis=1), 1)
    assert np.array_equal(p1, p2)
    assert np.corrcoef(p1[:, 0], q[:, 0])[0, 1] > 0.8


def test_student_rejects_bad_targets() -> None:
    x, q = student_data()
    with pytest.raises(ValueError):
        StudentLGBM.fit(x, q * 2, ["a", "b", "c"], FAST, seed=1)


class _Zero:
    def predict(self, x: Any) -> np.ndarray:
        return np.zeros(len(x))


def test_student_zero_sum_rejected() -> None:
    s = StudentLGBM([_Zero(), _Zero()], ["a"])  # type: ignore[list-item]
    with pytest.raises(InvalidRegimeOutputError):
        s.predict(np.zeros((2, 1)))


# --- Yön ---


def test_direction_learns_and_deterministic() -> None:
    rng = np.random.default_rng(3)
    x = rng.normal(size=(1500, 4))
    y = (x[:, 1] + 0.5 * rng.normal(size=1500) > 0).astype(int)
    names = ["f0", "f1", "f2", "regime_0"]
    m1 = DirectionModel.fit(x, y, names, FAST, seed=11)
    m2 = DirectionModel.fit(x, y, names, FAST, seed=11)
    s = m1.score(x)
    assert np.array_equal(s, m2.score(x))
    assert ((s > 0.5) == y).mean() > 0.8


@pytest.mark.parametrize(
    ("y", "names", "match"),
    [
        (np.zeros(10, dtype=int), ["a"], "tek sınıf"),
        (np.array([0, 1] * 5), ["teacher_q0"], "öğretmen"),
        (np.array([0, 2] * 5), ["a"], "0/1"),
    ],
)
def test_direction_rejections(y: np.ndarray, names: list[str], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        DirectionModel.fit(np.zeros((10, 1)), y, names, FAST, seed=1)


def test_lgbm_params_seeded() -> None:
    p = LgbmSettings.model_validate(MS.direction.model_dump()).params("binary", 9)
    assert p["seed"] == 9 and p["deterministic"] is True and p["num_threads"] == 1
    assert "num_boost_round" not in p


def test_filtered_is_causal_and_matches_forward() -> None:
    x = regimes(300)
    t = TeacherHMM.fit(x, TS, seed=4)
    f = t.filtered_posteriors(x)
    x2 = x.copy()
    x2[200:] += 40.0
    assert np.allclose(f[:200], t.filtered_posteriors(x2)[:200])
    assert np.allclose(f.sum(axis=1), 1)


def test_fit_with_lengths() -> None:
    x = regimes(400)
    t = TeacherHMM.fit(x, TS, seed=4, lengths=[200, 200])
    assert t.bounded_posteriors(x[:200])[0].shape == (200, 2)
    with pytest.raises(ValueError, match="lengths"):
        TeacherHMM.fit(x, TS, seed=4, lengths=[100])
