from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from dtb.engine.execution import load_execution_settings
from dtb.labeling.triple_barrier import load_label_settings
from dtb.validation.search import (
    apply_candidate,
    daily_sharpe,
    deflated_sharpe,
    expected_max_sharpe,
    load_search_settings,
    pbo_cscv,
    pick,
)

ROOT = Path(__file__).resolve().parents[2]


def test_config_and_apply_candidate() -> None:
    s = load_search_settings(ROOT / "config" / "search.yaml")
    ls = load_label_settings(ROOT / "config" / "labeling.yaml")
    ex = load_execution_settings(ROOT / "config" / "execution.yaml")
    assert ex.entry == "market"  # varsayılan davranış değişmedi
    ls2, ex2 = apply_candidate(s, "l72_s15", ls, ex)
    assert (ls2.max_hold_hours, ls2.stop_mult, ls2.take_profit_mult) == (72, 1.5, 3.0)
    assert ex2.limit_entry and ex2.maker_take_profit
    assert ls2.vol_ewm_span_hours == ls.vol_ewm_span_hours
    with pytest.raises(KeyError):
        apply_candidate(s, "yok", ls, ex)


def test_pick_respects_min_trades_and_ties() -> None:
    scores = {"a": (0.002, 50.0), "b": (0.001, 500.0), "c": (0.001, 400.0)}
    assert pick(scores, 100) == "b"  # a az işlemli; b ve c eşit → ada göre
    assert pick(scores, 10) == "a"
    assert pick(scores, 1000) is None


def test_expected_max_sharpe_grows_with_trials() -> None:
    assert expected_max_sharpe(0.01, 1) == 0.0
    a, b = expected_max_sharpe(0.01, 2), expected_max_sharpe(0.01, 100)
    assert 0 < a < b
    # N=100, σ_SR=0.1 → yaklaşık 0.1 × 2.53
    assert b == pytest.approx(0.1 * 2.53, abs=0.01)


def test_dsr_penalizes_many_trials() -> None:
    rng = np.random.default_rng(0)
    r = rng.normal(0.002, 0.01, 1000)  # günlük SR ≈ 0.2
    one = deflated_sharpe(r, np.array([daily_sharpe(r)]))
    many = deflated_sharpe(r, rng.normal(0, 0.1, 50))
    assert one.sr0 == 0.0
    assert one.dsr > 0.99
    assert many.sr0 > one.sharpe
    assert many.dsr < 0.5


def test_pbo_extremes() -> None:
    rng = np.random.default_rng(1)
    blocks_good = []
    for _ in range(6):
        b = rng.normal(0, 0.01, (200, 5))
        b[:, 2] += 0.005  # aday 2 her blokta açıkça en iyi
        blocks_good.append(b)
    assert pbo_cscv(blocks_good).pbo == 0.0
    noise = [rng.normal(0, 0.01, (200, 8)) for _ in range(6)]
    res = pbo_cscv(noise)
    assert res.n_splits == math.comb(6, 3)
    assert 0.2 <= res.pbo <= 0.8
    with pytest.raises(ValueError):
        pbo_cscv(noise[:5])


def test_align_matches_by_calendar_day_not_position() -> None:
    from dtb.validation.run_search import _align  # noqa: PLC0415

    a = (["2024-01-02", "2024-01-03"], np.array([0.01, 0.02]))
    b = (["2024-01-03", "2024-01-04"], np.array([0.03, 0.04]))
    m = _align([a, b])
    # Ortak gün yalnız 2024-01-03: a'nın 2. getirisi, b'nin 1. getirisi.
    assert m.shape == (1, 2)
    assert m[0].tolist() == [0.02, 0.03]


def test_align_accepts_research_record_format() -> None:
    """Regresyon: research._result kaydı daily_equity'ye başlangıç noktasını ekler
    (len = len(dates) + 1); getiri dizisi dates ile aynı uzunlukta olmalı."""
    from dtb.validation.run_search import _align, _returns  # noqa: PLC0415

    rec_a = (["2024-01-01", "2024-01-02"], [100.0, 101.0, 99.99])  # (dates, daily_equity)
    rec_b = (["2024-01-02", "2024-01-03"], [100.0, 102.0, 102.0])
    series = [(dates, _returns(eq)) for dates, eq in (rec_a, rec_b)]
    m = _align(series)
    assert m.shape == (1, 2)  # ortak gün 2024-01-02
    assert m[0].tolist() == pytest.approx([-0.01, 0.02])
