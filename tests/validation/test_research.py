"""Araştırma hattı: sentetik veriyle kollar, sızıntı ve backtest bağlantısı."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from dtb.config import load_settings
from dtb.engine.decision import load_decision_settings
from dtb.models.settings import ModelSettings, load_model_settings
from dtb.validation.folds import ValidationSettings, outer_folds
from dtb.validation.research import (
    ARMS,
    ResearchContext,
    SymbolInputs,
    backtest_arm,
    fold_signals,
    wide_events,
)
from dtb.validation.run_research import LABEL_COLUMNS, shuffle_labels
from tests.engine.helpers import SETTINGS, SPEC

ROOT = Path(__file__).resolve().parents[2]
DS = load_decision_settings(ROOT / "config" / "decision.yaml")
LIMITS = load_settings(ROOT / "config" / "base.yaml").risk
VS = ValidationSettings(
    research_start=date(2021, 1, 1),
    holdout_start=date(2021, 7, 1),
    outer_folds=2,
    min_train_days=120,
    inner_folds=3,
    embargo_hours=24,
    teacher_horizon_hours=12,
    seeds=(1, 2, 3, 4, 5),
)
FEATS = ["ret_1h", "ret_24h", "vol_24h", "range_24h"]
SYMS = ["BTCUSDT", "ETHUSDT"]


def small_models() -> ModelSettings:
    ms = load_model_settings(ROOT / "config" / "models.yaml")
    small = ms.lgbm_common.model_copy(
        update={"num_boost_round": 15, "min_data_in_leaf": 30, "learning_rate": 0.3}
    )
    return ms.model_copy(
        update={
            "teacher": ms.teacher.model_copy(update={"n_iter": 20}),
            "student": small,
            "direction": small,
        }
    )


def synthetic_events(seed: int = 0) -> pl.DataFrame:
    """İki rejimli sentetik saatlik olaylar; ret_24h işareti sonucu hafifçe öngörür."""
    rng = np.random.default_rng(seed)
    t = [datetime(2021, 1, 1, tzinfo=UTC) + timedelta(hours=i) for i in range(24 * 181)]
    frames = []
    for k, sym in enumerate(SYMS):
        n = len(t)
        regime = (np.arange(n) // 500 + k) % 2
        vol = np.where(regime == 1, 0.02, 0.005) * (1 + 0.1 * rng.standard_normal(n))
        ret24 = rng.standard_normal(n) * vol * 5
        edge = 0.25 * np.sign(ret24)
        win_long = rng.random(n) < 0.45 + edge
        win_short = rng.random(n) < 0.45 - edge
        net_long = np.where(win_long, 0.015, -0.01)
        net_short = np.where(win_short, 0.015, -0.01)
        frames.append(
            pl.DataFrame(
                {
                    "symbol": [sym] * n,
                    "decision_time": t,
                    "label_end_time": [x + timedelta(hours=24) for x in t],
                    "sigma": np.abs(vol),
                    "stop_frac": np.abs(vol) * 4.9,
                    "tp_frac": np.abs(vol) * 7.35,
                    "net_long": net_long,
                    "net_short": net_short,
                    "meta_long": win_long.astype(np.int8),
                    "meta_short": win_short.astype(np.int8),
                    "ret_1h": rng.standard_normal(n) * vol,
                    "ret_24h": ret24,
                    "vol_24h": np.abs(vol),
                    "range_24h": np.abs(vol) * 3 + 0.001 * rng.random(n),
                    "reference_price": pl.Series([Decimal(100)] * n, dtype=pl.Decimal(38, 10)),
                }
            )
        )
    return pl.concat(frames).with_columns(
        pl.col("decision_time").dt.cast_time_unit("ms"),
        pl.col("label_end_time").dt.cast_time_unit("ms"),
    )


def ctx() -> ResearchContext:
    return ResearchContext(
        feats=FEATS, ms=small_models(), seed=11, symbols=SYMS, label_span=timedelta(hours=25)
    )


@pytest.fixture(scope="module")
def fold0() -> tuple[dict[str, object], dict[str, object]]:
    ev = synthetic_events()
    out, rep = fold_signals(ev, outer_folds(VS)[0], VS, DS, ctx())
    return out, rep  # type: ignore[return-value]


def test_wide_events_pairs_directions() -> None:
    t0 = datetime(2024, 1, 1, 1, tzinfo=UTC)
    labels = pl.DataFrame(
        {
            "symbol": ["BTCUSDT", "BTCUSDT"],
            "decision_time": [t0, t0],
            "direction": ["long", "short"],
            "sigma": [0.01, 0.01],
            "stop_frac": [0.05, 0.05],
            "tp_frac": [0.07, 0.07],
            "net_ret": [Decimal("0.01"), Decimal("-0.02")],
            "meta_label": [1, 0],
            "label_end_time": [t0 + timedelta(hours=3), t0 + timedelta(hours=5)],
        }
    )
    feats = pl.DataFrame({"symbol": ["BTCUSDT"], "decision_time": [t0], "ret_1h": [0.1]})
    bars = pl.DataFrame({"symbol": ["BTCUSDT"], "available_at": [t0], "close": [100.0]})
    w = wide_events(labels, feats, bars)
    assert w.height == 1
    r = w.row(0, named=True)
    assert (r["net_long"], r["net_short"]) == (0.01, -0.02)
    assert (r["meta_long"], r["meta_short"]) == (1, 0)
    assert r["label_end_time"] == t0 + timedelta(hours=5)
    assert r["reference_price"] == 100.0


def test_all_arms_produce_test_window_signals(fold0) -> None:  # type: ignore[no-untyped-def]
    out, rep = fold0
    f = outer_folds(VS)[0]
    assert set(out) == set(ARMS), rep
    for arm, sig in out.items():
        s = sig.signals
        assert s.height > 0
        assert s["decision_time"].min() >= f.test_start
        assert s["decision_time"].max() < f.test_end
        assert s["score_long"].is_between(0, 1).all(), arm
    for arm in ("E", "F", "G"):
        s = out[arm]
        assert {"p_meta_long", "p_meta_short"} <= set(s.signals.columns)
        assert s.payoff_long is not None and s.n_calibration > 0


def test_test_labels_do_not_leak(fold0) -> None:  # type: ignore[no-untyped-def]
    """Test dönemindeki sonuçları değiştirmek test sinyallerini değiştirmemeli."""
    out, _ = fold0
    f = outer_folds(VS)[0]
    ev = synthetic_events()
    in_test = pl.col("decision_time") >= f.test_start
    flipped = ev.with_columns(
        pl.when(in_test)
        .then(1 - pl.col("meta_long"))
        .otherwise(pl.col("meta_long"))
        .alias("meta_long"),
        pl.when(in_test).then(-pl.col("net_long")).otherwise(pl.col("net_long")).alias("net_long"),
    )
    out2, _ = fold_signals(flipped, f, VS, DS, ctx())
    for arm in ARMS:
        assert out[arm].signals.equals(out2[arm].signals), arm


def test_backtest_arm_runs(fold0) -> None:  # type: ignore[no-untyped-def]
    out, _ = fold0
    f = outer_folds(VS)[0]
    start, end = f.test_start, f.test_end + timedelta(hours=30)
    n = int((end - start).total_seconds() // 60)
    dec = pl.Decimal(38, 10)
    px = pl.Series([Decimal(100)] * n, dtype=dec)
    bars = pl.DataFrame(
        {
            "open_time": [start + timedelta(minutes=i) for i in range(n)],
            "open": px,
            "high": px + Decimal("0.5"),
            "low": px - Decimal("0.5"),
            "close": px,
        }
    ).with_columns(pl.col("open_time").dt.cast_time_unit("ms"))
    fund = pl.DataFrame(
        {"funding_time": [start], "funding_rate": pl.Series([Decimal(0)], dtype=dec)}
    ).with_columns(pl.col("funding_time").dt.cast_time_unit("ms"))
    inputs = {
        s: SymbolInputs(s, pl.DataFrame(), bars, fund, SPEC.model_copy(update={"symbol": s}))
        for s in SYMS
    }
    res = backtest_arm(
        out["B"],
        inputs,
        f,
        "B",
        stress=Decimal(1),
        initial_equity=Decimal(10_000),
        ds=DS,
        limits=LIMITS,
        cost_settings=SETTINGS,
        max_hold=timedelta(hours=24),
    )
    assert res["arm"] == "B" and res["stress"] == 1.0
    assert res["daily_equity"][0] == 10_000.0


def test_shuffle_labels_keeps_marginals_and_features() -> None:
    ev = synthetic_events()
    sh = shuffle_labels(ev, 3)
    assert sh.columns == ev.columns
    assert sh.drop(LABEL_COLUMNS).equals(ev.drop(LABEL_COLUMNS))
    for sym in SYMS:
        a = ev.filter(pl.col("symbol") == sym)
        b = sh.filter(pl.col("symbol") == sym)
        for c in LABEL_COLUMNS:
            assert a[c].sort().equals(b[c].sort())
        assert not a["meta_long"].equals(b["meta_long"])
    # Uzun/kısa çifti birlikte taşınır.
    pairs = set(sh.select("net_long", "meta_long").iter_rows())
    assert pairs <= set(ev.select("net_long", "meta_long").iter_rows())


def test_meta_fit_cal_score_parts_are_disjoint_and_purged() -> None:
    from unittest.mock import patch  # noqa: PLC0415

    from dtb.validation import research as r  # noqa: PLC0415

    seen: list[tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]] = []
    original = r._fit_meta

    def spy(fit, cal, score, *args):  # type: ignore[no-untyped-def]
        seen.append((fit, cal, score))
        return original(fit, cal, score, *args)

    with patch.object(r, "_fit_meta", spy):
        fold_signals(synthetic_events(), outer_folds(VS)[0], VS, DS, ctx())
    assert seen
    for fit, cal, score in seen:
        s0, c0 = _dt(score, "decision_time", "min"), _dt(cal, "decision_time", "min")
        assert _dt(fit, "label_end_time", "max") < c0
        assert _dt(cal, "label_end_time", "max") < s0
        assert _dt(cal, "decision_time", "max") < s0


def _dt(df: pl.DataFrame, col: str, how: str) -> datetime:
    v = df[col].min() if how == "min" else df[col].max()
    assert isinstance(v, datetime)
    return v


def test_load_symbol_cuts_everything_at_holdout(tmp_path: Path) -> None:
    from dtb.validation.run_research import load_symbol  # noqa: PLC0415

    h = datetime(2024, 1, 1, 2, tzinfo=UTC)
    t = [datetime(2024, 1, 1, tzinfo=UTC) + timedelta(minutes=30 * i) for i in range(8)]
    for sub in ("klines", "fundingRate"):
        (tmp_path / "data" / "clean" / sub).mkdir(parents=True)
    (tmp_path / "data" / "features").mkdir(parents=True)
    k = pl.DataFrame({"open_time": t, "available_at": t})
    k.write_parquet(tmp_path / "data" / "clean" / "klines" / "BTCUSDT_1h.parquet")
    k.write_parquet(tmp_path / "data" / "clean" / "klines" / "BTCUSDT_1m.parquet")
    pl.DataFrame({"funding_time": t}).write_parquet(
        tmp_path / "data" / "clean" / "fundingRate" / "BTCUSDT_events.parquet"
    )
    pl.DataFrame({"decision_time": t}).write_parquet(
        tmp_path / "data" / "features" / "BTCUSDT_1h_v1.parquet"
    )
    b1h, b1m, fund, ft = load_symbol(tmp_path, "BTCUSDT", h)
    assert _dt(b1h, "available_at", "max") < h
    assert _dt(b1m, "open_time", "max") + timedelta(minutes=1) <= h
    assert _dt(fund, "funding_time", "max") < h
    assert _dt(ft, "decision_time", "max") < h


def _falling_market(hours: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Testere dişi piyasa: her saat 100'den başlayıp dakikada %0,03 düşer; her saat güçlü long
    sinyali → her işlem stop'la kaybeder (fiyat seviyesi sabit kalır, tick etkisi yok)."""
    t0 = datetime(2024, 1, 1, tzinfo=UTC)
    n = hours * 60
    px = [Decimal(100) * Decimal("0.9997") ** (i % 60) for i in range(n)]
    q = [p.quantize(Decimal("0.01")) for p in px]
    dec = pl.Decimal(38, 10)
    bars = pl.DataFrame(
        {
            "open_time": [t0 + timedelta(minutes=i) for i in range(n)],
            "open": pl.Series(q, dtype=dec),
            "high": pl.Series(q, dtype=dec),
            "low": pl.Series([p - Decimal("0.02") for p in q], dtype=dec),
            "close": pl.Series([p - Decimal("0.01") for p in q], dtype=dec),
        }
    ).with_columns(pl.col("open_time").dt.cast_time_unit("ms"))
    rows = []
    for h in range(1, hours - 2):
        t = t0 + timedelta(hours=h)
        ref = bars.filter(pl.col("open_time") == t - timedelta(minutes=1))["close"][0]
        rows.append(
            {
                "symbol": "BTCUSDT",
                "decision_time": t,
                "score_long": 0.95,
                "score_short": 0.05,
                "sigma": 0.002,
                "stop_frac": 0.004,
                "tp_frac": 0.006,
                "reference_price": ref,
            }
        )
    sig = pl.DataFrame(rows).with_columns(
        pl.col("decision_time").dt.cast_time_unit("ms"),
        pl.col("reference_price").cast(dec),
    )
    return bars, sig


def test_single_account_respects_drawdown_stop_but_chain_does_not() -> None:
    from dtb.validation.folds import Fold  # noqa: PLC0415
    from dtb.validation.research import ArmSignal, backtest_account  # noqa: PLC0415
    from dtb.validation.run_research import chain  # noqa: PLC0415

    hours = 24 * 42
    bars, sig = _falling_market(hours)
    t0 = datetime(2024, 1, 1, tzinfo=UTC)
    mid = t0 + timedelta(hours=hours // 2)
    folds = [
        Fold(0, t0, t0, mid),
        Fold(1, t0, mid, t0 + timedelta(hours=hours)),
    ]
    blocks = [
        (
            f,
            ArmSignal(
                sig.filter(
                    (pl.col("decision_time") >= f.test_start)
                    & (pl.col("decision_time") < f.test_end)
                )
            ),
        )
        for f in folds
    ]
    fund = pl.DataFrame(
        {"funding_time": [t0], "funding_rate": pl.Series([Decimal(0)], dtype=pl.Decimal(38, 10))}
    ).with_columns(pl.col("funding_time").dt.cast_time_unit("ms"))
    inputs = {"BTCUSDT": SymbolInputs("BTCUSDT", pl.DataFrame(), bars, fund, SPEC)}
    kw: dict[str, Any] = {
        "stress": Decimal(1),
        "initial_equity": Decimal(10_000),
        "ds": DS,
        "limits": LIMITS,
        "cost_settings": SETTINGS,
        "max_hold": timedelta(hours=1),
    }
    acc = backtest_account(blocks, inputs, "B", **kw)
    indep = [backtest_arm(a, inputs, f, "B", **kw) for f, a in blocks]
    chained = chain(indep, 10_000.0)
    assert chained is not None
    # Bağımsız bloklar zirveyi sıfırladığı için zincir %10'u aşar; tek hesap aşamaz
    # (tek işlemin taşması kadar pay: işlem riski %0,25 + maliyet).
    assert chained["max_drawdown"] > 0.10
    assert acc["metrics"]["max_drawdown"] < 0.10 + 0.005
    assert any(k.startswith("risk_rejected") and "drawdown_stop" in k for k in acc["skipped"])
    # Takvim günleri tekil ve artan.
    assert acc["dates"] == sorted(set(acc["dates"]))
