from __future__ import annotations

import itertools
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from dtb.validation.folds import (
    Fold,
    ValidationSettings,
    apply_embargo,
    inner_splits,
    load_validation_settings,
    outer_folds,
    research_events,
    split,
)

ROOT = Path(__file__).resolve().parents[2]
SPAN = timedelta(hours=24)  # events() varsayılan etiket süresi


def tmax(df: pl.DataFrame, col: str) -> datetime:
    v = df[col].max()
    assert isinstance(v, datetime)
    return v


def tmin(df: pl.DataFrame, col: str) -> datetime:
    v = df[col].min()
    assert isinstance(v, datetime)
    return v


S = ValidationSettings(
    research_start=date(2021, 1, 1),
    holdout_start=date(2022, 1, 1),
    outer_folds=3,
    min_train_days=92,
    inner_folds=2,
    embargo_hours=24,
    teacher_horizon_hours=12,
    seeds=(1, 2, 3, 4, 5),
)


def events(hold_hours: int = 24) -> pl.DataFrame:
    t = pl.datetime_range(
        datetime(2020, 12, 1, tzinfo=UTC),
        datetime(2022, 3, 1, tzinfo=UTC),
        timedelta(hours=1),
        eager=True,
        time_unit="ms",
    )
    return pl.DataFrame({"decision_time": t}).with_columns(
        (pl.col("decision_time") + timedelta(hours=hold_hours)).alias("label_end_time")
    )


def test_config_loads() -> None:
    s = load_validation_settings(ROOT / "config" / "validation.yaml")
    assert len(s.seeds) >= 5
    assert s.holdout_start == date(2026, 6, 1)


def test_folds_cover_until_holdout() -> None:
    fs = outer_folds(S)
    assert len(fs) == 3
    assert fs[0].test_start == datetime(2021, 4, 3, tzinfo=UTC)
    assert fs[-1].test_end == datetime(2022, 1, 1, tzinfo=UTC)
    for a, b in itertools.pairwise(fs):
        assert a.test_end == b.test_start


def test_holdout_never_in_research() -> None:
    ev = research_events(events(), S, label_span=SPAN)
    h = datetime(2022, 1, 1, tzinfo=UTC)
    assert tmax(ev, "decision_time") < h
    assert tmax(ev, "label_end_time") < h
    # Etiketi holdout'a taşan son 24 saatlik olaylar da çıkarılır.
    assert tmax(ev, "decision_time") == h - timedelta(hours=25)


def test_split_purges_by_label_and_teacher_horizon() -> None:
    f = outer_folds(S)[1]
    train, test = split(events(hold_hours=2), f, S, label_span=timedelta(hours=2))
    # Öğretmen ufku (12h) etiket ufkundan (2h) uzun → bağlayan purge 12h.
    assert tmax(train, "decision_time") < f.test_start - timedelta(hours=12)
    assert tmax(train, "label_end_time") < f.test_start
    assert tmin(test, "decision_time") == f.test_start
    assert tmax(test, "decision_time") < f.test_end


def test_split_purges_long_labels() -> None:
    f = outer_folds(S)[1]
    train, _ = split(events(hold_hours=48), f, S, label_span=timedelta(hours=48))
    assert tmax(train, "decision_time") == f.test_start - timedelta(hours=49)


def test_no_overlap_any_fold() -> None:
    for f in outer_folds(S):
        train, test = split(events(), f, S, label_span=SPAN)
        assert tmax(train, "label_end_time") < tmin(test, "decision_time")


def test_inner_splits_forward_only() -> None:
    train, _ = split(events(), outer_folds(S)[2], S, label_span=SPAN)
    parts = inner_splits(train, 2, S, label_span=SPAN)
    assert len(parts) == 2
    for tr, va in parts:
        assert tmax(tr, "label_end_time") < tmin(va, "decision_time")
        assert tmax(tr, "decision_time") + timedelta(hours=12) < tmin(va, "decision_time")


def test_inner_empty() -> None:
    with pytest.raises(ValueError):
        inner_splits(events().head(0), 2, S, label_span=SPAN)


def test_embargo() -> None:
    f = Fold(
        0,
        datetime(2021, 1, 1, tzinfo=UTC),
        datetime(2021, 2, 1, tzinfo=UTC),
        datetime(2021, 3, 1, tzinfo=UTC),
    )
    ev = apply_embargo(events(), [f], 24)
    gap = ev.filter(
        (pl.col("decision_time") >= f.test_end)
        & (pl.col("decision_time") < f.test_end + timedelta(hours=24))
    )
    assert gap.height == 0
    assert ev.filter(pl.col("decision_time") == f.test_end + timedelta(hours=24)).height == 1


def test_bad_settings() -> None:
    with pytest.raises(ValueError):
        S.model_validate({**S.model_dump(), "holdout_start": date(2020, 1, 1)})
    with pytest.raises(ValueError, match="min_train_days"):
        outer_folds(S.model_copy(update={"min_train_days": 400}))


def test_purge_is_outcome_independent() -> None:
    """Sınırdan hemen önce erken kapanan (ör. TP) olay da, zaman aşımına giden olay gibi atılır."""
    from dtb.validation.folds import usable_before  # noqa: PLC0415

    b = datetime(2021, 6, 1, tzinfo=UTC)
    ev = pl.DataFrame(
        {
            "decision_time": [
                b - timedelta(hours=10),
                b - timedelta(hours=10),
                b - timedelta(hours=30),
            ],
            # İlk olay 1 saatte kapanmış (erken TP), ikincisi 24 saatte; üçüncüsü güvenli.
            "label_end_time": [
                b - timedelta(hours=9),
                b + timedelta(hours=14),
                b - timedelta(hours=6),
            ],
        }
    )
    kept = usable_before(ev, b, S, label_span=timedelta(hours=25))
    assert kept.height == 1
    assert kept["decision_time"][0] == b - timedelta(hours=30)


def test_research_events_cut_by_span_not_outcome() -> None:
    h = datetime(2022, 1, 1, tzinfo=UTC)
    ev = pl.DataFrame(
        {
            "decision_time": [h - timedelta(hours=5)],
            "label_end_time": [h - timedelta(hours=4)],  # erken kapanmış
        }
    )
    assert research_events(ev, S, label_span=timedelta(hours=25)).height == 0
