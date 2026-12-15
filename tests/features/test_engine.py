from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from dtb.contracts.enums import Interval
from dtb.data.parse import parse_funding_archive, parse_klines
from dtb.features.engine import (
    FeatureSettings,
    build_features,
    check_schema,
    feature_columns,
    feature_schema,
    load_feature_settings,
)
from tests.data.helpers import T0_MS, kline_row

ROOT = Path(__file__).resolve().parents[2]
T0 = datetime(2024, 1, 1, tzinfo=UTC)
H = 3_600_000
S = FeatureSettings(
    version=1,
    return_windows=(1, 2),
    volatility_windows=(3,),
    range_window=2,
    extreme_windows=(2,),
    volume_z_window=3,
    ema_spans=(2,),
    include_calendar=True,
    include_funding=True,
)


def bars(closes: list[str], vols: list[str] | None = None) -> pl.DataFrame:
    vols = vols or ["10"] * len(closes)
    rows = []
    for i, (c, v) in enumerate(zip(closes, vols, strict=True)):
        r = kline_row(i, Interval.H1, o=c, h=str(float(c) + 1), lo=str(float(c) - 1), c=c, v=v)
        r[9] = "4" if v != "0" else "0"
        rows.append(r)
    return parse_klines(rows, "BTCUSDT", Interval.H1, scale=10, publish_lag_ms=0)


def funding(times_ms: list[int]) -> pl.DataFrame:
    return parse_funding_archive([[str(t), "8", "0.0001"] for t in times_ms], "BTCUSDT", scale=10)


def test_config_loads() -> None:
    assert load_feature_settings(ROOT / "config" / "features.yaml").version == 1


def test_hand_values() -> None:
    df = build_features(bars(["100", "110", "99", "105"]), funding([T0_MS + 2 * H]), S)
    r = df.row(2, named=True)  # 3. mum, decision_time = 03:00
    assert r["decision_time"] == T0 + timedelta(hours=3)
    assert r["ret_1h"] == pytest.approx(math.log(99 / 110))
    assert r["ret_2h"] == pytest.approx(math.log(99 / 100))
    # range_2h: (max(111, 100) − min(109, 98)) / 99
    assert r["range_2h"] == pytest.approx((111 - 98) / 99)
    assert r["from_high_2h"] == pytest.approx(math.log(99 / 111))
    assert r["taker_buy_ratio_1h"] == pytest.approx(0.4)
    assert r["hour_sin"] == pytest.approx(math.sin(2 * math.pi * 3 / 24))


def test_warmup_nulls() -> None:
    df = build_features(bars(["100", "110", "99", "105"]), funding([T0_MS]), S)
    assert df["ret_1h"][0] is None
    assert df["vol_3h"][2] is None  # 3 getiri gerekir: ilk getiri 2. satırda
    assert df["vol_3h"][3] is not None


def test_zero_volume_ratio_null() -> None:
    df = build_features(bars(["100", "101"], ["10", "0"]), funding([T0_MS]), S)
    assert df["taker_buy_ratio_1h"][1] is None


def test_funding_asof_inclusive_and_no_future() -> None:
    # Funding 02:00'de; karar 02:00'de görünür, 01:00'de görünmez.
    df = build_features(bars(["100", "101", "102"]), funding([T0_MS + 2 * H]), S)
    assert df["funding_rate_last"][0] is None
    assert df["funding_rate_last"][1] == pytest.approx(0.0001)
    assert df["hours_since_funding"][1] == 0
    assert df["hours_since_funding"][2] == 1


def test_funding_required() -> None:
    with pytest.raises(ValueError, match="funding"):
        build_features(bars(["100"]), None, S)


def test_schema_roundtrip() -> None:
    df = build_features(bars(["100", "101", "102"]), funding([T0_MS]), S)
    sch = feature_schema(df, S)
    check_schema(df, sch)
    assert "decision_time" not in sch["columns"]
    with pytest.raises(ValueError, match="şema"):
        check_schema(df.drop("ret_1h"), sch)
    assert feature_columns(df)[0] == "ret_1h"
