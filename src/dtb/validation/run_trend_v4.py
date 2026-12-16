"""Trend v4 backtest'ini çalıştırır (holdout hariç).

    uv run python -m dtb.validation.run_trend_v4 [--tf 1 4] [--symbols BTCUSDT] [--stress 1 2]

Veri: dtb.data.download'ın ürettiği data/clean/klines/<SYM>_1h.parquet ve
data/clean/fundingRate/<SYM>_events.parquet. Hepsi holdout_start'ta kesilir (holdout okunmaz).
Dönemler: in-sample = research_start → in_sample_end, out-of-sample = in_sample_end → holdout_start.
Çıktı: artifacts/experiments/<zaman>_<config_hash>_trend_v4/ altında config kopyası, meta.json,
results.json, trades.csv ve ekranda özet tablo.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections.abc import Sequence
from dataclasses import asdict
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from dtb.config.settings import load_settings
from dtb.contracts.clock import Clock, SystemClock
from dtb.costs.model import CostModel, load_cost_settings
from dtb.validation.folds import load_validation_settings
from dtb.validation.metrics import summarize
from dtb.validation.research import configs_hash, experiment_dir, git_commit
from dtb.validation.trend_v4 import (
    SimResult,
    daily_points,
    load_trend_settings,
    signals,
    simulate,
    to_float_bars,
    utc_day,
)

_BPS = Decimal(10_000)


def load_inputs(root: Path, sym: str, holdout: datetime) -> tuple[pl.DataFrame, pl.DataFrame]:
    """1h mumlar (available_at < holdout) ve funding (funding_time < holdout)."""
    clean = root / "data" / "clean"
    b1h = pl.read_parquet(clean / "klines" / f"{sym}_1h.parquet").filter(
        pl.col("available_at") < holdout
    )
    fund = pl.read_parquet(clean / "fundingRate" / f"{sym}_events.parquet").filter(
        pl.col("funding_time") < holdout
    )
    return to_float_bars(b1h), fund


def segment(
    res: SimResult, closes: pl.DataFrame, start: datetime, end: datetime, initial: float
) -> dict[str, Any] | None:
    """[start, end) dönemi: günlük equity metrikleri, dönemde kapanan işlemler, al-tut getirisi."""
    dp = daily_points(res.times, res.equity)
    before = dp.filter(pl.col("day") < start.date())
    inside = dp.filter((pl.col("day") >= start.date()) & (pl.col("day") < end.date()))
    if inside.height < 1:
        return None
    e0 = float(before["equity"][-1]) if before.height else initial
    eq = np.concatenate(([e0], inside["equity"].to_numpy().astype(np.float64)))
    pnl = np.asarray([t.pnl for t in res.trades if start <= t.exit_time < end], dtype=np.float64)
    px = closes.filter((pl.col("available_at") >= start) & (pl.col("available_at") < end))
    out = asdict(summarize(eq, pnl))
    out["buy_and_hold"] = float(px["close"][-1] / px["close"][0] - 1) if px.height > 1 else None
    return out


def _fmt(x: float | None, pct: bool = True, sign: bool = True) -> str:
    if x is None:
        return "—"
    if not pct:
        return f"{x:.2f}"
    return f"{x * 100:+.1f}%" if sign else f"{x * 100:.1f}%"


def main(argv: Sequence[str] | None = None, clock: Clock | None = None) -> Path:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path.cwd())
    ap.add_argument("--tf", type=int, nargs="*", help="Zaman dilimi (saat); varsayılan config")
    ap.add_argument("--symbols", nargs="*")
    ap.add_argument("--stress", type=Decimal, nargs="*")
    a = ap.parse_args(argv)
    root: Path = a.root
    cfg = root / "config"
    clk = clock or SystemClock()

    base = load_settings(cfg / "base.yaml")
    costs = load_cost_settings(cfg / "costs.yaml")
    vs = load_validation_settings(cfg / "validation.yaml")
    ts = load_trend_settings(cfg / "trend_v4.yaml")
    symbols: list[str] = a.symbols or list(base.market.symbols)
    tfs: list[int] = a.tf or list(ts.timeframes_hours)
    stresses: list[Decimal] = a.stress or list(costs.stress_multipliers)
    r0, split, holdout = (
        utc_day(vs.research_start),
        utc_day(ts.in_sample_end),
        utc_day(vs.holdout_start),
    )
    if not r0 < split < holdout:
        raise ValueError("research_start < in_sample_end < holdout_start olmalı")
    equity0 = float(vs.initial_equity_usdt)

    out_dir = experiment_dir(root, configs_hash(cfg), clk.now(), "trend_v4")
    shutil.copytree(cfg, out_dir / "config")
    inputs = {s: load_inputs(root, s, holdout) for s in symbols}
    meta = {
        "created_at": clk.now().isoformat(),
        "git_commit": git_commit(root),
        "config_hash": configs_hash(cfg),
        "data_sha256": {
            s: hashlib.sha256(
                (root / "data" / "clean" / "klines" / f"{s}_1h.parquet").read_bytes()
            ).hexdigest()
            for s in symbols
        },
        "symbols": symbols,
        "timeframes_hours": tfs,
        "stress": [str(x) for x in stresses],
        "periods": {
            "in_sample": [r0.isoformat(), split.isoformat()],
            "out_of_sample": [split.isoformat(), holdout.isoformat()],
        },
        "note": "Holdout bu deneyde kullanılmadı. Parametre seçimi yalnız in_sample'a bakılarak.",
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    results: list[dict[str, Any]] = []
    trade_rows: list[dict[str, Any]] = []
    for sym in symbols:
        bars, fund = inputs[sym]
        for tf in tfs:
            sig_all = signals(bars, ts, tf)
            sig = sig_all.filter(pl.col("open_time") >= r0)  # öncesi yalnız ısınma
            for st in stresses:
                cm = CostModel(costs, st)
                res = simulate(
                    sig,
                    fund.filter(pl.col("funding_time") >= r0),
                    ts,
                    tf,
                    fee_rate=float(cm.fee_rate(is_maker=False)),
                    adverse=float(cm.adverse_bps() / _BPS),
                    initial_equity=equity0,
                )
                for name, (s0, s1) in {
                    "in_sample": (r0, split),
                    "out_of_sample": (split, holdout),
                }.items():
                    m = segment(res, sig, s0, s1, equity0)
                    results.append(
                        {
                            "symbol": sym,
                            "tf_hours": tf,
                            "stress": str(st),
                            "period": name,
                            **(m or {}),
                        }
                    )
                trade_rows += [
                    {"symbol": sym, "tf_hours": tf, "stress": str(st), **asdict(t)}
                    for t in res.trades
                ]

    (out_dir / "results.json").write_text(json.dumps(results, indent=2, default=str), "utf-8")
    if trade_rows:
        pl.DataFrame(trade_rows).write_csv(out_dir / "trades.csv")

    head = f"{'sembol':<9}{'TF':>4}{'stres':>7}  {'dönem':<14}{'getiri':>9}{'al-tut':>9}"
    head += f"{'MDD':>8}{'PF':>7}{'kazanma':>9}{'işlem':>7}{'Sharpe':>8}"
    print(head)
    for r in results:
        if "total_return" not in r:
            print(f"{r['symbol']:<9}{r['tf_hours']:>3}h{r['stress']:>7}  {r['period']:<14}veri yok")
            continue
        print(
            f"{r['symbol']:<9}{r['tf_hours']:>3}h{r['stress']:>7}  {r['period']:<14}"
            f"{_fmt(r['total_return']):>9}{_fmt(r['buy_and_hold']):>9}"
            f"{_fmt(r['max_drawdown'], sign=False):>8}{_fmt(r['profit_factor'], pct=False):>7}"
            f"{_fmt(r['win_rate'], sign=False):>9}{r['trades']:>7}{_fmt(r['sharpe'], pct=False):>8}"
        )
    print(f"\nKayıt: {out_dir}")
    return out_dir


if __name__ == "__main__":
    main()
