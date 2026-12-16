"""Aday deneylerini birleştirir: fold başına iç seçim, tek hesap sonucu, DSR ve PBO.

    uv run python -m dtb.validation.run_search <aday_deney_klasörü> ... [--seed 11]

Her klasör `run_research --candidate <ad>` çıktısıdır. Bloklar sıra numarasıyla değil, fold
kimliği ve takvim günüyle eşlenir. Seçilen adayların test sinyalleri (kaydedilmiş) tek hesapta
yeniden koşulur: sermaye, zirve, açık pozisyon ve limitler bloklar boyunca taşınır; her blok
kendi adayının emir tipi ve tutma süresiyle işlenir. Sonuç ilk klasörün yanında
`search_<zaman>/summary.json` olarak yazılır.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from dtb.config.settings import load_settings
from dtb.contracts.clock import Clock, SystemClock
from dtb.costs.model import load_cost_settings
from dtb.engine.decision import load_decision_settings
from dtb.engine.execution import ExecutionSettings
from dtb.engine.instruments import load_instruments
from dtb.models.meta.decision import Payoff
from dtb.validation.folds import Fold, load_validation_settings, outer_folds
from dtb.validation.metrics import summarize
from dtb.validation.research import ArmSignal, SymbolInputs, backtest_account
from dtb.validation.search import (
    daily_sharpe,
    deflated_sharpe,
    load_search_settings,
    pbo_cscv,
    pick,
)

META_ARMS = ("E", "F", "G")
F64 = np.ndarray[Any, np.dtype[np.float64]]


def _returns(eq: Sequence[float]) -> F64:
    e = np.asarray(eq, dtype=np.float64)
    out: F64 = e[1:] / e[:-1] - 1
    return out


class Run:
    def __init__(self, d: Path) -> None:
        self.dir = d
        self.meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        self.name: str = self.meta["candidate"]
        self.reports = json.loads((d / "fold_reports.json").read_text(encoding="utf-8"))
        self.equity: dict[str, Any] = json.loads(
            (d / "daily_equity.json").read_text(encoding="utf-8")
        )
        self.payoffs: dict[str, Any] = json.loads(
            (d / "signals" / "payoffs.json").read_text(encoding="utf-8")
        )
        self.execution = ExecutionSettings.model_validate(self.meta["execution"])
        self.max_hold = timedelta(hours=int(self.meta["labeling"]["max_hold_hours"]))

    def fold_series(self, arm: str, stress: str, seed: int) -> dict[int, tuple[list[str], F64]]:
        """fold kimliği → (takvim günleri, günlük getiriler)."""
        e = self.equity.get(f"{arm}|{stress}|{seed}")
        if not e:
            return {}
        return {
            int(k): (v["dates"], _returns(v["equity"]))
            for k, v in e["folds"].items()
            if len(v["equity"]) >= 2
        }

    def account_returns(self, arm: str, stress: str, seed: int) -> F64:
        e = self.equity.get(f"{arm}|{stress}|{seed}")
        return _returns(e["account"]["equity"]) if e and e["account"]["equity"] else np.zeros(0)

    def inner(self, arm: str, fold: int, seed: int, metric: str) -> tuple[float, float]:
        for r in self.reports:
            if r["seed"] == seed and r["fold"] == fold:
                m = r.get(arm, {}).get("meta")
                if m:
                    return float(m[metric]), float(m["inner_n"])
        return float("nan"), 0.0

    def signal(self, arm: str, fold: int, seed: int) -> ArmSignal | None:
        key = f"{seed}_{arm}_{fold}"
        path = self.dir / "signals" / f"{key}.parquet"
        if not path.exists():
            return None
        p = self.payoffs[key]
        return ArmSignal(
            pl.read_parquet(path),
            Payoff(**p["long"]) if p["long"] else None,
            Payoff(**p["short"]) if p["short"] else None,
            int(p["n_calibration"]),
        )


def _metrics(r: F64, initial: float = 10_000.0) -> dict[str, Any]:
    eq = initial * np.concatenate([[1.0], np.cumprod(1 + r)])
    return asdict(summarize(eq, np.zeros(0))) | {"trades": None}


def _align(series: list[tuple[list[str], F64]]) -> F64:
    """Aynı blokta adayların günlük getirilerini ortak takvim günlerinde hizalar (gün × aday)."""
    # Kayıt biçimi: daily_equity = [başlangıç, gün_0, ..., gün_n], dates = [gün_0, ..., gün_n].
    # Dolayısıyla getiri i, dates[i] gününün kapanışında biten getiridir (uzunluklar eşit).
    maps = [dict(zip(d, r, strict=True)) for d, r in series]
    common = sorted(set.intersection(*[set(m) for m in maps]))
    out: F64 = np.array([[m[day] for m in maps] for day in common], dtype=np.float64)
    return out


def _inputs(root: Path, symbols: list[str], holdout: datetime) -> dict[str, SymbolInputs]:
    specs = load_instruments(root / "config" / "instruments.yaml")
    clean = root / "data" / "clean"
    out = {}
    for sym in symbols:
        b1m = (
            pl.read_parquet(clean / "klines" / f"{sym}_1m.parquet")
            .filter(pl.col("open_time") + timedelta(minutes=1) <= holdout)
            .select("open_time", "open", "high", "low", "close")
        )
        fund = (
            pl.read_parquet(clean / "fundingRate" / f"{sym}_events.parquet")
            .filter(pl.col("funding_time") < holdout)
            .select("funding_time", "funding_rate")
        )
        out[sym] = SymbolInputs(sym, pl.DataFrame(), b1m, fund, specs[sym])
    return out


def main(argv: Sequence[str] | None = None, clock: Clock | None = None) -> Path:  # noqa: PLR0915
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", type=Path, nargs="+")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--root", type=Path, default=Path.cwd())
    a = ap.parse_args(argv)
    dirs: list[Path] = a.dirs
    root: Path = a.root
    cfg = root / "config"
    ss = load_search_settings(cfg / "search.yaml")
    vs = load_validation_settings(cfg / "validation.yaml")
    base = load_settings(cfg / "base.yaml")
    runs = {r.name: r for r in (Run(d) for d in dirs)}
    names = sorted(runs)
    folds: list[Fold] = outer_folds(vs)
    stresses = sorted({k.split("|")[1] for r in runs.values() for k in r.equity})
    seed = a.seed
    holdout = datetime(
        vs.holdout_start.year, vs.holdout_start.month, vs.holdout_start.day, tzinfo=UTC
    )
    inputs = _inputs(root, list(base.market.symbols), holdout)
    common: dict[str, Any] = {
        "initial_equity": Decimal(vs.initial_equity_usdt),
        "ds": load_decision_settings(cfg / "decision.yaml"),
        "limits": base.risk,
        "cost_settings": load_cost_settings(cfg / "costs.yaml"),
    }
    out: dict[str, Any] = {"candidates": names, "seed": seed, "arms": {}}

    # Tüm denemeler: aday × meta kolu (stres 1), tek hesap günlük Sharpe — DSR için.
    trial_sr = [
        daily_sharpe(r)
        for n in names
        for arm in META_ARMS
        if (r := runs[n].account_returns(arm, stresses[0], seed)).size > 1
    ]
    out["n_trials"] = len(trial_sr)
    for arm in META_ARMS:
        picks: dict[int, str | None] = {}
        for f in folds:
            sc = {n: runs[n].inner(arm, f.index, seed, ss.selection_metric) for n in names}
            picks[f.index] = pick(sc, ss.min_inner_trades)
        arm_out: dict[str, Any] = {"picks": {str(k): v for k, v in picks.items()}}
        chosen = [(f, picks[f.index]) for f in folds if picks[f.index] is not None]
        for st in stresses:
            per = {n: runs[n].fold_series(arm, st, seed) for n in names}
            res: dict[str, Any] = {
                "per_candidate_account": {
                    n: _metrics(r)
                    for n in names
                    if (r := runs[n].account_returns(arm, st, seed)).size > 1
                }
            }
            blocks, block_exec = [], []
            for f, n in chosen:
                assert n is not None
                sig = runs[n].signal(arm, f.index, seed)
                if sig is not None:
                    blocks.append((f, sig))
                    block_exec.append((runs[n].execution, runs[n].max_hold))
            if blocks:
                acc = backtest_account(
                    blocks,
                    inputs,
                    arm,
                    stress=Decimal(st),
                    max_hold=max(h for _, h in block_exec),
                    block_exec=block_exec,
                    **common,
                )
                res["nested_account"] = {
                    k: v for k, v in acc.items() if k not in ("daily_equity", "dates")
                }
                if st == stresses[0]:
                    r = _returns(acc["daily_equity"])
                    res["dsr"] = asdict(deflated_sharpe(r, np.array(trial_sr)))
            res["nested_folds_traded"] = len(blocks)
            full = [n for n in names if all(f.index in per[n] for f in folds)]
            if len(full) >= 2 and len(folds) % 2 == 0:
                pbo = pbo_cscv([_align([per[n][f.index] for n in full]) for f in folds])
                res["pbo"] = {"pbo": pbo.pbo, "n_splits": pbo.n_splits, "candidates": full}
            arm_out[st] = res
        out["arms"][arm] = arm_out
    clk = clock or SystemClock()
    dest = dirs[0].parent / f"search_{clk.now():%Y%m%dT%H%M%S}"
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "summary.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    (dest / "inputs.json").write_text(
        json.dumps({n: str(runs[n].dir) for n in names}, indent=2), encoding="utf-8"
    )
    return dest


if __name__ == "__main__":
    print(main())
