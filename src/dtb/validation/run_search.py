"""Aday deneylerini birleştirir: fold başına iç seçim, zincirlenmiş sonuç, DSR ve PBO.

    uv run python -m dtb.validation.run_search <aday_deney_klasörü> ... [--seed 11]

Her klasör `run_research --candidate <ad>` çıktısıdır. Sonuç ilk klasörün yanında
`search_<zaman>/summary.json` olarak yazılır.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from dtb.contracts.clock import Clock, SystemClock
from dtb.validation.metrics import summarize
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
        self.equity: dict[str, list[list[float]]] = json.loads(
            (d / "daily_equity.json").read_text(encoding="utf-8")
        )
        self.results = json.loads((d / "results.json").read_text(encoding="utf-8"))

    def fold_returns(self, arm: str, stress: str, seed: int) -> list[F64]:
        return [_returns(e) for e in self.equity.get(f"{arm}|{stress}|{seed}", [])]

    def inner(self, arm: str, fold: int, seed: int, metric: str) -> tuple[float, float]:
        for r in self.reports:
            if r["seed"] == seed and r["fold"] == fold:
                m = r.get(arm, {}).get("meta")
                if m:
                    return float(m[metric]), float(m["inner_n"])
        return float("nan"), 0.0


def _chain(blocks: list[F64], initial: float = 10_000.0) -> dict[str, Any]:
    r = np.concatenate(blocks) if blocks else np.zeros(0)
    eq = initial * np.concatenate([[1.0], np.cumprod(1 + r)])
    return asdict(summarize(eq, np.zeros(0))) | {"trades": None}


def main(argv: Sequence[str] | None = None, clock: Clock | None = None) -> Path:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", type=Path, nargs="+")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--config", type=Path, default=Path("config/search.yaml"))
    a = ap.parse_args(argv)
    dirs: list[Path] = a.dirs
    ss = load_search_settings(a.config)
    runs = {r.name: r for r in (Run(d) for d in dirs)}
    names = sorted(runs)
    n_folds = max(len(v) for v in next(iter(runs.values())).equity.values())
    stresses = sorted({x["stress"] for r in runs.values() for x in r.results})
    seed = a.seed
    out: dict[str, Any] = {"candidates": names, "seed": seed, "n_trials": 0, "arms": {}}

    # Tüm denemeler: aday × meta kolu (stres 1) — DSR için Sharpe dağılımı.
    trial_sr = [
        daily_sharpe(np.concatenate(runs[n].fold_returns(arm, stresses[0], seed)))
        for n in names
        for arm in META_ARMS
        if runs[n].fold_returns(arm, stresses[0], seed)
    ]
    out["n_trials"] = len(trial_sr)
    for arm in META_ARMS:
        arm_out: dict[str, Any] = {}
        picks = []
        for f in range(n_folds):
            sc = {n: runs[n].inner(arm, f, seed, ss.selection_metric) for n in names}
            picks.append(pick(sc, ss.min_inner_trades))
        arm_out["picks"] = picks
        for st in stresses:
            per = {n: runs[n].fold_returns(arm, st, seed) for n in names}
            nested = [per[p][f] for f, p in enumerate(picks) if p is not None and per[p]]
            res: dict[str, Any] = {
                "per_candidate": {n: _chain(per[n]) for n in names if len(per[n]) == n_folds},
                "nested": _chain(nested) if nested else None,
                "nested_folds_traded": len(nested),
            }
            if nested and st == stresses[0]:
                res["dsr"] = asdict(deflated_sharpe(np.concatenate(nested), np.array(trial_sr)))
            full = [n for n in names if len(per[n]) == n_folds]
            if len(full) >= 2 and n_folds % 2 == 0:
                blocks = []
                for f in range(n_folds):
                    k = min(per[n][f].size for n in full)
                    blocks.append(np.column_stack([per[n][f][:k] for n in full]))
                pbo = pbo_cscv(blocks)
                res["pbo"] = {"pbo": pbo.pbo, "n_splits": pbo.n_splits}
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
