"""Araştırma deneyini uçtan uca çalıştırır (holdout hariç).

    uv run python -m dtb.validation.run_research [--seeds 11 23] [--folds 0 1] [--stress 1 2]

Çıktı: artifacts/experiments/<zaman>_<config_hash>/ altında config kopyaları, meta.json
(seed'ler, veri manifest hash'i, git commit, config hash), results.json ve fold raporları.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from collections.abc import Sequence
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import structlog

from dtb.config.settings import load_settings
from dtb.contracts.clock import Clock, SystemClock
from dtb.costs.model import CostModel, load_cost_settings
from dtb.engine.decision import load_decision_settings
from dtb.engine.execution import load_execution_settings
from dtb.engine.instruments import load_instruments
from dtb.features.engine import feature_columns
from dtb.labeling.triple_barrier import label_events, load_label_settings
from dtb.models.settings import load_model_settings
from dtb.validation.folds import Fold, load_validation_settings, outer_folds, research_events
from dtb.validation.metrics import summarize
from dtb.validation.research import (
    ARMS,
    ArmSignal,
    ResearchContext,
    SymbolInputs,
    backtest_account,
    backtest_arm,
    configs_hash,
    experiment_dir,
    fold_signals,
    git_commit,
    wide_events,
)
from dtb.validation.search import apply_candidate, load_search_settings

log = structlog.get_logger(__name__)


def _utc(d: Any) -> datetime:
    return datetime(d.year, d.month, d.day, tzinfo=UTC)


def load_symbol(root: Path, sym: str, holdout: datetime) -> tuple[pl.DataFrame, ...]:
    """1h, 1m, funding ve özellikler; HEPSİ holdout_start'ta kesilir (holdout verisi okunmaz).

    1h ve özellikler available_at/decision_time < holdout; 1m mumlar close_time < holdout
    (open_time <= holdout − 1 dk); funding funding_time < holdout.
    """
    clean = root / "data" / "clean"
    b1h = pl.read_parquet(clean / "klines" / f"{sym}_1h.parquet").filter(
        pl.col("available_at") < holdout
    )
    b1m = pl.read_parquet(clean / "klines" / f"{sym}_1m.parquet").filter(
        pl.col("open_time") + timedelta(minutes=1) <= holdout
    )
    fund = pl.read_parquet(clean / "fundingRate" / f"{sym}_events.parquet").filter(
        pl.col("funding_time") < holdout
    )
    feats = pl.read_parquet(root / "data" / "features" / f"{sym}_1h_v1.parquet").filter(
        pl.col("decision_time") < holdout
    )
    return b1h, b1m, fund, feats


def label_span(max_hold_hours: int) -> timedelta:
    """Karar → etiket bitişi üst sınırı: gecikme + giriş penceresi (≤ 60 dk) + tutma + 1 mum.
    Sonuçtan bağımsız purge ve holdout kuralı bu süreyle çalışır."""
    return timedelta(hours=max_hold_hours + 1)


LABEL_COLUMNS = ("net_long", "net_short", "meta_long", "meta_short")


def shuffle_labels(events: pl.DataFrame, seed: int) -> pl.DataFrame:
    """Etiket sütunlarını (birlikte) her sembol içinde rastgele permüte eder; özellikler,
    fiyatlar ve zamanlar yerinde kalır. Backtest gerçek mumlarla yapıldığı için kârlı bir sonuç
    sızıntıya işaret eder."""
    rng = np.random.default_rng(seed)
    parts = []
    for sym in events["symbol"].unique(maintain_order=True).to_list():
        e = events.filter(pl.col("symbol") == sym)
        perm = pl.Series(rng.permutation(e.height))
        lab = e.select(LABEL_COLUMNS)[perm]
        parts.append(e.drop(LABEL_COLUMNS).hstack(lab).select(events.columns))
    return pl.concat(parts)


def chain(per_fold: list[dict[str, Any]], initial: float) -> dict[str, Any] | None:
    """BAĞIMSIZ blokların günlük getirilerini zincirler (her blok kendi sermayesi ve zirvesiyle
    koşulmuştur). Karşılaştırma içindir; tek hesap sonucu değildir: blok başında zirve ve risk
    limitleri sıfırlandığı için düşüş %10 durdurma eşiğini aşabilir. Tek hesap: backtest_account."""
    eq = [initial]
    pnl: list[float] = []
    for r in sorted(per_fold, key=lambda x: x["fold"]):
        e = np.asarray(r["daily_equity"], dtype=np.float64)
        if e.size < 2:
            continue
        eq.extend((eq[-1] * e[1:] / e[0]).tolist())
        pnl.extend(r.get("trade_pnl_frac", []))
    if len(eq) < 2:
        return None
    return asdict(summarize(np.asarray(eq), np.asarray(pnl, dtype=np.float64)))


def main(argv: Sequence[str] | None = None, clock: Clock | None = None) -> Path:  # noqa: PLR0915
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path.cwd())
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--folds", type=int, nargs="*")
    ap.add_argument("--stress", type=Decimal, nargs="*")
    ap.add_argument("--candidate", help="config/search.yaml içindeki aday adı")
    ap.add_argument(
        "--shuffle-labels",
        type=int,
        default=None,
        help="Kontrol testi: etiketleri sembol içinde bu seed ile karıştır (sinyal olmamalı).",
    )
    a = ap.parse_args(argv)
    root: Path = a.root
    cfg = root / "config"
    clk = clock or SystemClock()

    base = load_settings(cfg / "base.yaml")
    costs = load_cost_settings(cfg / "costs.yaml")
    specs = load_instruments(cfg / "instruments.yaml")
    ls = load_label_settings(cfg / "labeling.yaml")
    ex = load_execution_settings(cfg / "execution.yaml")
    if a.candidate:
        ls, ex = apply_candidate(load_search_settings(cfg / "search.yaml"), a.candidate, ls, ex)
    vs = load_validation_settings(cfg / "validation.yaml")
    ms = load_model_settings(cfg / "models.yaml")
    ds = load_decision_settings(cfg / "decision.yaml")
    symbols = list(base.market.symbols)
    seeds = a.seeds or list(vs.seeds)
    stresses = a.stress or list(costs.stress_multipliers)
    folds = [f for f in outer_folds(vs) if a.folds is None or f.index in a.folds]
    holdout = _utc(vs.holdout_start)
    max_hold = timedelta(hours=ls.max_hold_hours)
    equity0 = Decimal(vs.initial_equity_usdt)

    tag = "_".join(
        x for x in (a.candidate, f"shuffle{a.shuffle_labels}" if a.shuffle_labels else "") if x
    )
    out_dir = experiment_dir(root, configs_hash(cfg), clk.now(), tag)
    shutil.copytree(cfg, out_dir / "config")
    manifest = root / "data" / "manifest.json"
    meta = {
        "created_at": clk.now().isoformat(),
        "git_commit": git_commit(root),
        "config_hash": configs_hash(cfg),
        "data_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "seeds": seeds,
        "folds": [{k: str(v) for k, v in asdict(f).items()} for f in folds],
        "stress": [str(s) for s in stresses],
        "symbols": symbols,
        "holdout_start": vs.holdout_start.isoformat(),
        "shuffle_labels_seed": a.shuffle_labels,
        "candidate": a.candidate,
        "labeling": ls.model_dump(),
        "execution": ex.model_dump(mode="json"),
        "note": "Holdout bu deneyde kullanılmadı.",
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    common: dict[str, Any] = {
        "initial_equity": equity0,
        "ds": ds,
        "limits": base.risk,
        "cost_settings": costs,
        "max_hold": max_hold,
        "execution": ex,
    }
    t0 = time.monotonic()
    inputs: dict[str, SymbolInputs] = {}
    wide = []
    feats: list[str] = []
    base_cost = CostModel(costs)
    for sym in symbols:
        b1h, b1m, fund, ft = load_symbol(root, sym, holdout)
        labels = label_events(b1h, b1m, fund, ls, base_cost, execution=ex, spec=specs[sym])
        w = wide_events(labels, ft, b1h)
        feats = feature_columns(ft)
        wide.append(w)
        inputs[sym] = SymbolInputs(
            sym,
            w,
            b1m.select("open_time", "open", "high", "low", "close"),
            fund.select("funding_time", "funding_rate"),
            specs[sym],
        )
        log.info("labels", symbol=sym, events=w.height, sec=round(time.monotonic() - t0, 1))
    span = label_span(ls.max_hold_hours)
    all_ev = pl.concat(wide).sort("symbol", "decision_time")
    longest = (all_ev["label_end_time"] - all_ev["decision_time"]).max()
    if not isinstance(longest, timedelta) or longest >= span:
        raise ValueError(f"etiket süresi azami ufku aşıyor: {longest!r} >= {span}")
    events = research_events(all_ev, vs, label_span=span)
    if a.shuffle_labels is not None:
        events = shuffle_labels(events, a.shuffle_labels)

    per: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    account: dict[tuple[str, str, int], dict[str, Any]] = {}
    reports = []
    sig_dir = out_dir / "signals"
    sig_dir.mkdir()
    payoffs: dict[str, Any] = {}
    for seed in seeds:
        ctx = ResearchContext(feats=feats, ms=ms, seed=seed, symbols=symbols, label_span=span)
        by_arm: dict[str, list[tuple[Fold, ArmSignal]]] = {}
        for fold in folds:
            sigs, rep = fold_signals(events, fold, vs, ds, ctx)
            reports.append({"seed": seed, **rep})
            for arm, sig in sigs.items():
                if arm == "A" and seed != seeds[0]:
                    continue  # momentum seed'den bağımsız
                by_arm.setdefault(arm, []).append((fold, sig))
                key = f"{seed}_{arm}_{fold.index}"
                sig.signals.write_parquet(sig_dir / f"{key}.parquet")
                payoffs[key] = {
                    "long": asdict(sig.payoff_long) if sig.payoff_long else None,
                    "short": asdict(sig.payoff_short) if sig.payoff_short else None,
                    "n_calibration": sig.n_calibration,
                }
                for st in stresses:
                    r = backtest_arm(sig, inputs, fold, arm, stress=st, **common)
                    per.setdefault((arm, str(st), seed), []).append(r)
            log.info("fold", seed=seed, fold=fold.index, sec=round(time.monotonic() - t0, 1))
            (out_dir / "fold_reports.json").write_text(
                json.dumps(reports, indent=2, default=str), encoding="utf-8"
            )
        for arm, blocks in by_arm.items():
            for st in stresses:
                account[(arm, str(st), seed)] = backtest_account(
                    blocks, inputs, arm, stress=st, **common
                )
    (sig_dir / "payoffs.json").write_text(json.dumps(payoffs, indent=2), encoding="utf-8")

    results = []
    for (arm, st, seed), rs in sorted(per.items()):
        acc = account.get((arm, st, seed), {})
        results.append(
            {
                "arm": arm,
                "stress": st,
                "seed": seed,
                # Tek hesap: sermaye/zirve/limitler bloklar boyunca taşınır (asıl sonuç).
                "account": {k: v for k, v in acc.items() if k not in ("daily_equity", "dates")},
                # Bağımsız blokların zincirlenmesi: karşılaştırma için; tek hesap DEĞİLDİR.
                "independent_chain": chain(rs, float(equity0)),
                "folds": [
                    {k: v for k, v in r.items() if k not in ("daily_equity", "dates")} for r in rs
                ],
            }
        )
    (out_dir / "results.json").write_text(
        json.dumps(results, indent=2, default=str), encoding="utf-8"
    )
    with (out_dir / "daily_equity.json").open("w", encoding="utf-8") as fh:
        json.dump(
            {
                f"{a}|{s}|{sd}": {
                    "account": {
                        "dates": account.get((a, s, sd), {}).get("dates", []),
                        "equity": account.get((a, s, sd), {}).get("daily_equity", []),
                    },
                    "folds": {
                        str(r["fold"]): {"dates": r["dates"], "equity": r["daily_equity"]}
                        for r in rs
                    },
                }
                for (a, s, sd), rs in per.items()
            },
            fh,
        )
    log.info("done", dir=str(out_dir), arms=list(ARMS), sec=round(time.monotonic() - t0, 1))
    return out_dir


if __name__ == "__main__":
    main()
