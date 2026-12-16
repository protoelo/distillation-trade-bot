"""Trend v4 backtest'ini çalıştırır (holdout hariç).

    uv run python -m dtb.validation.run_trend_v4 [--tf 4] [--symbols BTCUSDT] [--stress 1 1.5]

Üç kol, aynı sinyallerle:
  tv            TradingView'daki gibi: her sembol ayrı hesap, işlem riski %2, limit yok.
  bot           Tek hesap (tüm semboller); girişler botun decide() + Risk Governor'ından geçer
                (base.yaml: işlem riski, portföy bütçeleri, kaldıraç, DD / günlük / haftalık limit).
  bot_limitsiz  bot ile aynı boyutlandırma, ama DD / günlük / haftalık limitler kapalı
                (kayıp limitlerinin etkisini boyutlandırmanın etkisinden ayırır).
Risk seviyeleri farklı olduğu için kolları getiriyle değil Sharpe ve Calmar ile karşılaştırın.

Veri: dtb.data.download'ın ürettiği data/clean/klines/<SYM>_1h.parquet ve
data/clean/fundingRate/<SYM>_events.parquet. Hepsi holdout_start'ta kesilir (holdout okunmaz).
Dönemler: in-sample = research_start → in_sample_end, out-of-sample = in_sample_end → holdout_start.
Çıktı: artifacts/experiments/<zaman>_<config_hash>_trend_v4/ altında config kopyası, meta.json,
results.json, trades.csv, equity.csv ve ekranda özet tablo.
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
from dtb.engine.decision import load_decision_settings
from dtb.engine.instruments import load_instruments
from dtb.labeling.triple_barrier import load_label_settings
from dtb.validation.folds import load_validation_settings
from dtb.validation.metrics import summarize
from dtb.validation.research import configs_hash, experiment_dir, git_commit
from dtb.validation.trend_portfolio import (
    SymbolFeed,
    simulate_portfolio,
    with_sigma,
    without_loss_limits,
)
from dtb.validation.trend_v4 import (
    F64,
    Trade,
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
    times: list[datetime],
    equity: F64,
    trades: list[Trade],
    *,
    start: datetime,
    end: datetime,
    initial: float,
) -> dict[str, Any] | None:
    """[start, end) dönemi: günlük equity metrikleri ve dönemde kapanan işlemler.

    CAGR = (1 + R)^(365 / gün) − 1;  Calmar = CAGR / MDD (risk seviyesinden bağımsız karşılaştırma).
    """
    dp = daily_points(times, equity)
    before = dp.filter(pl.col("day") < start.date())
    inside = dp.filter((pl.col("day") >= start.date()) & (pl.col("day") < end.date()))
    if inside.height < 1:
        return None
    e0 = float(before["equity"][-1]) if before.height else initial
    eq = np.concatenate(([e0], inside["equity"].to_numpy().astype(np.float64)))
    pnl = np.asarray([t.pnl for t in trades if start <= t.exit_time < end], dtype=np.float64)
    out = asdict(summarize(eq, pnl))
    cagr = (1 + out["total_return"]) ** (365 / max(out["days"], 1)) - 1
    out["cagr"] = cagr
    out["calmar"] = cagr / out["max_drawdown"] if out["max_drawdown"] > 0 else None
    return out


def buy_and_hold(sigs: list[pl.DataFrame], start: datetime, end: datetime) -> float | None:
    """Sembollerin eşit ağırlıklı al-tut getirisi."""
    rets = []
    for s in sigs:
        px = s.filter((pl.col("available_at") >= start) & (pl.col("available_at") < end))
        if px.height > 1:
            rets.append(float(px["close"][-1] / px["close"][0] - 1))
    return float(np.mean(rets)) if rets else None


def _fmt(x: float | None, pct: bool = True, sign: bool = True) -> str:
    if x is None:
        return "—"
    if not pct:
        return f"{x:.2f}"
    return f"{x * 100:+.1f}%" if sign else f"{x * 100:.1f}%"


def _print(results: list[dict[str, Any]]) -> None:
    head = f"{'kol':<13}{'sembol':<9}{'TF':>4}{'stres':>6}  {'dönem':<14}{'getiri':>8}{'al-tut':>8}"
    head += f"{'MDD':>7}{'Sharpe':>7}{'Calmar':>7}{'PF':>6}{'kazanma':>8}{'işlem':>6}"
    print(head)
    for r in results:
        pre = (
            f"{r['arm']:<13}{r['symbol']:<9}{r['tf_hours']:>3}h{r['stress']:>6}  {r['period']:<14}"
        )
        if "total_return" not in r:
            print(pre + "veri yok")
            continue
        print(
            pre
            + f"{_fmt(r['total_return']):>8}{_fmt(r['buy_and_hold']):>8}"
            + f"{_fmt(r['max_drawdown'], sign=False):>7}{_fmt(r['sharpe'], pct=False):>7}"
            + f"{_fmt(r['calmar'], pct=False):>7}{_fmt(r['profit_factor'], pct=False):>6}"
            + f"{_fmt(r['win_rate'], sign=False):>8}{r['trades']:>6}"
        )


def main(argv: Sequence[str] | None = None, clock: Clock | None = None) -> Path:  # noqa: PLR0915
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
    ds = load_decision_settings(cfg / "decision.yaml")
    ls = load_label_settings(cfg / "labeling.yaml")
    specs = load_instruments(cfg / "instruments.yaml")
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
    periods = {"in_sample": (r0, split), "out_of_sample": (split, holdout)}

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
        "periods": {k: [v[0].isoformat(), v[1].isoformat()] for k, v in periods.items()},
        "arms": ["tv", "bot", "bot_limitsiz"],
        "note": "Holdout bu deneyde kullanılmadı. Parametre seçimi yalnız in_sample'a bakılarak.",
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    results: list[dict[str, Any]] = []
    trade_rows: list[dict[str, Any]] = []
    equity_rows: list[pl.DataFrame] = []
    notes: list[str] = []

    def record(
        tag: dict[str, Any],
        times: list[datetime],
        eq: F64,
        trades: list[Trade],
        *,
        sigs: list[pl.DataFrame],
        extra: dict[str, Any],
    ) -> None:
        for name, (s0, s1) in periods.items():
            m = segment(times, eq, trades, start=s0, end=s1, initial=equity0) or {}
            if m:
                m["buy_and_hold"] = buy_and_hold(sigs, s0, s1)
            results.append({**tag, "period": name, **m, **extra})
        # Portföy kollarında işlemin kendi sembolü yazılır; tv kolunda tag'deki sembol.
        trade_rows.extend({**tag, **asdict(t), "symbol": t.symbol or tag["symbol"]} for t in trades)
        equity_rows.append(
            pl.DataFrame({"t": times, "equity": eq}).with_columns(
                *(pl.lit(v).alias(k) for k, v in tag.items())
            )
        )

    for tf in tfs:
        sigs = {s: signals(inputs[s][0], ts, tf).filter(pl.col("open_time") >= r0) for s in symbols}
        feeds = [
            SymbolFeed(
                s,
                with_sigma(sigs[s], inputs[s][0], ls),
                inputs[s][1].filter(pl.col("funding_time") >= r0),
                specs[s],
            )
            for s in symbols
        ]
        for st in stresses:
            cm = CostModel(costs, st)
            fee, adv = float(cm.fee_rate(is_maker=False)), float(cm.adverse_bps() / _BPS)
            for s in symbols:
                res = simulate(
                    sigs[s],
                    feeds[symbols.index(s)].funding,
                    ts,
                    tf,
                    fee_rate=fee,
                    adverse=adv,
                    initial_equity=equity0,
                )
                tag = {"arm": "tv", "symbol": s, "tf_hours": tf, "stress": str(st)}
                record(tag, res.times, res.equity, res.trades, sigs=[sigs[s]], extra={})
            for arm, lim in (("bot", base.risk), ("bot_limitsiz", without_loss_limits(base.risk))):
                pr = simulate_portfolio(
                    feeds, ts, tf, decision=ds, limits=lim, cost=cm, initial_equity=equity0
                )
                extra = {
                    "halted_at": pr.halted_at.isoformat() if pr.halted_at else None,
                    "skips": pr.skips,
                }
                tag = {"arm": arm, "symbol": "portföy", "tf_hours": tf, "stress": str(st)}
                record(tag, pr.times, pr.equity, pr.trades, sigs=list(sigs.values()), extra=extra)
                if arm == "bot":
                    halt = pr.halted_at.date().isoformat() if pr.halted_at else "durmadı"
                    notes.append(
                        f"bot {tf}h ×{st}: DD durdurma: {halt}; atlanan sinyaller: "
                        + (", ".join(f"{k}={v}" for k, v in sorted(pr.skips.items())) or "yok")
                    )

    (out_dir / "results.json").write_text(json.dumps(results, indent=2, default=str), "utf-8")
    if trade_rows:
        pl.DataFrame(trade_rows).write_csv(out_dir / "trades.csv")
    pl.concat(equity_rows).write_csv(out_dir / "equity.csv")

    _print(results)
    print()
    for n in notes:
        print(n)
    print(f"\nKayıt: {out_dir}")
    return out_dir


if __name__ == "__main__":
    main()
