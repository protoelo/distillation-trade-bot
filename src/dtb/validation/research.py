"""Araştırma hattı: outer purged walk-forward × ablation kolları A–G × maliyet stresi.

Her outer fold içinde (yalnız eğitim verisiyle):
  İç parçalar va₁..vaₙ (inner_splits).
  1) Öğrenci OOF: k. iç bölmede öğretmen (h=12) ve öğrenci yalnız tr_k'ye fit → va_k rejim tahmini.
     Kol C için nedensel HMM (h=0) aynı şekilde tr_k'ye fit → filtrelenmiş olasılıklar.
  2) Yön OOF: va₁..vaₙ satırlarında ileri yürüyüş; j>=2 için yön modelleri va_<j'ye fit → va_j.
  3) Meta: yön OOF'unun ilk kısmında (va₂..vaₙ₋₁) fit, son parçada (vaₙ) kalibre (ayrı veri).
     Payoff (G, L, p₀) OOF'ta seçilen yönlerin gerçekleşen net getirilerinden.
  Test için: öğretmen+öğrenci tüm eğitime fit; yön modelleri va₁..vaₙ satırlarında (tüm kollar aynı
  satırlar) fit; meta ve kalibratör yukarıdaki gibi.
Kollar: A momentum+sabit risk · B LGBM · C LGBM+filtreli HMM · D distilled · E D+meta/EV ·
F E+Half-Kelly · G C+meta/EV+Half-Kelly.
Holdout bu hatta hiç görünmez (research_events).
"""

from __future__ import annotations

import hashlib
import subprocess
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl
import structlog

from dtb.config.settings import RiskLimits
from dtb.costs.model import CostModel, CostSettings
from dtb.engine.backtest import BlockParams, SymbolData, run_backtest
from dtb.engine.decision import DecisionSettings
from dtb.engine.execution import MARKET, ExecutionSettings
from dtb.engine.instruments import InstrumentSpec
from dtb.models.calibration.calibrate import Calibrator, brier, log_loss
from dtb.models.direction.model import DirectionModel
from dtb.models.meta.decision import Payoff, PayoffError, estimate_payoff, select_direction
from dtb.models.settings import ModelSettings
from dtb.models.student_lgbm.model import StudentLGBM
from dtb.models.teacher.hmm import TeacherHMM
from dtb.validation.folds import (
    Fold,
    ValidationSettings,
    inner_splits,
    outer_folds,
    split,
    usable_before,
)
from dtb.validation.metrics import summarize

log = structlog.get_logger(__name__)
F64 = npt.NDArray[np.float64]
ARMS = ("A", "B", "C", "D", "E", "F", "G")


@dataclass(frozen=True)
class ArmSpec:
    regime: str | None  # None | "filtered" | "student"
    meta: bool
    kelly: bool
    momentum: bool = False


ARM_SPECS: dict[str, ArmSpec] = {
    "A": ArmSpec(None, meta=False, kelly=False, momentum=True),
    "B": ArmSpec(None, meta=False, kelly=False),
    "C": ArmSpec("filtered", meta=False, kelly=False),
    "D": ArmSpec("student", meta=False, kelly=False),
    "E": ArmSpec("student", meta=True, kelly=False),
    "F": ArmSpec("student", meta=True, kelly=True),
    "G": ArmSpec("filtered", meta=True, kelly=True),
}


@dataclass(frozen=True)
class SymbolInputs:
    symbol: str
    events: pl.DataFrame  # wide: decision_time, label_end_time, net/meta long/short, σ, fracs
    bars_1m: pl.DataFrame
    funding: pl.DataFrame
    spec: InstrumentSpec


def wide_events(
    labels: pl.DataFrame, features: pl.DataFrame, bars_1h: pl.DataFrame
) -> pl.DataFrame:
    """label_events (uzun) + özellikler + referans fiyat → karar anı başına tek satır."""
    keys = ["symbol", "decision_time"]
    common = ["sigma", "stop_frac", "tp_frac"]
    lo = labels.filter(pl.col("direction") == "long").select(
        *keys,
        *common,
        pl.col("net_ret").cast(pl.Float64).alias("net_long"),
        pl.col("meta_label").alias("meta_long"),
        pl.col("label_end_time").alias("end_long"),
    )
    sh = labels.filter(pl.col("direction") == "short").select(
        *keys,
        pl.col("net_ret").cast(pl.Float64).alias("net_short"),
        pl.col("meta_label").alias("meta_short"),
        pl.col("label_end_time").alias("end_short"),
    )
    ref = bars_1h.select(
        pl.col("symbol"),
        pl.col("available_at").alias("decision_time"),
        pl.col("close").alias("reference_price"),
    )
    return (
        lo.join(sh, on=keys, how="inner")
        .with_columns(pl.max_horizontal("end_long", "end_short").alias("label_end_time"))
        .drop("end_long", "end_short")
        .join(features, on=keys, how="inner")
        .join(ref, on=keys, how="inner")
        .sort("symbol", "decision_time")
    )


def _x(df: pl.DataFrame, cols: list[str]) -> F64:
    out: F64 = df.select(pl.col(c).cast(pl.Float64) for c in cols).to_numpy()
    return out


@dataclass
class ResearchContext:
    feats: list[str]
    ms: ModelSettings
    seed: int
    symbols: list[str]
    label_span: timedelta  # azami etiket süresi (karar → etiket bitişi üst sınırı)


def _obs(df: pl.DataFrame, ctx: ResearchContext) -> pl.DataFrame:
    return df.drop_nulls(list(ctx.ms.teacher.observations))


def _fit_hmm(train: pl.DataFrame, ctx: ResearchContext, horizon: int) -> TeacherHMM:
    t = _obs(train, ctx).sort("symbol", "decision_time")
    lengths = [n for _, n in t.group_by("symbol", maintain_order=True).len().iter_rows()]
    ts = ctx.ms.teacher.model_copy(update={"horizon_hours": horizon})
    return TeacherHMM.fit(_x(t, list(ts.observations)), ts, ctx.seed, lengths)


def _regime_cols(k: int, prefix: str) -> list[str]:
    return [f"{prefix}_{i}" for i in range(k)]


def _filtered(
    hmm: TeacherHMM, history: pl.DataFrame, rows: pl.DataFrame, ctx: ResearchContext
) -> pl.DataFrame:
    """Nedensel rejim: her sembolün geçmişi baştan filtrelenir, istenen satırlar seçilir."""
    names = _regime_cols(ctx.ms.teacher.n_states, "hmm")
    parts = []
    for sym in ctx.symbols:
        h = _obs(history.filter(pl.col("symbol") == sym), ctx).sort("decision_time")
        if h.height == 0:
            continue
        q = hmm.filtered_posteriors(_x(h, list(ctx.ms.teacher.observations)))
        parts.append(
            h.select("symbol", "decision_time").with_columns(
                pl.Series(n, q[:, i]) for i, n in enumerate(names)
            )
        )
    reg = pl.concat(parts) if parts else pl.DataFrame()
    return rows.join(reg, on=["symbol", "decision_time"], how="left")


def _student(train: pl.DataFrame, ctx: ResearchContext) -> StudentLGBM | None:
    """Öğretmen (h) yalnız train'e fit → sınırlı ufuklu hedefler → öğrenci fit."""
    teacher = _fit_hmm(train, ctx, ctx.ms.teacher.horizon_hours)
    xs, qs = [], []
    for sym in ctx.symbols:
        t = _obs(train.filter(pl.col("symbol") == sym), ctx).sort("decision_time")
        if t.height == 0:
            continue
        q, valid = teacher.bounded_posteriors(_x(t, list(ctx.ms.teacher.observations)))
        xs.append(_x(t, ctx.feats)[valid])
        qs.append(q[valid])
    if not xs:
        return None
    return StudentLGBM.fit(np.vstack(xs), np.vstack(qs), ctx.feats, ctx.ms.student, ctx.seed)


def _with_student(model: StudentLGBM, rows: pl.DataFrame, ctx: ResearchContext) -> pl.DataFrame:
    names = _regime_cols(ctx.ms.teacher.n_states, "stu")
    p = model.predict(_x(rows, ctx.feats))
    return rows.with_columns(pl.Series(n, p[:, i]) for i, n in enumerate(names))


def _dir_cols(arm: ArmSpec, ctx: ResearchContext) -> list[str]:
    k = ctx.ms.teacher.n_states
    if arm.regime == "student":
        return [*ctx.feats, *_regime_cols(k, "stu")]
    if arm.regime == "filtered":
        return [*ctx.feats, *_regime_cols(k, "hmm")]
    return list(ctx.feats)


@dataclass
class _DirModels:
    long: DirectionModel
    short: DirectionModel


def _fit_dir(rows: pl.DataFrame, cols: list[str], ctx: ResearchContext) -> _DirModels | None:
    x = _x(rows, cols)
    yl = rows["meta_long"].to_numpy().astype(int)
    ys = rows["meta_short"].to_numpy().astype(int)
    if len(np.unique(yl)) < 2 or len(np.unique(ys)) < 2:
        return None
    return _DirModels(
        DirectionModel.fit(x, yl, cols, ctx.ms.direction, ctx.seed),
        DirectionModel.fit(x, ys, cols, ctx.ms.direction, ctx.seed + 1),
    )


def _score(m: _DirModels, rows: pl.DataFrame, cols: list[str]) -> pl.DataFrame:
    x = _x(rows, cols)
    return rows.with_columns(
        pl.Series("score_long", m.long.score(x)), pl.Series("score_short", m.short.score(x))
    )


def _meta_frame(rows: pl.DataFrame, reg: list[str], direction: str) -> F64:
    d = 1.0 if direction == "long" else -1.0
    base = rows.select(
        *(pl.col(c).cast(pl.Float64) for c in reg),
        pl.col("score_long"),
        pl.col("score_short"),
        (pl.col("score_long") - pl.col("score_short")).alias("diff"),
        pl.col("sigma"),
    ).to_numpy()
    out: F64 = np.column_stack([base, np.full(rows.height, d)])
    return out


def _chosen(rows: pl.DataFrame, ds: DecisionSettings) -> pl.DataFrame:
    dirs = [
        select_direction(
            a, b, min_score=ds.direction.min_score, min_margin=ds.direction.min_margin
        ).value
        for a, b in zip(rows["score_long"].to_list(), rows["score_short"].to_list(), strict=True)
    ]
    return (
        rows.with_columns(pl.Series("chosen", dirs))
        .filter(pl.col("chosen") != "flat")
        .with_columns(
            pl.when(pl.col("chosen") == "long")
            .then(pl.col("meta_long"))
            .otherwise(pl.col("meta_short"))
            .alias("y"),
            pl.when(pl.col("chosen") == "long")
            .then(pl.col("net_long"))
            .otherwise(pl.col("net_short"))
            .alias("net"),
        )
    )


@dataclass
class _Meta:
    model: DirectionModel
    cal: Calibrator
    payoff_long: Payoff
    payoff_short: Payoff
    n_cal: int
    report: dict[str, float]


def _xy(rows: pl.DataFrame, reg: list[str]) -> tuple[F64, npt.NDArray[np.int_], F64]:
    """Seçilmiş satırlardan meta girdisi, etiket ve net getiri (önce long, sonra short)."""
    parts = [rows.filter(pl.col("chosen") == d) for d in ("long", "short")]
    x = np.vstack([_meta_frame(p, reg, d) for p, d in zip(parts, ("long", "short"), strict=True)])
    y = np.concatenate([p["y"].to_numpy() for p in parts]).astype(int)
    net = np.concatenate([p["net"].to_numpy() for p in parts]).astype(np.float64)
    return x, y, net


def _fit_meta(  # noqa: PLR0917 — fit/kalibrasyon/skor parçaları sırayla verilir
    fit_rows: pl.DataFrame,
    cal_rows: pl.DataFrame,
    score_rows: pl.DataFrame,
    reg: list[str],
    ds: DecisionSettings,
    ctx: ResearchContext,
) -> _Meta | str:
    """Meta-model `fit_rows`'a fit edilir, kalibratör ve payoff `cal_rows` (+fit) ile kurulur;
    aday seçim skoru yalnız sonraki `score_rows` parçasında ölçülür (üç ayrı, purge'lı parça)."""
    f, c, sc = _chosen(fit_rows, ds), _chosen(cal_rows, ds), _chosen(score_rows, ds)
    if f.height < 50 or c.height < 50:
        return "meta için yetersiz seçilmiş örnek"
    xf, yf, _ = _xy(f, reg)
    if len(np.unique(yf)) < 2:
        return "meta etiketi tek sınıf"
    names = [*reg, "score_long", "score_short", "diff", "sigma", "dir"]
    model = DirectionModel.fit(xf, yf, names, ctx.ms.direction, ctx.seed + 7)
    xc, yc, _ = _xy(c, reg)
    if len(np.unique(yc)) < 2:
        return "kalibrasyon etiketi tek sınıf"
    raw = model.score(xc)
    cal = Calibrator.fit(raw, yc, ds.calibration.method)
    allc = pl.concat([f, c])
    try:
        pl_ = estimate_payoff(
            allc.filter(pl.col("chosen") == "long")["net"].to_numpy(),
            z=ds.ev.z,
            min_samples=ds.ev.min_samples,
        )
        ps_ = estimate_payoff(
            allc.filter(pl.col("chosen") == "short")["net"].to_numpy(),
            z=ds.ev.z,
            min_samples=ds.ev.min_samples,
        )
    except PayoffError as exc:
        return f"payoff: {exc}"
    pc = cal.predict(raw)
    rep = {
        "brier_raw": brier(raw, yc),
        "brier_cal": brier(pc, yc),
        "logloss_cal": log_loss(pc, yc),
        "base_rate": float(yc.mean()),
        **_inner_score(sc, model, cal, (pl_, ps_), reg, ds),
    }
    return _Meta(model, cal, pl_, ps_, int(yc.size), rep)


def _inner_score(  # noqa: PLR0917 — iç yardımcı, tek çağıran _fit_meta
    sc: pl.DataFrame,
    model: DirectionModel,
    cal: Calibrator,
    payoffs: tuple[Payoff, Payoff],
    reg: list[str],
    ds: DecisionSettings,
) -> dict[str, float]:
    """Ayar seçimi için iç skor: kalibrasyondan SONRAKİ ayrı parçada (eğitim içi, testten önce)
    ihtiyatlı EV filtresinden geçen adayların gerçekleşen net getirisi.

    Tasarım sınırlaması (belgelenmiş): skor etiket tabanlıdır; F/G'nin Kelly boyutlandırması,
    dolmayan emirler ve açık pozisyon kısıtı yansımaz. Bu yüzden E ve F aynı skoru alır.
    """
    if sc.height == 0:
        return {"inner_n": 0.0, "inner_mean_net": 0.0, "inner_sum_net": 0.0}
    xs, _, nets = _xy(sc, reg)
    p = cal.predict(np.clip(model.score(xs), 0, 1))
    n_long = int((sc["chosen"] == "long").sum())
    is_long = np.arange(nets.size) < n_long
    g = np.where(is_long, payoffs[0].gain_low, payoffs[1].gain_low)
    loss = np.where(is_long, payoffs[0].loss_high, payoffs[1].loss_high)
    take = p * g - (1 - p) * loss > ds.ev.error_margin
    sel = nets[take]
    return {
        "inner_n": float(sel.size),
        "inner_mean_net": float(sel.mean()) if sel.size else 0.0,
        "inner_sum_net": float(sel.sum()),
    }


def _with_meta(rows: pl.DataFrame, meta: _Meta, reg: list[str]) -> pl.DataFrame:
    pl_ = meta.cal.predict(np.clip(meta.model.score(_meta_frame(rows, reg, "long")), 0, 1))
    ps_ = meta.cal.predict(np.clip(meta.model.score(_meta_frame(rows, reg, "short")), 0, 1))
    return rows.with_columns(pl.Series("p_meta_long", pl_), pl.Series("p_meta_short", ps_))


SIGNAL_OUT = [
    "symbol",
    "decision_time",
    "score_long",
    "score_short",
    "sigma",
    "stop_frac",
    "tp_frac",
    "reference_price",
]


@dataclass
class ArmSignal:
    """Bir kolun bir outer fold'daki test sinyalleri (+ meta kollarında payoff tahmini)."""

    signals: pl.DataFrame
    payoff_long: Payoff | None = None
    payoff_short: Payoff | None = None
    n_calibration: int = 0


def _regime_frames(
    train: pl.DataFrame,
    test: pl.DataFrame,
    history: pl.DataFrame,
    parts: list[tuple[pl.DataFrame, pl.DataFrame]],
    ctx: ResearchContext,
) -> tuple[list[pl.DataFrame], pl.DataFrame]:
    """İç va parçalarına OOF rejim sütunları; teste tüm eğitimle fit edilmiş rejim sütunları."""

    def attach(tr: pl.DataFrame, rows: pl.DataFrame) -> pl.DataFrame:
        stu = _student(tr, ctx)
        if stu is None:
            raise ValueError("öğrenci eğitilemedi")
        return _filtered(_fit_hmm(tr, ctx, 0), history, _with_student(stu, rows, ctx), ctx)

    return [attach(tr, va) for tr, va in parts], attach(train, test)


def _momentum(test_x: pl.DataFrame) -> ArmSignal:
    sig = (
        test_x.with_columns(
            pl.when(pl.col("ret_24h") > 0)
            .then(1.0)
            .when(pl.col("ret_24h") < 0)
            .then(0.0)
            .otherwise(0.5)
            .alias("score_long")
        )
        .with_columns((1 - pl.col("score_long")).alias("score_short"))
        .select(SIGNAL_OUT)
    )
    return ArmSignal(sig)


def _tmin(df: pl.DataFrame) -> datetime:
    v = df["decision_time"].min()
    if not isinstance(v, datetime):
        raise TypeError("decision_time datetime olmalı")
    return v


def _tmax(df: pl.DataFrame) -> datetime:
    v = df["decision_time"].max()
    if not isinstance(v, datetime):
        raise TypeError("decision_time datetime olmalı")
    return v


def _meta_arm(
    sig: pl.DataFrame,
    oof: list[pl.DataFrame],
    *,
    cols: list[str],
    reg: list[str],
    ds: DecisionSettings,
    vs: ValidationSettings,
    ctx: ResearchContext,
) -> tuple[ArmSignal | None, dict[str, Any]]:
    # Yön OOF: va_<j'ye (purge'lı) fit → va_j (j>=2). Son OOF parçası zamanca ikiye bölünür:
    # ilk yarı kalibrasyon + payoff, ikinci yarı aday seçim skoru. Meta önceki parçalara fit edilir.
    span = ctx.label_span
    dir_oof = []
    for j in range(1, len(oof)):
        start = _tmin(oof[j])
        m = _fit_dir(usable_before(pl.concat(oof[:j]), start, vs, label_span=span), cols, ctx)
        if m is not None:
            dir_oof.append(_score(m, oof[j], cols))
    if len(dir_oof) < 2:
        return None, {"error": "yön OOF yetersiz"}
    last = dir_oof[-1]
    mid = _tmin(last) + (_tmax(last) - _tmin(last)) / 2
    cal_part = last.filter(pl.col("decision_time") < mid)
    score_part = last.filter(pl.col("decision_time") >= mid)
    fit_part = usable_before(pl.concat(dir_oof[:-1]), _tmin(last), vs, label_span=span)
    cal_part = usable_before(cal_part, mid, vs, label_span=span)
    meta = _fit_meta(fit_part, cal_part, score_part, reg, ds, ctx)
    if isinstance(meta, str):
        return None, {"error": meta}
    out = _with_meta(sig, meta, reg).select(*SIGNAL_OUT, "p_meta_long", "p_meta_short")
    rep = {
        "meta": meta.report,
        "payoff": {"long": asdict(meta.payoff_long), "short": asdict(meta.payoff_short)},
        "n_cal": meta.n_cal,
    }
    return ArmSignal(out, meta.payoff_long, meta.payoff_short, meta.n_cal), rep


def fold_signals(
    events: pl.DataFrame,
    fold: Fold,
    vs: ValidationSettings,
    ds: DecisionSettings,
    ctx: ResearchContext,
) -> tuple[dict[str, ArmSignal], dict[str, Any]]:
    """Bir outer fold için her kolun test sinyalleri ve tanılama raporu."""
    train, test = split(events, fold, vs, label_span=ctx.label_span)
    report: dict[str, Any] = {"fold": fold.index, "train_rows": train.height}
    report["test_rows"] = test.height
    history = events.filter(pl.col("decision_time") < fold.test_end)
    oof, test_x = _regime_frames(
        train,
        test,
        history,
        inner_splits(train, vs.inner_folds, vs, label_span=ctx.label_span),
        ctx,
    )
    rows_all = pl.concat(oof)
    k = ctx.ms.teacher.n_states
    out: dict[str, ArmSignal] = {}
    for arm in ARMS:
        spec = ARM_SPECS[arm]
        if spec.momentum:
            out[arm] = _momentum(test_x)
            continue
        cols = _dir_cols(spec, ctx)
        final = _fit_dir(rows_all, cols, ctx)
        if final is None:
            report[arm] = {"error": "yön modeli eğitilemedi"}
            continue
        sig = _score(final, test_x, cols)
        if not spec.meta:
            out[arm] = ArmSignal(sig.select(SIGNAL_OUT))
            continue
        reg = _regime_cols(k, "stu" if spec.regime == "student" else "hmm")
        res, report[arm] = _meta_arm(sig, oof, cols=cols, reg=reg, ds=ds, vs=vs, ctx=ctx)
        if res is not None:
            out[arm] = res
    return out, report


def _arm_settings(ds: DecisionSettings, arm: str) -> DecisionSettings:
    kelly = ARM_SPECS[arm].kelly
    return ds.model_copy(
        update={"sizing": ds.sizing.model_copy(update={"mode": "kelly" if kelly else "fixed"})}
    )


def _result(res: Any, initial_equity: Decimal) -> dict[str, Any]:
    eq = res.daily_equity["equity"].to_numpy()
    dates = [d.isoformat() for d in res.daily_equity["date"].to_list()]
    pnl = np.array([float(t.pnl + t.funding) for t in res.trades])
    out: dict[str, Any] = {"skipped": res.skipped, "ambiguous_exits": res.ambiguous_exits}
    if eq.size >= 1:
        out["metrics"] = asdict(summarize(np.concatenate([[float(initial_equity)], eq]), pnl))
    out["trade_pnl_frac"] = (pnl / float(initial_equity)).tolist()
    out["dates"] = dates  # günlük özsermaye noktalarının takvim günleri (UTC)
    out["daily_equity"] = [float(initial_equity), *eq.tolist()]
    return out


def backtest_arm(
    arm_sig: ArmSignal,
    inputs: dict[str, SymbolInputs],
    fold: Fold,
    arm: str,
    *,
    stress: Decimal,
    initial_equity: Decimal,
    ds: DecisionSettings,
    limits: RiskLimits,
    cost_settings: CostSettings,
    max_hold: timedelta,
    execution: ExecutionSettings = MARKET,
) -> dict[str, Any]:
    """Bağımsız blok: tek fold, kendi başlangıç sermayesi ve zirvesi (karşılaştırma raporu)."""
    return backtest_account(
        [(fold, arm_sig)],
        inputs,
        arm,
        stress=stress,
        initial_equity=initial_equity,
        ds=ds,
        limits=limits,
        cost_settings=cost_settings,
        max_hold=max_hold,
        execution=execution,
    ) | {"fold": fold.index}


def backtest_account(
    blocks: list[tuple[Fold, ArmSignal]],
    inputs: dict[str, SymbolInputs],
    arm: str,
    *,
    stress: Decimal,
    initial_equity: Decimal,
    ds: DecisionSettings,
    limits: RiskLimits,
    cost_settings: CostSettings,
    max_hold: timedelta,
    execution: ExecutionSettings = MARKET,
    block_exec: Sequence[tuple[ExecutionSettings | None, timedelta | None]] | None = None,
) -> dict[str, Any]:
    """Tek hesap: verilen blokların sinyalleri tek akışta; sermaye, zirve, açık pozisyonlar ve
    gün/hafta limitleri bloklar boyunca taşınır. Her blok kendi modelinin payoff'unu kullanır."""
    order = sorted(range(len(blocks)), key=lambda i: blocks[i][0].test_start)
    blocks = [blocks[i] for i in order]
    if block_exec is not None:
        block_exec = [block_exec[i] for i in order]  # sıralı kopya
    first, last = blocks[0][0], blocks[-1][0]
    longest = max([max_hold, *[h for _, h in block_exec or [] if h is not None]])
    end = last.test_end + longest + timedelta(hours=2)
    schedule = tuple(
        BlockParams(f.test_start, a.payoff_long, a.payoff_short, a.n_calibration, exe, hold)
        for (f, a), (exe, hold) in zip(
            blocks, block_exec or [(None, None)] * len(blocks), strict=True
        )
    )
    data = []
    for sym, inp in inputs.items():
        s = pl.concat(
            [a.signals.filter(pl.col("symbol") == sym) for _, a in blocks],
            how="diagonal_relaxed",
        )
        s = s.rename({"sigma": "sigma_1h"}).drop("symbol").sort("decision_time")
        # Bir saat önceden başla: blok başındaki funding/değerleme için son kapanmış mum gerekir.
        bars = inp.bars_1m.filter(
            (pl.col("open_time") >= first.test_start - timedelta(hours=1))
            & (pl.col("open_time") < end)
        )
        fund = inp.funding.filter(
            (pl.col("funding_time") >= first.test_start) & (pl.col("funding_time") < end)
        )
        data.append(SymbolData(sym, s, bars, fund, inp.spec, blocks=schedule))
    res = run_backtest(
        data,
        initial_equity=initial_equity,
        settings=_arm_settings(ds, arm),
        limits=limits,
        cost=CostModel(cost_settings, stress),
        use_meta=ARM_SPECS[arm].meta,
        max_hold=max_hold,
        execution=execution,
    )
    return {
        "arm": arm,
        "folds": [f.index for f, _ in blocks],
        "stress": float(stress),
        **_result(res, initial_equity),
    }


def git_commit(repo: Path) -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def configs_hash(config_dir: Path) -> str:
    """Tüm config dosyalarının (ad + içerik) SHA-256'sı; deney klasörü adında kullanılır."""
    h = hashlib.sha256()
    for f in sorted(config_dir.iterdir()):
        if f.is_file():
            h.update(f.name.encode())
            h.update(f.read_bytes())
    return h.hexdigest()


def experiment_dir(root: Path, cfg_hash: str, now: datetime, tag: str = "") -> Path:
    name = f"{now:%Y%m%dT%H%M%S}_{cfg_hash[:12]}" + (f"_{tag}" if tag else "")
    d = root / "artifacts" / "experiments" / name
    d.mkdir(parents=True, exist_ok=False)
    return d


__all__ = [
    "ARMS",
    "ARM_SPECS",
    "ArmSignal",
    "ResearchContext",
    "SymbolInputs",
    "backtest_account",
    "backtest_arm",
    "configs_hash",
    "experiment_dir",
    "fold_signals",
    "git_commit",
    "outer_folds",
    "wide_events",
]
