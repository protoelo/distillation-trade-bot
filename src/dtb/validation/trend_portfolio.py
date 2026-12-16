"""Trend v4 sinyalleri + botun karar ve risk katmanı: tek hesap, çok sembollü portföy.

Girişler botun ortak decide() fonksiyonundan geçer (CLAUDE.md kural 7), yani:
  sabit risk (base.yaml trade_risk), d_stress = stop_frac + 2·(taker + aleyhe) + gap_buffer,
  vol cap (σ_1h, decision.yaml), portföy / aynı yön stresli risk bütçesi, brüt kaldıraç,
  lot aşağı yuvarlama, min notional ve Risk Governor (DD durdurma, günlük / haftalık kayıp).
Sinyal yönü decide()'a skor olarak verilir (long: 1/0, short: 0/1); meta ve Kelly kapalıdır.

Çıkışlar (stop, chandelier trailing, ters sinyalde kapanış) reduce-only'dir; hiçbir limit
tarafından engellenmez (kural 5). Ters sinyalde önce mevcut pozisyon kapanır, yeni giriş yine
decide()'dan geçer.

Açık pozisyonun stresli riski trailing stop ile güncellenir (stop yaklaştıkça bütçe serbest kalır):
  risk = qty·|kapanış − stop| + notional·(2·(taker + a) + gap_buffer)

Aynı anda olay sırası (bot backtest'i gibi): tüm semboller için stop → funding → trailing,
sonra kararlar sembol sırasıyla. Gün/hafta başı equity'si ve zirve, piyasa değerli equity'den.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from decimal import Decimal

import numpy as np
import polars as pl

from dtb.config.settings import RiskLimits
from dtb.contracts.enums import Direction
from dtb.costs.model import CostModel
from dtb.engine.decision import DecisionSettings, MarketInputs, decide
from dtb.engine.instruments import InstrumentSpec
from dtb.labeling.triple_barrier import LabelSettings, hourly_volatility
from dtb.risk.governor import AccountState, Exposure, RejectReason
from dtb.validation.trend_v4 import F64, B, Trade, TrendV4Settings, scale

_BPS = Decimal(10_000)


def with_sigma(sig: pl.DataFrame, bars_1h: pl.DataFrame, ls: LabelSettings) -> pl.DataFrame:
    """TF mumlarına, kapanış anında bilinen σ_1h'yi (labeling.yaml EWMA) ekler."""
    vol = hourly_volatility(bars_1h, ls).drop_nulls("sigma").sort("available_at")
    return sig.sort("available_at").join_asof(vol, on="available_at", strategy="backward")


@dataclass(frozen=True, slots=True)
class SymbolFeed:
    symbol: str
    sig: pl.DataFrame  # signals() + sigma
    funding: pl.DataFrame  # funding_time, funding_rate[, mark_price]
    spec: InstrumentSpec


@dataclass(frozen=True, slots=True)
class PortfolioResult:
    times: list[datetime]
    equity: F64
    trades: list[Trade]
    skips: dict[str, int]  # karar verilmeyen sinyaller: no_trade / risk ret nedeni
    halted_at: datetime | None  # ilk drawdown_stop reddi
    open_positions: dict[str, int]


@dataclass
class _Pos:
    direction: int
    qty: float
    entry_price: float
    entry_time: datetime
    entry_fee: float
    stop: float
    extreme: float
    funding: float = 0.0


@dataclass
class _Sym:
    feed: SymbolFeed
    rows: dict[datetime, int]
    o: F64
    h: F64
    lo: F64
    c: F64
    atr: F64
    sigma: F64
    long_sig: B
    short_sig: B
    f_time: list[datetime]
    f_rate: F64
    f_mark: F64
    fi: int = 0
    last_close: float = math.nan
    pos: _Pos | None = None
    trades: list[Trade] = field(default_factory=list)


def _dec(x: float) -> Decimal:
    # numpy float64'ün repr'ı "np.float64(...)" olduğu için önce yerleşik float'a çevrilir.
    return Decimal(repr(float(x)))


def _week_start(t: datetime) -> datetime:
    d = t.replace(hour=0, minute=0, second=0, microsecond=0)
    return d - timedelta(days=d.weekday())


def _prep(feed: SymbolFeed) -> _Sym:
    s = feed.sig.sort("available_at")
    f = feed.funding.sort("funding_time")
    times: list[datetime] = s["available_at"].to_list()

    def col(df: pl.DataFrame, k: str) -> F64:
        out: F64 = df[k].cast(pl.Float64).fill_null(np.nan).to_numpy().astype(np.float64)
        return out

    return _Sym(
        feed=feed,
        rows={t: i for i, t in enumerate(times)},
        o=col(s, "open"),
        h=col(s, "high"),
        lo=col(s, "low"),
        c=col(s, "close"),
        atr=col(s, "atr"),
        sigma=col(s, "sigma"),
        long_sig=s["long_sig"].to_numpy().astype(np.bool_),
        short_sig=s["short_sig"].to_numpy().astype(np.bool_),
        f_time=f["funding_time"].to_list(),
        f_rate=col(f, "funding_rate"),
        f_mark=col(f, "mark_price") if "mark_price" in f.columns else np.full(f.height, np.nan),
    )


def simulate_portfolio(  # noqa: PLR0912, PLR0915 — olay döngüsü tek yerde okunur kalsın
    feeds: list[SymbolFeed],
    s: TrendV4Settings,
    tf_hours: int,
    *,
    decision: DecisionSettings,
    limits: RiskLimits,
    cost: CostModel,
    initial_equity: float,
) -> PortfolioResult:
    """Tek hesapta tüm semboller; girişler decide() + Risk Governor, çıkışlar reduce-only."""
    if initial_equity <= 0 or not feeds:
        raise ValueError("initial_equity > 0 ve en az bir sembol gerekli")
    sc = scale(s, tf_hours)
    fee = float(cost.fee_rate(is_maker=False))
    adv = float(cost.adverse_bps() / _BPS)
    buffer = 2 * (fee + adv) + decision.sizing.gap_buffer
    syms = [_prep(f) for f in feeds]
    grid = sorted({t for x in syms for t in x.rows})

    cash = initial_equity
    peak = day_start = week_start = initial_equity
    day_key = week_key = None
    skips: Counter[str] = Counter()
    halted_at: datetime | None = None
    out_t: list[datetime] = []
    out_e: list[float] = []

    def mtm() -> float:
        e = cash
        for x in syms:
            if x.pos is not None:
                e += x.pos.direction * x.pos.qty * (x.last_close - x.pos.entry_price)
        return e

    def close(x: _Sym, raw: float, t: datetime, reason: str) -> float:
        p = x.pos
        if p is None:
            raise RuntimeError("kapatılacak pozisyon yok")
        fill = raw * (1 - adv) if p.direction == 1 else raw * (1 + adv)
        exit_fee = p.qty * fill * fee
        gross = p.direction * p.qty * (fill - p.entry_price)
        x.trades.append(
            Trade(
                p.direction,
                p.entry_time,
                t,
                p.entry_price,
                fill,
                p.qty,
                gross - p.entry_fee - exit_fee + p.funding,
                p.funding,
                reason,
                x.feed.symbol,
            )
        )
        x.pos = None
        return gross - exit_fee

    for t in grid:
        # Gün / hafta başı: önceki anın piyasa değerli equity'si (gün = t − 1 ms'nin tarihi).
        e_prev = mtm()
        d = (t - timedelta(milliseconds=1)).date()
        wk = _week_start(t - timedelta(milliseconds=1))
        if d != day_key:
            day_key, day_start = d, e_prev
        if wk != week_key:
            week_key, week_start = wk, e_prev

        # 1) Çıkışlar ve funding (risk azaltan yol; limit yok).
        for x in syms:
            i = x.rows.get(t)
            if i is None:
                continue
            stopped = False
            if x.pos is not None:
                p = x.pos
                hit = x.lo[i] <= p.stop if p.direction == 1 else x.h[i] >= p.stop
                if hit:
                    gap = x.o[i] <= p.stop if p.direction == 1 else x.o[i] >= p.stop
                    cash += close(x, x.o[i] if gap else p.stop, t, "stop")
                    stopped = True
            while x.fi < len(x.f_time) and x.f_time[x.fi] < t:
                p2 = x.pos
                if p2 is not None and not stopped and x.f_time[x.fi] > p2.entry_time:
                    mark = x.f_mark[x.fi] if np.isfinite(x.f_mark[x.fi]) else x.last_close
                    flow = -p2.direction * p2.qty * mark * x.f_rate[x.fi]
                    cash += flow
                    p2.funding += flow
                x.fi += 1
            x.last_close = x.c[i]
            p3 = x.pos
            if p3 is not None and np.isfinite(x.atr[i]):
                if p3.direction == 1:
                    p3.extreme = max(p3.extreme, x.h[i])
                    p3.stop = max(p3.stop, p3.extreme - x.atr[i] * sc.ch_mult)
                else:
                    p3.extreme = min(p3.extreme, x.lo[i])
                    p3.stop = min(p3.stop, p3.extreme + x.atr[i] * sc.ch_mult)

        eq = mtm()
        peak = max(peak, eq)

        # 2) Kararlar (sembol sırasıyla); her giriş decide() + Risk Governor'dan geçer.
        for x in syms:
            i = x.rows.get(t)
            if i is None:
                continue
            want = 1 if x.long_sig[i] else -1 if x.short_sig[i] else 0
            if want == 0 or (x.pos is not None and x.pos.direction == want):
                continue
            if x.pos is not None:
                cash += close(x, x.c[i], t, "reverse")
            eq = mtm()
            if not (np.isfinite(x.atr[i]) and x.atr[i] > 0 and x.c[i] > 0):
                skips["invalid_input"] += 1
                continue
            exposures = tuple(
                Exposure(
                    y.feed.symbol,
                    Direction.LONG if y.pos.direction == 1 else Direction.SHORT,
                    _dec(y.pos.qty * y.last_close),
                    _dec(
                        y.pos.qty * abs(y.last_close - y.pos.stop)
                        + y.pos.qty * y.last_close * buffer
                    ),
                )
                for y in syms
                if y.pos is not None
            )
            account = AccountState(
                equity=_dec(eq),
                peak_equity=_dec(peak),
                day_start_equity=_dec(day_start),
                week_start_equity=_dec(week_start),
                exposures=exposures,
            )
            m = MarketInputs(
                symbol=x.feed.symbol,
                score_long=1.0 if want == 1 else 0.0,
                score_short=1.0 if want == -1 else 0.0,
                p_meta_long=None,
                p_meta_short=None,
                n_calibration=0,
                payoff_long=None,
                payoff_short=None,
                sigma_1h=float(x.sigma[i]),
                stop_frac=float(x.atr[i] * sc.sl_mult / x.c[i]),
                reference_price=_dec(x.c[i]),
            )
            res = decide(
                m,
                account,
                settings=decision,
                limits=limits,
                cost=cost,
                spec=x.feed.spec,
                use_meta=False,
            )
            if res.intent is None:
                key = res.no_trade.value if res.no_trade else "unknown"
                skips[key] += 1
                for r in res.risk_reasons:
                    skips[f"risk:{r.value}"] += 1
                if RejectReason.DRAWDOWN_STOP in res.risk_reasons and halted_at is None:
                    halted_at = t
                continue
            qty = float(res.intent.qty)
            fill = x.c[i] * (1 + adv) if want == 1 else x.c[i] * (1 - adv)
            entry_fee = qty * fill * fee
            cash -= entry_fee
            x.pos = _Pos(
                want,
                qty,
                fill,
                t,
                entry_fee,
                float(res.intent.stop_price),
                x.h[i] if want == 1 else x.lo[i],
            )

        out_t.append(t)
        out_e.append(mtm())

    trades = sorted((tr for x in syms for tr in x.trades), key=lambda tr: tr.exit_time)
    return PortfolioResult(
        out_t,
        np.asarray(out_e, dtype=np.float64),
        trades,
        dict(skips),
        halted_at,
        {x.feed.symbol: x.pos.direction for x in syms if x.pos is not None},
    )


def without_loss_limits(limits: RiskLimits) -> RiskLimits:
    """Karşılaştırma kolu: aynı boyutlandırma ve bütçeler, ama DD/günlük/haftalık limitler etkisiz.
    Governor'ın kayıp limitlerinin etkisini boyutlandırmanın etkisinden ayırmak için."""
    off = Decimal("0.99")
    return limits.model_copy(
        update={
            "daily_loss_limit": off,
            "weekly_loss_limit": off,
            "drawdown_warn": Decimal("0.98"),
            "drawdown_stop": off,
        }
    )


__all__ = [
    "PortfolioResult",
    "SymbolFeed",
    "simulate_portfolio",
    "with_sigma",
    "without_loss_limits",
]
