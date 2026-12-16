"""Trend v4: TradingView "scalpingmert trend v4" stratejisinin backtest'i (model yok).

Ablation kollarından (A–G) ayrı, bağımsız bir kural tabanlı referanstır. Pine ile aynı mantık:

  Filtre : önceki TAMAMLANMIŞ günün kapanışı > günlük EMA ve EMA yükseliyor (short: tersi);
           kapanış > trend EMA; ADX > eşik.
  Giriş  : kapanış, önceki N barın en yükseğini (short: en düşüğünü) aşarsa bar kapanışında
           (Pine process_orders_on_close). Dolum = kapanış × (1 ± a), a = aleyhe bps; taker ücret.
           Ters sinyal açık pozisyonu kapanışta kapatıp yeni yönde açar (Pine strategy.entry).
  Stop   : başlangıç = kapanış ∓ k_sl·ATR. Her kapanışta chandelier:
           long  stop = max(stop, HH − k_ch·ATR),  short stop = min(stop, LL + k_ch·ATR)
           (HH/LL girişten beri en iyi fiyat; stop yalnız lehte hareket eder).
           Sonraki barda low <= stop ise stop'tan; açılış zaten stop'un ötesindeyse açılıştan dolar.
  Boyut  : qty = min(E·risk / (k_sl·ATR), E·max_notional / kapanış), E = piyasa değerli equity.

Uzunluklar saat cinsinden: bar = round(saat / TF). ATR çarpanı √(4 / TF) ile ölçeklenir.
Göstergeler Pine ta.* tanımlarını izler (EMA ve RMA ilk n değerin SMA'sıyla tohumlanır).

Bilinen yaklaşıklıklar (raporda da yazılır):
  - Fiyatlar araştırma hesabı için float64'tür; emir/muhasebe katmanının Decimal'i değildir.
  - Stop dolumu 1m değil TF mumuyla simüle edilir (açılış gap'i ihtiyatla açılıştan dolar).
  - Funding, pozisyon barın başında açıksa ve o barda stop olmadıysa uygulanır (mum içi sıra yok).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Annotated

import numpy as np
import numpy.typing as npt
import polars as pl
import yaml
from pydantic import BaseModel, ConfigDict, Field

F64 = npt.NDArray[np.float64]
B = npt.NDArray[np.bool_]


class TrendV4Settings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    timeframes_hours: tuple[Annotated[int, Field(ge=1, le=24)], ...] = Field(min_length=1)
    htf_ema_days: Annotated[int, Field(ge=2)]
    trend_hours: Annotated[int, Field(ge=1)]
    breakout_hours: Annotated[int, Field(ge=1)]
    adx_hours: Annotated[int, Field(ge=1)]
    adx_min: Annotated[float, Field(ge=0)]
    sl_mult_4h: Annotated[float, Field(gt=0)]
    ch_mult_4h: Annotated[float, Field(gt=0)]
    risk_per_trade: Annotated[float, Field(gt=0, lt=1)]
    max_notional_frac: Annotated[float, Field(gt=0, le=1)]
    allow_shorts: bool
    in_sample_end: date


def load_trend_settings(path: Path) -> TrendV4Settings:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: kök YAML nesnesi bir sözlük olmalı")
    return TrendV4Settings.model_validate(raw)


@dataclass(frozen=True, slots=True)
class Scaled:
    """TF'ye çevrilmiş uzunluklar ve çarpanlar."""

    trend_len: int
    breakout_len: int
    adx_len: int
    sl_mult: float
    ch_mult: float


def scale(s: TrendV4Settings, tf_hours: int) -> Scaled:
    """bar = max(2, round(saat / TF));  k = k_4h × √(4 / TF)."""

    def bars(h: int) -> int:
        return max(2, round(h / tf_hours))

    v = math.sqrt(4 / tf_hours)
    return Scaled(
        bars(s.trend_hours),
        bars(s.breakout_hours),
        bars(s.adx_hours),
        s.sl_mult_4h * v,
        s.ch_mult_4h * v,
    )


# ───────────────────────── Göstergeler (Pine ta.* karşılıkları) ─────────────────────────


def _seeded(x: F64, n: int, alpha: float) -> F64:
    """y_t = α·x_t + (1 − α)·y_{t−1}; ilk değer, ilk n geçerli x'in SMA'sı. Öncesi NaN."""
    out = np.full(x.size, np.nan)
    valid = np.flatnonzero(~np.isnan(x))
    if valid.size == 0:
        return out
    s0 = int(valid[0])
    if x.size - s0 < n or np.isnan(x[s0 : s0 + n]).any():
        return out
    out[s0 + n - 1] = float(np.mean(x[s0 : s0 + n]))
    for i in range(s0 + n, x.size):
        out[i] = alpha * x[i] + (1 - alpha) * out[i - 1]
    return out


def ema(x: F64, n: int) -> F64:
    """α = 2 / (n + 1)."""
    return _seeded(x, n, 2 / (n + 1))


def rma(x: F64, n: int) -> F64:
    """Wilder ortalaması, α = 1 / n."""
    return _seeded(x, n, 1 / n)


def true_range(h: F64, lo: F64, c: F64) -> F64:
    """TR_t = max(h − l, |h − c_{t−1}|, |l − c_{t−1}|); ilk barda h − l."""
    prev = np.concatenate(([np.nan], c[:-1]))
    tr: F64 = np.maximum(h - lo, np.maximum(np.abs(h - prev), np.abs(lo - prev)))
    tr[0] = h[0] - lo[0]
    return tr


def atr(h: F64, lo: F64, c: F64, n: int) -> F64:
    return rma(true_range(h, lo, c), n)


def adx(h: F64, lo: F64, c: F64, n: int) -> F64:
    """Pine ta.dmi(n, n) ADX'i.
    up = Δhigh, down = −Δlow; +DM = up (up > down ve up > 0) yoksa 0; −DM simetrik.
    +DI = 100·RMA(+DM)/RMA(TR); ADX = 100·RMA(|+DI − −DI| / (+DI + −DI)).
    """
    up = np.concatenate(([np.nan], np.diff(h)))
    down = np.concatenate(([np.nan], -np.diff(lo)))
    with np.errstate(invalid="ignore"):
        pdm = np.where(np.isnan(up), np.nan, np.where((up > down) & (up > 0), up, 0.0))
        mdm = np.where(np.isnan(down), np.nan, np.where((down > up) & (down > 0), down, 0.0))
        trur = rma(true_range(h, lo, c), n)
        plus = 100 * rma(pdm, n) / trur
        minus = 100 * rma(mdm, n) / trur
        total = plus + minus
        dx = np.abs(plus - minus) / np.where(total == 0, 1.0, total)
    out: F64 = 100 * rma(dx, n)
    return out


def prev_highest(x: F64, n: int) -> F64:
    """Önceki n barın en büyüğü (bu bar hariç): Pine ta.highest(x, n)[1]."""
    out = np.full(x.size, np.nan)
    for i in range(n, x.size):
        out[i] = float(np.max(x[i - n : i]))
    return out


def prev_lowest(x: F64, n: int) -> F64:
    out = np.full(x.size, np.nan)
    for i in range(n, x.size):
        out[i] = float(np.min(x[i - n : i]))
    return out


# ───────────────────────── Veri hazırlığı ─────────────────────────


def to_float_bars(bars_1h: pl.DataFrame) -> pl.DataFrame:
    """Temiz 1h mumlar (Decimal) → float64 (open_time, open, high, low, close, available_at)."""
    return bars_1h.select(
        pl.col("open_time"),
        *(pl.col(c).cast(pl.Float64) for c in ("open", "high", "low", "close")),
        pl.col("available_at"),
    ).sort("open_time")


def resample(bars: pl.DataFrame, tf_hours: int) -> pl.DataFrame:
    """1h → TF mum. Gruplar UTC gün başından hizalı; eksik saatli grup atılır (yarım mum yok)."""
    if tf_hours == 1:
        return bars
    return (
        bars.group_by_dynamic("open_time", every=f"{tf_hours}h", closed="left", label="left")
        .agg(
            pl.col("open").first(),
            pl.col("high").max(),
            pl.col("low").min(),
            pl.col("close").last(),
            pl.col("available_at").last(),
            pl.len().alias("_n"),
        )
        .filter(pl.col("_n") == tf_hours)
        .drop("_n")
    )


def daily_trend(bars_1h: pl.DataFrame, ema_days: int) -> pl.DataFrame:
    """Gün başına (day): o günün mumlarında kullanılacak HTF değerleri.

    Pine request.security("D", close[1] / ema[1] / ema[2], lookahead_on) ile aynı: gün d içindeki
    her mum d−1 gününün kapanışını ve EMA'sını, d−2 gününün EMA'sını görür (yalnız tamamlanmış gün).
    """
    d = (
        bars_1h.with_columns(pl.col("open_time").dt.date().alias("day"))
        .group_by("day")
        .agg(pl.col("close").sort_by("open_time").last(), pl.len().alias("_n"))
        .filter(pl.col("_n") == 24)
        .sort("day")
    )
    e = ema(d["close"].to_numpy().astype(np.float64), ema_days)
    return pl.DataFrame(
        {
            "day": d["day"] + timedelta(days=1),
            "htf_close": d["close"],
            "htf_ema": e,
            "htf_ema_prev": np.concatenate(([np.nan], e[:-1])),
        }
    )


def signals(bars_1h: pl.DataFrame, s: TrendV4Settings, tf_hours: int) -> pl.DataFrame:
    """TF mumlar + göstergeler + long/short sinyal. Her değer yalnız o mumun kapanışına kadarki
    veriden hesaplanır (gelecek mum eklemek geçmiş satırları değiştirmez)."""
    sc = scale(s, tf_hours)
    tf = resample(bars_1h, tf_hours)
    h, lo, c = (tf[k].to_numpy().astype(np.float64) for k in ("high", "low", "close"))
    tf = tf.with_columns(
        pl.Series("atr", atr(h, lo, c, sc.adx_len)),
        pl.Series("ema_t", ema(c, sc.trend_len)),
        pl.Series("adx", adx(h, lo, c, sc.adx_len)),
        pl.Series("don_hi", prev_highest(h, sc.breakout_len)),
        pl.Series("don_lo", prev_lowest(lo, sc.breakout_len)),
        pl.col("open_time").dt.date().alias("day"),
    ).join(daily_trend(bars_1h, s.htf_ema_days), on="day", how="left")
    # Isınma NaN'ları null'a: karşılaştırma null → False olur (polars'ta NaN en büyük sayılır).
    ind = ["atr", "ema_t", "adx", "don_hi", "don_lo", "htf_close", "htf_ema", "htf_ema_prev"]
    tf = tf.with_columns(pl.col(k).cast(pl.Float64).fill_nan(None) for k in ind)
    up = (pl.col("htf_close") > pl.col("htf_ema")) & (pl.col("htf_ema") > pl.col("htf_ema_prev"))
    dn = (pl.col("htf_close") < pl.col("htf_ema")) & (pl.col("htf_ema") < pl.col("htf_ema_prev"))
    strong = pl.col("adx") > s.adx_min
    long_sig = (
        up & (pl.col("close") > pl.col("ema_t")) & (pl.col("close") > pl.col("don_hi")) & strong
    )
    short_sig = (
        dn & (pl.col("close") < pl.col("ema_t")) & (pl.col("close") < pl.col("don_lo")) & strong
    )
    return (
        tf.with_columns(
            long_sig.fill_null(False).alias("long_sig"),
            (short_sig & pl.lit(s.allow_shorts)).fill_null(False).alias("short_sig"),
        )
        .drop("day")
        .sort("open_time")
    )


# ───────────────────────── Simülasyon ─────────────────────────


@dataclass(frozen=True, slots=True)
class Trade:
    direction: int  # +1 long, −1 short
    entry_time: datetime
    exit_time: datetime
    entry_price: float
    exit_price: float
    qty: float
    pnl: float  # fiyat farkı − komisyonlar + funding (USDT)
    funding: float
    reason: str  # stop | reverse
    symbol: str = ""


@dataclass(frozen=True, slots=True)
class SimResult:
    times: list[datetime]  # mum available_at
    equity: F64  # piyasa değerli equity, mum kapanışında
    trades: list[Trade]
    open_position: int  # sonda açık pozisyon yönü (0 = yok)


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


def simulate(  # noqa: PLR0912, PLR0915 — olay döngüsü tek yerde okunur kalsın
    sig: pl.DataFrame,
    funding: pl.DataFrame,
    s: TrendV4Settings,
    tf_hours: int,
    *,
    fee_rate: float,
    adverse: float,
    initial_equity: float,
) -> SimResult:
    """Her mumda sıra: stop kontrolü (mum içi) → funding → trailing güncelle → karar (kapanış).

    fee_rate: taker oranı × stres;  adverse: (yarım spread + kayma) bps / 10⁴ × stres.
    funding: funding_time, funding_rate; nakit akışı mark_price ile (yoksa önceki kapanışla).
    """
    if initial_equity <= 0 or fee_rate < 0 or adverse < 0:
        raise ValueError("initial_equity > 0, fee_rate >= 0, adverse >= 0 olmalı")
    sc = scale(s, tf_hours)
    o, h, lo, c, a = (
        sig[k].to_numpy().astype(np.float64) for k in ("open", "high", "low", "close", "atr")
    )
    ls = sig["long_sig"].to_numpy().astype(np.bool_)
    ss = sig["short_sig"].to_numpy().astype(np.bool_)
    times: list[datetime] = sig["available_at"].to_list()

    f = funding.sort("funding_time")
    ft: list[datetime] = f["funding_time"].to_list()
    fr = f["funding_rate"].cast(pl.Float64).to_numpy()
    fm = (
        f["mark_price"].cast(pl.Float64).to_numpy()
        if "mark_price" in f.columns
        else np.full(f.height, np.nan)
    )

    cash = initial_equity
    pos: _Pos | None = None
    trades: list[Trade] = []
    eq = np.empty(c.size)
    fi = 0
    while fi < len(ft) and times and ft[fi] <= times[0] - timedelta(hours=tf_hours):
        fi += 1

    def close_pos(p: _Pos, raw: float, t: datetime, reason: str) -> float:
        fill = raw * (1 - adverse) if p.direction == 1 else raw * (1 + adverse)
        fee = p.qty * fill * fee_rate
        gross = p.direction * p.qty * (fill - p.entry_price)
        trades.append(
            Trade(
                p.direction,
                p.entry_time,
                t,
                p.entry_price,
                fill,
                p.qty,
                gross - p.entry_fee - fee + p.funding,
                p.funding,
                reason,
            )
        )
        return gross - fee

    for i in range(c.size):
        stopped = False
        if pos is not None:
            hit = lo[i] <= pos.stop if pos.direction == 1 else h[i] >= pos.stop
            if hit:
                gap = o[i] <= pos.stop if pos.direction == 1 else o[i] >= pos.stop
                cash += close_pos(pos, o[i] if gap else pos.stop, times[i], "stop")
                stopped = True
        # Funding: bu mum kapanışına kadarki olaylar; mum başında açık, stop olmamış pozisyona.
        while fi < len(ft) and ft[fi] < times[i]:
            if pos is not None and not stopped and ft[fi] > pos.entry_time:
                mark = fm[fi] if np.isfinite(fm[fi]) else c[i - 1]
                flow = -pos.direction * pos.qty * mark * fr[fi]
                cash += flow
                pos.funding += flow
            fi += 1
        if stopped:
            pos = None
        if pos is not None and np.isfinite(a[i]):
            if pos.direction == 1:
                pos.extreme = max(pos.extreme, h[i])
                pos.stop = max(pos.stop, pos.extreme - a[i] * sc.ch_mult)
            else:
                pos.extreme = min(pos.extreme, lo[i])
                pos.stop = min(pos.stop, pos.extreme + a[i] * sc.ch_mult)

        want = 1 if ls[i] else -1 if ss[i] else 0
        if want != 0 and (pos is None or pos.direction != want) and np.isfinite(a[i]) and a[i] > 0:
            if pos is not None:
                cash += close_pos(pos, c[i], times[i], "reverse")
                pos = None
            e_now = cash
            dist = a[i] * sc.sl_mult
            qty = min(e_now * s.risk_per_trade / dist, e_now * s.max_notional_frac / c[i])
            if qty > 0:
                fill = c[i] * (1 + adverse) if want == 1 else c[i] * (1 - adverse)
                fee = qty * fill * fee_rate
                cash -= fee
                pos = _Pos(
                    want, qty, fill, times[i], fee, c[i] - want * dist, h[i] if want == 1 else lo[i]
                )

        unreal = 0.0 if pos is None else pos.direction * pos.qty * (c[i] - pos.entry_price)
        eq[i] = cash + unreal
    return SimResult(times, eq, trades, 0 if pos is None else pos.direction)


# ───────────────────────── Raporlama yardımcıları ─────────────────────────


def daily_points(times: list[datetime], equity: F64) -> pl.DataFrame:
    """Her UTC günün son mum kapanışındaki equity (gün = available_at − 1 ms'nin tarihi)."""
    return (
        pl.DataFrame({"t": times, "equity": equity})
        .with_columns((pl.col("t") - timedelta(milliseconds=1)).dt.date().alias("day"))
        .group_by("day")
        .agg(pl.col("equity").sort_by("t").last())
        .sort("day")
    )


def utc_day(d: date) -> datetime:
    return datetime(d.year, d.month, d.day, tzinfo=UTC)


__all__ = [
    "SimResult",
    "Trade",
    "TrendV4Settings",
    "adx",
    "atr",
    "daily_points",
    "daily_trend",
    "ema",
    "load_trend_settings",
    "prev_highest",
    "prev_lowest",
    "resample",
    "rma",
    "scale",
    "signals",
    "simulate",
    "to_float_bars",
    "utc_day",
]
