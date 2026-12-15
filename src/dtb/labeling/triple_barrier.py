"""Triple-barrier etiketleme: long ve short adayları ayrı, net maliyetli (plan Bölüm 03).

Her karar anı t (kapanmış 1h mumun available_at'i) için:
- σ_t: t'de bilinen 1h log-getirilerinin EWMA std'si (yalnız available_at <= t).
- Giriş: t + gecikme sonrasında açılan ilk 1m mumun açılışı (fill_sim ile aynı kural).
- Bariyer mesafesi (kesir): s = stop_mult × σ_t × √H, tp = take_profit_mult × σ_t × √H.
  long: stop = giriş × (1 − s), TP = giriş × (1 + tp); short simetrik.
- Çıkış: ilk tetiklenen; aynı 1m mumda ikisi → stop + ambiguous; gap'te açılıştan;
  H saat dolunca deadline'dan sonraki ilk açılıştan (zaman aşımı gerçek getiriyle etiketlenir).
- Net getiri (giriş notional'ına oran):
    r_net = yön × (P_çıkış − P_giriş)/P_giriş − komisyon_giriş − komisyon_çıkış + funding
  P_giriş, P_çıkış spread+kayma×stres uygulanmış fiyatlardır.
  funding = −yön × Σ oran_k × (P_k / P_giriş), k: giriş < funding_time < çıkış,
  P_k: funding anındaki son kapanmış 1m kapanış fiyatı.
- meta_label = 1 eğer r_net > 0; r_net == 0 ayrıca `is_zero` ile işaretlenir.

Tarama hızı için 1m fiyatlar `price_int_scale` ile tam sayıya çevrilir; ölçekte kesirli değer
kalırsa hata verilir (sessiz yuvarlama yok). Para hesabı Decimal ile yapılır.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import numpy.typing as npt
import polars as pl
import yaml
from pydantic import BaseModel, ConfigDict, Field

from dtb.contracts.enums import Direction, Side
from dtb.costs.model import CostModel
from dtb.engine.execution import MARKET, ExecutionSettings
from dtb.engine.instruments import InstrumentSpec

I64 = npt.NDArray[np.int64]


class LabelSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    vol_ewm_span_hours: Annotated[int, Field(ge=2)]
    vol_min_periods: Annotated[int, Field(ge=2)]
    stop_mult: Annotated[float, Field(gt=0)]
    take_profit_mult: Annotated[float, Field(gt=0)]
    max_hold_hours: Annotated[int, Field(ge=1)]
    price_int_scale: Annotated[int, Field(ge=1)]


def load_label_settings(path: Path) -> LabelSettings:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: kök YAML nesnesi bir sözlük olmalı")
    return LabelSettings.model_validate(raw)


def hourly_volatility(bars_1h: pl.DataFrame, s: LabelSettings) -> pl.DataFrame:
    """(available_at, sigma): her kapanmış 1h mumda o ana kadarki EWMA std (yalnız geçmiş)."""
    return (
        bars_1h.sort("open_time")
        .select(
            "available_at",
            pl.col("close").cast(pl.Float64).log().diff().alias("r"),
        )
        .with_columns(
            pl.col("r")
            .ewm_std(span=s.vol_ewm_span_hours, min_samples=s.vol_min_periods, adjust=False)
            .alias("sigma")
        )
        .select("available_at", "sigma")
    )


def _to_int_prices(col: pl.Series, scale: int) -> I64:
    scaled = col * scale
    ints = scaled.cast(pl.Int64)
    if (ints.cast(scaled.dtype) != scaled).any():
        raise ValueError(f"{col.name}: fiyat ölçek {scale} ile tam sayıya çevrilemiyor")
    return ints.to_numpy().astype(np.int64)


@dataclass(frozen=True)
class MinuteArrays:
    open_ms: I64
    open: I64
    high: I64
    low: I64
    close: I64
    scale: int

    @staticmethod
    def from_frame(bars_1m: pl.DataFrame, scale: int) -> MinuteArrays:
        b = bars_1m.sort("open_time")
        return MinuteArrays(
            open_ms=b["open_time"].dt.epoch("ms").to_numpy().astype(np.int64),
            open=_to_int_prices(b["open"], scale),
            high=_to_int_prices(b["high"], scale),
            low=_to_int_prices(b["low"], scale),
            close=_to_int_prices(b["close"], scale),
            scale=scale,
        )

    def price(self, v: int) -> Decimal:
        return Decimal(int(v)) / Decimal(self.scale)


@dataclass(frozen=True)
class BarrierOutcome:
    exit_index: int
    reason: str  # stop | take_profit | timeout | end_of_data
    exit_ref: int  # ölçekli tam sayı fiyat
    ambiguous: bool


def scan_barriers(
    m: MinuteArrays,
    entry_idx: int,
    *,
    long: bool,
    stop: int,
    tp: int,
    deadline_ms: int,
    tp_strict: bool = False,
    entry_intrabar: bool = False,
) -> BarrierOutcome:
    """entry_idx'ten itibaren ilk bariyer. Stop ve TP tam sayı ölçekli fiyatlardır.
    tp_strict: maker TP için seviyenin kesin geçilmesi gerekir (kuyruk ihtiyatı)."""
    end = int(np.searchsorted(m.open_ms, deadline_ms, side="left"))
    lo, hi = m.low[entry_idx:end], m.high[entry_idx:end]
    stop_hits = lo <= stop if long else hi >= stop
    # tp_strict: lehte kesin geçiş (eşitlik dolum sayılmaz) → eşiği bir birim ileri kaydır.
    tp_eff = (tp + 1 if long else tp - 1) if tp_strict else tp
    tp_hits = hi >= tp_eff if long else lo <= tp_eff
    tp_in_entry_bar = False
    if entry_intrabar and tp_hits.size:
        # Mum içi (limit) dolum: dolum mumunda TP kâr sayılmaz (sıra bilinmez); stop sayılır.
        tp_in_entry_bar = bool(tp_hits[0])
        tp_hits = tp_hits.copy()
        tp_hits[0] = False
    i_stop = int(np.argmax(stop_hits)) if stop_hits.any() else -1
    i_tp = int(np.argmax(tp_hits)) if tp_hits.any() else -1
    if i_stop >= 0 and (i_tp < 0 or i_stop <= i_tp):
        k = entry_idx + i_stop
        o = int(m.open[k])
        if entry_intrabar and i_stop == 0:
            return BarrierOutcome(k, "stop", stop, ambiguous=tp_in_entry_bar)
        gapped = o <= stop if long else o >= stop
        return BarrierOutcome(k, "stop", o if gapped else stop, ambiguous=i_stop == i_tp)
    if i_tp >= 0:
        k = entry_idx + i_tp
        return BarrierOutcome(k, "take_profit", tp, ambiguous=False)
    if end < len(m.open_ms):
        return BarrierOutcome(end, "timeout", int(m.open[end]), ambiguous=False)
    last = len(m.open_ms) - 1
    return BarrierOutcome(last, "end_of_data", int(m.close[last]), ambiguous=False)


@dataclass(frozen=True)
class FundingArrays:
    time_ms: I64
    rates: list[Decimal]

    @staticmethod
    def from_frame(funding: pl.DataFrame) -> FundingArrays:
        f = funding.sort("funding_time")
        return FundingArrays(
            f["funding_time"].dt.epoch("ms").to_numpy().astype(np.int64),
            f["funding_rate"].to_list(),
        )


def _funding_return(
    funding: FundingArrays,
    m: MinuteArrays,
    *,
    entry_ms: int,
    exit_ms: int,
    direction: int,
    entry_price: Decimal,
) -> Decimal:
    f_ms, rates = funding.time_ms, funding.rates
    lo = int(np.searchsorted(f_ms, entry_ms, side="right"))
    # Kural (backtest ile ortak): giriş < funding_time < çıkış. Çıkışla eşzamanlı funding sayılmaz.
    hi = int(np.searchsorted(f_ms, exit_ms, side="left"))
    total = Decimal(0)
    for k in range(lo, hi):
        # Funding anındaki son KAPANMIŞ 1m mum: close_time < funding_time → open_time <= f − 60s
        j = int(np.searchsorted(m.open_ms, int(f_ms[k]) - 60_000, side="right")) - 1
        if j < 0:
            raise ValueError("funding anı için 1m fiyat yok")
        total += Decimal(rates[k]) * m.price(int(m.close[j])) / entry_price
    return -direction * total


@dataclass(frozen=True)
class _Entry:
    idx: int  # dolum mumu (çıkış taraması buradan başlar)
    ref: int  # bariyerlerin dayandığı ölçekli fiyat
    price: Decimal  # gerçekleşen giriş fiyatı
    maker: bool


def _px(price: Decimal, side: Side, spec: InstrumentSpec | None) -> Decimal:
    """Backtest ile aynı: gerçekleşen fiyat tick'e aleyhe yuvarlanır (spec verildiyse)."""
    return spec.round_price_adverse(price, side) if spec is not None else price


def _limit_level(
    m: MinuteArrays, t_ms: int, *, long: bool, ex: ExecutionSettings, spec: InstrumentSpec | None
) -> int | None:
    """Karar anındaki son kapanmış 1m kapanışından ölçekli limit (dolumu zorlaştıran yönde:
    alış aşağı, satış yukarı; spec verildiyse tick ızgarasına, backtest ile aynı)."""
    j = int(np.searchsorted(m.open_ms, t_ms - 60_000, side="right")) - 1
    if j < 0:
        return None
    lvl = ex.limit_price(Decimal(int(m.close[j])), buy=long)
    step = Decimal(1) if spec is None else spec.tick_size * m.scale
    q = lvl / step
    return int((math.floor(q) if long else math.ceil(q)) * step)


def _entry(
    m: MinuteArrays,
    first: int,
    t_ms: int,
    *,
    long: bool,
    cost: CostModel,
    ex: ExecutionSettings,
    spec: InstrumentSpec | None,
) -> _Entry | int | None:
    """Giriş; limit pencerede dolmazsa limit seviyesi (int) döner, mum yoksa None."""
    if not ex.limit_entry:
        ref = int(m.open[first])
        side = Side.BUY if long else Side.SELL
        return _Entry(first, ref, _px(cost.execution_price(m.price(ref), side), side, spec), False)
    lvl = _limit_level(m, t_ms, long=long, ex=ex, spec=spec)
    if lvl is None:
        return None
    start_ms = t_ms + cost.latency_ms
    end = int(np.searchsorted(m.open_ms, start_ms + ex.limit_window_minutes * 60_000, side="left"))
    hits = m.low[first:end] < lvl if long else m.high[first:end] > lvl
    if not hits.any():
        return lvl
    return _Entry(first + int(np.argmax(hits)), lvl, m.price(lvl), maker=True)


def _no_fill_row(t: Any, sym: Any, direction: Direction, common: dict[str, Any]) -> dict[str, Any]:
    z = Decimal(0)
    return {
        "symbol": sym,
        "decision_time": t,
        "direction": direction.value,
        **common,
        "exit_reason": "no_fill",
        "ambiguous": False,
        "gross_ret": z,
        "fee_ret": z,
        "funding_ret": z,
        "net_ret": z,
        "meta_label": 0,
        "is_zero": True,
    }


def label_events(
    bars_1h: pl.DataFrame,
    bars_1m: pl.DataFrame,
    funding: pl.DataFrame,
    s: LabelSettings,
    cost: CostModel,
    *,
    keep_incomplete: bool = False,
    execution: ExecutionSettings = MARKET,
    spec: InstrumentSpec | None = None,
) -> pl.DataFrame:
    """Her karar anı × {long, short} için bir satır. σ henüz yoksa olay üretilmez.

    Ufku veri sonunu aşan (end_of_data) olaylar sonucu kesinleşmediği için varsayılan olarak
    çıkarılır (plan: eğitim sınırını aşan hedefler çıkarılır). Limit girişte pencerede dolmayan
    aday `no_fill` olarak net 0 ve meta 0 ile tutulur (işlem olmadı).
    """
    m = MinuteArrays.from_frame(bars_1m, s.price_int_scale)
    vol = hourly_volatility(bars_1h, s).drop_nulls("sigma")
    fa = FundingArrays.from_frame(funding)
    hold_ms = s.max_hold_hours * 3_600_000
    root_h = math.sqrt(s.max_hold_hours)
    win_ms = execution.limit_window_minutes * 60_000
    rows: list[dict[str, Any]] = []
    sym = bars_1h["symbol"][0] if bars_1h.height else None
    for t, sigma in vol.iter_rows():
        t_ms = int(t.timestamp() * 1000)
        first = int(np.searchsorted(m.open_ms, t_ms + cost.latency_ms, side="left"))
        if first >= len(m.open_ms) or sigma <= 0:
            continue
        stop_frac = s.stop_mult * sigma * root_h
        tp_frac = s.take_profit_mult * sigma * root_h
        for direction in (Direction.LONG, Direction.SHORT):
            long = direction is Direction.LONG
            sign = 1 if long else -1
            ent = _entry(m, first, t_ms, long=long, cost=cost, ex=execution, spec=spec)
            if ent is None:
                continue
            common = {"sigma": sigma, "stop_frac": stop_frac, "tp_frac": tp_frac}
            if isinstance(ent, int):
                end_ms = t_ms + cost.latency_ms + win_ms
                if end_ms > int(m.open_ms[-1]) and not keep_incomplete:
                    continue
                px = m.price(ent)
                row = _no_fill_row(t, sym, direction, common)
                row |= {"entry_time_ms": end_ms, "exit_time_ms": end_ms}
                rows.append(row | {"entry_price": px, "exit_price": px})
                continue
            entry_ms = int(m.open_ms[ent.idx])
            # Bariyerler ölçekli tam sayıya aleyhe yuvarlanır (stop daha erken tetiklenir).
            stop = (
                math.ceil(ent.ref * (1 - stop_frac))
                if long
                else math.floor(ent.ref * (1 + stop_frac))
            )
            tp = math.ceil(ent.ref * (1 + tp_frac)) if long else math.floor(ent.ref * (1 - tp_frac))
            out = scan_barriers(
                m,
                ent.idx,
                long=long,
                stop=stop,
                tp=tp,
                deadline_ms=entry_ms + hold_ms,
                tp_strict=execution.maker_take_profit,
                entry_intrabar=ent.maker,
            )
            if out.reason == "end_of_data" and not keep_incomplete:
                continue
            p_in = ent.price
            maker_exit = execution.maker_take_profit and out.reason == "take_profit"
            x_side = Side.SELL if long else Side.BUY
            p_out = _px(
                m.price(out.exit_ref)
                if maker_exit
                else cost.execution_price(m.price(out.exit_ref), x_side),
                x_side,
                spec,
            )
            gross = sign * (p_out - p_in) / p_in
            fees = cost.fee_rate(is_maker=ent.maker) + cost.fee_rate(is_maker=maker_exit) * (
                p_out / p_in
            )
            exit_ms = int(m.open_ms[out.exit_index])
            fund = _funding_return(
                fa, m, entry_ms=entry_ms, exit_ms=exit_ms, direction=sign, entry_price=p_in
            )
            net = gross - fees + fund
            rows.append(
                {
                    "symbol": sym,
                    "decision_time": t,
                    "direction": direction.value,
                    **common,
                    "entry_time_ms": entry_ms,
                    "exit_time_ms": exit_ms,
                    "exit_reason": out.reason,
                    "ambiguous": out.ambiguous,
                    "entry_price": p_in,
                    "exit_price": p_out,
                    "gross_ret": gross,
                    "fee_ret": fees,
                    "funding_ret": fund,
                    "net_ret": net,
                    "meta_label": int(net > 0),
                    "is_zero": net == 0,
                }
            )
    dec = pl.Decimal(38, 18)
    df = pl.DataFrame(
        rows,
        schema={
            "symbol": pl.String,
            "decision_time": pl.Datetime("ms", "UTC"),
            "direction": pl.String,
            "sigma": pl.Float64,
            "stop_frac": pl.Float64,
            "tp_frac": pl.Float64,
            "entry_time_ms": pl.Int64,
            "exit_time_ms": pl.Int64,
            "exit_reason": pl.String,
            "ambiguous": pl.Boolean,
            "entry_price": dec,
            "exit_price": dec,
            "gross_ret": dec,
            "fee_ret": dec,
            "funding_ret": dec,
            "net_ret": dec,
            "meta_label": pl.Int8,
            "is_zero": pl.Boolean,
        },
    )
    to_dt = pl.Datetime("ms")
    return df.with_columns(
        pl.col("entry_time_ms").cast(to_dt).dt.replace_time_zone("UTC").alias("entry_time"),
        pl.col("exit_time_ms").cast(to_dt).dt.replace_time_zone("UTC").alias("label_end_time"),
    ).drop("entry_time_ms", "exit_time_ms")


__all__ = [
    "BarrierOutcome",
    "FundingArrays",
    "LabelSettings",
    "MinuteArrays",
    "hourly_volatility",
    "label_events",
    "load_label_settings",
    "scan_barriers",
]
