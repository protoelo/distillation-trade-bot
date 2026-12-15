"""Olay sıralı backtest: decide() + 1m dolum simülasyonu + muhasebe + funding.

- Karar anları: her sembolün hazırlanmış sinyal tablosu (decision_time artan).
- Sembol başına en çok bir açık pozisyon; açıkken yeni sinyal yok sayılır.
- Çıkış (stop / TP / zaman aşımı) giriş anında 1m yoldan hesaplanır; yol sonraki kararlara bağlı
  değildir. Çıkışlar, funding ve kararlar zaman sırasıyla işlenir (aynı anda: çıkış → funding →
  karar).
- Equity: nakit + açık pozisyonların son KAPANMIŞ 1m kapanışıyla değeri.
- Gün/hafta sınırları UTC; kayıp limitleri ve drawdown Risk Governor'a bu değerlerle gider.
Para hesapları Decimal; arama için 1m zaman damgaları numpy ms dizisinde tutulur.
"""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl

from dtb.config.settings import RiskLimits
from dtb.contracts.enums import Direction
from dtb.contracts.models import Fill
from dtb.costs.model import CostModel
from dtb.engine.decision import DecisionSettings, MarketInputs, decide
from dtb.engine.execution import MARKET, ExecutionSettings
from dtb.engine.fill_sim import (
    ExitEvent,
    SimFill,
    simulate_exit,
    simulate_limit_entry,
    simulate_market_entry,
)
from dtb.engine.instruments import InstrumentSpec
from dtb.engine.ledger import Ledger
from dtb.models.meta.decision import Payoff
from dtb.risk.governor import AccountState, Exposure

SIGNAL_COLUMNS = (
    "decision_time",
    "score_long",
    "score_short",
    "sigma_1h",
    "stop_frac",
    "tp_frac",
    "reference_price",
)


@dataclass(frozen=True)
class SymbolData:
    symbol: str
    signals: pl.DataFrame  # SIGNAL_COLUMNS (+ ops. p_meta_long/p_meta_short)
    bars_1m: pl.DataFrame  # open_time, open, high, low, close
    funding: pl.DataFrame  # funding_time, funding_rate
    spec: InstrumentSpec
    payoff_long: Payoff | None = None
    payoff_short: Payoff | None = None
    n_calibration: int = 0


@dataclass(frozen=True)
class TradeRecord:
    symbol: str
    direction: Direction
    decision_time: datetime
    entry: SimFill
    exit: ExitEvent
    pnl: Decimal  # gerçekleşen PnL − komisyonlar (funding hariç)
    funding: Decimal


@dataclass
class _Open:
    direction: Direction
    decision_time: datetime
    entry: SimFill
    exit: ExitEvent
    stressed_risk: Decimal
    funding: Decimal = Decimal(0)


@dataclass
class BacktestResult:
    trades: list[TradeRecord]
    daily_equity: pl.DataFrame  # date, equity
    skipped: dict[str, int] = field(default_factory=dict)
    ambiguous_exits: int = 0


class _Closes:
    """Son kapanmış 1m kapanış fiyatı araması."""

    def __init__(self, bars: pl.DataFrame) -> None:
        self.open_ms: npt.NDArray[np.int64] = (
            bars["open_time"].dt.epoch("ms").to_numpy().astype(np.int64)
        )
        self.close: list[Decimal] = bars["close"].to_list()

    def at(self, t: datetime) -> Decimal | None:
        # close_time = open + 60 s − 1 ms < t  ⇔  open <= t − 60 s
        t_ms = int(t.timestamp() * 1000)
        j = int(np.searchsorted(self.open_ms, t_ms - 60_000, side="right")) - 1
        return self.close[j] if j >= 0 else None


def _week_start(t: datetime) -> datetime:
    d = t.replace(hour=0, minute=0, second=0, microsecond=0)
    return d - timedelta(days=d.weekday())


def run_backtest(  # noqa: PLR0912, PLR0915 — olay döngüsü tek yerde okunur kalsın
    data: list[SymbolData],
    *,
    initial_equity: Decimal,
    settings: DecisionSettings,
    limits: RiskLimits,
    cost: CostModel,
    use_meta: bool,
    max_hold: timedelta,
    execution: ExecutionSettings = MARKET,
) -> BacktestResult:
    ledger = Ledger()
    by_sym = {d.symbol: d for d in data}
    closes = {d.symbol: _Closes(d.bars_1m) for d in data}
    seq = itertools.count()
    # (zaman, öncelik, sıra, tür, yük): öncelik 0 çıkış, 1 funding, 2 karar
    events: list[tuple[datetime, int, int, str, Any]] = []
    for d in data:
        for row in d.signals.iter_rows(named=True):
            events.append((row["decision_time"], 2, next(seq), "decision", (d.symbol, row)))
        for ft, rate in d.funding.select("funding_time", "funding_rate").iter_rows():
            events.append((ft, 1, next(seq), "funding", (d.symbol, rate)))
    heapq.heapify(events)
    if not events:
        return BacktestResult([], pl.DataFrame({"date": [], "equity": []}))
    start = events[0][0]
    ledger.deposit(start, initial_equity)
    open_pos: dict[str, _Open] = {}
    trades: list[TradeRecord] = []
    skipped: dict[str, int] = {}
    ambiguous = 0
    peak = initial_equity
    day_key = start.date()
    day_start_eq = initial_equity
    week_key = _week_start(start)
    week_start_eq = initial_equity
    daily: dict[Any, Decimal] = {}
    tid = itertools.count(1)

    def equity_at(t: datetime) -> Decimal:
        marks: dict[str, Decimal] = {}
        for s, p in open_pos.items():
            c = closes[s].at(t)
            marks[s] = c if c is not None else p.entry.price
        return ledger.equity(marks)

    def book(sym: str, f: SimFill) -> None:
        n = next(tid)
        ledger.apply_fill(
            Fill(
                client_order_id=f"bt-{n}",
                trade_id=str(n),
                symbol=sym,
                side=f.side,
                ts=f.time,
                price=f.price,
                qty=f.qty,
                commission=f.commission,
                commission_asset="USDT",
                is_maker=f.is_maker,
            )
        )

    while events:
        t, _, _, kind, payload = heapq.heappop(events)
        if kind == "exit":
            sym = payload
            pos = open_pos.pop(sym)
            before = ledger.cash
            book(sym, pos.exit.fill)
            pnl = ledger.cash - before - pos.entry.commission
            trades.append(
                TradeRecord(
                    sym, pos.direction, pos.decision_time, pos.entry, pos.exit, pnl, pos.funding
                )
            )
            ambiguous += int(pos.exit.ambiguous)
            continue
        if kind == "funding":
            sym, rate = payload
            # Pozisyon yalnız giriş dolumu funding anından önceyse funding öder/alır
            # (karar ile gecikmeli giriş arasındaki funding sayılmaz; etiketlemeyle aynı kural).
            if sym in open_pos and open_pos[sym].entry.time < t:
                mark = closes[sym].at(t)
                if mark is None:
                    raise ValueError(f"{sym} funding anında fiyat yok: {t}")
                amt = ledger.apply_funding(t, sym, mark, rate, f"funding-{sym}-{t.isoformat()}")
                open_pos[sym].funding += amt
            continue
        # karar
        sym, row = payload
        eq = equity_at(t)
        peak = max(peak, eq)
        if t.date() != day_key:
            daily[day_key] = eq
            day_key, day_start_eq = t.date(), eq
        if _week_start(t) != week_key:
            week_key, week_start_eq = _week_start(t), eq
        if sym in open_pos:
            skipped["position_open"] = skipped.get("position_open", 0) + 1
            continue
        d = by_sym[sym]
        exposures = tuple(
            Exposure(s, p.direction, p.entry.notional, p.stressed_risk) for s, p in open_pos.items()
        )
        account = AccountState(
            equity=eq,
            peak_equity=peak,
            day_start_equity=day_start_eq,
            week_start_equity=week_start_eq,
            exposures=exposures,
        )
        m = MarketInputs(
            symbol=sym,
            score_long=row["score_long"],
            score_short=row["score_short"],
            p_meta_long=row.get("p_meta_long"),
            p_meta_short=row.get("p_meta_short"),
            n_calibration=d.n_calibration,
            payoff_long=d.payoff_long,
            payoff_short=d.payoff_short,
            sigma_1h=row["sigma_1h"],
            stop_frac=row["stop_frac"],
            reference_price=row["reference_price"],
        )
        res = decide(
            m, account, settings=settings, limits=limits, cost=cost, spec=d.spec, use_meta=use_meta
        )
        if res.intent is None:
            key = res.no_trade.value if res.no_trade else "unknown"
            skipped[key] = skipped.get(key, 0) + 1
            continue
        intent = res.intent
        long = intent.direction is Direction.LONG
        if execution.limit_entry:
            entry = simulate_limit_entry(
                d.bars_1m,
                t,
                intent.direction,
                intent.qty,
                limit_price=execution.limit_price(row["reference_price"], buy=long),
                window=timedelta(minutes=execution.limit_window_minutes),
                spec=d.spec,
                cost=cost,
            )
        else:
            entry = simulate_market_entry(
                d.bars_1m, t, intent.direction, intent.qty, spec=d.spec, cost=cost
            )
        if not isinstance(entry, SimFill):
            skipped[f"entry_{entry.reason.value}"] = (
                skipped.get(f"entry_{entry.reason.value}", 0) + 1
            )
            continue
        sf, tf = Decimal(repr(row["stop_frac"])), Decimal(repr(row["tp_frac"]))
        stop = entry.reference_price * (1 - sf if long else 1 + sf)
        tp = entry.reference_price * (1 + tf if long else 1 - tf)
        ex = simulate_exit(
            d.bars_1m,
            entry,
            intent.direction,
            stop_price=stop,
            take_profit=tp,
            deadline=entry.time + max_hold,
            spec=d.spec,
            cost=cost,
            maker_take_profit=execution.maker_take_profit,
        )
        book(sym, entry)
        open_pos[sym] = _Open(intent.direction, t, entry, ex, intent.stressed_risk)
        heapq.heappush(events, (ex.fill.time, 0, next(seq), "exit", sym))
    daily[day_key] = equity_at(t)
    eq_df = pl.DataFrame(
        {"date": list(daily.keys()), "equity": [float(v) for v in daily.values()]}
    ).sort("date")
    return BacktestResult(trades, eq_df, skipped, ambiguous)
