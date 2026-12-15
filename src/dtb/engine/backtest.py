"""Olay sıralı backtest: decide() + 1m dolum simülasyonu + muhasebe + funding.

- Karar anları: her sembolün hazırlanmış sinyal tablosu (decision_time artan).
- Sembol başına en çok bir açık pozisyon; açıkken yeni sinyal yok sayılır.
- Karar anında yalnız bekleyen emir oluşur ve riski bütçeden ayrılır (bilinen notional ve stres
  riskiyle). Dolum ya da ret kendi anında işlenir; komisyon ve pozisyon dolumda deftere yazılır.
  Böylece bir sembolün gelecekteki dolumu başka sembolün o andaki kararını etkilemez.
- Çıkış (stop / TP / zaman aşımı) dolum anında 1m yoldan hesaplanır; yol sonraki kararlara bağlı
  değildir. Aynı anda sıra: çıkış → giriş sonucu → funding → karar; kararlar sembol sırasıyla.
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
    # Tek hesap (bloklar boyunca) koşusu için blok parametreleri; karar anında başlangıcı <= t
    # olan son blok kullanılır. Boşsa yukarıdaki sabitler ve run_backtest argümanları.
    blocks: tuple[BlockParams, ...] = ()

    def block_at(self, t: datetime) -> BlockParams | None:
        chosen = None
        for b in self.blocks:
            if b.start <= t:
                chosen = b
        return chosen


@dataclass(frozen=True)
class BlockParams:
    """Bir test bloğunun kendi modelinden gelen karar girdileri (tek hesap koşusu)."""

    start: datetime
    payoff_long: Payoff | None
    payoff_short: Payoff | None
    n_calibration: int
    execution: ExecutionSettings | None = None  # None → run_backtest argümanı
    max_hold: timedelta | None = None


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


@dataclass
class _Pending:
    """Karar anında oluşturulmuş, henüz sonucu işlenmemiş giriş emri."""

    direction: Direction
    decision_time: datetime
    intent_notional: Decimal  # karar anındaki referans fiyatla
    stressed_risk: Decimal


class _Book:
    """Ledger + açık pozisyonlar + bekleyen emirler; yalnız işlenmiş olayların bilgisini taşır."""

    def __init__(self, closes: dict[str, _Closes]) -> None:
        self.ledger = Ledger()
        self.closes = closes
        self.open: dict[str, _Open] = {}
        self.pending: dict[str, _Pending] = {}
        self._tid = itertools.count(1)

    def busy(self, sym: str) -> bool:
        return sym in self.open or sym in self.pending

    def equity_at(self, t: datetime) -> Decimal:
        marks: dict[str, Decimal] = {}
        for s, p in self.open.items():
            c = self.closes[s].at(t)
            marks[s] = c if c is not None else p.entry.price
        return self.ledger.equity(marks)

    def exposures(self) -> tuple[Exposure, ...]:
        # Bekleyen emirler karar anında bilinen notional ve stres riskiyle bütçeden düşülür.
        return tuple(
            [
                Exposure(s, p.direction, p.entry.notional, p.stressed_risk)
                for s, p in self.open.items()
            ]
            + [
                Exposure(s, p.direction, p.intent_notional, p.stressed_risk)
                for s, p in self.pending.items()
            ]
        )

    def book(self, sym: str, f: SimFill) -> None:
        n = next(self._tid)
        self.ledger.apply_fill(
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


def _bump(counter: dict[str, int], key: str) -> None:
    counter[key] = counter.get(key, 0) + 1


def _skip_key(res: Any) -> str:
    key = res.no_trade.value if res.no_trade else "unknown"
    if res.risk_reasons:
        key += ":" + "+".join(sorted(r.value for r in res.risk_reasons))
    return key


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
    by_sym = {d.symbol: d for d in data}
    bk = _Book({d.symbol: _Closes(d.bars_1m) for d in data})
    seq = itertools.count()
    # (zaman, öncelik, sıra, tür, yük). Aynı anda: çıkış → giriş sonucu → funding → karar.
    # Aynı andaki kararlar `data` sırasıyla (sembol sırası) deterministik işlenir.
    events: list[tuple[datetime, int, int, str, Any]] = []
    for d in data:
        for row in d.signals.iter_rows(named=True):
            events.append((row["decision_time"], 3, next(seq), "decision", (d.symbol, row)))
        for ft, rate in d.funding.select("funding_time", "funding_rate").iter_rows():
            events.append((ft, 2, next(seq), "funding", (d.symbol, rate)))
    heapq.heapify(events)
    if not events:
        return BacktestResult([], pl.DataFrame({"date": [], "equity": []}))
    start = events[0][0]
    bk.ledger.deposit(start, initial_equity)
    trades: list[TradeRecord] = []
    skipped: dict[str, int] = {}
    ambiguous = 0
    peak = initial_equity
    day_key = start.date()
    day_start_eq = initial_equity
    week_key = _week_start(start)
    week_start_eq = initial_equity
    daily: dict[Any, Decimal] = {}
    t = start

    while events:
        t, _, _, kind, payload = heapq.heappop(events)
        # Gün/hafta sınırı her olay türünde işlenir (yalnız kararda değil): günlük özsermaye
        # doğru takvim gününe yazılır, işlemsiz günler de kaydedilir.
        if t.date() != day_key or _week_start(t) != week_key:
            now_eq = bk.equity_at(t)
            peak = max(peak, now_eq)
            if t.date() != day_key:
                daily[day_key] = now_eq
                day_key, day_start_eq = t.date(), now_eq
            if _week_start(t) != week_key:
                week_key, week_start_eq = _week_start(t), now_eq
        if kind == "exit":
            sym = payload
            pos = bk.open.pop(sym)
            before = bk.ledger.cash
            bk.book(sym, pos.exit.fill)
            pnl = bk.ledger.cash - before - pos.entry.commission
            trades.append(
                TradeRecord(
                    sym, pos.direction, pos.decision_time, pos.entry, pos.exit, pnl, pos.funding
                )
            )
            ambiguous += int(pos.exit.ambiguous)
            continue
        if kind == "entry":
            # Giriş sonucu (dolum veya ret) ancak gerçekleştiği anda deftere ve duruma yansır.
            sym, result, exit_ev = payload
            pend = bk.pending.pop(sym)
            if exit_ev is None:
                _bump(skipped, f"entry_{result.reason.value}")
                continue
            bk.book(sym, result)
            bk.open[sym] = _Open(
                pend.direction, pend.decision_time, result, exit_ev, pend.stressed_risk
            )
            heapq.heappush(events, (exit_ev.fill.time, 0, next(seq), "exit", sym))
            continue
        if kind == "funding":
            sym, rate = payload
            # Pozisyon yalnız giriş dolumu funding anından önceyse ve çıkış funding'den sonraysa
            # funding öder/alır: giriş < funding < çıkış (etiketlemeyle aynı kural).
            if sym in bk.open and bk.open[sym].entry.time < t:
                mark = bk.closes[sym].at(t)
                if mark is None:
                    raise ValueError(f"{sym} funding anında fiyat yok: {t}")
                amt = bk.ledger.apply_funding(t, sym, mark, rate, f"funding-{sym}-{t.isoformat()}")
                bk.open[sym].funding += amt
            continue
        # karar
        sym, row = payload
        eq = bk.equity_at(t)
        peak = max(peak, eq)
        if bk.busy(sym):
            _bump(skipped, "position_open")
            continue
        d = by_sym[sym]
        blk = d.block_at(t)
        exe = blk.execution if blk and blk.execution else execution
        hold = blk.max_hold if blk and blk.max_hold else max_hold
        account = AccountState(
            equity=eq,
            peak_equity=peak,
            day_start_equity=day_start_eq,
            week_start_equity=week_start_eq,
            exposures=bk.exposures(),
        )
        m = MarketInputs(
            symbol=sym,
            score_long=row["score_long"],
            score_short=row["score_short"],
            p_meta_long=row.get("p_meta_long"),
            p_meta_short=row.get("p_meta_short"),
            n_calibration=blk.n_calibration if blk else d.n_calibration,
            payoff_long=blk.payoff_long if blk else d.payoff_long,
            payoff_short=blk.payoff_short if blk else d.payoff_short,
            sigma_1h=row["sigma_1h"],
            stop_frac=row["stop_frac"],
            reference_price=row["reference_price"],
        )
        res = decide(
            m, account, settings=settings, limits=limits, cost=cost, spec=d.spec, use_meta=use_meta
        )
        if res.intent is None:
            _bump(skipped, _skip_key(res))
            continue
        intent = res.intent
        long = intent.direction is Direction.LONG
        # Emir yolu 1m mumlardan önceden hesaplanır, ama sonucu yalnız kendi zamanında işlenir
        # (dolum anı ya da ret anı); bu arada başka kararlar yalnız bekleyen emri görür.
        if exe.limit_entry:
            window = timedelta(minutes=exe.limit_window_minutes)
            entry = simulate_limit_entry(
                d.bars_1m,
                t,
                intent.direction,
                intent.qty,
                limit_price=exe.limit_price(row["reference_price"], buy=long),
                window=window,
                spec=d.spec,
                cost=cost,
            )
            resolve_at = t + timedelta(milliseconds=cost.latency_ms) + window
        else:
            entry = simulate_market_entry(
                d.bars_1m, t, intent.direction, intent.qty, spec=d.spec, cost=cost
            )
            resolve_at = t + timedelta(milliseconds=cost.latency_ms)
        bk.pending[sym] = _Pending(intent.direction, t, intent.notional, intent.stressed_risk)
        if not isinstance(entry, SimFill):
            heapq.heappush(events, (resolve_at, 1, next(seq), "entry", (sym, entry, None)))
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
            deadline=entry.time + hold,
            spec=d.spec,
            cost=cost,
            maker_take_profit=exe.maker_take_profit,
            entry_intrabar=exe.limit_entry,
        )
        heapq.heappush(events, (entry.time, 1, next(seq), "entry", (sym, entry, ex)))
    daily[day_key] = bk.equity_at(t)
    eq_df = pl.DataFrame(
        {"date": list(daily.keys()), "equity": [float(v) for v in daily.values()]}
    ).sort("date")
    return BacktestResult(trades, eq_df, skipped, ambiguous)
