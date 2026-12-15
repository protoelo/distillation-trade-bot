"""Performans metrikleri (plan Bölüm 09). Günlük equity getirisi, yıllık 365 gün.

Sharpe  = ort(r) / std(r) × √365
Sortino = ort(r) / std(min(r, 0)) × √365   (aşağı yönlü sapma, hedef 0)
MDD     = max_t (1 − E_t / max_{s<=t} E_s)
PF      = Σ kazanç / |Σ kayıp| (işlem bazlı net PnL)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

F64 = npt.NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class Metrics:
    days: int
    total_return: float
    sharpe: float
    sortino: float
    max_drawdown: float
    trades: int
    profit_factor: float
    mean_trade_pnl: float
    win_rate: float


def daily_returns(equity: F64) -> F64:
    e = np.asarray(equity, dtype=np.float64)
    if e.size < 2 or (e <= 0).any() or not np.isfinite(e).all():
        raise ValueError("en az 2 pozitif, sonlu equity değeri gerekli")
    out: F64 = e[1:] / e[:-1] - 1
    return out


def sharpe(r: F64) -> float:
    sd = float(np.std(r, ddof=1)) if r.size > 1 else 0.0
    return float(np.mean(r)) / sd * math.sqrt(365) if sd > 0 else 0.0


def sortino(r: F64) -> float:
    down = np.minimum(r, 0.0)
    dd = float(np.sqrt(np.mean(down**2)))
    return float(np.mean(r)) / dd * math.sqrt(365) if dd > 0 else 0.0


def max_drawdown(equity: F64) -> float:
    e = np.asarray(equity, dtype=np.float64)
    peak = np.maximum.accumulate(e)
    return float(np.max(1 - e / peak))


def profit_factor(pnl: F64) -> float:
    gains = float(pnl[pnl > 0].sum())
    losses = float(-pnl[pnl < 0].sum())
    if losses == 0:
        return math.inf if gains > 0 else 0.0
    return gains / losses


def summarize(equity: F64, trade_pnl: F64) -> Metrics:
    r = daily_returns(equity)
    pnl = np.asarray(trade_pnl, dtype=np.float64)
    return Metrics(
        days=int(r.size),
        total_return=float(equity[-1] / equity[0] - 1),
        sharpe=sharpe(r),
        sortino=sortino(r),
        max_drawdown=max_drawdown(equity),
        trades=int(pnl.size),
        profit_factor=profit_factor(pnl) if pnl.size else 0.0,
        mean_trade_pnl=float(pnl.mean()) if pnl.size else 0.0,
        win_rate=float((pnl > 0).mean()) if pnl.size else 0.0,
    )
