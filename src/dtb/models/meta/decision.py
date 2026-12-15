"""Yön seçimi, payoff tahmini, net EV ve ihtiyatlı alt sınırlar (plan Bölüm 04–05).

Yön seçimi:
  aday = argmax(skor_long, skor_short); aday skor >= min_score ve |fark| >= min_margin → aday,
  aksi halde flat. Geçersiz (NaN) skor → flat.

Net EV (getiri oranı biriminde, maliyetler G/L içinde):
  EV_net = p₊ × G − p₋ × L,   p₀ = 1 − p₊ − p₋ (sıfır sonuçlar ayrı)

İhtiyatlı alt sınırlar:
  p_alt = Wilson alt sınırı (z)
  G_alt = Ḡ − z·s_G/√n_G,  L_üst = L̄ + z·s_L/√n_L,  b_alt = G_alt / L_üst (G_alt <= 0 → b_alt = 0)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import numpy.typing as npt

from dtb.contracts.enums import Direction

F64 = npt.NDArray[np.float64]


def select_direction(
    score_long: float, score_short: float, *, min_score: float, min_margin: float
) -> Direction:
    if not (math.isfinite(score_long) and math.isfinite(score_short)):
        return Direction.FLAT
    long_first = score_long >= score_short
    best = score_long if long_first else score_short
    if best < min_score or abs(score_long - score_short) < min_margin:
        return Direction.FLAT
    return Direction.LONG if long_first else Direction.SHORT


class PayoffReject(StrEnum):
    TOO_FEW_SAMPLES = "too_few_samples"
    NO_WINS = "no_wins"
    NO_LOSSES = "no_losses"
    NON_FINITE = "non_finite"


class PayoffError(ValueError):
    def __init__(self, reason: PayoffReject, detail: str) -> None:
        super().__init__(f"{reason.value}: {detail}")
        self.reason = reason


@dataclass(frozen=True, slots=True)
class Payoff:
    n: int
    p_pos: float
    p_neg: float
    p_zero: float
    gain: float  # G: pozitif net getirilerin ortalaması
    loss: float  # L: negatif net getirilerin mutlak ortalaması
    gain_low: float
    loss_high: float

    @property
    def b(self) -> float:
        return self.gain / self.loss

    @property
    def b_low(self) -> float:
        return max(0.0, self.gain_low) / self.loss_high


def estimate_payoff(net_returns: F64, *, z: float, min_samples: int) -> Payoff:
    """Yalnız sonucu kapanmış örneklerden G, L, p₊, p₋, p₀ ve ihtiyatlı sınırlar."""
    r = np.asarray(net_returns, dtype=np.float64)
    if not np.isfinite(r).all():
        raise PayoffError(PayoffReject.NON_FINITE, "net getirilerde NaN/Inf")
    n = r.size
    if n < min_samples:
        raise PayoffError(PayoffReject.TOO_FEW_SAMPLES, f"{n} < {min_samples}")
    wins, losses = r[r > 0], -r[r < 0]
    if wins.size < 2:
        raise PayoffError(PayoffReject.NO_WINS, f"kazanç sayısı {wins.size}")
    if losses.size < 2:
        raise PayoffError(PayoffReject.NO_LOSSES, f"kayıp sayısı {losses.size}")
    g, lo = float(wins.mean()), float(losses.mean())
    g_low = g - z * float(wins.std(ddof=1)) / math.sqrt(wins.size)
    l_high = lo + z * float(losses.std(ddof=1)) / math.sqrt(losses.size)
    return Payoff(
        n=n,
        p_pos=wins.size / n,
        p_neg=losses.size / n,
        p_zero=(n - wins.size - losses.size) / n,
        gain=g,
        loss=lo,
        gain_low=g_low,
        loss_high=l_high,
    )


def ev_net(p_pos: float, p_neg: float, gain: float, loss: float) -> float:
    """EV_net = p₊ × G − p₋ × L."""
    for v in (p_pos, p_neg, gain, loss):
        if not math.isfinite(v):
            raise ValueError("EV girdisi sonlu değil")
    if p_pos < 0 or p_neg < 0 or p_pos + p_neg > 1 + 1e-12:
        raise ValueError("p₊, p₋ >= 0 ve p₊ + p₋ <= 1 olmalı")
    if gain < 0 or loss < 0:
        raise ValueError("G ve L negatif olamaz")
    return p_pos * gain - p_neg * loss


def wilson_lower(p: float, n: int, z: float) -> float:
    """Wilson skor aralığı alt sınırı."""
    if n <= 0 or not 0 <= p <= 1:
        raise ValueError("n > 0 ve p ∈ [0, 1] olmalı")
    denom = 1 + z * z / n
    center = p + z * z / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (center - half) / denom
