"""Sınırlı ayar araması, iç doğrulamayla fold başına seçim ve çoklu deneme düzeltmeleri.

- apply_candidate: config/search.yaml adayını etiketleme ve emir tipi ayarlarına uygular.
- nested_selection: her outer fold'da adayı YALNIZ o fold'un iç skoruyla seçer; seçilen adayın
  test sonucunu zincirler (seçim testten önce bilinen bilgiyle yapılır).
- deflated_sharpe: Bailey & López de Prado (2014) DSR; N deneme, Sharpe varyansı, çarpıklık
  ve basıklık düzeltmesi. Günlük (yıllıklaştırılmamış) Sharpe ile.
- pbo_cscv: Combinatorially Symmetric Cross-Validation ile backtest aşırı uyum olasılığı.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Annotated, Literal

import numpy as np
import numpy.typing as npt
import yaml
from pydantic import BaseModel, ConfigDict, Field

from dtb.engine.execution import ExecutionSettings
from dtb.labeling.triple_barrier import LabelSettings

F64 = npt.NDArray[np.float64]
_N = NormalDist()
EULER_GAMMA = 0.5772156649015329


class Candidate(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    execution: Literal["market", "limit"]
    max_hold_hours: Annotated[int, Field(ge=1, le=168)]
    stop_mult: Annotated[float, Field(gt=0)]
    take_profit_mult: Annotated[float, Field(gt=0)]


class SearchSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    selection_metric: Literal["inner_mean_net", "inner_sum_net"]
    min_inner_trades: Annotated[int, Field(ge=0)]
    candidates: dict[str, Candidate] = Field(min_length=1)


def load_search_settings(path: Path) -> SearchSettings:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: kök YAML nesnesi bir sözlük olmalı")
    return SearchSettings.model_validate(raw)


def apply_candidate(
    s: SearchSettings, name: str, ls: LabelSettings, ex: ExecutionSettings
) -> tuple[LabelSettings, ExecutionSettings]:
    if name not in s.candidates:
        raise KeyError(f"bilinmeyen aday: {name}")
    c = s.candidates[name]
    ls2 = ls.model_copy(
        update={
            "max_hold_hours": c.max_hold_hours,
            "stop_mult": c.stop_mult,
            "take_profit_mult": c.take_profit_mult,
        }
    )
    ex2 = ex.model_copy(update={"entry": c.execution, "take_profit": c.execution})
    return ls2, ex2


def pick(scores: dict[str, tuple[float, float]], min_trades: int) -> str | None:
    """scores: aday → (iç skor, iç işlem sayısı). Yeterli işlemi olan en yüksek skor; eşitlikte
    ada göre ilk (deterministik)."""
    ok = {k: v[0] for k, v in scores.items() if v[1] >= min_trades and math.isfinite(v[0])}
    if not ok:
        return None
    return sorted(ok.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]


def daily_sharpe(r: F64) -> float:
    r = np.asarray(r, dtype=np.float64)
    if r.size < 2:
        return 0.0
    sd = float(r.std(ddof=1))
    return float(r.mean() / sd) if sd > 0 else 0.0


def expected_max_sharpe(var_sr: float, n_trials: int) -> float:
    """N bağımsız denemede, gerçek Sharpe sıfırken beklenen en yüksek Sharpe (SR₀)."""
    if n_trials < 2 or var_sr <= 0:
        return 0.0
    a = _N.inv_cdf(1 - 1 / n_trials)
    b = _N.inv_cdf(1 - 1 / (n_trials * math.e))
    return math.sqrt(var_sr) * ((1 - EULER_GAMMA) * a + EULER_GAMMA * b)


@dataclass(frozen=True)
class DsrResult:
    sharpe: float  # günlük
    sr0: float  # günlük eşik
    dsr: float  # P(gerçek SR > SR₀)
    n_obs: int
    n_trials: int


def deflated_sharpe(r: F64, trial_sharpes: F64) -> DsrResult:
    """r: seçilen stratejinin günlük getirileri; trial_sharpes: tüm denemelerin günlük Sharpe'ı."""
    r = np.asarray(r, dtype=np.float64)
    t = int(r.size)
    sr = daily_sharpe(r)
    trials = np.asarray(trial_sharpes, dtype=np.float64)
    var_sr = float(trials.var(ddof=1)) if trials.size >= 2 else 0.0
    sr0 = expected_max_sharpe(var_sr, int(trials.size))
    if t < 3 or r.std() == 0:
        return DsrResult(sr, sr0, 0.0, t, int(trials.size))
    z = (r - r.mean()) / r.std()
    skew = float((z**3).mean())
    kurt = float((z**4).mean())
    denom = 1 - skew * sr + (kurt - 1) / 4 * sr**2
    if denom <= 0:
        return DsrResult(sr, sr0, 0.0, t, int(trials.size))
    stat = (sr - sr0) * math.sqrt(t - 1) / math.sqrt(denom)
    return DsrResult(sr, sr0, _N.cdf(stat), t, int(trials.size))


@dataclass(frozen=True)
class PboResult:
    pbo: float
    n_splits: int
    logits: list[float]


def pbo_cscv(blocks: list[F64]) -> PboResult:
    """blocks: S zaman bloğu; her biri (gün × aday) günlük getiri matrisi. S çift olmalı.
    Her S/2'lik IS kombinasyonunda IS'te en iyi aday seçilir, OOS'taki göreli sırası ω ve
    logit λ = ln(ω/(1−ω)) hesaplanır. PBO = P(λ <= 0)."""
    s = len(blocks)
    if s < 2 or s % 2:
        raise ValueError("CSCV için çift sayıda (>=2) blok gerekir")
    n = blocks[0].shape[1]
    if n < 2 or any(b.ndim != 2 or b.shape[1] != n for b in blocks):
        raise ValueError("bloklar aynı sayıda (>=2) aday sütunu içermeli")
    logits: list[float] = []
    for is_idx in itertools.combinations(range(s), s // 2):
        oos_idx = [i for i in range(s) if i not in is_idx]
        is_r = np.vstack([blocks[i] for i in is_idx])
        oos_r = np.vstack([blocks[i] for i in oos_idx])
        is_sr = np.array([daily_sharpe(is_r[:, j]) for j in range(n)])
        oos_sr = np.array([daily_sharpe(oos_r[:, j]) for j in range(n)])
        best = int(np.argmax(is_sr))
        rank = int((oos_sr < oos_sr[best]).sum()) + 1  # 1..n, yüksek iyi
        w = rank / (n + 1)
        logits.append(math.log(w / (1 - w)))
    lam = np.array(logits)
    return PboResult(float((lam <= 0).mean()), len(logits), logits)
