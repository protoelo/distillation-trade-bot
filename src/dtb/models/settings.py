"""Model ayarları (config/models.yaml)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class TeacherSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    n_states: Annotated[int, Field(ge=2, le=8)]
    covariance_type: Literal["diag"]
    n_iter: Annotated[int, Field(ge=1)]
    tol: Annotated[float, Field(gt=0)]
    horizon_hours: Annotated[int, Field(ge=0)]
    observations: tuple[str, ...] = Field(min_length=1)
    order_states_by: str


class LgbmSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    learning_rate: Annotated[float, Field(gt=0, le=1)]
    num_leaves: Annotated[int, Field(ge=2)]
    min_data_in_leaf: Annotated[int, Field(ge=1)]
    feature_fraction: Annotated[float, Field(gt=0, le=1)]
    bagging_fraction: Annotated[float, Field(gt=0, le=1)]
    bagging_freq: Annotated[int, Field(ge=0)]
    lambda_l2: Annotated[float, Field(ge=0)]
    num_boost_round: Annotated[int, Field(ge=1)]
    num_threads: Annotated[int, Field(ge=1)]
    deterministic: bool
    force_col_wise: bool
    verbosity: int

    def params(self, objective: str, seed: int) -> dict[str, Any]:
        p = self.model_dump(exclude={"num_boost_round"})
        p.update(
            objective=objective,
            seed=seed,
            data_random_seed=seed,
            bagging_seed=seed,
            feature_fraction_seed=seed,
        )
        return p


class ModelSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    teacher: TeacherSettings
    lgbm_common: LgbmSettings
    student: LgbmSettings
    direction: LgbmSettings


def load_model_settings(path: Path) -> ModelSettings:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: kök YAML nesnesi bir sözlük olmalı")
    return ModelSettings.model_validate(raw)
