"""Pydantic v2 ayar modelleri, YAML yükleyici ve config_hash."""

from __future__ import annotations

import hashlib
import json
from decimal import Decimal, InvalidOperation
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from dtb.contracts._types import FiniteDecimal, Symbol
from dtb.contracts.enums import Interval

Fraction = Annotated[FiniteDecimal, Field(gt=0, lt=1)]
Leverage = Annotated[FiniteDecimal, Field(gt=0)]


class RunMode(StrEnum):
    BACKTEST = "backtest"
    TESTNET = "testnet"
    SHADOW = "shadow"
    LIVE = "live"


class LiveModeDisabledError(RuntimeError):
    """allow_live false iken canlı mod istendi."""


class _Settings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class MarketSettings(_Settings):
    symbols: tuple[Symbol, ...] = Field(min_length=1)
    decision_interval: Interval
    simulation_interval: Interval

    @model_validator(mode="after")
    def _check(self) -> Self:
        if len(set(self.symbols)) != len(self.symbols):
            raise ValueError("symbols tekrar içeremez")
        return self


class RiskLimits(_Settings):
    max_gross_leverage: Leverage
    micro_live_max_gross_leverage: Leverage
    trade_risk: Fraction
    portfolio_stressed_open_risk: Fraction
    same_direction_btc_eth_risk: Fraction
    daily_loss_limit: Fraction
    weekly_loss_limit: Fraction
    drawdown_warn: Fraction
    drawdown_stop: Fraction
    margin_mode: Literal["isolated"]
    require_exchange_stop: Literal[True]

    @model_validator(mode="after")
    def _check(self) -> Self:
        # Tutarsız limit seti sessizce kabul edilmez.
        if self.micro_live_max_gross_leverage > self.max_gross_leverage:
            raise ValueError("micro_live_max_gross_leverage <= max_gross_leverage olmalı")
        if self.trade_risk > self.same_direction_btc_eth_risk:
            raise ValueError("trade_risk <= same_direction_btc_eth_risk olmalı")
        if self.same_direction_btc_eth_risk > self.portfolio_stressed_open_risk:
            raise ValueError("same_direction_btc_eth_risk <= portfolio_stressed_open_risk olmalı")
        if self.daily_loss_limit > self.weekly_loss_limit:
            raise ValueError("daily_loss_limit <= weekly_loss_limit olmalı")
        if self.drawdown_warn >= self.drawdown_stop:
            raise ValueError("drawdown_warn < drawdown_stop olmalı")
        return self


class Settings(_Settings):
    allow_live: bool
    market: MarketSettings
    risk: RiskLimits

    def ensure_mode_allowed(self, mode: RunMode) -> None:
        """Canlı mod yalnızca allow_live true iken başlatılabilir."""
        if mode is RunMode.LIVE and not self.allow_live:
            raise LiveModeDisabledError("allow_live: false — canlı mod başlatılamaz")


class _DecimalLoader(yaml.SafeLoader):
    """YAML ondalıklarını float yerine Decimal olarak okur (ikili yuvarlama hatası olmasın)."""


def _construct_decimal(loader: yaml.SafeLoader, node: yaml.Node) -> Decimal:
    if not isinstance(node, yaml.ScalarNode):
        raise ValueError("float etiketi yalnızca skaler değerde olabilir")
    text = str(loader.construct_scalar(node)).replace("_", "")
    try:
        value = Decimal(text)
    except InvalidOperation as exc:  # .nan, .inf gibi YAML yazımları
        raise ValueError(f"config'te sonlu olmayan sayı: {text}") from exc
    if not value.is_finite():
        raise ValueError(f"config'te sonlu olmayan sayı: {text}")
    return value


_DecimalLoader.add_constructor("tag:yaml.org,2002:float", _construct_decimal)


def load_settings(path: Path) -> Settings:
    """YAML dosyasından ayarları yükler; bilinmeyen anahtar veya geçersiz değer hata verir."""
    with path.open(encoding="utf-8") as fh:
        raw: Any = yaml.load(fh, Loader=_DecimalLoader)
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: kök YAML nesnesi bir sözlük olmalı")
    return Settings.model_validate(raw)


def config_hash(settings: Settings) -> str:
    """config_hash = SHA-256(kanonik JSON); anahtarlar sıralı, boşluksuz."""
    payload = json.dumps(
        settings.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
