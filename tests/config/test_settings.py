from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError

from dtb.config import (
    LiveModeDisabledError,
    RunMode,
    Settings,
    config_hash,
    load_settings,
)

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "config" / "base.yaml"


@pytest.fixture
def settings() -> Settings:
    return load_settings(BASE)


def test_risk_limits_match_claude_md(settings: Settings) -> None:
    # Beklenen değerler CLAUDE.md "Başlangıç risk sınırları" tablosundan birebir alınmıştır.
    r = settings.risk
    assert r.max_gross_leverage == Decimal("2")
    assert r.micro_live_max_gross_leverage == Decimal("1")
    assert r.trade_risk == Decimal("0.0025")
    assert r.portfolio_stressed_open_risk == Decimal("0.0075")
    assert r.same_direction_btc_eth_risk == Decimal("0.0050")
    assert r.daily_loss_limit == Decimal("0.015")
    assert r.weekly_loss_limit == Decimal("0.04")
    assert r.drawdown_warn == Decimal("0.05")
    assert r.drawdown_stop == Decimal("0.10")
    assert r.margin_mode == "isolated"
    assert r.require_exchange_stop is True


def test_values_are_decimal_not_float(settings: Settings) -> None:
    assert type(settings.risk.trade_risk) is Decimal


def test_allow_live_is_false(settings: Settings) -> None:
    assert settings.allow_live is False


def test_market(settings: Settings) -> None:
    assert settings.market.symbols == ("BTCUSDT", "ETHUSDT")
    assert settings.market.decision_interval == "1h"
    assert settings.market.simulation_interval == "1m"


def test_live_mode_refused(settings: Settings) -> None:
    with pytest.raises(LiveModeDisabledError):
        settings.ensure_mode_allowed(RunMode.LIVE)


@pytest.mark.parametrize("mode", [RunMode.BACKTEST, RunMode.TESTNET, RunMode.SHADOW])
def test_non_live_modes_allowed(settings: Settings, mode: RunMode) -> None:
    settings.ensure_mode_allowed(mode)


def test_hash_deterministic(settings: Settings) -> None:
    h1 = config_hash(settings)
    assert h1 == config_hash(load_settings(BASE))
    assert len(h1) == 64


def test_hash_changes_with_value(settings: Settings) -> None:
    changed = settings.model_copy(
        update={"risk": settings.risk.model_copy(update={"trade_risk": Decimal("0.005")})}
    )
    assert config_hash(changed) != config_hash(settings)


def _write(tmp_path: Path, text: str) -> Path:
    p = tmp_path / "c.yaml"
    p.write_text(text, encoding="utf-8")
    return p


def test_unknown_key_rejected(tmp_path: Path) -> None:
    text = BASE.read_text(encoding="utf-8") + "\nunknown_key: 1\n"
    with pytest.raises(ValidationError):
        load_settings(_write(tmp_path, text))


def test_inconsistent_drawdown_rejected(tmp_path: Path) -> None:
    text = BASE.read_text(encoding="utf-8").replace("drawdown_warn: 0.05", "drawdown_warn: 0.12")
    with pytest.raises(ValidationError, match="drawdown_warn"):
        load_settings(_write(tmp_path, text))


def test_nan_rejected(tmp_path: Path) -> None:
    text = BASE.read_text(encoding="utf-8").replace("trade_risk: 0.0025", "trade_risk: .nan")
    with pytest.raises(ValueError, match="sonlu"):
        load_settings(_write(tmp_path, text))


def test_cross_margin_rejected(tmp_path: Path) -> None:
    text = BASE.read_text(encoding="utf-8").replace("margin_mode: isolated", "margin_mode: cross")
    with pytest.raises(ValidationError):
        load_settings(_write(tmp_path, text))


def test_non_mapping_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="sözlük"):
        load_settings(_write(tmp_path, "- a\n- b\n"))
