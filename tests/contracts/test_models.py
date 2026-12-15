from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal
from typing import Any

import pytest
from pydantic import ValidationError

from dtb.contracts import (
    Bar,
    Direction,
    Fill,
    FixedClock,
    Interval,
    Order,
    OrderType,
    Position,
    Side,
    Signal,
)

T0 = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
HASH = "a" * 64


def bar_kwargs(**over: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "symbol": "BTCUSDT",
        "interval": Interval.H1,
        "open_time": T0,
        "close_time": T0 + timedelta(hours=1),
        "available_at": T0 + timedelta(hours=1),
        "open": Decimal("100"),
        "high": Decimal("110"),
        "low": Decimal("95"),
        "close": Decimal("105"),
        "volume": Decimal("12.5"),
        "is_closed": True,
    }
    base.update(over)
    return base


class TestBar:
    def test_valid(self) -> None:
        bar = Bar(**bar_kwargs())
        assert bar.close == Decimal("105")

    def test_frozen(self) -> None:
        bar = Bar(**bar_kwargs())
        with pytest.raises(ValidationError):
            bar.close = Decimal("1")  # type: ignore[misc]

    def test_naive_datetime_rejected(self) -> None:
        with pytest.raises(ValidationError, match="naive"):
            Bar(**bar_kwargs(open_time=datetime(2026, 1, 1)))  # noqa: DTZ001

    def test_non_utc_rejected(self) -> None:
        tz3 = timezone(timedelta(hours=3))
        with pytest.raises(ValidationError, match="UTC"):
            Bar(**bar_kwargs(open_time=datetime(2026, 1, 1, 3, tzinfo=tz3)))

    def test_float_rejected(self) -> None:
        with pytest.raises(ValidationError, match="float"):
            Bar(**bar_kwargs(close=105.0))

    @pytest.mark.parametrize("bad", ["NaN", "Infinity", "-Infinity"])
    def test_non_finite_rejected(self, bad: str) -> None:
        with pytest.raises(ValidationError):
            Bar(**bar_kwargs(volume=Decimal(bad)))

    def test_negative_volume_rejected(self) -> None:
        with pytest.raises(ValidationError):
            Bar(**bar_kwargs(volume=Decimal("-1")))

    def test_high_below_low_rejected(self) -> None:
        with pytest.raises(ValidationError, match="high"):
            Bar(**bar_kwargs(high=Decimal("90")))

    def test_low_above_open_rejected(self) -> None:
        with pytest.raises(ValidationError, match="low"):
            Bar(**bar_kwargs(low=Decimal("101")))

    def test_available_before_close_rejected(self) -> None:
        with pytest.raises(ValidationError, match="sızıntı"):
            Bar(**bar_kwargs(available_at=T0 + timedelta(minutes=59)))

    def test_close_before_open_rejected(self) -> None:
        with pytest.raises(ValidationError, match="close_time"):
            Bar(**bar_kwargs(close_time=T0, available_at=T0))

    def test_usable_at(self) -> None:
        bar = Bar(**bar_kwargs(available_at=T0 + timedelta(hours=1, seconds=2)))
        assert not bar.usable_at(T0 + timedelta(hours=1))
        assert bar.usable_at(T0 + timedelta(hours=1, seconds=2))

    def test_unclosed_bar_not_usable(self) -> None:
        bar = Bar(**bar_kwargs(is_closed=False))
        assert not bar.usable_at(T0 + timedelta(days=1))

    def test_extra_field_rejected(self) -> None:
        with pytest.raises(ValidationError):
            Bar(**bar_kwargs(foo=1))


class TestSignal:
    def test_flat_without_meta(self) -> None:
        s = Signal(
            ts=T0,
            symbol="ETHUSDT",
            direction=Direction.FLAT,
            regime_probs=(Decimal("0.5"), Decimal("0.5")),
            model_version="v0",
            config_hash=HASH,
        )
        assert s.p_meta is None

    def test_long_requires_meta(self) -> None:
        with pytest.raises(ValidationError, match="p_meta"):
            Signal(
                ts=T0,
                symbol="ETHUSDT",
                direction=Direction.LONG,
                regime_probs=(Decimal(1),),
                model_version="v0",
                config_hash=HASH,
            )

    def test_probs_must_sum_to_one(self) -> None:
        with pytest.raises(ValidationError, match="toplamı"):
            Signal(
                ts=T0,
                symbol="ETHUSDT",
                direction=Direction.FLAT,
                regime_probs=(Decimal("0.5"), Decimal("0.4")),
                model_version="v0",
                config_hash=HASH,
            )

    def test_empty_probs_rejected(self) -> None:
        with pytest.raises(ValidationError, match="boş"):
            Signal(
                ts=T0,
                symbol="ETHUSDT",
                direction=Direction.FLAT,
                regime_probs=(),
                model_version="v0",
                config_hash=HASH,
            )

    def test_bad_hash_rejected(self) -> None:
        with pytest.raises(ValidationError):
            Signal(
                ts=T0,
                symbol="ETHUSDT",
                direction=Direction.FLAT,
                regime_probs=(Decimal(1),),
                model_version="v0",
                config_hash="xyz",
            )


def order_kwargs(**over: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "client_order_id": "dtb-0001",
        "symbol": "BTCUSDT",
        "side": Side.BUY,
        "type": OrderType.MARKET,
        "qty": Decimal("0.002"),
        "reduce_only": False,
        "created_at": T0,
    }
    base.update(over)
    return base


class TestOrder:
    def test_market(self) -> None:
        assert Order(**order_kwargs()).price is None

    def test_limit_needs_price(self) -> None:
        with pytest.raises(ValidationError, match="price"):
            Order(**order_kwargs(type=OrderType.LIMIT))

    def test_market_with_price_rejected(self) -> None:
        with pytest.raises(ValidationError, match="price"):
            Order(**order_kwargs(price=Decimal("100")))

    def test_stop_needs_stop_price(self) -> None:
        with pytest.raises(ValidationError, match="stop_price"):
            Order(**order_kwargs(type=OrderType.STOP_MARKET, reduce_only=True))

    def test_stop_ok(self) -> None:
        o = Order(
            **order_kwargs(
                type=OrderType.STOP_MARKET,
                side=Side.SELL,
                stop_price=Decimal("95"),
                reduce_only=True,
            )
        )
        assert o.reduce_only

    def test_zero_qty_rejected(self) -> None:
        with pytest.raises(ValidationError):
            Order(**order_kwargs(qty=Decimal(0)))

    def test_bad_client_order_id_rejected(self) -> None:
        with pytest.raises(ValidationError):
            Order(**order_kwargs(client_order_id="x" * 37))


class TestFill:
    def test_valid(self) -> None:
        f = Fill(
            client_order_id="dtb-0001",
            trade_id="1",
            symbol="BTCUSDT",
            side=Side.BUY,
            ts=T0,
            price=Decimal("100"),
            qty=Decimal("0.002"),
            commission=Decimal("0.00008"),
            commission_asset="USDT",
            is_maker=False,
        )
        assert f.qty * f.price == Decimal("0.200")

    def test_negative_commission_rejected(self) -> None:
        with pytest.raises(ValidationError):
            Fill(
                client_order_id="dtb-0001",
                trade_id="1",
                symbol="BTCUSDT",
                side=Side.BUY,
                ts=T0,
                price=Decimal("100"),
                qty=Decimal("0.002"),
                commission=Decimal("-0.1"),
                commission_asset="USDT",
                is_maker=False,
            )


class TestPosition:
    @pytest.mark.parametrize(
        ("qty", "entry", "direction"),
        [
            (Decimal("0.5"), Decimal("100"), Direction.LONG),
            (Decimal("-0.5"), Decimal("100"), Direction.SHORT),
            (Decimal("0"), Decimal("0"), Direction.FLAT),
        ],
    )
    def test_direction(self, qty: Decimal, entry: Decimal, direction: Direction) -> None:
        p = Position(
            symbol="BTCUSDT", qty=qty, entry_price=entry, isolated_margin=Decimal(0), updated_at=T0
        )
        assert p.direction is direction

    def test_flat_with_entry_rejected(self) -> None:
        with pytest.raises(ValidationError, match="flat"):
            Position(
                symbol="BTCUSDT",
                qty=Decimal(0),
                entry_price=Decimal(1),
                isolated_margin=Decimal(0),
                updated_at=T0,
            )

    def test_open_without_entry_rejected(self) -> None:
        with pytest.raises(ValidationError, match="açık"):
            Position(
                symbol="BTCUSDT",
                qty=Decimal(1),
                entry_price=Decimal(0),
                isolated_margin=Decimal(0),
                updated_at=T0,
            )


class TestFixedClock:
    def test_advance(self) -> None:
        c = FixedClock(T0)
        c.advance(timedelta(hours=1))
        assert c.now() == T0 + timedelta(hours=1)

    def test_no_rewind(self) -> None:
        with pytest.raises(ValueError, match="geri"):
            FixedClock(T0).advance(timedelta(seconds=-1))

    def test_naive_rejected(self) -> None:
        with pytest.raises(ValueError, match="naive"):
            FixedClock(datetime(2026, 1, 1))  # noqa: DTZ001
