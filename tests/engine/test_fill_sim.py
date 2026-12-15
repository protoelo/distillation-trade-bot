from __future__ import annotations

from datetime import timedelta
from decimal import Decimal

import pytest

from dtb.contracts.enums import Direction, Side
from dtb.costs.model import CostModel
from dtb.engine.fill_sim import (
    ExitReason,
    Rejected,
    RejectReason,
    SimFill,
    simulate_exit,
    simulate_limit_entry,
    simulate_market_entry,
)
from tests.engine.helpers import SETTINGS, SPEC, T0, bars, zero_cost

D = Decimal
COST = CostModel(SETTINGS)
FLAT = ("100", "100", "100", "100")


def entry(direction: Direction = Direction.LONG, qty: str = "2") -> SimFill:
    b = bars([FLAT] * 5)
    f = simulate_market_entry(b, T0, direction, D(qty), spec=SPEC, cost=zero_cost())
    assert isinstance(f, SimFill)
    return f


def test_entry_after_latency_at_next_open() -> None:
    # Karar T0, gecikme 2 sn → T0 mumu (açılış T0) uygun değil, T0+1dk mumunun açılışı.
    b = bars([("100", "101", "99", "100"), ("200", "201", "199", "200")])
    f = simulate_market_entry(b, T0, Direction.LONG, D("1"), spec=SPEC, cost=COST)
    assert isinstance(f, SimFill)
    assert f.time == T0 + timedelta(minutes=1)
    # 200 × 1,0003 = 200,06 → tick 0,1 alışta yukarı → 200,1
    assert f.reference_price == D(200)
    assert f.price == D("200.1")
    # komisyon = 1 × 200,1 × 0,0005 = 0,10005
    assert f.commission == D("0.10005")
    assert f.side is Side.BUY


def test_short_entry_price_rounds_down() -> None:
    b = bars([FLAT, ("200", "201", "199", "200")])
    f = simulate_market_entry(b, T0, Direction.SHORT, D("1"), spec=SPEC, cost=COST)
    assert isinstance(f, SimFill)
    # 200 × 0,9997 = 199,94 → satışta aşağı → 199,9
    assert f.price == D("199.9")
    assert f.side is Side.SELL


def test_qty_rounded_down() -> None:
    f = simulate_market_entry(
        bars([FLAT] * 3), T0, Direction.LONG, D("1.0019"), spec=SPEC, cost=COST
    )
    assert isinstance(f, SimFill)
    assert f.qty == D("1.001")


@pytest.mark.parametrize(
    ("qty", "reason"),
    [
        ("0.0009", RejectReason.BELOW_MIN_QTY),
        ("0.5", RejectReason.BELOW_MIN_NOTIONAL),  # 0,5 × ~100 = ~50 < 100
        ("0", RejectReason.INVALID_QTY),
        ("NaN", RejectReason.INVALID_QTY),
    ],
)
def test_entry_rejections(qty: str, reason: RejectReason) -> None:
    r = simulate_market_entry(bars([FLAT] * 3), T0, Direction.LONG, D(qty), spec=SPEC, cost=COST)
    assert isinstance(r, Rejected)
    assert r.reason is reason


def test_no_bar() -> None:
    r = simulate_market_entry(bars([FLAT]), T0, Direction.LONG, D(2), spec=SPEC, cost=COST)
    assert isinstance(r, Rejected) and r.reason is RejectReason.NO_BAR


def test_flat_direction_rejected() -> None:
    with pytest.raises(ValueError):
        simulate_market_entry(bars([FLAT] * 3), T0, Direction.FLAT, D(2), spec=SPEC, cost=COST)


def run_exit(ohlc: list[tuple[str, str, str, str]], **kw: object) -> object:
    e = entry()  # giriş T0+1dk, 100
    b = bars([FLAT, *ohlc])
    params: dict[str, object] = {
        "stop_price": D(98),
        "take_profit": D(103),
        "deadline": T0 + timedelta(minutes=30),
        "spec": SPEC,
        "cost": zero_cost(),
    }
    params.update(kw)
    return simulate_exit(b, e, Direction.LONG, **params)  # type: ignore[arg-type]


def test_stop_at_level() -> None:
    ev = run_exit([("100", "101", "97.5", "99")])
    assert ev.reason is ExitReason.STOP  # type: ignore[attr-defined]
    assert ev.fill.reference_price == D(98)  # type: ignore[attr-defined]
    assert not ev.ambiguous  # type: ignore[attr-defined]


def test_stop_gap_fills_at_open() -> None:
    ev = run_exit([("100", "100", "100", "100"), ("95", "96", "94", "95")])
    assert ev.reason is ExitReason.STOP  # type: ignore[attr-defined]
    assert ev.fill.reference_price == D(95)  # type: ignore[attr-defined]


def test_same_bar_both_barriers_stop_first() -> None:
    ev = run_exit([("100", "104", "97", "100")])
    assert ev.reason is ExitReason.STOP  # type: ignore[attr-defined]
    assert ev.ambiguous  # type: ignore[attr-defined]


def test_take_profit() -> None:
    ev = run_exit([("100", "103.5", "99", "103")])
    assert ev.reason is ExitReason.TAKE_PROFIT  # type: ignore[attr-defined]
    assert ev.fill.reference_price == D(103)  # type: ignore[attr-defined]


def test_timeout_exit_at_open() -> None:
    ev = run_exit(
        [FLAT, ("101", "101", "100", "101")], deadline=T0 + timedelta(minutes=2), take_profit=None
    )
    assert ev.reason is ExitReason.TIMEOUT  # type: ignore[attr-defined]
    assert ev.fill.time == T0 + timedelta(minutes=2)  # type: ignore[attr-defined]
    assert ev.fill.reference_price == D(101)  # type: ignore[attr-defined]


def test_end_of_data() -> None:
    ev = run_exit([("100", "101", "99", "100.5")], take_profit=None)
    assert ev.reason is ExitReason.END_OF_DATA  # type: ignore[attr-defined]
    assert ev.fill.reference_price == D("100.5")  # type: ignore[attr-defined]


def test_short_stop_above() -> None:
    e = entry(Direction.SHORT)
    b = bars([FLAT, ("100", "102.5", "99", "102")])
    ev = simulate_exit(
        b,
        e,
        Direction.SHORT,
        stop_price=D(102),
        take_profit=D(97),
        deadline=T0 + timedelta(hours=1),
        spec=SPEC,
        cost=zero_cost(),
    )
    assert ev.reason is ExitReason.STOP
    assert ev.fill.side is Side.BUY
    assert ev.fill.reference_price == D(102)


def test_invalid_stop_side() -> None:
    with pytest.raises(ValueError, match="stop"):
        run_exit([FLAT], stop_price=D(101))


def test_exit_costs_applied() -> None:
    # Stop 98, satış: 98 × 0,9997 = 97,9706 → tick aşağı 97,9; komisyon 2 × 97,9 × 0,0005 = 0,0979
    ev = run_exit([("100", "100", "97", "97")], cost=COST)
    assert ev.fill.price == D("97.9")  # type: ignore[attr-defined]
    assert ev.fill.commission == D("0.0979")  # type: ignore[attr-defined]


# --- limit giriş ve maker TP ---


def test_limit_entry_needs_trade_through() -> None:
    w = timedelta(minutes=15)
    touch = bars([FLAT, FLAT, ("100", "100", "100", "100")])
    r = simulate_limit_entry(
        touch, T0, Direction.LONG, D(2), limit_price=D(100), window=w, spec=SPEC, cost=COST
    )
    assert isinstance(r, Rejected) and r.reason is RejectReason.NO_FILL
    through = bars([FLAT, FLAT, ("100", "100", "99.9", "100")])
    f = simulate_limit_entry(
        through, T0, Direction.LONG, D(2), limit_price=D(100), window=w, spec=SPEC, cost=COST
    )
    assert isinstance(f, SimFill)
    assert f.time == T0 + timedelta(minutes=2)
    assert (f.price, f.is_maker) == (D(100), True)
    assert f.commission == D(200) * D("0.0002")  # maker, spread/kayma yok


def test_limit_entry_window_and_short_side() -> None:
    late = bars([FLAT] * 20 + [("100", "101", "100", "100")])
    r = simulate_limit_entry(
        late,
        T0,
        Direction.SHORT,
        D(2),
        limit_price=D(100),
        window=timedelta(minutes=15),
        spec=SPEC,
        cost=COST,
    )
    assert isinstance(r, Rejected) and r.reason is RejectReason.NO_FILL


def test_maker_take_profit_exit() -> None:
    e = entry()
    b = bars([FLAT, ("100", "102", "100", "101"), ("101", "102.01", "101", "101")])
    ev = simulate_exit(
        b,
        e,
        Direction.LONG,
        stop_price=D(98),
        take_profit=D(102),
        deadline=T0 + timedelta(hours=1),
        spec=SPEC,
        cost=COST,
        maker_take_profit=True,
    )
    assert ev.reason is ExitReason.TAKE_PROFIT
    assert ev.fill.time == T0 + timedelta(minutes=2)  # 102'ye dokunmak yetmez, geçmeli
    assert (ev.fill.price, ev.fill.is_maker) == (D(102), True)
    assert ev.fill.commission == D(2) * D(102) * D("0.0002")


def test_intrabar_entry_ignores_tp_in_fill_bar_but_counts_stop() -> None:
    e = entry()
    params = {
        "stop_price": D(98),
        "take_profit": D(102),
        "deadline": T0 + timedelta(minutes=4),
        "spec": SPEC,
        "cost": zero_cost(),
        "entry_intrabar": True,
    }
    # Dolum mumunda TP görülse de kâr sayılmaz; sonraki mumlarda TP yoksa zaman aşımı.
    b = bars([FLAT, ("100", "103", "99.5", "100"), FLAT, FLAT, FLAT])
    ev = simulate_exit(b, e, Direction.LONG, **params)  # type: ignore[arg-type]
    assert ev.reason is ExitReason.TIMEOUT
    # Dolum mumunda stop görülürse stop seviyesinden çıkılır; TP de görüldüyse belirsiz.
    b2 = bars([FLAT, ("100", "103", "97", "100"), FLAT, FLAT, FLAT])
    ev2 = simulate_exit(b2, e, Direction.LONG, **params)  # type: ignore[arg-type]
    assert (ev2.reason, ev2.fill.price, ev2.ambiguous) == (ExitReason.STOP, D(98), True)
    # Bir sonraki mumda TP normal sayılır.
    b3 = bars([FLAT, FLAT, ("100", "103", "100", "100"), FLAT, FLAT])
    ev3 = simulate_exit(b3, e, Direction.LONG, **params)  # type: ignore[arg-type]
    assert ev3.reason is ExitReason.TAKE_PROFIT
