"""Unit tests for dual-mode core.broker."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from core.broker import (
    ACTIVE_BLACKLIST_STATUSES,
    Broker,
    InsufficientCashError,
    InvalidTradeTransitionError,
)
from core.config import Config
from core.data_manager import ensure_stock_record, get_connection, init_db


@pytest.fixture(params=["memory", "sqlite"])
def broker(request: pytest.FixtureRequest, isolated_config: Config, tmp_path: Path) -> Broker:
    if request.param == "memory":
        return Broker(config=isolated_config, db_path=None)
    db_file = init_db(tmp_path / "broker_test.db", config=isolated_config)
    return Broker(config=isolated_config, db_path=db_file)


def test_slots_blacklist_and_committed_cash(broker: Broker) -> None:
    assert broker.available_cash == pytest.approx(1_000_000.0)
    assert broker.committed_cash == 0.0
    assert broker.free_cash == pytest.approx(1_000_000.0)
    assert broker.available_slots() == 5

    # Submit 5 orders (4 APPROVED + 1 PENDING) -> fills all 5 slots
    for i, sid in enumerate(["2330", "2317", "2454", "2303", "2881"]):
        status = "PENDING" if i == 4 else "APPROVED"
        broker.submit_order(
            sid,
            "2026-11-19",
            100.0,
            1,
            92.0,
            status=status,
            valid_date="2026-11-20",
        )

    assert broker.available_slots() == 0
    assert broker.get_active_blacklist() == {"2330", "2317", "2454", "2303", "2881"}
    # 4 APPROVED orders * (100 * 1000 + max(20, 100000 * 0.000855)) = 4 * 100085.5
    assert broker.committed_cash == pytest.approx(4 * 100_085.5)
    assert broker.free_cash == pytest.approx(1_000_000.0 - 4 * 100_085.5)

    with pytest.raises(ValueError, match="No available portfolio slots"):
        broker.submit_order("2882", "2026-11-19", 50.0, 1, 46.0)


def test_duplicate_active_blacklist_rejected(broker: Broker) -> None:
    broker.submit_order("2330", "2026-11-19", 100.0, 1, 92.0, valid_date="2026-11-20")
    with pytest.raises(ValueError, match="active blacklist"):
        broker.submit_order("2330", "2026-11-19", 100.0, 1, 92.0, valid_date="2026-11-20")


def test_legacy_broken_expired_rows_ignored(isolated_config: Config, tmp_path: Path) -> None:
    db_file = init_db(tmp_path / "legacy.db", config=isolated_config)
    conn = get_connection(db_file, config=isolated_config)
    with conn:
        ensure_stock_record(conn, "1101", "台泥")
        ensure_stock_record(conn, "1102", "亞泥")
        conn.execute(
            """
            INSERT INTO trades (stock_id, status, trigger_date, trigger_close, order_lots, stop_loss_price, exit_reason)
            VALUES ('1101', 'BROKEN', '2026-10-01', 30.0, 1, NULL, '跌破關鍵支撐')
            """
        )
        conn.execute(
            """
            INSERT INTO trades (stock_id, status, trigger_date, trigger_close, order_lots, stop_loss_price, exit_reason)
            VALUES ('1102', 'EXPIRED', '2026-10-02', 40.0, 2, NULL, 'QUANT_SYSTEM_MIGRATION')
            """
        )
    conn.close()

    b = Broker(config=isolated_config, db_path=db_file)
    assert b.available_slots() == 5
    assert b.get_active_blacklist() == set()
    assert b.committed_cash == 0.0
    assert b.total_equity() == pytest.approx(1_000_000.0)


def test_min_broker_fee_and_itemized_costs(isolated_config: Config) -> None:
    b_floor = Broker(config=isolated_config, min_broker_fee=20.0)
    # Small notional: round(15.0 * 1.001, 2) = 15.01 * 1000 = 15,010; 15010 * 0.000855 = 12.83 -> floored to 20.0
    buy_small = b_floor.compute_buy_cost(15.0, 1)
    assert buy_small.exec_price == pytest.approx(15.01)
    assert buy_small.commission == pytest.approx(20.0)
    assert buy_small.tax == 0.0
    assert buy_small.slippage_cost == pytest.approx(10.0)
    assert buy_small.total_cost == pytest.approx(15_010.0 + 20.0)

    # Large notional: 200.0 * 1.001 = 200.20 * 1000 = 200,200; 200200 * 0.000855 = 171.171 > 20.0
    buy_large = b_floor.compute_buy_cost(200.0, 1)
    assert buy_large.commission == pytest.approx(200_200.0 * 0.000855)

    sell_small = b_floor.compute_sell_proceeds(15.0, 1)
    assert sell_small.exec_price == pytest.approx(14.98)
    assert sell_small.commission == pytest.approx(20.0)
    assert sell_small.tax == pytest.approx(14_980.0 * 0.003)
    assert sell_small.fee_and_tax == pytest.approx(20.0 + 14_980.0 * 0.003)


def test_pi_parity_exact_pnl_when_min_fee_zero(isolated_config: Config) -> None:
    """Reproduce live Pi trade id=234 (entry=284.78, exit=258.24, lots=1) when MIN_BROKER_FEE=0."""
    b = Broker(config=isolated_config, min_broker_fee=0.0)
    order = b.submit_order("6715", "2026-11-18", 284.5, 1, 260.0, valid_date="2026-11-19")
    b.transition_trade(
        order["id"], "HOLDING", date="2026-11-19", price=284.78, apply_slippage=False
    )
    closed = b.transition_trade(
        order["id"],
        "CLOSED",
        date="2026-11-20",
        price=258.24,
        apply_slippage=False,
        exit_reason="STOP_LOSS",
        holding_days=2,
    )
    assert closed["gross_pnl"] == pytest.approx(-26_540.0)
    assert closed["fee_and_tax"] == pytest.approx(1_239.0021, abs=1e-4)
    assert closed["net_pnl"] == pytest.approx(-27_779.0021, abs=1e-4)
    assert closed["return_pct"] == pytest.approx(-9.746215, abs=1e-4)
    assert closed["commission"] == pytest.approx(284_780 * 0.000855 + 258_240 * 0.000855)
    assert closed["tax"] == pytest.approx(258_240 * 0.003)


def test_fsm_transitions_and_insufficient_cash(broker: Broker) -> None:
    o1 = broker.submit_order(
        "2330", "2026-11-18", 100.0, 1, 92.0, status="PENDING", valid_date="2026-11-19"
    )
    o1 = broker.transition_trade(o1["id"], "APPROVED", date="2026-11-18")
    o1 = broker.transition_trade(o1["id"], "WAITING_PULLBACK", date="2026-11-19", ref_price=102.0)
    o1 = broker.transition_trade(o1["id"], "HOLDING", date="2026-11-19", price=103.0)
    assert o1["status"] == "HOLDING"
    assert o1["entry_price"] == pytest.approx(103.10)

    o1 = broker.update_holding_metrics(
        o1["id"], peak_price=110.0, is_breakeven_active=True, holding_days=3
    )
    assert o1["peak_price"] == 110.0
    assert o1["is_breakeven_active"] == 1

    o1 = broker.transition_trade(
        o1["id"], "CLOSED", date="2026-11-22", price=110.0, exit_reason="TRAILING_STOP", holding_days=4
    )
    assert o1["status"] == "CLOSED"
    assert broker.available_slots() == 5
    assert "2330" not in broker.get_active_blacklist()

    # Terminal state cannot transition
    with pytest.raises(InvalidTradeTransitionError):
        broker.transition_trade(o1["id"], "HOLDING", date="2026-11-23", price=100.0)

    # Unaffordable initial submission is rejected immediately at submit_order
    with pytest.raises(InsufficientCashError):
        broker.submit_order("2454", "2026-11-23", 100.0, 20, 92.0, valid_date="2026-11-24")

    # Insufficient cash at fill time via upward gap fill (entry_price > ref_price)
    gap_order = broker.submit_order(
        "2454", "2026-11-23", 100.0, 9, 92.0, valid_date="2026-11-24"
    )
    avail_before = broker.available_cash
    with pytest.raises(InsufficientCashError):
        broker.transition_trade(gap_order["id"], "HOLDING", date="2026-11-24", price=120.0)
    assert broker.available_cash == pytest.approx(avail_before)
    assert broker.get_trade(gap_order["id"])["status"] == "APPROVED"


def test_expire_pending_orders_releases_cash_and_slots(broker: Broker) -> None:
    o1 = broker.submit_order("2330", "2026-11-19", 100.0, 2, 92.0, valid_date="2026-11-20")
    o2 = broker.submit_order("2317", "2026-11-19", 60.0, 3, 55.0, valid_date="2026-11-20")
    broker.transition_trade(o2["id"], "WAITING_PULLBACK", date="2026-11-20")

    assert broker.available_slots() == 3
    assert broker.committed_cash > 0.0

    # Intraday before close on valid_date=2026-11-20 -> NOT expired yet
    assert broker.expire_pending_orders("2026-11-20", end_of_day=False) == []
    assert broker.available_slots() == 3

    # At t+1 close -> both expire to SKIPPED and immediately release cash + slots
    expired = broker.expire_pending_orders("2026-11-20", end_of_day=True)
    assert len(expired) == 2
    reasons = {t["stock_id"]: t["exit_reason"] for t in expired}
    assert reasons == {"2330": "EXPIRED_UNFILLED", "2317": "PULLBACK_TIMEOUT"}
    assert broker.available_slots() == 5
    assert broker.committed_cash == 0.0
    assert broker.free_cash == pytest.approx(broker.available_cash)
    assert broker.get_active_blacklist() == set()


def test_record_equity_curve_tracking(broker: Broker) -> None:
    o = broker.submit_order("2330", "2026-11-18", 100.0, 1, 92.0, valid_date="2026-11-19")
    broker.transition_trade(o["id"], "HOLDING", date="2026-11-19", price=100.0)

    eq1 = broker.record_equity("2026-11-19", {"2330": 105.0})
    assert eq1["holding_market_value"] == pytest.approx(105_000.0)
    assert eq1["total_equity"] == pytest.approx(broker.available_cash + 105_000.0)
    assert eq1["drawdown_pct"] == pytest.approx(0.0)

    # Missing quote falls back to entry_price; lower price records drawdown < 0
    eq2 = broker.record_equity("2026-11-20", {"2330": 95.0})
    assert eq2["drawdown_pct"] < 0.0

    eq_fallback = broker.record_equity("2026-11-21", {})
    assert eq_fallback["holding_market_value"] == pytest.approx(100.10 * 1000.0)
    assert len(broker.equity_curve) == 3


def test_expire_pending_orders_without_valid_date_respects_end_of_day(broker: Broker) -> None:
    """Challenge 1: orders lacking valid_date/last_check_date must NOT expire before t+1 close."""
    o1 = broker.submit_order("2330", "2026-11-23", 100.0, 1, 92.0, valid_date=None)
    o2 = broker.submit_order("2317", "2026-11-23", 60.0, 1, 55.0, valid_date=None)
    broker.transition_trade(o2["id"], "WAITING_PULLBACK", date="2026-11-24")

    # Signal day EOD and t+1 intraday (end_of_day=False) must preserve both orders
    assert broker.expire_pending_orders("2026-11-23", end_of_day=True) == []
    assert broker.expire_pending_orders("2026-11-24", end_of_day=False) == []
    assert broker.available_slots() == 3
    assert broker.committed_cash > 0.0

    # At t+1 EOD (end_of_day=True), both expire cleanly and release slots + cash
    expired = broker.expire_pending_orders("2026-11-24", end_of_day=True)
    assert {t["id"] for t in expired} == {o1["id"], o2["id"]}
    assert broker.available_slots() == 5
    assert broker.committed_cash == 0.0


def test_transition_trade_rejects_protected_updates(broker: Broker) -> None:
    """Challenge 2: **updates cannot override protected FSM/identity/accounting fields."""
    o = broker.submit_order("2330", "2026-11-19", 100.0, 1, 92.0, valid_date="2026-11-20")
    for field, val in (
        ("status", "HOLDING"),
        ("id", 999),
        ("stock_id", "9999"),
        ("gross_pnl", 12345.0),
        ("net_pnl", 12345.0),
        ("fee_and_tax", 0.0),
        ("return_pct", 99.0),
        ("order_lots", 50),
        ("trigger_date", "2020-01-01"),
        ("trigger_close", 1.0),
        ("status_updated_at", "2020-01-01 00:00:00"),
    ):
        with pytest.raises(ValueError, match="protected trade fields"):
            broker.transition_trade(o["id"], "SKIPPED", date="2026-11-20", **{field: val})

    # Order remained untouched in APPROVED state
    after = broker.get_trade(o["id"])
    assert after is not None
    assert after["status"] == "APPROVED"
    assert broker.available_slots() == 4


def test_slippage_cost_parity_across_memory_and_reopened_sqlite_subcent(
    isolated_config: Config, tmp_path: Path
) -> None:
    """Challenge 3: sub-cent entry prices produce identical slippage_cost in memory and reopened sqlite."""
    mem = Broker(config=isolated_config, db_path=None)
    o_mem = mem.submit_order("2330", "2026-11-18", 100.125, 1, 92.0, valid_date="2026-11-19")
    mem.transition_trade(o_mem["id"], "HOLDING", date="2026-11-19", price=100.125)
    c_mem = mem.transition_trade(o_mem["id"], "CLOSED", date="2026-11-20", price=105.125)

    db_file = init_db(tmp_path / "reopen_slip.db", config=isolated_config)
    sq1 = Broker(config=isolated_config, db_path=db_file)
    o_sq = sq1.submit_order("2330", "2026-11-18", 100.125, 1, 92.0, valid_date="2026-11-19")
    sq1.transition_trade(o_sq["id"], "HOLDING", date="2026-11-19", price=100.125)

    # Reopen sqlite Broker (fresh _trade_meta) before closing trade
    sq2 = Broker(config=isolated_config, db_path=db_file)
    c_sq = sq2.transition_trade(o_sq["id"], "CLOSED", date="2026-11-20", price=105.125)

    assert c_sq["slippage_pts"] == pytest.approx(c_mem["slippage_pts"], abs=1e-9)
    assert c_sq["slippage_cost"] == pytest.approx(c_mem["slippage_cost"], abs=1e-9)
    assert c_sq["commission"] == pytest.approx(c_mem["commission"], abs=1e-9)
    assert c_sq["tax"] == pytest.approx(c_mem["tax"], abs=1e-9)
    assert c_sq["net_pnl"] == pytest.approx(c_mem["net_pnl"], abs=1e-9)
    assert sq2.available_cash == pytest.approx(mem.available_cash, abs=1e-9)


def test_broker_rejects_colon_memory_honors_empty_db_capital_and_avoids_unneeded_ddl(
    isolated_config: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Challenge 4 & Auditor Caveat 2: reject ':memory:', honor initial_capital when trades=0, skip DDL on valid DB."""
    with pytest.raises(ValueError, match="db_path=None"):
        Broker(config=isolated_config, db_path=":memory:")

    # Existing empty DB after init_db honors explicit initial_capital
    db_file = init_db(tmp_path / "cap_test.db", config=isolated_config)
    b1 = Broker(config=isolated_config, db_path=db_file, initial_capital=500_000.0)
    assert b1.initial_capital == pytest.approx(500_000.0)
    assert b1.available_cash == pytest.approx(500_000.0)

    # Once a trade exists, opening with a different initial_capital must NOT overwrite DB account
    b1.submit_order("2330", "2026-11-19", 100.0, 1, 92.0, valid_date="2026-11-20")
    b2 = Broker(config=isolated_config, db_path=db_file, initial_capital=250_000.0)
    assert b2.initial_capital == pytest.approx(500_000.0)
    assert b2.available_cash == pytest.approx(500_000.0)

    # Opening an already-initialized DB without missing tables must NOT invoke init_db
    def forbid_init_db(*args, **kwargs):
        raise AssertionError("init_db should not be called on an initialized DB")

    monkeypatch.setattr("core.broker.init_db", forbid_init_db)
    b_ro = Broker(config=isolated_config, db_path=db_file)
    assert b_ro.available_slots() == 4
    assert b_ro.get_active_blacklist() == {"2330"}


def test_broker_rejects_invalid_price_and_lots_everywhere(broker: Broker) -> None:
    invalid_lots_type = [True, False, 1.5, 1.0, "1", None]
    invalid_lots_value = [0, -1, -5]
    invalid_prices_type = [True, False, "100.0", None]
    invalid_prices_value = [0.0, -10.0, float("nan"), float("inf"), float("-inf")]

    for fn in (broker.compute_buy_cost, broker.compute_sell_proceeds):
        for bad_lots in invalid_lots_type:
            with pytest.raises(TypeError):
                fn(100.0, bad_lots)  # type: ignore[arg-type]
        for bad_lots in invalid_lots_value:
            with pytest.raises(ValueError):
                fn(100.0, bad_lots)
        for bad_price in invalid_prices_type:
            with pytest.raises(TypeError):
                fn(bad_price, 1)  # type: ignore[arg-type]
        for bad_price in invalid_prices_value:
            with pytest.raises(ValueError):
                fn(bad_price, 1)

    for bad_lots in invalid_lots_type:
        with pytest.raises(TypeError):
            broker.submit_order("2330", "2026-11-19", 100.0, bad_lots, 92.0)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            broker.approve_order("2330", bad_lots, 100.0, 92.0)  # type: ignore[arg-type]

    for bad_lots in invalid_lots_value:
        with pytest.raises(ValueError):
            broker.submit_order("2330", "2026-11-19", 100.0, bad_lots, 92.0)
        with pytest.raises(ValueError):
            broker.approve_order("2330", bad_lots, 100.0, 92.0)

    for bad_price in invalid_prices_type:
        with pytest.raises(TypeError):
            broker.submit_order("2330", "2026-11-19", bad_price, 1, 92.0)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            broker.approve_order("2330", 1, bad_price, 92.0)  # type: ignore[arg-type]

    for bad_price in invalid_prices_value:
        with pytest.raises(ValueError):
            broker.submit_order("2330", "2026-11-19", bad_price, 1, 92.0)
        with pytest.raises(ValueError):
            broker.approve_order("2330", 1, bad_price, 92.0)
        with pytest.raises(ValueError):
            broker.submit_order("2330", "2026-11-19", 100.0, 1, 92.0, ref_price=bad_price)

    # Also validate fill/close prices in transition_trade
    order = broker.approve_order("2330", 1, 100.0, 92.0, valid_date="2026-11-20")
    for bad_price in (0.0, -5.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            broker.transition_trade(order["id"], "HOLDING", date="2026-11-20", price=bad_price)
    broker.transition_trade(order["id"], "HOLDING", date="2026-11-20", price=100.0)
    for bad_price in (0.0, -5.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            broker.transition_trade(order["id"], "CLOSED", date="2026-11-21", price=bad_price)


def test_free_cash_enforcement_on_submit_approve_and_pending_transition(
    isolated_config: Config, tmp_path: Path
) -> None:
    for db_target in (None, init_db(tmp_path / "free_cash.db", config=isolated_config)):
        b = Broker(config=isolated_config, db_path=db_target, initial_capital=200_000.0)
        # First order commits ~155,132.53, leaving free_cash < 50,000
        b.approve_order("2330", 1, 155.0, 145.0, valid_date="2026-11-20")
        assert b.free_cash < 50_000.0
        committed_before = b.committed_cash

        # Second order within available_cash (200k) but exceeding free_cash must fail ValueError/InsufficientCashError
        with pytest.raises(InsufficientCashError):
            b.approve_order("2317", 1, 100.0, 92.0, valid_date="2026-11-20")
        with pytest.raises(ValueError):
            b.submit_order("2454", "2026-11-19", 100.0, 1, 92.0, valid_date="2026-11-20")

        assert b.available_cash == pytest.approx(200_000.0)
        assert b.committed_cash == pytest.approx(committed_before)
        assert b.free_cash >= 0.0
        assert b.available_slots() == 4

        # PENDING order that becomes unaffordable due to free_cash cannot transition to APPROVED
        p = b.submit_order(
            "2303", "2026-11-19", 40.0, 1, 36.0, status="PENDING", valid_date="2026-11-20"
        )
        # Consume remaining free_cash with an affordable 35.0 order
        b.approve_order("2881", 1, 35.0, 31.0, valid_date="2026-11-20")
        assert b.free_cash < 10_000.0
        with pytest.raises(InsufficientCashError):
            b.transition_trade(p["id"], "APPROVED", date="2026-11-19")
        assert b.get_trade(p["id"])["status"] == "PENDING"


def test_waiting_pullback_ref_price_cash_sufficiency(
    isolated_config: Config, tmp_path: Path
) -> None:
    """Challenger 2 Finding A: WAITING_PULLBACK must enforce incremental free_cash on ref_price increases."""
    for idx, db_target in enumerate(
        (None, init_db(tmp_path / "pullback_cash.db", config=isolated_config))
    ):
        b = Broker(
            config=isolated_config,
            db_path=db_target,
            initial_capital=200_000.0,
            min_broker_fee=20.0,
        )
        o1 = b.approve_order("2330", 1, 100.0, 92.0, valid_date="2026-11-20")
        o2 = b.approve_order("2317", 1, 90.0, 82.0, valid_date="2026-11-20")
        # 100,085.50 + 90,076.95 = 190,162.45 committed; free_cash = 9,837.55
        committed_before = b.committed_cash
        free_before = b.free_cash
        assert committed_before == pytest.approx(190_162.45)
        assert free_before == pytest.approx(9_837.55)

        # Increase ref_price beyond free_cash -> InsufficientCashError with zero state mutation
        with pytest.raises(InsufficientCashError):
            b.transition_trade(o1["id"], "WAITING_PULLBACK", date="2026-11-20", ref_price=150.0)
        o1_after_fail = b.get_trade(o1["id"])
        assert o1_after_fail is not None
        assert o1_after_fail["status"] == "APPROVED"
        assert o1_after_fail["ref_price"] == pytest.approx(100.0)
        assert b.committed_cash == pytest.approx(committed_before)
        assert b.free_cash == pytest.approx(free_before)

        # Increase ref_price within free_cash (100 -> 105, delta = 5,004.275 <= 9,837.55) -> succeeds
        o1_updated = b.transition_trade(
            o1["id"], "WAITING_PULLBACK", date="2026-11-20", ref_price=105.0
        )
        assert o1_updated["status"] == "WAITING_PULLBACK"
        assert o1_updated["ref_price"] == pytest.approx(105.0)
        expected_committed = 105_089.775 + 90_076.95
        assert b.committed_cash == pytest.approx(expected_committed)
        assert b.free_cash == pytest.approx(200_000.0 - expected_committed)

        # Exact-zero free_cash edge cases: ref_price=None and lowered ref_price succeed; higher fails
        db_zero = (
            None
            if db_target is None
            else init_db(tmp_path / f"pullback_zero_{idx}.db", config=isolated_config)
        )
        b_zero = Broker(
            config=isolated_config,
            db_path=db_zero,
            initial_capital=190_162.45,
            min_broker_fee=20.0,
        )
        z1 = b_zero.approve_order("2330", 1, 100.0, 92.0, valid_date="2026-11-20")
        z2 = b_zero.approve_order("2317", 1, 90.0, 82.0, valid_date="2026-11-20")
        assert b_zero.free_cash == pytest.approx(0.0)

        with pytest.raises(InsufficientCashError):
            b_zero.transition_trade(z1["id"], "WAITING_PULLBACK", date="2026-11-20", ref_price=101.0)
        z1_after = b_zero.get_trade(z1["id"])
        assert z1_after is not None
        assert z1_after["status"] == "APPROVED"

        # ref_price=None when free_cash == 0.0 succeeds cleanly
        z2_none = b_zero.transition_trade(z2["id"], "WAITING_PULLBACK", date="2026-11-20")
        assert z2_none["status"] == "WAITING_PULLBACK"
        assert z2_none["ref_price"] == pytest.approx(90.0)
        assert b_zero.free_cash == pytest.approx(0.0)

        # Decreasing ref_price when free_cash == 0.0 succeeds and releases committed_cash
        z1_lower = b_zero.transition_trade(
            z1["id"], "WAITING_PULLBACK", date="2026-11-20", ref_price=80.0
        )
        assert z1_lower["status"] == "WAITING_PULLBACK"
        assert z1_lower["ref_price"] == pytest.approx(80.0)
        assert b_zero.committed_cash == pytest.approx(80_068.40 + 90_076.95)
        assert b_zero.free_cash == pytest.approx(190_162.45 - (80_068.40 + 90_076.95))

        # Suppress unused variable warning for o2
        assert o2["status"] == "APPROVED"
