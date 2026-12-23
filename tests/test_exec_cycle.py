"""Integration tests for cycle.exec_place stop-bearing whole-share buys and fractional exits."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal

import pytest
from tests.test_exec_jobs import MID, NOSLEEP, PLACE, Env, alerted  # noqa: F401

from qt.execution import cycle


@pytest.fixture
def env(settings, db, db_conn):
    return Env(settings, db, db_conn)


@pytest.mark.db
def test_exec_place_rounds_stop_bearing_subshare_buy_to_one_and_arms_stop(
    env, alerted  # noqa: F811
):
    env.broker.equity = "9600"
    env.asset("INTU", "equity", bid="272.90", ask="273.10")
    env.asset("BKNG", "equity", bid="299.90", ask="300.10")
    env.asset("VTI", "etf", bid="249.90", ask="250.10")
    env.marks(INTU=(273.37, 4.0), BKNG=(300.0, 4.0), VTI=(250.0, 2.0))

    # INTU (standards, stop-bearing): $258 / $272.37 = 0.9472 -> rounds UP to 1 whole share
    p_intu = env.propose("INTU", "buy", "258.00", tier="standards")
    # BKNG (leaders, stop-bearing): $120 / $299.00 = 0.4013 < 0.5 -> rejected BLOCK_MIN_TRADE
    p_bkng = env.propose("BKNG", "buy", "120.00", tier="leaders")
    # VTI (supports, protected ETF): $100 / $249.50 = 0.4008 < 1 -> stays fractional
    p_vti = env.propose("VTI", "buy", "100.00", tier="supports")

    assert env.run(cycle.exec_place, PLACE, sleep=NOSLEEP) == "ok"

    statuses = dict(env.q("SELECT proposed_id, status FROM proposed_orders"))
    assert statuses == {p_intu: "submitted", p_bkng: "rejected", p_vti: "submitted"}

    notes = dict(env.q("SELECT proposed_id, rule_checks->>'exec' FROM proposed_orders"))
    assert notes[p_bkng] == "BLOCK_MIN_TRADE: stop-bearing equity < 1 whole share"

    by_sym = {o["symbol"]: o for o in env.broker.open_orders()}
    assert Decimal(by_sym["INTU"]["qty"]) == Decimal("1")
    assert Decimal(by_sym["VTI"]["qty"]) < Decimal("1")
    assert "BKNG" not in by_sym

    # Fill INTU's 1-share buy -> exec_fills books 1 whole share and arms a real DAY stop!
    intu_order = by_sym["INTU"]
    env.broker.fill(
        intu_order["id"], "1", "272.37", ts=datetime(2026, 3, 3, 14, 50, tzinfo=UTC)
    )
    assert env.run(cycle.exec_fills, MID) == "ok"
    intu_stops = [
        o for o in env.broker.open_orders() if o["symbol"] == "INTU" and o["type"] == "stop"
    ]
    assert len(intu_stops) == 1
    assert Decimal(intu_stops[0]["qty"]) == Decimal("1")
    assert alerted == []


@pytest.mark.db
def test_exec_place_fractional_sells_exit_full_held_qty(env, alerted):  # noqa: F811
    env.broker.equity = "9600"
    env.asset("VTI", "etf", bid="249.90", ask="250.10")
    env.asset("INTU", "equity", bid="271.90", ask="272.10")
    env.hold("VTI", "supports", qty="1.183097", entry=245.0, atr=2.0, cls="etf")
    env.hold("INTU", "standards", qty="0.947226825", entry=276.0, atr=4.0, cls="equity")
    env.marks(VTI=(250.0, 2.0), INTU=(272.0, 4.0))

    p_vti = env.propose(
        "VTI", "sell", "295.77", tier="supports", target_w=0.0, reason="EXIT_SIGNAL"
    )
    p_intu = env.propose(
        "INTU", "sell", "257.65", tier="standards", target_w=0.0, reason="EXIT_SIGNAL"
    )

    assert env.run(cycle.exec_place, PLACE, sleep=NOSLEEP) == "ok"
    statuses = dict(env.q("SELECT proposed_id, status FROM proposed_orders"))
    assert statuses == {p_vti: "submitted", p_intu: "submitted"}

    by_sym = {o["symbol"]: o for o in env.broker.open_orders() if o["side"] == "sell"}
    assert Decimal(by_sym["VTI"]["qty"]) == Decimal("1.183097")
    assert Decimal(by_sym["INTU"]["qty"]) == Decimal("0.947226825")
