import json
from datetime import date
from decimal import Decimal

import pytest

from qt.common.calendar import TradingCalendar
from qt.execution import book as bk
from qt.rules.types import EngineState, Mode, Position

CAL = TradingCalendar()


def _state():
    return EngineState(
        mode=Mode.OPPORTUNITY, mode_since=date(2026, 3, 2), risk_off_calm_days=2,
        opportunity_day=3, anchor_fail_weeks={5: 1, 9: 2}, anchors=(5, 9),
        supports_read="reflation", supports_set="goldilocks",
        exits_only_next=True, manual_reset_required=True,
        last_cycle=date(2026, 3, 6),
    )  # fmt: skip


def _pos(aid=1, **kw):
    d = dict(asset_id=aid, ticker="SPY", asset_class="etf", tier="core", qty=1.5,
             entry_date=date(2026, 3, 2), entry_price=500.25, entry_atr=7.5, peak_price=510.0,
             sessions_held=2, days_held=4, partial_taken=True, low_c_runs=1)  # fmt: skip
    d.update(kw)
    return Position(**d)


def _asset(c, ticker="SPY", cls="etf"):
    return c.execute(
        "INSERT INTO assets (ticker, asset_class) VALUES (%s, %s) RETURNING asset_id", (ticker, cls)
    ).fetchone()[0]


def test_state_json_round_trip():
    s = _state()
    assert bk.state_from_json(json.loads(json.dumps(bk.state_to_json(s)))) == s
    assert bk.state_from_json(bk.state_to_json(EngineState())) == EngineState()


@pytest.mark.db
def test_state_newest_wins_and_bought_scoping(db_conn):
    assert bk.load_state(db_conn) == (EngineState(), frozenset(), None)
    d1, d2 = date(2026, 3, 2), date(2026, 3, 3)
    bk.save_state(db_conn, d1, "r1", EngineState(opportunity_day=1), frozenset({1}))
    bk.save_state(db_conn, d2, "r2", EngineState(opportunity_day=2), frozenset({2}))
    bk.save_state(db_conn, d2, "r3", _state(), frozenset({2, 3}))
    st, bought, sess = bk.load_state(db_conn, d2)
    assert (st, bought, sess) == (_state(), frozenset({2, 3}), d2)
    assert bk.load_state(db_conn, date(2026, 3, 4))[1] == frozenset()
    assert bk.load_state(db_conn)[1] == frozenset()


@pytest.mark.db
def test_positions_round_trip_events_and_deletes(db_conn):
    a, b = _asset(db_conn), _asset(db_conn, "BTC/USD", "crypto")
    p1, p2 = _pos(a), _pos(b, ticker="BTC/USD", asset_class="crypto", qty=0.1)
    bk.save_positions(db_conn, {a: p1, b: p2}, {b: Decimal("0.123456789012")}, "r1", "fill")
    got = bk.load_positions(db_conn)
    assert got[a] == p1
    assert got[b].qty == pytest.approx(0.123456789012, abs=0)
    n = lambda: db_conn.execute(  # noqa: E731
        "SELECT count(*) FROM risk_events WHERE type='position_change'"
    ).fetchone()[0]
    assert n() == 2
    # unchanged: no write, no event
    bk.save_positions(db_conn, got, {b: Decimal("0.123456789012")}, "r2", "noop")
    assert n() == 2
    # change one, delete the other
    bk.save_positions(db_conn, {a: _pos(a, sessions_held=3)}, None, "r3", "daily")
    assert n() == 4
    assert set(bk.load_positions(db_conn)) == {a}
    ev = db_conn.execute("SELECT details FROM risk_events WHERE run_id='r3' ORDER BY id").fetchall()
    assert ev[0][0]["before"]["sessions_held"] == 2 and ev[0][0]["after"]["sessions_held"] == 3
    assert ev[1][0]["after"] is None and ev[1][0]["before"]["qty"] == "0.123456789012"


@pytest.mark.db
def test_nan_atr_is_stable(db_conn):
    a = _asset(db_conn)
    p = _pos(a, entry_atr=float("nan"))
    bk.save_positions(db_conn, {a: p}, None, "r1", "x")
    bk.save_positions(db_conn, bk.load_positions(db_conn), None, "r2", "x")
    assert db_conn.execute("SELECT count(*) FROM risk_events").fetchone()[0] == 1


def test_advance_sessions():
    p = {1: _pos(1)}
    fri, mon, tue, wed = date(2026, 3, 6), date(2026, 3, 9), date(2026, 3, 10), date(2026, 3, 11)
    one = bk.advance_sessions(p, mon, tue, CAL)[1]
    assert (one.sessions_held, one.days_held) == (3, 5)
    wk = bk.advance_sessions(p, fri, mon, CAL)[1]  # weekend gap = 1 session, 3 days
    assert (wk.sessions_held, wk.days_held) == (3, 7)
    miss = bk.advance_sessions(p, mon, wed, CAL)[1]  # missed Tuesday
    assert (miss.sessions_held, miss.days_held) == (4, 6)
    same = bk.advance_sessions(p, mon, mon, CAL)[1]
    assert same == p[1]
    assert bk.advance_sessions(p, None, mon, CAL) == p


@pytest.mark.db
def test_load_book(db_conn):
    p = {1: _pos(1)}
    b = bk.load_book(db_conn, 100.0, p, 1000.0, date(2026, 3, 9))
    assert (b.peak_nav, b.prev_nav, b.cash, b.positions) == (1000.0, 1000.0, 100.0, p)
    for d, nav in [(date(2026, 3, 5), 1200), (date(2026, 3, 6), 1100), (date(2026, 3, 9), 900)]:
        db_conn.execute(
            "INSERT INTO portfolio_daily (date, nav, cash) VALUES (%s, %s, 0)", (d, nav)
        )
    b = bk.load_book(db_conn, 100.0, p, 1000.0, date(2026, 3, 9))
    assert (b.peak_nav, b.prev_nav) == (1200.0, 1100.0)


@pytest.mark.db
def test_load_book_respects_epoch_start(db_conn):
    p = {1: _pos(1)}
    for d, nav in [
        (date(2026, 12, 24), 10005.09),
        (date(2026, 12, 28), 1000.00),
        (date(2026, 12, 29), 1015.00),
    ]:
        db_conn.execute(
            "INSERT INTO portfolio_daily (date, nav, cash) VALUES (%s, %s, 0)", (d, nav)
        )
    # Day 1 of new $1k epoch ignores pre-epoch $10,005.09 peak & prev_nav
    b_day1 = bk.load_book(
        db_conn, 1000.0, {}, 1000.0, date(2026, 12, 28), epoch_start=date(2026, 12, 28)
    )
    assert (b_day1.peak_nav, b_day1.prev_nav) == (1000.0, 1000.0)
    # Day 2 tracks peak & prev strictly within the new epoch
    b_day2 = bk.load_book(
        db_conn, 150.0, p, 1010.0, date(2026, 12, 30), epoch_start=date(2026, 12, 28)
    )
    assert (b_day2.peak_nav, b_day2.prev_nav) == (1015.0, 1015.0)
