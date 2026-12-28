import math
from datetime import date
from decimal import Decimal

import pytest

from qt.common import alerts
from qt.execution.reconcile import reconcile
from qt.rules.types import Position

S = date(2026, 3, 9)


def _asset(c, ticker, cls="etf"):
    return c.execute(
        "INSERT INTO assets (ticker, asset_class) VALUES (%s, %s) RETURNING asset_id", (ticker, cls)
    ).fetchone()[0]


def _pos(aid, ticker="SPY", qty=10.0, cls="etf"):
    return Position(asset_id=aid, ticker=ticker, asset_class=cls, tier="core", qty=qty,
                    entry_date=date(2026, 3, 2), entry_price=500.0, entry_atr=7.0,
                    peak_price=510.0, sessions_held=4)  # fmt: skip


def _bp(sym, qty, px="100", cls="us_equity"):
    return {"symbol": sym, "qty": qty, "avg_entry_price": px, "asset_class": cls}


@pytest.fixture
def alerted(monkeypatch):
    got = []
    monkeypatch.setattr(alerts, "alert", lambda sev, ev, t, b="": got.append((sev, ev)) or True)
    return got


def _run(db_conn, bps, dbp, atr=None):
    return reconcile(db_conn, bps, dbp, session=S, run_id="r", atr_now=atr or {}, tol=1e-6)


def _events(c):
    return c.execute("SELECT details FROM risk_events WHERE type='reconcile_diff'").fetchall()


@pytest.mark.db
def test_empty_diff_writes_nothing(db_conn, alerted):
    a = _asset(db_conn, "SPY")
    p = {a: _pos(a)}
    synced, qty, diff = _run(db_conn, [_bp("SPY", "10")], p)
    assert diff.empty and synced == p and qty == {a: Decimal("10")}
    assert _events(db_conn) == [] and alerted == []


@pytest.mark.db
def test_missing_position_removed(db_conn, alerted):
    a = _asset(db_conn, "SPY")
    synced, qty, diff = _run(db_conn, [], {a: _pos(a)})
    assert synced == {} and qty == {} and diff.removed == [a]
    ev = _events(db_conn)
    assert len(ev) == 1 and ev[0][0]["diff"]["removed"] == [a]


@pytest.mark.db
def test_extra_position_unknown_tier_and_alert(db_conn, alerted):
    a = _asset(db_conn, "QQQ")
    synced, qty, diff = _run(db_conn, [_bp("QQQ", "3.5", "400.5")], {}, atr={a: 6.0})
    p = synced[a]
    assert (p.tier, p.qty, p.entry_price, p.entry_atr, p.entry_date, p.peak_price) == (
        "unknown", 3.5, 400.5, 6.0, S, 400.5)  # fmt: skip
    assert diff.added == [a] and qty == {a: Decimal("3.5")}
    assert ("critical", "reconcile_unknown_position") in alerted
    assert len(_events(db_conn)) == 1


@pytest.mark.db
def test_extra_without_atr_is_nan(db_conn, alerted):
    a = _asset(db_conn, "QQQ")
    synced, _, _ = _run(db_conn, [_bp("QQQ", "1")], {})
    assert math.isnan(synced[a].entry_atr)


@pytest.mark.db
def test_qty_change_keeps_db_fields(db_conn, alerted):
    a = _asset(db_conn, "SPY")
    old = _pos(a)
    synced, qty, diff = _run(db_conn, [_bp("SPY", "7.25")], {a: old})
    assert synced[a].qty == 7.25 and synced[a].tier == "core" and synced[a].sessions_held == 4
    assert diff.changed == [(a, Decimal("10.0"), Decimal("7.25"))] and qty[a] == Decimal("7.25")
    assert len(_events(db_conn)) == 1 and alerted == []
    # within tolerance: no diff
    assert _run(db_conn, [_bp("SPY", "10.0000001")], {a: old})[2].empty


@pytest.mark.db
def test_zero_qty_removes(db_conn, alerted):
    a = _asset(db_conn, "SPY")
    synced, _, diff = _run(db_conn, [_bp("SPY", "0")], {a: _pos(a)})
    assert synced == {} and diff.removed == [a]


@pytest.mark.db
def test_crypto_symbol_normalised(db_conn, alerted):
    a = _asset(db_conn, "BTC/USD", "crypto")
    old = _pos(a, "BTC/USD", 0.5, "crypto")
    synced, qty, diff = _run(db_conn, [_bp("BTCUSD", "0.5", cls="crypto")], {a: old})
    assert diff.empty and synced == {a: old} and qty[a] == Decimal("0.5")
    # extra crypto keeps the DB ticker
    _, _, d2 = _run(db_conn, [_bp("BTCUSD", "0.5", cls="crypto")], {})
    assert d2.added == [a]


@pytest.mark.db
def test_unknown_symbol(db_conn, alerted):
    synced, qty, diff = _run(db_conn, [_bp("ZZZZ", "5")], {})
    assert synced == {} and diff.unknown_symbols == ["ZZZZ"] and not diff.empty
    assert ("critical", "reconcile_unknown_symbol") in alerted
    assert _events(db_conn)[0][0]["diff"]["unknown_symbols"] == ["ZZZZ"]


@pytest.mark.db
def test_instant_fill_inherits_tier_without_unknown_alert(db_conn, alerted):
    a = _asset(db_conn, "SHY")
    db_conn.execute(
        "INSERT INTO runs (run_id, stage, profile, config_hash, git_sha, status) "
        "VALUES ('r-prop', 'rules_daily', 'paper', 'h', 'g', 'ok')"
    )
    pid = db_conn.execute(
        "INSERT INTO proposed_orders (run_id, asset_id, side, target_w, delta_notional, tier, "
        "reason_code) VALUES ('r-prop', %s, 'buy', 0.05, 500, 'supports', 'REBAL') "
        "RETURNING proposed_id",
        (a,),
    ).fetchone()[0]
    db_conn.execute(
        "INSERT INTO orders (alpaca_id, proposed_id, asset_id, side, qty, submitted_at, status, "
        "client_order_id, kind, order_type, tif, run_id) "
        "VALUES ('00000000-0000-0000-0000-000000000001', %s, %s, 'buy', 6, now(), 'new', "
        "'qt-1-entry-0', 'entry', 'limit', 'day', 'r-prop')",
        (pid, a),
    )
    synced, qty, diff = _run(db_conn, [_bp("SHY", "6", "82.5")], {}, atr={a: 0.4})
    assert synced[a].tier == "supports"
    assert synced[a].qty == 6.0
    assert diff.added == [a]
    assert alerted == []
