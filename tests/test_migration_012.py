from datetime import UTC, datetime

import psycopg
import pytest

pytestmark = pytest.mark.db

T0 = datetime(2026, 11, 24, 21, 0, tzinfo=UTC)


def _cols(c, table):
    return {r[0] for r in c.execute(
        "SELECT column_name FROM information_schema.columns WHERE table_name = %s", (table,))}


def test_new_columns(db_conn):
    assert {"ticker", "asset_class", "entry_price", "entry_atr", "entry_date", "sessions_held",
            "days_held", "partial_taken", "low_c_runs"} <= _cols(db_conn, "positions")
    assert {"client_order_id", "kind", "order_type", "tif", "stop_price", "decision_price",
            "arrival_price", "slippage_arrival_bps", "filled_at", "run_id",
            "reject_reason"} <= _cols(db_conn, "orders")
    assert {"session", "run_id", "state", "bought_this_session"} <= _cols(db_conn, "engine_state")
    assert {"alpaca_activity_id", "order_id", "asset_id", "ts", "side", "qty",
            "price"} <= _cols(db_conn, "fills")


def _asset(c):
    return c.execute(
        "INSERT INTO assets (ticker, asset_class) VALUES ('SPY', 'etf') RETURNING asset_id"
    ).fetchone()[0]


def _order(c, aid, coid, kind="entry"):
    return c.execute(
        "INSERT INTO orders (asset_id, side, status, client_order_id, kind) "
        "VALUES (%s, 'buy', 'new', %s, %s) RETURNING order_id", (aid, coid, kind)).fetchone()[0]


def test_append_only(db_conn):
    aid = _asset(db_conn)
    oid = _order(db_conn, aid, "c1")
    db_conn.execute("INSERT INTO engine_state (session, run_id, state) "
                    "VALUES ('2026-11-24', 'r', '{}')")
    db_conn.execute(
        "INSERT INTO fills (alpaca_activity_id, order_id, asset_id, ts, side, qty, price) "
        "VALUES ('a1', %s, %s, %s, 'buy', 1, 10)", (oid, aid, T0))
    for table, upd in (("engine_state", "SET run_id = 'x'"), ("fills", "SET qty = 2")):
        for stmt in (f"UPDATE {table} {upd}", f"DELETE FROM {table}", f"TRUNCATE {table}"):
            with pytest.raises(psycopg.errors.InsufficientPrivilege, match="append-only"):
                db_conn.execute(stmt)
        assert db_conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 1


def test_orders_constraints(db_conn):
    aid = _asset(db_conn)
    _order(db_conn, aid, "dup")
    with pytest.raises(psycopg.errors.UniqueViolation):
        _order(db_conn, aid, "dup")
    with pytest.raises(psycopg.errors.CheckViolation):
        _order(db_conn, aid, "k2", kind="bogus")
    with pytest.raises(psycopg.errors.CheckViolation):
        db_conn.execute("INSERT INTO orders (asset_id, side, status) VALUES (%s, 'buy', 'bogus')",
                        (aid,))
    with pytest.raises(psycopg.errors.CheckViolation):
        db_conn.execute("INSERT INTO proposed_orders (run_id, asset_id, side, reason_code, status) "
                        "VALUES ('r', %s, 'buy', 'x', 'bogus')", (aid,))
