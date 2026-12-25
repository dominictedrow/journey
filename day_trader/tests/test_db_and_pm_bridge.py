"""Tests for dt schema DDL, append-only triggers, and strict PIT pm_bridge queries."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import psycopg
import pytest

from dt.common.paths import MIGRATIONS_DIR
from dt.db.conn import build_conninfo, connect, connect_readonly, is_db_reachable
from dt.db.migrate import apply_migrations, list_migration_files
from dt.db.pm_bridge import (
    encode_news_digest_embedding,
    fetch_news_digests_pit,
    fetch_polymarket_pit,
    fetch_regime_and_macro_pit,
    fetch_sp500_priors_pit,
)


class _RecordingCursor:
    def __init__(self, responses: list[list[tuple[Any, ...]]]) -> None:
        self._responses = list(responses)
        self.executed: list[tuple[str, Any]] = []
        self._current: list[tuple[Any, ...]] = []

    def __enter__(self) -> _RecordingCursor:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def execute(self, query: Any, params: Any = None) -> None:
        # Render psycopg.sql.Composed into a readable SQL string for inspection
        rendered = query.as_string(None) if hasattr(query, "as_string") else str(query)
        self.executed.append((rendered, params))
        self._current = self._responses.pop(0) if self._responses else []

    def fetchone(self) -> tuple[Any, ...] | None:
        return self._current[0] if self._current else None

    def fetchall(self) -> list[tuple[Any, ...]]:
        return list(self._current)


class _RecordingConn:
    def __init__(self, responses: list[list[tuple[Any, ...]]]) -> None:
        self.cursor_obj = _RecordingCursor(responses)

    def cursor(self) -> _RecordingCursor:
        return self.cursor_obj


def test_migration_sql_structure_and_append_only_triggers() -> None:
    files = list_migration_files(MIGRATIONS_DIR)
    assert [f.name for f in files] == ["001_dt_schema.sql"]
    ddl = files[0].read_text(encoding="utf-8")

    assert "CREATE SCHEMA IF NOT EXISTS dt;" in ddl
    assert "CREATE OR REPLACE FUNCTION dt.block_mutation()" in ddl
    for tbl in (
        "dt.schema_migrations",
        "dt.raw_futures_1m",
        "dt.raw_equity_1m",
        "dt.raw_l1_ticks",
        "dt.raw_databento_mbo",
        "dt.specialist_oof",
        "dt.paper_orders",
        "dt.paper_fills",
    ):
        assert f"CREATE TABLE IF NOT EXISTS {tbl}" in ddl

    # Every raw table must declare released_at timestamptz NOT NULL
    assert ddl.count("released_at") >= 8
    assert "BEFORE UPDATE OR DELETE ON dt.%I" in ddl
    assert "BEFORE TRUNCATE ON dt.%I" in ddl
    assert "PAPER_SIM_ONLY" in ddl
    for append_only_tbl in (
        "'raw_futures_1m'",
        "'raw_equity_1m'",
        "'raw_l1_ticks'",
        "'raw_databento_mbo'",
        "'paper_orders'",
        "'paper_fills'",
    ):
        assert append_only_tbl in ddl


def test_conninfo_builds_without_leaking_unrequested_ports() -> None:
    ci = build_conninfo()
    assert "127.0.0.1:54320/quant_trader" in ci
    ci_bak = build_conninfo(use_backup=True)
    assert "127.0.0.1:54321/quant_trader" in ci_bak


def test_pm_bridge_rejects_naive_datetimes() -> None:
    naive = datetime(2026, 3, 10, 14, 30)
    conn = _RecordingConn([])
    with pytest.raises(ValueError, match="timezone-aware"):
        fetch_regime_and_macro_pit(conn, naive)
    with pytest.raises(ValueError, match="timezone-aware"):
        fetch_news_digests_pit(conn, naive)
    with pytest.raises(ValueError, match="timezone-aware"):
        fetch_polymarket_pit(conn, naive)
    with pytest.raises(ValueError, match="timezone-aware"):
        fetch_sp500_priors_pit(conn, naive)


def test_news_digest_embedding_is_deterministic_float32() -> None:
    e1 = encode_news_digest_embedding(
        keywords=["cpi", "inflation", "fed"],
        sentiment=-0.6,
        event_type="macro_release",
        p_relevant=0.92,
        tickers=["SPY", "ES"],
        dim=64,
    )
    e2 = encode_news_digest_embedding(
        keywords=["cpi", "inflation", "fed"],
        sentiment=-0.6,
        event_type="macro_release",
        p_relevant=0.92,
        tickers=["SPY", "ES"],
        dim=64,
    )
    assert e1.shape == (64,)
    assert e1.dtype == np.float32
    np.testing.assert_array_equal(e1, e2)
    assert np.isclose(e1[0], -0.6)
    assert np.isclose(e1[1], 0.92)


def test_fetch_news_digests_pit_blocks_future_scored_at() -> None:
    t_cut = datetime(2026, 3, 10, 15, 0, tzinfo=UTC)
    valid_row = (
        101,
        t_cut - timedelta(minutes=10),  # a.released_at <= T
        t_cut - timedelta(minutes=9),   # r.scored_at <= T
        t_cut - timedelta(minutes=8),   # d.scored_at <= T
        0.88,
        -0.45,
        "macro_release",
        ["cpi", "yields"],
        ["SPY"],
    )
    # Leaked row: article released BEFORE T, but LLM digest finished AFTER T!
    leaked_digest_row = (
        102,
        t_cut - timedelta(minutes=5),
        t_cut - timedelta(minutes=4),
        t_cut + timedelta(seconds=30),  # d.scored_at > T -> MUST BE BLOCKED!
        0.95,
        0.90,
        "breaking_news",
        ["surge"],
        ["NVDA"],
    )
    leaked_rel_row = (
        103,
        t_cut - timedelta(minutes=5),
        t_cut + timedelta(seconds=10),  # r.scored_at > T -> MUST BE BLOCKED!
        t_cut - timedelta(minutes=1),
        0.91,
        0.50,
        "earnings",
        ["beat"],
        ["AAPL"],
    )
    conn = _RecordingConn([[valid_row, leaked_digest_row, leaked_rel_row]])
    events = fetch_news_digests_pit(conn, t_cut, lookback_minutes=60, news_emb_dim=64)

    # Verify SQL enforces all three <= %(t_utc)s clauses
    sql_text, params = conn.cursor_obj.executed[0]
    assert "a.released_at <= %(t_utc)s" in sql_text
    assert "r.scored_at <= %(t_utc)s" in sql_text
    assert "d.scored_at <= %(t_utc)s" in sql_text
    assert params["t_utc"] == t_cut

    # Verify Python belt-and-suspenders guard also dropped the two future-scored rows
    assert len(events) == 1
    assert events[0]["article_id"] == 101
    assert events[0]["dt_sec"] == pytest.approx(8 * 60.0)
    assert events[0]["embedding"].shape == (64,)
    assert events[0]["embedding"].dtype == np.float32


def test_fetch_regime_polymarket_and_sp500_priors_sql_pit() -> None:
    t_cut = datetime(2026, 3, 10, 15, 0, tzinfo=UTC)

    # 1) Regime & macro
    conn_reg = _RecordingConn(
        [
            [(t_cut - timedelta(hours=1), "goldilocks", 0.7, 0.25, 0.05, 0.12)],
            [("vix_zscore", 1, t_cut - timedelta(hours=2), -0.4)],
        ]
    )
    reg = fetch_regime_and_macro_pit(conn_reg, t_cut)
    assert reg["regime"]["quadrant"] == "goldilocks"
    assert reg["macro_features"]["vix_zscore"] == pytest.approx(-0.4)
    assert "asof <= %(t_utc)s" in conn_reg.cursor_obj.executed[0][0]
    assert "asset_id IS NULL" in conn_reg.cursor_obj.executed[1][0]
    assert "asof <= %(t_utc)s" in conn_reg.cursor_obj.executed[1][0]

    # 2) Polymarket
    conn_poly = _RecordingConn(
        [
            [
                ("fed_cut", 0.65, 0.60, 1_000_000.0),
                ("fed_cut", 0.55, 0.50, 500_000.0),
                ("recession", 0.20, None, 250_000.0),
            ]
        ]
    )
    poly = fetch_polymarket_pit(conn_poly, t_cut)
    assert "t.released_at <= %(t_utc)s" in conn_poly.cursor_obj.executed[0][0]
    assert "t.released_at <= %(t_prev)s" in conn_poly.cursor_obj.executed[0][0]
    assert poly["fed_cut"]["delta_60m"] == pytest.approx(0.05)
    assert poly["fed_cut"]["prob_mean"] == pytest.approx(0.60)
    assert poly["recession"]["delta_60m"] == pytest.approx(0.0)

    # 3) SP500 priors
    conn_spx = _RecordingConn(
        [
            [
                ("AAPL", 1, "0000320193", "Info Tech", 0.8, 0.6, 0.15, 0.55, 0.30, 0.15),
                ("MSFT", 2, "0000789019", "Info Tech", None, None, None, None, None, None),
            ]
        ]
    )
    priors = fetch_sp500_priors_pit(conn_spx, t_cut)
    sql_spx = conn_spx.cursor_obj.executed[0][0]
    assert "index_code = 'SPX'" in sql_spx
    assert "released_at <= %(t_utc)s" in sql_spx
    assert "ms.asof <= %(t_utc)s" in sql_spx
    assert "pr.asof <= %(t_utc)s" in sql_spx
    assert len(priors) == 2
    assert priors[0]["ticker"] == "AAPL"
    assert priors[0]["meta_score"] == pytest.approx(0.8)
    assert priors[1]["p_up"] == pytest.approx(1.0 / 3.0)


@pytest.mark.db
def test_live_db_readonly_bridge_and_rolled_back_migration() -> None:
    """When live TimescaleDB is reachable, verify read-only PIT bridge and rolled-back DDL."""
    if not is_db_reachable():
        pytest.skip("Local TimescaleDB on 127.0.0.1:54320 is not reachable")

    t_now = datetime.now(UTC)

    # 1) Read-only connection runs all 4 pm_bridge queries cleanly and blocks writes
    with connect_readonly() as ro_conn:
        reg = fetch_regime_and_macro_pit(ro_conn, t_now)
        assert reg["as_of_utc"] == t_now
        _ = fetch_news_digests_pit(ro_conn, t_now, lookback_minutes=60)
        _ = fetch_polymarket_pit(ro_conn, t_now)
        _ = fetch_sp500_priors_pit(ro_conn, t_now)

        with pytest.raises(psycopg.Error):
            with ro_conn.cursor() as cur:
                cur.execute("CREATE TEMP TABLE should_fail (x int)")
        ro_conn.rollback()

    # 2) Run 001_dt_schema.sql inside a rolled-back transaction so DB remains pristine
    with connect(read_only=False, autocommit=False) as rw_conn:
        try:
            apply_migrations(rw_conn, commit=False)
            with rw_conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO dt.raw_futures_1m
                        (symbol, ts, open, high, low, close, volume, source, released_at)
                    VALUES ('ES', %s, 6000.0, 6001.0, 5999.0, 6000.5, 100.0, 'test', %s)
                    """,
                    (t_now - timedelta(minutes=1), t_now),
                )
                # Append-only trigger MUST reject UPDATE and DELETE
                with pytest.raises(psycopg.errors.InsufficientPrivilege):
                    cur.execute("SAVEPOINT sp_upd")
                    cur.execute("UPDATE dt.raw_futures_1m SET close = 6005.0 WHERE symbol = 'ES'")
                cur.execute("ROLLBACK TO SAVEPOINT sp_upd")

                with pytest.raises(psycopg.errors.InsufficientPrivilege):
                    cur.execute("SAVEPOINT sp_del")
                    cur.execute("DELETE FROM dt.raw_futures_1m WHERE symbol = 'ES'")
                cur.execute("ROLLBACK TO SAVEPOINT sp_del")

                with pytest.raises(psycopg.errors.InsufficientPrivilege):
                    cur.execute("SAVEPOINT sp_trunc")
                    cur.execute("TRUNCATE dt.raw_futures_1m")
                cur.execute("ROLLBACK TO SAVEPOINT sp_trunc")
        finally:
            rw_conn.rollback()
