"""Tests for Phase 10 Step 1: Migration 017, crypto L2 collector, and Phase 10 config contracts."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import psycopg
import pytest
from psycopg.types.json import Jsonb

from qt.collect.base import insert_rows
from qt.collect.crypto_l2 import parse_orderbooks_response, summarize_orderbook
from qt.common.config import load


def test_phase10_configs_load_d084_values() -> None:
    s = load()
    meta = s.config.models.meta
    assert meta.layers == 12 and meta.heads == 8 and meta.d == 256
    assert meta.activation == "relu" and meta.include_regime and meta.include_portfolio_weight
    assert meta.screened_only_equities and meta.crypto_bypass_screen

    mt = s.config.models.market_transformer
    assert mt.layers == 6 and mt.heads == 16 and mt.d == 512
    assert mt.target_quantile == 0.7 and len(mt.quantiles) == 9
    assert mt.min_paper_fills == 300 and np.isclose(mt.fill_rate_tol, 0.05)

    l2 = s.config.collect.crypto_l2
    assert l2.enabled and l2.every_min == 15 and l2.depth_levels == 10
    assert "BTC" in l2.symbols


def test_summarize_orderbook_and_pit_clamp() -> None:
    book = {
        "t": "2026-12-05T18:00:00Z",
        "b": [{"p": 99.0, "s": 3.0}, {"p": 100.0, "s": 7.0}, {"p": 98.0, "s": 10.0}],
        "a": [{"p": 100.5, "s": 2.0}, {"p": 101.0, "s": 3.0}, {"p": 102.0, "s": 5.0}],
    }
    bids, asks, spread_bps, imbalance = summarize_orderbook(book, depth_levels=2)
    assert len(bids) == 2 and bids[0]["p"] == 100.0 and bids[1]["p"] == 99.0
    assert len(asks) == 2 and asks[0]["p"] == 100.5 and asks[1]["p"] == 101.0
    # spread_bps = (100.5 - 100.0) / 100.25 * 10000
    assert spread_bps is not None and np.isclose(spread_bps, (0.5 / 100.25) * 1e4)
    # bid_sz = 10.0, ask_sz = 5.0 -> imbalance = 5/15 = 1/3
    assert imbalance is not None and np.isclose(imbalance, 1.0 / 3.0)

    # Future timestamp in payload gets clamped strictly to fetched_at (PIT)
    fetched = datetime(2026, 12, 5, 17, 55, tzinfo=UTC)
    rows = parse_orderbooks_response(
        {"orderbooks": {"BTC/USD": book}},
        {"BTC/USD": 761},
        depth_levels=2,
        fetched_at=fetched,
    )
    assert len(rows) == 1
    assert rows[0][1] == fetched and rows[0][6] == fetched


@pytest.mark.db
def test_migration_017_raw_crypto_l2_append_only(db_conn: psycopg.Connection) -> None:
    aid = db_conn.execute(
        "INSERT INTO assets (ticker, asset_class, security_key) "
        "VALUES ('BTC/USD', 'crypto', 'CRYPTO:BTC/USD') RETURNING asset_id"
    ).fetchone()[0]
    t0 = datetime(2026, 12, 5, 18, 0, tzinfo=UTC)
    t1 = t0 + timedelta(minutes=15)
    b0, a0 = Jsonb([{"p": 90000.0, "s": 1.2}]), Jsonb([{"p": 90005.0, "s": 0.8}])
    b1, a1 = Jsonb([{"p": 90010.0, "s": 1.0}]), Jsonb([{"p": 90020.0, "s": 1.0}])
    stats = insert_rows(
        db_conn,
        "raw_crypto_l2",
        ("asset_id", "ts", "bids", "asks", "spread_bps", "imbalance", "released_at"),
        [
            (aid, t0, b0, a0, 0.55, 0.2, t0),
            (aid, t1, b1, a1, 1.11, 0.0, t1),
        ],
    )
    assert stats.inserted == 2
    for stmt in (
        "UPDATE raw_crypto_l2 SET spread_bps = 0.0",
        "DELETE FROM raw_crypto_l2",
        "TRUNCATE raw_crypto_l2",
    ):
        with pytest.raises(psycopg.errors.InsufficientPrivilege, match="append-only"):
            db_conn.execute(stmt)
