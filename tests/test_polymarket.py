"""Tests for Phase 9d Polymarket collector, Migration 016, and PIT bucket features."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import httpx
import numpy as np
import pandas as pd
import psycopg
import pytest

from conftest import with_collect
from qt.collect.base import insert_rows, run_collector
from qt.collect.http import HttpClient
from qt.collect.polymarket import (
    PolymarketCollector,
    classify_bucket,
    compile_buckets,
    extract_yes_token_id,
    parse_market,
    parse_price_history,
    upsert_markets,
)
from qt.common.calendar import TradingCalendar
from qt.common.config import load
from qt.db.conn import connect
from qt.features.polymarket import build_bucket_features, compute_polymarket_features, feature_names

T0 = datetime(2025, 1, 10, 23, 0, tzinfo=UTC)


def _day(offset: int) -> datetime:
    return T0 + timedelta(days=offset)


def test_config_loads_polymarket_buckets() -> None:
    cfg = load().config.collect.polymarket
    assert set(cfg.buckets.keys()) == {
        "elections",
        "fed_policy",
        "tariffs_trade",
        "fiscal_shutdown",
    }
    assert cfg.fidelity_min == 1440
    assert cfg.min_volume_usd >= 0


def test_bucket_classification_and_market_parsing() -> None:
    cfg = load().config.collect.polymarket
    compiled = compile_buckets(cfg.buckets)

    assert classify_bucket("Will the Fed cut interest rates in June?", "", compiled) == "fed_policy"
    assert classify_bucket("2028 Presidential Election winner", "", compiled) == "elections"
    assert classify_bucket("US tariffs on EU imports before July?", "", compiled) == "tariffs_trade"
    assert classify_bucket("US government shutdown in March?", "", compiled) == "fiscal_shutdown"
    assert classify_bucket("Will the Lakers win the NBA Finals?", "", compiled) is None

    raw = {
        "id": "m1",
        "question": "Will the Federal Reserve cut 25 bps at the next FOMC?",
        "slug": "fed-cut-25-bps",
        "clobTokenIds": '["tok_yes", "tok_no"]',
        "outcomes": '["Yes", "No"]',
        "createdAt": "2025-01-01T00:00:00Z",
        "endDate": "2025-06-18T18:00:00Z",
        "closed": False,
        "volumeNum": 250000.0,
    }
    hstart = datetime(2024, 1, 1, tzinfo=UTC)
    parsed = parse_market(raw, compiled, min_volume_usd=50000.0, history_start=hstart)
    assert parsed is not None
    assert parsed["bucket"] == "fed_policy"
    assert parsed["yes_token_id"] == "tok_yes"
    assert parsed["resolved_at"] is None

    # Below volume floor -> filtered out
    low_vol = dict(raw, volumeNum=100.0)
    assert parse_market(low_vol, compiled, min_volume_usd=50000.0, history_start=hstart) is None

    # Outcomes reversed -> still picks Yes token
    rev = {"clobTokenIds": ["tok_no", "tok_yes"], "outcomes": ["No", "Yes"]}
    assert extract_yes_token_id(rev) == "tok_yes"


def test_parse_price_history_enforces_pit_and_bounds() -> None:
    until = _day(2)
    payload = {
        "history": [
            {"t": int(_day(0).timestamp()), "p": 0.40},
            {"t": int(_day(2).timestamp()), "p": 0.55},
            {"t": int(_day(3).timestamp()), "p": 0.99},  # after until -> dropped
            {"t": int(_day(1).timestamp()), "p": 1.20},  # invalid prob -> dropped
        ]
    }
    rows = parse_price_history("tok1", payload, until=until, volume_usd=1000.0)
    assert len(rows) == 2
    assert [r[2] for r in rows] == [0.40, 0.55]
    # released_at == ts (UTC)
    assert all(r[1] == r[4] and r[4].tzinfo is not None for r in rows)


def test_roll_continuity_zero_jump_at_expiry_roll() -> None:
    """Rolling from an expiring contract (p=0.98) to a new contract (p=0.45) must NOT inject a
    -0.53 jump into dp_1d, dp_5d, or dp_20d."""
    markets = pd.DataFrame(
        [
            {
                "market_id": "m_old",
                "bucket": "fed_policy",
                "yes_token_id": "tok_old",
                "created_at": _day(-5),
                "end_date": _day(2),
                "resolved_at": _day(2),  # resolves at day 2 -> excluded at T = day 2
                "volume_usd": 500_000.0,
            },
            {
                "market_id": "m_new",
                "bucket": "fed_policy",
                "yes_token_id": "tok_new",
                "created_at": _day(-1),
                "end_date": _day(30),
                "resolved_at": None,
                "volume_usd": 300_000.0,
            },
        ]
    )
    ticks = pd.DataFrame(
        [
            # Old contract: 0.90 -> 0.95 -> 0.98
            {"yes_token_id": "tok_old", "ts": _day(0), "prob": 0.90, "released_at": _day(0)},
            {"yes_token_id": "tok_old", "ts": _day(1), "prob": 0.95, "released_at": _day(1)},
            {"yes_token_id": "tok_old", "ts": _day(2), "prob": 0.98, "released_at": _day(2)},
            # New contract: 0.40 -> 0.42 -> 0.45 -> 0.48
            {"yes_token_id": "tok_new", "ts": _day(0), "prob": 0.40, "released_at": _day(0)},
            {"yes_token_id": "tok_new", "ts": _day(1), "prob": 0.42, "released_at": _day(1)},
            {"yes_token_id": "tok_new", "ts": _day(2), "prob": 0.45, "released_at": _day(2)},
            {"yes_token_id": "tok_new", "ts": _day(3), "prob": 0.48, "released_at": _day(3)},
        ]
    )
    asofs = [_day(0), _day(1), _day(2), _day(3)]
    df = build_bucket_features(markets, ticks, asofs, ["fed_policy"])

    # Day 0 & 1 use m_old (nearest future end_date); Day 2 & 3 roll to m_new.
    assert np.isclose(df["poly_fed_policy_prob"].iloc[0], 0.90)
    assert np.isclose(df["poly_fed_policy_prob"].iloc[1], 0.95)
    assert np.isclose(df["poly_fed_policy_prob"].iloc[2], 0.45)
    assert np.isclose(df["poly_fed_policy_prob"].iloc[3], 0.48)

    # dp_1d on day 1: 0.95 - 0.90 = +0.05
    assert np.isclose(df["poly_fed_policy_dp_1d"].iloc[1], 0.05)
    # dp_1d on roll day 2: within tok_new ONLY -> 0.45 - 0.42 = +0.03 (NO -0.50 jump!)
    assert np.isclose(df["poly_fed_policy_dp_1d"].iloc[2], 0.03)
    # dp_1d on day 3: 0.48 - 0.45 = +0.03
    assert np.isclose(df["poly_fed_policy_dp_1d"].iloc[3], 0.03)
    # dp_5d on day 3 = 0.0 + 0.05 + 0.03 + 0.03 = +0.11
    assert np.isclose(df["poly_fed_policy_dp_5d"].iloc[3], 0.11)


def test_pit_filter_and_no_future_leak() -> None:
    """Contracts created after T or resolved <= T are excluded; future ticks do not alter T."""
    markets = pd.DataFrame(
        [
            {
                "market_id": "m_future",
                "bucket": "elections",
                "yes_token_id": "tok_future",
                "created_at": _day(5),  # created AFTER day 0..4
                "end_date": _day(30),
                "resolved_at": None,
                "volume_usd": 1_000_000.0,
            },
            {
                "market_id": "m_active",
                "bucket": "elections",
                "yes_token_id": "tok_active",
                "created_at": _day(-2),
                "end_date": _day(20),
                "resolved_at": None,
                "volume_usd": 200_000.0,
            },
        ]
    )
    ticks_base = pd.DataFrame(
        [
            {"yes_token_id": "tok_active", "ts": _day(0), "prob": 0.50, "released_at": _day(0)},
            {"yes_token_id": "tok_active", "ts": _day(1), "prob": 0.55, "released_at": _day(1)},
        ]
    )
    ticks_with_future = pd.concat(
        [
            ticks_base,
            pd.DataFrame(
                [
                    {
                        "yes_token_id": "tok_active",
                        "ts": _day(2),
                        "prob": 0.99,
                        "released_at": _day(2),
                    },
                    {
                        "yes_token_id": "tok_future",
                        "ts": _day(5),
                        "prob": 0.10,
                        "released_at": _day(5),
                    },
                ]
            ),
        ],
        ignore_index=True,
    )
    asofs = [_day(0), _day(1)]
    df_a = build_bucket_features(markets, ticks_base, asofs, ["elections"])
    df_b = build_bucket_features(markets, ticks_with_future, asofs, ["elections"])
    pd.testing.assert_frame_equal(df_a, df_b)


def test_no_interpolation_when_ticks_missing() -> None:
    markets = pd.DataFrame(
        [
            {
                "market_id": "m1",
                "bucket": "tariffs_trade",
                "yes_token_id": "tok_empty",
                "created_at": _day(-5),
                "end_date": _day(10),
                "resolved_at": None,
                "volume_usd": 100_000.0,
            }
        ]
    )
    empty_ticks = pd.DataFrame(columns=["yes_token_id", "ts", "prob", "released_at"])
    df = build_bucket_features(markets, empty_ticks, [_day(0), _day(1)], ["tariffs_trade"])
    assert (df["poly_tariffs_trade_available"] == 0.0).all()
    assert df["poly_tariffs_trade_prob"].isna().all()
    assert (df["poly_tariffs_trade_dp_1d"] == 0.0).all()
    assert (df["poly_tariffs_trade_log_vol"] == 0.0).all()
    assert list(df.columns) == feature_names(["tariffs_trade"])


def test_volume_usd_mutation_does_not_change_selection_or_log_vol() -> None:
    """Mutable scrape-time volume_usd must never affect contract selection or poly_*_log_vol."""
    markets_a = pd.DataFrame(
        [
            {
                "market_id": "m_a",
                "bucket": "fed_policy",
                "yes_token_id": "tok_a",
                "created_at": _day(-5),
                "end_date": _day(20),
                "resolved_at": None,
                "volume_usd": 10_000.0,
            },
            {
                "market_id": "m_b",
                "bucket": "fed_policy",
                "yes_token_id": "tok_b",
                "created_at": _day(-3),
                "end_date": _day(20),  # same end_date -> tie broken by (created_at, market_id)
                "resolved_at": None,
                "volume_usd": 99_000_000.0,
            },
        ]
    )
    markets_b = markets_a.copy()
    markets_b.loc[markets_b["market_id"] == "m_a", "volume_usd"] = 500_000_000.0
    markets_b.loc[markets_b["market_id"] == "m_b", "volume_usd"] = 1.0

    ticks = pd.DataFrame(
        [
            {"yes_token_id": "tok_a", "ts": _day(0), "prob": 0.30, "released_at": _day(0)},
            {"yes_token_id": "tok_a", "ts": _day(1), "prob": 0.35, "released_at": _day(1)},
            {"yes_token_id": "tok_b", "ts": _day(0), "prob": 0.70, "released_at": _day(0)},
            {"yes_token_id": "tok_b", "ts": _day(1), "prob": 0.75, "released_at": _day(1)},
        ]
    )
    asofs = [_day(0), _day(1)]
    df_a = build_bucket_features(markets_a, ticks, asofs, ["fed_policy"])
    df_b = build_bucket_features(markets_b, ticks, asofs, ["fed_policy"])
    pd.testing.assert_frame_equal(df_a, df_b)
    # Deterministic tie-break picks m_a (earlier created_at) and log_vol = log1p(pit_tick_count)
    assert np.isclose(df_a["poly_fed_policy_prob"].iloc[0], 0.30)
    assert np.isclose(df_a["poly_fed_policy_prob"].iloc[1], 0.35)
    assert np.isclose(df_a["poly_fed_policy_log_vol"].iloc[0], np.log1p(1.0))
    assert np.isclose(df_a["poly_fed_policy_log_vol"].iloc[1], np.log1p(2.0))


def test_future_ticks_do_not_leak_into_log_vol() -> None:
    """Ticks with ts > asof or released_at > asof must not affect poly_*_log_vol at asof."""
    markets = pd.DataFrame(
        [
            {
                "market_id": "m1",
                "bucket": "fiscal_shutdown",
                "yes_token_id": "tok1",
                "created_at": _day(-5),
                "end_date": _day(30),
                "resolved_at": None,
                "volume_usd": 50_000.0,
            }
        ]
    )
    base_ticks = pd.DataFrame(
        [
            {"yes_token_id": "tok1", "ts": _day(0), "prob": 0.40, "released_at": _day(0)},
        ]
    )
    future_ticks = pd.concat(
        [
            base_ticks,
            pd.DataFrame(
                [
                    {"yes_token_id": "tok1", "ts": _day(1), "prob": 0.50, "released_at": _day(1)},
                    {"yes_token_id": "tok1", "ts": _day(2), "prob": 0.60, "released_at": _day(0)},
                    {"yes_token_id": "tok1", "ts": _day(0), "prob": 0.70, "released_at": _day(2)},
                ]
            ),
        ],
        ignore_index=True,
    )
    df_base = build_bucket_features(markets, base_ticks, [_day(0)], ["fiscal_shutdown"])
    df_fut = build_bucket_features(markets, future_ticks, [_day(0)], ["fiscal_shutdown"])
    pd.testing.assert_frame_equal(df_base, df_fut)
    assert np.isclose(df_base["poly_fiscal_shutdown_log_vol"].iloc[0], np.log1p(1.0))


def test_nat_released_at_or_ts_rows_are_dropped() -> None:
    """Ticks with NaT in either released_at or ts must be dropped, never promoted."""
    markets = pd.DataFrame(
        [
            {
                "market_id": "m1",
                "bucket": "fed_policy",
                "yes_token_id": "tok1",
                "created_at": _day(-5),
                "end_date": _day(30),
                "resolved_at": None,
            }
        ]
    )
    clean_ticks = pd.DataFrame(
        [{"yes_token_id": "tok1", "ts": _day(0), "prob": 0.40, "released_at": _day(0)}]
    )
    tainted_ticks = pd.concat(
        [
            clean_ticks,
            pd.DataFrame(
                [
                    {"yes_token_id": "tok1", "ts": _day(0), "prob": 0.95, "released_at": pd.NaT},
                    {"yes_token_id": "tok1", "ts": pd.NaT, "prob": 0.85, "released_at": _day(0)},
                    {"yes_token_id": "tok1", "ts": pd.NaT, "prob": 0.75, "released_at": pd.NaT},
                ]
            ),
        ],
        ignore_index=True,
    )
    df_clean = build_bucket_features(markets, clean_ticks, [_day(0)], ["fed_policy"])
    df_tainted = build_bucket_features(markets, tainted_ticks, [_day(0)], ["fed_policy"])
    pd.testing.assert_frame_equal(df_clean, df_tainted)
    assert np.isclose(df_tainted["poly_fed_policy_prob"].iloc[0], 0.40)
    assert np.isclose(df_tainted["poly_fed_policy_log_vol"].iloc[0], np.log1p(1.0))

    only_nat = tainted_ticks.iloc[1:].reset_index(drop=True)
    df_only_nat = build_bucket_features(markets, only_nat, [_day(0)], ["fed_policy"])
    assert df_only_nat["poly_fed_policy_available"].iloc[0] == 0.0
    assert np.isnan(df_only_nat["poly_fed_policy_prob"].iloc[0])


# ---------------------------------------------------------------- DB / Migration 016 tests
@pytest.mark.db
def test_migration_016_upsert_and_append_only(db_conn: psycopg.Connection) -> None:
    n = upsert_markets(
        db_conn,
        [
            {
                "market_id": "test_m1",
                "question": "Will the Fed cut rates?",
                "bucket": "fed_policy",
                "yes_token_id": "test_tok1",
                "created_at": _day(-10),
                "end_date": _day(10),
                "resolved_at": None,
                "volume_usd": 123_456.0,
                "metadata": {"closed": False},
            }
        ],
    )
    assert n == 1

    # Upsert resolves the market without touching ticks
    upsert_markets(
        db_conn,
        [
            {
                "market_id": "test_m1",
                "question": "Will the Fed cut rates?",
                "bucket": "fed_policy",
                "yes_token_id": "test_tok1",
                "created_at": _day(-10),
                "end_date": _day(10),
                "resolved_at": _day(10),
                "volume_usd": 200_000.0,
                "metadata": {"closed": True},
            }
        ],
    )
    row = db_conn.execute(
        "SELECT resolved_at, volume_usd FROM polymarket_markets WHERE market_id = 'test_m1'"
    ).fetchone()
    assert row is not None and row[0] == _day(10) and row[1] == 200_000.0

    # Append-only ticks insert
    stats = insert_rows(
        db_conn,
        "raw_polymarket_ticks",
        ("yes_token_id", "ts", "prob", "volume", "released_at"),
        [
            ("test_tok1", _day(0), 0.45, 100_000.0, _day(0)),
            ("test_tok1", _day(1), 0.52, 120_000.0, _day(1)),
        ],
    )
    assert stats.inserted == 2

    # End-to-end DB feature computation
    feats = compute_polymarket_features(db_conn, [_day(0), _day(1)], ["fed_policy"])
    assert np.isclose(feats["poly_fed_policy_prob"].iloc[1], 0.52)
    assert np.isclose(feats["poly_fed_policy_dp_1d"].iloc[1], 0.07)

    # Append-only triggers block UPDATE, DELETE, TRUNCATE on raw_polymarket_ticks
    for stmt in (
        "UPDATE raw_polymarket_ticks SET prob = 0.1 WHERE yes_token_id = 'test_tok1'",
        "DELETE FROM raw_polymarket_ticks WHERE yes_token_id = 'test_tok1'",
        "TRUNCATE raw_polymarket_ticks",
    ):
        with pytest.raises(psycopg.errors.InsufficientPrivilege, match="append-only"):
            db_conn.execute(stmt)


@pytest.mark.db
def test_polymarket_collector_batches_and_db_synced_closed(settings, db, monkeypatch) -> None:
    import qt.collect.polymarket as mod

    s = with_collect(
        settings,
        polymarket={"max_pages_open": 1, "max_pages_closed": 1, "min_volume_usd": 10_000.0},
    )
    open_markets = [
        {
            "id": "m_open1",
            "question": "Will the Fed cut rates in June?",
            "slug": "fed-cut-june",
            "clobTokenIds": '["tok_open1", "tok_no1"]',
            "outcomes": '["Yes", "No"]',
            "createdAt": "2025-01-01T00:00:00Z",
            "endDate": "2025-06-18T18:00:00Z",
            "closed": False,
            "volumeNum": 100_000.0,
        },
        {
            "id": "m_open2",
            "question": "Will the Fed cut rates in July?",
            "slug": "fed-cut-july",
            "clobTokenIds": '["tok_open2", "tok_no2"]',
            "outcomes": '["Yes", "No"]',
            "createdAt": "2025-01-01T00:00:00Z",
            "endDate": "2025-07-30T18:00:00Z",
            "closed": False,
            "volumeNum": 90_000.0,
        },
    ]
    closed_markets = [
        {
            "id": "m_closed_ok",
            "question": "Will the Fed cut rates in March?",
            "slug": "fed-cut-march",
            "clobTokenIds": '["tok_closed_ok", "tok_no3"]',
            "outcomes": '["Yes", "No"]',
            "createdAt": "2025-01-01T00:00:00Z",
            "endDate": "2025-03-19T18:00:00Z",
            "closed": True,
            "closedTime": "2025-03-19T18:00:00Z",
            "volumeNum": 80_000.0,
        },
        {
            "id": "m_closed_empty",
            "question": "Will the Fed cut rates in January?",
            "slug": "fed-cut-jan",
            "clobTokenIds": '["tok_closed_empty", "tok_no4"]',
            "outcomes": '["Yes", "No"]',
            "createdAt": "2025-01-01T00:00:00Z",
            "endDate": "2025-01-29T18:00:00Z",
            "closed": True,
            "closedTime": "2025-01-29T18:00:00Z",
            "volumeNum": 70_000.0,
        },
    ]

    clob_calls: list[str] = []
    empty_tok_has_data = False

    def handler(req: httpx.Request) -> httpx.Response:
        if "gamma-api" in str(req.url):
            if req.url.params.get("closed") == "false":
                return httpx.Response(200, json=open_markets)
            return httpx.Response(200, json=closed_markets)
        tok = req.url.params.get("token_id") or req.url.params["market"]
        clob_calls.append(tok)
        if tok == "tok_closed_empty" and not empty_tok_has_data:
            return httpx.Response(200, json={"data": []})
        return httpx.Response(
            200, json={"data": [{"timestamp": int(_day(0).timestamp()), "price": 0.50}]}
        )

    monkeypatch.setattr(mod, "FLUSH_MARKETS", 2)
    http = HttpClient(
        s.config.collect.http, transport=httpx.MockTransport(handler), sleep=lambda _: None
    )
    try:
        kw = dict(
            settings=s,
            connect=lambda: connect(s, "primary", db),
            http=http,
            cal=TradingCalendar(s.config.calendar),
            clock=lambda: _day(2),
        )
        out1 = run_collector(PolymarketCollector(), **kw)
        assert out1.status == "ok", out1.error
        assert out1.result.rows["polymarket_markets"] == 4
        assert out1.result.rows["raw_polymarket_ticks"] == 3
        assert "synced_closed_tokens" not in out1.result.cursor
        assert out1.result.cursor["synced_closed_count"] == 1

        # Second run: tok_closed_ok is skipped (already in raw_polymarket_ticks),
        # while tok_closed_empty IS retried because it previously returned 0 ticks.
        clob_calls.clear()
        empty_tok_has_data = True
        out2 = run_collector(PolymarketCollector(), **kw)
        assert out2.status == "ok", out2.error
        assert "tok_closed_ok" not in clob_calls
        assert "tok_closed_empty" in clob_calls
        assert out2.result.rows["raw_polymarket_ticks"] == 1
        assert out2.result.cursor["synced_closed_count"] == 2
    finally:
        http.close()


@pytest.mark.db
def test_polymarket_collector_skips_410_gone_closed_markets(settings, db, caplog) -> None:
    """Closed markets returning HTTP 410 Gone are marked clob_gone=true and skipped on reruns,
    surviving subsequent Gamma metadata upserts; non-410 errors and open-market 410s still warn
    and retry."""
    s = with_collect(
        settings,
        polymarket={"max_pages_open": 1, "max_pages_closed": 1, "min_volume_usd": 10_000.0},
    )
    open_markets = [
        {
            "id": f"m_open_ok_{i}",
            "question": f"Will the Fed cut rates in month {i}?",
            "slug": f"fed-cut-ok-{i}",
            "clobTokenIds": f'["tok_open_ok_{i}", "tok_no_ok_{i}"]',
            "outcomes": '["Yes", "No"]',
            "createdAt": "2025-01-01T00:00:00Z",
            "endDate": "2025-09-18T18:00:00Z",
            "closed": False,
            "volumeNum": 110_000.0,
        }
        for i in range(8)
    ] + [
        {
            "id": "m_open_410",
            "question": "Will the Fed cut rates in August?",
            "slug": "fed-cut-aug",
            "clobTokenIds": '["tok_open_410", "tok_no_o"]',
            "outcomes": '["Yes", "No"]',
            "createdAt": "2025-01-01T00:00:00Z",
            "endDate": "2025-08-18T18:00:00Z",
            "closed": False,
            "volumeNum": 100_000.0,
        },
    ]
    closed_markets = [
        {
            "id": "m_closed_410",
            "question": "Will the Fed cut rates in February?",
            "slug": "fed-cut-feb",
            "clobTokenIds": '["tok_closed_410", "tok_no_c1"]',
            "outcomes": '["Yes", "No"]',
            "createdAt": "2025-01-01T00:00:00Z",
            "endDate": "2025-02-19T18:00:00Z",
            "closed": True,
            "closedTime": "2025-02-19T18:00:00Z",
            "volumeNum": 90_000.0,
        },
        {
            "id": "m_closed_404",
            "question": "Will the Fed cut rates in April?",
            "slug": "fed-cut-apr",
            "clobTokenIds": '["tok_closed_404", "tok_no_c2"]',
            "outcomes": '["Yes", "No"]',
            "createdAt": "2025-01-01T00:00:00Z",
            "endDate": "2025-04-19T18:00:00Z",
            "closed": True,
            "closedTime": "2025-04-19T18:00:00Z",
            "volumeNum": 85_000.0,
        },
    ]

    clob_calls: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        if "gamma-api" in str(req.url):
            if req.url.params.get("closed") == "false":
                return httpx.Response(200, json=open_markets)
            return httpx.Response(200, json=closed_markets)
        tok = req.url.params.get("token_id") or req.url.params["market"]
        clob_calls.append(tok)
        if tok in ("tok_closed_410", "tok_open_410"):
            return httpx.Response(410, text="Gone")
        if tok == "tok_closed_404":
            return httpx.Response(404, text="Not Found")
        return httpx.Response(200, json={"data": []})

    http = HttpClient(
        s.config.collect.http, transport=httpx.MockTransport(handler), sleep=lambda _: None
    )
    try:
        kw = dict(
            settings=s,
            connect=lambda: connect(s, "primary", db),
            http=http,
            cal=TradingCalendar(s.config.calendar),
            clock=lambda: _day(2),
        )
        with caplog.at_level("WARNING", logger="qt.collect.polymarket"):
            out1 = run_collector(PolymarketCollector(), **kw)
        assert out1.status == "ok", out1.error
        assert set(clob_calls) == {
            *(f"tok_open_ok_{i}" for i in range(8)),
            "tok_open_410",
            "tok_closed_410",
            "tok_closed_404",
        }
        assert out1.result.cursor["gone_closed_count"] == 1
        # Closed 410 must NOT log a WARNING; open 410 and closed 404 DO warn.
        warned_tokens = [
            rec.__dict__.get("token")
            for rec in caplog.records
            if rec.levelname == "WARNING" and rec.message == "polymarket_clob_fetch_failed"
        ]
        assert "tok_closed_410" not in warned_tokens
        assert "tok_open_410" in warned_tokens
        assert "tok_closed_404" in warned_tokens

        # Second run: upsert_markets refreshes Gamma metadata, yet tok_closed_410 stays skipped
        # while tok_open_410 and tok_closed_404 are retried.
        clob_calls.clear()
        caplog.clear()
        with caplog.at_level("WARNING", logger="qt.collect.polymarket"):
            out2 = run_collector(PolymarketCollector(), **kw)
        assert out2.status == "ok", out2.error
        assert "tok_closed_410" not in clob_calls
        assert "tok_open_410" in clob_calls
        assert "tok_closed_404" in clob_calls
        assert out2.result.cursor["gone_closed_count"] == 1

        # Verify metadata retains clob_gone=true after the second upsert.
        with connect(s, "primary", db) as conn:
            meta = conn.execute(
                "SELECT metadata FROM polymarket_markets WHERE market_id = 'm_closed_410'"
            ).fetchone()
            assert meta is not None and meta[0].get("clob_gone") is True
    finally:
        http.close()
