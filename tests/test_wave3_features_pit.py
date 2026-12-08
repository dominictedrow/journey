"""Wave 3 targeted tests: Polymarket PIT integrity, EventInputs cursor, MarketState price index,
and build.py bounded lookback / MembershipIndex / float32 AssetGrid."""

from __future__ import annotations

import math
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd

from qt.common import config
from qt.common.calendar import ET, TradingCalendar
from qt.features import build, events, inputs, market
from qt.features.polymarket import build_bucket_features

T0 = datetime(2025, 2, 10, 23, 0, tzinfo=UTC)


def _day(offset: int) -> datetime:
    return T0 + timedelta(days=offset)


def test_polymarket_deterministic_tiebreak_without_volume_column() -> None:
    """When end_date and created_at tie, market_id breaks ties; volume_usd is not required."""
    markets = pd.DataFrame(
        [
            {
                "market_id": "m_z",
                "bucket": "elections",
                "yes_token_id": "tok_z",
                "created_at": _day(-5),
                "end_date": _day(15),
                "resolved_at": None,
            },
            {
                "market_id": "m_a",
                "bucket": "elections",
                "yes_token_id": "tok_a",
                "created_at": _day(-5),
                "end_date": _day(15),
                "resolved_at": None,
            },
        ]
    )
    ticks = pd.DataFrame(
        [
            {"yes_token_id": "tok_z", "ts": _day(0), "prob": 0.80, "released_at": _day(0)},
            {"yes_token_id": "tok_a", "ts": _day(0), "prob": 0.25, "released_at": _day(0)},
            {"yes_token_id": "tok_a", "ts": _day(1), "prob": 0.30, "released_at": _day(1)},
        ]
    )
    df = build_bucket_features(markets, ticks, [_day(0), _day(1)], ["elections"])
    assert np.isclose(df["poly_elections_prob"].iloc[0], 0.25)
    assert np.isclose(df["poly_elections_prob"].iloc[1], 0.30)
    assert np.isclose(df["poly_elections_log_vol"].iloc[0], np.log1p(1.0))
    assert np.isclose(df["poly_elections_log_vol"].iloc[1], np.log1p(2.0))


def test_membership_index_matches_inputs_members_at() -> None:
    """_MembershipIndex matches inputs.members_at across out-of-order and partial releases."""
    t1 = pd.Timestamp("2023-01-01 00:00:00", tz="UTC")
    t2 = pd.Timestamp("2023-03-01 00:00:00", tz="UTC")
    t3 = pd.Timestamp("2023-06-01 00:00:00", tz="UTC")
    df = pd.DataFrame(
        [
            {"snapshot_at": t2, "ticker": "A", "source": "w", "asset_id": 1, "released_at": t2},
            {"snapshot_at": t1, "ticker": "A", "source": "w", "asset_id": 1, "released_at": t1},
            {"snapshot_at": t1, "ticker": "B", "source": "w", "asset_id": 2, "released_at": t1},
            {"snapshot_at": t2, "ticker": "C", "source": "w", "asset_id": 3, "released_at": t2},
            {"snapshot_at": t3, "ticker": "D", "source": "w", "asset_id": 4, "released_at": t3},
            {"snapshot_at": t3, "ticker": "X", "source": "w", "asset_id": np.nan,
             "released_at": t3},
        ]
    )
    idx = build._MembershipIndex.from_frame(df)
    checks = [
        pd.Timestamp("2022-12-31 23:59:59", tz="UTC"),
        t1,
        pd.Timestamp("2023-02-15 00:00:00", tz="UTC"),
        t2,
        pd.Timestamp("2023-05-01 00:00:00", tz="UTC"),
        t3,
        pd.Timestamp("2023-09-01 00:00:00", tz="UTC"),
    ]
    for ts in checks:
        want = inputs.members_at(df, ts.to_pydatetime())
        got = set(idx.at_ns(int(ts.as_unit("ns").value)))
        assert got == want, (ts, got, want)

    # union_between covers active snapshot at start + all snapshots released through end
    u = idx.union_between(
        int(pd.Timestamp("2023-02-15", tz="UTC").as_unit("ns").value),
        int(pd.Timestamp("2023-05-01", tz="UTC").as_unit("ns").value),
    )
    assert u == {1, 2, 3}


def test_event_inputs_monotonic_and_out_of_order_queries() -> None:
    """EventInputs cursor gives identical results for forward walks and backward jumps."""
    cfg = config.load().config.features.market
    sessions = np.array(TradingCalendar().cal.sessions.date, dtype="datetime64[D]")
    empty_macro = pd.DataFrame(columns=["series_id", "period", "value", "vintage", "released_at"])
    empty_sched = pd.DataFrame(columns=["year", "dates", "released_at"])

    snap = pd.Timestamp("2023-01-01", tz="UTC")
    membership = pd.DataFrame(
        [
            {"snapshot_at": snap, "ticker": f"T{i}", "source": "w", "asset_id": i,
             "released_at": snap}
            for i in range(10)
        ]
    )
    # 3 of 10 members (30% >= 20%) report in week of 2023-05-01; one moves to 2023-05-08 later.
    earnings = pd.DataFrame(
        [
            {
                "asset_id": 0,
                "quarter_key": "q1",
                "report_date": date(2023, 5, 2),
                "released_at": pd.Timestamp("2023-04-20", tz="UTC"),
            },
            {
                "asset_id": 1,
                "quarter_key": "q1",
                "report_date": date(2023, 5, 3),
                "released_at": pd.Timestamp("2023-04-20", tz="UTC"),
            },
            {
                "asset_id": 2,
                "quarter_key": "q1",
                "report_date": date(2023, 5, 4),
                "released_at": pd.Timestamp("2023-04-25", tz="UTC"),
            },
            # Asset 2 moves its report from May 4 to May 10 on Apr 28
            {
                "asset_id": 2,
                "quarter_key": "q1",
                "report_date": date(2023, 5, 10),
                "released_at": pd.Timestamp("2023-04-28", tz="UTC"),
            },
        ]
    )
    ev = events.EventInputs(
        fomc=empty_sched, cpi=empty_sched, earnings=earnings, membership=membership
    )

    def query(d: date) -> dict[str, float]:
        t = pd.Timestamp(datetime(d.year, d.month, d.day, 18, 0, tzinfo=ET)).tz_convert(UTC)
        ms = inputs.MacroState(empty_macro)
        ms.advance(t)
        m = market.MarketState(t, ms, {}, sessions, cfg, events=ev)
        return events.earnings_weeks(m)

    # Forward pass
    r1 = query(date(2023, 4, 28))  # asset 2 moved -> 2/10 = 0.20 in week of May 1
    r2 = query(date(2023, 5, 1))
    # Backward jump to before Apr 28 (asset 2 still on May 4 -> 3/10 = 0.30 in week of May 1)
    r0 = query(date(2023, 4, 27))
    assert math.isclose(r0["share"], 0.0)
    assert r0["sessions"] == 1.0  # nxt = [Fri Apr 28, Mon May 1, ...] -> idx 1
    # Re-query Apr 28 forward again -> matches r1
    r1_again = query(date(2023, 4, 28))
    assert r1_again == r1
    assert math.isclose(r1["share"], 0.2)
    assert r2["sessions"] == 0.0


def test_market_index_prices_matches_raw_dataframe() -> None:
    """index_prices produces identical px() series for monotonic and duplicate-date frames."""
    d0 = date(2024, 1, 2)
    raw = {
        "SPY": pd.DataFrame(
            {
                "date": [d0 + timedelta(days=i) for i in range(5)],
                "value": [100.0, 101.0, 102.0, 103.0, 104.0],
                "released_at": [
                    pd.Timestamp(d0 + timedelta(days=i), tz="UTC") + pd.Timedelta(hours=21)
                    for i in range(5)
                ],
            }
        ),
        "DUP": pd.DataFrame(
            {
                "date": [d0, d0, d0 + timedelta(days=1)],
                "value": [10.0, 11.0, 12.0],
                "released_at": [
                    pd.Timestamp(d0, tz="UTC") + pd.Timedelta(hours=10),
                    pd.Timestamp(d0, tz="UTC") + pd.Timedelta(hours=20),
                    pd.Timestamp(d0 + timedelta(days=1), tz="UTC") + pd.Timedelta(hours=20),
                ],
            }
        ),
    }
    indexed = market.index_prices(raw)
    cfg = config.load().config.features.market
    sessions = np.array(TradingCalendar().cal.sessions.date, dtype="datetime64[D]")
    empty_macro = pd.DataFrame(columns=["series_id", "period", "value", "vintage", "released_at"])

    for hours in (15, 22, 50, 120):
        t = pd.Timestamp(d0, tz="UTC") + pd.Timedelta(hours=hours)
        ms = inputs.MacroState(empty_macro)
        ms.advance(t)
        m_raw = market.MarketState(t, ms, raw, sessions, cfg)
        m_idx = market.MarketState(t, ms, indexed, sessions, cfg)
        for tk in ("SPY", "DUP"):
            pd.testing.assert_series_equal(m_raw.px(tk), m_idx.px(tk))


def test_lookback_since_bounds_daily_builds() -> None:
    """lookback_since returns a bounded date ~2y before since on 2026 daily builds."""
    cfg = config.load().config.features
    sessions = np.array(TradingCalendar().cal.sessions.date, dtype="datetime64[D]")
    lb = build.lookback_since(date(2026, 12, 8), cfg, sessions)
    assert lb is not None
    # Must be > 2020 (bounded, not 2016) and at least 700 calendar days before since for warmup.
    assert lb >= date(2024, 1, 1)
    assert (date(2026, 12, 8) - lb).days >= 700
