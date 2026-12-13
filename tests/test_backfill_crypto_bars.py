"""Unit tests for scripts/backfill_crypto_bars.py (EXP-026)."""

from __future__ import annotations

import importlib.util
import sys
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

_SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "backfill_crypto_bars.py"
_SPEC = importlib.util.spec_from_file_location("backfill_crypto_bars", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
sys.modules["backfill_crypto_bars"] = _MOD
_SPEC.loader.exec_module(_MOD)


def _make_df(rows: list[tuple[Any, float, float, float, float, float]]) -> pd.DataFrame:
    idx = [r[0] for r in rows]
    data = [
        {"Open": r[1], "High": r[2], "Low": r[3], "Close": r[4], "Volume": r[5]} for r in rows
    ]
    return pd.DataFrame(data, index=idx)


# ------------------------------------------------------------------ ticker mapping
@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("BTC/USD", "BTC-USD"),
        ("ETH/USD", "ETH-USD"),
        ("LTC/USD", "LTC-USD"),
        ("BCH/USD", "BCH-USD"),
        ("DOGE/USD", "DOGE-USD"),
        ("LINK/USD", "LINK-USD"),
        ("BAT/USD", "BAT-USD"),
        ("SOL/USD", "SOL-USD"),
        ("XRP/USD", "XRP-USD"),
        ("ADA/USD", "ADA-USD"),
        (" btc/usd ", "BTC-USD"),
        ("BTC-USD", "BTC-USD"),
        ("BTC", "BTC-USD"),
    ],
)
def test_to_yf_ticker(raw: str, expected: str) -> None:
    assert _MOD.to_yf_ticker(raw) == expected


@pytest.mark.parametrize("bad", ["", "   ", "/USD", "BTC/"])
def test_to_yf_ticker_rejects_malformed(bad: str) -> None:
    with pytest.raises(ValueError):
        _MOD.to_yf_ticker(bad)


# ------------------------------------------------------------------ strict PIT cutoffs
def test_cutoff_strictly_before_earliest_existing() -> None:
    earliest = datetime(2021, 1, 1, 0, 0, tzinfo=UTC)
    df = _make_df(
        [
            (pd.Timestamp("2020-12-30", tz="UTC"), 27000, 28900, 26900, 28800, 1000),
            (pd.Timestamp("2020-12-31", tz="UTC"), 28800, 29300, 28000, 29000, 1100),
            (pd.Timestamp("2021-01-01", tz="UTC"), 29000, 29600, 28700, 29400, 1200),
            (pd.Timestamp("2021-01-02", tz="UTC"), 29400, 33000, 29100, 32200, 1500),
        ]
    )
    rows, dropped = _MOD.build_crypto_bar_rows(
        761, df, start_date=date(2016, 1, 1), earliest_existing=earliest
    )
    assert [r[2] for r in rows] == [
        datetime(2020, 12, 30, 0, 0, tzinfo=UTC),
        datetime(2020, 12, 31, 0, 0, tzinfo=UTC),
    ]
    assert dropped == 2


def test_cutoff_respects_holdout_guard_when_earliest_is_after_holdout() -> None:
    earliest_in_2026 = datetime(2026, 2, 13, 0, 0, tzinfo=UTC)
    df = _make_df(
        [
            (pd.Timestamp("2025-11-29", tz="UTC"), 0.90, 0.95, 0.88, 0.92, 500),
            (pd.Timestamp("2025-11-30", tz="UTC"), 0.92, 0.98, 0.91, 0.96, 600),
            (pd.Timestamp("2025-12-01", tz="UTC"), 0.96, 1.02, 0.95, 1.00, 700),
            (pd.Timestamp("2025-12-02", tz="UTC"), 1.00, 1.05, 0.99, 1.03, 800),
        ]
    )
    rows, dropped = _MOD.build_crypto_bar_rows(
        755, df, start_date=date(2016, 1, 1), earliest_existing=earliest_in_2026
    )
    assert [r[2] for r in rows] == [
        datetime(2025, 11, 29, 0, 0, tzinfo=UTC),
        datetime(2025, 11, 30, 0, 0, tzinfo=UTC),
    ]
    assert dropped == 2
    assert all(r[2] < _MOD.HOLDOUT_CUTOFF_UTC for r in rows)


def test_cutoff_caps_at_2020_12_31_when_no_existing_rows() -> None:
    df = _make_df(
        [
            (pd.Timestamp("2020-12-30", tz="UTC"), 10, 11, 9, 10.5, 100),
            (pd.Timestamp("2020-12-31", tz="UTC"), 10.5, 12, 10, 11.5, 120),
            (pd.Timestamp("2021-01-01", tz="UTC"), 11.5, 13, 11, 12.5, 130),
        ]
    )
    rows, dropped = _MOD.build_crypto_bar_rows(
        999, df, start_date=date(2016, 1, 1), earliest_existing=None
    )
    assert [r[2] for r in rows] == [
        datetime(2020, 12, 30, 0, 0, tzinfo=UTC),
        datetime(2020, 12, 31, 0, 0, tzinfo=UTC),
    ]
    assert dropped == 1


def test_start_date_lower_bound_filters_earlier_rows() -> None:
    df = _make_df(
        [
            (pd.Timestamp("2015-12-31", tz="UTC"), 430, 435, 425, 431, 100),
            (pd.Timestamp("2016-01-01", tz="UTC"), 431, 436, 427, 434, 110),
        ]
    )
    rows, dropped = _MOD.build_crypto_bar_rows(
        761,
        df,
        start_date=date(2016, 1, 1),
        earliest_existing=datetime(2021, 1, 1, 0, 0, tzinfo=UTC),
    )
    assert [r[2] for r in rows] == [datetime(2016, 1, 1, 0, 0, tzinfo=UTC)]
    assert dropped == 1


# ------------------------------------------------------------------ timestamps & released_at
def test_timestamp_normalization_and_released_at_convention() -> None:
    tz_minus5 = timezone(timedelta(hours=-5))
    df = _make_df(
        [
            # 2020-06-15 04:00 UTC (converted from 2020-06-14 23:00-05:00) -> 2020-06-15 00:00 UTC
            (datetime(2020, 6, 14, 23, 0, tzinfo=tz_minus5), 9400, 9500, 9300, 9450, 200),
            # Naive pandas Timestamp -> 2020-06-16 00:00 UTC
            (pd.Timestamp("2020-06-16 12:34:56"), 9450, 9600, 9400, 9550, 250),
        ]
    )
    rows, dropped = _MOD.build_crypto_bar_rows(
        761,
        df,
        start_date=date(2020, 1, 1),
        earliest_existing=datetime(2021, 1, 1, 0, 0, tzinfo=UTC),
    )
    assert dropped == 0
    assert len(rows) == 2

    # PRICE_COLS: asset_id, timeframe, ts, open, high, low, close, volume, vwap, trade_count,
    #             source, released_at
    r0, r1 = rows
    assert r0[0] == 761
    assert r0[1] == "1d"
    assert r0[2] == datetime(2020, 6, 15, 0, 0, tzinfo=UTC)
    assert r0[8] is None and r0[9] is None
    assert r0[10] == "yfinance"
    assert r0[11] == datetime(2020, 6, 16, 0, 0, tzinfo=UTC)  # ts + 1 day UTC

    assert r1[2] == datetime(2020, 6, 16, 0, 0, tzinfo=UTC)
    assert r1[11] == datetime(2020, 6, 17, 0, 0, tzinfo=UTC)


# ------------------------------------------------------------------ OHLC filtering
def test_filters_nan_inf_and_non_positive_ohlc_rows() -> None:
    df = _make_df(
        [
            (pd.Timestamp("2020-01-01", tz="UTC"), 100.0, 105.0, 95.0, 102.0, 0.0),  # valid (vol 0)
            (pd.Timestamp("2020-01-02", tz="UTC"), float("nan"), 105.0, 95.0, 102.0, 10.0),
            (pd.Timestamp("2020-01-03", tz="UTC"), 100.0, 105.0, 95.0, float("inf"), 10.0),
            (pd.Timestamp("2020-01-04", tz="UTC"), 0.0, 105.0, 95.0, 102.0, 10.0),
            (pd.Timestamp("2020-01-05", tz="UTC"), 100.0, 105.0, -1.0, 102.0, 10.0),
            (pd.Timestamp("2020-01-06", tz="UTC"), 100.0, 90.0, 95.0, 92.0, 10.0),  # low > high
            (pd.Timestamp("2020-01-07", tz="UTC"), 100.0, 110.0, 98.0, 108.0, -5.0),  # neg vol
        ]
    )
    rows, dropped = _MOD.build_crypto_bar_rows(
        761,
        df,
        start_date=date(2020, 1, 1),
        earliest_existing=datetime(2021, 1, 1, 0, 0, tzinfo=UTC),
    )
    assert dropped == 5
    assert [r[2].date() for r in rows] == [date(2020, 1, 1), date(2020, 1, 7)]
    assert rows[0][7] == 0.0
    assert rows[1][7] is None


# ------------------------------------------------------------------ dry-run & DB wiring
class _FakeCursor:
    def __init__(self, rows: list[tuple[Any, ...]], rowcount: int = 0) -> None:
        self._rows = rows
        self.rowcount = rowcount

    def fetchall(self) -> list[tuple[Any, ...]]:
        return self._rows

    def fetchone(self) -> tuple[Any, ...] | None:
        return self._rows[0] if self._rows else None


class _FakeConn:
    def __init__(
        self,
        assets: list[tuple[int, str]],
        earliest_by_asset: dict[int, datetime | None],
    ) -> None:
        self.assets = assets
        self.earliest_by_asset = earliest_by_asset
        self.writes: list[tuple[Any, Any]] = []
        self.commits = 0

    def execute(self, stmt: Any, params: Any = None) -> _FakeCursor:
        text = str(stmt)
        if "FROM assets" in text:
            return _FakeCursor(self.assets)
        if "SELECT min(ts) FROM raw_prices" in text:
            aid = params[0]
            return _FakeCursor([(self.earliest_by_asset.get(aid),)])
        self.writes.append((stmt, params))
        # Estimate inserted rows from parameter count (12 cols per row)
        n_rows = len(params) // 12 if params else 0
        return _FakeCursor([], rowcount=n_rows)

    def commit(self) -> None:
        self.commits += 1


def test_dry_run_makes_zero_db_writes() -> None:
    conn = _FakeConn(
        assets=[(761, "BTC/USD"), (765, "ETH/USD")],
        earliest_by_asset={
            761: datetime(2021, 1, 1, 0, 0, tzinfo=UTC),
            765: datetime(2021, 1, 1, 0, 0, tzinfo=UTC),
        },
    )

    def fake_fetch(yf_ticker: str, start: date, end: date) -> pd.DataFrame:
        return _make_df(
            [
                (pd.Timestamp("2020-12-30", tz="UTC"), 100.0, 110.0, 95.0, 105.0, 500.0),
                (pd.Timestamp("2020-12-31", tz="UTC"), 105.0, 115.0, 100.0, 112.0, 600.0),
                (pd.Timestamp("2021-01-01", tz="UTC"), 112.0, 120.0, 110.0, 118.0, 700.0),
            ]
        )

    summaries = _MOD.backfill_crypto_bars(
        conn,
        start_date=date(2016, 1, 1),
        tickers=["BTC/USD"],
        dry_run=True,
        fetcher=fake_fetch,
        sleep_s=0.0,
    )
    assert len(summaries) == 1
    s = summaries[0]
    assert s.ticker == "BTC/USD"
    assert s.yf_ticker == "BTC-USD"
    assert s.fetched == 3
    assert s.valid == 2
    assert s.inserted == 0
    assert s.min_ts == datetime(2020, 12, 30, 0, 0, tzinfo=UTC)
    assert s.max_ts == datetime(2020, 12, 31, 0, 0, tzinfo=UTC)
    assert conn.writes == []
    assert conn.commits == 0

    table = _MOD.format_summary_table(summaries, dry_run=True)
    assert "BTC/USD" in table
    assert "DRY-RUN" in table


def test_commit_mode_inserts_with_on_conflict_do_nothing() -> None:
    conn = _FakeConn(
        assets=[(761, "BTC/USD"), (765, "ETH/USD")],
        earliest_by_asset={761: datetime(2021, 1, 1, 0, 0, tzinfo=UTC)},
    )

    def fake_fetch(yf_ticker: str, start: date, end: date) -> pd.DataFrame:
        return _make_df(
            [
                (pd.Timestamp("2020-12-30", tz="UTC"), 100.0, 110.0, 95.0, 105.0, 500.0),
                (pd.Timestamp("2020-12-31", tz="UTC"), 105.0, 115.0, 100.0, 112.0, 600.0),
            ]
        )

    summaries = _MOD.backfill_crypto_bars(
        conn,
        start_date=date(2016, 1, 1),
        tickers=["BTC/USD,ETH/USD"],
        dry_run=False,
        fetcher=fake_fetch,
        sleep_s=0.0,
    )
    assert len(summaries) == 2
    assert all(s.inserted == 2 for s in summaries)
    assert conn.commits == 2
    assert len(conn.writes) == 2
    # Verify ON CONFLICT DO NOTHING is present in composed SQL
    for stmt, _ in conn.writes:
        assert "ON CONFLICT DO NOTHING" in repr(stmt)
