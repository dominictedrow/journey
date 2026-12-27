"""Tests for frozen Wave 0 contracts (W2): schemas, wiring, validators, PIT joins, folds."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from contracts.asof import asof_join_scores, asof_join_series, filter_pit, slice_articles_pit
from contracts.calendar import count_xnys_sessions_between
from contracts.folds import ExpandingWalkForwardSplitter, SealedPeriodError
from contracts.schemas import read_parquet, write_parquet
from contracts.validators import (
    ContractViolationError,
    validate_articles,
    validate_labels,
    validate_order_book,
    validate_scores,
    validate_series,
)
from contracts.wiring import EXECUTION_ORDER, WIRING_TABLE, validate_wiring_inputs


def test_wiring_table_covers_all_21_models() -> None:
    assert len(WIRING_TABLE) == 21
    assert set(EXECUTION_ORDER) == set(WIRING_TABLE.keys())
    assert WIRING_TABLE["X1"].purge_gap_trading_days == 20
    assert WIRING_TABLE["P1"].purge_gap_trading_days == 10
    assert WIRING_TABLE["O4"].upstream_scores == ("O1", "O2", "O3")
    assert WIRING_TABLE["O4"].raw_inputs == ()


def test_wiring_rejects_unlisted_inputs() -> None:
    validate_wiring_inputs("P2", score_models=["P1"], raw_input_keys=["intl_etf_candles"])
    with pytest.raises(ValueError, match="unexpected upstream score"):
        validate_wiring_inputs("P2", score_models=["P1", "P3"], raw_input_keys=["intl_etf_candles"])
    with pytest.raises(ValueError, match="unexpected raw input"):
        validate_wiring_inputs("O4", score_models=["O1", "O2", "O3"], raw_input_keys=["asset_candles"])


def test_future_known_time_rejected_in_series_and_pit_join() -> None:
    t0 = pd.Timestamp("2024-01-10T16:00:00Z")
    t_future = pd.Timestamp("2024-01-11T16:00:00Z")
    series = pd.DataFrame(
        [
            {
                "asset_id": "SPY",
                "event_time": t0,
                "known_time": t0,
                "field": "close",
                "value": 470.0,
                "source": "fake",
            },
            {
                "asset_id": "SPY",
                "event_time": t0,
                "known_time": t_future,
                "field": "close",
                "value": 999.0,
                "source": "fake",
            },
        ]
    )
    with pytest.raises(ContractViolationError, match="Future known_time"):
        validate_series(series, run_time=t0)

    queries = pd.DataFrame([{"asset_id": "SPY", "field": "close", "run_time": t0}])
    # Non-rejecting PIT join must pick 470.0, NEVER 999.0
    joined = asof_join_series(queries, series, reject_future_rows=False)
    assert len(joined) == 1
    assert joined.loc[0, "value"] == pytest.approx(470.0)
    assert joined.loc[0, "known_time"] == t0

    # Strict mode must raise on future known_time
    with pytest.raises(ContractViolationError):
        asof_join_series(queries, series, reject_future_rows=True)


def test_known_time_before_event_time_rejected() -> None:
    series = pd.DataFrame(
        [
            {
                "asset_id": "US",
                "event_time": pd.Timestamp("2024-02-01T00:00:00Z"),
                "known_time": pd.Timestamp("2024-01-15T00:00:00Z"),
                "field": "us_cpi_yoy",
                "value": 3.1,
                "source": "alfred",
            }
        ]
    )
    with pytest.raises(ContractViolationError, match="precedes event_time"):
        validate_series(series)


def test_naive_timestamp_rejected() -> None:
    series = pd.DataFrame(
        [
            {
                "asset_id": "SPY",
                "event_time": pd.Timestamp("2024-01-10 16:00:00"),
                "known_time": pd.Timestamp("2024-01-10 16:00:00"),
                "field": "close",
                "value": 470.0,
                "source": "fake",
            }
        ]
    )
    with pytest.raises(ContractViolationError, match="timezone-aware UTC"):
        validate_series(series)


def test_labels_must_be_strictly_future() -> None:
    t0 = pd.Timestamp("2024-03-01T21:00:00Z")
    bad = pd.DataFrame(
        [
            {
                "asset_id": "SPY",
                "run_time": t0,
                "label_name": "scaled_5d_return",
                "value": 0.5,
                "label_end_time": t0,
            }
        ]
    )
    with pytest.raises(ContractViolationError, match="strictly AFTER"):
        validate_labels(bad)


def test_scores_enforce_oof_purge_gap() -> None:
    # Standard model requires 10 trading days (14 calendar days); X1 requires 20 trading days (28 calendar days)
    bad_p1 = pd.DataFrame(
        [
            {
                "run_time": pd.Timestamp("2024-03-10T21:00:00Z"),
                "model_id": "P1",
                "output_name": "sp500_score",
                "asset_id": "SPY",
                "value": 0.12,
                "missing_flag": 0,
                "fold_id": "wf_2024",
                "trained_through": pd.Timestamp("2024-03-05T21:00:00Z"),
            }
        ]
    )
    with pytest.raises(ContractViolationError, match="XNYS purge gap"):
        validate_scores(bad_p1)

    bad_x1 = pd.DataFrame(
        [
            {
                "run_time": pd.Timestamp("2024-03-25T21:00:00Z"),
                "model_id": "X1",
                "output_name": "crypto_macro_risk",
                "asset_id": "BTC/USD",
                "value": 0.3,
                "missing_flag": 0,
                "fold_id": "wf_2024",
                "trained_through": pd.Timestamp("2024-03-01T21:00:00Z"),  # only 24 cal days < 28
            }
        ]
    )
    with pytest.raises(ContractViolationError, match="XNYS purge gap"):
        validate_scores(bad_x1)

    good_x1 = bad_x1.copy()
    good_x1["run_time"] = pd.Timestamp("2024-04-05T21:00:00Z")
    validate_scores(good_x1)


def test_articles_and_order_book_parquet_roundtrip(tmp_path: Path) -> None:
    t0 = pd.Timestamp("2024-05-01T14:00:00Z")
    art = pd.DataFrame(
        [
            {
                "article_id": "a1",
                "published_time": t0,
                "known_time": t0 + pd.Timedelta(minutes=1),
                "symbols": ["NVDA", "SPY"],
                "headline": "Sample headline",
                "body": "Body text",
                "source": "fake",
            }
        ]
    )
    p_art = write_parquet(art, tmp_path / "articles.parquet", "articles")
    art_rt = read_parquet(p_art, "articles")
    validate_articles(art_rt, run_time=t0 + pd.Timedelta(minutes=5))
    assert len(slice_articles_pit(art_rt, t0)) == 0
    assert len(slice_articles_pit(art_rt, t0 + pd.Timedelta(minutes=2))) == 1

    ob = pd.DataFrame(
        [
            {
                "asset_id": "BTC/USD",
                "time": t0,
                "side": "bid",
                "level": 0,
                "price": 62000.0,
                "size": 1.5,
                "source": "fake",
            }
        ]
    )
    p_ob = write_parquet(ob, tmp_path / "ob.parquet", "order_book")
    ob_rt = read_parquet(p_ob, "order_book")
    validate_order_book(ob_rt, run_time=t0)
    assert len(filter_pit(ob_rt, t0, time_col="time", reject_future=True)) == 1


def test_walk_forward_folds_and_sealed_period_lock() -> None:
    dates = pd.date_range("2016-01-04", "2026-12-24", freq="B", tz="UTC")
    splitter = ExpandingWalkForwardSplitter(purge_gap_trading_days=10)
    folds = splitter.split_yearly(dates, min_train_years=3, allow_sealed=False)
    assert len(folds) >= 5
    for f in folds:
        assert f.val_start - f.train_end >= pd.Timedelta(days=14)
        assert f.val_end < splitter.resolve_sealed_start(dates.max())

    with pytest.raises(SealedPeriodError):
        splitter.check_sealed_access(dates, max_dataset_time=dates.max(), allow_sealed=False)


def test_xnys_holiday_purge_gap_and_live_guard() -> None:
    # Dec 20, 2024 -> Jan 3, 2025 is 14 cal days but only 8 XNYS trading sessions (Christmas + New Year)
    holiday_p1 = pd.DataFrame(
        [
            {
                "run_time": pd.Timestamp("2025-01-03T21:00:01Z"),
                "model_id": "P1",
                "output_name": "sp500_score",
                "asset_id": "SPY",
                "value": 0.1,
                "missing_flag": 0,
                "fold_id": "wf_2025",
                "trained_through": pd.Timestamp("2024-12-20T21:00:00Z"),
            }
        ]
    )
    with pytest.raises(ContractViolationError, match="XNYS purge gap"):
        validate_scores(holiday_p1)

    # fold_id='live' must be rejected in OOF mode unless allow_live=True
    live_row = holiday_p1.copy()
    live_row["fold_id"] = "live"
    live_row["trained_through"] = live_row["run_time"]
    with pytest.raises(ContractViolationError, match="live"):
        validate_scores(live_row, enforce_oof_gap=True)
    validate_scores(live_row, enforce_oof_gap=True, allow_live=True)


def test_nanosecond_parquet_roundtrip_preserves_future_rejection(tmp_path: Path) -> None:
    t0 = pd.Timestamp("2024-06-03T16:00:00Z")
    df = pd.DataFrame(
        [
            {
                "asset_id": "SPY",
                "event_time": t0,
                "known_time": t0 + pd.Timedelta(nanoseconds=500),
                "field": "close",
                "value": 999.0,
                "source": "future_ns",
            },
            {
                "asset_id": "SPY",
                "event_time": t0,
                "known_time": t0,
                "field": "close",
                "value": 500.0,
                "source": "ok",
            },
        ]
    )
    p = write_parquet(df, tmp_path / "ns.parquet", "series")
    rt = read_parquet(p, "series")
    with pytest.raises(ContractViolationError, match="Future known_time"):
        validate_series(rt, run_time=t0)
    q = pd.DataFrame([{"asset_id": "SPY", "field": "close", "run_time": t0}])
    joined = asof_join_series(q, rt, reject_future_rows=False)
    assert joined.loc[0, "value"] == pytest.approx(500.0)


def test_filter_pit_rejects_nat_and_first_published_macro() -> None:
    t0 = pd.Timestamp("2024-03-20T16:00:00Z")
    bad = pd.DataFrame([{"known_time": pd.NaT, "value": 1.0}])
    bad["known_time"] = bad["known_time"].dt.tz_localize("UTC")
    with pytest.raises(ContractViolationError, match="null/NaT"):
        filter_pit(bad, t0, reject_future=True)

    # Macro revisions: v1=3.1 known Feb 13, v2=3.4 known Mar 12 -> first_published_only keeps 3.1
    macro = pd.DataFrame(
        [
            {
                "asset_id": "US",
                "event_time": pd.Timestamp("2024-01-31T00:00:00Z"),
                "known_time": pd.Timestamp("2024-02-13T13:30:00Z"),
                "field": "us_cpi_yoy",
                "value": 3.1,
                "source": "alfred_v1",
            },
            {
                "asset_id": "US",
                "event_time": pd.Timestamp("2024-01-31T00:00:00Z"),
                "known_time": pd.Timestamp("2024-03-12T13:30:00Z"),
                "field": "us_cpi_yoy",
                "value": 3.4,
                "source": "alfred_v2",
            },
        ]
    )
    q = pd.DataFrame([{"asset_id": "US", "field": "us_cpi_yoy", "run_time": t0}])
    fp = asof_join_series(q, macro, first_published_only=True)
    assert fp.loc[0, "value"] == pytest.approx(3.1)


def test_sealed_bypasses_and_xnys_fold_separation() -> None:
    dates = pd.date_range("2016-01-04", "2026-12-24", freq="B", tz="UTC")
    with pytest.raises(ValueError, match="sealed_min_days"):
        ExpandingWalkForwardSplitter(sealed_min_days=0)
    with pytest.raises(ValueError, match="20 XNYS"):
        ExpandingWalkForwardSplitter(purge_gap_trading_days=10, model_id="X1")

    sp = ExpandingWalkForwardSplitter(purge_gap_trading_days=20, model_id="X1")
    folds = sp.split_yearly(dates, min_train_years=3, allow_sealed=False)
    assert len(folds) >= 5
    sealed_cutoff = sp.resolve_sealed_start(dates.max())
    for f in folds:
        assert count_xnys_sessions_between(f.train_end, f.val_start) >= 20
        assert count_xnys_sessions_between(f.val_end, sealed_cutoff) >= 20

    # asof_join_scores aligns strictly to queried run_times
    sc = pd.DataFrame(
        [
            {
                "run_time": pd.Timestamp("2024-06-03T20:00:00Z"),
                "model_id": "P1",
                "output_name": "sp500_score",
                "asset_id": "SPY",
                "value": 0.2,
                "missing_flag": 0,
                "fold_id": "wf_2024",
                "trained_through": pd.Timestamp("2024-05-01T20:00:00Z"),
            },
            {
                "run_time": pd.Timestamp("2024-06-10T20:00:00Z"),
                "model_id": "P1",
                "output_name": "sp500_score",
                "asset_id": "SPY",
                "value": 0.5,
                "missing_flag": 0,
                "fold_id": "wf_2024",
                "trained_through": pd.Timestamp("2024-05-01T20:00:00Z"),
            },
        ]
    )
    q_rt = pd.DataFrame({"run_time": [pd.Timestamp("2024-06-05T20:00:00Z")]})
    aligned = asof_join_scores(q_rt, sc, model_ids=["P1"])
    assert len(aligned) == 1
    assert aligned.loc[0, "value"] == pytest.approx(0.2)

