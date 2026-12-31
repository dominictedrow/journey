"""Tests for the PortWatch loader, the canonical hash and the weekly calendar.

Everything here runs offline except the two tests marked ``network``. The paging loop is
the piece most worth testing without a network: its failure mode is silent truncation, and
a live test against a dataset that currently fits in nine pages cannot distinguish a loop
that follows ``exceededTransferLimit`` from one that happens to guess the right stride.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import httpx
import pandas as pd
import pytest
import respx

from chokepoint import calendar as cal
from chokepoint import fetch
from chokepoint import portwatch as pw
from chokepoint.fetch import FetchError

FIXTURE = Path(__file__).parent / "fixtures" / "synthetic_panel.csv"


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    """Keep the polite-client pauses out of the fast suite."""
    monkeypatch.setenv("CHOKEPOINT_NO_SLEEP", "1")


@pytest.fixture
def panel() -> pd.DataFrame:
    frame = pd.read_csv(FIXTURE, parse_dates=["date"])
    for column in (*pw.COUNT_COLUMNS, *pw.CAPACITY_COLUMNS):
        frame[column] = frame[column].astype("Int64")
    for column in ("portid", "portname"):
        frame[column] = frame[column].astype("string")
    return frame


def _feature_rows(portid: str, start: str, count: int, first_object_id: int = 1) -> list[dict]:
    dates = pd.date_range(start, periods=count, freq="D")
    rows = []
    for offset, day in enumerate(dates):
        row = {
            "date": day.strftime("%Y-%m-%d"),
            "portid": portid,
            "portname": pw.CHOKEPOINTS[portid],
            "ObjectId": first_object_id + offset,
        }
        for column in pw.COUNT_COLUMNS:
            row[column] = 10 + offset
        for column in pw.CAPACITY_COLUMNS:
            row[column] = 100_000 + offset
        rows.append(row)
    return rows


def _arcgis_pager(rows: list[dict], page_size: int, *, total_override: int | None = None):
    """A respx side effect that pages ``rows`` the way the real FeatureServer does."""
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        params = request.url.params
        if params.get("returnCountOnly") == "true":
            return httpx.Response(
                200, json={"count": total_override if total_override is not None else len(rows)}
            )
        offset = int(params.get("resultOffset", 0))
        calls.append(offset)
        page = rows[offset : offset + page_size]
        return httpx.Response(
            200,
            json={
                "features": [{"attributes": row} for row in page],
                "exceededTransferLimit": offset + page_size < len(rows),
            },
        )

    handler.calls = calls  # type: ignore[attr-defined]
    return handler


# --------------------------------------------------------------------------------------
# Paging
# --------------------------------------------------------------------------------------


@respx.mock
def test_paging_follows_transfer_limit_across_two_pages():
    rows = _feature_rows("chokepoint2", "2019-01-01", 2500)
    handler = _arcgis_pager(rows, page_size=1000)
    respx.get(url__startswith=pw.QUERY_URL).mock(side_effect=handler)

    frame = pw.fetch_daily(["chokepoint2"])

    assert len(frame) == 2500
    assert handler.calls == [0, 1000, 2000]  # three pages, offsets advanced by rows returned
    assert frame["date"].is_monotonic_increasing
    assert list(frame.columns) == list(pw.TIDY_COLUMNS)


@respx.mock
def test_paging_offset_follows_the_server_not_an_assumed_stride():
    """The regression test for the trap in docs/PLAN.md S01.

    The layer advertises ``maxRecordCount`` 10,000 while the FAQ says 1,000. A loop that
    hardcodes either stride breaks the moment the server returns the other one: it would
    either skip rows or request the same ones forever. Here the server honours neither
    number and returns 777 rows a page, and the loop must still see every row exactly once.
    """
    rows = _feature_rows("chokepoint2", "2019-01-01", 2000)
    handler = _arcgis_pager(rows, page_size=777)
    respx.get(url__startswith=pw.QUERY_URL).mock(side_effect=handler)

    frame = pw.fetch_daily(["chokepoint2"])

    assert len(frame) == 2000
    assert handler.calls == [0, 777, 1554]
    assert frame["date"].nunique() == 2000, "a wrong stride shows up as repeated dates"


@respx.mock
def test_count_mismatch_is_fatal():
    """A short page that clears the flag early is the failure that looks like success."""
    rows = _feature_rows("chokepoint2", "2019-01-01", 500)
    respx.get(url__startswith=pw.QUERY_URL).mock(
        side_effect=_arcgis_pager(rows, page_size=1000, total_override=900)
    )
    with pytest.raises(FetchError, match="server counted 900"):
        pw.fetch_daily(["chokepoint2"])


@respx.mock
def test_duplicate_portid_date_is_fatal():
    """Overlapping pages must not be quietly deduplicated into a plausible frame."""
    rows = _feature_rows("chokepoint2", "2019-01-01", 10)
    rows = rows + rows[:3]
    respx.get(url__startswith=pw.QUERY_URL).mock(
        side_effect=_arcgis_pager(rows, page_size=1000)
    )
    with pytest.raises(FetchError, match="duplicate"):
        pw.fetch_daily(["chokepoint2"])


@respx.mock
def test_missing_schema_field_is_fatal():
    rows = _feature_rows("chokepoint2", "2019-01-01", 5)
    for row in rows:
        del row["n_total"]
    respx.get(url__startswith=pw.QUERY_URL).mock(
        side_effect=_arcgis_pager(rows, page_size=1000)
    )
    with pytest.raises(FetchError, match="missing expected fields"):
        pw.fetch_daily(["chokepoint2"])


@respx.mock
def test_arcgis_error_body_is_not_retried_as_transient():
    respx.get(url__startswith=pw.QUERY_URL).mock(
        return_value=httpx.Response(200, json={"error": {"code": 400, "message": "bad where"}})
    )
    with pytest.raises(FetchError, match="ArcGIS error"):
        pw.fetch_daily(["chokepoint2"])


@respx.mock
def test_transient_status_is_retried_then_succeeds():
    rows = _feature_rows("chokepoint2", "2019-01-01", 3)
    responses = [httpx.Response(503), httpx.Response(200, json={"count": 3})]
    route = respx.get(url__startswith=pw.QUERY_URL)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.params.get("returnCountOnly") == "true":
            return responses.pop(0) if responses else httpx.Response(200, json={"count": 3})
        return httpx.Response(
            200,
            json={
                "features": [{"attributes": row} for row in rows],
                "exceededTransferLimit": False,
            },
        )

    route.mock(side_effect=handler)
    assert len(pw.fetch_daily(["chokepoint2"])) == 3


def test_unknown_chokepoint_id_is_rejected_before_any_request():
    with pytest.raises(ValueError, match="unknown chokepoint ids"):
        pw.fetch_daily(["chokepoint99"])


# --------------------------------------------------------------------------------------
# Target set
# --------------------------------------------------------------------------------------


def test_target_set_excludes_the_three_poor_series_with_reasons():
    assert len(pw.CHOKEPOINTS) == 28
    assert len(pw.TARGET_CHOKEPOINTS) == 25
    assert set(pw.EXCLUDED_TARGETS) == {"chokepoint26", "chokepoint21", "chokepoint28"}
    for portid, reason in pw.EXCLUDED_TARGETS.items():
        assert portid not in pw.TARGET_CHOKEPOINTS
        assert pw.CHOKEPOINTS[portid].split()[-1] in reason or len(reason) > 40


def test_primary_targets_are_the_six_the_baseline_table_quotes():
    assert set(pw.PRIMARY_TARGETS) <= set(pw.TARGET_CHOKEPOINTS)
    assert len(pw.PRIMARY_TARGETS) == 6


# --------------------------------------------------------------------------------------
# Canonicalisation and hashing
# --------------------------------------------------------------------------------------


def test_hash_ignores_row_order(panel):
    shuffled = panel.sample(frac=1.0, random_state=7)
    assert fetch.frame_sha256(panel, sort_by=pw.SORT_KEY) == fetch.frame_sha256(
        shuffled, sort_by=pw.SORT_KEY
    )


def test_hash_ignores_column_order(panel):
    reordered = panel.loc[:, list(reversed(panel.columns))]
    assert fetch.frame_sha256(panel, sort_by=pw.SORT_KEY) == fetch.frame_sha256(
        reordered, sort_by=pw.SORT_KEY
    )


def test_hash_ignores_integer_dtype_width(panel):
    """int32 and Int64 holding the same counts are the same data."""
    widened = panel.copy()
    widened["n_total"] = widened["n_total"].astype("int32")
    assert fetch.frame_sha256(panel, sort_by=pw.SORT_KEY) == fetch.frame_sha256(
        widened, sort_by=pw.SORT_KEY
    )


def test_hash_ignores_date_representation(panel):
    """A datetime column and a 'YYYY-MM-DD' string column are the same data."""
    stringly = panel.copy()
    stringly["date"] = stringly["date"].dt.strftime("%Y-%m-%d")
    assert fetch.frame_sha256(panel, sort_by=pw.SORT_KEY) == fetch.frame_sha256(
        stringly, sort_by=pw.SORT_KEY
    )


def test_hash_changes_when_one_value_changes(panel):
    moved = panel.copy()
    moved.loc[0, "n_total"] = int(moved.loc[0, "n_total"]) + 1
    assert fetch.frame_sha256(panel, sort_by=pw.SORT_KEY) != fetch.frame_sha256(
        moved, sort_by=pw.SORT_KEY
    )


def test_canonicalise_rejects_a_missing_sort_key(panel):
    with pytest.raises(KeyError, match="sort keys"):
        fetch.canonicalise(panel, sort_by=["not_a_column"])


# --------------------------------------------------------------------------------------
# Snapshots, manifest and vintage
# --------------------------------------------------------------------------------------


def test_snapshot_round_trip_and_manifest_row(panel, monkeypatch, tmp_path):
    monkeypatch.setattr(fetch, "SNAPSHOT_ROOT", tmp_path / "snapshots")
    monkeypatch.setattr(fetch, "MANIFEST_PATH", tmp_path / "MANIFEST.json")
    monkeypatch.setattr(fetch, "PROJECT_ROOT", tmp_path)

    entry = fetch.write_snapshot(
        panel, source="test_source", sort_by=pw.SORT_KEY, url="https://example.test/query"
    )

    assert entry.rows == len(panel)
    assert entry.date_min == "2019-01-01"
    assert entry.date_max == "2022-12-31"
    assert entry.sha256 == fetch.frame_sha256(panel, sort_by=pw.SORT_KEY)
    assert entry.schema_version == fetch.SCHEMA_VERSION

    manifest = json.loads((tmp_path / "MANIFEST.json").read_text())
    assert len(manifest["entries"]) == 1
    assert manifest["entries"][0]["sha256"] == entry.sha256

    back = fetch.load_snapshot("test_source")
    assert fetch.frame_sha256(back, sort_by=pw.SORT_KEY) == entry.sha256


def test_recording_the_same_snapshot_twice_does_not_append(panel, monkeypatch, tmp_path):
    monkeypatch.setattr(fetch, "SNAPSHOT_ROOT", tmp_path / "snapshots")
    monkeypatch.setattr(fetch, "MANIFEST_PATH", tmp_path / "MANIFEST.json")
    monkeypatch.setattr(fetch, "PROJECT_ROOT", tmp_path)
    for _ in range(3):
        fetch.write_snapshot(panel, source="s", sort_by=pw.SORT_KEY, url="https://example.test")
    assert len(fetch.read_manifest()["entries"]) == 1


def test_write_snapshot_refuses_an_empty_frame(panel, monkeypatch, tmp_path):
    monkeypatch.setattr(fetch, "SNAPSHOT_ROOT", tmp_path / "snapshots")
    with pytest.raises(FetchError, match="empty frame"):
        fetch.write_snapshot(
            panel.head(0), source="s", sort_by=pw.SORT_KEY, url="https://example.test"
        )


def test_as_of_trims_the_tail(panel):
    trimmed = fetch.as_of(panel, "2020-06-30")
    assert trimmed["date"].max() == pd.Timestamp("2020-06-30")
    assert len(trimmed) < len(panel)


def test_as_of_cuts_on_the_availability_date_when_there_is_one():
    """A September index published in October is not knowable in September (D-006)."""
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-09-30", "2024-09-30"]),
            "available": pd.to_datetime(["2024-10-15", "2024-09-05"]),
            "value": [1.0, 2.0],
        }
    )
    kept = fetch.as_of(frame, "2024-09-30", available_col="available")
    assert list(kept["value"]) == [2.0]


def test_as_of_refuses_a_missing_availability_date():
    frame = pd.DataFrame({"date": pd.to_datetime(["2024-01-01"]), "available": [None]})
    with pytest.raises(FetchError, match="unparseable"):
        fetch.as_of(frame, "2024-06-01", available_col="available")


# --------------------------------------------------------------------------------------
# Weekly calendar
# --------------------------------------------------------------------------------------


def test_weekly_drops_partial_weeks_and_keeps_only_full_ones(panel):
    weekly = cal.weekly_index(panel, value_columns=["n_total"])
    assert (weekly["n_days"] == 7).all()
    assert weekly["week_start"].min() > panel["date"].min() - pd.Timedelta(days=7)
    assert weekly["week_end"].max() <= panel["date"].max()


def test_weekly_default_week_starts_on_sunday(panel):
    weekly = cal.weekly_index(panel, value_columns=["n_total"])
    assert set(weekly["week_start"].dt.day_of_week.unique()) == {cal.WEEK_START_SUNDAY}


def test_weekly_week_start_is_a_parameter(panel):
    monday = cal.weekly_index(
        panel, value_columns=["n_total"], week_starts_on=cal.WEEK_START_MONDAY
    )
    assert set(monday["week_start"].dt.day_of_week.unique()) == {cal.WEEK_START_MONDAY}


def test_weekly_mean_matches_a_hand_computed_week(panel):
    weekly = cal.weekly_index(panel, value_columns=["n_total"])
    row = weekly.iloc[0]
    days = panel[
        (panel["portid"] == row["portid"])
        & (panel["date"] >= row["week_start"])
        & (panel["date"] <= row["week_end"])
    ]
    assert len(days) == 7
    assert row["n_total"] == pytest.approx(float(days["n_total"].mean()))


def test_weekly_flags_a_week_that_lost_an_excluded_day(panel):
    victim = date(2021, 6, 16)
    weekly = cal.weekly_index(panel, value_columns=["n_total"], exclude_days=[victim])
    flagged = weekly[weekly["has_excluded_day"]]
    assert not flagged.empty
    assert (flagged["n_days"] == 6).all()
    assert (weekly[~weekly["has_excluded_day"]]["n_days"] == 7).all()


def test_weekly_excludes_nothing_by_default(panel):
    weekly = cal.weekly_index(panel, value_columns=["n_total"])
    assert not weekly["has_excluded_day"].any()


def test_weekly_rejects_a_bad_aggregation(panel):
    with pytest.raises(ValueError, match="mean"):
        cal.weekly_index(panel, value_columns=["n_total"], how="median")


def test_documented_defect_days_record_the_check_not_an_exclusion():
    """RESEARCH §1's three blackout days are kept; the constant records why (D-021)."""
    assert set(cal.DOCUMENTED_DEFECT_DAYS) == {
        date(2022, 5, 12),
        date(2023, 2, 14),
        date(2024, 1, 9),
    }
    for note in cal.DOCUMENTED_DEFECT_DAYS.values():
        assert "Not excluded" in note


def test_coverage_outliers_finds_an_injected_platform_wide_gap(panel):
    """One strait falling is a trade event; many falling together is a telemetry outage."""
    gap_day = pd.Timestamp("2021-06-16")
    damaged = panel.copy()
    mask = damaged["date"] == gap_day
    damaged.loc[mask, "n_total"] = 0

    flagged = cal.coverage_outliers(damaged, min_chokepoints=3)
    assert gap_day in set(flagged["date"])
    assert int(flagged.loc[flagged["date"] == gap_day, "n_chokepoints_low"].iloc[0]) == 3


def test_coverage_outliers_is_quiet_on_clean_data(panel):
    assert cal.coverage_outliers(panel, min_chokepoints=3).empty


def test_coverage_outliers_ignores_series_whose_median_is_zero():
    """Bering sits at zero for most of the year; zero is not a collapse there."""
    days = pd.date_range("2021-01-01", periods=120, freq="D")
    frame = pd.DataFrame(
        {
            "date": list(days) * 2,
            "portid": ["chokepoint26"] * len(days) + ["chokepoint1"] * len(days),
            "n_total": [0] * len(days) + [50] * len(days),
        }
    )
    assert cal.coverage_outliers(frame, min_chokepoints=1).empty


# --------------------------------------------------------------------------------------
# Fixture integrity
# --------------------------------------------------------------------------------------


def test_fixture_carries_the_real_schema(panel):
    assert list(panel.columns) == list(pw.TIDY_COLUMNS)
    assert panel["portid"].nunique() == 3
    assert len(panel) == 4383
    # Long enough for the 156-week minimum train plus forecast origins (docs/PLAN.md S02).
    weeks = cal.weekly_index(panel, value_columns=["n_total"])
    assert weeks.groupby("portid").size().min() > 156


# --------------------------------------------------------------------------------------
# Live endpoint
# --------------------------------------------------------------------------------------


@pytest.mark.network
def test_live_layer_still_has_the_schema_research_recorded():
    payload = fetch.get_json(
        f"{pw.SERVICE_ROOT}/{pw.LAYER}",
        {"f": "json"},
    )
    names = {field["name"] for field in payload["fields"]}
    assert set(pw.TIDY_COLUMNS) <= names
    assert payload["maxRecordCount"] >= 1000


@pytest.mark.network
@pytest.mark.slow
def test_live_fetch_of_one_chokepoint_round_trips():
    frame = pw.fetch_daily(["chokepoint2"], start="2024-01-01", end="2024-03-31")
    assert len(frame) == 91
    assert frame["portid"].unique().tolist() == ["chokepoint2"]
    assert frame["n_total"].notna().all()
