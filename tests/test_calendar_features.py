"""Offline tests of the calendar covariates, plus one network test of ``fetch``."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from chokepoint import features, fetch
from chokepoint.sources import calendar_features as cal

HOLIDAYS = "calendar_features.china.holiday_days"
MAKEUP = "calendar_features.china.makeup_workdays"
RAMADAN = "calendar_features.middle_east.ramadan_days"
WHEAT = "calendar_features.us_gulf.wheat_marketing_year_elapsed"
CORN = "calendar_features.us_gulf.corn_soybean_marketing_year_elapsed"


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture
def raw(payload_dir) -> pd.DataFrame:
    folder = payload_dir / "calendar_features"
    return cal.raw_from_payloads(
        holidays={y: _load(folder / f"holiday_{y}.json") for y in (2019, 2020)},
        ramadan={h: _load(folder / f"ramadan_{h}.json") for h in (1440, 1441)},
        commodities=_load(folder / "fas_commodities.json"),
        start=date(2019, 1, 1),
        end=date(2020, 12, 31),
    )


@pytest.fixture
def frame(raw) -> pd.DataFrame:
    return cal.SOURCE.to_features(raw)


def _row(frame: pd.DataFrame, feature: str, week: str) -> tuple[float, str]:
    hit = frame.loc[(frame["feature"] == feature) & (frame["week_start"] == pd.Timestamp(week))]
    assert len(hit) == 1
    return float(hit["value"].iloc[0]), str(hit["available_at"].iloc[0].date())


def test_source_satisfies_the_protocol(frame):
    assert isinstance(cal.SOURCE, features.CovariateSource)
    assert {name.split(".")[2] for name in frame["feature"]} == set(cal.SOURCE.meta.variables)


@pytest.mark.parametrize(
    ("week", "holidays", "makeup", "available"),
    [
        # A covered week with no holiday is an observed zero, dated by the year's notice.
        ("2019-02-17", 0, 0, "2018-12-06"),
        # Labour Day as amended: Sunday 28 April worked, four days off.
        ("2019-04-28", 4, 1, "2019-03-22"),
        ("2019-05-05", 0, 1, "2019-03-22"),
        # Spring Festival extension: 1 February is no longer worked.
        ("2020-01-19", 2, 1, "2019-11-21"),
        ("2020-01-26", 7, 0, "2020-01-27"),
        # Monday 3 February is a return to work, not a make-up weekend.
        ("2020-02-02", 1, 0, "2020-01-27"),
    ],
)
def test_china_values_and_publication_dates(frame, week, holidays, makeup, available):
    assert _row(frame, HOLIDAYS, week) == (holidays, available)
    assert _row(frame, MAKEUP, week) == (makeup, available)


def test_week_spanning_two_years_waits_for_both_notices(frame):
    # 29 December 2019 - 4 January 2020 needs the 2020 notice.
    assert _row(frame, HOLIDAYS, "2019-12-29") == (1, "2019-11-21")


def test_weeks_outside_coverage_get_no_row(frame):
    weeks = frame["week_start"]
    assert weeks.min() == pd.Timestamp("2019-01-06")  # 30 December 2018 is uncovered
    assert weeks.max() == pd.Timestamp("2020-12-20")  # 27 December runs into 2021


def test_ramadan_and_marketing_years(frame):
    # Umm al-Qura Ramadan 1440 begins Monday 6 May 2019.
    assert _row(frame, RAMADAN, "2019-05-05") == (6, "2018-12-01")
    assert _row(frame, RAMADAN, "2019-06-09") == (0, "2018-12-01")
    # Wednesday 5 June 2019: four days into the wheat year.
    value, available = _row(frame, WHEAT, "2019-06-02")
    assert value == pytest.approx(4 / 366)
    assert available == "2018-12-01"
    assert _row(frame, CORN, "2019-09-01")[0] == pytest.approx(3 / 366)


def test_reuploaded_notice_is_dated_to_the_end_of_the_prior_year(payload_dir, raw):
    folder = payload_dir / "calendar_features"
    old = cal.raw_from_payloads(
        holidays={2008: _load(folder / "holiday_2008.json")},
        ramadan={},
        commodities=_load(folder / "fas_commodities.json"),
        start=date(2008, 1, 1),
        end=date(2008, 12, 31),
    )
    assert _row(cal.SOURCE.to_features(old), HOLIDAYS, "2008-03-02") == (0, "2007-12-31")


def test_unlisted_amendment_delays_the_whole_year(raw):
    extra = " https://www.gov.cn/zhengce/zhengceku/202008/content_1.htm"
    raw = raw.copy()
    raw.loc[(raw["kind"] == "cn_notice") & (raw["year"] == 2020), "papers"] += extra
    assert _row(cal.SOURCE.to_features(raw), HOLIDAYS, "2020-06-07") == (0, "2020-08-31")


def test_to_features_survives_the_harness(frame, harness_smoke):
    harness_smoke(frame)


@pytest.mark.network
def test_fetch_live(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(fetch, "SNAPSHOT_ROOT", tmp_path / "snapshots")
    monkeypatch.setattr(fetch, "MANIFEST_PATH", tmp_path / "MANIFEST.json")
    monkeypatch.setattr(fetch, "CACHE_DIR", tmp_path / "cache")
    raw = cal.SOURCE.fetch(start=date(2019, 1, 1), end=date(2020, 12, 31))
    out = cal.SOURCE.to_features(raw)
    assert _row(out, HOLIDAYS, "2020-01-26") == (7, "2020-01-27")
    assert _row(out, RAMADAN, "2019-05-05")[0] == 6


def test_a_year_listed_ahead_of_its_notice_is_skipped_only_beyond_the_weeks(raw, frame):
    """holiday-cn listed 2028 with no notice on 2027-01-01. A year past every requested
    week is skipped; a year a requested week falls in still has no date, and raises."""
    notice = raw.loc[(raw["kind"] == "cn_notice") & (raw["year"] == 2020)].copy()
    ahead = pd.concat([raw, notice.assign(year=2022, papers="")], ignore_index=True)
    pd.testing.assert_frame_equal(cal.SOURCE.to_features(ahead), frame)
    inside = raw.copy()
    inside.loc[(inside["kind"] == "cn_notice") & (inside["year"] == 2020), "papers"] = ""
    with pytest.raises(features.FeatureError, match="cites no notice"):
        cal.SOURCE.to_features(inside)
