"""Offline tests of the economic source. The payloads are hand-built in each upstream shape."""

from __future__ import annotations

import json
import os
from datetime import date, timedelta

import pandas as pd
import pytest

from chokepoint import features, fetch
from chokepoint.sources import economic
from chokepoint.sources.economic import SOURCE


def _rows(path):
    return json.loads(path.read_text())["response"]["data"]


@pytest.fixture
def raw(payload_dir) -> pd.DataFrame:
    folder = payload_dir / "economic"
    return pd.concat(
        [
            economic.parse_eia_spot(_rows(folder / "eia_spot.json")),
            economic.parse_steo(_rows(folder / "steo.json"), retrieved=date(2024, 1, 10)),
            economic.parse_gscpi(folder / "gscpi.csv"),
            economic.parse_gpr(folder / "gpr.dta"),
            economic.parse_tpu(folder / "tpu.csv"),
            economic.parse_cli(folder / "cli.csv"),
        ],
        ignore_index=True,
    )


def _one(frame, feature, week):
    hit = frame.loc[(frame["feature"] == feature) & (frame["week_start"] == pd.Timestamp(week))]
    assert len(hit) == 1, (feature, week, len(hit))
    return hit.iloc[0]


@pytest.mark.parametrize(
    ("feature", "week", "available", "value"),
    [
        # Week of 7 Jan 2024 ends Saturday 13 Jan.
        ("economic.global.brent_usd_bbl", "2024-01-07", "2024-01-18", 80.2),
        ("economic.global.gpr_index", "2024-01-07", "2024-01-16", 103.0),
        ("economic.us.trade_policy_uncertainty", "2024-01-07", "2024-01-20", 203.0),
        # First release, not the later revision; fourth US business day.
        ("economic.global.gscpi", "2023-11-05", "2024-01-05", 0.10),
        ("economic.global.gscpi", "2024-01-07", "2024-02-06", 0.30),
        ("economic.global.gscpi", "2024-02-04", "2024-03-06", 0.40),
        ("economic.us.cli", "2023-11-05", "2024-01-15", 100.1),
        ("economic.asia.cli", "2023-12-31", "2024-02-15", 99.5),
        # Retrieved 10 Jan 2024; the target month is in the week, the date is the retrieval.
        ("economic.global.brent_fcst_usd_bbl_lead0m", "2024-01-28", "2024-01-10", 80.0),
        ("economic.china.oil_consumption_fcst_mbd_lead2m", "2024-03-31", "2024-01-10", 18.0),
    ],
)
def test_available_at(raw, feature, week, available, value):
    row = _one(SOURCE.to_features(raw), feature, week)
    assert row["available_at"] == pd.Timestamp(available)
    assert row["value"] == pytest.approx(value)


def test_monthly_values_cover_every_sunday_of_the_month(raw):
    out = SOURCE.to_features(raw)
    december = out.loc[(out["feature"] == "economic.us.cli") & (out["week_start"].dt.month == 12)]
    assert [day.day for day in december["week_start"]] == [3, 10, 17, 24, 31]


def test_partial_calendar_week_emits_no_row(raw):
    short = raw.loc[~((raw["subsource"] == "gpr") & (raw["date"] == pd.Timestamp("2024-01-20")))]
    out = SOURCE.to_features(short)
    gpr = out.loc[out["feature"] == "economic.global.gpr_index", "week_start"]
    assert list(gpr) == [pd.Timestamp("2024-01-07")]


def test_a_later_snapshot_of_the_same_month_does_not_replace_or_collide(raw):
    later = raw.loc[raw["subsource"] == "steo"].assign(
        vintage=pd.Timestamp("2024-01-25"), value=1.0
    )
    out = SOURCE.to_features(pd.concat([raw, later], ignore_index=True))
    row = _one(out, "economic.global.brent_fcst_usd_bbl_lead0m", "2024-01-07")
    assert (row["value"], row["available_at"]) == (80.0, pd.Timestamp("2024-01-10"))


def test_any_one_subsource_is_enough_and_meta_covers_every_feature(raw):
    for name, part in raw.groupby("subsource"):
        out = SOURCE.to_features(part)
        assert not out.empty, name
        for feature in out["feature"].unique():
            _, geography, variable = features.parse_feature_name(feature)
            assert geography in SOURCE.meta.geographies
            assert variable in SOURCE.meta.variables
    assert isinstance(SOURCE, features.CovariateSource)


def test_to_features_survives_the_harness(raw, harness_smoke):
    harness_smoke(SOURCE.to_features(raw))


def test_fetch_keeps_what_answers(monkeypatch, tmp_path, payload_dir):
    monkeypatch.delenv("EIA_API_KEY", raising=False)
    for attribute, value in {
        "SNAPSHOT_ROOT": tmp_path / "snapshots",
        "MANIFEST_PATH": tmp_path / "MANIFEST.json",
        "PROJECT_ROOT": tmp_path,
        "CACHE_DIR": tmp_path / "cache",
    }.items():
        monkeypatch.setattr(fetch, attribute, value)

    def fake_file(url, *, source, fname):
        if fname.startswith("tpu"):
            raise OSError("down")
        stem = "gpr.dta" if fname.startswith("gpr") else f"{fname.split('_')[0]}.csv"
        return payload_dir / "economic" / stem

    monkeypatch.setattr(fetch, "fetch_file", fake_file)
    with pytest.warns(UserWarning, match="skipped"):
        out = SOURCE.fetch(start=date(2023, 1, 1), end=date(2024, 12, 31))
    assert set(out["subsource"]) == {"gscpi", "gpr", "oecd_cli"}
    note = fetch.read_manifest()["entries"][0]["note"]
    assert note == "missing sub-sources: eia_spot, steo, tpu"


def test_eia_errors_do_not_print_the_key(monkeypatch):
    monkeypatch.setenv("EIA_API_KEY", "sentinel-value")

    def refuse(url, params, **kwargs):
        raise fetch.FetchError(f"403 for {url}?api_key={params['api_key']}")

    monkeypatch.setattr(fetch, "get_json", refuse)
    with pytest.raises(fetch.FetchError) as caught:
        economic._eia_rows(economic.EIA_SPOT_URL, "series", economic.SPOT_SERIES, {}, None)
    assert "sentinel-value" not in str(caught.value)


@pytest.mark.network
@pytest.mark.skipif(not os.environ.get("EIA_API_KEY"), reason="EIA_API_KEY is not set")
def test_live_eia_series_ids_exist():
    start = (date.today() - timedelta(days=30)).isoformat()
    spot = economic._eia_rows(
        economic.EIA_SPOT_URL,
        "series",
        economic.SPOT_SERIES,
        {"frequency": "daily", "start": start},
        None,
    )
    assert set(economic.parse_eia_spot(spot)["series"]) == set(economic.SPOT_SERIES)
    steo = economic._eia_rows(
        economic.EIA_STEO_URL,
        "seriesId",
        economic.STEO_SERIES,
        {"frequency": "monthly", "start": f"{date.today():%Y-%m}"},
        None,
    )
    assert set(economic.parse_steo(steo, retrieved=date.today())["series"]) == set(
        economic.STEO_SERIES
    )
