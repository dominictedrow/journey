"""Offline tests for :mod:`chokepoint.sources.openmeteo`.

The payloads are hand-built in the shape observed from both endpoints (values invented):
five weeks from Sunday 2019-01-06. The wave series is null for all of week 1 and for one
day of week 3.
"""

from __future__ import annotations

import json
from datetime import date

import httpx
import pandas as pd
import pytest

from chokepoint import features, fetch
from chokepoint.sources import openmeteo

SOURCE = openmeteo.SOURCE


def _load(payload_dir, name):
    return json.loads((payload_dir / "openmeteo" / name).read_text(encoding="utf-8"))


@pytest.fixture
def raw(payload_dir) -> pd.DataFrame:
    blocks = [
        openmeteo.parse_payload(
            _load(payload_dir, "archive_wind.json"), geography="cape", point="agulhas_bank"
        ),
        openmeteo.parse_payload(
            _load(payload_dir, "marine.json"), geography="cape", point="agulhas_bank"
        ),
    ]
    rain = _load(payload_dir, "archive_rain.json")
    blocks += [
        openmeteo.parse_payload(rain, geography="panama_watershed", point=point)
        for point in openmeteo.POINTS["panama_watershed"]
    ]
    return pd.concat(blocks, ignore_index=True)


def _series(frame: pd.DataFrame, geography: str, variable: str) -> pd.Series:
    rows = frame.loc[frame["feature"] == SOURCE.meta.feature(geography, variable)]
    return rows.set_index("week_start")["value"]


def _weeks(*days: str) -> list[pd.Timestamp]:
    return [pd.Timestamp(day) for day in days]


def test_aggregations(raw):
    out = SOURCE.to_features(raw)
    assert _series(out, "cape", "wind_speed_max_mean").iloc[0] == pytest.approx(13.0)
    assert _series(out, "cape", "wind_gust_max").iloc[0] == 36.0
    # Three identical points are averaged, not added.
    assert _series(out, "panama_watershed", "precipitation_sum").tolist() == [7.0] * 5


def test_null_waves_produce_no_rows(raw):
    out = SOURCE.to_features(raw)
    for variable in ("wave_height_max_mean", "wave_height_max"):
        series = _series(out, "cape", variable)
        assert list(series.index) == _weeks("2019-01-13", "2019-01-27", "2019-02-03")
        assert series.tolist() == [2.0, 2.0, 2.0]
    assert (out["value"] != 0).all()


def test_rolling_sum_uses_only_past_full_windows(raw):
    series = _series(SOURCE.to_features(raw), "panama_watershed", "precipitation_sum_28d")
    assert list(series.index) == _weeks("2019-01-27", "2019-02-03")
    assert series.tolist() == [28.0, 28.0]

    later = raw.copy()
    later.loc[later["date"] >= "2019-02-03", "value"] *= 100  # after the first window ends
    changed = _series(SOURCE.to_features(later), "panama_watershed", "precipitation_sum_28d")
    assert changed.iloc[0] == 28.0


def test_day_missing_one_watershed_point_voids_the_week(raw):
    hole = (raw["point"] == "gatun") & (raw["date"] == "2019-01-15")
    out = SOURCE.to_features(raw.loc[~hole])
    assert pd.Timestamp("2019-01-13") not in _series(
        out, "panama_watershed", "precipitation_sum"
    ).index
    # 15 January falls inside both 28-day windows, so neither is emitted.
    assert _series(out, "panama_watershed", "precipitation_sum_28d").empty


def test_available_at_is_eight_days_after_saturday(raw):
    out = SOURCE.to_features(raw)
    assert (out["available_at"] == out["week_start"] + pd.Timedelta(days=14)).all()
    first = out.loc[out["week_start"] == pd.Timestamp("2019-01-06"), "available_at"]
    assert set(first) == {pd.Timestamp("2019-01-20")}


def test_to_features_survives_the_harness(raw, harness_smoke):
    harness_smoke(SOURCE.to_features(raw))


def test_all_null_input_gives_an_empty_frame(raw):
    out = SOURCE.to_features(raw.assign(value=float("nan")))
    assert out.empty
    assert list(out.columns) == list(features.FEATURE_COLUMNS)


def test_points_cover_the_chokepoints():
    assert set(features.CHOKEPOINT_GEOGRAPHY.values()) <= set(openmeteo.POINTS)
    assert isinstance(SOURCE, features.CovariateSource)


def test_fetch_requests_era5_models_once_per_location(monkeypatch, tmp_path):
    monkeypatch.setenv("CHOKEPOINT_NO_SLEEP", "1")
    monkeypatch.setattr(fetch, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(fetch, "SNAPSHOT_ROOT", tmp_path / "snapshots")
    monkeypatch.setattr(fetch, "MANIFEST_PATH", tmp_path / "MANIFEST.json")
    monkeypatch.setattr(fetch, "CACHE_DIR", tmp_path / "cache")
    seen: list[httpx.URL] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url)
        daily = {"time": ["2019-01-06"]}
        daily.update({name: [None] for name in request.url.params["daily"].split(",")})
        return httpx.Response(200, json={"daily": daily})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        raw = SOURCE.fetch(
            start=date(2019, 1, 6),
            end=date(2019, 1, 6),
            snapshot_date=date(2026, 12, 31),
            client=client,
        )

    assert len(seen) == 19  # 8 chokepoints x (wind, waves) + 3 watershed points
    for url in seen:
        expected = "era5_ocean" if url.host.startswith("marine") else "era5"
        assert url.params["models"] == expected
        assert url.params["timezone"] == "UTC"
    assert list(raw.columns) == list(openmeteo.RAW_COLUMNS)
    assert raw["value"].isna().all()
    assert (tmp_path / "snapshots" / "2026-12-31" / "openmeteo.parquet").is_file()
