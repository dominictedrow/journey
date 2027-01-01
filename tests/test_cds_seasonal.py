"""CDS SEAS5. The tidy payload is HAND-BUILT: no real CDS output has been decoded."""

from datetime import date

import httpx
import pandas as pd
import pytest

from chokepoint import features, fetch
from chokepoint.fetch import FetchError
from chokepoint.sources import cds_seasonal

SOURCE = cds_seasonal.SOURCE


@pytest.fixture
def raw(payload_dir):
    return pd.read_csv(payload_dir / "cds_seasonal" / "tidy_handbuilt.csv")


def one(raw, issue, lead=1, variable="total_precipitation"):
    pick = (
        (raw["issue_date"] == issue)
        & (raw["leadtime_month"] == lead)
        & (raw["variable"] == variable)
    )
    return raw.loc[pick]


def test_source_satisfies_the_protocol():
    assert isinstance(SOURCE, features.CovariateSource)
    assert SOURCE.meta.name == "cds_seasonal"


@pytest.mark.parametrize(
    ("issue", "available"),
    [
        ("2022-10-01", "2022-10-13"),
        ("2023-02-01", "2023-02-13"),
        ("2023-03-01", "2023-03-06"),
        ("2023-09-01", "2023-09-06"),
    ],
)
def test_available_at_is_the_release_day_of_the_issue_month(raw, issue, available):
    frame = SOURCE.to_features(one(raw, issue, lead=3))
    assert set(frame["available_at"]) == {pd.Timestamp(available)}


def test_lead_one_is_the_issue_month_and_every_sunday_of_it(raw):
    frame = SOURCE.to_features(one(raw, "2023-03-01", lead=1))
    assert list(frame["week_start"]) == list(
        pd.to_datetime(["2023-03-05", "2023-03-12", "2023-03-19", "2023-03-26"])
    )
    assert set(frame["feature"]) == {
        "cds_seasonal.panama_watershed.precipitation_mm_per_day_lead1m"
    }


def test_target_month_rolls_over_the_year(raw):
    frame = SOURCE.to_features(one(raw, "2022-11-01", lead=3))
    assert frame["week_start"].min() == pd.Timestamp("2023-01-01")
    assert frame["week_start"].max() == pd.Timestamp("2023-01-29")
    assert set(frame["available_at"]) == {pd.Timestamp("2022-11-13")}


def test_unit_conversions(raw):
    frame = SOURCE.to_features(raw.loc[raw["issue_date"] == "2022-10-01"])
    values = frame.groupby("feature")["value"].first()
    assert values["cds_seasonal.panama_watershed.precipitation_mm_per_day_lead1m"] == (
        pytest.approx(8.64)
    )
    assert values["cds_seasonal.panama_watershed.temperature_2m_c_lead1m"] == pytest.approx(27.0)
    assert values["cds_seasonal.nino34.sst_c_lead1m"] == pytest.approx(26.5)


def test_missing_value_emits_no_row(raw):
    block = one(raw, "2023-03-01").assign(value=float("nan"))
    assert SOURCE.to_features(block).empty


@pytest.mark.parametrize(
    "change",
    [
        {"target_month": "2023-04-01"},  # lead 1 read as "next month"
        {"issue_date": "2023-03-06"},
        {"leadtime_month": 7},
        {"box": "nino34"},  # precipitation over the SST box
        {"originating_centre": "ncep"},
    ],
)
def test_bad_rows_are_refused(raw, change):
    with pytest.raises(features.FeatureError):
        SOURCE.to_features(one(raw, "2023-03-01").assign(**change))


def test_to_features_survives_the_harness(raw, harness_smoke):
    harness_smoke(SOURCE.to_features(raw), step=8)


def test_fetch_without_token_says_which_variable(monkeypatch):
    monkeypatch.delenv(cds_seasonal.TOKEN_ENV, raising=False)
    with pytest.raises(FetchError, match=cds_seasonal.TOKEN_ENV):
        SOURCE.fetch(start=date(2024, 1, 1), end=date(2024, 3, 1))


def test_requests_skip_unreleased_runs():
    requests = cds_seasonal._requests(date(2023, 1, 1), date(2024, 12, 1), date(2024, 3, 5))
    watershed = [body for box, body in requests if box == "panama_watershed"]
    assert [(body["year"], body["month"][-1]) for body in watershed] == [
        (["2023"], "12"),
        (["2024"], "02"),
    ]


def fake_cds(seen):
    """Hand-built responses, shaped after ecmwf-datastores-client. Never verified live."""

    def handle(request):
        seen.append(request)
        path = request.url.path
        if request.url.host == "store.invalid":
            return httpx.Response(200, content=b"GRIB")
        if path.endswith("/execution"):
            return httpx.Response(201, json={"jobID": "j1", "status": "accepted"})
        if path.endswith("/results"):
            value = {"href": "https://store.invalid/a.grib", "file:size": 4}
            return httpx.Response(200, json={"asset": {"value": value}})
        return httpx.Response(200, json={"jobID": "j1", "status": "successful"})

    return httpx.Client(transport=httpx.MockTransport(handle))


@pytest.fixture
def offline(monkeypatch, tmp_path):
    monkeypatch.setenv(cds_seasonal.TOKEN_ENV, "not-a-real-token")
    monkeypatch.setenv("CHOKEPOINT_NO_SLEEP", "1")
    monkeypatch.setattr(fetch, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(fetch, "SNAPSHOT_ROOT", tmp_path / "snapshots")
    monkeypatch.setattr(fetch, "MANIFEST_PATH", tmp_path / "MANIFEST.json")
    monkeypatch.setattr(fetch, "CACHE_DIR", tmp_path / "cache")
    return tmp_path


def test_fetch_downloads_then_names_the_missing_decoder(offline):
    seen: list[httpx.Request] = []
    with pytest.raises(FetchError, match="cfgrib"):
        SOURCE.fetch(start=date(2024, 1, 1), end=date(2024, 3, 1), client=fake_cds(seen))
    assert len(list((offline / "cache" / "cds_seasonal").glob("*.grib"))) == 2
    for request in seen:
        is_store = request.url.host == "store.invalid"
        assert ("private-token" in request.headers) != is_store
    assert not (offline / "MANIFEST.json").exists()


def test_fetch_snapshots_once_a_decoder_exists(offline, monkeypatch, raw):
    monkeypatch.setattr(cds_seasonal, "_decode", lambda files: raw)
    SOURCE.fetch(
        start=date(2024, 1, 1),
        end=date(2024, 3, 1),
        snapshot_date=date(2024, 4, 1),
        client=fake_cds([]),
    )
    assert (offline / "snapshots" / "2024-04-01" / "cds_seasonal.parquet").is_file()
