"""Tests for Wave 1 Task D8 (ALFRED first-published US macro vintages downloader)."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import pytest

from contracts.asof import asof_join_series
from contracts.schemas import SERIES_COLUMNS, SERIES_SCHEMA, read_parquet
from contracts.validators import validate_series
from src.ingest.common import RateLimitedClient
from src.ingest.d8_alfred_macro.downloader import (
    D8_SERIES_SPECS,
    SPECS_BY_ID,
    AlfredClient,
    AlfredDownloader,
    AlfredSeriesSpec,
    at_et_utc,
    build_vintage_windows,
    normalize_observations_to_series,
    parse_fred_value,
)


class _FakeResponse:
    def __init__(self, status_code: int, payload: dict[str, Any]) -> None:
        self.status_code = status_code
        self._payload = payload
        self.content = json.dumps(payload).encode("utf-8")
        self.text = self.content.decode("utf-8")
        self.headers: dict[str, str] = {}

    def json(self) -> dict[str, Any]:
        return self._payload


class _FakeHttpClient(RateLimitedClient):
    def __init__(self, handler: Any) -> None:
        super().__init__(rps=100.0, max_retries=0)
        self._handler = handler
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def get(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> httpx.Response:  # type: ignore[override]
        p = dict(params or {})
        self.calls.append((url, p))
        return self._handler(url, p)  # type: ignore[return-value]


def test_d8_specs_cover_all_required_series() -> None:
    expected_ids = {
        "CPIAUCSL",
        "UNRATE",
        "GDP",
        "A191RL1Q225SBEA",
        "CSUSHPINSA",
        "HOUST",
        "SOFR",
        "DGS10",
        "DGS2",
        "FEDFUNDS",
        "DTWEXBGS",
        "WALCL",
        "M2SL",
        "UMCSENT",
        "INDPRO",
    }
    actual_ids = {s.series_id for s in D8_SERIES_SPECS}
    assert actual_ids == expected_ids
    fields = [s.field for s in D8_SERIES_SPECS]
    assert len(fields) == len(set(fields)), "Every FRED series must have a unique field name"
    assert all(s.asset_id == "MACRO" for s in D8_SERIES_SPECS)
    assert SPECS_BY_ID["INDPRO"].field == "world_industrial_production"


def test_parse_fred_value_and_dst_timestamps() -> None:
    assert parse_fred_value("238.107") == pytest.approx(238.107)
    assert parse_fred_value(".") is None
    assert parse_fred_value("") is None
    assert parse_fred_value(None) is None
    assert parse_fred_value("nan") is None

    # Winter EST (UTC-5): 09:15 ET -> 14:15 UTC
    winter = at_et_utc(date(2020, 1, 15), "09:15")
    assert winter == pd.Timestamp("2020-01-15T14:15:00Z")
    # Summer EDT (UTC-4): 09:15 ET -> 13:15 UTC
    summer = at_et_utc(date(2020, 7, 15), "09:15")
    assert summer == pd.Timestamp("2020-07-15T13:15:00Z")


def test_build_vintage_windows_splits_contiguously() -> None:
    vintages = [date(2020, 1, 1), date(2020, 1, 2), date(2020, 1, 5), date(2020, 1, 8), date(2020, 1, 10)]
    wins = build_vintage_windows(vintages, max_vintages=2, realtime_end="9999-12-31")
    assert len(wins) == 3
    assert wins[0][2:] == ("2020-01-01", "2020-01-04")
    assert wins[1][2:] == ("2020-01-05", "2020-01-09")
    assert wins[2][2:] == ("2020-01-10", "9999-12-31")


def test_normalize_selects_earliest_first_published_vintage_and_enforces_causality() -> None:
    spec = SPECS_BY_ID["CPIAUCSL"]
    # Provide revised vintage FIRST in the input list to prove sorting picks earliest known_time
    obs = [
        {"date": "2020-03-01", "realtime_start": "2021-02-10", "value": "259.050"},
        {"date": "2020-03-01", "realtime_start": "2020-04-10", "value": "258.115"},
        {"date": "2020-04-01", "realtime_start": "2020-05-12", "value": "."},
        {"date": "2020-04-01", "realtime_start": "2020-05-13", "value": "256.389"},
        # Anomalous pre-period realtime_start must still satisfy known_time >= event_time
        {"date": "2020-05-01", "realtime_start": "2020-04-28", "value": "255.000"},
    ]
    df = normalize_observations_to_series(obs, spec)
    assert list(df.columns) == list(SERIES_COLUMNS)
    validate_series(df, allow_nan_values=False)
    assert (df["known_time"] >= df["event_time"]).all()
    assert len(df) == 3

    # March 2020 must keep the 2020-04-10 initial release (258.115), NOT the 2021 revision (259.050)
    mar = df.loc[df["event_time"] == pd.Timestamp("2020-03-01T00:00:00Z")].iloc[0]
    assert mar["value"] == pytest.approx(258.115)
    assert mar["known_time"] == pd.Timestamp("2020-04-10T13:15:00Z")
    assert mar["source"] == "alfred:CPIAUCSL"

    # April 2020 skipped the '.' placeholder and kept the earliest numeric publication
    apr = df.loc[df["event_time"] == pd.Timestamp("2020-04-01T00:00:00Z")].iloc[0]
    assert apr["value"] == pytest.approx(256.389)

    # May 2020 clamped so known_time >= event_time
    may = df.loc[df["event_time"] == pd.Timestamp("2020-05-01T00:00:00Z")].iloc[0]
    assert may["known_time"] >= may["event_time"]

    # Verify PIT asof join never leaks before known_time
    queries = pd.DataFrame(
        {
            "asset_id": ["MACRO", "MACRO"],
            "field": ["us_cpi_index", "us_cpi_index"],
            "run_time": pd.to_datetime(
                ["2020-04-10T13:00:00Z", "2020-04-10T13:15:00Z"],
                utc=True,
            ),
        }
    )
    joined = asof_join_series(queries, df, first_published_only=True)
    assert pd.isna(joined.loc[0, "value"])
    assert joined.loc[1, "value"] == pytest.approx(258.115)


def test_client_splits_window_on_400_and_never_writes_api_key(tmp_path: Path) -> None:
    def handler(url: str, params: dict[str, Any]) -> _FakeResponse:
        if "observations" in url:
            rt_s = params["realtime_start"]
            rt_e = params["realtime_end"]
            if rt_s == "2020-01-01" and rt_e == "2020-01-10":
                return _FakeResponse(
                    400,
                    {
                        "error_code": 400,
                        "error_message": "Bad Request. There are 2500 vintage dates. This exceeds 2000.",
                    },
                )
            if rt_s == "2020-01-01":
                return _FakeResponse(
                    200,
                    {
                        "count": 1,
                        "observations": [
                            {"date": "2020-01-02", "realtime_start": "2020-01-03", "value": "1.88"}
                        ],
                    },
                )
            return _FakeResponse(
                200,
                {
                    "count": 1,
                    "observations": [
                        {"date": "2020-01-06", "realtime_start": "2020-01-07", "value": "1.81"}
                    ],
                },
            )
        raise AssertionError(f"Unexpected URL {url}")

    secret_key = "SUPER_SECRET_TEST_KEY_DO_NOT_SAVE"
    http = _FakeHttpClient(handler)
    with AlfredClient(secret_key, http_client=http) as client:
        obs = client.fetch_observations_window(
            "DGS10",
            obs_start="2020-01-01",
            obs_end="2020-01-10",
            rt_start="2020-01-01",
            rt_end="2020-01-10",
            raw_dir=tmp_path,
            window_tag="w000",
        )
    assert len(obs) == 2
    raw_files = list(tmp_path.glob("obs_*.json"))
    assert len(raw_files) == 2
    for rf in raw_files:
        assert secret_key not in rf.read_text(encoding="utf-8")


def test_downloader_resumes_after_interruption_and_validates_parquet(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("src.ingest.common.WAITING_FOR_DOM_PATH", tmp_path / "waiting-for-dom.md")
    monkeypatch.setattr(
        "src.ingest.d8_alfred_macro.downloader.check_disk_budget",
        lambda estimated_gb, data_dir=None: (True, 500.0, "OK"),
    )
    specs = (
        AlfredSeriesSpec("CPIAUCSL", "us_cpi_index", "MACRO", "09:15", "cpi"),
        AlfredSeriesSpec("DGS10", "us_10y_yield", "MACRO", "18:00", "rates"),
    )
    raw_dir = tmp_path / "raw"
    clean_path = tmp_path / "clean" / "series.parquet"

    def handler_interrupt(url: str, params: dict[str, Any]) -> _FakeResponse:
        sid = params["series_id"]
        if sid == "CPIAUCSL":
            return _FakeResponse(
                200,
                {
                    "count": 1,
                    "observations": [
                        {"date": "2024-01-01", "realtime_start": "2024-02-13", "value": "309.685"}
                    ],
                },
            )
        raise RuntimeError("Simulated network outage on DGS10")

    dl1 = AlfredDownloader(
        api_key="dummy-key",
        specs=specs,
        raw_dir=raw_dir,
        clean_path=clean_path,
        http_client=_FakeHttpClient(handler_interrupt),
    )
    with pytest.raises(RuntimeError, match="Simulated network outage"):
        dl1.download_all(obs_start="2024-01-01", obs_end="2024-03-01", realtime_start="2024-01-01")

    # Resume with second client: CPIAUCSL must NOT be re-requested over HTTP
    http2 = _FakeHttpClient(
        lambda url, params: _FakeResponse(
            200,
            {
                "count": 1,
                "observations": [
                    {"date": "2024-01-02", "realtime_start": "2024-01-03", "value": "3.95"}
                ],
            },
        )
    )
    dl2 = AlfredDownloader(
        api_key="dummy-key",
        specs=specs,
        raw_dir=raw_dir,
        clean_path=clean_path,
        http_client=http2,
    )
    df = dl2.download_all(obs_start="2024-01-01", obs_end="2024-03-01", realtime_start="2024-01-01")
    requested_series = {params["series_id"] for _, params in http2.calls}
    assert requested_series == {"DGS10"}
    assert len(df) == 2
    validate_series(df, allow_nan_values=False)

    loaded = read_parquet(clean_path, "series")
    assert len(loaded) == 2
    import pyarrow.parquet as pq

    pq_schema = pq.read_schema(clean_path)
    assert pq_schema.equals(SERIES_SCHEMA, check_metadata=False)


def test_downloader_respects_disk_budget_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    waiting_file = tmp_path / "waiting-for-dom.md"
    monkeypatch.setattr("src.ingest.common.WAITING_FOR_DOM_PATH", waiting_file)
    dl = AlfredDownloader(
        api_key="dummy-key",
        specs=(SPECS_BY_ID["CPIAUCSL"],),
        raw_dir=tmp_path / "raw",
        clean_path=tmp_path / "clean" / "series.parquet",
    )
    with pytest.raises(RuntimeError, match="Exceeds|exceeds"):
        dl.download_all(estimated_gb=25.0)
    assert waiting_file.is_file()
    assert "[D8]" in waiting_file.read_text(encoding="utf-8")


def test_indpro_world_industrial_production_normalization() -> None:
    spec = SPECS_BY_ID["INDPRO"]
    obs = [
        {"date": "2024-01-01", "realtime_start": "2024-03-15", "value": "102.9"},
        {"date": "2024-01-01", "realtime_start": "2024-02-15", "value": "103.1"},
    ]
    df = normalize_observations_to_series(obs, spec)
    validate_series(df, allow_nan_values=False)
    assert len(df) == 1
    row = df.iloc[0]
    assert row["asset_id"] == "MACRO"
    assert row["field"] == "world_industrial_production"
    assert row["source"] == "alfred:INDPRO"
    assert row["value"] == pytest.approx(103.1)
    # 10:00 EST -> 15:00 UTC (conservative after 09:15 ET Fed G.17 release)
    assert row["known_time"] == pd.Timestamp("2024-02-15T15:00:00Z")


def test_real_downloaded_parquet_if_present() -> None:
    clean_path = Path(__file__).resolve().parents[2] / "data" / "clean" / "d8_alfred_macro" / "series.parquet"
    if not clean_path.is_file():
        pytest.skip("Full D8 series.parquet not yet downloaded")
    df = read_parquet(clean_path, "series")
    validate_series(df, allow_nan_values=False)
    assert (df["known_time"] >= df["event_time"]).all()
    assert df["source"].nunique() == len(D8_SERIES_SPECS)
    assert "world_industrial_production" in set(df["field"].unique())
    assert not df.duplicated(subset=["asset_id", "field", "event_time"]).any()
