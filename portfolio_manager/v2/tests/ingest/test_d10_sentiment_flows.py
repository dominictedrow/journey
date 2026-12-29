"""Unit and integration tests for Wave 1 Task D10 downloader."""

from __future__ import annotations

import io
import json
import zipfile
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from contracts.schemas import SERIES_COLUMNS, SERIES_SCHEMA, read_parquet
from contracts.validators import validate_series
from src.ingest.d10_sentiment_flows import downloader as d10
from src.paths import DATA_CLEAN_DIR


class _FakeResponse:
    def __init__(
        self,
        *,
        status_code: int = 200,
        content: bytes = b"",
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status_code = status_code
        self.content = content
        self.headers = headers or {}

    @property
    def text(self) -> str:
        return self.content.decode("utf-8", errors="replace")

    def json(self) -> Any:
        return json.loads(self.text)

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class _FakeRateLimitedClient:
    def __init__(self, routes: dict[str, _FakeResponse]) -> None:
        self.routes = routes
        self.calls: list[str] = []

    def get(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> _FakeResponse:
        self.calls.append(url)
        for key, resp in self.routes.items():
            if key in url:
                return resp
        return _FakeResponse(status_code=404, content=b"not found")

    def close(self) -> None:
        pass


def _make_cftc_csv() -> str:
    header = (
        "Market_and_Exchange_Names,As_of_Date_In_Form_YYMMDD,Report_Date_as_YYYY-MM-DD,"
        "CFTC_Contract_Market_Code,Open_Interest_All,"
        "Asset_Mgr_Positions_Long_All,Asset_Mgr_Positions_Short_All,"
        "Lev_Money_Positions_Long_All,Lev_Money_Positions_Short_All"
    )
    rows = [
        # Winter EST Tuesday 2025-01-07 -> Friday 2025-01-10 15:30 EST = 20:30 UTC
        "E-MINI S&P 500 - CHICAGO MERCANTILE EXCHANGE,250107,2025-01-07,13874A,2000000,1100000,300000,200000,400000",
        # Summer EDT Tuesday 2025-07-08 -> Friday 2025-07-11 15:30 EDT = 19:30 UTC
        "E-MINI S&P 500 - CHICAGO MERCANTILE EXCHANGE,250708,2025-07-08,13874A,2000000,1200000,200000,150000,350000",
        # CME Bitcoin Tuesday 2025-07-08 -> Friday 2025-07-11 19:30 UTC
        "BITCOIN - CHICAGO MERCANTILE EXCHANGE,250708,2025-07-08,133741,20000,7000,1000,2000,4000",
        # Unrelated market that should be filtered out
        "SOFR-3M - CHICAGO MERCANTILE EXCHANGE,250708,2025-07-08,134741,100000,1000,1000,1000,1000",
    ]
    return "\n".join([header, *rows]) + "\n"


def _make_zip_bytes(filename: str, payload: bytes) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(filename, payload)
    return buf.getvalue()


def test_cftc_tuesday_event_to_friday_1530_et_known_time() -> None:
    # EST: 2025-01-07 (Tue) -> 2025-01-10 (Fri) 15:30 EST == 20:30:00Z
    kt_winter = d10.cftc_release_known_time(date(2025, 1, 7))
    assert kt_winter == pd.Timestamp("2025-01-10T20:30:00Z")

    # EDT: 2025-07-08 (Tue) -> 2025-07-11 (Fri) 15:30 EDT == 19:30:00Z
    kt_summer = d10.cftc_release_known_time(date(2025, 7, 8))
    assert kt_summer == pd.Timestamp("2025-07-11T19:30:00Z")

    df = d10.parse_cftc_tff_csv(
        _make_cftc_csv(),
        start_date="2025-01-01",
        now_utc=datetime(2025, 7, 12, 0, 0, tzinfo=UTC),
    )
    validate_series(df, allow_nan_values=False)
    assert len(df) == 3

    sp = df[df["field"] == "cftc_sp500_net_pos"].sort_values("event_time").reset_index(drop=True)
    assert sp.loc[0, "event_time"] == pd.Timestamp("2025-01-07T00:00:00Z")
    assert sp.loc[0, "known_time"] == pd.Timestamp("2025-01-10T20:30:00Z")
    # ((1.1M - 0.3M) + (0.2M - 0.4M)) / 2.0M * 100 = 30.0
    assert sp.loc[0, "value"] == pytest.approx(30.0)
    assert sp.loc[1, "event_time"] == pd.Timestamp("2025-07-08T00:00:00Z")
    assert sp.loc[1, "known_time"] == pd.Timestamp("2025-07-11T19:30:00Z")
    # ((1.2M - 0.2M) + (0.15M - 0.35M)) / 2.0M * 100 = 40.0
    assert sp.loc[1, "value"] == pytest.approx(40.0)

    btc = df[df["field"] == "cftc_btc_net_pos"].iloc[0]
    assert btc["event_time"] == pd.Timestamp("2025-07-08T00:00:00Z")
    assert btc["known_time"] == pd.Timestamp("2025-07-11T19:30:00Z")
    # ((7000 - 1000) + (2000 - 4000)) / 20000 * 100 = 20.0
    assert btc["value"] == pytest.approx(20.0)

    # Verify strict cutoff: querying before Friday 19:30Z hides the July 8 report
    df_pre_release = d10.parse_cftc_tff_csv(
        _make_cftc_csv(),
        start_date="2025-01-01",
        now_utc=datetime(2025, 7, 11, 18, 0, tzinfo=UTC),
    )
    assert len(df_pre_release) == 1
    assert df_pre_release.iloc[0]["event_time"] == pd.Timestamp("2025-01-07T00:00:00Z")


def test_sosovalue_t_plus_1_known_time_and_farside_merge() -> None:
    # EST: 2026-12-24 -> 2026-12-25 09:00 EST == 14:00:00Z
    assert d10.sosovalue_known_time(date(2026, 12, 24)) == pd.Timestamp("2026-12-25T14:00:00Z")
    # EDT: 2024-07-23 -> 2024-07-24 09:00 EDT == 13:00:00Z
    assert d10.sosovalue_known_time(date(2024, 7, 23)) == pd.Timestamp("2024-07-24T13:00:00Z")

    soso_btc = d10.parse_sosovalue_json(
        {
            "code": 0,
            "message": "success",
            "data": [
                {"date": "2026-12-24", "total_net_inflow": 281710395.5},
                {"date": "2026-12-25", "total_net_inflow": None},  # unsettled
            ],
        }
    )
    assert soso_btc == {date(2026, 12, 24): pytest.approx(281710395.5)}

    farside_btc_html = """
    <html><body><table>
      <thead><tr><th>Date</th><th>IBIT</th><th>Total</th></tr></thead>
      <tbody>
        <tr><td>11 Jan 2024</td><td>111.7</td><td>655.3</td></tr>
        <tr><td>22 Dec 2026</td><td>(50.0)</td><td>(77.3)</td></tr>
        <tr><td>24 Dec 2026</td><td>135.7</td><td>281.7</td></tr>
        <tr><td>Total</td><td>59658</td><td>49146</td></tr>
      </tbody>
    </table></body></html>
    """
    farside_eth_html = """
    <html><body><table>
      <thead><tr><th>Date</th><th>ETHA</th><th>Total</th></tr></thead>
      <tbody>
        <tr><td>23 Jul 2024</td><td>266.5</td><td>106.6</td></tr>
        <tr><td>22 Dec 2026</td><td>(10.0)</td><td>-</td></tr>
        <tr><td>24 Dec 2026</td><td>20.0</td><td>36.4</td></tr>
      </tbody>
    </table></body></html>
    """
    fs_btc = d10.parse_farside_html(farside_btc_html)
    fs_eth = d10.parse_farside_html(farside_eth_html)
    assert fs_btc[date(2024, 1, 11)] == pytest.approx(655_300_000.0)
    assert fs_btc[date(2026, 12, 22)] == pytest.approx(-77_300_000.0)
    assert fs_eth[date(2026, 12, 22)] == pytest.approx(0.0)

    df = d10.build_crypto_etf_flows_df(
        soso_btc,
        {date(2026, 12, 24): 36412740.0},
        fs_btc,
        fs_eth,
        now_utc=datetime(2026, 12, 27, 0, 0, tzinfo=UTC),
    )
    validate_series(df, allow_nan_values=False)
    assert len(df) == 4
    r_dec24 = df[df["event_time"] == pd.Timestamp("2026-12-24T05:00:00Z")].iloc[0]
    assert r_dec24["value"] == pytest.approx(281710395.5 + 36412740.0)
    assert r_dec24["known_time"] == pd.Timestamp("2026-12-25T14:00:00Z")
    assert r_dec24["source"] == "sosovalue"
    r_jan11 = df[df["event_time"] == pd.Timestamp("2024-01-11T05:00:00Z")].iloc[0]
    assert r_jan11["source"] == "farside"
    assert r_jan11["known_time"] == pd.Timestamp("2024-01-12T14:00:00Z")


def test_fear_greed_parser() -> None:
    payload = {
        "name": "Fear and Greed Index",
        "data": [
            {"value": "16", "value_classification": "Extreme Fear", "timestamp": "1798329600"},  # 2026-12-27
            {"value": "55", "value_classification": "Greed", "timestamp": "1517443200"},  # 2018-02-01
        ],
    }
    df = d10.parse_fear_greed_json(
        payload,
        start_date="2018-02-01",
        now_utc=datetime(2026, 12, 27, 1, 0, tzinfo=UTC),
    )
    validate_series(df, allow_nan_values=False)
    assert len(df) == 2
    assert df.iloc[0]["field"] == "fear_greed_index"
    assert df.iloc[0]["event_time"] == pd.Timestamp("2018-02-01T00:00:00Z")
    assert df.iloc[0]["known_time"] == pd.Timestamp("2018-02-01T00:05:00Z")
    assert df.iloc[0]["value"] == pytest.approx(55.0)
    assert df.iloc[1]["value"] == pytest.approx(16.0)


def test_cftc_holiday_fridays_and_shutdown_delays() -> None:
    # Good Friday 2024-03-29 -> Monday 2024-04-01 15:30 EDT == 19:30:00Z
    assert d10.cftc_release_known_time(date(2024, 3, 26)) == pd.Timestamp("2024-04-01T19:30:00Z")
    # Christmas Day Friday 2020-12-25 -> Monday 2020-12-28 15:30 EST == 20:30:00Z
    assert d10.cftc_release_known_time(date(2020, 12, 22)) == pd.Timestamp("2020-12-28T20:30:00Z")
    # Christmas Day Friday 2026-12-25 -> Monday 2026-12-28 15:30 EST == 20:30:00Z
    assert d10.cftc_release_known_time(date(2026, 12, 21)) == pd.Timestamp("2026-12-28T20:30:00Z")
    # New Year's Day Friday 2021-01-01 -> Monday 2021-01-04 15:30 EST == 20:30:00Z
    assert d10.cftc_release_known_time(date(2020, 12, 29)) == pd.Timestamp("2021-01-04T20:30:00Z")
    # Juneteenth observed Friday 2021-06-18 -> Monday 2021-06-21 15:30 EDT == 19:30:00Z
    assert d10.cftc_release_known_time(date(2021, 6, 15)) == pd.Timestamp("2021-06-21T19:30:00Z")
    # Juneteenth Friday 2026-06-19 -> Monday 2026-06-22 15:30 EDT == 19:30:00Z
    assert d10.cftc_release_known_time(date(2026, 6, 16)) == pd.Timestamp("2026-06-22T19:30:00Z")
    # Independence Day observed Friday 2020-07-03 -> Monday 2020-07-06 15:30 EDT == 19:30:00Z
    assert d10.cftc_release_known_time(date(2020, 6, 30)) == pd.Timestamp("2020-07-06T19:30:00Z")
    # Christmas Eve observed Friday 2021-12-24 -> Monday 2021-12-27 15:30 EST == 20:30:00Z
    assert d10.cftc_release_known_time(date(2021, 12, 21)) == pd.Timestamp("2021-12-27T20:30:00Z")
    # Thanksgiving week Thursday 2024-11-28 -> Monday 2024-12-02 15:30 EST == 20:30:00Z
    assert d10.cftc_release_known_time(date(2024, 11, 26)) == pd.Timestamp("2024-12-02T20:30:00Z")

    # 2018-2019 US federal shutdown catch-up release schedule
    assert d10.cftc_release_known_time(date(2018, 12, 24)) == pd.Timestamp("2019-02-01T20:30:00Z")
    assert d10.cftc_release_known_time(date(2018, 12, 31)) == pd.Timestamp("2019-02-05T20:30:00Z")
    assert d10.cftc_release_known_time(date(2019, 1, 8)) == pd.Timestamp("2019-02-08T20:30:00Z")
    assert d10.cftc_release_known_time(date(2019, 1, 15)) == pd.Timestamp("2019-02-15T20:30:00Z")
    assert d10.cftc_release_known_time(date(2019, 1, 29)) == pd.Timestamp("2019-03-01T20:30:00Z")
    assert d10.cftc_release_known_time(date(2019, 2, 5)) == pd.Timestamp("2019-03-05T20:30:00Z")
    assert d10.cftc_release_known_time(date(2019, 2, 26)) == pd.Timestamp("2019-03-08T20:30:00Z")

    # Oct-Dec 2025 US federal shutdown catch-up release schedule
    assert d10.cftc_release_known_time(date(2025, 9, 30)) == pd.Timestamp("2025-11-19T20:30:00Z")
    assert d10.cftc_release_known_time(date(2025, 10, 7)) == pd.Timestamp("2025-11-21T20:30:00Z")
    assert d10.cftc_release_known_time(date(2025, 11, 10)) == pd.Timestamp("2025-12-10T20:30:00Z")


def test_move_parser_uses_bar_close_plus_1s() -> None:
    # 2026-12-23 (regular 16:30 EST = 21:30Z bond close), 2026-12-24 (early 14:30 EST = 19:30Z bond close)
    ts_dec23 = int(datetime(2026, 12, 23, 14, 30, tzinfo=UTC).timestamp())
    ts_dec24 = int(datetime(2026, 12, 24, 14, 30, tzinfo=UTC).timestamp())
    ts_null = int(datetime(2026, 11, 11, 14, 30, tzinfo=UTC).timestamp())
    # Yahoo regularMarketTime = 2026-12-24 19:17:15Z (14:17:15 EST) -> must remain <= known_time
    rmt_dec24 = 1798139835
    payload = {
        "chart": {
            "result": [
                {
                    "meta": {"regularMarketTime": rmt_dec24},
                    "timestamp": [ts_null, ts_dec23, ts_dec24],
                    "indicators": {"quote": [{"close": [None, 85.05, 82.73]}]},
                }
            ],
            "error": None,
        }
    }
    df = d10.parse_yahoo_move_json(
        payload,
        start_date="2026-01-01",
        now_utc=datetime(2026, 12, 25, 0, 0, tzinfo=UTC),
    )
    validate_series(df, allow_nan_values=False)
    assert len(df) == 2
    assert df.iloc[0]["event_time"] == pd.Timestamp("2026-12-23T21:30:00Z")
    assert df.iloc[0]["known_time"] == pd.Timestamp("2026-12-23T21:30:01Z")
    assert df.iloc[1]["event_time"] == pd.Timestamp("2026-12-24T19:30:00Z")
    assert df.iloc[1]["known_time"] == pd.Timestamp("2026-12-24T19:30:01Z")
    assert df.iloc[1]["known_time"] > pd.Timestamp(rmt_dec24, unit="s", tz="UTC")
    assert df.iloc[1]["value"] == pytest.approx(82.73)

    # Late regularMarketTime after 14:30 EST must clamp known_time >= regularMarketTime + 1s
    late_rmt = int(datetime(2026, 12, 24, 19, 45, 10, tzinfo=UTC).timestamp())
    payload_late = {
        "chart": {
            "result": [
                {
                    "meta": {"regularMarketTime": late_rmt},
                    "timestamp": [ts_dec24],
                    "indicators": {"quote": [{"close": [82.73]}]},
                }
            ],
            "error": None,
        }
    }
    df_late = d10.parse_yahoo_move_json(
        payload_late,
        start_date="2026-01-01",
        now_utc=datetime(2026, 12, 25, 0, 0, tzinfo=UTC),
    )
    assert df_late.iloc[0]["known_time"] == pd.Timestamp("2026-12-24T19:45:11Z")


def test_aaii_local_importer_and_blocked_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    csv_path = tmp_path / "sentiment.csv"
    csv_path.write_text(
        "AAII Investor Sentiment Survey\n"
        "Reported Date,Bullish,Neutral,Bearish,Bull-Bear Spread\n"
        "2026-12-17,35.5%,30.0%,34.5%,1.0%\n"
        "2026-12-24,0.42,0.28,0.30,\n",
        encoding="utf-8",
    )
    raw_aaii = tmp_path / "raw_aaii"
    df = d10.import_aaii_file(
        csv_path,
        raw_aaii,
        start_date="2026-01-01",
        now_utc=datetime(2026, 12, 27, 0, 0, tzinfo=UTC),
    )
    validate_series(df, allow_nan_values=False)
    assert (raw_aaii / "sentiment.csv").is_file()
    assert len(df) == 2
    assert df.iloc[0]["value"] == pytest.approx(1.0)
    assert df.iloc[1]["value"] == pytest.approx(12.0)
    assert df.iloc[0]["known_time"] > df.iloc[0]["event_time"]

    # Blocked probe records cleanly without modifying real waiting-for-dom.md
    logged: list[tuple[str, str]] = []
    monkeypatch.setattr(d10, "log_waiting_for_dom", lambda tid, msg: logged.append((tid, msg)))
    monkeypatch.setattr(d10, "get_env_key", lambda _k: None)
    fake_client = _FakeRateLimitedClient(
        {
            "aaii.com": _FakeResponse(
                status_code=403,
                content=b"<html><body>Cloudflare challenge</body></html>",
                headers={"content-type": "text/html"},
            )
        }
    )
    resume = d10.ResumeState(tmp_path / "_resume.json")
    df_empty, status, reqs = d10.fetch_or_import_aaii(
        fake_client,  # type: ignore[arg-type]
        tmp_path / "probe_raw",
        resume,
        now_utc=datetime(2026, 12, 27, 0, 0, tzinfo=UTC),
    )
    assert df_empty.empty
    assert status == "blocked_http_403"
    assert reqs == 1
    assert len(logged) == 1 and logged[0][0] == "D10"


def test_run_download_resume_idempotency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(d10, "log_waiting_for_dom", lambda *_a, **_kw: None)
    monkeypatch.setattr(d10, "check_disk_budget", lambda *_a, **_kw: (True, 500.0, "OK"))
    monkeypatch.setattr(
        d10,
        "get_env_key",
        lambda name: "test-soso-key" if name == "SOSOVALUE_API_KEY" else None,
    )

    ts_dec24 = int(datetime(2026, 12, 24, 14, 30, tzinfo=UTC).timestamp())
    move_json = json.dumps(
        {"chart": {"result": [{"timestamp": [ts_dec24], "indicators": {"quote": [{"close": [82.73]}]}}], "error": None}}
    ).encode("utf-8")
    cftc_zip = _make_zip_bytes("FinFutYY.txt", _make_cftc_csv().encode("utf-8"))
    fg_json = json.dumps({"data": [{"value": "16", "timestamp": "1798329600"}]}).encode("utf-8")
    soso_json = json.dumps({"code": 0, "data": [{"date": "2026-12-24", "total_net_inflow": 100_000_000.0}]}).encode("utf-8")
    farside_html = b"<html><body><table><tr><th>Date</th><th>Total</th></tr><tr><td>23 Dec 2026</td><td>19.8</td></tr></table></body></html>"

    client = _FakeRateLimitedClient(
        {
            "yahoo.com": _FakeResponse(content=move_json),
            "cftc.gov": _FakeResponse(content=cftc_zip),
            "alternative.me": _FakeResponse(content=fg_json),
            "sosovalue.com": _FakeResponse(content=soso_json),
            "farside.co.uk": _FakeResponse(content=farside_html),
            "aaii.com": _FakeResponse(status_code=403, content=b"<html>blocked</html>", headers={"content-type": "text/html"}),
        }
    )

    raw_dir = tmp_path / "raw"
    clean_path = tmp_path / "clean" / "series.parquet"
    fixed_now = datetime(2026, 12, 27, 12, 0, tzinfo=UTC)

    s1 = d10.run_download(
        mode="full",
        raw_dir=raw_dir,
        clean_path=clean_path,
        start_date="2025-01-01",
        etf_start_date="2026-12-01",
        now_utc=fixed_now,
        client=client,  # type: ignore[arg-type]
    )
    assert s1.requests_made > 0
    assert s1.total_rows > 0
    df1 = read_parquet(clean_path, "series")
    validate_series(df1, allow_nan_values=False)

    # Second run resumes completely from disk with 0 HTTP requests and identical output
    client.calls.clear()
    s2 = d10.run_download(
        mode="full",
        raw_dir=raw_dir,
        clean_path=clean_path,
        start_date="2025-01-01",
        etf_start_date="2026-12-01",
        now_utc=fixed_now,
        client=client,  # type: ignore[arg-type]
    )
    assert s2.requests_made == 0
    assert s2.resumed_items > 0
    assert client.calls == []
    df2 = read_parquet(clean_path, "series")
    pd.testing.assert_frame_equal(df1, df2)


def test_real_d10_parquet_contract_if_present() -> None:
    parquet_path = DATA_CLEAN_DIR / "d10_sentiment_flows" / "series.parquet"
    if not parquet_path.is_file():
        pytest.skip("Real D10 Parquet not downloaded yet")

    df = read_parquet(parquet_path, "series")
    validate_series(df, allow_nan_values=False)
    assert list(df.columns) == list(SERIES_COLUMNS)
    assert set(df["asset_id"].unique()) == {"MACRO"}

    import pyarrow.parquet as pq

    assert pq.read_schema(parquet_path).equals(SERIES_SCHEMA, check_metadata=False)

    expected_fields = {
        "move_index",
        "cftc_sp500_net_pos",
        "cftc_btc_net_pos",
        "fear_greed_index",
        "crypto_etf_net_flow",
    }
    assert expected_fields.issubset(set(df["field"].unique()))
    assert (df["known_time"] > df["event_time"]).all()

    cftc_rows = df[df["field"].isin({"cftc_sp500_net_pos", "cftc_btc_net_pos"})]
    cftc_et = cftc_rows["known_time"].dt.tz_convert("America/New_York")
    assert (cftc_et.dt.hour == 15).all()
    assert (cftc_et.dt.minute == 30).all()
    assert not any(d10.is_cftc_holiday_or_weekend(d) for d in cftc_et.dt.date)
    assert (cftc_rows["known_time"] - cftc_rows["event_time"] >= pd.Timedelta(days=2)).all()

    # Verify 2026-12-24 move_index is stamped >= 14:30:01 EST (19:30:01Z), strictly after Yahoo regularMarketTime
    dec24_move = df[
        (df["field"] == "move_index")
        & (df["event_time"].dt.tz_convert("America/New_York").dt.date == date(2026, 12, 24))
    ]
    assert len(dec24_move) == 1
    assert dec24_move.iloc[0]["known_time"] >= pd.Timestamp("2026-12-24T19:30:01Z")
