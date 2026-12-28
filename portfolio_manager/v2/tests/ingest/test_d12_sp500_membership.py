"""Unit tests for Wave 1 Task D12 (S&P 500 membership, GICS sectors, Alpaca metadata & XNYS calendar)."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from contracts.schemas import read_parquet
from contracts.validators import ContractViolationError, validate_series
from src.ingest.d12_sp500_membership.downloader import (
    GICS_2018_COMM_SERVICES_DATE,
    GICS_2023_FINANCIALS_DATE,
    GICS_2023_IT_TO_FIN_TICKERS,
    GICS_LEGACY_TELECOM_TICKERS,
    GICS_SECTOR_CODES,
    D12Config,
    download_all,
    get_sp500_members_as_of,
    is_sp500_member_as_of,
    load_alpaca_credentials,
    parse_fja_historical,
    parse_fja_intervals,
    parse_wikipedia_changes,
    parse_wikipedia_constituents,
    resolve_pit_sector_name,
    resolve_sector_map,
    validate_membership_intervals,
)
from src.paths import DATA_CLEAN_DIR


class _FakeResponse:
    def __init__(self, content: bytes | str, status_code: int = 200) -> None:
        self.content = content.encode("utf-8") if isinstance(content, str) else content
        self.status_code = status_code
        self.headers: dict[str, str] = {}

    @property
    def text(self) -> str:
        return self.content.decode("utf-8")

    def json(self) -> Any:
        return json.loads(self.text)

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class _MockHttpRouter:
    def __init__(self, routes: dict[str, Any], fail_once_key: str | None = None) -> None:
        self.routes = routes
        self.fail_once_key = fail_once_key
        self.calls: list[str] = []

    def get(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> _FakeResponse:
        key = url
        if params and "status" in params:
            key = f"{url}?status={params['status']}"
        self.calls.append(key)
        if self.fail_once_key and key == self.fail_once_key:
            self.fail_once_key = None
            return _FakeResponse("transient error", status_code=503)
        if key not in self.routes:
            return _FakeResponse("not found", status_code=404)
        payload = self.routes[key]
        if isinstance(payload, (dict, list)):
            return _FakeResponse(json.dumps(payload))
        return _FakeResponse(payload)


SAMPLE_FJA_HIST = "\n".join(
    [
        "date,tickers",
        '2015-12-29,"AAPL,ATVI,FB,MSFT"',
        '2020-12-21,"AAPL,ATVI,FB,MSFT,TSLA"',
        '2022-06-09,"AAPL,ATVI,META,MSFT,TSLA"',
        '2023-10-18,"AAPL,META,MSFT,NVDA,TSLA"',
    ]
)

SAMPLE_FJA_INTERVALS = "\n".join(
    [
        "ticker,company,start_date,end_date",
        "AAPL,Apple Inc.,1982-11-30,",
        "ATVI,Activision Blizzard,2015-08-31,2023-10-18",
        "FB,Facebook,2013-12-23,2022-06-09",
        "META,Meta Platforms,2022-06-09,",
        "MSFT,Microsoft,1994-06-01,",
        "NVDA,NVIDIA,2023-10-18,",
        "TSLA,Tesla,2020-12-21,",
    ]
)

SAMPLE_FJA_CURRENT = "\n".join(
    [
        "Symbol,Security,GICS Sector,GICS Sub-Industry,Headquarters Location,Date added,CIK,Founded",
        "AAPL,Apple Inc.,Information Technology,Tech Hardware,Cupertino,1982-11-30,320193,1976",
        "META,Meta Platforms,Communication Services,Interactive Media,Menlo Park,2013-12-23,1326801,2004",
        "MSFT,Microsoft,Information Technology,Systems Software,Redmond,1994-06-01,789019,1975",
        "NVDA,NVIDIA,Information Technology,Semiconductors,Santa Clara,2001-11-30,1045810,1993",
        "TSLA,Tesla,Consumer Discretionary,Auto Manufacturers,Austin,2020-12-21,1318605,2003",
    ]
)

SAMPLE_WIKI_HTML = """
<html><body>
<table id="constituents">
  <tr><th>Symbol</th><th>Security</th><th>GICS Sector</th><th>CIK</th></tr>
  <tr><td>AAPL</td><td>Apple Inc.</td><td>Information Technology</td><td>0000320193</td></tr>
  <tr><td>META</td><td>Meta Platforms</td><td>Communication Services</td><td>0001326801</td></tr>
  <tr><td>MSFT</td><td>Microsoft</td><td>Information Technology</td><td>0000789019</td></tr>
  <tr><td>NVDA</td><td>NVIDIA</td><td>Information Technology</td><td>0001045810</td></tr>
  <tr><td>TSLA</td><td>Tesla</td><td>Consumer Discretionary</td><td>0001318605</td></tr>
</table>
<table id="changes">
  <tr><th>Date</th><th>Added_Ticker</th><th>Removed_Ticker</th></tr>
  <tr><td>October 18, 2023</td><td>NVDA</td><td>ATVI</td></tr>
</table>
</body></html>
"""

SAMPLE_V1_OVERRIDES = """
entries:
- security_key: SPX:ATVI:2015-12-31
  ticker: ATVI
  sector: Communication Services
"""


def _build_routes(wiki_html: str = SAMPLE_WIKI_HTML) -> dict[str, Any]:
    return {
        "https://mock.local/fja_hist.csv": SAMPLE_FJA_HIST,
        "https://mock.local/fja_int.csv": SAMPLE_FJA_INTERVALS,
        "https://mock.local/fja_curr.csv": SAMPLE_FJA_CURRENT,
        "https://mock.local/wiki.html": wiki_html,
        "https://paper.mock.local/v2/assets?status=active": [
            {"symbol": "AAPL", "tradable": True, "shortable": True, "easy_to_borrow": True},
            {"symbol": "META", "tradable": True, "shortable": True, "easy_to_borrow": True},
            {"symbol": "MSFT", "tradable": True, "shortable": True, "easy_to_borrow": True},
            {"symbol": "NVDA", "tradable": True, "shortable": True, "easy_to_borrow": False},
            {"symbol": "TSLA", "tradable": True, "shortable": True, "easy_to_borrow": True},
            {"symbol": "SPY", "tradable": True, "shortable": True, "easy_to_borrow": True},
        ],
        "https://paper.mock.local/v2/assets?status=inactive": [
            {"symbol": "ATVI", "tradable": False, "shortable": False, "easy_to_borrow": False},
        ],
    }


def _make_cfg(tmp_path: Path, overrides_path: Path) -> D12Config:
    assets_yaml = tmp_path / "assets.yaml"
    assets_yaml.write_text("benchmarks:\n  sp500: SPY\n", encoding="utf-8")
    return D12Config(
        start_date=date(2016, 1, 1),
        calendar_end_date=date(2026, 12, 31),
        wikipedia_min_rows=5,
        enforce_disk_budget=False,
        raw_dir=tmp_path / "raw" / "d12_sp500_membership",
        clean_dir=tmp_path / "clean" / "d12_sp500_membership",
        assets_yaml=assets_yaml,
        v1_sector_overrides=overrides_path,
        fja_historical_url="https://mock.local/fja_hist.csv",
        fja_intervals_url="https://mock.local/fja_int.csv",
        fja_current_url="https://mock.local/fja_curr.csv",
        wikipedia_url="https://mock.local/wiki.html",
        alpaca_paper_url="https://paper.mock.local",
    )


def test_alpaca_paper_key_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALPACA_API_KEY_ID", "AK_LIVE_KEY_FORBIDDEN")
    monkeypatch.setenv("ALPACA_API_SECRET_KEY", "dummy_secret")
    with pytest.raises(ValueError, match="starting with 'PK'"):
        load_alpaca_credentials()

    monkeypatch.setenv("ALPACA_API_KEY_ID", "PK_PAPER_KEY_OK")
    key_id, secret = load_alpaca_credentials()
    assert key_id.startswith("PK")
    assert secret == "dummy_secret"


def test_parsers_and_sector_resolution(tmp_path: Path) -> None:
    snaps = parse_fja_historical(SAMPLE_FJA_HIST)
    assert len(snaps) == 4
    assert snaps[0][0] == date(2015, 12, 29)
    assert "ATVI" in snaps[0][1]

    intervals = parse_fja_intervals(SAMPLE_FJA_INTERVALS)
    assert len(intervals) == 7

    wiki_rows = parse_wikipedia_constituents(SAMPLE_WIKI_HTML, min_rows=5)
    assert len(wiki_rows) == 5
    changes = parse_wikipedia_changes(SAMPLE_WIKI_HTML)
    assert len(changes) == 1

    overrides = tmp_path / "sector_overrides.yaml"
    overrides.write_text(SAMPLE_V1_OVERRIDES, encoding="utf-8")
    sec_map = resolve_sector_map(
        ["AAPL", "ATVI", "FB", "YHOO"],
        wiki_rows=wiki_rows,
        v1_overrides_path=overrides,
    )
    assert sec_map["AAPL"][0] == "Information Technology"
    assert sec_map["ATVI"][0] == "Communication Services"
    assert sec_map["FB"][0] == "Communication Services"
    assert sec_map["YHOO"][0] == "Information Technology"


def test_download_parquet_validation_and_pit_lookup(tmp_path: Path) -> None:
    overrides = tmp_path / "sector_overrides.yaml"
    overrides.write_text(SAMPLE_V1_OVERRIDES, encoding="utf-8")
    cfg = _make_cfg(tmp_path, overrides)
    router = _MockHttpRouter(_build_routes())
    fixed_now = datetime(2026, 12, 27, 15, 0, 0, tzinfo=UTC)

    summary = download_all(
        cfg,
        http_client=router,
        clock=lambda: fixed_now,
        alpaca_creds=("PK_TEST", "SECRET_TEST"),
    )

    # Raw files saved untouched
    assert (cfg.raw_dir / "fja_historical_components.csv").read_text(encoding="utf-8") == SAMPLE_FJA_HIST
    assert (cfg.raw_dir / "wikipedia_sp500.html").read_text(encoding="utf-8") == SAMPLE_WIKI_HTML
    assert (cfg.raw_dir / "alpaca_assets_active.json").is_file()
    assert (cfg.raw_dir / "alpaca_assets_inactive.json").is_file()

    # Validate clean Parquet outputs via contracts.schemas.read_parquet & contracts.validators.validate_series
    series_df = read_parquet(cfg.clean_dir / "series.parquet", "series")
    validate_series(series_df, allow_nan_values=False)
    assert (series_df["known_time"] > series_df["event_time"]).all()

    intervals_df = pd.read_parquet(cfg.clean_dir / "membership_intervals.parquet")
    validate_membership_intervals(intervals_df)

    # PIT membership test: ATVI removed effective 2023-10-18; NVDA added 2023-10-18
    before_removal = "2023-10-17T20:00:00Z"
    after_removal = "2023-10-18T14:30:00Z"
    assert is_sp500_member_as_of(intervals_df, "ATVI", before_removal) is True
    assert is_sp500_member_as_of(intervals_df, "ATVI", after_removal) is False
    assert is_sp500_member_as_of(intervals_df, "NVDA", before_removal) is False
    assert is_sp500_member_as_of(intervals_df, "NVDA", after_removal) is True

    members_before = get_sp500_members_as_of(intervals_df, before_removal)
    members_after = get_sp500_members_as_of(intervals_df, after_removal)
    assert "ATVI" in members_before and "ATVI" not in members_after
    assert "NVDA" not in members_before and "NVDA" in members_after

    # Verify series.parquet as-of sp500_member agrees with intervals
    atvi_mem = series_df[(series_df["asset_id"] == "ATVI") & (series_df["field"] == "sp500_member")]
    atvi_before = atvi_mem[atvi_mem["known_time"] <= pd.Timestamp(before_removal)].sort_values("known_time").iloc[-1]
    atvi_after = atvi_mem[atvi_mem["known_time"] <= pd.Timestamp(after_removal)].sort_values("known_time").iloc[-1]
    assert atvi_before["value"] == 1.0
    assert atvi_after["value"] == 0.0

    # Verify sector_code, Alpaca metadata (never backdated!), and XNYS calendar
    sec_nvda = series_df[(series_df["asset_id"] == "NVDA") & (series_df["field"] == "sector_code")].iloc[0]
    assert sec_nvda["value"] == float(GICS_SECTOR_CODES["Information Technology"])

    nvda_etb = series_df[(series_df["asset_id"] == "NVDA") & (series_df["field"] == "easy_to_borrow")].iloc[0]
    assert nvda_etb["value"] == 0.0
    assert nvda_etb["known_time"] == pd.Timestamp(fixed_now)

    atvi_tradable = series_df[(series_df["asset_id"] == "ATVI") & (series_df["field"] == "tradable")].iloc[0]
    assert atvi_tradable["value"] == 0.0

    # XNYS calendar: 2024-12-25 closed, 2024-11-29 (day after Thanksgiving) open + early close
    cal_open = series_df[(series_df["asset_id"] == "XNYS") & (series_df["field"] == "xnys_is_open")]
    cal_early = series_df[(series_df["asset_id"] == "XNYS") & (series_df["field"] == "xnys_is_early_close")]
    xmas = cal_open[cal_open["event_time"] == pd.Timestamp("2024-12-25T05:00:00Z")].iloc[0]
    black_fri_open = cal_open[cal_open["event_time"] == pd.Timestamp("2024-11-29T05:00:00Z")].iloc[0]
    black_fri_early = cal_early[cal_early["event_time"] == pd.Timestamp("2024-11-29T05:00:00Z")].iloc[0]
    assert xmas["value"] == 0.0
    assert black_fri_open["value"] == 1.0
    assert black_fri_early["value"] == 1.0
    assert summary.unique_sp500_tickers == 7
    assert summary.removed_sp500_tickers == 2


def test_resume_after_interruption(tmp_path: Path) -> None:
    overrides = tmp_path / "sector_overrides.yaml"
    overrides.write_text(SAMPLE_V1_OVERRIDES, encoding="utf-8")
    cfg = _make_cfg(tmp_path, overrides)
    routes = _build_routes()
    failing_router = _MockHttpRouter(
        routes,
        fail_once_key="https://paper.mock.local/v2/assets?status=inactive",
    )

    with pytest.raises(RuntimeError, match="HTTP 503"):
        download_all(cfg, http_client=failing_router, alpaca_creds=("PK_TEST", "SECRET_TEST"))

    # Resume with a fresh router: previously completed endpoints must be skipped
    resume_router = _MockHttpRouter(routes)
    summary = download_all(cfg, http_client=resume_router, alpaca_creds=("PK_TEST", "SECRET_TEST"))
    assert len(resume_router.calls) == 1
    assert resume_router.calls[0] == "https://paper.mock.local/v2/assets?status=inactive"
    assert "fja_historical_components" in summary.skipped_resumed
    assert "wikipedia_sp500" in summary.skipped_resumed
    assert "alpaca_assets_active" in summary.skipped_resumed


def test_naive_as_of_timestamp_rejected(tmp_path: Path) -> None:
    overrides = tmp_path / "sector_overrides.yaml"
    overrides.write_text(SAMPLE_V1_OVERRIDES, encoding="utf-8")
    cfg = _make_cfg(tmp_path, overrides)
    download_all(cfg, http_client=_MockHttpRouter(_build_routes()), alpaca_creds=("PK_TEST", "SECRET_TEST"))
    intervals_df = pd.read_parquet(cfg.clean_dir / "membership_intervals.parquet")
    with pytest.raises(ContractViolationError, match="timezone-aware UTC"):
        get_sp500_members_as_of(intervals_df, "2023-10-17 12:00:00")


def test_gics_pit_reclassifications_no_backdating_leak(tmp_path: Path) -> None:
    """Verify 2018-09-28 Comm Services and 2023-03-17 Financials reshuffles are strictly PIT."""
    hist_csv = "\n".join(
        [
            "date,tickers",
            '2015-12-29,"AAPL,DIS,FB,GOOGL,MA,T,V"',
            '2018-06-07,"AAPL,DIS,FB,GOOGL,MA,T,TWTR,V"',
            '2022-06-09,"AAPL,DIS,GOOGL,MA,META,T,TWTR,V"',
            '2022-11-01,"AAPL,DIS,GOOGL,MA,META,T,V"',
            '2023-06-07,"AAPL,DIS,FI,GOOGL,MA,META,T,V"',
        ]
    )
    curr_csv = "\n".join(
        [
            "Symbol,Security,GICS Sector,GICS Sub-Industry,Headquarters Location,Date added,CIK,Founded",
            "AAPL,Apple,Information Technology,Hardware,Cupertino,1982-11-30,1,1976",
            "DIS,Disney,Communication Services,Movies,Burbank,1996-01-02,2,1923",
            "FI,Fiserv,Financials,Payments,Milwaukee,2023-06-07,3,1984",
            "GOOGL,Alphabet,Communication Services,Media,MV,2014-04-03,4,1998",
            "MA,Mastercard,Financials,Payments,Purchase,2008-07-18,5,1966",
            "META,Meta,Communication Services,Media,MP,2013-12-23,6,2004",
            "T,AT&T,Communication Services,Telecom,Dallas,2005-12-01,7,1983",
            "V,Visa,Financials,Payments,SF,2009-12-21,8,1958",
        ]
    )
    wiki_html = """
    <html><body><table id="constituents">
      <tr><th>Symbol</th><th>Security</th><th>GICS Sector</th><th>CIK</th></tr>
      <tr><td>AAPL</td><td>Apple</td><td>Information Technology</td><td>0000000001</td></tr>
      <tr><td>DIS</td><td>Disney</td><td>Communication Services</td><td>0000000002</td></tr>
      <tr><td>FI</td><td>Fiserv</td><td>Financials</td><td>0000000003</td></tr>
      <tr><td>GOOGL</td><td>Alphabet</td><td>Communication Services</td><td>0000000004</td></tr>
      <tr><td>MA</td><td>Mastercard</td><td>Financials</td><td>0000000005</td></tr>
      <tr><td>META</td><td>Meta</td><td>Communication Services</td><td>0000000006</td></tr>
      <tr><td>T</td><td>AT&amp;T</td><td>Communication Services</td><td>0000000007</td></tr>
      <tr><td>V</td><td>Visa</td><td>Financials</td><td>0000000008</td></tr>
    </table></body></html>
    """
    overrides = tmp_path / "sector_overrides.yaml"
    overrides.write_text(
        "entries:\n- security_key: SPX:TWTR:2018-06-07\n  ticker: TWTR\n  sector: Communication Services\n",
        encoding="utf-8",
    )
    routes = _build_routes(wiki_html=wiki_html)
    routes["https://mock.local/fja_hist.csv"] = hist_csv
    routes["https://mock.local/fja_curr.csv"] = curr_csv
    cfg = _make_cfg(tmp_path, overrides)
    download_all(
        cfg,
        http_client=_MockHttpRouter(routes),
        clock=lambda: datetime(2026, 12, 27, 15, 0, 0, tzinfo=UTC),
        alpaca_creds=("PK_TEST", "SECRET_TEST"),
    )

    series_df = read_parquet(cfg.clean_dir / "series.parquet", "series")
    validate_series(series_df, allow_nan_values=False)
    sec = series_df[series_df["field"] == "sector_code"]

    # 1. Zero pre-2018-09-28 non-telecom 50.0 rows
    pre_2018_non_tel_50 = sec[
        (sec["value"] == 50.0)
        & (sec["event_time"] < pd.Timestamp("2018-09-28T04:00:00Z"))
        & (~sec["asset_id"].isin(GICS_LEGACY_TELECOM_TICKERS))
    ]
    assert pre_2018_non_tel_50.empty

    # Verify exact pre/post sector_code transitions on 2018-09-28
    for sym, pre_code in (("GOOGL", 45.0), ("FB", 45.0), ("TWTR", 45.0), ("DIS", 25.0)):
        sub = sec[sec["asset_id"] == sym].sort_values("event_time")
        assert len(sub) == 2
        assert sub.iloc[0]["value"] == pre_code
        assert sub.iloc[1]["value"] == 50.0
        assert sub.iloc[1]["event_time"] == pd.Timestamp("2018-09-28T04:00:00Z")
        assert sub.iloc[1]["known_time"] == pd.Timestamp("2018-09-28T04:00:01Z")

    # Legacy telecom T stays 50.0 from start with no redundant reshuffle row
    t_rows = sec[sec["asset_id"] == "T"]
    assert len(t_rows) == 1
    assert t_rows.iloc[0]["value"] == 50.0

    # 2. Zero pre-2023-03-17 payment-processor 40.0 rows
    pre_2023_pp_40 = sec[
        (sec["value"] == 40.0)
        & (sec["event_time"] < pd.Timestamp("2023-03-17T04:00:00Z"))
        & (sec["asset_id"].isin(GICS_2023_IT_TO_FIN_TICKERS))
    ]
    assert pre_2023_pp_40.empty

    for sym in ("MA", "V"):
        sub = sec[sec["asset_id"] == sym].sort_values("event_time")
        assert len(sub) == 2
        assert sub.iloc[0]["value"] == 45.0
        assert sub.iloc[1]["value"] == 40.0
        assert sub.iloc[1]["event_time"] == pd.Timestamp("2023-03-17T04:00:00Z")
        assert sub.iloc[1]["known_time"] == pd.Timestamp("2023-03-17T04:00:01Z")

    # FI added after 2023-03-17 starts directly as 40.0
    fi_rows = sec[sec["asset_id"] == "FI"]
    assert len(fi_rows) == 1
    assert fi_rows.iloc[0]["value"] == 40.0

    # 3. membership_intervals.parquet sector column must reflect PIT sector at start_date_utc
    intervals_df = pd.read_parquet(cfg.clean_dir / "membership_intervals.parquet")
    iv_map = dict(zip(intervals_df["symbol"], intervals_df["sector"]))
    assert iv_map["GOOGL"] == "Information Technology"
    assert iv_map["TWTR"] == "Information Technology"
    assert iv_map["DIS"] == "Consumer Discretionary"
    assert iv_map["T"] == "Telecommunication Services"
    assert iv_map["META"] == "Communication Services"
    assert iv_map["MA"] == "Information Technology"
    assert iv_map["V"] == "Information Technology"
    assert iv_map["FI"] == "Financials"
    assert resolve_pit_sector_name("GOOGL", "Communication Services", GICS_2018_COMM_SERVICES_DATE) == "Communication Services"
    assert resolve_pit_sector_name("V", "Financials", GICS_2023_FINANCIALS_DATE) == "Financials"


def test_real_d12_clean_parquet_pit_gics_invariants() -> None:
    clean_dir = DATA_CLEAN_DIR / "d12_sp500_membership"
    ser_path = clean_dir / "series.parquet"
    iv_path = clean_dir / "membership_intervals.parquet"
    if not (ser_path.is_file() and iv_path.is_file()):
        pytest.skip("Real D12 clean Parquet not present on disk")

    series_df = read_parquet(ser_path, "series")
    validate_series(series_df, allow_nan_values=False)
    sec = series_df[series_df["field"] == "sector_code"]

    # 0 pre-2018-09-28 non-telecom 50.0 rows
    leaked_2018 = sec[
        (sec["value"] == 50.0)
        & (sec["event_time"] < pd.Timestamp("2018-09-28T04:00:00Z"))
        & (~sec["asset_id"].isin(GICS_LEGACY_TELECOM_TICKERS))
    ]
    assert leaked_2018.empty, f"Found pre-2018-09-28 non-telecom 50.0 rows: {leaked_2018['asset_id'].tolist()}"

    # 0 pre-2023-03-17 payment-processor 40.0 rows
    leaked_2023 = sec[
        (sec["value"] == 40.0)
        & (sec["event_time"] < pd.Timestamp("2023-03-17T04:00:00Z"))
        & (sec["asset_id"].isin(GICS_2023_IT_TO_FIN_TICKERS))
    ]
    assert leaked_2023.empty, f"Found pre-2023-03-17 payment-processor 40.0 rows: {leaked_2023['asset_id'].tolist()}"

    # Intervals must not stamp "Communication Services" onto intervals starting before 2018-09-28
    iv_df = pd.read_parquet(iv_path)
    validate_membership_intervals(iv_df)
    leaked_iv_2018 = iv_df[
        (iv_df["start_date_utc"] < pd.Timestamp("2018-09-28T04:00:00Z"))
        & (iv_df["sector"] == "Communication Services")
    ]
    assert leaked_iv_2018.empty
    leaked_iv_2023 = iv_df[
        (iv_df["start_date_utc"] < pd.Timestamp("2023-03-17T04:00:00Z"))
        & (iv_df["symbol"].isin(GICS_2023_IT_TO_FIN_TICKERS))
        & (iv_df["sector"] == "Financials")
    ]
    assert leaked_iv_2023.empty
