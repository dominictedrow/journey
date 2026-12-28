"""Unit tests for Task D7: Federal Reserve FOMC + GDELT 2.0 Doc API downloader."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import pytest

from contracts.schemas import ARTICLES_COLUMNS, SERIES_COLUMNS, read_parquet
from contracts.validators import ContractViolationError, validate_articles, validate_series
from src.ingest.d7_gdelt_fed.downloader import (
    ARTICLES_SOURCE_FED,
    ARTICLES_SOURCE_GDELT,
    FED_CALENDARS_URL,
    FED_RSS_URL,
    FomcClient,
    GdeltDocClient,
    build_gdelt_windows,
    compute_fomc_tone,
    extract_fomc_statement_links_from_calendars,
    extract_fomc_statement_links_from_historical,
    normalize_fomc_statements,
    normalize_gdelt_articles,
    parse_fed_release_datetime_utc,
    parse_fomc_statement_html,
    parse_rss_items,
    run_download,
)


class _FakeResponse:
    def __init__(self, status_code: int = 200, text: str = "", json_data: dict[str, Any] | None = None) -> None:
        self.status_code = status_code
        self._json = json_data
        self.text = json.dumps(json_data) if json_data is not None else text

    def json(self) -> dict[str, Any]:
        if self._json is not None:
            return self._json
        return json.loads(self.text)


class _MockHttpClient:
    def __init__(self, routes: dict[str, _FakeResponse | list[_FakeResponse]]) -> None:
        self.routes = routes
        self.calls: list[dict[str, Any]] = []

    def get(self, url: str, params: dict[str, Any] | None = None, headers: dict[str, str] | None = None) -> _FakeResponse:
        key = url
        if params and "startdatetime" in params:
            key = f"{url}?{params['startdatetime']}__{params['enddatetime']}"
        self.calls.append({"url": url, "params": dict(params or {})})
        item = self.routes.get(key) or self.routes.get(url)
        if isinstance(item, list):
            nxt = item.pop(0) if item else _FakeResponse(404, "missing")
            if isinstance(nxt, Exception):
                raise nxt
            return nxt
        if isinstance(item, Exception):
            raise item
        if item is None:
            return _FakeResponse(404, f"Not mocked: {key}")
        return item


def test_fomc_dst_est_and_unscheduled_utc_conversion() -> None:
    # Winter EST: 2:00 p.m. EST -> 19:00 UTC
    ts_est, src_est = parse_fed_release_datetime_utc(
        "January 27, 2016 Federal Reserve issues FOMC statement For release at 2:00 p.m. EST"
    )
    assert src_est == "html_explicit:EST"
    assert ts_est == pd.Timestamp("2016-01-27T19:00:00Z")

    # Summer EDT: 2:00 p.m. EDT -> 18:00 UTC
    ts_edt, src_edt = parse_fed_release_datetime_utc(
        "June 17, 2026 Federal Reserve issues FOMC statement For release at 2:00 p.m. EDT"
    )
    assert src_edt == "html_explicit:EDT"
    assert ts_edt == pd.Timestamp("2026-06-17T18:00:00Z")

    # Emergency unscheduled COVID-19 cuts (never midnight!)
    ts_mar03, _ = parse_fed_release_datetime_utc(
        "March 03, 2020 Federal Reserve issues FOMC statement For release at 10:00 a.m. EST"
    )
    assert ts_mar03 == pd.Timestamp("2020-03-03T15:00:00Z")

    ts_mar15, _ = parse_fed_release_datetime_utc(
        "March 15, 2020 Federal Reserve issues FOMC statement For release at 5:00 p.m. EDT"
    )
    assert ts_mar15 == pd.Timestamp("2020-03-15T21:00:00Z")

    ts_mar23, _ = parse_fed_release_datetime_utc(
        "March 23, 2020 Federal Reserve issues FOMC statement For release at 8:00 a.m. EDT"
    )
    assert ts_mar23 == pd.Timestamp("2020-03-23T12:00:00Z")

    # RSS pubDate fallback when HTML has no "For release at" line
    rss_ts = pd.Timestamp("2025-05-07T18:00:00Z")
    ts_rss, src_rss = parse_fed_release_datetime_utc("May 07, 2025 FOMC statement", rss_pub_utc=rss_ts)
    assert src_rss == "rss_pubdate"
    assert ts_rss == rss_ts

    # Scheduled 14:00 ET fallback (never midnight 00:00:00)
    ts_sched, src_sched = parse_fed_release_datetime_utc("July 29, 2026 FOMC statement")
    assert src_sched == "scheduled_1400_et"
    assert ts_sched == pd.Timestamp("2026-07-29T18:00:00Z")


def test_fomc_calendar_and_historical_link_extraction_and_tone() -> None:
    cal_html = """
    <div class="fomc-meeting">
      <div class="fomc-meeting__month">March</div>
      <div class="fomc-meeting__date">17-18*</div>
      <div>
        Statement: <a href="/monetarypolicy/files/monetary20260318a1.pdf">PDF</a> |
        <a href="/newsevents/pressreleases/monetary20260318a.htm">HTML</a>
        <a href="/newsevents/pressreleases/monetary20260318a1.htm">Implementation Note</a>
      </div>
      <div>
        <a href="/newsevents/pressreleases/monetary20260318b.htm">Statement on Longer-Run Goals and Monetary Policy Strategy</a>
      </div>
    </div>
    """
    links = extract_fomc_statement_links_from_calendars(cal_html)
    assert links == ["https://www.federalreserve.gov/newsevents/pressreleases/monetary20260318a.htm"]

    hist_html = """
    <div>
      <a href="/newsevents/pressreleases/monetary20200303a.htm">Statement (Released March 3, 2020)</a>
      <a href="/newsevents/pressreleases/monetary20200319b.htm">Press Release</a>
      <a href="/newsevents/pressreleases/monetary20200827a.htm">Statement on Longer-Run Goals and Monetary Policy Strategy</a>
      <a href="/newsevents/pressreleases/monetary20200315a.htm">Statement</a>
    </div>
    """
    hlinks = extract_fomc_statement_links_from_historical(hist_html)
    assert hlinks == [
        "https://www.federalreserve.gov/newsevents/pressreleases/monetary20200303a.htm",
        "https://www.federalreserve.gov/newsevents/pressreleases/monetary20200315a.htm",
    ]

    hawk_tone = compute_fomc_tone("The Committee decided to raise rates as inflation remains elevated with upside risks.")
    dove_tone = compute_fomc_tone("The Committee decided to lower the target range to support downside risks and easing.")
    assert hawk_tone > 0.0
    assert dove_tone < 0.0
    assert -1.0 <= dove_tone <= 1.0 and -1.0 <= hawk_tone <= 1.0


def test_gdelt_parsing_dedup_utc_and_429_backoff() -> None:
    raw = [
        {
            "url": "https://example.com/oil-tariffs",
            "title": "Crude oil jumps after new tariffs announced",
            "seendate": "20261223T143000Z",
            "domain": "example.com",
            "language": "English",
            "sourcecountry": "United States",
        },
        {
            "url": "https://example.com/oil-tariffs",  # duplicate URL
            "title": "Crude oil jumps after new tariffs announced",
            "seendate": "20261223T144500Z",
        },
        {
            "url": "https://mirror-wire.example.org/oil-tariffs-syndicated",  # syndicated collision (same headline+time)
            "title": "Crude oil jumps after new tariffs announced",
            "seendate": "20261223T143000Z",
        },
        {
            "url": "https://example.com/fed-macro",
            "title": "Federal Reserve policy outlook weighs on Treasury yields",
            "seendate": "20261224T100000Z",
        },
    ]
    df = normalize_gdelt_articles(raw)
    assert list(df.columns) == list(ARTICLES_COLUMNS)
    assert len(df) == 2
    assert not df.duplicated(subset=["headline", "published_time"]).any()
    assert (df["source"] == ARTICLES_SOURCE_GDELT).all()
    assert (df["known_time"] > df["published_time"]).all()
    assert df["body"].isna().all()
    assert "USOIL" in df.loc[0, "symbols"]
    assert "SPY" in df.loc[1, "symbols"]
    validate_articles(df)

    # Reject impossible causality
    bad = df.copy()
    bad.loc[0, "known_time"] = bad.loc[0, "published_time"] - pd.Timedelta(seconds=1)
    with pytest.raises(ContractViolationError):
        validate_articles(bad)

    # 429 retry/backoff + RPS cap <= 1/5.1
    sleeps: list[float] = []
    mock_http = _MockHttpClient(
        {
            "https://api.gdeltproject.org/api/v2/doc/doc?20261220000000__20261227000000": [
                httpx.RemoteProtocolError("Server disconnected without sending a response"),
                _FakeResponse(429, "Please limit requests to one every 5 seconds"),
                _FakeResponse(200, json_data={"articles": [raw[0]]}),
            ]
        }
    )
    gc = GdeltDocClient(
        rps=5.0,
        http_client=mock_http,
        max_429_retries=2,
        backoff_base_seconds=6.0,
        sleeper=sleeps.append,
    )
    assert gc.rps <= 1.0 / 5.1
    wins = build_gdelt_windows("2026-12-20T00:00:00Z", "2026-12-27T00:00:00Z", window_days=7)
    status, _, payload = gc.fetch_window(start=wins[0][0], end=wins[0][1])
    assert status == 200
    assert payload is not None and len(payload["articles"]) == 1
    assert sleeps == [6.0, 12.0]


def test_end_to_end_mock_download_resume_and_parquet_validation(tmp_path: Path) -> None:
    rss_xml = """<?xml version="1.0" encoding="utf-8" ?>
    <rss version="2.0"><channel><title>FRB Monetary</title>
      <item>
        <title>Federal Reserve issues FOMC statement</title>
        <link>https://www.federalreserve.gov/newsevents/pressreleases/monetary20261209a.htm</link>
        <pubDate>Wed, 09 Dec 2026 19:00:00 GMT</pubDate>
      </item>
    </channel></rss>"""
    cal_html = """
    <div class="fomc-meeting">
      <div>Statement: <a href="/newsevents/pressreleases/monetary20260617a.htm">HTML</a></div>
    </div>
    <div class="fomc-meeting">
      <div>Statement: <a href="/newsevents/pressreleases/monetary20261209a.htm">HTML</a></div>
    </div>
    """
    stmt_jun = """
    <div id="article">
      <p class="article__time">June 17, 2026</p>
      <h3 class="title">Federal Reserve issues FOMC statement</h3>
      <p>For release at 2:00 p.m. EDT</p>
      <div class="col-xs-12 col-sm-8">
        <p>Economic activity has been expanding at a solid pace, and inflation remains elevated.</p>
        <p>The Committee decided to raise the target range for the federal funds rate.</p>
      </div>
    </div>
    """
    stmt_dec = """
    <div id="article">
      <p class="article__time">December 09, 2026</p>
      <h3 class="title">Federal Reserve issues FOMC statement</h3>
      <p>For release at 2:00 p.m. EST</p>
      <div class="col-xs-12 col-sm-8">
        <p>The Committee decided to lower the target range to support employment.</p>
      </div>
    </div>
    """
    gdelt_json = {
        "articles": [
            {
                "url": "https://news.example/sanctions-01",
                "title": "New trade sanctions and tariffs reshape commodity flows",
                "seendate": "20261221T120000Z",
                "domain": "news.example",
                "language": "English",
                "sourcecountry": "United Kingdom",
            }
        ]
    }

    fed_http = _MockHttpClient(
        {
            FED_RSS_URL: _FakeResponse(200, text=rss_xml),
            FED_CALENDARS_URL: _FakeResponse(200, text=cal_html),
            "https://www.federalreserve.gov/newsevents/pressreleases/monetary20260617a.htm": _FakeResponse(
                200, text=stmt_jun
            ),
            "https://www.federalreserve.gov/newsevents/pressreleases/monetary20261209a.htm": _FakeResponse(
                200, text=stmt_dec
            ),
        }
    )
    gdelt_http = _MockHttpClient(
        {
            "https://api.gdeltproject.org/api/v2/doc/doc?20261220000000__20261227000000": _FakeResponse(
                200, json_data=gdelt_json
            )
        }
    )

    raw_dir = tmp_path / "raw"
    clean_dir = tmp_path / "clean"
    summary1 = run_download(
        fed_years=(2026,),
        gdelt_start="2026-12-20T00:00:00Z",
        gdelt_end="2026-12-27T00:00:00Z",
        gdelt_window_days=7,
        check_budget=False,
        raw_dir=raw_dir,
        clean_dir=clean_dir,
        fomc_client=FomcClient(http_client=fed_http),
        gdelt_client=GdeltDocClient(http_client=gdelt_http),
    )

    assert summary1.fed_statements_fetched == 2
    assert summary1.fed_articles_count == 2
    assert summary1.gdelt_articles_count == 1
    assert summary1.fed_series_count == 4

    # Validate written Parquet files via contract reader
    articles_df = read_parquet(clean_dir / "articles.parquet", "articles")
    series_df = read_parquet(clean_dir / "series.parquet", "series")
    assert list(articles_df.columns) == list(ARTICLES_COLUMNS)
    assert list(series_df.columns) == list(SERIES_COLUMNS)
    validate_articles(articles_df)
    validate_series(series_df, allow_nan_values=False)

    fed_rows = articles_df[articles_df["source"] == ARTICLES_SOURCE_FED].sort_values("published_time")
    assert fed_rows["published_time"].tolist() == [
        pd.Timestamp("2026-06-17T18:00:00Z"),
        pd.Timestamp("2026-12-09T19:00:00Z"),
    ]
    assert (fed_rows["known_time"] == fed_rows["published_time"]).all()
    assert set(series_df["asset_id"]) == {"MACRO"}
    assert set(series_df["field"]) == {"fomc_statement_flag", "fomc_tone"}

    # Verify raw files untouched
    assert (raw_dir / "fed" / "statements" / "monetary20260617a.html").read_text(encoding="utf-8") == stmt_jun
    assert json.loads((raw_dir / "gdelt" / "20261220T000000Z__20261227T000000Z.json").read_text(encoding="utf-8")) == gdelt_json

    # Resume check: second run must make zero new HTTP calls
    calls_before = len(fed_http.calls) + len(gdelt_http.calls)
    summary2 = run_download(
        fed_years=(2026,),
        gdelt_start="2026-12-20T00:00:00Z",
        gdelt_end="2026-12-27T00:00:00Z",
        gdelt_window_days=7,
        check_budget=False,
        raw_dir=raw_dir,
        clean_dir=clean_dir,
        fomc_client=FomcClient(http_client=fed_http),
        gdelt_client=GdeltDocClient(http_client=gdelt_http),
    )
    assert len(fed_http.calls) + len(gdelt_http.calls) == calls_before
    assert summary2.fed_statements_resumed == 2
    assert summary2.gdelt_windows_resumed == 1


def test_parse_rss_items_and_normalize_fomc_empty() -> None:
    rss = """<?xml version="1.0" encoding="utf-8"?>
    <rss version="2.0"><channel>
      <item>
        <title>Federal Reserve issues FOMC statement</title>
        <link>https://www.federalreserve.gov/newsevents/pressreleases/monetary20261209a.htm</link>
        <pubDate>Wed, 09 Dec 2026 14:00:00 EST</pubDate>
      </item>
    </channel></rss>"""
    items = parse_rss_items(rss)
    assert len(items) == 1
    assert items[0]["pub_utc"] == pd.Timestamp("2026-12-09T19:00:00Z")

    parsed = parse_fomc_statement_html(
        "<div id='article'><p>December 09, 2026</p><p>For release at 2:00 p.m. EST</p><p>Statement body.</p></div>",
        "https://www.federalreserve.gov/newsevents/pressreleases/monetary20261209a.htm",
    )
    assert parsed["release_utc"] == pd.Timestamp("2026-12-09T19:00:00Z")
    assert "Statement body." in parsed["body"]

    ea, es = normalize_fomc_statements([])
    assert ea.empty and es.empty
