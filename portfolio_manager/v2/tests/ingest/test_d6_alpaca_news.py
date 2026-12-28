"""Unit tests for Task D6 Alpaca News downloader."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from contracts.asof import filter_pit
from contracts.schemas import ARTICLES_COLUMNS, read_parquet
from contracts.validators import ContractViolationError, validate_articles
from src.ingest.d6_alpaca_news.downloader import (
    ARTICLES_SOURCE,
    MAX_ALLOWED_RPS,
    AlpacaNewsClient,
    build_date_windows,
    compute_body_stats,
    estimate_full_history_size,
    flag_missing_body,
    load_alpaca_credentials,
    normalize_news_to_articles,
    run_download,
)


class _FakeResponse:
    def __init__(self, payload: dict[str, Any], status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code
        self.text = json.dumps(payload)
        self.content = self.text.encode("utf-8")

    def json(self) -> dict[str, Any]:
        return self._payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class _MockHttpClient:
    def __init__(self, pages_by_call: dict[tuple[str, str | None, str | None], dict[str, Any]]) -> None:
        self.pages_by_call = pages_by_call
        self.calls: list[dict[str, Any]] = []

    def get(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> _FakeResponse:
        assert params is not None
        self.calls.append({"url": url, "params": dict(params)})
        key = (params["start"], params.get("end"), params.get("page_token"))
        if key not in self.pages_by_call:
            key = (params["start"], None, params.get("page_token"))
        payload = self.pages_by_call.get(key, {"news": [], "next_page_token": None})
        return _FakeResponse(payload)


def test_paper_key_guard_and_rps_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "src.ingest.d6_alpaca_news.downloader.get_env_key",
        lambda name: "AK_LIVE_KEY" if name == "ALPACA_API_KEY_ID" else "sec",
    )
    with pytest.raises(ValueError, match="PK"):
        load_alpaca_credentials()

    with pytest.raises(ValueError, match="PK"):
        AlpacaNewsClient("AK12345", "secret")

    client = AlpacaNewsClient("PK12345", "secret", rps=10.0, http_client=_MockHttpClient({}))
    assert client.rps == MAX_ALLOWED_RPS


def test_normalize_articles_pit_missing_body_and_dedup() -> None:
    raw_items = [
        {
            "id": 1002,
            "created_at": "2026-12-20T14:00:00Z",
            "updated_at": "2026-12-20T14:00:00Z",
            "headline": "Fed holds rates steady",
            "summary": "Summary text",
            "content": "Full article body text here.",
            "symbols": ["spy", "QQQ", "SPY"],
        },
        {
            "id": 1001,
            "created_at": "2026-12-20T12:00:00Z",
            "updated_at": "2026-12-20T12:00:00Z",
            "headline": "Bitcoin surges overnight",
            "summary": "Summary only",
            "content": "   ",  # whitespace-only -> flagged as missing body (None)
            "symbols": ["BTCUSD"],
        },
        {
            "id": 1003,
            "created_at": "2026-12-20T15:00:00Z",
            "headline": "Headline only item",
            "content": None,
            "symbols": None,
        },
        # Duplicate id=1001 should be deduplicated
        {
            "id": "1001",
            "created_at": "2026-12-20T12:00:00Z",
            "headline": "Bitcoin surges overnight",
            "content": "",
            "symbols": ["BTCUSD"],
        },
    ]

    df = normalize_news_to_articles(raw_items)
    assert list(df.columns) == list(ARTICLES_COLUMNS)
    assert len(df) == 3
    assert df["article_id"].tolist() == ["1001", "1002", "1003"]
    assert (df["source"] == ARTICLES_SOURCE).all()
    assert df.loc[df["article_id"] == "1002", "symbols"].iloc[0] == ["SPY", "QQQ"]
    assert df.loc[df["article_id"] == "1003", "symbols"].iloc[0] == []

    # known_time strictly > published_time (+1s)
    assert (df["known_time"] == df["published_time"] + pd.Timedelta(seconds=1)).all()
    validate_articles(df)

    # Point-in-time boundary check
    assert len(filter_pit(df, "2026-12-20T12:00:00Z")) == 0
    assert len(filter_pit(df, "2026-12-20T12:00:01Z")) == 1

    # Missing body flagging & stats
    flags = flag_missing_body(df)
    assert flags.tolist() == [True, False, True]
    assert df["body"].isna().tolist() == [True, False, True]
    stats = compute_body_stats(df)
    assert stats.total_articles == 3
    assert stats.present_body_count == 1
    assert stats.missing_body_count == 2
    assert stats.missing_body_pct == pytest.approx(66.6667, abs=1e-3)
    assert stats.has_missing_body_articles is True


def test_client_pagination_params_and_token_cycle() -> None:
    pages = {
        ("2026-12-20T00:00:00Z", "2026-12-21T00:00:00Z", None): {
            "news": [{"id": 1, "created_at": "2026-12-20T01:00:00Z", "headline": "A", "content": "Body A", "symbols": ["AAPL"]}],
            "next_page_token": "tok1",
        },
        ("2026-12-20T00:00:00Z", "2026-12-21T00:00:00Z", "tok1"): {
            "news": [{"id": 2, "created_at": "2026-12-20T02:00:00Z", "headline": "B", "content": "", "symbols": ["MSFT"]}],
            "next_page_token": None,
        },
    }
    mock_http = _MockHttpClient(pages)
    client = AlpacaNewsClient("PK_TEST", "secret", http_client=mock_http)

    articles, raw_pages = client.fetch_window(
        start="2026-12-20T00:00:00Z",
        end="2026-12-21T00:00:00Z",
    )
    assert len(articles) == 2
    assert len(raw_pages) == 2
    assert mock_http.calls[0]["params"]["include_content"] == "true"
    assert mock_http.calls[0]["params"]["exclude_contentless"] == "false"
    assert mock_http.calls[0]["params"]["sort"] == "asc"

    bad_pages = {
        ("2026-12-20T00:00:00Z", "2026-12-21T00:00:00Z", None): {"news": [], "next_page_token": "loop"},
        ("2026-12-20T00:00:00Z", "2026-12-21T00:00:00Z", "loop"): {"news": [], "next_page_token": "loop"},
    }
    bad_client = AlpacaNewsClient("PK_TEST", "secret", http_client=_MockHttpClient(bad_pages))
    with pytest.raises(RuntimeError, match="Repeated"):
        bad_client.fetch_window(start="2026-12-20T00:00:00Z", end="2026-12-21T00:00:00Z")


def test_run_download_raw_clean_and_resume(tmp_path: Path) -> None:
    pages = {
        ("2026-12-20T00:00:00Z", "2026-12-21T00:00:00Z", None): {
            "news": [
                {
                    "id": 10,
                    "created_at": "2026-12-20T10:00:00Z",
                    "headline": "NVDA announces chip",
                    "content": "Detailed NVDA press release.",
                    "symbols": ["NVDA"],
                },
                {
                    "id": 11,
                    "created_at": "2026-12-20T11:00:00Z",
                    "headline": "No body headline",
                    "content": "",
                    "symbols": ["AMD"],
                },
            ],
            "next_page_token": "p2",
        },
        ("2026-12-20T00:00:00Z", "2026-12-21T00:00:00Z", "p2"): {
            "news": [
                {
                    "id": 11,  # intentional cross-page duplicate
                    "created_at": "2026-12-20T11:00:00Z",
                    "headline": "No body headline",
                    "content": "",
                    "symbols": ["AMD"],
                },
                {
                    "id": 12,
                    "created_at": "2026-12-20T12:00:00Z",
                    "headline": "BTC rallies",
                    "content": "Crypto market update.",
                    "symbols": ["BTCUSD"],
                },
            ],
            "next_page_token": None,
        },
    }
    mock_http = _MockHttpClient(pages)
    fixed_now = datetime(2026, 12, 27, 0, 0, 0, tzinfo=UTC)
    client = AlpacaNewsClient("PK_TEST", "secret", http_client=mock_http, clock=lambda: fixed_now)

    raw_dir = tmp_path / "raw"
    clean_dir = tmp_path / "clean"
    state_path = raw_dir / "resume_state.json"

    summary1 = run_download(
        start="2026-12-20T00:00:00Z",
        end="2026-12-21T00:00:00Z",
        raw_dir=raw_dir,
        clean_dir=clean_dir,
        state_path=state_path,
        client=client,
        discover_earliest=False,
    )
    assert summary1.pages_fetched == 2
    assert summary1.windows_completed == 1
    assert summary1.body_stats.total_articles == 3
    assert summary1.body_stats.missing_body_count == 1
    assert summary1.body_stats.has_missing_body_articles is True

    # Raw JSON pages saved untouched
    raw_page0 = raw_dir / "20261220T000000Z__20261221T000000Z" / "page_00000.json"
    assert raw_page0.is_file()
    assert json.loads(raw_page0.read_text(encoding="utf-8"))["next_page_token"] == "p2"

    # Clean Parquet validated strictly via DuckDB round-trip
    pq_path = clean_dir / "articles.parquet"
    assert pq_path.is_file()
    loaded = read_parquet(pq_path, "articles")
    validate_articles(loaded)
    assert len(loaded) == 3
    assert loaded["article_id"].tolist() == ["10", "11", "12"]
    assert loaded["body"].isna().tolist() == [False, True, False]

    # Resume run must skip completed window with 0 new API calls
    calls_before = len(mock_http.calls)
    summary2 = run_download(
        start="2026-12-20T00:00:00Z",
        end="2026-12-21T00:00:00Z",
        raw_dir=raw_dir,
        clean_dir=clean_dir,
        state_path=state_path,
        client=client,
        discover_earliest=False,
    )
    assert summary2.windows_skipped_resumed == 1
    assert summary2.pages_fetched == 0
    assert len(mock_http.calls) == calls_before


def test_mid_window_cursor_resume_and_earliest_discovery(tmp_path: Path) -> None:
    # Simulate multi-page window interrupted after page 0, then resumed at page 1
    pages = {
        ("2026-12-20T00:00:00Z", "2026-12-21T00:00:00Z", None): {
            "news": [{"id": 100, "created_at": "2026-12-20T01:00:00Z", "headline": "P0", "content": "Body 0"}],
            "next_page_token": "tok_mid",
        },
        ("2026-12-20T00:00:00Z", "2026-12-21T00:00:00Z", "tok_mid"): {
            "news": [{"id": 101, "created_at": "2026-12-20T02:00:00Z", "headline": "P1", "content": "Body 1"}],
            "next_page_token": None,
        },
    }
    mock_http = _MockHttpClient(pages)
    fixed_now = datetime(2026, 12, 27, 0, 0, 0, tzinfo=UTC)
    client = AlpacaNewsClient("PK_TEST", "secret", http_client=mock_http, clock=lambda: fixed_now)

    raw_dir = tmp_path / "raw"
    clean_dir = tmp_path / "clean"
    state_path = raw_dir / "resume_state.json"

    # First run with immediate timeout after 1st page (max_runtime_seconds=0.0 triggers before page 1? Let's use custom clock/time)
    # Use a tiny positive max_runtime_seconds and advance monotonic via monkeypatch
    t_vals = iter([0.0, 0.0, 0.0, 999.0])
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("src.ingest.d6_alpaca_news.downloader.time.monotonic", lambda: next(t_vals, 999.0))
        s1 = run_download(
            start="2026-12-20T00:00:00Z",
            end="2026-12-21T00:00:00Z",
            raw_dir=raw_dir,
            clean_dir=clean_dir,
            state_path=state_path,
            client=client,
            max_runtime_seconds=10.0,
            discover_earliest=False,
        )
    assert s1.stopped_early_time_limit is True
    assert s1.pages_fetched == 1
    assert s1.body_stats.total_articles == 1

    # Second run resumes directly from tok_mid without re-fetching page 0
    s2 = run_download(
        start="2026-12-20T00:00:00Z",
        end="2026-12-21T00:00:00Z",
        raw_dir=raw_dir,
        clean_dir=clean_dir,
        state_path=state_path,
        client=client,
        discover_earliest=False,
    )
    assert s2.pages_fetched == 1
    assert s2.windows_completed == 1
    assert s2.body_stats.total_articles == 2
    assert mock_http.calls[-1]["params"]["page_token"] == "tok_mid"

    # Earliest discovery test over 10 days where articles only start on day 9
    disc_pages = {
        ("2026-12-10T00:00:00Z", "2026-12-20T00:00:00Z", None): {
            "news": [{"id": 200, "created_at": "2026-12-19T05:00:00Z", "headline": "First", "content": "x"}],
            "next_page_token": None,
        },
        ("2026-12-19T00:00:00Z", "2026-12-20T00:00:00Z", None): {
            "news": [{"id": 200, "created_at": "2026-12-19T05:00:00Z", "headline": "First", "content": "x"}],
            "next_page_token": None,
        },
    }
    disc_http = _MockHttpClient(disc_pages)
    disc_client = AlpacaNewsClient("PK_TEST", "secret", http_client=disc_http, clock=lambda: fixed_now)
    s3 = run_download(
        start="2026-12-10T00:00:00Z",
        end="2026-12-20T00:00:00Z",
        raw_dir=tmp_path / "raw_disc",
        clean_dir=tmp_path / "clean_disc",
        client=disc_client,
        discover_earliest=True,
    )
    assert s3.discovered_earliest_time == pd.Timestamp("2026-12-19T05:00:00Z")
    assert s3.windows_total == 10
    assert s3.windows_skipped_resumed == 8  # days 10..17 skipped cleanly in 1 probe call
    assert s3.windows_completed == 2  # days 18 and 19 fetched


def test_size_estimate_and_validator_rejection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    monkeypatch.setattr(
        "src.ingest.common.shutil.disk_usage",
        lambda _p: SimpleNamespace(total=2000 * 1024**3, used=500 * 1024**3, free=1500 * 1024**3),
    )
    est = estimate_full_history_size(
        sample_days=7.0,
        sample_articles=1000,
        sample_raw_bytes=2_000_000,
        sample_clean_bytes=500_000,
        target_years=12.0,
        data_dir=tmp_path,
    )
    assert est.projected_total_gb > 0
    assert est.within_budget is True

    windows = build_date_windows("2026-12-20", "2026-12-23", window_days=1)
    assert len(windows) == 3

    bad_df = pd.DataFrame(
        {
            "article_id": ["a1"],
            "published_time": [pd.Timestamp("2026-12-20T12:00:00Z")],
            "known_time": [pd.Timestamp("2026-12-20T11:59:59Z")],
            "symbols": [["SPY"]],
            "headline": ["Bad"],
            "body": ["Body"],
            "source": [ARTICLES_SOURCE],
        }
    )
    with pytest.raises(ContractViolationError, match="known_time precedes published_time"):
        validate_articles(bad_df)


def test_consolidate_unified_articles(tmp_path: Path) -> None:
    from contracts.schemas import write_parquet
    from src.ingest.d6_alpaca_news.downloader import consolidate_unified_articles

    def _mk(aid: str, pub: str, kn: str, src: str) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "article_id": [aid],
                "published_time": [pd.Timestamp(pub)],
                "known_time": [pd.Timestamp(kn)],
                "symbols": [["AAPL"]],
                "headline": [f"Headline {aid}"],
                "body": [f"Body {aid}"],
                "source": [src],
            }
        )

    p6 = tmp_path / "d6.parquet"
    p7 = tmp_path / "d7.parquet"
    p11 = tmp_path / "d11.parquet"
    out = tmp_path / "articles.parquet"

    write_parquet(_mk("alp:1", "2026-05-01T12:00:00Z", "2026-05-01T12:00:01Z", "alpaca_news"), p6, "articles")
    write_parquet(_mk("fed:1", "2020-03-15T21:00:00Z", "2020-03-15T21:00:00Z", "fed_fomc"), p7, "articles")
    write_parquet(_mk("sec_8k:1", "2016-01-15T21:05:00Z", "2016-01-15T21:05:01Z", "sec_edgar_8k"), p11, "articles")

    df, meta = consolidate_unified_articles(d6_path=p6, d7_path=p7, d11_8k_path=p11, output_path=out)
    validate_articles(df)
    assert out.is_file()
    assert meta["total_rows"] == 3
    assert df["article_id"].tolist() == ["sec_8k:1", "fed:1", "alp:1"]
    assert meta["by_source"] == {"sec_edgar_8k": 1, "fed_fomc": 1, "alpaca_news": 1}
