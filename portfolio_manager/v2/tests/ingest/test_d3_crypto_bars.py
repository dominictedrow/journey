"""Unit tests for Task D3 Crypto 30m, 2h, and 1d candle downloader."""

from __future__ import annotations

import io
import json
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from contracts.asof import filter_pit
from contracts.schemas import SERIES_COLUMNS, read_parquet
from contracts.validators import ContractViolationError, validate_series
from src.ingest.d3_crypto_bars.downloader import (
    ALPACA_CRYPTO_BARS_URL,
    AlpacaCryptoClient,
    BinanceVisionClient,
    estimate_full_history_size,
    load_alpaca_credentials,
    load_crypto_universe,
    normalize_alpaca_bars_to_series,
    normalize_asset_id,
    parse_binance_kline_csv,
    run_download,
    to_binance_symbol,
)


def _make_zip(csv_name: str, csv_text: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(csv_name, csv_text.encode("utf-8"))
    return buf.getvalue()


class _FakeHttpResponse:
    def __init__(
        self,
        *,
        status_code: int = 200,
        content: bytes = b"",
        json_payload: dict[str, Any] | None = None,
    ) -> None:
        self.status_code = status_code
        self.content = content
        self._json = json_payload
        self.text = json.dumps(json_payload) if json_payload is not None else content.decode("utf-8", errors="replace")

    def json(self) -> dict[str, Any]:
        assert self._json is not None
        return self._json

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class _MockRouterHttpClient:
    def __init__(self, routes: dict[str, _FakeHttpResponse], alpaca_pages: dict[tuple[str, str, str | None], dict[str, Any]] | None = None) -> None:
        self.routes = routes
        self.alpaca_pages = alpaca_pages or {}
        self.calls: list[dict[str, Any]] = []

    def get(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> _FakeHttpResponse:
        self.calls.append({"url": url, "params": dict(params) if params else None})
        if url == ALPACA_CRYPTO_BARS_URL:
            assert params is not None
            key = (params["symbols"], params["timeframe"], params.get("page_token"))
            payload = self.alpaca_pages.get(key, {"bars": {}, "next_page_token": None})
            return _FakeHttpResponse(status_code=200, json_payload=payload)
        if url in self.routes:
            return self.routes[url]
        return _FakeHttpResponse(status_code=404)


def test_universe_and_symbol_normalization() -> None:
    universe = load_crypto_universe()
    assert len(universe) == 13
    assert universe[:3] == ["BTC/USD", "ETH/USD", "SOL/USD"]
    assert "DOGE/USD" in universe
    assert normalize_asset_id("btcusdt") == "BTC/USD"
    assert normalize_asset_id("ETH-USD") == "ETH/USD"
    assert to_binance_symbol("SOL/USD") == "SOLUSDT"


def test_alpaca_paper_key_guard_enforced(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "src.ingest.d3_crypto_bars.downloader.get_env_key",
        lambda name: "AK_LIVE_KEY" if name == "ALPACA_API_KEY_ID" else "sec",
    )
    with pytest.raises(ValueError, match="PK"):
        load_alpaca_credentials()
    with pytest.raises(ValueError, match="PK"):
        AlpacaCryptoClient("AK_BAD", "secret")


def test_parse_binance_ms_and_us_and_pit_boundary() -> None:
    # Mix pre-2025 13-digit ms (2024-12-31T23:30:00Z = 1735687800000) and 2025+ 16-digit us (2025-01-01T00:00:00Z = 1735689600000000)
    csv_text = (
        "open_time,open,high,low,close,volume,close_time,qav,trades,tbv,tqv,ignore\n"
        "1735687800000,93400.0,93600.0,93300.0,93500.0,120.5,1735689599999,0,10,0,0,0\n"
        "1735689600000000,93500.0,93800.0,93450.0,93750.0,150.2,1735691399999999,0,12,0,0,0\n"
    )
    df = parse_binance_kline_csv(csv_text.encode("utf-8"), "BTCUSDT", "30m")
    assert list(df.columns) == list(SERIES_COLUMNS)
    assert len(df) == 10  # 2 bars * 5 fields
    assert set(df["asset_id"]) == {"BTC/USD"}
    assert set(df["field"]) == {"open_30m", "high_30m", "low_30m", "close_30m", "volume_30m"}
    validate_series(df, allow_nan_values=False)

    closes = sorted(df["event_time"].unique())
    assert closes[0] == pd.Timestamp("2025-01-01T00:00:00Z")
    assert closes[1] == pd.Timestamp("2025-01-01T00:30:00Z")
    assert (df["known_time"] == df["event_time"] + pd.Timedelta(seconds=1)).all()

    # Exact PIT test: at bar close, known_time (+1s) is NOT visible; 1s later it IS visible
    assert len(filter_pit(df, "2025-01-01T00:00:00Z")) == 0
    assert len(filter_pit(df, "2025-01-01T00:00:01Z")) == 5


def test_alpaca_crypto_client_pagination_and_cycle_guard() -> None:
    pages = {
        ("BTC/USD", "2Hour", None): {
            "bars": {"BTC/USD": [{"t": "2026-12-26T00:00:00Z", "o": 46000, "h": 46500, "l": 45900, "c": 46200, "v": 1.2}]},
            "next_page_token": "p2",
        },
        ("BTC/USD", "2Hour", "p2"): {
            "bars": {"BTC/USD": [{"t": "2026-12-26T02:00:00Z", "o": 46200, "h": 46600, "l": 46100, "c": 46400, "v": 1.4}]},
            "next_page_token": None,
        },
    }
    mock_http = _MockRouterHttpClient({}, alpaca_pages=pages)
    fixed_now = datetime(2026, 12, 27, 12, 0, 0, tzinfo=UTC)
    client = AlpacaCryptoClient("PK_TEST", "secret", http_client=mock_http, clock=lambda: fixed_now)
    bars, raw_pages = client.fetch_symbol_bars("BTC/USD", "2h", "2026-12-26T00:00:00Z", None)
    assert len(bars) == 2
    assert len(raw_pages) == 2
    assert mock_http.calls[0]["params"]["end"] == "2026-12-27T11:59:00Z"

    df = normalize_alpaca_bars_to_series("BTC/USD", "2h", bars)
    validate_series(df, allow_nan_values=False)
    assert set(df["field"]) == {"open_2h", "high_2h", "low_2h", "close_2h", "volume_2h"}

    bad_pages = {
        ("BTC/USD", "1Day", None): {"bars": {}, "next_page_token": "stuck"},
        ("BTC/USD", "1Day", "stuck"): {"bars": {}, "next_page_token": "stuck"},
    }
    bad_client = AlpacaCryptoClient(
        "PK_TEST", "secret", http_client=_MockRouterHttpClient({}, alpaca_pages=bad_pages), clock=lambda: fixed_now
    )
    with pytest.raises(RuntimeError, match="Repeated"):
        bad_client.fetch_symbol_bars("BTC/USD", "1d", "2026-12-20T00:00:00Z")


def test_run_download_binance_plus_alpaca_fallback_and_resume(tmp_path: Path) -> None:
    # Day 1 (2026-12-25) comes from Binance Vision zip; Day 2 (2026-12-26) returns 404 on Binance Vision
    # and is filled by Alpaca fallback!
    zip_d1 = _make_zip(
        "BTCUSDT-1d-2026-12-25.csv",
        "1798156800000000,47000.0,47500.0,46800.0,47200.0,1000.0,1798243199999999,0,50,0,0,0\n",
    )
    routes = {
        "https://data.binance.vision/data/spot/daily/klines/BTCUSDT/1d/BTCUSDT-1d-2026-12-25.zip": _FakeHttpResponse(
            status_code=200, content=zip_d1
        ),
    }
    alpaca_pages = {
        ("BTC/USD", "1Day", None): {
            "bars": {
                "BTC/USD": [
                    {"t": "2026-12-26T00:00:00Z", "o": 47200.0, "h": 47800.0, "l": 47100.0, "c": 47600.0, "v": 2.5}
                ]
            },
            "next_page_token": None,
        }
    }
    mock_http = _MockRouterHttpClient(routes, alpaca_pages=alpaca_pages)
    b_client = BinanceVisionClient(http_client=mock_http)
    fixed_now = datetime(2026, 12, 27, 23, 0, 0, tzinfo=UTC)
    a_client = AlpacaCryptoClient("PK_TEST", "secret", http_client=mock_http, clock=lambda: fixed_now)

    raw_dir = tmp_path / "raw"
    clean_dir = tmp_path / "clean"

    s1 = run_download(
        symbols=["BTC/USD"],
        timeframes=["1d"],
        start_date="2026-12-25",
        end_date="2026-12-26",
        source="auto",
        alpaca_tail_fill=True,
        raw_dir=raw_dir,
        clean_dir=clean_dir,
        binance_client=b_client,
        alpaca_client=a_client,
        discover_months=False,
        now_utc=pd.Timestamp(fixed_now),
    )
    assert s1.timeframe_counts == {"1d": 10}  # 2 days * 5 fields
    assert s1.alpaca_fallback_calls == 1
    assert s1.skipped_resumed == 0

    # Raw Binance zip untouched + raw Alpaca JSONL untouched
    raw_zip_path = raw_dir / "binance_vision" / "1d" / "BTCUSDT" / "daily" / "BTCUSDT-1d-2026-12-25.zip"
    assert raw_zip_path.is_file()
    assert raw_zip_path.read_bytes() == zip_d1
    alpaca_jsonl = raw_dir / "alpaca_crypto" / "1d" / "BTC_USD_20261226_20261226.jsonl"
    assert alpaca_jsonl.is_file()

    # Clean Parquet validated via DuckDB + validate_series
    clean_df = read_parquet(clean_dir, "series")
    assert len(clean_df) == 10
    assert set(clean_df["source"]) == {"binance_vision", "alpaca_crypto"}
    validate_series(clean_df, allow_nan_values=False)

    # Corrupt known_time check
    bad = clean_df.copy()
    bad.loc[0, "known_time"] = bad.loc[0, "event_time"] - pd.Timedelta(seconds=1)
    with pytest.raises(ContractViolationError):
        validate_series(bad)

    # Resume check: re-run skips all chunks with 0 new HTTP calls
    calls_before = len(mock_http.calls)
    s2 = run_download(
        symbols=["BTC/USD"],
        timeframes=["1d"],
        start_date="2026-12-25",
        end_date="2026-12-26",
        source="auto",
        alpaca_tail_fill=True,
        raw_dir=raw_dir,
        clean_dir=clean_dir,
        binance_client=b_client,
        alpaca_client=a_client,
        discover_months=False,
        now_utc=pd.Timestamp(fixed_now),
    )
    assert len(mock_http.calls) == calls_before
    assert s2.skipped_resumed == 3  # 2 daily Binance keys + 1 Alpaca tail key
    assert s2.alpaca_fallback_calls == 0


def test_estimate_full_history_size(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from collections import namedtuple

    Usage = namedtuple("Usage", ["total", "used", "free"])
    monkeypatch.setattr("src.ingest.common.shutil.disk_usage", lambda _p: Usage(2000 * 1024**3, 200 * 1024**3, 1800 * 1024**3))
    est = estimate_full_history_size(
        sample_raw_bytes=1_500_000,
        sample_clean_bytes=1_000_000,
        sample_symbols=13,
        sample_days=7,
        target_symbols=13,
        target_years=9.4,
        data_dir=tmp_path,
    )
    assert est.projected_total_gb < 2.0
    assert est.within_budget

    monkeypatch.setattr("src.ingest.common.shutil.disk_usage", lambda _p: Usage(100 * 1024**3, 52 * 1024**3, 48 * 1024**3))
    est_tight = estimate_full_history_size(
        sample_raw_bytes=1_500_000,
        sample_clean_bytes=1_000_000,
        sample_symbols=13,
        sample_days=7,
        target_symbols=13,
        target_years=9.4,
        data_dir=tmp_path,
    )
    assert not est_tight.within_budget
