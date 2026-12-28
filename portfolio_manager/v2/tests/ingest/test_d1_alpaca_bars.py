"""Unit tests for Task D1 Alpaca 1Day & 30Min bar downloader."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from contracts.asof import filter_pit
from contracts.schemas import SERIES_COLUMNS, read_parquet
from contracts.validators import ContractViolationError, validate_series
from src.ingest.d1_alpaca_bars.downloader import (
    AlpacaBarsClient,
    estimate_full_history_size,
    load_alpaca_credentials,
    load_core_symbols,
    load_full_universe_symbols,
    normalize_bars_to_series,
    run_download,
    to_alpaca_symbol,
)


class _FakeResponse:
    def __init__(self, payload: dict[str, Any], status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code
        self.text = json.dumps(payload)

    def json(self) -> dict[str, Any]:
        return self._payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class _MockHttpClient:
    def __init__(self, pages_by_call: dict[tuple[str, str, str | None], dict[str, Any]]) -> None:
        self.pages_by_call = pages_by_call
        self.calls: list[dict[str, Any]] = []

    def get(self, url: str, params: dict[str, Any] | None = None, headers: dict[str, str] | None = None) -> _FakeResponse:
        assert params is not None
        self.calls.append({"url": url, "params": dict(params)})
        key = (params["symbols"], params["timeframe"], params.get("page_token"))
        payload = self.pages_by_call.get(key, {"bars": {}, "next_page_token": None})
        return _FakeResponse(payload)


def test_load_core_symbols_matches_assets_yaml() -> None:
    syms = load_core_symbols()
    assert "SPY" in syms
    assert len(syms) == 36  # 1 SPY + 9 country + 11 sector + 10 fat caps + 5 DAT
    assert len(set(syms)) == 36
    assert {"MCHI", "XLK", "NVDA", "MSTR", "COIN"}.issubset(set(syms))


def test_paper_key_guard_enforced(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("src.ingest.d1_alpaca_bars.downloader.get_env_key", lambda name: "AK_LIVE_KEY" if name == "ALPACA_API_KEY_ID" else "sec")
    with pytest.raises(ValueError, match="PK"):
        load_alpaca_credentials()

    with pytest.raises(ValueError, match="PK"):
        AlpacaBarsClient("AK12345", "secret")


def test_normalize_1day_early_close_and_known_time() -> None:
    raw = [
        {"t": "2026-12-23T05:00:00Z", "o": 728.51, "h": 734.82, "l": 726.94, "c": 734.44, "v": 34174520},
        {"t": "2026-12-24T05:00:00Z", "o": 736.62, "h": 740.47, "l": 736.27, "c": 740.23, "v": 27937951},
    ]
    df = normalize_bars_to_series("SPY", "1Day", raw)
    assert list(df.columns) == list(SERIES_COLUMNS)
    assert len(df) == 10  # 2 days * 5 OHLCV fields
    validate_series(df, allow_nan_values=False)

    # Regular session closes 16:00 ET = 21:00 UTC in Dec; Christmas Eve closes 13:00 ET = 18:00 UTC
    closes = sorted(df["event_time"].unique())
    assert closes[0] == pd.Timestamp("2026-12-23T21:00:00Z")
    assert closes[1] == pd.Timestamp("2026-12-24T18:00:00Z")
    assert (df["known_time"] == df["event_time"] + pd.Timedelta(seconds=1)).all()

    # Point-in-time check: at exact close, known_time (+1s) is NOT yet visible; 1s later it IS visible
    assert len(filter_pit(df, "2026-12-23T21:00:00Z")) == 0
    assert len(filter_pit(df, "2026-12-23T21:00:01Z")) == 5


def test_normalize_30min_rth_filter_and_known_time() -> None:
    raw = [
        # Pre-market 08:30 ET (13:30 UTC in EST) -> excluded when rth_only=True
        {"t": "2026-12-24T13:30:00Z", "o": 735.0, "h": 735.5, "l": 734.8, "c": 735.1, "v": 1000},
        # First RTH 30m bar 09:30 ET (14:30 UTC) -> close 15:00 UTC
        {"t": "2026-12-24T14:30:00Z", "o": 736.6, "h": 737.0, "l": 736.0, "c": 736.8, "v": 50000},
        # Last RTH bar on early close 12:30 ET (17:30 UTC) -> close 18:00 UTC
        {"t": "2026-12-24T17:30:00Z", "o": 740.0, "h": 740.5, "l": 739.8, "c": 740.2, "v": 40000},
        # Post-market 13:00 ET (18:00 UTC) -> excluded when rth_only=True
        {"t": "2026-12-24T18:00:00Z", "o": 740.2, "h": 740.3, "l": 740.1, "c": 740.2, "v": 2000},
    ]
    df_rth = normalize_bars_to_series("SPY", "30Min", raw, rth_only=True)
    validate_series(df_rth, allow_nan_values=False)
    assert len(df_rth) == 10  # 2 RTH bars * 5 fields
    assert set(df_rth["event_time"]) == {
        pd.Timestamp("2026-12-24T15:00:00Z"),
        pd.Timestamp("2026-12-24T18:00:00Z"),
    }
    assert (df_rth["known_time"] == df_rth["event_time"] + pd.Timedelta(seconds=1)).all()

    df_all = normalize_bars_to_series("SPY", "30Min", raw, rth_only=False)
    assert len(df_all) == 20  # all 4 bars * 5 fields


def test_client_pagination_recent_guard_and_token_cycle() -> None:
    pages = {
        ("SPY", "1Day", None): {
            "bars": {"SPY": [{"t": "2026-12-22T05:00:00Z", "o": 1, "h": 2, "l": 1, "c": 2, "v": 10}]},
            "next_page_token": "tok1",
        },
        ("SPY", "1Day", "tok1"): {
            "bars": {"SPY": [{"t": "2026-12-23T05:00:00Z", "o": 2, "h": 3, "l": 2, "c": 3, "v": 20}]},
            "next_page_token": None,
        },
    }
    mock_http = _MockHttpClient(pages)
    fixed_now = datetime(2026, 12, 27, 23, 0, 0, tzinfo=UTC)
    client = AlpacaBarsClient("PK_TEST", "secret", http_client=mock_http, clock=lambda: fixed_now)

    bars, raw_pages = client.fetch_symbol_bars("SPY", "1Day", "2026-12-22", None)
    assert len(bars) == 2
    assert len(raw_pages) == 2
    assert mock_http.calls[0]["params"]["adjustment"] == "all"
    assert mock_http.calls[0]["params"]["feed"] == "sip"
    assert mock_http.calls[0]["params"]["end"] == "2026-12-27T22:44:00Z"  # 16-min SIP guard

    # Repeated page_token must raise rather than loop forever
    bad_pages = {
        ("SPY", "1Day", None): {"bars": {"SPY": []}, "next_page_token": "loop"},
        ("SPY", "1Day", "loop"): {"bars": {"SPY": []}, "next_page_token": "loop"},
    }
    bad_client = AlpacaBarsClient("PK_TEST", "secret", http_client=_MockHttpClient(bad_pages), clock=lambda: fixed_now)
    with pytest.raises(RuntimeError, match="Repeated"):
        bad_client.fetch_symbol_bars("SPY", "1Day", "2026-12-22")


def test_run_download_writes_raw_clean_and_resumes(tmp_path: Path) -> None:
    pages = {
        ("SPY", "1Day", None): {
            "bars": {"SPY": [{"t": "2026-12-23T05:00:00Z", "o": 728.5, "h": 734.8, "l": 726.9, "c": 734.4, "v": 1000}]},
            "next_page_token": None,
        },
        ("NVDA", "1Day", None): {
            "bars": {"NVDA": [{"t": "2026-12-23T05:00:00Z", "o": 180.0, "h": 185.0, "l": 179.0, "c": 184.0, "v": 2000}]},
            "next_page_token": None,
        },
        ("SPY", "30Min", None): {
            "bars": {"SPY": [{"t": "2026-12-23T14:30:00Z", "o": 728.5, "h": 730.0, "l": 728.0, "c": 729.5, "v": 500}]},
            "next_page_token": None,
        },
        ("NVDA", "30Min", None): {
            "bars": {"NVDA": [{"t": "2026-12-23T14:30:00Z", "o": 180.0, "h": 181.0, "l": 179.5, "c": 180.5, "v": 800}]},
            "next_page_token": None,
        },
    }
    mock_http = _MockHttpClient(pages)
    client = AlpacaBarsClient("PK_TEST", "secret", http_client=mock_http)
    raw_dir = tmp_path / "raw"
    clean_dir = tmp_path / "clean"

    summary1 = run_download(
        symbols=["SPY", "NVDA"],
        timeframes=["1Day", "30Min"],
        start_date="2026-12-23",
        end_date="2026-12-24",
        raw_dir=raw_dir,
        clean_dir=clean_dir,
        client=client,
    )
    assert summary1.timeframe_counts == {"1Day": 10, "30Min": 10}
    assert summary1.skipped_resumed == 0
    assert len(mock_http.calls) == 4

    # Verify raw JSONL untouched
    raw_spy_1d = raw_dir / "1Day" / "SPY_2026-12-23_2026-12-24.jsonl"
    assert raw_spy_1d.is_file()
    assert json.loads(raw_spy_1d.read_text(encoding="utf-8").strip()) == pages[("SPY", "1Day", None)]

    # Verify DuckDB read_parquet across clean dir and contract validation
    all_df = read_parquet(clean_dir, "series")
    assert len(all_df) == 20
    validate_series(all_df, allow_nan_values=False)

    # Corrupt known_time check: validate_series must reject future/causal violations
    bad_df = all_df.copy()
    bad_df.loc[0, "known_time"] = bad_df.loc[0, "event_time"] - pd.Timedelta(seconds=1)
    with pytest.raises(ContractViolationError):
        validate_series(bad_df)

    # Resume check: second run makes 0 new HTTP requests and skips all 4 items
    summary2 = run_download(
        symbols=["SPY", "NVDA"],
        timeframes=["1Day", "30Min"],
        start_date="2026-12-23",
        end_date="2026-12-24",
        raw_dir=raw_dir,
        clean_dir=clean_dir,
        client=client,
    )
    assert summary2.skipped_resumed == 4
    assert len(mock_http.calls) == 4


def test_estimate_full_history_size_budget(tmp_path: Path) -> None:
    est = estimate_full_history_size(
        sample_raw_bytes=500_000,
        sample_clean_bytes=150_000,
        sample_symbols=36,
        sample_days=5,
        target_symbols=750,
        target_years=11.0,
        data_dir=tmp_path,
    )
    assert est.projected_total_gb > 0
    assert est.projected_raw_gb > est.projected_clean_gb


def test_share_class_symbol_normalization_and_unserved_ticker(tmp_path: Path) -> None:
    assert to_alpaca_symbol("BRK-B") == "BRK.B"
    assert to_alpaca_symbol("BRK.B") == "BRK.B"
    assert to_alpaca_symbol("bf-b") == "BF.B"

    pages = {
        ("BRK.B", "1Day", None): {
            "bars": {"BRK.B": [{"t": "2026-12-23T05:00:00Z", "o": 450.0, "h": 455.0, "l": 448.0, "c": 454.0, "v": 1000}]},
            "next_page_token": None,
        },
    }

    class _StatusAwareMock(_MockHttpClient):
        def get(self, url: str, params: dict[str, Any] | None = None, headers: dict[str, str] | None = None) -> _FakeResponse:
            assert params is not None
            if params["symbols"] == "DEAD.X":
                self.calls.append({"url": url, "params": dict(params)})
                return _FakeResponse({"message": "invalid symbol"}, status_code=400)
            return super().get(url, params=params, headers=headers)

    mock_http = _StatusAwareMock(pages)
    client = AlpacaBarsClient("PK_TEST", "secret", http_client=mock_http)
    summary = run_download(
        symbols=["BRK-B", "DEAD.X"],
        timeframes=["1Day"],
        start_date="2026-12-23",
        end_date="2026-12-24",
        raw_dir=tmp_path / "raw",
        clean_dir=tmp_path / "clean",
        client=client,
    )
    # BRK-B queried Alpaca as BRK.B but preserved canonical asset_id "BRK-B"
    assert mock_http.calls[0]["params"]["symbols"] == "BRK.B"
    brk_df = read_parquet(tmp_path / "clean" / "BRK-B_1Day.parquet", "series")
    assert set(brk_df["asset_id"]) == {"BRK-B"}
    assert "DEAD.X:1Day" in summary.empty_symbols

    # Verify load_full_universe_symbols deduplicates core + D12 symbols
    iv_path = tmp_path / "intervals.parquet"
    pd.DataFrame({"symbol": ["AAPL", "BRK.B", "ATVI"]}).to_parquet(iv_path)
    full_syms = load_full_universe_symbols(d12_intervals_path=iv_path)
    assert "SPY" in full_syms and "BRK.B" in full_syms and "ATVI" in full_syms
    assert len(full_syms) == len(set(full_syms))
