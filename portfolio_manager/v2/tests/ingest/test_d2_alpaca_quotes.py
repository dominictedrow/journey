"""Unit and validation tests for Task D2 Alpaca SIP L1 quotes & trades downloader."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from contracts.asof import filter_pit
from contracts.schemas import ORDER_BOOK_COLUMNS, SERIES_COLUMNS, read_parquet
from contracts.validators import (
    ContractViolationError,
    validate_order_book,
    validate_series,
)
from src.ingest.d2_alpaca_quotes.downloader import (
    AlpacaQuotesClient,
    build_o2_session_windows,
    build_rth_snapshot_windows,
    estimate_quotes_footprint,
    filter_quotes,
    load_50_stock_universe,
    load_alpaca_credentials,
    load_sample_symbols,
    normalize_quotes_to_order_book,
    normalize_trades_to_series,
    run_batched_snapshot_backfill,
    run_download,
    split_balanced_batches,
)
from src.paths import DATA_CLEAN_DIR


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
    def __init__(self, routes: dict[tuple[str, str, str | None], dict[str, Any]]) -> None:
        self.routes = routes
        self.calls: list[dict[str, Any]] = []

    def get(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> _FakeResponse:
        assert params is not None
        self.calls.append({"url": url, "params": dict(params)})
        parts = url.rstrip("/").split("/")
        symbol, endpoint = parts[-2], parts[-1]
        key = (symbol, endpoint, params.get("page_token"))
        payload = self.routes.get(key, {endpoint: [], "next_page_token": None, "symbol": symbol})
        return _FakeResponse(payload)


def test_load_sample_symbols_from_assets_yaml() -> None:
    syms = load_sample_symbols()
    assert syms[0] == "SPY"
    assert len(syms) == 11  # SPY + 10 Fat Caps
    assert {"NVDA", "GOOGL", "META", "AVGO", "AMZN", "MSFT", "TSLA", "AAPL", "MU", "AMD"}.issubset(set(syms))


def test_paper_key_guard_and_rps_ceiling(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "src.ingest.d2_alpaca_quotes.downloader.get_env_key",
        lambda name: "AK_LIVE_FORBIDDEN" if name == "ALPACA_API_KEY_ID" else "sec",
    )
    with pytest.raises(ValueError, match="PK"):
        load_alpaca_credentials()

    with pytest.raises(ValueError, match="PK"):
        AlpacaQuotesClient("AK12345", "secret")

    with pytest.raises(ValueError, match="rps"):
        AlpacaQuotesClient("PK_TEST", "secret", rps=3.0)


def test_crossed_and_invalid_quote_filtering_and_order_book_schema() -> None:
    raw_quotes = [
        # Valid L1 quote
        {"t": "2026-12-23T14:30:00.001Z", "bp": 728.48, "bs": 680, "ap": 728.55, "as": 560},
        # Crossed quote (bp > ap) -> must drop
        {"t": "2026-12-23T14:30:01.000Z", "bp": 728.60, "bs": 100, "ap": 728.55, "as": 100},
        # Zero bid price -> must drop
        {"t": "2026-12-23T14:30:02.000Z", "bp": 0.0, "bs": 100, "ap": 728.55, "as": 100},
        # Negative ask size -> must drop
        {"t": "2026-12-23T14:30:03.000Z", "bp": 728.40, "bs": 100, "ap": 728.55, "as": -5},
        # Locked quote (bp == ap) -> kept when drop_locked=False, dropped when drop_locked=True
        {"t": "2026-12-23T14:30:04.000Z", "bp": 728.50, "bs": 200, "ap": 728.50, "as": 150},
        # Missing timestamp -> must drop
        {"t": "", "bp": 728.40, "bs": 100, "ap": 728.55, "as": 100},
    ]

    valid_default, stats_default = filter_quotes(raw_quotes, drop_locked=False)
    assert stats_default["total"] == 6
    assert stats_default["kept"] == 2
    assert stats_default["dropped_crossed"] == 1
    assert stats_default["dropped_invalid_price"] == 1
    assert stats_default["dropped_invalid_size"] == 1
    assert stats_default["dropped_bad_time"] == 1
    assert len(valid_default) == 2

    df = normalize_quotes_to_order_book("SPY", raw_quotes)
    assert list(df.columns) == list(ORDER_BOOK_COLUMNS)
    assert len(df) == 4  # 2 valid quotes * (bid + ask)
    assert set(df["side"]) == {"bid", "ask"}
    assert (df["level"] == 0).all()
    assert (df["source"] == "alpaca_l1_quotes").all()
    assert (df["price"] > 0).all()
    assert (df["size"] >= 0).all()
    validate_order_book(df)

    df_no_locked = normalize_quotes_to_order_book("SPY", raw_quotes, drop_locked=True)
    assert len(df_no_locked) == 2  # only the non-locked quote


def test_trades_normalization_vwap_and_known_time_causality() -> None:
    raw_trades = [
        # Two prints at exact same nanosecond -> aggregated via VWAP & summed size
        {"t": "2026-12-23T14:30:00.011953874Z", "p": 100.0, "s": 100},
        {"t": "2026-12-23T14:30:00.011953874Z", "p": 102.0, "s": 300},
        # Invalid zero price -> dropped
        {"t": "2026-12-23T14:30:01.000000000Z", "p": 0.0, "s": 50},
    ]
    df = normalize_trades_to_series("NVDA", raw_trades, known_lag_seconds=1.0)
    assert list(df.columns) == list(SERIES_COLUMNS)
    assert len(df) == 2  # trade_price + trade_size
    validate_series(df, allow_nan_values=False)

    px = float(df.loc[df["field"] == "trade_price", "value"].iloc[0])
    sz = float(df.loc[df["field"] == "trade_size", "value"].iloc[0])
    assert px == pytest.approx(101.5)
    assert sz == pytest.approx(400.0)
    assert (df["known_time"] > df["event_time"]).all()
    assert (df["source"] == "alpaca_sip_trades").all()

    # Point-in-time check: invisible at exact event_time, visible after +1s known_time
    ev = df["event_time"].iloc[0]
    assert len(filter_pit(df, ev)) == 0
    assert len(filter_pit(df, ev + pd.Timedelta(seconds=1))) == 2

    with pytest.raises(ValueError, match="known_lag_seconds"):
        normalize_trades_to_series("NVDA", raw_trades, known_lag_seconds=0.0)


def test_client_pagination_sip_guard_and_token_cycle() -> None:
    routes = {
        ("SPY", "quotes", None): {
            "quotes": [{"t": "2026-12-23T15:00:00Z", "bp": 700.0, "bs": 100, "ap": 700.1, "as": 200}],
            "next_page_token": "q_tok_1",
            "symbol": "SPY",
        },
        ("SPY", "quotes", "q_tok_1"): {
            "quotes": [{"t": "2026-12-23T15:00:01Z", "bp": 700.1, "bs": 150, "ap": 700.2, "as": 120}],
            "next_page_token": None,
            "symbol": "SPY",
        },
        ("SPY", "trades", None): {
            "trades": [{"t": "2026-12-23T15:00:00.5Z", "p": 700.05, "s": 50}],
            "next_page_token": None,
            "symbol": "SPY",
        },
    }
    mock_http = _MockHttpClient(routes)
    fixed_now = datetime(2026, 12, 27, 23, 0, 0, tzinfo=UTC)
    client = AlpacaQuotesClient("PK_TEST", "secret", http_client=mock_http, clock=lambda: fixed_now)

    quotes, q_pages = client.fetch_symbol_quotes("SPY", "2026-12-23", None)
    trades, t_pages = client.fetch_symbol_trades("SPY", "2026-12-23", None)
    assert len(quotes) == 2
    assert len(q_pages) == 2
    assert len(trades) == 1
    assert len(t_pages) == 1
    assert mock_http.calls[0]["params"]["feed"] == "sip"
    assert mock_http.calls[0]["params"]["end"] == "2026-12-27T22:44:00Z"

    # Repeated page_token must raise rather than loop infinitely
    bad_routes = {
        ("SPY", "quotes", None): {"quotes": [], "next_page_token": "loop"},
        ("SPY", "quotes", "loop"): {"quotes": [], "next_page_token": "loop"},
    }
    bad_client = AlpacaQuotesClient("PK_TEST", "secret", http_client=_MockHttpClient(bad_routes), clock=lambda: fixed_now)
    with pytest.raises(RuntimeError, match="Repeated"):
        bad_client.fetch_symbol_quotes("SPY", "2026-12-23")


def test_run_download_sample_and_resume_idempotency(tmp_path: Path) -> None:
    fixed_now = datetime(2026, 12, 27, 23, 0, 0, tzinfo=UTC)
    windows = build_rth_snapshot_windows("2026-12-24", "2026-12-24", interval_minutes=120, clock=lambda: fixed_now)
    assert len(windows) >= 2  # Early close day Dec 24 still has multiple RTH windows

    routes = {
        ("SPY", "quotes", None): {
            "quotes": [
                {"t": "2026-12-24T14:35:00Z", "bp": 740.0, "bs": 300, "ap": 740.05, "as": 200},
            ],
            "next_page_token": "ignored_when_single_page",
            "symbol": "SPY",
        },
        ("SPY", "trades", None): {
            "trades": [
                {"t": "2026-12-24T14:35:00Z", "p": 740.02, "s": 100},
            ],
            "next_page_token": None,
            "symbol": "SPY",
        },
    }
    mock_http = _MockHttpClient(routes)
    client = AlpacaQuotesClient("PK_TEST", "secret", http_client=mock_http, clock=lambda: fixed_now)
    raw_dir = tmp_path / "raw"
    clean_dir = tmp_path / "clean"

    summary1 = run_download(
        symbols=["SPY"],
        start_date="2026-12-24",
        end_date="2026-12-24",
        mode="sample",
        snapshot_minutes=120,
        raw_dir=raw_dir,
        clean_dir=clean_dir,
        client=client,
    )
    assert summary1.quote_rows == 2
    assert summary1.trade_rows == 2
    assert summary1.skipped_resumed == 0
    calls_after_first = len(mock_http.calls)
    assert calls_after_first == len(windows) * 2

    ob_path = clean_dir / "order_book.parquet"
    tr_path = clean_dir / "trades_series.parquet"
    assert ob_path.is_file()
    assert tr_path.is_file()

    ob_df = read_parquet(ob_path, "order_book")
    tr_df = read_parquet(tr_path, "series")
    validate_order_book(ob_df)
    validate_series(tr_df, allow_nan_values=False)
    assert (ob_df["source"] == "alpaca_l1_quotes").all()
    assert (tr_df["known_time"] > tr_df["event_time"]).all()

    # Corrupt side check: validate_order_book must reject invalid side
    bad_ob = ob_df.copy()
    bad_ob.loc[0, "side"] = "mid"
    with pytest.raises(ContractViolationError):
        validate_order_book(bad_ob)

    # Resume check: second run makes 0 new HTTP requests
    summary2 = run_download(
        symbols=["SPY"],
        start_date="2026-12-24",
        end_date="2026-12-24",
        mode="sample",
        snapshot_minutes=120,
        raw_dir=raw_dir,
        clean_dir=clean_dir,
        client=client,
    )
    assert summary2.skipped_resumed == 1
    assert len(mock_http.calls) == calls_after_first


def test_estimate_quotes_footprint_and_disk_budget(tmp_path: Path) -> None:
    est = estimate_quotes_footprint(
        probe_raw_bytes=3_000_000,
        probe_clean_bytes=500_000,
        probe_quotes_count=20_000,
        probe_trades_count=5_000,
        probe_symbols=3,
        probe_minutes=1.0,
        target_stocks=50,
        target_days=60,
        data_dir=tmp_path,
    )
    assert est.projected_total_gb > 20.0
    assert est.within_budget is False
    assert est.estimated_api_requests > 100_000
    assert est.estimated_hours_at_rps > 10.0


def test_50_stock_universe_and_batched_snapshot_backfill(tmp_path: Path) -> None:
    syms = load_50_stock_universe()
    assert len(syms) == 50
    assert len(set(syms)) == 50
    assert syms[0] == "SPY"
    assert {"NVDA", "BRK.B", "JPM", "LLY", "XOM", "NEE", "PLD", "LIN"}.issubset(set(syms))

    batches = split_balanced_batches(syms, batch_size=25)
    assert len(batches) == 2
    assert len(batches[0]) == 25 and len(batches[1]) == 25
    assert set(batches[0]) | set(batches[1]) == set(syms)

    fixed_now = datetime(2026, 12, 27, 23, 0, 0, tzinfo=UTC)
    day_wins = build_o2_session_windows("2026-12-23", "2026-12-24", window_seconds=4, clock=lambda: fixed_now)
    assert set(day_wins.keys()) == {"2026-12-23", "2026-12-24"}
    assert len(day_wins["2026-12-23"]) == 7
    assert len(day_wins["2026-12-24"]) >= 5  # Early close day

    class _MultiMockHttp:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        def get(self, url: str, params: dict[str, Any] | None = None, headers: dict[str, str] | None = None) -> _FakeResponse:
            assert params is not None
            self.calls.append({"url": url, "params": dict(params)})
            endpoint = url.rstrip("/").split("/")[-1]
            sym_list = params["symbols"].split(",")
            t0 = params["start"]
            t1 = params["end"]
            if endpoint == "quotes":
                q_map = {
                    s: [
                        {"t": t0, "bp": 100.0, "bs": 100, "ap": 100.04, "as": 100},
                        # Locked quote must be dropped when drop_locked=True
                        {"t": t0.replace("Z", ".500Z"), "bp": 100.02, "bs": 50, "ap": 100.02, "as": 50},
                        # Crossed quote must be dropped
                        {"t": t1, "bp": 100.10, "bs": 50, "ap": 100.05, "as": 50},
                    ]
                    for s in sym_list
                }
                return _FakeResponse({"quotes": q_map, "next_page_token": None})
            t_map = {s: [{"t": t0, "p": 100.01, "s": 25}] for s in sym_list}
            return _FakeResponse({"trades": t_map, "next_page_token": None})

    mock_http = _MultiMockHttp()
    client = AlpacaQuotesClient("PK_TEST", "secret", rps=1.8, http_client=mock_http, clock=lambda: fixed_now)
    s1 = run_batched_snapshot_backfill(
        symbols=["SPY", "NVDA", "BRK.B"],
        start_date="2026-12-23",
        end_date="2026-12-23",
        batch_size=2,
        window_seconds=4,
        drop_locked=True,
        raw_dir=tmp_path / "raw",
        clean_dir=tmp_path / "clean",
        client=client,
    )
    assert s1.quote_rows == 3 * 7 * 2  # 3 symbols * 7 checkpoints * (bid+ask)
    assert s1.trade_rows == 3 * 7 * 2  # 3 symbols * 7 checkpoints * (price+size)
    assert s1.raw_quotes_filtered["dropped_locked"] == 3 * 7
    assert s1.raw_quotes_filtered["dropped_crossed"] == 3 * 7

    ob_df = read_parquet(tmp_path / "clean" / "order_book.parquet", "order_book")
    validate_order_book(ob_df)
    piv = ob_df.pivot(index=["asset_id", "time"], columns="side", values="price")
    assert (piv["bid"] < piv["ask"]).all()

    # Resume check: 0 new calls
    calls_before = len(mock_http.calls)
    s2 = run_batched_snapshot_backfill(
        symbols=["SPY", "NVDA", "BRK.B"],
        start_date="2026-12-23",
        end_date="2026-12-23",
        batch_size=2,
        window_seconds=4,
        drop_locked=True,
        raw_dir=tmp_path / "raw",
        clean_dir=tmp_path / "clean",
        client=client,
    )
    assert s2.skipped_resumed == 1
    assert len(mock_http.calls) == calls_before


def test_real_downloaded_parquet_valid_if_present() -> None:
    clean_root = DATA_CLEAN_DIR / "d2_alpaca_quotes"
    ob_path = clean_root / "order_book.parquet"
    tr_path = clean_root / "trades_series.parquet"
    if not (ob_path.is_file() and tr_path.is_file()):
        pytest.skip("Real D2 sample Parquet not yet downloaded on disk")

    ob_df = read_parquet(ob_path, "order_book")
    tr_df = read_parquet(tr_path, "series")
    assert not ob_df.empty
    assert not tr_df.empty
    assert list(ob_df.columns) == list(ORDER_BOOK_COLUMNS)
    assert list(tr_df.columns) == list(SERIES_COLUMNS)
    assert (ob_df["level"] == 0).all()
    assert (ob_df["source"] == "alpaca_l1_quotes").all()
    assert (tr_df["known_time"] > tr_df["event_time"]).all()
    validate_order_book(ob_df)
    validate_series(tr_df, allow_nan_values=False)
    # Zero crossed and zero locked quotes in consolidated order_book.parquet
    piv = ob_df.pivot(index=["asset_id", "time"], columns="side", values="price")
    assert (piv["bid"] < piv["ask"]).all()
