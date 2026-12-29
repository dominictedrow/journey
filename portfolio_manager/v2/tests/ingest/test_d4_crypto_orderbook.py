"""Unit and validation tests for Task D4 Crypto L2 Order-Book Depth Downloader."""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from contracts.schemas import ORDER_BOOK_COLUMNS, ORDER_BOOK_SCHEMA, read_parquet
from contracts.validators import ContractViolationError, validate_order_book
from src.ingest.d4_crypto_orderbook.downloader import (
    CHD_API_BASE,
    OKX_BOOKS_URL,
    OKX_HISTORY_URL,
    CryptoHFTDataClient,
    OkxOrderBookClient,
    _epoch_to_utc_ns,
    estimate_full_history_size,
    load_core_crypto_universe,
    normalize_asset_id,
    parse_cryptohftdata_parquet,
    parse_okx_books_response,
    parse_okx_history_tar_gz,
    run_download,
    to_binance_symbol,
    to_chd_symbol,
    to_okx_inst_id,
)
from src.paths import DATA_CLEAN_DIR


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
        self.text = (
            json.dumps(json_payload)
            if json_payload is not None
            else content.decode("utf-8", errors="replace")
        )

    def json(self) -> dict[str, Any]:
        assert self._json is not None
        return self._json

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class _MockRouterHttp:
    def __init__(
        self,
        *,
        books_payloads: dict[str, dict[str, Any]] | None = None,
        history_meta: dict[str, Any] | None = None,
        archive_bytes: dict[str, bytes] | None = None,
        chd_files: dict[str, bytes] | None = None,
    ) -> None:
        self.books_payloads = books_payloads or {}
        self.history_meta = history_meta or {"code": "0", "data": []}
        self.archive_bytes = archive_bytes or {}
        self.chd_files = chd_files or {}
        self.calls: list[dict[str, Any]] = []

    def get(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> _FakeHttpResponse:
        self.calls.append({"url": url, "params": dict(params) if params else None})
        if url == OKX_BOOKS_URL:
            assert params is not None
            inst_id = params["instId"]
            return _FakeHttpResponse(json_payload=self.books_payloads[inst_id])
        if url == OKX_HISTORY_URL:
            return _FakeHttpResponse(json_payload=self.history_meta)
        if url in self.archive_bytes:
            return _FakeHttpResponse(content=self.archive_bytes[url])
        if url == f"{CHD_API_BASE}/download":
            assert params is not None
            fpath = params["file"]
            if fpath in self.chd_files:
                return _FakeHttpResponse(content=self.chd_files[fpath])
            return _FakeHttpResponse(status_code=404, json_payload={"error": "not_found"})
        return _FakeHttpResponse(status_code=404)


def _make_okx_tar_gz(inner_name: str, lines: list[dict[str, Any]]) -> bytes:
    payload = ("\n".join(json.dumps(line) for line in lines) + "\n").encode("utf-8")
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        info = tarfile.TarInfo(name=inner_name)
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))
    return buf.getvalue()


def _make_chd_parquet_bytes(rows: list[dict[str, Any]]) -> bytes:
    df = pd.DataFrame(rows)
    buf = io.BytesIO()
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), buf)
    return buf.getvalue()


def test_universe_and_symbol_mapping() -> None:
    core = load_core_crypto_universe()
    assert core == ["BTC/USD", "ETH/USD", "SOL/USD"]
    assert normalize_asset_id("BTC-USDT") == "BTC/USD"
    assert normalize_asset_id("ETHUSDT") == "ETH/USD"
    assert normalize_asset_id("SOL") == "SOL/USD"
    assert to_okx_inst_id("BTC/USD") == "BTC-USDT"
    assert to_binance_symbol("ETH/USD") == "ETHUSDT"
    assert to_chd_symbol("SOL/USD", "okx_spot") == "SOL-USDT"
    assert to_chd_symbol("SOL/USD", "binance_spot") == "SOLUSDT"
    assert to_chd_symbol("SOL/USD", "hyperliquid_spot") == "SOL"


def test_okx_books_parser_ordering_and_crossed_invalid_filtering() -> None:
    # Deliberately out-of-order bids/asks, invalid levels (price<=0, size<0), and a crossed entry
    payload = {
        "code": "0",
        "msg": "",
        "data": [
            {
                "ts": "1798408800000",
                "bids": [
                    ["49990.0", "1.5", "0", "2"],
                    ["50000.0", "2.0", "0", "4"],
                    ["-10.0", "1.0", "0", "1"],  # invalid negative price
                    ["49995.0", "0.5", "0", "1"],
                    ["49985.0", "-3.0", "0", "1"],  # invalid negative size
                ],
                "asks": [
                    ["50020.0", "3.0", "0", "5"],
                    ["50005.0", "1.2", "0", "2"],
                    ["0.0", "1.0", "0", "1"],  # invalid zero price
                    ["50010.0", "0.8", "0", "3"],
                ],
            },
            {
                # Crossed snapshot (best_bid 50020 > best_ask 50005) -> must be dropped
                "ts": "1798408860000",
                "bids": [["50020.0", "1.0", "0", "1"]],
                "asks": [["50005.0", "1.0", "0", "1"]],
            },
            {
                # Locked snapshot (best_bid == best_ask == 50000)
                "ts": "1798408920000",
                "bids": [["50000.0", "1.0", "0", "1"]],
                "asks": [["50000.0", "1.0", "0", "1"]],
            },
        ],
    }

    stats: dict[str, int] = {}
    df = parse_okx_books_response(payload, "BTC/USD", top_levels=2, drop_locked=False, stats=stats)
    assert list(df.columns) == list(ORDER_BOOK_COLUMNS)
    validate_order_book(df)
    assert stats["dropped_crossed"] == 1
    assert stats["dropped_invalid_levels"] == 3
    assert stats["snapshots_kept"] == 2

    # First snapshot kept with top-2 ordered best-to-worst
    t0 = pd.Timestamp(1798408800000, unit="ms", tz="UTC")
    s0 = df[df["time"] == t0]
    bids0 = s0[s0["side"] == "bid"].sort_values("level")
    asks0 = s0[s0["side"] == "ask"].sort_values("level")
    assert list(bids0["level"]) == [0, 1]
    assert list(bids0["price"]) == [50000.0, 49995.0]
    assert list(asks0["level"]) == [0, 1]
    assert list(asks0["price"]) == [50005.0, 50010.0]

    # Locked snapshot dropped when drop_locked=True
    stats_locked: dict[str, int] = {}
    df_no_lock = parse_okx_books_response(payload, "BTC/USD", top_levels=2, drop_locked=True, stats=stats_locked)
    assert stats_locked["dropped_locked"] == 1
    assert len(df_no_lock) == 4


def test_okx_history_tar_gz_reconstruction_and_resampling() -> None:
    lines = [
        {
            "instId": "SOL-USDT",
            "action": "snapshot",
            "ts": "1798243200000",
            "bids": [["61.30", "10.0", "1"], ["61.20", "20.0", "2"], ["61.10", "30.0", "3"]],
            "asks": [["61.40", "12.0", "1"], ["61.50", "22.0", "2"], ["61.60", "32.0", "3"]],
        },
        {
            # 10s later: delete 61.30 bid (size 0), add 61.35 bid, update 61.40 ask (skipped by 60s resample)
            "instId": "SOL-USDT",
            "action": "update",
            "ts": "1798243210000",
            "bids": [["61.30", "0", "0"], ["61.35", "15.0", "2"]],
            "asks": [["61.40", "8.0", "1"]],
        },
        {
            # 60s after t0: crossed update (61.55 bid > 61.40 ask) -> skipped at emission
            "instId": "SOL-USDT",
            "action": "update",
            "ts": "1798243260000",
            "bids": [["61.55", "5.0", "1"]],
            "asks": [],
        },
        {
            # 65s after t0: uncross (delete 61.55 bid) -> emitted cleanly
            "instId": "SOL-USDT",
            "action": "update",
            "ts": "1798243265000",
            "bids": [["61.55", "0", "0"]],
            "asks": [],
        },
    ]
    tar_bytes = _make_okx_tar_gz("SOL-USDT-L2orderbook-400lv-2026-12-26.data", lines)
    stats: dict[str, int] = {}
    df = parse_okx_history_tar_gz(
        tar_bytes,
        "SOL/USD",
        top_levels=2,
        sample_interval_seconds=60,
        stats=stats,
    )
    validate_order_book(df)
    assert stats["dropped_crossed"] == 1
    assert stats["snapshots_kept"] == 2
    assert len(df) == 8  # 2 timestamps * 2 sides * 2 levels

    t_last = df["time"].max()
    bids_last = df[(df["time"] == t_last) & (df["side"] == "bid")].sort_values("level")
    asks_last = df[(df["time"] == t_last) & (df["side"] == "ask")].sort_values("level")
    # 61.30 was deleted, 61.35 was inserted, 61.55 was inserted then deleted -> [61.35, 61.20]
    assert list(bids_last["price"]) == [61.35, 61.20]
    assert list(asks_last["price"]) == [61.40, 61.50]
    assert list(asks_last["size"]) == [8.0, 22.0]


def test_cryptohftdata_parquet_parser_pit_and_updates() -> None:
    # Mix received_time (ns) >= event_time (ms), incremental size=0 delete, and negative price
    t0_ms = 1798408799000
    t0_ns = 1798408800_000_000_000  # received after event_time
    t1_ms = 1798408865000
    t1_ns = 1798408865_100_000_000
    rows = [
        {"received_time": t0_ns, "event_time": t0_ms, "symbol": "ETH-USDT", "event_type": "snapshot", "side": "bid", "price": "3000.0", "quantity": "4.0"},
        {"received_time": t0_ns, "event_time": t0_ms, "symbol": "ETH-USDT", "event_type": "snapshot", "side": "bid", "price": "2999.0", "quantity": "8.0"},
        {"received_time": t0_ns, "event_time": t0_ms, "symbol": "ETH-USDT", "event_type": "snapshot", "side": "ask", "price": "3001.0", "quantity": "3.0"},
        {"received_time": t0_ns, "event_time": t0_ms, "symbol": "ETH-USDT", "event_type": "snapshot", "side": "ask", "price": "3002.0", "quantity": "6.0"},
        # 65s later update: remove 3001.0 ask, add 3000.5 ask, ignore invalid -1.0 price
        {"received_time": t1_ns, "event_time": t1_ms, "symbol": "ETH-USDT", "event_type": "update", "side": "ask", "price": "3001.0", "quantity": "0"},
        {"received_time": t1_ns, "event_time": t1_ms, "symbol": "ETH-USDT", "event_type": "update", "side": "ask", "price": "3000.5", "quantity": "2.5"},
        {"received_time": t1_ns, "event_time": t1_ms, "symbol": "ETH-USDT", "event_type": "update", "side": "bid", "price": "-1.0", "quantity": "1.0"},
    ]
    pq_bytes = _make_chd_parquet_bytes(rows)
    stats: dict[str, int] = {}
    df = parse_cryptohftdata_parquet(pq_bytes, top_levels=2, sample_interval_seconds=60, stats=stats)
    validate_order_book(df)
    assert set(df["asset_id"]) == {"ETH/USD"}
    assert stats["dropped_invalid_levels"] == 1
    assert stats["snapshots_kept"] == 2
    assert df["time"].min() == pd.Timestamp(t0_ns, unit="ns", tz="UTC")
    assert df["time"].max() == pd.Timestamp(t1_ns, unit="ns", tz="UTC")
    # Verify PIT: future run_time check rejects future rows
    with pytest.raises(ContractViolationError):
        validate_order_book(df, run_time=pd.Timestamp(t0_ns, unit="ns", tz="UTC"))


def test_disk_budget_over_20gb_stop_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    est = estimate_full_history_size(
        source_label="OKX Historical L2",
        sample_raw_bytes=400 * 1024 * 1024,  # 400 MB/day
        sample_clean_bytes=5 * 1024 * 1024,
        sample_units=1.0,
        target_units=1400.0,
        target_coins=3,
        target_days=1400,
        sample_description="1d x 3 coins",
        data_dir=tmp_path,
    )
    assert est.projected_total_gb > 500.0
    assert est.within_budget is False

    logged: list[tuple[str, str]] = []
    monkeypatch.setattr(
        "src.ingest.d4_crypto_orderbook.downloader.log_waiting_for_dom",
        lambda tid, msg: logged.append((tid, msg)),
    )
    mock_http = _MockRouterHttp()
    chd_c = CryptoHFTDataClient(api_key="", http_client=mock_http)
    summary = run_download(
        mode="cryptohftdata",
        symbols=["BTC/USD", "ETH/USD", "SOL/USD"],
        start_date="2025-06-28",
        end_date="2026-12-27",
        raw_dir=tmp_path / "raw",
        clean_dir=tmp_path / "clean",
        chd_client=chd_c,
    )
    assert summary.budget_blocked is True
    assert summary.total_rows == 0
    assert len(mock_http.calls) == 0  # Refused before hitting network
    assert logged and logged[0][0] == "D4"


def test_end_to_end_sample_parquet_and_resume_idempotency(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("src.ingest.d4_crypto_orderbook.downloader.log_waiting_for_dom", lambda *a, **k: None)

    chd_btc = _make_chd_parquet_bytes([
        {"received_time": 1798322400_000_000_000, "event_time": 1798322399900, "symbol": "BTC-USDT", "event_type": "snapshot", "side": "bid", "price": "49000.0", "quantity": "1.2"},
        {"received_time": 1798322400_000_000_000, "event_time": 1798322399900, "symbol": "BTC-USDT", "event_type": "snapshot", "side": "ask", "price": "49001.0", "quantity": "0.9"},
    ])
    sol_tar = _make_okx_tar_gz(
        "SOL-USDT-L2orderbook-400lv-2026-12-26.data",
        [
            {
                "instId": "SOL-USDT",
                "action": "snapshot",
                "ts": "1798243200000",
                "bids": [["61.30", "10.0", "1"]],
                "asks": [["61.40", "12.0", "1"]],
            }
        ],
    )
    tar_url = "https://static.okx.com/cdn/okx/match/orderbook/pro/L2/400lv/daily/20261226/SOL-USDT-L2orderbook-400lv-2026-12-26.tar.gz"
    mock_http = _MockRouterHttp(
        books_payloads={
            "BTC-USDT": {"code": "0", "data": [{"ts": "1798408800000", "bids": [["49100", "1.0"]], "asks": [["49101", "1.5"]]}]},
            "SOL-USDT": {"code": "0", "data": [{"ts": "1798408800000", "bids": [["60.10", "5.0"]], "asks": [["60.12", "4.0"]]}]},
        },
        history_meta={
            "code": "0",
            "data": [
                {
                    "details": [
                        {
                            "instId": "SOL-USDT",
                            "groupDetails": [
                                {
                                    "dateTs": "1798243200000",
                                    "filename": "SOL-USDT-L2orderbook-400lv-2026-12-26.tar.gz",
                                    "sizeMB": "30.0",
                                    "url": tar_url,
                                }
                            ],
                        }
                    ]
                }
            ],
        },
        archive_bytes={tar_url: sol_tar},
        chd_files={"okx_spot/2026-12-26/22/BTC-USDT_orderbook.parquet": chd_btc},
    )

    okx_c = OkxOrderBookClient(http_client=mock_http)
    chd_c = CryptoHFTDataClient(api_key="", http_client=mock_http)

    raw_dir = tmp_path / "raw"
    clean_dir = tmp_path / "clean"
    s1 = run_download(
        mode="sample",
        symbols=["BTC/USD", "SOL/USD"],
        sample_date="2026-12-26",
        sample_hours=[22],
        live_snapshots=1,
        raw_dir=raw_dir,
        clean_dir=clean_dir,
        okx_client=okx_c,
        chd_client=chd_c,
    )
    assert s1.total_rows == 8  # BTC: 2 (chd) + 2 (okx_books); SOL: 2 (okx_books) + 2 (okx_history)
    assert s1.skipped_resumed == 0
    assert (clean_dir / "BTC_USD_orderbook.parquet").is_file()
    assert (clean_dir / "SOL_USD_orderbook.parquet").is_file()

    btc_tbl = pq.read_table(clean_dir / "BTC_USD_orderbook.parquet")
    assert btc_tbl.schema.equals(ORDER_BOOK_SCHEMA)
    btc_df = read_parquet(clean_dir / "BTC_USD_orderbook.parquet", "order_book")
    validate_order_book(btc_df)

    # Second run must resume cleanly with zero network requests and identical row count
    calls_before = len(mock_http.calls)
    s2 = run_download(
        mode="sample",
        symbols=["BTC/USD", "SOL/USD"],
        sample_date="2026-12-26",
        sample_hours=[22],
        live_snapshots=1,
        raw_dir=raw_dir,
        clean_dir=clean_dir,
        okx_client=okx_c,
        chd_client=chd_c,
    )
    # Second run must resume cleanly with zero network requests and identical row count
    assert s2.skipped_resumed >= 6
    assert s2.total_rows == s1.total_rows
    assert len(mock_http.calls) == calls_before


def test_nanosecond_timestamp_exact_int64_precision() -> None:
    """Verify 19-digit nanosecond timestamps preserve exact ns precision (ns_drift == 0)."""
    exact_ns = 1798322820240735333  # Would lose -101 ns if cast through IEEE-754 float64
    assert _epoch_to_utc_ns(exact_ns) == exact_ns
    assert _epoch_to_utc_ns(str(exact_ns)) == exact_ns
    assert _epoch_to_utc_ns(1798322820240) == 1798322820240_000_000

    # End-to-end through parse_cryptohftdata_parquet (int64 column AND string column)
    for rc_val in (exact_ns, str(exact_ns)):
        rows = [
            {
                "received_time": rc_val,
                "event_time": 1798322820100,
                "symbol": "BTC-USDT",
                "event_type": "snapshot",
                "side": "bid",
                "price": "49400.0",
                "quantity": "1.0",
            },
            {
                "received_time": rc_val,
                "event_time": 1798322820100,
                "symbol": "BTC-USDT",
                "event_type": "snapshot",
                "side": "ask",
                "price": "49401.1",
                "quantity": "0.5",
            },
        ]
        df = parse_cryptohftdata_parquet(_make_chd_parquet_bytes(rows), top_levels=1, sample_interval_seconds=0)
        validate_order_book(df)
        actual_ns = int(df["time"].iloc[0].value)
        assert actual_ns - exact_ns == 0


def test_okx_stream_backfill_discards_temp_tar_and_logs_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import src.ingest.d4_crypto_orderbook.downloader as d4_dl

    monkeypatch.setattr(d4_dl, "check_disk_budget", lambda *_a, **_kw: (True, 500.0, "OK"))
    monkeypatch.setattr(d4_dl, "log_waiting_for_dom", lambda *_a, **_kw: None)
    sol_tar = _make_okx_tar_gz(
        "SOL-USDT-L2orderbook-400lv-2026-12-20.data",
        [
            {
                "instId": "SOL-USDT",
                "action": "snapshot",
                "ts": "1797724800000",
                "bids": [["60.10", "10.0", "1"]],
                "asks": [["60.20", "12.0", "1"]],
            },
            {
                # Locked update should be dropped when drop_locked=True
                "instId": "SOL-USDT",
                "action": "snapshot",
                "ts": "1797724860000",
                "bids": [["60.15", "5.0", "1"]],
                "asks": [["60.15", "5.0", "1"]],
            },
        ],
    )
    tar_url = "https://static.okx.com/cdn/okx/match/orderbook/pro/L2/400lv/daily/20261220/SOL-USDT-L2orderbook-400lv-2026-12-20.tar.gz"
    mock_http = _MockRouterHttp(
        history_meta={
            "code": "0",
            "data": [
                {
                    "details": [
                        {
                            "instId": "SOL-USDT",
                            "groupDetails": [
                                {
                                    "dateTs": "1797724800000",
                                    "filename": "SOL-USDT-L2orderbook-400lv-2026-12-20.tar.gz",
                                    "sizeMB": "28.0",
                                    "url": tar_url,
                                }
                            ],
                        }
                    ]
                }
            ],
        },
        archive_bytes={tar_url: sol_tar},
    )
    okx_c = OkxOrderBookClient(http_client=mock_http)
    raw_dir = tmp_path / "raw"
    clean_dir = tmp_path / "clean"

    s1 = run_download(
        mode="okx-stream-backfill",
        symbols=["SOL/USD"],
        start_date="2026-12-20",
        end_date="2026-12-20",
        top_levels=1,
        sample_interval_seconds=60,
        drop_locked=True,
        raw_dir=raw_dir,
        clean_dir=clean_dir,
        okx_client=okx_c,
    )
    assert s1.total_rows == 2
    assert s1.dropped_locked == 1
    assert not list((raw_dir / "okx_history" / "_stream_tmp").glob("*.tar.gz"))
    manifest_lines = (raw_dir / "okx_stream_manifest.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(manifest_lines) == 1
    assert len(json.loads(manifest_lines[0])["sha256"]) == 64

    # Resume must hit 0 network archive downloads
    calls_before = len(mock_http.calls)
    s2 = run_download(
        mode="okx-stream-backfill",
        symbols=["SOL/USD"],
        start_date="2026-12-20",
        end_date="2026-12-20",
        top_levels=1,
        sample_interval_seconds=60,
        drop_locked=True,
        raw_dir=raw_dir,
        clean_dir=clean_dir,
        okx_client=okx_c,
    )
    assert s2.skipped_resumed >= 2
    assert len(mock_http.calls) == calls_before


def test_real_downloaded_orderbook_parquet_if_present() -> None:
    clean_dir = DATA_CLEAN_DIR / "d4_crypto_orderbook"
    parquets = sorted(clean_dir.glob("*_orderbook.parquet"))
    if not parquets:
        pytest.skip("Real D4 sample Parquet files not yet downloaded on disk")
    for p in parquets:
        tbl = pq.read_table(p)
        assert tbl.schema.equals(ORDER_BOOK_SCHEMA), f"Schema mismatch in {p}"
        df = read_parquet(p, "order_book")
        validate_order_book(df)
        assert not df.empty
        # Confirm strictly uncrossed AND unlocked books in clean output
        piv = df[df["level"] == 0].pivot_table(index=["asset_id", "time", "source"], columns="side", values="price")
        if "bid" in piv.columns and "ask" in piv.columns:
            both = piv.dropna(subset=["bid", "ask"])
            assert (both["bid"] < both["ask"]).all(), f"Crossed or locked book found in {p}"
