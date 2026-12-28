"""Offline unit tests for EXP-032 7-year resumable SIP + Yahoo 1m backfiller."""

from __future__ import annotations

import shutil
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from dt.collect.backfill_exp032 import (
    GlobalRateLimiter,
    RateLimitedTransport,
    _verify_bar_close_pit,
    backfill_core_etfs_7y,
    backfill_sp500_year_1m,
    backfill_yahoo_1m_exp032,
    fetch_sp500_constituents_for_year,
    verify_legacy_sp500_2026,
)
from dt.common import paths as dt_paths
from dt.common.config import DtSettings, load_settings


def _isolated_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> DtSettings:
    """Create a sandboxed DT_HOME copying YAML configs with dummy paper PK credentials."""
    cfg_dst = tmp_path / "configs"
    shutil.copytree(dt_paths.CONFIG_DIR, cfg_dst)
    env_stub = tmp_path / "stub.env"
    env_stub.write_text(
        "ALPACA_API_KEY_ID=PKTESTPAPERKEY000001\nALPACA_API_SECRET_KEY=testsecret\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(dt_paths, "DT_ROOT", tmp_path)
    monkeypatch.setenv("ALPACA_API_KEY_ID", "PKTESTPAPERKEY000001")
    monkeypatch.setenv("ALPACA_API_SECRET_KEY", "testsecret")
    return load_settings(config_dir=cfg_dst, env_file=env_stub)


def _make_equity_rows(ticker: str, timestamps: list[datetime]) -> pd.DataFrame:
    rows = [
        {
            "ticker": ticker,
            "ts": ts,
            "open": 100.0,
            "high": 101.0,
            "low": 99.5,
            "close": 100.5,
            "volume": 1000.0,
            "vwap": 100.25,
            "trade_count": 25,
            "source": "alpaca_sip",
            "released_at": ts + timedelta(minutes=1),
        }
        for ts in timestamps
    ]
    df = pd.DataFrame(rows)
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    df["released_at"] = pd.to_datetime(df["released_at"], utc=True)
    return df


def test_global_rate_limiter_thread_safety_and_429_backoff() -> None:
    # 20 rps -> 50ms minimum spacing across 4 concurrent threads (12 total requests)
    limiter = GlobalRateLimiter(max_rps=20.0)
    arrival_mono: list[float] = []
    rec_lock = threading.Lock()
    call_idx = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_idx
        now_m = time.monotonic()
        with rec_lock:
            arrival_mono.append(now_m)
            call_idx += 1
            idx = call_idx
        if idx == 3:
            return httpx.Response(429, headers={"Retry-After": "0.12"}, json={"message": "rate"})
        return httpx.Response(200, json={"ok": True})

    mock_inner = httpx.MockTransport(handler)

    def worker() -> None:
        rl_t = RateLimitedTransport(limiter, inner=mock_inner, owns_inner=False)
        with httpx.Client(base_url="https://data.alpaca.markets", transport=rl_t) as client:
            for _ in range(3):
                client.get("/v2/stocks/bars")

    threads = [threading.Thread(target=worker) for _ in range(4)]
    t0 = time.monotonic()
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    elapsed = time.monotonic() - t0

    assert len(arrival_mono) == 12
    assert limiter.request_count == 12
    ordered = sorted(arrival_mono)
    diffs = [b - a for a, b in zip(ordered, ordered[1:], strict=False)]
    # Allow minor OS timer jitter (40ms floor vs 50ms target), guaranteeing no burst pairs
    assert min(diffs) >= 0.038
    # 11 intervals * 0.05s = 0.55s minimum wall time (plus 429 backoff) -> strictly <= 20 rps
    assert (len(arrival_mono) - 1) / elapsed <= 20.5


def test_survivorship_free_constituents_by_year_parquet_filter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _isolated_settings(tmp_path, monkeypatch)
    m_df = pd.DataFrame(
        {
            "symbol": ["AAPL", "ALXN", "PLTR", "AGN", "BRK.B"],
            "start_date_utc": pd.to_datetime(
                [
                    "1996-01-02T05:00:00Z",
                    "2012-05-25T04:00:00Z",
                    "2024-09-23T04:00:00Z",
                    "1999-01-01T05:00:00Z",
                    "2010-02-16T05:00:00Z",
                ],
                utc=True,
            ),
            "end_date_utc": pd.to_datetime(
                [
                    None,
                    "2021-07-21T04:00:00Z",
                    None,
                    "2019-05-08T04:00:00Z",
                    None,
                ],
                utc=True,
            ),
            "sector": ["IT", "Health Care", "IT", "Health Care", "Financials"],
            "known_time": pd.to_datetime(["2020-01-01T00:00:00Z"] * 5, utc=True),
        }
    )
    m_path = tmp_path / "membership_intervals.parquet"
    pq.write_table(pa.Table.from_pandas(m_df, preserve_index=False), m_path)

    assert fetch_sp500_constituents_for_year(
        cfg, 2020, use_db=False, membership_parquet=m_path
    ) == ["AAPL", "ALXN", "BRK.B"]
    assert fetch_sp500_constituents_for_year(
        cfg, 2021, use_db=False, membership_parquet=m_path
    ) == ["AAPL", "ALXN", "BRK.B"]
    assert fetch_sp500_constituents_for_year(
        cfg, 2022, use_db=False, membership_parquet=m_path
    ) == ["AAPL", "BRK.B"]
    assert fetch_sp500_constituents_for_year(
        cfg, 2024, use_db=False, membership_parquet=m_path
    ) == ["AAPL", "BRK.B", "PLTR"]


def test_core_etfs_7y_reuses_legacy_2022_2026_and_enforces_pit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _isolated_settings(tmp_path, monkeypatch)
    bcfg = cfg.data.exp032_backfill
    all_etfs = list(dict.fromkeys([*bcfg.core_etfs, *bcfg.sector_etfs]))

    # Stage legacy 2022..2026 Parquet shards for all 21 ETFs
    legacy_dir = tmp_path / bcfg.legacy_core_parquet_dir
    legacy_dir.mkdir(parents=True, exist_ok=True)
    leg_timestamps = [
        datetime(2022, 1, 3, 14, 30, tzinfo=UTC),
        datetime(2026, 12, 24, 17, 59, tzinfo=UTC),
    ]
    for sym in all_etfs:
        df_leg = _make_equity_rows(sym, leg_timestamps)
        pq.write_table(
            pa.Table.from_pandas(df_leg, preserve_index=False),
            legacy_dir / f"{sym}.parquet",
            compression="zstd",
        )

    requested_starts: list[str] = []
    req_lock = threading.Lock()

    def sip_handler(request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        start_str = params["start"]
        with req_lock:
            requested_starts.append(start_str)
        yr = int(start_str[:4])
        syms = [s.strip().upper() for s in params["symbols"].split(",") if s.strip()]
        bars = {
            s: [
                {
                    "t": f"{yr}-06-15T14:30:00Z",
                    "o": 300.0,
                    "h": 301.0,
                    "l": 299.0,
                    "c": 300.5,
                    "v": 5000,
                    "vw": 300.2,
                    "n": 80,
                }
            ]
            for s in syms
        }
        return httpx.Response(200, json={"bars": bars, "next_page_token": None})

    now_ref = datetime(2026, 12, 28, 18, 0, tzinfo=UTC)
    res = backfill_core_etfs_7y(
        cfg,
        insert_db=False,
        num_workers=2,
        limiter=GlobalRateLimiter(max_rps=100.0),
        transport=httpx.MockTransport(sip_handler),
        now_utc=now_ref,
    )

    # Must ONLY query missing 2020 and 2021 windows (never 2022..2026!)
    queried_years = {int(s[:4]) for s in requested_starts}
    assert queried_years == {2020, 2021}
    assert res["tickers_completed"] == 21

    spy_7y = pq.read_table(tmp_path / bcfg.core_parquet_dir / "SPY.parquet").to_pandas()
    assert len(spy_7y) == 4  # 2020 + 2021 + 2022 + 2026
    assert spy_7y["open"].dtype == "float32"
    assert spy_7y["trade_count"].dtype == "int32"
    _verify_bar_close_pit(spy_7y)

    # Checkpoint resume: second call must issue zero HTTP requests
    before_reqs = len(requested_starts)
    res_resume = backfill_core_etfs_7y(
        cfg,
        insert_db=False,
        num_workers=2,
        limiter=GlobalRateLimiter(max_rps=100.0),
        transport=httpx.MockTransport(sip_handler),
        now_utc=now_ref,
    )
    assert len(requested_starts) == before_reqs
    assert res_resume["total_parquet_rows"] == 21 * 4

    # PIT violation guard test
    bad_df = spy_7y.copy()
    bad_df.loc[0, "released_at"] = bad_df.loc[0, "ts"] + pd.Timedelta(minutes=2)
    with pytest.raises(ValueError, match="PIT violation"):
        _verify_bar_close_pit(bad_df)


def test_sp500_year_resilient_subdivision_resume_and_2026_verify(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _isolated_settings(tmp_path, monkeypatch)
    bcfg = cfg.data.exp032_backfill

    m_df = pd.DataFrame(
        {
            "symbol": ["AAPL", "BAD422", "EMPTY0", "MSFT"],
            "start_date_utc": pd.to_datetime(["2015-01-01T00:00:00Z"] * 4, utc=True),
            "end_date_utc": pd.to_datetime([None, None, None, None], utc=True),
            "sector": ["IT"] * 4,
            "known_time": pd.to_datetime(["2015-01-01T00:00:00Z"] * 4, utc=True),
        }
    )
    m_path = tmp_path / "membership.parquet"
    pq.write_table(pa.Table.from_pandas(m_df, preserve_index=False), m_path)

    http_calls = 0
    lock = threading.Lock()

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal http_calls
        with lock:
            http_calls += 1
        syms = [s.strip().upper() for s in request.url.params["symbols"].split(",") if s.strip()]
        if "BAD422" in syms:
            return httpx.Response(422, json={"message": "invalid symbol BAD422"}, request=request)
        bars = {}
        for s in syms:
            if s == "EMPTY0":
                continue
            bars[s] = [
                {
                    "t": "2020-03-16T13:30:00Z",
                    "o": 150.0,
                    "h": 152.0,
                    "l": 149.0,
                    "c": 151.0,
                    "v": 12000,
                    "vw": 150.8,
                    "n": 210,
                }
            ]
        return httpx.Response(200, json={"bars": bars, "next_page_token": None})

    now_ref = datetime(2026, 12, 28, 18, 0, tzinfo=UTC)
    res_2020 = backfill_sp500_year_1m(
        2020,
        cfg,
        num_workers=2,
        limiter=GlobalRateLimiter(max_rps=100.0),
        transport=httpx.MockTransport(handler),
        use_db=False,
        membership_parquet=m_path,
        now_utc=now_ref,
    )

    assert res_2020["total_constituents"] == 4
    assert res_2020["batches_completed"] == 1
    assert res_2020["total_rows"] == 2  # AAPL + MSFT rescued despite BAD422 & EMPTY0
    assert res_2020["http_4xx_symbols"] == ["BAD422"]
    assert res_2020["empty_symbols"] == ["EMPTY0"]
    assert res_2020["skipped_symbols"] == ["BAD422", "EMPTY0"]

    calls_after_first = http_calls
    res_2020_again = backfill_sp500_year_1m(
        2020,
        cfg,
        num_workers=2,
        limiter=GlobalRateLimiter(max_rps=100.0),
        transport=httpx.MockTransport(handler),
        use_db=False,
        membership_parquet=m_path,
        now_utc=now_ref,
    )
    assert http_calls == calls_after_first
    assert res_2020_again["total_rows"] == 2

    # Stage synthetic legacy 2026 shard and verify without re-downloading
    dir_2026 = tmp_path / bcfg.legacy_sp500_2026_dir
    dir_2026.mkdir(parents=True, exist_ok=True)
    df_2026 = _make_equity_rows("AAPL", [datetime(2026, 5, 1, 14, 30, tzinfo=UTC)])
    pq.write_table(
        pa.Table.from_pandas(df_2026, preserve_index=False),
        dir_2026 / "batch_000.parquet",
        compression="zstd",
    )
    (dir_2026 / "checkpoint.json").write_text(
        '{"tickers": ["AAPL", "MSFT"], "skipped_symbols": []}',
        encoding="utf-8",
    )
    ver_2026 = verify_legacy_sp500_2026(cfg)
    assert ver_2026["batches_verified"] == 1
    assert ver_2026["total_rows"] == 1
    assert ver_2026["total_constituents"] == 2


def test_yahoo_1m_incremental_merge_and_dedup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _isolated_settings(tmp_path, monkeypatch)
    bcfg = cfg.data.exp032_backfill
    y_dir = tmp_path / bcfg.yahoo_parquet_dir
    y_dir.mkdir(parents=True, exist_ok=True)

    t0 = datetime(2026, 12, 24, 15, 0, tzinfo=UTC)
    existing = pd.DataFrame(
        {
            "symbol": ["ES=F"],
            "ts": pd.to_datetime([t0], utc=True),
            "open": [6000.0],
            "high": [6001.0],
            "low": [5999.0],
            "close": [6000.5],
            "volume": [500.0],
            "vwap": [6000.1667],
            "source": ["yahoo_1m"],
            "is_roll_adjusted": [False],
            "released_at": pd.to_datetime([t0 + timedelta(minutes=1)], utc=True),
        }
    )
    pq.write_table(
        pa.Table.from_pandas(existing, preserve_index=False),
        y_dir / "ES_F.parquet",
        compression="zstd",
    )

    payload = {
        "chart": {
            "result": [
                {
                    "timestamp": [
                        int(t0.timestamp()),  # duplicate of existing bar
                        int((t0 + timedelta(minutes=1)).timestamp()),  # new closed bar
                    ],
                    "indicators": {
                        "quote": [
                            {
                                "open": [6000.0, 6000.5],
                                "high": [6001.0, 6002.0],
                                "low": [5999.0, 6000.0],
                                "close": [6000.5, 6001.5],
                                "volume": [500, 650],
                            }
                        ]
                    },
                }
            ]
        }
    }
    as_of = t0 + timedelta(minutes=5)
    y_res = backfill_yahoo_1m_exp032(
        cfg,
        insert_db=False,
        transport=httpx.MockTransport(lambda req: httpx.Response(200, json=payload)),
        as_of_utc=as_of,
    )
    assert y_res["counts"]["ES=F"] == 2
    assert y_res["new_rows_by_symbol"]["ES=F"] == 1
    es_merged = pq.read_table(y_dir / "ES_F.parquet").to_pandas()
    assert len(es_merged) == 2
    _verify_bar_close_pit(es_merged)
