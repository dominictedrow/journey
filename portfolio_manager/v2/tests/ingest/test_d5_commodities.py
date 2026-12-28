"""Unit tests for Task D5 commodity candle downloader (Dukascopy .bi5 + Yahoo fallback)."""

from __future__ import annotations

import json
import lzma
from datetime import UTC, date, datetime
from pathlib import Path

import httpx
import pandas as pd
import pytest

from contracts.schemas import read_parquet
from contracts.validators import validate_series
from src.ingest.d5_commodities.downloader import (
    CANDLE_STRUCT,
    COMMODITY_SPECS,
    DUKASCOPY_SOURCE_TAG,
    MIN_CLEAN_PRICE,
    TICK_STRUCT,
    YAHOO_SOURCE_TAG,
    bars_to_series_df,
    decode_candles_bi5,
    decode_ticks_bi5,
    download_commodities,
    estimate_full_size,
    load_commodity_universe,
    parse_yahoo_chart_json,
    resample_candles_to_bars,
    resample_ticks_to_bars,
    sanitize_ohlcv_bars,
)


def _make_synthetic_ticks_bi5(records: list[tuple[int, int, int, float, float]]) -> bytes:
    raw = b"".join(TICK_STRUCT.pack(*rec) for rec in records)
    return lzma.compress(raw)


def _make_synthetic_candles_bi5(records: list[tuple[int, int, int, int, int, float]]) -> bytes:
    raw = b"".join(CANDLE_STRUCT.pack(*rec) for rec in records)
    return lzma.compress(raw)


class _StubClient:
    """Minimal RateLimitedClient substitute for deterministic offline tests."""

    def __init__(self, handler) -> None:
        self.handler = handler
        self.calls: list[tuple[str, dict | None]] = []

    def get(self, url: str, params=None, headers=None) -> httpx.Response:
        self.calls.append((url, params))
        return self.handler(url, params)

    def close(self) -> None:
        return None

    def __enter__(self) -> "_StubClient":
        return self

    def __exit__(self, *args) -> None:
        return None


def test_load_commodity_universe() -> None:
    specs = load_commodity_universe()
    asset_ids = [s.asset_id for s in specs]
    assert asset_ids == ["XAUUSD", "XAGUSD", "USOIL", "COPPER", "COFFEE", "SUGAR"]
    assert COMMODITY_SPECS["USOIL"].dukascopy_instrument == "LIGHTCMDUSD"
    assert COMMODITY_SPECS["COPPER"].dukascopy_instrument == "COPPERCMDUSD"
    assert COMMODITY_SPECS["COFFEE"].dukascopy_instrument == "COFFEECMDUSX"
    assert COMMODITY_SPECS["SUGAR"].dukascopy_instrument == "SUGARCMDUSD"
    assert COMMODITY_SPECS["COFFEE"].dukascopy_start == "2017-10-01"
    assert COMMODITY_SPECS["SUGAR"].dukascopy_start == "2017-10-01"
    assert {s.asset_id: s.yahoo_symbol for s in specs} == {
        "XAUUSD": "GC=F",
        "XAGUSD": "SI=F",
        "USOIL": "CL=F",
        "COPPER": "HG=F",
        "COFFEE": "KC=F",
        "SUGAR": "SB=F",
    }


def test_decode_ticks_bi5_and_resample_causality() -> None:
    hour_start = datetime(2026, 12, 21, 14, 0, tzinfo=UTC)
    # 3 ticks across two 30m buckets: 14:00:10, 14:25:00, and 14:40:00
    payload = _make_synthetic_ticks_bi5(
        [
            (10_000, 2650_500, 2650_000, 1.5, 2.0),
            (1_500_000, 2652_500, 2652_000, 2.5, 3.0),
            (2_400_000, 2651_500, 2651_000, 1.0, 4.0),
        ]
    )
    ticks = decode_ticks_bi5(payload, hour_start, point_divider=1000.0)
    assert len(ticks) == 3
    assert ticks["bid"].tolist() == pytest.approx([2650.0, 2652.0, 2651.0])
    assert ticks["ask"].tolist() == pytest.approx([2650.5, 2652.5, 2651.5])

    bars_30m = resample_ticks_to_bars(ticks, "30m", price_side="bid")
    assert len(bars_30m) == 2
    assert bars_30m.iloc[0]["open"] == pytest.approx(2650.0)
    assert bars_30m.iloc[0]["high"] == pytest.approx(2652.0)
    assert bars_30m.iloc[0]["close"] == pytest.approx(2652.0)
    assert bars_30m.iloc[0]["volume"] == pytest.approx(5.0)

    # Cut off at 14:45 UTC -> only the 14:00..14:30 bar is complete; 14:30..15:00 is still open!
    now_utc = pd.Timestamp("2026-12-21T14:45:00Z")
    ser = bars_to_series_df(
        bars_30m,
        "XAUUSD",
        "30m",
        source=DUKASCOPY_SOURCE_TAG,
        now_utc=now_utc,
    )
    validate_series(ser, run_time=now_utc, allow_nan_values=False)
    assert len(ser) == 5
    assert ser["event_time"].unique()[0] == pd.Timestamp("2026-12-21T14:30:00Z")
    assert (ser["known_time"] == ser["event_time"] + pd.Timedelta(seconds=1)).all()
    assert set(ser["field"]) == {"open_30m", "high_30m", "low_30m", "close_30m", "volume_30m"}


def test_decode_candles_bi5_field_order_and_1d_resample() -> None:
    day_start = datetime(2026, 12, 21, 0, 0, tzinfo=UTC)
    # Note Dukascopy 24-byte candle order: (sec_offset, open, close, low, high, volume)
    payload = _make_synthetic_candles_bi5(
        [
            (0, 30_000, 30_200, 29_900, 30_300, 120.0),
            (60, 30_200, 30_500, 30_100, 30_600, 80.0),
        ]
    )
    m1 = decode_candles_bi5(payload, day_start, point_divider=1000.0)
    assert len(m1) == 2
    assert m1.iloc[0]["open"] == pytest.approx(30.0)
    assert m1.iloc[0]["close"] == pytest.approx(30.2)
    assert m1.iloc[0]["low"] == pytest.approx(29.9)
    assert m1.iloc[0]["high"] == pytest.approx(30.3)

    bars_30m = resample_candles_to_bars(m1, "30m")
    assert len(bars_30m) == 1
    assert bars_30m.iloc[0]["open"] == pytest.approx(30.0)
    assert bars_30m.iloc[0]["high"] == pytest.approx(30.6)
    assert bars_30m.iloc[0]["low"] == pytest.approx(29.9)
    assert bars_30m.iloc[0]["close"] == pytest.approx(30.5)
    assert bars_30m.iloc[0]["volume"] == pytest.approx(200.0)

    ser_1d = bars_to_series_df(
        resample_candles_to_bars(m1, "1d"),
        "XAGUSD",
        "1d",
        source=DUKASCOPY_SOURCE_TAG,
        use_utc_day_close=True,
        now_utc=pd.Timestamp("2026-12-22T01:00:00Z"),
    )
    validate_series(ser_1d, allow_nan_values=False)
    assert ser_1d["event_time"].iloc[0] == pd.Timestamp("2026-12-22T00:00:00Z")


def test_yahoo_chart_parse_strips_live_and_sunday_globex() -> None:
    spec = COMMODITY_SPECS["XAUUSD"]
    now_utc = pd.Timestamp("2026-12-27T23:25:00Z")  # Sunday 18:25 EST

    # 30m payload: 2 completed bars, 1 incomplete bar (23:00..23:30), 1 off-grid live print (23:21:39)
    t0 = int(pd.Timestamp("2026-12-27T22:00:00Z").timestamp())
    t1 = int(pd.Timestamp("2026-12-27T22:30:00Z").timestamp())
    t2 = int(pd.Timestamp("2026-12-27T23:00:00Z").timestamp())
    t_live = int(pd.Timestamp("2026-12-27T23:21:39Z").timestamp())
    payload_30m = {
        "chart": {
            "result": [
                {
                    "timestamp": [t0, t1, t2, t_live],
                    "indicators": {
                        "quote": [
                            {
                                "open": [2630.0, 2631.0, 2632.0, 2633.0],
                                "high": [2632.0, 2633.0, 2634.0, 2634.0],
                                "low": [2629.0, 2630.0, 2631.0, 2632.0],
                                "close": [2631.0, 2632.0, 2633.0, 2633.5],
                                "volume": [100.0, 120.0, 50.0, 0.0],
                            }
                        ]
                    },
                }
            ]
        }
    }
    bars_30m = parse_yahoo_chart_json(payload_30m, spec, "30m", now_utc=now_utc)
    assert len(bars_30m) == 2
    ser_30m = bars_to_series_df(bars_30m, spec.asset_id, "30m", source=YAHOO_SOURCE_TAG, spec=spec, now_utc=now_utc)
    validate_series(ser_30m, run_time=now_utc, allow_nan_values=False)
    assert ser_30m["event_time"].max() == pd.Timestamp("2026-12-27T23:00:00Z")

    # 1d payload: completed Thursday 2026-12-24, holiday null row, and live Sunday Globex bar (23:21:39Z)
    d_thu = int(pd.Timestamp("2026-12-24T05:00:00Z").timestamp())
    d_hol = int(pd.Timestamp("2026-12-25T05:00:00Z").timestamp())
    payload_1d = {
        "chart": {
            "result": [
                {
                    "timestamp": [d_thu, d_hol, t_live],
                    "indicators": {
                        "quote": [
                            {
                                "open": [2620.0, None, 2630.0],
                                "high": [2635.0, None, 2635.0],
                                "low": [2615.0, None, 2629.0],
                                "close": [2630.0, None, 2633.5],
                                "volume": [1500.0, None, 100.0],
                            }
                        ]
                    },
                }
            ]
        }
    }
    bars_1d = parse_yahoo_chart_json(payload_1d, spec, "1d", now_utc=now_utc)
    assert len(bars_1d) == 1
    ser_1d = bars_to_series_df(bars_1d, spec.asset_id, "1d", source=YAHOO_SOURCE_TAG, spec=spec, now_utc=now_utc)
    validate_series(ser_1d, run_time=now_utc, allow_nan_values=False)
    assert ser_1d["event_time"].iloc[0] == pd.Timestamp("2026-12-24T22:00:00Z")


def test_dukascopy_fallback_and_resume_idempotency(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    clean_dir = tmp_path / "clean"
    specs = [COMMODITY_SPECS["XAUUSD"], COMMODITY_SPECS["COFFEE"]]
    now_utc = pd.Timestamp("2026-12-24T23:00:00Z")

    def _duka_blocked(url: str, params=None) -> httpx.Response:
        return httpx.Response(
            429,
            json={"error": "Too Many Requests (Bot blocked)."},
            request=httpx.Request("GET", url),
        )

    def _yahoo_ok(url: str, params=None) -> httpx.Response:
        ts_1d = int(pd.Timestamp("2026-12-23T05:00:00Z").timestamp())
        ts_30m = int(pd.Timestamp("2026-12-23T15:00:00Z").timestamp())
        ts = ts_1d if (params or {}).get("interval") == "1d" else ts_30m
        body = {
            "chart": {
                "result": [
                    {
                        "timestamp": [ts],
                        "indicators": {
                            "quote": [
                                {
                                    "open": [100.0],
                                    "high": [102.0],
                                    "low": [99.0],
                                    "close": [101.0],
                                    "volume": [500.0],
                                }
                            ]
                        },
                    }
                ]
            }
        }
        return httpx.Response(200, content=json.dumps(body).encode("utf-8"), request=httpx.Request("GET", url))

    d_stub = _StubClient(_duka_blocked)
    y_stub = _StubClient(_yahoo_ok)
    summary1 = download_commodities(
        specs=specs,
        timeframes=("1d", "30m"),
        start_date=date(2026, 12, 22),
        end_date=date(2026, 12, 24),
        source_mode="auto",
        raw_dir=raw_dir,
        clean_dir=clean_dir,
        dukascopy_client_factory=lambda: d_stub,
        yahoo_client_factory=lambda: y_stub,
        now_utc=now_utc,
    )
    assert summary1.dukascopy_blocked is True
    assert len(d_stub.calls) == 1  # Short-circuited after first 429 block
    assert len(y_stub.calls) == 4  # 2 symbols x 2 timeframes
    assert summary1.sources_used == {YAHOO_SOURCE_TAG: ["XAUUSD", "COFFEE"]}

    for aid in ("XAUUSD", "COFFEE"):
        for tf in ("1d", "30m"):
            p = clean_dir / f"{aid}_{tf}.parquet"
            assert p.is_file()
            df = read_parquet(p, table_name="series")
            validate_series(df, run_time=now_utc, allow_nan_values=False)
            assert (df["source"] == YAHOO_SOURCE_TAG).all()

    # Second run must resume cleanly with zero Yahoo HTTP calls
    y_stub2 = _StubClient(_yahoo_ok)
    d_stub2 = _StubClient(_duka_blocked)
    summary2 = download_commodities(
        specs=specs,
        timeframes=("1d", "30m"),
        start_date=date(2026, 12, 22),
        end_date=date(2026, 12, 24),
        source_mode="yahoo",
        raw_dir=raw_dir,
        clean_dir=clean_dir,
        dukascopy_client_factory=lambda: d_stub2,
        yahoo_client_factory=lambda: y_stub2,
        now_utc=now_utc,
    )
    assert len(y_stub2.calls) == 0
    assert summary2.skipped_resumed == 4


def test_dukascopy_end_to_end_mock_and_size_estimate(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    clean_dir = tmp_path / "clean"
    specs = [COMMODITY_SPECS["XAUUSD"]]
    now_utc = pd.Timestamp("2026-12-23T00:00:00Z")

    day_bi5 = _make_synthetic_candles_bi5(
        [
            (354 * 86400, 2600_000, 2610_000, 2595_000, 2615_000, 1234.0),  # 2026-12-21
        ]
    )
    min1_bi5 = _make_synthetic_candles_bi5(
        [
            (0, 2600_000, 2602_000, 2599_000, 2603_000, 50.0),
            (60, 2602_000, 2605_000, 2601_000, 2606_000, 60.0),
        ]
    )

    def _duka_ok(url: str, params=None) -> httpx.Response:
        if url.endswith("BID_candles_day_1.bi5"):
            return httpx.Response(200, content=day_bi5, request=httpx.Request("GET", url))
        if url.endswith("2026/11/21/BID_candles_min_1.bi5"):
            return httpx.Response(200, content=min1_bi5, request=httpx.Request("GET", url))
        return httpx.Response(404, request=httpx.Request("GET", url))

    summary = download_commodities(
        specs=specs,
        timeframes=("1d", "30m"),
        start_date=date(2026, 12, 21),
        end_date=date(2026, 12, 21),
        source_mode="dukascopy",
        raw_dir=raw_dir,
        clean_dir=clean_dir,
        dukascopy_client_factory=lambda: _StubClient(_duka_ok),
        now_utc=now_utc,
    )
    assert summary.dukascopy_blocked is False
    assert summary.sources_used == {DUKASCOPY_SOURCE_TAG: ["XAUUSD"]}
    assert (raw_dir / "dukascopy" / "XAUUSD" / "2026" / "BID_candles_day_1.bi5").read_bytes() == day_bi5
    assert (raw_dir / "dukascopy" / "XAUUSD" / "2026" / "11" / "21" / "BID_candles_min_1.bi5").read_bytes() == min1_bi5

    df_30m = read_parquet(clean_dir / "XAUUSD_30m.parquet", table_name="series")
    validate_series(df_30m, run_time=now_utc, allow_nan_values=False)
    assert (df_30m["source"] == DUKASCOPY_SOURCE_TAG).all()

    est = estimate_full_size(
        sample_symbols=1,
        sample_days=1,
        sample_raw_bytes=summary.raw_bytes,
        sample_clean_bytes=summary.clean_bytes,
        target_symbols=6,
        target_years=11.0,
        data_dir=tmp_path,
    )
    assert est.projected_total_gb < 1.0


def test_sanitize_ohlcv_envelope_and_negative_wti_floor() -> None:
    """Verify OHLC envelope repair and positive price floor on negative WTI settlements."""
    raw_bars = pd.DataFrame(
        {
            "open_time": [
                pd.Timestamp("2020-04-20T04:00:00Z"),
                pd.Timestamp("2020-04-21T04:00:00Z"),
                pd.Timestamp("2025-03-06T05:00:00Z"),
                pd.Timestamp("2025-03-07T05:00:00Z"),
            ],
            # Row 0-1: April 2020 negative WTI; Row 2: COFFEE low > close; Row 3: high < close
            "open": [17.73, -14.00, 413.45, 390.00],
            "high": [17.85, 13.86, 413.45, 395.00],
            "low": [-40.32, -16.74, 409.50, 389.00],
            "close": [-37.630001, 10.01, 393.00, 405.00],
            "volume": [1000.0, 2000.0, 500.0, 600.0],
        }
    )
    clean = sanitize_ohlcv_bars(raw_bars)
    # Raw input DataFrame must remain untouched
    assert raw_bars.loc[0, "close"] < 0
    assert raw_bars.loc[2, "low"] > raw_bars.loc[2, "close"]

    # Clean prices strictly positive (>= MIN_CLEAN_PRICE)
    for col in ("open", "high", "low", "close"):
        assert (clean[col] >= MIN_CLEAN_PRICE).all()
    assert clean.loc[0, "low"] == pytest.approx(MIN_CLEAN_PRICE)
    assert clean.loc[0, "close"] == pytest.approx(MIN_CLEAN_PRICE)
    assert clean.loc[1, "open"] == pytest.approx(MIN_CLEAN_PRICE)
    assert clean.loc[1, "low"] == pytest.approx(MIN_CLEAN_PRICE)
    assert clean.loc[1, "close"] == pytest.approx(10.01)

    # OHLC envelope invariants hold across every bar
    assert (clean["high"] >= clean[["open", "close"]].max(axis=1)).all()
    assert (clean["low"] <= clean[["open", "close"]].min(axis=1)).all()
    assert (clean["high"] >= clean["low"]).all()
    assert clean.loc[2, "low"] == pytest.approx(393.00)
    assert clean.loc[3, "high"] == pytest.approx(405.00)

    ser = bars_to_series_df(
        raw_bars,
        "USOIL",
        "1d",
        source=YAHOO_SOURCE_TAG,
        spec=COMMODITY_SPECS["USOIL"],
        now_utc=pd.Timestamp("2026-12-28T00:00:00Z"),
    )
    validate_series(ser, allow_nan_values=False)
    price_rows = ser[ser["field"].isin(["open_1d", "high_1d", "low_1d", "close_1d"])]
    assert (price_rows["value"] > 0.0).all()


def test_real_clean_parquet_validation() -> None:
    from src.paths import DATA_CLEAN_DIR

    clean_dir = DATA_CLEAN_DIR / "d5_commodities"
    parquets = list(clean_dir.glob("*.parquet"))
    if not parquets:
        pytest.skip("No downloaded d5_commodities Parquet files on disk.")
    df = read_parquet(clean_dir, table_name="series")
    validate_series(df, allow_nan_values=False)
    assert set(df["asset_id"].unique()) == {"XAUUSD", "XAGUSD", "USOIL", "COPPER", "COFFEE", "SUGAR"}
    assert (df["known_time"] >= df["event_time"]).all()

    # Zero non-positive commodity prices across all timeframes
    price_fields = {"open_1d", "high_1d", "low_1d", "close_1d", "open_30m", "high_30m", "low_30m", "close_30m"}
    prices = df[df["field"].isin(price_fields)]
    assert (prices["value"] > 0.0).all(), "Found non-positive commodity price in clean Parquet"

    # Zero OHLC envelope anomalies across all timeframes
    for tf in ("1d", "30m"):
        sub = df[df["field"].isin([f"open_{tf}", f"high_{tf}", f"low_{tf}", f"close_{tf}"])]
        if sub.empty:
            continue
        piv = sub.pivot(index=["asset_id", "event_time"], columns="field", values="value").dropna()
        assert (piv[f"high_{tf}"] >= piv[[f"open_{tf}", f"close_{tf}"]].max(axis=1)).all()
        assert (piv[f"low_{tf}"] <= piv[[f"open_{tf}", f"close_{tf}"]].min(axis=1)).all()
        assert (piv[f"high_{tf}"] >= piv[f"low_{tf}"]).all()

