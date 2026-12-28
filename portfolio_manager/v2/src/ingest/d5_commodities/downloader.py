"""Commodity 30m and 1d candle downloader for Gold, Silver, Oil, Copper, Coffee, Sugar (Task D5).

Primary source:
  Dukascopy Bank SA historical feed (`https://datafeed.dukascopy.com/datafeed/...`),
  LZMA-decompressed big-endian binary `.bi5` ticks (`>IIIff`, 20 bytes) and candles
  (`>IIIIIf`, 24 bytes), resampled to UTC `30m` and `1d` OHLCV bars.
  Note: As of late 2026, `datafeed.dukascopy.com` and `freeserv.dukascopy.com` actively
  throttle/block unauthenticated HTTP bulk downloads (HTTP 429/503 + SSL tarpit) and
  direct users to Dukascopy's AWS S3 Requester Pays bucket (`cfg-public-proper-wallaby`).

Fallback source (only when Dukascopy blocks or lacks history):
  Yahoo Finance continuous futures (`GC=F`, `SI=F`, `CL=F`, `HG=F`, `KC=F`, `SB=F`) via
  `https://query1.finance.yahoo.com/v8/finance/chart/{symbol}`, clearly tagged with
  `source="yahoo_finance_futures"`. Provides full 2016–now `1d` history and ~60-day `30m`
  intraday history.

Design invariants:
- Raw `.bi5` and `.json` files saved untouched under `data/raw/d5_commodities/`.
- Clean Parquet files written strictly to `contracts.schemas.SERIES_SCHEMA` under
  `data/clean/d5_commodities/`, with `event_time = bar_close_utc` and
  `known_time = bar_close_utc + 1s >= event_time`.
- Resumable via `src.ingest.common.ResumeState` and disk-guarded via `check_disk_budget`.
"""

from __future__ import annotations

import argparse
import json
import lzma
import struct
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

import httpx
import numpy as np
import pandas as pd
import yaml

from contracts.schemas import SERIES_COLUMNS, coerce_utc_timestamps, read_parquet, write_parquet
from contracts.validators import validate_series
from src.ingest.common import (
    RateLimitedClient,
    ResumeState,
    check_disk_budget,
    log_waiting_for_dom,
)
from src.paths import CONFIGS_DIR, DATA_CLEAN_DIR, DATA_RAW_DIR

SOURCE_NAME = "d5_commodities"
DUKASCOPY_SOURCE_TAG = "dukascopy_bi5"
YAHOO_SOURCE_TAG = "yahoo_finance_futures"

DUKASCOPY_DATAFEED_BASE = "https://datafeed.dukascopy.com/datafeed"
YAHOO_CHART_BASE = "https://query1.finance.yahoo.com/v8/finance/chart"

DEFAULT_START_DATE = "2016-01-01"
DEFAULT_COFFEE_SUGAR_START = "2017-10-01"
DEFAULT_DUKASCOPY_RPS = 1.0
DEFAULT_YAHOO_RPS = 1.5
MIN_CLEAN_PRICE = 0.01

NY_TZ = ZoneInfo("America/New_York")

TICK_STRUCT = struct.Struct(">IIIff")  # 20 bytes: ms_offset, ask_int, bid_int, ask_vol, bid_vol
CANDLE_STRUCT = struct.Struct(">IIIIIf")  # 24 bytes: sec_offset, open, close, low, high, volume

TIMEFRAME_ALIASES: dict[str, str] = {
    "30m": "30m",
    "30min": "30m",
    "1d": "1d",
    "1day": "1d",
}

FIELD_MAPS: dict[str, tuple[tuple[str, str], ...]] = {
    "30m": (
        ("open", "open_30m"),
        ("high", "high_30m"),
        ("low", "low_30m"),
        ("close", "close_30m"),
        ("volume", "volume_30m"),
    ),
    "1d": (
        ("open", "open_1d"),
        ("high", "high_1d"),
        ("low", "low_1d"),
        ("close", "close_1d"),
        ("volume", "volume_1d"),
    ),
}


@dataclass(frozen=True)
class CommoditySpec:
    """Mapping from frozen assets.yaml asset_id to Dukascopy and Yahoo Finance symbols."""

    asset_id: str
    name: str
    dukascopy_instrument: str
    point_divider: float
    dukascopy_start: str
    yahoo_symbol: str
    daily_close_hour_ny: int
    daily_close_minute_ny: int
    unit_note: str


COMMODITY_SPECS: dict[str, CommoditySpec] = {
    "XAUUSD": CommoditySpec(
        asset_id="XAUUSD",
        name="gold",
        dukascopy_instrument="XAUUSD",
        point_divider=1000.0,
        dukascopy_start="2016-01-01",
        yahoo_symbol="GC=F",
        daily_close_hour_ny=17,
        daily_close_minute_ny=0,
        unit_note="USD per troy oz",
    ),
    "XAGUSD": CommoditySpec(
        asset_id="XAGUSD",
        name="silver",
        dukascopy_instrument="XAGUSD",
        point_divider=1000.0,
        dukascopy_start="2016-01-01",
        yahoo_symbol="SI=F",
        daily_close_hour_ny=17,
        daily_close_minute_ny=0,
        unit_note="USD per troy oz",
    ),
    "USOIL": CommoditySpec(
        asset_id="USOIL",
        name="oil",
        dukascopy_instrument="LIGHTCMDUSD",
        point_divider=1000.0,
        dukascopy_start="2016-01-01",
        yahoo_symbol="CL=F",
        daily_close_hour_ny=17,
        daily_close_minute_ny=0,
        unit_note="USD per barrel (WTI Light Sweet)",
    ),
    "COPPER": CommoditySpec(
        asset_id="COPPER",
        name="copper",
        dukascopy_instrument="COPPERCMDUSD",
        point_divider=1000.0,
        dukascopy_start="2016-01-01",
        yahoo_symbol="HG=F",
        daily_close_hour_ny=17,
        daily_close_minute_ny=0,
        unit_note="USD per lb (COMEX High-Grade Copper)",
    ),
    "COFFEE": CommoditySpec(
        asset_id="COFFEE",
        name="coffee",
        dukascopy_instrument="COFFEECMDUSX",
        point_divider=1000.0,
        dukascopy_start="2017-10-01",
        yahoo_symbol="KC=F",
        daily_close_hour_ny=13,
        daily_close_minute_ny=30,
        unit_note="USX (US cents per lb, ICE Coffee C)",
    ),
    "SUGAR": CommoditySpec(
        asset_id="SUGAR",
        name="sugar",
        dukascopy_instrument="SUGARCMDUSD",
        point_divider=1000.0,
        dukascopy_start="2017-10-01",
        yahoo_symbol="SB=F",
        daily_close_hour_ny=13,
        daily_close_minute_ny=0,
        unit_note="USX/USD per lb (ICE Sugar #11)",
    ),
}


@dataclass(frozen=True)
class SizeEstimate:
    """Projected full-history disk footprint extrapolated from a downloaded sample."""

    sample_symbols: int
    sample_days: int
    sample_raw_bytes: int
    sample_clean_bytes: int
    target_symbols: int
    target_years: float
    projected_raw_gb: float
    projected_clean_gb: float
    projected_total_gb: float
    within_budget: bool
    free_disk_gb: float
    budget_message: str


@dataclass
class DownloadSummary:
    """Summary statistics from a commodity download run."""

    timeframe_counts: dict[str, int] = field(default_factory=dict)
    symbol_row_counts: dict[str, int] = field(default_factory=dict)
    sources_used: dict[str, list[str]] = field(default_factory=dict)
    raw_bytes: int = 0
    clean_bytes: int = 0
    min_event_time: pd.Timestamp | None = None
    max_event_time: pd.Timestamp | None = None
    skipped_resumed: int = 0
    dukascopy_blocked: bool = False
    dukascopy_block_reason: str | None = None
    empty_items: list[str] = field(default_factory=list)


def canonical_timeframe(tf: str) -> str:
    """Normalize timeframe string to '30m' or '1d'."""
    key = tf.strip().lower()
    if key not in TIMEFRAME_ALIASES:
        raise ValueError(f"Unsupported timeframe '{tf}'; expected one of 30m, 1d")
    return TIMEFRAME_ALIASES[key]


def load_commodity_universe(assets_yaml: Path | None = None) -> list[CommoditySpec]:
    """Load and resolve the 6 frozen commodities from configs/assets.yaml."""
    cfg_path = assets_yaml or (CONFIGS_DIR / "assets.yaml")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    raw_map = cfg.get("commodities", {})
    if not isinstance(raw_map, dict) or not raw_map:
        raise ValueError(f"No 'commodities' mapping found in {cfg_path}")
    specs: list[CommoditySpec] = []
    for _, asset_id in raw_map.items():
        aid = str(asset_id).strip().upper()
        if aid not in COMMODITY_SPECS:
            raise ValueError(f"Unknown commodity asset_id '{aid}' in {cfg_path}")
        specs.append(COMMODITY_SPECS[aid])
    return specs


def _empty_series_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "asset_id": pd.Series(dtype="object"),
            "event_time": pd.Series(dtype="datetime64[ns, UTC]"),
            "known_time": pd.Series(dtype="datetime64[ns, UTC]"),
            "field": pd.Series(dtype="object"),
            "value": pd.Series(dtype="float64"),
            "source": pd.Series(dtype="object"),
        }
    )


def dukascopy_tick_url(instrument: str, hour_start_utc: datetime) -> str:
    """Build Dukascopy hourly tick .bi5 URL (note: month is 0-indexed)."""
    dt = hour_start_utc.astimezone(UTC)
    return (
        f"{DUKASCOPY_DATAFEED_BASE}/{instrument}/"
        f"{dt.year:04d}/{dt.month - 1:02d}/{dt.day:02d}/{dt.hour:02d}h_ticks.bi5"
    )


def dukascopy_candle_url(instrument: str, kind: Literal["min_1", "hour_1", "day_1"], period_utc: date) -> str:
    """Build Dukascopy BID candle .bi5 URL (note: month is 0-indexed)."""
    if kind == "min_1":
        return (
            f"{DUKASCOPY_DATAFEED_BASE}/{instrument}/"
            f"{period_utc.year:04d}/{period_utc.month - 1:02d}/{period_utc.day:02d}/BID_candles_min_1.bi5"
        )
    if kind == "hour_1":
        return (
            f"{DUKASCOPY_DATAFEED_BASE}/{instrument}/"
            f"{period_utc.year:04d}/{period_utc.month - 1:02d}/BID_candles_hour_1.bi5"
        )
    if kind == "day_1":
        return f"{DUKASCOPY_DATAFEED_BASE}/{instrument}/{period_utc.year:04d}/BID_candles_day_1.bi5"
    raise ValueError(f"Unsupported Dukascopy candle kind '{kind}'")


def decode_ticks_bi5(
    raw_bytes: bytes,
    hour_start_utc: datetime,
    *,
    point_divider: float,
) -> pd.DataFrame:
    """Decompress and unpack a Dukascopy hourly tick .bi5 payload (20 bytes/record, >IIIff)."""
    cols = ["timestamp", "ask", "bid", "ask_volume", "bid_volume"]
    if not raw_bytes:
        return pd.DataFrame(columns=cols)
    decompressed = lzma.decompress(raw_bytes)
    if not decompressed:
        return pd.DataFrame(columns=cols)
    if len(decompressed) % TICK_STRUCT.size != 0:
        raise ValueError(
            f"Corrupt tick .bi5 payload: decompressed length {len(decompressed)} is not a multiple of {TICK_STRUCT.size}"
        )

    n_rows = len(decompressed) // TICK_STRUCT.size
    ms_offsets = np.empty(n_rows, dtype=np.int64)
    asks = np.empty(n_rows, dtype=np.float64)
    bids = np.empty(n_rows, dtype=np.float64)
    ask_vols = np.empty(n_rows, dtype=np.float64)
    bid_vols = np.empty(n_rows, dtype=np.float64)

    inv_div = 1.0 / float(point_divider)
    for idx, (ms_off, ask_raw, bid_raw, a_vol, b_vol) in enumerate(TICK_STRUCT.iter_unpack(decompressed)):
        ms_offsets[idx] = ms_off
        asks[idx] = ask_raw * inv_div
        bids[idx] = bid_raw * inv_div
        ask_vols[idx] = float(a_vol)
        bid_vols[idx] = float(b_vol)

    base_ts = pd.Timestamp(hour_start_utc)
    if base_ts.tzinfo is None:
        base_ts = base_ts.tz_localize("UTC")
    else:
        base_ts = base_ts.tz_convert("UTC")
    timestamps = base_ts + pd.to_timedelta(ms_offsets, unit="ms")
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "ask": asks,
            "bid": bids,
            "ask_volume": ask_vols,
            "bid_volume": bid_vols,
        }
    )


def decode_candles_bi5(
    raw_bytes: bytes,
    period_start_utc: datetime,
    *,
    point_divider: float,
) -> pd.DataFrame:
    """Decompress and unpack a Dukascopy candle .bi5 payload (24 bytes/record, >IIIIIf)."""
    cols = ["open_time", "open", "high", "low", "close", "volume"]
    if not raw_bytes:
        return pd.DataFrame(columns=cols)
    decompressed = lzma.decompress(raw_bytes)
    if not decompressed:
        return pd.DataFrame(columns=cols)
    if len(decompressed) % CANDLE_STRUCT.size != 0:
        raise ValueError(
            f"Corrupt candle .bi5 payload: decompressed length {len(decompressed)} "
            f"is not a multiple of {CANDLE_STRUCT.size}"
        )

    n_rows = len(decompressed) // CANDLE_STRUCT.size
    sec_offsets = np.empty(n_rows, dtype=np.int64)
    opens = np.empty(n_rows, dtype=np.float64)
    closes = np.empty(n_rows, dtype=np.float64)
    lows = np.empty(n_rows, dtype=np.float64)
    highs = np.empty(n_rows, dtype=np.float64)
    vols = np.empty(n_rows, dtype=np.float64)

    inv_div = 1.0 / float(point_divider)
    for idx, (sec_off, o_raw, c_raw, l_raw, h_raw, vol) in enumerate(CANDLE_STRUCT.iter_unpack(decompressed)):
        sec_offsets[idx] = sec_off
        opens[idx] = o_raw * inv_div
        closes[idx] = c_raw * inv_div
        lows[idx] = l_raw * inv_div
        highs[idx] = h_raw * inv_div
        vols[idx] = float(vol)

    base_ts = pd.Timestamp(period_start_utc)
    if base_ts.tzinfo is None:
        base_ts = base_ts.tz_localize("UTC")
    else:
        base_ts = base_ts.tz_convert("UTC")
    open_times = base_ts + pd.to_timedelta(sec_offsets, unit="s")
    return pd.DataFrame(
        {
            "open_time": open_times,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": vols,
        }
    )


def resample_ticks_to_bars(
    ticks_df: pd.DataFrame,
    timeframe: str,
    *,
    price_side: Literal["bid", "ask", "mid"] = "bid",
) -> pd.DataFrame:
    """Resample UTC ticks into OHLCV bars (`open_time`, `open`, `high`, `low`, `close`, `volume`)."""
    cols = ["open_time", "open", "high", "low", "close", "volume"]
    if ticks_df.empty:
        return pd.DataFrame(columns=cols)

    tf = canonical_timeframe(timeframe)
    freq = "30min" if tf == "30m" else "1D"

    work = ticks_df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True)
    work = work.sort_values("timestamp")
    if price_side == "bid":
        work["price"] = work["bid"].astype(float)
        work["vol"] = work["bid_volume"].astype(float)
    elif price_side == "ask":
        work["price"] = work["ask"].astype(float)
        work["vol"] = work["ask_volume"].astype(float)
    else:
        work["price"] = 0.5 * (work["bid"].astype(float) + work["ask"].astype(float))
        work["vol"] = work["bid_volume"].astype(float) + work["ask_volume"].astype(float)

    work["open_time"] = work["timestamp"].dt.floor(freq)
    grouped = work.groupby("open_time", sort=True, as_index=False).agg(
        open=("price", "first"),
        high=("price", "max"),
        low=("price", "min"),
        close=("price", "last"),
        volume=("vol", "sum"),
    )
    return grouped.loc[:, cols]


def resample_candles_to_bars(candles_df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Resample sub-timeframe UTC candles (e.g. 1-minute) to 30m or 1d OHLCV bars."""
    cols = ["open_time", "open", "high", "low", "close", "volume"]
    if candles_df.empty:
        return pd.DataFrame(columns=cols)

    tf = canonical_timeframe(timeframe)
    freq = "30min" if tf == "30m" else "1D"

    work = candles_df.copy()
    work["open_time"] = pd.to_datetime(work["open_time"], utc=True)
    work = work.sort_values("open_time")
    work["bucket"] = work["open_time"].dt.floor(freq)
    grouped = work.groupby("bucket", sort=True, as_index=False).agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
    )
    grouped = grouped.rename(columns={"bucket": "open_time"})
    return grouped.loc[:, cols]


def _default_bar_close_utc(
    open_times: pd.Series,
    timeframe: str,
    spec: CommoditySpec | None = None,
) -> pd.Series:
    """Compute conservative UTC bar_close timestamps from bar open_times."""
    tf = canonical_timeframe(timeframe)
    if tf == "30m":
        return open_times + pd.Timedelta(minutes=30)
    if spec is None:
        return open_times + pd.Timedelta(days=1)

    # For daily commodity bars, map NY trading date -> exchange close hour in America/New_York -> UTC.
    closes: list[pd.Timestamp] = []
    for ts in open_times:
        ny_dt = ts.tz_convert(NY_TZ)
        trade_day = ny_dt.date()
        # Globex opens at 17:00/18:00 ET for the NEXT session; advance off-hours/weekend prints.
        if ny_dt.hour > spec.daily_close_hour_ny or (
            ny_dt.hour == spec.daily_close_hour_ny and ny_dt.minute > spec.daily_close_minute_ny
        ):
            trade_day = trade_day + timedelta(days=1)
        while trade_day.weekday() >= 5:
            trade_day = trade_day + timedelta(days=1)
        close_ny = datetime(
            trade_day.year,
            trade_day.month,
            trade_day.day,
            spec.daily_close_hour_ny,
            spec.daily_close_minute_ny,
            tzinfo=NY_TZ,
        )
        closes.append(pd.Timestamp(close_ny).tz_convert("UTC"))
    return pd.Series(pd.DatetimeIndex(closes, tz="UTC"), index=open_times.index)


def sanitize_ohlcv_bars(
    bars_df: pd.DataFrame,
    *,
    min_price: float = MIN_CLEAN_PRICE,
) -> pd.DataFrame:
    """Enforce positive clean prices and OHLC envelope integrity without mutating raw inputs.

    1. Floors any non-positive OHLC price (<= 0, e.g., April 2020 negative WTI settlements)
       to `min_price` (default `0.01`) so downstream log returns and barrier labels stay finite.
    2. Enforces `high = max(high, open, close)` and `low = min(low, open, close)` so Yahoo
       continuous-futures daily print anomalies never violate bar OHLC bounds.
    3. Clamps any negative volume to `0.0`.
    """
    if bars_df.empty:
        return bars_df.copy()

    out = bars_df.copy()
    for col in ("open", "high", "low", "close"):
        if col in out.columns:
            vals = pd.to_numeric(out[col], errors="coerce").to_numpy(dtype=np.float64)
            non_pos = np.isfinite(vals) & (vals <= 0.0)
            if non_pos.any():
                vals = np.where(non_pos, float(min_price), vals)
            out[col] = vals

    if {"open", "high", "low", "close"}.issubset(out.columns):
        o = out["open"].to_numpy(dtype=np.float64)
        h = out["high"].to_numpy(dtype=np.float64)
        low_arr = out["low"].to_numpy(dtype=np.float64)
        c = out["close"].to_numpy(dtype=np.float64)
        finite_oc = np.isfinite(o) & np.isfinite(c)
        oc_max = np.where(finite_oc, np.maximum(o, c), np.nan)
        oc_min = np.where(finite_oc, np.minimum(o, c), np.nan)
        out["high"] = np.where(np.isfinite(h) & np.isfinite(oc_max), np.maximum(h, oc_max), h)
        out["low"] = np.where(np.isfinite(low_arr) & np.isfinite(oc_min), np.minimum(low_arr, oc_min), low_arr)

    if "volume" in out.columns:
        vol = pd.to_numeric(out["volume"], errors="coerce").to_numpy(dtype=np.float64)
        neg_vol = np.isfinite(vol) & (vol < 0.0)
        if neg_vol.any():
            vol = np.where(neg_vol, 0.0, vol)
        out["volume"] = vol

    return out


def bars_to_series_df(
    bars_df: pd.DataFrame,
    asset_id: str,
    timeframe: str,
    *,
    source: str,
    spec: CommoditySpec | None = None,
    use_utc_day_close: bool = False,
    now_utc: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Convert OHLCV bars (`open_time` or `event_time`) into a validated SERIES_SCHEMA DataFrame.

    Sets `event_time = bar_close_utc` and `known_time = event_time + 1s`.
    Drops incomplete bars with `event_time > now_utc`.
    """
    if bars_df.empty:
        return _empty_series_df()

    tf = canonical_timeframe(timeframe)
    field_map = FIELD_MAPS[tf]
    df = sanitize_ohlcv_bars(bars_df)

    if "event_time" in df.columns:
        df["event_time"] = pd.to_datetime(df["event_time"], utc=True)
    else:
        open_times = pd.to_datetime(df["open_time"], utc=True)
        close_spec = None if use_utc_day_close else spec
        df["event_time"] = _default_bar_close_utc(open_times, tf, close_spec)

    cutoff = now_utc if now_utc is not None else pd.Timestamp.now(tz="UTC")
    df = df.loc[df["event_time"] <= cutoff].copy()
    if df.empty:
        return _empty_series_df()

    df = df.drop_duplicates(subset=["event_time"], keep="last").sort_values("event_time")
    event_times = df["event_time"].to_numpy()
    known_times = (df["event_time"] + pd.Timedelta(seconds=1)).to_numpy()

    chunks: list[pd.DataFrame] = []
    aid = asset_id.strip().upper()
    for raw_col, field_name in field_map:
        vals = pd.to_numeric(df[raw_col], errors="coerce").to_numpy(dtype=np.float64)
        valid = np.isfinite(vals)
        if not valid.any():
            continue
        chunks.append(
            pd.DataFrame(
                {
                    "asset_id": aid,
                    "event_time": event_times[valid],
                    "known_time": known_times[valid],
                    "field": field_name,
                    "value": vals[valid],
                    "source": source,
                }
            )
        )

    if not chunks:
        return _empty_series_df()
    out = pd.concat(chunks, ignore_index=True)
    out = coerce_utc_timestamps(out, ("event_time", "known_time"))
    out = out.loc[:, list(SERIES_COLUMNS)].sort_values(["event_time", "field"]).reset_index(drop=True)
    validate_series(out, allow_nan_values=False)
    return out


def parse_yahoo_chart_json(
    payload: dict[str, Any],
    spec: CommoditySpec,
    timeframe: str,
    *,
    now_utc: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Parse raw Yahoo Finance v8 chart JSON into OHLCV bars (`open_time`, OHLCV)."""
    cols = ["open_time", "open", "high", "low", "close", "volume"]
    chart = payload.get("chart") or {}
    results = chart.get("result") or []
    if not results:
        return pd.DataFrame(columns=cols)
    res = results[0]
    timestamps = res.get("timestamp") or []
    indicators = (res.get("indicators") or {}).get("quote") or []
    if not timestamps or not indicators:
        return pd.DataFrame(columns=cols)
    quote = indicators[0]

    idx = pd.to_datetime(timestamps, unit="s", utc=True)
    df = pd.DataFrame(
        {
            "open_time": idx,
            "open": quote.get("open", [None] * len(idx)),
            "high": quote.get("high", [None] * len(idx)),
            "low": quote.get("low", [None] * len(idx)),
            "close": quote.get("close", [None] * len(idx)),
            "volume": quote.get("volume", [None] * len(idx)),
        }
    )
    for c in ("open", "high", "low", "close"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0)
    df = df.dropna(subset=["open", "high", "low", "close"]).copy()
    if df.empty:
        return pd.DataFrame(columns=cols)

    tf = canonical_timeframe(timeframe)
    if tf == "30m":
        # Strip Yahoo's trailing off-grid live/settlement print (minute % 30 != 0 or second != 0).
        on_grid = (df["open_time"].dt.minute % 30 == 0) & (df["open_time"].dt.second == 0)
        df = df.loc[on_grid].copy()
        if now_utc is not None:
            df = df.loc[(df["open_time"] + pd.Timedelta(minutes=30)) <= now_utc].copy()
    else:
        if now_utc is not None:
            closes = _default_bar_close_utc(df["open_time"], "1d", spec)
            df = df.loc[closes <= now_utc].copy()

    return df.drop_duplicates(subset=["open_time"], keep="last").sort_values("open_time").loc[:, cols].reset_index(drop=True)


def _merge_and_write_clean_parquet(clean_path: Path, new_df: pd.DataFrame) -> tuple[int, pd.Timestamp | None, pd.Timestamp | None]:
    """Merge new SERIES_SCHEMA rows with existing Parquet cleanly and validate."""
    frames: list[pd.DataFrame] = []
    if clean_path.is_file():
        existing = read_parquet(clean_path, table_name="series")
        if not existing.empty:
            frames.append(existing)
    if not new_df.empty:
        frames.append(new_df)
    if not frames:
        return 0, None, None

    merged = pd.concat(frames, ignore_index=True)
    merged = coerce_utc_timestamps(merged, ("event_time", "known_time"))
    merged = (
        merged.drop_duplicates(subset=["asset_id", "event_time", "field"], keep="last")
        .sort_values(["event_time", "field"])
        .reset_index(drop=True)
    )
    validate_series(merged, allow_nan_values=False)
    write_parquet(merged, clean_path, "series")
    return len(merged), merged["event_time"].min(), merged["event_time"].max()


def _is_dukascopy_blocked_response(resp: httpx.Response) -> tuple[bool, str | None]:
    if resp.status_code in (403, 429, 503):
        snippet = resp.text[:160].replace("\n", " ").strip()
        return True, f"HTTP {resp.status_code}: {snippet}"
    return False, None


def _fetch_dukascopy_daily(
    spec: CommoditySpec,
    start_day: date,
    end_day: date,
    *,
    client: RateLimitedClient,
    raw_dir: Path,
    resume: ResumeState,
    force: bool = False,
    now_utc: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, int, int, bool, str | None]:
    """Attempt Dukascopy yearly `BID_candles_day_1.bi5` download for one commodity."""
    effective_start = max(start_day, date.fromisoformat(spec.dukascopy_start))
    if effective_start > end_day:
        return _empty_series_df(), 0, 0, False, None

    raw_bytes_total = 0
    skipped = 0
    candle_frames: list[pd.DataFrame] = []

    for year in range(effective_start.year, end_day.year + 1):
        url = dukascopy_candle_url(spec.dukascopy_instrument, "day_1", date(year, 1, 1))
        raw_path = raw_dir / "dukascopy" / spec.dukascopy_instrument / f"{year:04d}" / "BID_candles_day_1.bi5"
        item_key = f"dukascopy:{spec.asset_id}:1d:{year}"

        payload: bytes | None = None
        if not force and resume.is_done(item_key) and raw_path.is_file():
            payload = raw_path.read_bytes()
            skipped += 1
        else:
            try:
                resp = client.get(url)
            except httpx.HTTPError as exc:
                return _empty_series_df(), raw_bytes_total, skipped, True, f"{type(exc).__name__}: {exc}"
            blocked, reason = _is_dukascopy_blocked_response(resp)
            if blocked:
                return _empty_series_df(), raw_bytes_total, skipped, True, reason
            if resp.status_code == 404:
                resume.mark_done(item_key)
                continue
            resp.raise_for_status()
            payload = resp.content
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            raw_path.write_bytes(payload)
            raw_bytes_total += len(payload)
            resume.mark_done(item_key)

        if payload:
            period_start = datetime(year, 1, 1, tzinfo=UTC)
            decoded = decode_candles_bi5(payload, period_start, point_divider=spec.point_divider)
            if not decoded.empty:
                candle_frames.append(decoded)

    if not candle_frames:
        return _empty_series_df(), raw_bytes_total, skipped, False, None

    all_candles = pd.concat(candle_frames, ignore_index=True)
    start_ts = pd.Timestamp(effective_start, tz="UTC")
    end_ts = pd.Timestamp(end_day + timedelta(days=1), tz="UTC")
    all_candles = all_candles.loc[(all_candles["open_time"] >= start_ts) & (all_candles["open_time"] < end_ts)]
    bars = resample_candles_to_bars(all_candles, "1d")
    ser_df = bars_to_series_df(
        bars,
        spec.asset_id,
        "1d",
        source=DUKASCOPY_SOURCE_TAG,
        spec=spec,
        use_utc_day_close=True,
        now_utc=now_utc,
    )
    return ser_df, raw_bytes_total, skipped, False, None


def _fetch_dukascopy_30m_from_min1(
    spec: CommoditySpec,
    start_day: date,
    end_day: date,
    *,
    client: RateLimitedClient,
    raw_dir: Path,
    resume: ResumeState,
    force: bool = False,
    now_utc: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, int, int, bool, str | None]:
    """Attempt Dukascopy daily `BID_candles_min_1.bi5` download and resample to 30m."""
    effective_start = max(start_day, date.fromisoformat(spec.dukascopy_start))
    if effective_start > end_day:
        return _empty_series_df(), 0, 0, False, None

    raw_bytes_total = 0
    skipped = 0
    candle_frames: list[pd.DataFrame] = []

    day_cursor = effective_start
    while day_cursor <= end_day:
        url = dukascopy_candle_url(spec.dukascopy_instrument, "min_1", day_cursor)
        raw_path = (
            raw_dir
            / "dukascopy"
            / spec.dukascopy_instrument
            / f"{day_cursor.year:04d}"
            / f"{day_cursor.month - 1:02d}"
            / f"{day_cursor.day:02d}"
            / "BID_candles_min_1.bi5"
        )
        item_key = f"dukascopy:{spec.asset_id}:30m:{day_cursor.isoformat()}"
        payload: bytes | None = None
        if not force and resume.is_done(item_key) and raw_path.is_file():
            payload = raw_path.read_bytes()
            skipped += 1
        else:
            try:
                resp = client.get(url)
            except httpx.HTTPError as exc:
                return _empty_series_df(), raw_bytes_total, skipped, True, f"{type(exc).__name__}: {exc}"
            blocked, reason = _is_dukascopy_blocked_response(resp)
            if blocked:
                return _empty_series_df(), raw_bytes_total, skipped, True, reason
            if resp.status_code == 404:
                resume.mark_done(item_key)
                day_cursor += timedelta(days=1)
                continue
            resp.raise_for_status()
            payload = resp.content
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            raw_path.write_bytes(payload)
            raw_bytes_total += len(payload)
            resume.mark_done(item_key)

        if payload:
            day_start = datetime(day_cursor.year, day_cursor.month, day_cursor.day, tzinfo=UTC)
            decoded = decode_candles_bi5(payload, day_start, point_divider=spec.point_divider)
            if not decoded.empty:
                candle_frames.append(decoded)
        day_cursor += timedelta(days=1)

    if not candle_frames:
        return _empty_series_df(), raw_bytes_total, skipped, False, None

    bars = resample_candles_to_bars(pd.concat(candle_frames, ignore_index=True), "30m")
    ser_df = bars_to_series_df(
        bars,
        spec.asset_id,
        "30m",
        source=DUKASCOPY_SOURCE_TAG,
        spec=spec,
        now_utc=now_utc,
    )
    return ser_df, raw_bytes_total, skipped, False, None


def _fetch_yahoo_commodity(
    spec: CommoditySpec,
    timeframe: str,
    start_day: date,
    end_day: date,
    *,
    client: RateLimitedClient,
    raw_dir: Path,
    resume: ResumeState,
    force: bool = False,
    now_utc: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, int, int]:
    """Fetch Yahoo Finance continuous futures bars and save untouched JSON."""
    tf = canonical_timeframe(timeframe)
    item_key = f"yahoo:{spec.asset_id}:{tf}:{start_day.isoformat()}:{end_day.isoformat()}"
    raw_path = raw_dir / "yahoo" / f"{spec.asset_id}_{tf}_{start_day.isoformat()}_{end_day.isoformat()}.json"

    if not force and resume.is_done(item_key) and raw_path.is_file():
        payload = json.loads(raw_path.read_text(encoding="utf-8"))
        bars = parse_yahoo_chart_json(payload, spec, tf, now_utc=now_utc)
        ser_df = bars_to_series_df(bars, spec.asset_id, tf, source=YAHOO_SOURCE_TAG, spec=spec, now_utc=now_utc)
        return ser_df, 0, 1

    period1 = int(datetime(start_day.year, start_day.month, start_day.day, tzinfo=UTC).timestamp())
    period2 = int(datetime(end_day.year, end_day.month, end_day.day, 23, 59, 59, tzinfo=UTC).timestamp())
    if tf == "30m":
        # Yahoo 30m endpoint allows up to 60 days lookback from now.
        cutoff_60d = int((datetime.now(UTC) - timedelta(days=59)).timestamp())
        period1 = max(period1, cutoff_60d)

    url = f"{YAHOO_CHART_BASE}/{spec.yahoo_symbol}"
    params = {
        "interval": tf,
        "period1": period1,
        "period2": period2,
        "includePrePost": "true" if tf == "30m" else "false",
    }
    resp = client.get(url, params=params)
    resp.raise_for_status()
    raw_bytes = resp.content
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path.write_bytes(raw_bytes)
    resume.mark_done(item_key)

    payload = json.loads(raw_bytes.decode("utf-8"))
    bars = parse_yahoo_chart_json(payload, spec, tf, now_utc=now_utc)
    ser_df = bars_to_series_df(bars, spec.asset_id, tf, source=YAHOO_SOURCE_TAG, spec=spec, now_utc=now_utc)
    return ser_df, len(raw_bytes), 0


def estimate_full_size(
    *,
    sample_symbols: int,
    sample_days: int,
    sample_raw_bytes: int,
    sample_clean_bytes: int,
    target_symbols: int = 6,
    target_years: float = 11.0,
    data_dir: Path | None = None,
) -> SizeEstimate:
    """Extrapolate full 2016/2017-to-now disk footprint and check against 20 GB / 50 GB rules."""
    eff_days = max(sample_days, 1)
    eff_syms = max(sample_symbols, 1)
    scale = (target_symbols / eff_syms) * ((target_years * 260.0) / eff_days)
    proj_raw_gb = (sample_raw_bytes * scale) / (1024**3)
    proj_clean_gb = (sample_clean_bytes * scale) / (1024**3)
    proj_total_gb = proj_raw_gb + proj_clean_gb
    within_budget, free_gb, msg = check_disk_budget(proj_total_gb, data_dir=data_dir)
    return SizeEstimate(
        sample_symbols=sample_symbols,
        sample_days=sample_days,
        sample_raw_bytes=sample_raw_bytes,
        sample_clean_bytes=sample_clean_bytes,
        target_symbols=target_symbols,
        target_years=target_years,
        projected_raw_gb=round(proj_raw_gb, 4),
        projected_clean_gb=round(proj_clean_gb, 4),
        projected_total_gb=round(proj_total_gb, 4),
        within_budget=within_budget,
        free_disk_gb=round(free_gb, 2),
        budget_message=msg,
    )


def download_commodities(
    *,
    specs: Sequence[CommoditySpec] | None = None,
    timeframes: Sequence[str] = ("30m", "1d"),
    start_date: date | str = DEFAULT_START_DATE,
    end_date: date | str | None = None,
    source_mode: Literal["auto", "dukascopy", "yahoo"] = "auto",
    raw_dir: Path | None = None,
    clean_dir: Path | None = None,
    dukascopy_client_factory: Callable[[], RateLimitedClient] | None = None,
    yahoo_client_factory: Callable[[], RateLimitedClient] | None = None,
    force: bool = False,
    now_utc: pd.Timestamp | None = None,
) -> DownloadSummary:
    """Download, normalize, validate, and save commodity candles cleanly and resumably."""
    active_specs = list(specs) if specs is not None else load_commodity_universe()
    tfs = [canonical_timeframe(t) for t in timeframes]
    start_day = date.fromisoformat(start_date) if isinstance(start_date, str) else start_date
    end_day = (
        date.fromisoformat(end_date)
        if isinstance(end_date, str)
        else (end_date if end_date is not None else datetime.now(UTC).date())
    )
    eff_now = now_utc if now_utc is not None else pd.Timestamp.now(tz="UTC")

    raw_root = Path(raw_dir) if raw_dir is not None else (DATA_RAW_DIR / SOURCE_NAME)
    clean_root = Path(clean_dir) if clean_dir is not None else (DATA_CLEAN_DIR / SOURCE_NAME)
    raw_root.mkdir(parents=True, exist_ok=True)
    clean_root.mkdir(parents=True, exist_ok=True)
    resume = ResumeState(raw_root / "resume_state.json")

    d_factory = dukascopy_client_factory or (
        lambda: RateLimitedClient(
            rps=DEFAULT_DUKASCOPY_RPS,
            timeout=8.0 if source_mode == "auto" else 15.0,
            max_retries=0 if source_mode == "auto" else 2,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
        )
    )
    y_factory = yahoo_client_factory or (
        lambda: RateLimitedClient(
            rps=DEFAULT_YAHOO_RPS,
            timeout=25.0,
            max_retries=3,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
        )
    )

    summary = DownloadSummary()
    dukascopy_blocked = source_mode == "yahoo"

    with d_factory() as d_client, y_factory() as y_client:
        for tf in tfs:
            tf_rows = 0
            for spec in active_specs:
                clean_path = clean_root / f"{spec.asset_id}_{tf}.parquet"
                ser_df = _empty_series_df()
                used_source: str | None = None

                if source_mode in ("auto", "dukascopy") and not dukascopy_blocked:
                    if tf == "1d":
                        d_df, d_raw, d_skip, blocked, reason = _fetch_dukascopy_daily(
                            spec,
                            start_day,
                            end_day,
                            client=d_client,
                            raw_dir=raw_root,
                            resume=resume,
                            force=force,
                            now_utc=eff_now,
                        )
                    else:
                        d_df, d_raw, d_skip, blocked, reason = _fetch_dukascopy_30m_from_min1(
                            spec,
                            start_day,
                            end_day,
                            client=d_client,
                            raw_dir=raw_root,
                            resume=resume,
                            force=force,
                            now_utc=eff_now,
                        )
                    summary.raw_bytes += d_raw
                    summary.skipped_resumed += d_skip
                    if blocked:
                        dukascopy_blocked = True
                        summary.dukascopy_blocked = True
                        summary.dukascopy_block_reason = reason
                    elif not d_df.empty:
                        ser_df = d_df
                        used_source = DUKASCOPY_SOURCE_TAG

                if ser_df.empty and source_mode in ("auto", "yahoo") and (dukascopy_blocked or source_mode == "yahoo"):
                    y_df, y_raw, y_skip = _fetch_yahoo_commodity(
                        spec,
                        tf,
                        start_day,
                        end_day,
                        client=y_client,
                        raw_dir=raw_root,
                        resume=resume,
                        force=force,
                        now_utc=eff_now,
                    )
                    summary.raw_bytes += y_raw
                    summary.skipped_resumed += y_skip
                    if not y_df.empty:
                        ser_df = y_df
                        used_source = YAHOO_SOURCE_TAG

                if ser_df.empty:
                    if not clean_path.is_file():
                        summary.empty_items.append(f"{spec.asset_id}:{tf}")
                    continue

                n_written, min_ev, max_ev = _merge_and_write_clean_parquet(clean_path, ser_df)
                if clean_path.is_file():
                    summary.clean_bytes += clean_path.stat().st_size
                tf_rows += n_written
                summary.symbol_row_counts[spec.asset_id] = summary.symbol_row_counts.get(spec.asset_id, 0) + n_written
                if used_source:
                    summary.sources_used.setdefault(used_source, [])
                    if spec.asset_id not in summary.sources_used[used_source]:
                        summary.sources_used[used_source].append(spec.asset_id)
                if min_ev is not None and (summary.min_event_time is None or min_ev < summary.min_event_time):
                    summary.min_event_time = min_ev
                if max_ev is not None and (summary.max_event_time is None or max_ev > summary.max_event_time):
                    summary.max_event_time = max_ev

            summary.timeframe_counts[tf] = tf_rows

    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download D5 commodity candles (30m & 1d).")
    parser.add_argument(
        "--mode",
        choices=("sample", "backfill-1d", "backfill-30m", "all"),
        default="sample",
        help="sample=7d 30m+1d; backfill-1d=2016..now 1d; backfill-30m=30m history; all=sample+backfill-1d+30m",
    )
    parser.add_argument("--source", choices=("auto", "dukascopy", "yahoo"), default="auto")
    parser.add_argument("--start", default=DEFAULT_START_DATE)
    parser.add_argument("--end", default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    end_day = date.fromisoformat(args.end) if args.end else datetime.now(UTC).date()
    specs = load_commodity_universe()

    if args.mode == "sample":
        sample_start = end_day - timedelta(days=7)
        summary = download_commodities(
            specs=specs,
            timeframes=("30m", "1d"),
            start_date=sample_start,
            end_date=end_day,
            source_mode=args.source,
            force=args.force,
        )
        est = estimate_full_size(
            sample_symbols=len(specs),
            sample_days=7,
            sample_raw_bytes=max(summary.raw_bytes, 1),
            sample_clean_bytes=max(summary.clean_bytes, 1),
            target_symbols=len(specs),
            target_years=11.0,
        )
        if not est.within_budget:
            log_waiting_for_dom("D5", f"Disk budget blocked full download ({est.free_disk_gb:.2f} GB free): {est.budget_message}")
        print(json.dumps({"mode": "sample", "summary": summary.__dict__, "estimate": est.__dict__}, default=str, indent=2))
        return 0

    if args.mode in ("backfill-1d", "all"):
        s1 = download_commodities(
            specs=specs,
            timeframes=("1d",),
            start_date=args.start,
            end_date=end_day,
            source_mode=args.source,
            force=args.force,
        )
        print(json.dumps({"mode": "backfill-1d", "summary": s1.__dict__}, default=str, indent=2))

    if args.mode in ("backfill-30m", "all"):
        s2 = download_commodities(
            specs=specs,
            timeframes=("30m",),
            start_date=args.start,
            end_date=end_day,
            source_mode=args.source,
            force=args.force,
        )
        print(json.dumps({"mode": "backfill-30m", "summary": s2.__dict__}, default=str, indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
