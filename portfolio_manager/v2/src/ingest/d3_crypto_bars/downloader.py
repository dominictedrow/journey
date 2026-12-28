"""Crypto 30m, 2h, and 1d candle downloader (Task D3).

Primary source:
  Binance Vision public spot kline archives (https://data.binance.vision), free, no API key.
  Supports both pre-2025 millisecond (13-digit) and 2025+ microsecond (16-digit) timestamps.
  NOTE ON LICENSE: Binance Vision datasets are licensed under CC BY-NC-SA 4.0 + Binance
  Vision Dataset Terms (permitted for personal trading with own funds and internal research/
  backtesting; commercial products/redistribution require an enterprise license).

Fallback source:
  Alpaca Crypto Market Data v1beta3 (https://data.alpaca.markets/v1beta3/crypto/us/bars),
  using paper credentials (ALPACA_API_KEY_ID starting with 'PK', ALPACA_API_SECRET_KEY).

Design invariants:
- Raw .zip archives (Binance Vision) and .jsonl responses (Alpaca) saved untouched under
  `data/raw/d3_crypto_bars/`.
- Clean Parquet files written strictly to `contracts.schemas.SERIES_SCHEMA` under
  `data/clean/d3_crypto_bars/`, with normalized `asset_id` ("BTC/USD", "ETH/USD", etc.),
  `event_time = bar_close_utc`, and `known_time = bar_close_utc + 1s >= event_time`.
- Resumable via `src.ingest.common.ResumeState` and disk-guarded via `check_disk_budget`.
"""

from __future__ import annotations

import argparse
import io
import json
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from contracts.schemas import SERIES_COLUMNS, coerce_utc_timestamps, write_parquet
from contracts.validators import validate_series
from src.ingest.common import (
    RateLimitedClient,
    ResumeState,
    check_disk_budget,
    get_env_key,
    log_waiting_for_dom,
)
from src.paths import CONFIGS_DIR, DATA_CLEAN_DIR, DATA_RAW_DIR

SOURCE_NAME = "d3_crypto_bars"
BINANCE_SOURCE_TAG = "binance_vision"
ALPACA_SOURCE_TAG = "alpaca_crypto"

BINANCE_VISION_BASE_URL = "https://data.binance.vision"
BINANCE_S3_LIST_URL = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
ALPACA_CRYPTO_BARS_URL = "https://data.alpaca.markets/v1beta3/crypto/us/bars"

DEFAULT_START_DATE = "2017-08-01"
DEFAULT_BINANCE_RPS = 12.0
DEFAULT_ALPACA_RPS = 2.8
ALPACA_PAGE_LIMIT = 10000
ALPACA_MAX_PAGES = 500
RECENT_GUARD_SECONDS = 60

TIMEFRAME_ALIASES: dict[str, str] = {
    "30m": "30m",
    "30min": "30m",
    "2h": "2h",
    "2hour": "2h",
    "1d": "1d",
    "1day": "1d",
}

ALPACA_TIMEFRAME_MAP: dict[str, str] = {
    "30m": "30Min",
    "2h": "2Hour",
    "1d": "1Day",
}

BAR_TIMEDELTA_MAP: dict[str, pd.Timedelta] = {
    "30m": pd.Timedelta(minutes=30),
    "2h": pd.Timedelta(hours=2),
    "1d": pd.Timedelta(days=1),
}

FIELD_MAPS: dict[str, tuple[tuple[str, str], ...]] = {
    "30m": (
        ("open", "open_30m"),
        ("high", "high_30m"),
        ("low", "low_30m"),
        ("close", "close_30m"),
        ("volume", "volume_30m"),
    ),
    "2h": (
        ("open", "open_2h"),
        ("high", "high_2h"),
        ("low", "low_2h"),
        ("close", "close_2h"),
        ("volume", "volume_2h"),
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
    """Summary statistics from a crypto bar download run."""

    timeframe_counts: dict[str, int] = field(default_factory=dict)
    symbol_row_counts: dict[str, int] = field(default_factory=dict)
    raw_bytes: int = 0
    clean_bytes: int = 0
    min_event_time: pd.Timestamp | None = None
    max_event_time: pd.Timestamp | None = None
    skipped_resumed: int = 0
    alpaca_fallback_calls: int = 0
    empty_items: list[str] = field(default_factory=list)


def canonical_timeframe(tf: str) -> str:
    """Normalize timeframe string to '30m', '2h', or '1d'."""
    key = tf.strip().lower()
    if key not in TIMEFRAME_ALIASES:
        raise ValueError(f"Unsupported timeframe '{tf}'; expected one of 30m, 2h, 1d")
    return TIMEFRAME_ALIASES[key]


def normalize_asset_id(symbol: str) -> str:
    """Normalize crypto ticker into canonical 'BASE/USD' format (e.g. 'BTCUSDT' -> 'BTC/USD')."""
    s = symbol.strip().upper().replace("-", "/")
    if "/" in s:
        base, quote = s.split("/", 1)
        if quote == "USDT":
            quote = "USD"
        return f"{base}/{quote}"
    if s.endswith("USDT") and len(s) > 4:
        return f"{s[:-4]}/USD"
    if s.endswith("USD") and len(s) > 3:
        return f"{s[:-3]}/USD"
    raise ValueError(f"Cannot normalize crypto symbol '{symbol}' to BASE/USD")


def to_binance_symbol(asset_id: str) -> str:
    """Convert canonical 'BTC/USD' asset_id to Binance spot symbol 'BTCUSDT'."""
    norm = normalize_asset_id(asset_id)
    base, quote = norm.split("/", 1)
    if quote != "USD":
        raise ValueError(f"Expected USD quote for '{asset_id}', got '{quote}'")
    return f"{base}USDT"


def asset_file_stem(asset_id: str) -> str:
    """Filesystem-safe asset identifier ('BTC/USD' -> 'BTC_USD')."""
    return normalize_asset_id(asset_id).replace("/", "_")


def load_crypto_universe(assets_yaml: Path | None = None, *, include_alts: bool = True) -> list[str]:
    """Load approved crypto_core + crypto_alts_candidates from configs/assets.yaml."""
    cfg_path = assets_yaml or (CONFIGS_DIR / "assets.yaml")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    ordered: list[str] = list(cfg.get("crypto_core", []))
    if include_alts:
        ordered.extend(cfg.get("crypto_alts_candidates", []))
    return list(dict.fromkeys(normalize_asset_id(str(s)) for s in ordered if str(s).strip()))


def load_alpaca_credentials() -> tuple[str, str]:
    """Load and validate paper-only Alpaca credentials from environment / .env."""
    key_id = get_env_key("ALPACA_API_KEY_ID")
    secret = get_env_key("ALPACA_API_SECRET_KEY")
    if not key_id or not secret:
        raise ValueError("Missing ALPACA_API_KEY_ID or ALPACA_API_SECRET_KEY in environment/.env")
    if not key_id.startswith("PK"):
        raise ValueError("ALPACA_API_KEY_ID must be a paper trading key starting with 'PK'")
    return key_id, secret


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


def _epoch_ints_to_utc_ns(raw_vals: np.ndarray) -> pd.DatetimeIndex:
    """Convert 13-digit ms or 16-digit us epoch integers into UTC ns DatetimeIndex."""
    vals = raw_vals.astype(np.int64)
    # 10^14 separates ms (year < 5138) from us (year > 1973) cleanly across all modern crypto data.
    ns = np.where(vals >= 10**14, vals * 1_000, vals * 1_000_000)
    return pd.to_datetime(ns, unit="ns", utc=True)


def _bars_frame_to_series(
    bars_df: pd.DataFrame,
    asset_id: str,
    timeframe: str,
    *,
    source: str,
    now_utc: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Vectorized expansion of an OHLCV DataFrame (indexed/column 'open_time') to SERIES_SCHEMA."""
    if bars_df.empty:
        return _empty_series_df()

    tf = canonical_timeframe(timeframe)
    norm_asset = normalize_asset_id(asset_id)
    bar_td = BAR_TIMEDELTA_MAP[tf]
    field_map = FIELD_MAPS[tf]

    df = bars_df.copy()
    df["event_time"] = df["open_time"] + bar_td
    if now_utc is not None:
        df = df.loc[df["event_time"] <= now_utc].copy()
        if df.empty:
            return _empty_series_df()

    df = df.drop_duplicates(subset=["event_time"], keep="last").sort_values("event_time")
    event_times = df["event_time"].to_numpy()
    known_times = (df["event_time"] + pd.Timedelta(seconds=1)).to_numpy()
    n_bars = len(df)

    parts: list[pd.DataFrame] = []
    for raw_col, field_name in field_map:
        vals = pd.to_numeric(df[raw_col], errors="coerce").to_numpy(dtype="float64")
        mask = np.isfinite(vals)
        if not mask.any():
            continue
        k = int(mask.sum())
        parts.append(
            pd.DataFrame(
                {
                    "asset_id": np.full(k, norm_asset, dtype=object),
                    "event_time": event_times[mask],
                    "known_time": known_times[mask],
                    "field": np.full(k, field_name, dtype=object),
                    "value": vals[mask],
                    "source": np.full(k, source, dtype=object),
                }
            )
        )

    if not parts or n_bars == 0:
        return _empty_series_df()

    out = pd.concat(parts, ignore_index=True)
    out = coerce_utc_timestamps(out, ("event_time", "known_time"))
    out = out.loc[:, list(SERIES_COLUMNS)]
    return out


def parse_binance_kline_csv(
    csv_bytes: bytes,
    asset_id: str,
    timeframe: str,
    *,
    source: str = BINANCE_SOURCE_TAG,
    now_utc: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Parse raw Binance Vision kline CSV bytes (ms or us timestamps) into SERIES_SCHEMA."""
    if not csv_bytes or not csv_bytes.strip():
        return _empty_series_df()

    raw_df = pd.read_csv(
        io.BytesIO(csv_bytes),
        header=None,
        usecols=[0, 1, 2, 3, 4, 5],
        names=["open_time", "open", "high", "low", "close", "volume"],
        dtype=str,
    )
    if raw_df.empty:
        return _empty_series_df()

    # Some Binance Vision CSVs include a header row ("open_time,open,...").
    first_val = str(raw_df.iloc[0]["open_time"]).strip().lower()
    if first_val == "open_time":
        raw_df = raw_df.iloc[1:].copy()
    if raw_df.empty:
        return _empty_series_df()

    open_ints = pd.to_numeric(raw_df["open_time"], errors="coerce")
    valid = open_ints.notna()
    if not valid.any():
        return _empty_series_df()
    raw_df = raw_df.loc[valid].copy()
    raw_df["open_time"] = _epoch_ints_to_utc_ns(open_ints.loc[valid].to_numpy(dtype=np.int64))
    return _bars_frame_to_series(raw_df, asset_id, timeframe, source=source, now_utc=now_utc)


def extract_zip_kline_bytes(zip_bytes: bytes) -> bytes:
    """Extract the CSV payload from a Binance Vision kline .zip archive."""
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not csv_names:
            raise ValueError("Binance Vision zip archive contains no CSV file")
        return zf.read(csv_names[0])


def normalize_alpaca_bars_to_series(
    asset_id: str,
    timeframe: str,
    raw_bars: Sequence[dict[str, Any]],
    *,
    source: str = ALPACA_SOURCE_TAG,
    now_utc: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Normalize Alpaca crypto bar JSON objects into SERIES_SCHEMA."""
    if not raw_bars:
        return _empty_series_df()

    rows = [
        {
            "open_time": b["t"],
            "open": b.get("o"),
            "high": b.get("h"),
            "low": b.get("l"),
            "close": b.get("c"),
            "volume": b.get("v"),
        }
        for b in raw_bars
    ]
    df = pd.DataFrame(rows)
    df["open_time"] = pd.to_datetime(df["open_time"], utc=True).astype("datetime64[ns, UTC]")
    return _bars_frame_to_series(df, asset_id, timeframe, source=source, now_utc=now_utc)


def binance_monthly_url(binance_symbol: str, timeframe: str, year_month: str) -> str:
    tf = canonical_timeframe(timeframe)
    return (
        f"{BINANCE_VISION_BASE_URL}/data/spot/monthly/klines/"
        f"{binance_symbol}/{tf}/{binance_symbol}-{tf}-{year_month}.zip"
    )


def binance_daily_url(binance_symbol: str, timeframe: str, day: date) -> str:
    tf = canonical_timeframe(timeframe)
    ds = day.strftime("%Y-%m-%d")
    return (
        f"{BINANCE_VISION_BASE_URL}/data/spot/daily/klines/"
        f"{binance_symbol}/{tf}/{binance_symbol}-{tf}-{ds}.zip"
    )


class BinanceVisionClient:
    """Resumable, rate-limited client for Binance Vision public kline archives."""

    def __init__(
        self,
        *,
        rps: float = DEFAULT_BINANCE_RPS,
        http_client: Any | None = None,
    ) -> None:
        self._owns_client = http_client is None
        self.http = http_client or RateLimitedClient(
            rps=rps,
            timeout=30.0,
            max_retries=4,
            headers={"User-Agent": "portfolio-manager-v2/d3-crypto-bars"},
        )

    def close(self) -> None:
        if self._owns_client and hasattr(self.http, "close"):
            self.http.close()

    def __enter__(self) -> "BinanceVisionClient":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def list_available_months(self, binance_symbol: str, timeframe: str) -> list[str]:
        """List available YYYY-MM monthly archive tags from the Binance Vision S3 bucket."""
        tf = canonical_timeframe(timeframe)
        prefix = f"data/spot/monthly/klines/{binance_symbol}/{tf}/"
        ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
        months: list[str] = []
        marker: str | None = None

        while True:
            params: dict[str, Any] = {"prefix": prefix}
            if marker:
                params["marker"] = marker
            resp = self.http.get(BINANCE_S3_LIST_URL, params=params)
            if resp.status_code == 404:
                return []
            resp.raise_for_status()
            root = ET.fromstring(resp.text)
            keys = [el.text for el in root.findall(".//s3:Key", ns) if el.text]
            for key in keys:
                fname = key.rsplit("/", 1)[-1]
                expected_prefix = f"{binance_symbol}-{tf}-"
                if fname.startswith(expected_prefix) and fname.endswith(".zip"):
                    ym = fname[len(expected_prefix) : -4]
                    if len(ym) == 7 and ym[4] == "-":
                        months.append(ym)
            is_trunc_el = root.find("s3:IsTruncated", ns)
            is_trunc = is_trunc_el is not None and (is_trunc_el.text or "").lower() == "true"
            if not is_trunc or not keys:
                break
            next_el = root.find("s3:NextMarker", ns)
            marker = next_el.text if next_el is not None and next_el.text else keys[-1]

        return sorted(set(months))

    def download_zip(self, url: str) -> bytes | None:
        """Fetch a .zip archive from Binance Vision; returns None on HTTP 404."""
        resp = self.http.get(url)
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        return bytes(resp.content)


class AlpacaCryptoClient:
    """Rate-limited Alpaca Crypto Market Data v1beta3 client (paper keys only)."""

    def __init__(
        self,
        key_id: str,
        secret: str,
        *,
        rps: float = DEFAULT_ALPACA_RPS,
        http_client: Any | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if not key_id.startswith("PK"):
            raise ValueError("ALPACA_API_KEY_ID must start with 'PK' (paper keys only)")
        self._headers = {
            "APCA-API-KEY-ID": key_id,
            "APCA-API-SECRET-KEY": secret,
        }
        self._owns_client = http_client is None
        self.http = http_client or RateLimitedClient(rps=rps, timeout=30.0, max_retries=4)
        self._clock = clock or (lambda: datetime.now(UTC))

    def close(self) -> None:
        if self._owns_client and hasattr(self.http, "close"):
            self.http.close()

    def __enter__(self) -> "AlpacaCryptoClient":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def safe_end_utc(self, requested_end: str | None = None) -> str:
        """Clamp end timestamp <= now_utc - RECENT_GUARD_SECONDS."""
        now = self._clock()
        if now.tzinfo is None:
            now = now.replace(tzinfo=UTC)
        guard_cutoff = now.astimezone(UTC) - timedelta(seconds=RECENT_GUARD_SECONDS)
        if requested_end is None:
            return guard_cutoff.strftime("%Y-%m-%dT%H:%M:%SZ")
        req_ts = pd.Timestamp(requested_end)
        if req_ts.tzinfo is None:
            req_ts = req_ts.tz_localize("UTC")
        else:
            req_ts = req_ts.tz_convert("UTC")
        clamped = min(req_ts.to_pydatetime(), guard_cutoff)
        return clamped.strftime("%Y-%m-%dT%H:%M:%SZ")

    def fetch_symbol_bars(
        self,
        asset_id: str,
        timeframe: str,
        start_iso: str,
        end_iso: str | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Paginate single-symbol crypto bars from Alpaca v1beta3."""
        norm_asset = normalize_asset_id(asset_id)
        alpaca_tf = ALPACA_TIMEFRAME_MAP[canonical_timeframe(timeframe)]
        safe_end = self.safe_end_utc(end_iso)

        all_bars: list[dict[str, Any]] = []
        raw_pages: list[dict[str, Any]] = []
        seen_tokens: set[str] = set()
        page_token: str | None = None

        for _ in range(ALPACA_MAX_PAGES):
            params: dict[str, Any] = {
                "symbols": norm_asset,
                "timeframe": alpaca_tf,
                "start": start_iso,
                "end": safe_end,
                "limit": ALPACA_PAGE_LIMIT,
                "sort": "asc",
            }
            if page_token:
                params["page_token"] = page_token
            resp = self.http.get(ALPACA_CRYPTO_BARS_URL, params=params, headers=self._headers)
            resp.raise_for_status()
            payload = resp.json()
            raw_pages.append(payload)
            bars_dict = payload.get("bars") or {}
            sym_bars = bars_dict.get(norm_asset, [])
            if sym_bars:
                all_bars.extend(sym_bars)
            next_token = payload.get("next_page_token")
            if not next_token:
                break
            if next_token in seen_tokens:
                raise RuntimeError(f"Repeated Alpaca page_token '{next_token}' for {norm_asset} {alpaca_tf}")
            seen_tokens.add(next_token)
            page_token = next_token

        return all_bars, raw_pages


def _month_range(start_d: date, end_d: date) -> list[str]:
    """Generate inclusive YYYY-MM strings from start_d's month to end_d's month."""
    months: list[str] = []
    y, m = start_d.year, start_d.month
    while (y, m) <= (end_d.year, end_d.month):
        months.append(f"{y:04d}-{m:02d}")
        if m == 12:
            y += 1
            m = 1
        else:
            m += 1
    return months


def _date_range(start_d: date, end_d: date) -> list[date]:
    days: list[date] = []
    cur = start_d
    while cur <= end_d:
        days.append(cur)
        cur += timedelta(days=1)
    return days


def _last_day_of_month(ym: str) -> date:
    y, m = int(ym[:4]), int(ym[5:7])
    if m == 12:
        return date(y, 12, 31)
    return date(y, m + 1, 1) - timedelta(days=1)


def _first_day_of_month(ym: str) -> date:
    return date(int(ym[:4]), int(ym[5:7]), 1)


def _plan_binance_chunks(
    start_d: date,
    end_d: date,
    available_months: set[str] | None,
) -> tuple[list[str], list[date]]:
    """Use monthly archives for full covered months and daily archives for remaining days."""
    today_utc = datetime.now(UTC).date()
    # Daily archives exist up through yesterday UTC; monthly exist for complete past months.
    last_complete_month_end = date(today_utc.year, today_utc.month, 1) - timedelta(days=1)
    first_available_month = min(available_months) if available_months else None

    selected_months: list[str] = []
    covered_dates: set[date] = set()

    for ym in _month_range(start_d, end_d):
        m_start = _first_day_of_month(ym)
        m_end = _last_day_of_month(ym)
        if first_available_month is not None and ym < first_available_month:
            # Coin was not yet listed on Binance in this month; skip daily probing too.
            cur = m_start
            while cur <= m_end:
                covered_dates.add(cur)
                cur += timedelta(days=1)
            continue
        if m_end > last_complete_month_end or m_end > end_d or m_start < start_d:
            if m_start >= start_d and m_end <= end_d and m_end <= last_complete_month_end:
                pass
            elif (end_d - start_d).days <= 45:
                continue
        if m_end <= last_complete_month_end:
            if available_months is None or ym in available_months:
                selected_months.append(ym)
                cur = m_start
                while cur <= m_end:
                    covered_dates.add(cur)
                    cur += timedelta(days=1)

    # For short windows (<= 45 days) where a month isn't fully inside [start_d, end_d], daily is exact.
    daily_dates = [d for d in _date_range(start_d, end_d) if d not in covered_dates and d < today_utc]
    return selected_months, daily_dates


def _rebuild_clean_parquet(
    asset_id: str,
    timeframe: str,
    *,
    raw_dir: Path,
    clean_dir: Path,
    start_ts: pd.Timestamp | None = None,
    end_ts: pd.Timestamp | None = None,
    now_utc: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, Path]:
    """Read all raw Binance Vision zips + Alpaca JSONLs for (asset_id, tf) and write validated Parquet."""
    tf = canonical_timeframe(timeframe)
    norm_asset = normalize_asset_id(asset_id)
    bsym = to_binance_symbol(norm_asset)
    stem = asset_file_stem(norm_asset)

    frames: list[pd.DataFrame] = []

    # 1. Binance Vision monthly & daily zips (primary)
    binance_base = raw_dir / BINANCE_SOURCE_TAG / tf / bsym
    for sub in ("monthly", "daily"):
        sub_dir = binance_base / sub
        if sub_dir.is_dir():
            for zpath in sorted(sub_dir.glob("*.zip")):
                csv_bytes = extract_zip_kline_bytes(zpath.read_bytes())
                df_part = parse_binance_kline_csv(csv_bytes, norm_asset, tf, source=BINANCE_SOURCE_TAG, now_utc=now_utc)
                if not df_part.empty:
                    frames.append(df_part)

    # 2. Alpaca JSONL fallback files (secondary)
    alpaca_dir = raw_dir / ALPACA_SOURCE_TAG / tf
    if alpaca_dir.is_dir():
        for jpath in sorted(alpaca_dir.glob(f"{stem}_*.jsonl")):
            bars: list[dict[str, Any]] = []
            for line in jpath.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                payload = json.loads(line)
                bars.extend((payload.get("bars") or {}).get(norm_asset, []))
            if bars:
                df_part = normalize_alpaca_bars_to_series(
                    norm_asset, tf, bars, source=ALPACA_SOURCE_TAG, now_utc=now_utc
                )
                if not df_part.empty:
                    frames.append(df_part)

    if frames:
        combined = pd.concat(frames, ignore_index=True)
        if start_ts is not None:
            # Bar open time = event_time - bar_td; keep bars whose close > start_ts
            combined = combined.loc[combined["event_time"] > start_ts].copy()
        if end_ts is not None:
            combined = combined.loc[combined["event_time"] <= end_ts].copy()
        # Keep binance_vision ahead of alpaca_crypto when deduplicating identical (event_time, field)
        combined["_prio"] = np.where(combined["source"] == BINANCE_SOURCE_TAG, 0, 1)
        combined = combined.sort_values(["event_time", "field", "_prio"]).drop_duplicates(
            subset=["asset_id", "event_time", "field"], keep="first"
        )
        combined = combined.drop(columns=["_prio"]).reset_index(drop=True)
    else:
        combined = _empty_series_df()

    validate_series(combined, allow_nan_values=False)
    out_path = clean_dir / f"{stem}_{tf}.parquet"
    tmp_path = out_path.with_suffix(".parquet.tmp")
    write_parquet(combined, tmp_path, "series")
    tmp_path.replace(out_path)
    return combined, out_path


def run_download(
    *,
    symbols: Sequence[str] | None = None,
    timeframes: Sequence[str] = ("30m", "2h", "1d"),
    start_date: str = DEFAULT_START_DATE,
    end_date: str | None = None,
    source: str = "auto",
    alpaca_tail_fill: bool = True,
    raw_dir: Path | None = None,
    clean_dir: Path | None = None,
    binance_client: BinanceVisionClient | None = None,
    alpaca_client: AlpacaCryptoClient | None = None,
    discover_months: bool = True,
    now_utc: pd.Timestamp | None = None,
) -> DownloadSummary:
    """Download crypto candles across Binance Vision (primary) and Alpaca (fallback)."""
    if source not in ("auto", "binance", "alpaca"):
        raise ValueError(f"Unsupported source '{source}'; expected 'auto', 'binance', or 'alpaca'")

    norm_symbols = [normalize_asset_id(s) for s in (symbols or load_crypto_universe())]
    norm_tfs = [canonical_timeframe(t) for t in timeframes]

    r_dir = raw_dir or (DATA_RAW_DIR / SOURCE_NAME)
    c_dir = clean_dir or (DATA_CLEAN_DIR / SOURCE_NAME)
    r_dir.mkdir(parents=True, exist_ok=True)
    c_dir.mkdir(parents=True, exist_ok=True)

    state = ResumeState(r_dir / "resume_state.json")
    cur_now = now_utc or pd.Timestamp.now(tz="UTC")
    start_d = date.fromisoformat(start_date)
    end_d = date.fromisoformat(end_date) if end_date else cur_now.date()
    start_ts = pd.Timestamp(start_d, tz="UTC")
    end_ts = pd.Timestamp(end_d + timedelta(days=1), tz="UTC") if end_date else cur_now

    own_b = binance_client is None and source in ("auto", "binance")
    b_client = binance_client or (BinanceVisionClient() if source in ("auto", "binance") else None)

    a_client = alpaca_client
    own_a = False
    if source == "alpaca" and a_client is None:
        key_id, secret = load_alpaca_credentials()
        a_client = AlpacaCryptoClient(key_id, secret)
        own_a = True
    elif source == "auto" and a_client is None and alpaca_tail_fill:
        key_id = get_env_key("ALPACA_API_KEY_ID")
        secret = get_env_key("ALPACA_API_SECRET_KEY")
        if key_id and secret and key_id.startswith("PK"):
            a_client = AlpacaCryptoClient(key_id, secret)
            own_a = True

    summary = DownloadSummary()
    try:
        for tf in norm_tfs:
            summary.timeframe_counts.setdefault(tf, 0)
            for asset_id in norm_symbols:
                bsym = to_binance_symbol(asset_id)
                stem = asset_file_stem(asset_id)
                latest_binance_day: date | None = None
                binance_failed = False

                if source in ("auto", "binance"):
                    assert b_client is not None
                    avail_months: set[str] | None = None
                    if discover_months and (end_d - start_d).days > 45:
                        try:
                            avail_months = set(b_client.list_available_months(bsym, tf))
                        except Exception:
                            avail_months = None

                    months, daily_dates = _plan_binance_chunks(start_d, end_d, avail_months)

                    missing_zips: list[str] = state.data.setdefault("meta", {}).setdefault("missing_zips", [])
                    missing_set = set(missing_zips)

                    for ym in months:
                        resume_key = f"binance:{tf}:{bsym}:monthly:{ym}"
                        zpath = r_dir / BINANCE_SOURCE_TAG / tf / bsym / "monthly" / f"{bsym}-{tf}-{ym}.zip"
                        if state.is_done(resume_key) and (zpath.is_file() or resume_key in missing_set):
                            summary.skipped_resumed += 1
                            if zpath.is_file():
                                summary.raw_bytes += zpath.stat().st_size
                                m_end = _last_day_of_month(ym)
                                if latest_binance_day is None or m_end > latest_binance_day:
                                    latest_binance_day = m_end
                            continue
                        try:
                            zbytes = b_client.download_zip(binance_monthly_url(bsym, tf, ym))
                            if zbytes is not None:
                                zpath.parent.mkdir(parents=True, exist_ok=True)
                                zpath.write_bytes(zbytes)
                                summary.raw_bytes += len(zbytes)
                                m_end = _last_day_of_month(ym)
                                if latest_binance_day is None or m_end > latest_binance_day:
                                    latest_binance_day = m_end
                                if resume_key in missing_set:
                                    missing_zips.remove(resume_key)
                                    missing_set.discard(resume_key)
                            else:
                                if resume_key not in missing_set:
                                    missing_zips.append(resume_key)
                                    missing_set.add(resume_key)
                            state.mark_done(resume_key)
                        except Exception:
                            binance_failed = True
                            if source == "binance":
                                raise

                    for d_item in daily_dates:
                        ds = d_item.strftime("%Y-%m-%d")
                        resume_key = f"binance:{tf}:{bsym}:daily:{ds}"
                        zpath = r_dir / BINANCE_SOURCE_TAG / tf / bsym / "daily" / f"{bsym}-{tf}-{ds}.zip"
                        if state.is_done(resume_key) and (zpath.is_file() or resume_key in missing_set):
                            summary.skipped_resumed += 1
                            if zpath.is_file():
                                summary.raw_bytes += zpath.stat().st_size
                                if latest_binance_day is None or d_item > latest_binance_day:
                                    latest_binance_day = d_item
                            continue
                        try:
                            zbytes = b_client.download_zip(binance_daily_url(bsym, tf, d_item))
                            if zbytes is not None:
                                zpath.parent.mkdir(parents=True, exist_ok=True)
                                zpath.write_bytes(zbytes)
                                summary.raw_bytes += len(zbytes)
                                if latest_binance_day is None or d_item > latest_binance_day:
                                    latest_binance_day = d_item
                                if resume_key in missing_set:
                                    missing_zips.remove(resume_key)
                                    missing_set.discard(resume_key)
                            else:
                                if resume_key not in missing_set:
                                    missing_zips.append(resume_key)
                                    missing_set.add(resume_key)
                            state.mark_done(resume_key)
                        except Exception:
                            binance_failed = True
                            if source == "binance":
                                raise

                # Alpaca fallback: either explicit source=='alpaca', binance failed, or tail gap
                need_alpaca = False
                alpaca_start_iso = f"{start_d.isoformat()}T00:00:00Z"
                alpaca_end_iso = f"{end_d.isoformat()}T23:59:59Z" if end_date else None
                if source == "alpaca" or binance_failed:
                    need_alpaca = True
                elif source == "auto" and alpaca_tail_fill and a_client is not None:
                    # Fill any closed bars after the latest Binance archive day up to now/end_d.
                    if latest_binance_day is None:
                        need_alpaca = True
                    elif latest_binance_day < end_d:
                        tail_start = max(start_d, latest_binance_day + timedelta(days=1))
                        alpaca_start_iso = f"{tail_start.isoformat()}T00:00:00Z"
                        need_alpaca = pd.Timestamp(alpaca_start_iso) < end_ts

                if need_alpaca and a_client is not None:
                    end_tag = (end_d.strftime("%Y%m%d")) if end_date else cur_now.strftime("%Y%m%d")
                    start_tag = alpaca_start_iso[:10].replace("-", "")
                    resume_key = f"alpaca:{tf}:{stem}:{start_tag}:{end_tag}"
                    jpath = r_dir / ALPACA_SOURCE_TAG / tf / f"{stem}_{start_tag}_{end_tag}.jsonl"
                    if state.is_done(resume_key) and jpath.is_file():
                        summary.skipped_resumed += 1
                        summary.raw_bytes += jpath.stat().st_size
                    else:
                        bars, raw_pages = a_client.fetch_symbol_bars(
                            asset_id, tf, alpaca_start_iso, alpaca_end_iso
                        )
                        summary.alpaca_fallback_calls += 1
                        jpath.parent.mkdir(parents=True, exist_ok=True)
                        raw_text = "\n".join(json.dumps(p) for p in raw_pages) + ("\n" if raw_pages else "")
                        jpath.write_text(raw_text, encoding="utf-8")
                        summary.raw_bytes += jpath.stat().st_size
                        if bars or not binance_failed:
                            state.mark_done(resume_key)

                # Rebuild clean validated Parquet for this (asset_id, tf)
                has_monthly = (r_dir / BINANCE_SOURCE_TAG / tf / bsym / "monthly").is_dir()
                clean_df, out_path = _rebuild_clean_parquet(
                    asset_id,
                    tf,
                    raw_dir=r_dir,
                    clean_dir=c_dir,
                    start_ts=start_ts if ((end_d - start_d).days <= 45 and not has_monthly) else None,
                    end_ts=end_ts if end_date else None,
                    now_utc=cur_now,
                )
                n_rows = len(clean_df)
                summary.timeframe_counts[tf] += n_rows
                summary.symbol_row_counts[asset_id] = summary.symbol_row_counts.get(asset_id, 0) + n_rows
                summary.clean_bytes += out_path.stat().st_size if out_path.is_file() else 0
                if n_rows == 0:
                    summary.empty_items.append(f"{asset_id}:{tf}")
                else:
                    mn = clean_df["event_time"].min()
                    mx = clean_df["event_time"].max()
                    if summary.min_event_time is None or mn < summary.min_event_time:
                        summary.min_event_time = mn
                    if summary.max_event_time is None or mx > summary.max_event_time:
                        summary.max_event_time = mx
    finally:
        if own_b and b_client is not None:
            b_client.close()
        if own_a and a_client is not None:
            a_client.close()

    return summary


def estimate_full_history_size(
    *,
    sample_raw_bytes: int,
    sample_clean_bytes: int,
    sample_symbols: int,
    sample_days: int,
    target_symbols: int = 13,
    target_years: float = 9.4,
    data_dir: Path | None = None,
) -> SizeEstimate:
    """Extrapolate sample bytes to full 2017-to-now history and check disk budget."""
    denom = max(sample_symbols * sample_days, 1)
    target_coin_days = target_symbols * target_years * 365.25
    scale = target_coin_days / denom

    proj_raw_gb = (sample_raw_bytes * scale) / (1024**3)
    proj_clean_gb = (sample_clean_bytes * scale) / (1024**3)
    proj_total_gb = proj_raw_gb + proj_clean_gb
    ok, free_gb, msg = check_disk_budget(proj_total_gb, data_dir=data_dir)
    return SizeEstimate(
        sample_symbols=sample_symbols,
        sample_days=sample_days,
        sample_raw_bytes=sample_raw_bytes,
        sample_clean_bytes=sample_clean_bytes,
        target_symbols=target_symbols,
        target_years=target_years,
        projected_raw_gb=proj_raw_gb,
        projected_clean_gb=proj_clean_gb,
        projected_total_gb=proj_total_gb,
        within_budget=ok,
        free_disk_gb=free_gb,
        budget_message=msg,
    )


def _dir_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Task D3 Crypto Candle Downloader (Binance Vision + Alpaca)")
    parser.add_argument(
        "--mode",
        choices=("sample", "backfill-1d", "backfill-all", "estimate"),
        default="sample",
    )
    parser.add_argument("--source", choices=("auto", "binance", "alpaca"), default="auto")
    parser.add_argument("--timeframes", default="30m,2h,1d", help="Comma-separated: 30m,2h,1d")
    parser.add_argument("--symbols", default="", help="Optional comma-separated crypto symbols (e.g. BTC/USD,ETH/USD)")
    parser.add_argument("--start-date", default=DEFAULT_START_DATE)
    parser.add_argument("--end-date", default=None)
    parser.add_argument("--no-alpaca-tail", action="store_true")
    args = parser.parse_args(argv)

    tfs = [canonical_timeframe(t) for t in args.timeframes.split(",") if t.strip()]
    syms = [normalize_asset_id(s) for s in args.symbols.split(",") if s.strip()] or load_crypto_universe()

    r_dir = DATA_RAW_DIR / SOURCE_NAME
    c_dir = DATA_CLEAN_DIR / SOURCE_NAME

    if args.mode == "sample":
        end_d = datetime.now(UTC).date() - timedelta(days=1)
        start_d = end_d - timedelta(days=6)
        summary = run_download(
            symbols=syms,
            timeframes=tfs,
            start_date=start_d.isoformat(),
            end_date=end_d.isoformat(),
            source=args.source,
            alpaca_tail_fill=not args.no_alpaca_tail,
            discover_months=False,
        )
        est = estimate_full_history_size(
            sample_raw_bytes=_dir_bytes(r_dir),
            sample_clean_bytes=_dir_bytes(c_dir),
            sample_symbols=len(syms),
            sample_days=7,
            target_symbols=len(syms),
            target_years=9.4,
        )
        if not est.within_budget:
            log_waiting_for_dom(
                "D3",
                f"Projected full crypto candle download ({est.projected_total_gb:.2f} GB) exceeds disk guard "
                f"({est.budget_message}; free={est.free_disk_gb:.2f} GB). Kept 1-week sample.",
            )
        print(
            json.dumps(
                {
                    "mode": "sample",
                    "timeframe_counts": summary.timeframe_counts,
                    "raw_bytes": summary.raw_bytes,
                    "clean_bytes": summary.clean_bytes,
                    "min_event_time": str(summary.min_event_time),
                    "max_event_time": str(summary.max_event_time),
                    "estimated_full_total_gb": round(est.projected_total_gb, 4),
                    "within_budget": est.within_budget,
                    "free_disk_gb": round(est.free_disk_gb, 2),
                },
                indent=2,
            )
        )
        return 0

    if args.mode == "estimate":
        est = estimate_full_history_size(
            sample_raw_bytes=_dir_bytes(r_dir),
            sample_clean_bytes=_dir_bytes(c_dir),
            sample_symbols=len(syms),
            sample_days=7,
            target_symbols=len(syms),
            target_years=9.4,
        )
        print(json.dumps(est.__dict__, indent=2))
        return 0

    target_tfs = ["1d"] if args.mode == "backfill-1d" else tfs
    summary = run_download(
        symbols=syms,
        timeframes=target_tfs,
        start_date=args.start_date,
        end_date=args.end_date,
        source=args.source,
        alpaca_tail_fill=not args.no_alpaca_tail,
        discover_months=True,
    )
    print(
        json.dumps(
            {
                "mode": args.mode,
                "timeframe_counts": summary.timeframe_counts,
                "raw_bytes": summary.raw_bytes,
                "clean_bytes": summary.clean_bytes,
                "min_event_time": str(summary.min_event_time),
                "max_event_time": str(summary.max_event_time),
                "skipped_resumed": summary.skipped_resumed,
                "alpaca_fallback_calls": summary.alpaca_fallback_calls,
                "empty_items": summary.empty_items,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
