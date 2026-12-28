"""Alpaca Market Data v2 downloader for SIP L1 quotes (best bid/ask) and trades (Task D2).

Design invariants:
- Paper-only credential guard: ALPACA_API_KEY_ID must start with 'PK'; keys are never printed.
- Single-symbol endpoints: `/v2/stocks/{symbol}/quotes` and `/v2/stocks/{symbol}/trades`
  with `feed='sip'`.
- Free SIP recent guard: clamps `end` <= now_utc - 16 minutes to avoid 403 on recent prints.
- Rate limit: <= 2.5 req/s (default 2.4 req/s, safely under Alpaca Basic 200 req/min limit).
- Raw API JSON responses saved untouched as `.jsonl` under `data/raw/d2_alpaca_quotes/`.
- Clean Parquet files written strictly to frozen schemas under `data/clean/d2_alpaca_quotes/`:
  - `order_book.parquet` (`contracts.schemas.ORDER_BOOK_SCHEMA`, level=0 bid & ask rows,
    UTC `time`, `price > 0`, `size >= 0`, `source='alpaca_l1_quotes'`).
  - `trades_series.parquet` (`contracts.schemas.SERIES_SCHEMA`, `trade_price` & `trade_size`,
    `known_time = event_time + known_lag_seconds > event_time`, `source='alpaca_sip_trades'`).
- Crossed (`bp > ap`) and invalid (`price <= 0`, `size < 0`, non-finite) quotes are filtered out.
- Resumable via `src.ingest.common.ResumeState` and disk-guarded via `check_disk_budget`.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import pyarrow.parquet as pq
import yaml

from contracts.calendar import get_xnys
from contracts.schemas import ORDER_BOOK_SCHEMA, SERIES_SCHEMA, coerce_utc_timestamps, write_parquet
from contracts.validators import validate_order_book, validate_series
from src.ingest.common import (
    RateLimitedClient,
    ResumeState,
    check_disk_budget,
    get_env_key,
    log_waiting_for_dom,
)
from src.paths import CONFIGS_DIR, DATA_CLEAN_DIR, DATA_RAW_DIR

SOURCE_NAME = "d2_alpaca_quotes"
ORDER_BOOK_SOURCE = "alpaca_l1_quotes"
TRADES_SOURCE = "alpaca_sip_trades"
ALPACA_DATA_URL = "https://data.alpaca.markets"

DEFAULT_FEED = "sip"
DEFAULT_RPS = 1.8  # <= 1.8 req/s (108 req/min), coordinated with concurrent Alpaca Basic tasks
PAGE_LIMIT = 10000
RECENT_GUARD_MINUTES = 16
MAX_PAGES_PER_WINDOW = 500
TRADING_MINUTES_PER_DAY = 390

NY_TZ = ZoneInfo("America/New_York")

# Deterministic 50-stock universe: SPY + 10 Fat Caps + 39 active cross-sector S&P 500 leaders
# covering all 11 GICS sectors (zero ticker renames in late 2026).
UNIVERSE_50_SYMBOLS: tuple[str, ...] = (
    # Benchmark + 10 Fat Caps (11)
    "SPY",
    "NVDA",
    "GOOGL",
    "META",
    "AVGO",
    "AMZN",
    "MSFT",
    "TSLA",
    "AAPL",
    "MU",
    "AMD",
    # Financials (6)
    "JPM",
    "BAC",
    "V",
    "MA",
    "GS",
    "BRK.B",
    # Health Care (5)
    "LLY",
    "UNH",
    "JNJ",
    "ABBV",
    "MRK",
    # Industrials (4)
    "CAT",
    "GE",
    "UNP",
    "HON",
    # Consumer Staples (4)
    "WMT",
    "COST",
    "PG",
    "KO",
    # Energy (4)
    "XOM",
    "CVX",
    "COP",
    "SLB",
    # Communication Services (2)
    "NFLX",
    "DIS",
    # Consumer Discretionary (3)
    "HD",
    "MCD",
    "NKE",
    # Information Technology (3)
    "ORCL",
    "CRM",
    "CSCO",
    # Utilities (3)
    "NEE",
    "SO",
    "DUK",
    # Real Estate (3)
    "PLD",
    "AMT",
    "EQIX",
    # Materials (2)
    "LIN",
    "FCX",
)

# O2 survival-bucket aligned RTH checkpoint offsets from market open (seconds).
# Produces observations covering buckets <=15s (intra-window), <=60s, <=300s, <=900s, <=3600s, <=14400s.
DEFAULT_O2_CHECKPOINT_OFFSETS_SEC: tuple[int, ...] = (
    300,     # 09:35:00 ET
    355,     # 09:35:55 ET (+55s..+59s <= 60s)
    595,     # 09:39:55 ET (+295s..+299s <= 300s)
    1195,    # 09:49:55 ET (+895s..+899s <= 900s)
    3895,    # 10:34:55 ET (+3595s..+3599s <= 3600s)
    14695,   # 13:34:55 ET (+14395s..+14399s <= 14400s)
    23095,   # 15:54:55 ET (close anchor + full 4h horizon tail for 10:35)
)


@dataclass(frozen=True)
class QuoteSizeEstimate:
    """Projected disk footprint and API pagination time extrapolated from real sample data."""

    probe_symbols: int
    probe_minutes: float
    probe_quotes_count: int
    probe_trades_count: int
    probe_raw_bytes: int
    probe_clean_bytes: int
    target_stocks: int
    target_days: int
    projected_raw_gb: float
    projected_clean_gb: float
    projected_total_gb: float
    estimated_api_requests: int
    estimated_hours_at_rps: float
    within_budget: bool
    free_disk_gb: float
    budget_message: str


@dataclass
class DownloadSummary:
    """Summary statistics from a D2 quotes + trades download run."""

    quote_rows: int = 0
    trade_rows: int = 0
    raw_quotes_filtered: dict[str, int] = field(default_factory=dict)
    symbol_quote_rows: dict[str, int] = field(default_factory=dict)
    symbol_trade_rows: dict[str, int] = field(default_factory=dict)
    raw_bytes: int = 0
    clean_bytes: int = 0
    min_time: pd.Timestamp | None = None
    max_time: pd.Timestamp | None = None
    skipped_resumed: int = 0
    empty_symbols: list[str] = field(default_factory=list)


def load_alpaca_credentials() -> tuple[str, str]:
    """Load and validate paper-only Alpaca credentials from environment / .env."""
    key_id = get_env_key("ALPACA_API_KEY_ID")
    secret = get_env_key("ALPACA_API_SECRET_KEY")
    if not key_id or not secret:
        raise ValueError("Missing ALPACA_API_KEY_ID or ALPACA_API_SECRET_KEY in environment/.env")
    if not key_id.startswith("PK"):
        raise ValueError("ALPACA_API_KEY_ID must be a paper trading key starting with 'PK'")
    return key_id, secret


def load_sample_symbols(assets_yaml: Path | None = None) -> list[str]:
    """Load representative 11-stock subset: SPY + 10 Fat Caps from configs/assets.yaml."""
    cfg_path = assets_yaml or (CONFIGS_DIR / "assets.yaml")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    ordered: list[str] = [cfg["benchmarks"]["sp500"]]
    ordered.extend(cfg["fat_caps"])
    return list(dict.fromkeys(str(s).strip().upper() for s in ordered if str(s).strip()))


def load_50_stock_universe() -> list[str]:
    """Return deterministic 50-stock S&P 500 + SPY cross-sector universe."""
    return list(UNIVERSE_50_SYMBOLS)


def split_balanced_batches(symbols: Sequence[str], batch_size: int = 25) -> list[list[str]]:
    """Split symbols into balanced batches by striding (spreads mega-caps evenly across batches)."""
    syms = list(dict.fromkeys(s.strip().upper() for s in symbols if s.strip()))
    if not syms:
        return []
    n_batches = max(1, int(math.ceil(len(syms) / max(batch_size, 1))))
    return [syms[i::n_batches] for i in range(n_batches)]


def load_symbols_from_file(path: Path) -> list[str]:
    """Load unique equity ticker symbols from a CSV, Parquet, or newline-delimited text file."""
    p = Path(path)
    if p.suffix.lower() == ".parquet":
        df = pd.read_parquet(p)
        col = "symbol" if "symbol" in df.columns else ("asset_id" if "asset_id" in df.columns else df.columns[0])
        vals = df[col].dropna().astype(str).tolist()
    elif p.suffix.lower() == ".csv":
        df = pd.read_csv(p)
        col = "symbol" if "symbol" in df.columns else ("asset_id" if "asset_id" in df.columns else df.columns[0])
        vals = df[col].dropna().astype(str).tolist()
    else:
        vals = [line.strip() for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    return list(dict.fromkeys(v.strip().upper() for v in vals if v.strip()))


def _parse_utc(ts_str: str) -> pd.Timestamp:
    ts = pd.Timestamp(ts_str)
    if pd.isna(ts):
        raise ValueError(f"Unparseable timestamp: {ts_str!r}")
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def _to_iso_utc(ts: date | datetime | pd.Timestamp | str, *, is_end: bool = False) -> datetime:
    if isinstance(ts, pd.Timestamp):
        dt = ts.tz_localize("UTC").to_pydatetime() if ts.tzinfo is None else ts.tz_convert("UTC").to_pydatetime()
        return dt
    if isinstance(ts, datetime):
        return ts.astimezone(UTC) if ts.tzinfo else ts.replace(tzinfo=UTC)
    if isinstance(ts, date):
        if is_end:
            return datetime(ts.year, ts.month, ts.day, 23, 59, 59, tzinfo=NY_TZ).astimezone(UTC)
        return datetime(ts.year, ts.month, ts.day, 0, 0, 0, tzinfo=UTC)
    parsed = pd.Timestamp(str(ts))
    if parsed.tzinfo is None and len(str(ts).strip()) <= 10:
        if is_end:
            return datetime(parsed.year, parsed.month, parsed.day, 23, 59, 59, tzinfo=NY_TZ).astimezone(UTC)
        return datetime(parsed.year, parsed.month, parsed.day, 0, 0, 0, tzinfo=UTC)
    if parsed.tzinfo is None:
        return parsed.tz_localize("UTC").to_pydatetime()
    return parsed.tz_convert("UTC").to_pydatetime()


def _format_rfc3339(dt: datetime) -> str:
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _empty_order_book_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "asset_id": pd.Series(dtype="object"),
            "time": pd.Series(dtype="datetime64[ns, UTC]"),
            "side": pd.Series(dtype="object"),
            "level": pd.Series(dtype="int32"),
            "price": pd.Series(dtype="float64"),
            "size": pd.Series(dtype="float64"),
            "source": pd.Series(dtype="object"),
        }
    )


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


def filter_quotes(
    raw_quotes: Sequence[dict[str, Any]],
    *,
    drop_locked: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Filter raw Alpaca quotes, removing crossed (bp > ap) and invalid (<=0 price, <0 size) records."""
    stats = {
        "total": 0,
        "kept": 0,
        "dropped_bad_time": 0,
        "dropped_invalid_price": 0,
        "dropped_invalid_size": 0,
        "dropped_crossed": 0,
        "dropped_locked": 0,
    }
    valid: list[dict[str, Any]] = []
    for q in raw_quotes:
        stats["total"] += 1
        t_raw = q.get("t")
        if not t_raw:
            stats["dropped_bad_time"] += 1
            continue
        try:
            _parse_utc(str(t_raw))
        except Exception:
            stats["dropped_bad_time"] += 1
            continue

        bp_raw, ap_raw = q.get("bp"), q.get("ap")
        bs_raw, as_raw = q.get("bs"), q.get("as")
        if bp_raw is None or ap_raw is None:
            stats["dropped_invalid_price"] += 1
            continue
        try:
            bp = float(bp_raw)
            ap = float(ap_raw)
        except (TypeError, ValueError):
            stats["dropped_invalid_price"] += 1
            continue
        if not (math.isfinite(bp) and math.isfinite(ap) and bp > 0.0 and ap > 0.0):
            stats["dropped_invalid_price"] += 1
            continue

        if bs_raw is None or as_raw is None:
            stats["dropped_invalid_size"] += 1
            continue
        try:
            bs = float(bs_raw)
            a_s = float(as_raw)
        except (TypeError, ValueError):
            stats["dropped_invalid_size"] += 1
            continue
        if not (math.isfinite(bs) and math.isfinite(a_s) and bs >= 0.0 and a_s >= 0.0):
            stats["dropped_invalid_size"] += 1
            continue

        if bp > ap:
            stats["dropped_crossed"] += 1
            continue
        if drop_locked and bp == ap:
            stats["dropped_locked"] += 1
            continue

        stats["kept"] += 1
        valid.append(q)
    return valid, stats


def normalize_quotes_to_order_book(
    symbol: str,
    raw_quotes: Sequence[dict[str, Any]],
    *,
    source: str = ORDER_BOOK_SOURCE,
    drop_locked: bool = False,
    stats_out: dict[str, int] | None = None,
) -> pd.DataFrame:
    """Convert raw Alpaca L1 quotes to a validated ORDER_BOOK_SCHEMA DataFrame (level=0 bid & ask)."""
    valid_quotes, stats = filter_quotes(raw_quotes, drop_locked=drop_locked)
    if stats_out is not None:
        for k, v in stats.items():
            stats_out[k] = stats_out.get(k, 0) + v

    if not valid_quotes:
        return _empty_order_book_df()

    sym = symbol.strip().upper()
    rows: list[dict[str, Any]] = []
    for q in valid_quotes:
        ts = _parse_utc(str(q["t"]))
        bp = float(q["bp"])
        bs = float(q["bs"])
        ap = float(q["ap"])
        a_s = float(q["as"])
        rows.append(
            {
                "asset_id": sym,
                "time": ts,
                "side": "bid",
                "level": 0,
                "price": bp,
                "size": bs,
                "source": source,
            }
        )
        rows.append(
            {
                "asset_id": sym,
                "time": ts,
                "side": "ask",
                "level": 0,
                "price": ap,
                "size": a_s,
                "source": source,
            }
        )

    df = pd.DataFrame(rows)
    df = coerce_utc_timestamps(df, ("time",))
    df["level"] = df["level"].astype("int32")
    df["price"] = df["price"].astype("float64")
    df["size"] = df["size"].astype("float64")
    df = (
        df.sort_values(["time", "side"])
        .drop_duplicates(subset=["asset_id", "time", "side", "level"], keep="last")
        .reset_index(drop=True)
    )
    validate_order_book(df)
    return df


def _parse_valid_trade(tr: dict[str, Any]) -> tuple[pd.Timestamp, float, float] | None:
    """Parse and validate a raw Alpaca trade record; returns None if invalid."""
    t_raw, p_raw, s_raw = tr.get("t"), tr.get("p"), tr.get("s")
    if not t_raw or p_raw is None or s_raw is None:
        return None
    try:
        ts = _parse_utc(str(t_raw))
        price = float(p_raw)
        size = float(s_raw)
    except Exception:
        return None
    if not (math.isfinite(price) and math.isfinite(size) and price > 0.0 and size >= 0.0):
        return None
    return ts, price, size


def normalize_trades_to_series(
    symbol: str,
    raw_trades: Sequence[dict[str, Any]],
    *,
    source: str = TRADES_SOURCE,
    known_lag_seconds: float = 1.0,
) -> pd.DataFrame:
    """Convert raw Alpaca trades to a validated SERIES_SCHEMA DataFrame.

    Aggregates multiple prints at the identical nanosecond timestamp (VWAP price, summed size)
    and enforces strict causality: `known_time = event_time + known_lag_seconds > event_time`.
    """
    if known_lag_seconds <= 0:
        raise ValueError("known_lag_seconds must be strictly > 0 so known_time never equals event_time.")
    if not raw_trades:
        return _empty_series_df()

    sym = symbol.strip().upper()
    buckets: dict[pd.Timestamp, tuple[float, float, float]] = {}
    for tr in raw_trades:
        parsed = _parse_valid_trade(tr)
        if parsed is None:
            continue
        ts, price, size = parsed
        prev_px_sz, prev_sz, _ = buckets.get(ts, (0.0, 0.0, price))
        buckets[ts] = (prev_px_sz + price * size, prev_sz + size, price)

    if not buckets:
        return _empty_series_df()

    lag = pd.Timedelta(seconds=known_lag_seconds)
    rows: list[dict[str, Any]] = []
    for ts in sorted(buckets):
        px_sz, tot_sz, last_px = buckets[ts]
        agg_px = (px_sz / tot_sz) if tot_sz > 0.0 else last_px
        kt = ts + lag
        rows.append(
            {
                "asset_id": sym,
                "event_time": ts,
                "known_time": kt,
                "field": "trade_price",
                "value": float(agg_px),
                "source": source,
            }
        )
        rows.append(
            {
                "asset_id": sym,
                "event_time": ts,
                "known_time": kt,
                "field": "trade_size",
                "value": float(tot_sz),
                "source": source,
            }
        )

    df = pd.DataFrame(rows)
    df = coerce_utc_timestamps(df, ("event_time", "known_time"))
    df = (
        df.sort_values(["event_time", "field"])
        .drop_duplicates(subset=["asset_id", "field", "event_time"], keep="last")
        .reset_index(drop=True)
    )
    validate_series(df, allow_nan_values=False)
    return df


class AlpacaQuotesClient:
    """Rate-limited Alpaca v2 single-symbol Stock Quotes & Trades client (SIP-guarded)."""

    def __init__(
        self,
        key_id: str,
        secret: str,
        *,
        data_url: str = ALPACA_DATA_URL,
        rps: float = DEFAULT_RPS,
        http_client: Any | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if not key_id.startswith("PK"):
            raise ValueError("Alpaca key must be a paper key starting with 'PK'")
        if rps > 2.5:
            raise ValueError("rps must be <= 2.5 to respect Task D2 rate-limit ceiling")
        self.data_url = data_url.rstrip("/")
        self._headers = {"APCA-API-KEY-ID": key_id, "APCA-API-SECRET-KEY": secret}
        self._clock = clock or (lambda: datetime.now(UTC))
        self._owns_client = http_client is None
        self._client = http_client or RateLimitedClient(rps=rps, headers=self._headers)

    def close(self) -> None:
        if self._owns_client and hasattr(self._client, "close"):
            self._client.close()

    def __enter__(self) -> "AlpacaQuotesClient":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def clamped_end_utc(self, end: date | datetime | pd.Timestamp | str | None) -> str:
        """Clamp end timestamp to at least 16 minutes before now (free SIP delay guard)."""
        guard = self._clock() - timedelta(minutes=RECENT_GUARD_MINUTES)
        if end is not None:
            stop = _to_iso_utc(end, is_end=True)
            guard = min(guard, stop)
        return _format_rfc3339(guard)

    def _fetch_endpoint(
        self,
        endpoint: str,
        list_key: str,
        symbol: str,
        start: date | datetime | pd.Timestamp | str,
        end: date | datetime | pd.Timestamp | str | None = None,
        *,
        feed: str = DEFAULT_FEED,
        limit: int = PAGE_LIMIT,
        sort: str = "asc",
        max_pages: int = MAX_PAGES_PER_WINDOW,
        single_page: bool = False,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        sym = symbol.strip().upper()
        start_dt = _to_iso_utc(start, is_end=False)
        end_iso = self.clamped_end_utc(end)
        end_dt = _to_iso_utc(end_iso, is_end=True)
        if start_dt >= end_dt:
            return [], []

        url = f"{self.data_url}/v2/stocks/{sym}/{endpoint}"
        items: list[dict[str, Any]] = []
        raw_pages: list[str] = []
        token: str | None = None
        seen_tokens: set[str] = set()

        for _ in range(max_pages):
            params: dict[str, Any] = {
                "start": _format_rfc3339(start_dt),
                "end": end_iso,
                "feed": feed,
                "limit": limit,
                "sort": sort,
            }
            if token:
                params["page_token"] = token
            resp = self._client.get(url, params=params, headers=self._headers)
            resp.raise_for_status()
            raw_pages.append(resp.text)
            payload = resp.json()
            page_items = payload.get(list_key) or []
            items.extend(page_items)

            if single_page:
                return items, raw_pages

            next_token = payload.get("next_page_token")
            if not next_token:
                return items, raw_pages
            if next_token in seen_tokens:
                raise RuntimeError(f"Repeated Alpaca page_token for {sym}/{endpoint}")
            seen_tokens.add(next_token)
            token = next_token

        raise RuntimeError(f"Exceeded max_pages={max_pages} fetching {sym}/{endpoint}")

    def fetch_symbol_quotes(
        self,
        symbol: str,
        start: date | datetime | pd.Timestamp | str,
        end: date | datetime | pd.Timestamp | str | None = None,
        *,
        feed: str = DEFAULT_FEED,
        limit: int = PAGE_LIMIT,
        sort: str = "asc",
        max_pages: int = MAX_PAGES_PER_WINDOW,
        single_page: bool = False,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """Fetch quotes from `/v2/stocks/{symbol}/quotes`."""
        return self._fetch_endpoint(
            "quotes",
            "quotes",
            symbol,
            start,
            end,
            feed=feed,
            limit=limit,
            sort=sort,
            max_pages=max_pages,
            single_page=single_page,
        )

    def fetch_symbol_trades(
        self,
        symbol: str,
        start: date | datetime | pd.Timestamp | str,
        end: date | datetime | pd.Timestamp | str | None = None,
        *,
        feed: str = DEFAULT_FEED,
        limit: int = PAGE_LIMIT,
        sort: str = "asc",
        max_pages: int = MAX_PAGES_PER_WINDOW,
        single_page: bool = False,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """Fetch trades from `/v2/stocks/{symbol}/trades`."""
        return self._fetch_endpoint(
            "trades",
            "trades",
            symbol,
            start,
            end,
            feed=feed,
            limit=limit,
            sort=sort,
            max_pages=max_pages,
            single_page=single_page,
        )

    def _fetch_multi_endpoint(
        self,
        endpoint: str,
        map_key: str,
        symbols: Sequence[str],
        start: date | datetime | pd.Timestamp | str,
        end: date | datetime | pd.Timestamp | str | None = None,
        *,
        feed: str = DEFAULT_FEED,
        limit: int = PAGE_LIMIT,
        sort: str = "asc",
        max_pages: int = 20,
    ) -> tuple[dict[str, list[dict[str, Any]]], list[str]]:
        clean_syms = [s.strip().upper().replace("-", ".") for s in symbols if s.strip()]
        if not clean_syms:
            return {}, []
        start_dt = _to_iso_utc(start, is_end=False)
        end_iso = self.clamped_end_utc(end)
        end_dt = _to_iso_utc(end_iso, is_end=True)
        if start_dt >= end_dt:
            return {}, []

        url = f"{self.data_url}/v2/stocks/{endpoint}"
        joined = ",".join(clean_syms)
        by_sym: dict[str, list[dict[str, Any]]] = {s: [] for s in clean_syms}
        raw_pages: list[str] = []
        token: str | None = None
        seen_tokens: set[str] = set()

        for _ in range(max_pages):
            params: dict[str, Any] = {
                "symbols": joined,
                "start": _format_rfc3339(start_dt),
                "end": end_iso,
                "feed": feed,
                "limit": limit,
                "sort": sort,
            }
            if token:
                params["page_token"] = token
            resp = self._client.get(url, params=params, headers=self._headers)
            resp.raise_for_status()
            raw_pages.append(resp.text)
            payload = resp.json()
            data_map = payload.get(map_key) or {}
            for sym, items in data_map.items():
                by_sym.setdefault(sym.strip().upper(), []).extend(items or [])

            next_token = payload.get("next_page_token")
            if not next_token:
                return by_sym, raw_pages
            if next_token in seen_tokens:
                raise RuntimeError(f"Repeated Alpaca page_token for multi/{endpoint}")
            seen_tokens.add(next_token)
            token = next_token

        return by_sym, raw_pages

    def fetch_multi_symbol_quotes(
        self,
        symbols: Sequence[str],
        start: date | datetime | pd.Timestamp | str,
        end: date | datetime | pd.Timestamp | str | None = None,
        *,
        feed: str = DEFAULT_FEED,
        limit: int = PAGE_LIMIT,
        sort: str = "asc",
        max_pages: int = 20,
    ) -> tuple[dict[str, list[dict[str, Any]]], list[str]]:
        """Fetch quotes for multiple active symbols via `/v2/stocks/quotes`."""
        return self._fetch_multi_endpoint(
            "quotes",
            "quotes",
            symbols,
            start,
            end,
            feed=feed,
            limit=limit,
            sort=sort,
            max_pages=max_pages,
        )

    def fetch_multi_symbol_trades(
        self,
        symbols: Sequence[str],
        start: date | datetime | pd.Timestamp | str,
        end: date | datetime | pd.Timestamp | str | None = None,
        *,
        feed: str = DEFAULT_FEED,
        limit: int = PAGE_LIMIT,
        sort: str = "asc",
        max_pages: int = 20,
    ) -> tuple[dict[str, list[dict[str, Any]]], list[str]]:
        """Fetch trades for multiple active symbols via `/v2/stocks/trades`."""
        return self._fetch_multi_endpoint(
            "trades",
            "trades",
            symbols,
            start,
            end,
            feed=feed,
            limit=limit,
            sort=sort,
            max_pages=max_pages,
        )


def build_rth_snapshot_windows(
    start_date: str | date,
    end_date: str | date,
    *,
    interval_minutes: int = 60,
    lookback_seconds: int = 120,
    clock: Callable[[], datetime] | None = None,
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Build XNYS regular-trading-hours snapshot windows [(win_start, win_end), ...]."""
    cal = get_xnys()
    s0 = pd.Timestamp(start_date).date().isoformat()
    s1 = pd.Timestamp(end_date).date().isoformat()
    sessions = cal.sessions_in_range(s0, s1)
    now_utc = pd.Timestamp((clock or (lambda: datetime.now(UTC)))())
    if now_utc.tzinfo is None:
        now_utc = now_utc.tz_localize("UTC")
    else:
        now_utc = now_utc.tz_convert("UTC")
    guard = now_utc - pd.Timedelta(minutes=RECENT_GUARD_MINUTES)

    windows: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    lb = pd.Timedelta(seconds=lookback_seconds)
    step = pd.Timedelta(minutes=interval_minutes)

    for sess in sessions:
        s_open = pd.Timestamp(cal.session_open(sess)).tz_convert("UTC")
        s_close = pd.Timestamp(cal.session_close(sess)).tz_convert("UTC")
        first_t = s_open + pd.Timedelta(minutes=5)
        last_t = s_close - pd.Timedelta(minutes=1)
        if first_t > last_t:
            continue

        grid: list[pd.Timestamp] = []
        cur = first_t
        while cur < last_t:
            grid.append(cur)
            cur = cur + step
        if not grid or grid[-1] < last_t:
            grid.append(last_t)

        for t_end in grid:
            eff_end = min(t_end, guard)
            if eff_end <= s_open:
                continue
            windows.append((eff_end - lb, eff_end))
    return windows


def _write_raw_jsonl(raw_path: Path, raw_pages: Sequence[str]) -> int:
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = raw_path.with_suffix(raw_path.suffix + ".tmp")
    content = "\n".join(page.rstrip("\r\n") for page in raw_pages) + ("\n" if raw_pages else "")
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(raw_path)
    return raw_path.stat().st_size


def _write_empty_parquet(path: Path, table_name: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    schema = ORDER_BOOK_SCHEMA if table_name == "order_book" else SERIES_SCHEMA
    tmp = path.with_suffix(".parquet.tmp")
    pq.write_table(schema.empty_table(), tmp, compression="zstd")
    tmp.replace(path)


def estimate_quotes_footprint(
    *,
    probe_raw_bytes: int,
    probe_clean_bytes: int,
    probe_quotes_count: int,
    probe_trades_count: int,
    probe_symbols: int,
    probe_minutes: float,
    target_stocks: int = 50,
    target_days: int = 60,
    rps: float = DEFAULT_RPS,
    data_dir: Path | None = None,
) -> QuoteSizeEstimate:
    """Extrapolate raw/clean disk size and API pagination duration for target_stocks x target_days."""
    eff_syms = max(probe_symbols, 1)
    eff_mins = max(probe_minutes, 0.1)
    target_mins_total = target_stocks * target_days * TRADING_MINUTES_PER_DAY
    probe_mins_total = eff_syms * eff_mins
    scale = target_mins_total / probe_mins_total

    proj_raw_gb = (probe_raw_bytes * scale) / (1024**3)
    proj_clean_gb = (probe_clean_bytes * scale) / (1024**3)
    proj_total_gb = proj_raw_gb + proj_clean_gb

    # Estimate API pages at 10,000 items/page across quotes + trades separately
    quotes_per_min = probe_quotes_count / probe_mins_total
    trades_per_min = probe_trades_count / probe_mins_total
    est_quote_pages = max(1, int(math.ceil((quotes_per_min * TRADING_MINUTES_PER_DAY) / PAGE_LIMIT))) * target_stocks * target_days
    est_trade_pages = max(1, int(math.ceil((trades_per_min * TRADING_MINUTES_PER_DAY) / PAGE_LIMIT))) * target_stocks * target_days
    est_requests = est_quote_pages + est_trade_pages
    est_hours = est_requests / max(rps, 0.1) / 3600.0

    ok, free_gb, msg = check_disk_budget(proj_total_gb, data_dir=data_dir)
    return QuoteSizeEstimate(
        probe_symbols=probe_symbols,
        probe_minutes=probe_minutes,
        probe_quotes_count=probe_quotes_count,
        probe_trades_count=probe_trades_count,
        probe_raw_bytes=probe_raw_bytes,
        probe_clean_bytes=probe_clean_bytes,
        target_stocks=target_stocks,
        target_days=target_days,
        projected_raw_gb=proj_raw_gb,
        projected_clean_gb=proj_clean_gb,
        projected_total_gb=proj_total_gb,
        estimated_api_requests=est_requests,
        estimated_hours_at_rps=est_hours,
        within_budget=ok,
        free_disk_gb=free_gb,
        budget_message=msg,
    )


def run_density_probe(
    *,
    symbols: Sequence[str],
    probe_start: str,
    probe_end: str,
    raw_dir: Path | None = None,
    clean_dir: Path | None = None,
    rps: float = DEFAULT_RPS,
    client: AlpacaQuotesClient | None = None,
) -> dict[str, Any]:
    """Fetch complete paginated quotes & trades over a short probe window (e.g., 1 min) to measure raw density."""
    raw_root = (raw_dir or (DATA_RAW_DIR / SOURCE_NAME)) / "probe"
    clean_root = (clean_dir or (DATA_CLEAN_DIR / SOURCE_NAME)) / "probe"
    raw_root.mkdir(parents=True, exist_ok=True)
    clean_root.mkdir(parents=True, exist_ok=True)

    owns_client = client is None
    if client is None:
        key_id, secret = load_alpaca_credentials()
        client = AlpacaQuotesClient(key_id, secret, rps=rps)

    total_q = 0
    total_t = 0
    raw_bytes = 0
    ob_parts: list[pd.DataFrame] = []
    tr_parts: list[pd.DataFrame] = []

    try:
        for raw_sym in symbols:
            sym = raw_sym.strip().upper()
            q_items, q_pages = client.fetch_symbol_quotes(sym, probe_start, probe_end, sort="asc")
            t_items, t_pages = client.fetch_symbol_trades(sym, probe_start, probe_end, sort="asc")
            total_q += len(q_items)
            total_t += len(t_items)
            raw_bytes += _write_raw_jsonl(raw_root / f"{sym}_quotes_probe.jsonl", q_pages)
            raw_bytes += _write_raw_jsonl(raw_root / f"{sym}_trades_probe.jsonl", t_pages)

            ob_df = normalize_quotes_to_order_book(sym, q_items)
            tr_df = normalize_trades_to_series(sym, t_items)
            if not ob_df.empty:
                ob_parts.append(ob_df)
            if not tr_df.empty:
                tr_parts.append(tr_df)
    finally:
        if owns_client:
            client.close()

    clean_bytes = 0
    ob_all = pd.concat(ob_parts, ignore_index=True) if ob_parts else _empty_order_book_df()
    tr_all = pd.concat(tr_parts, ignore_index=True) if tr_parts else _empty_series_df()
    ob_probe_path = clean_root / "probe_order_book.parquet"
    tr_probe_path = clean_root / "probe_trades_series.parquet"
    if not ob_all.empty:
        write_parquet(ob_all, ob_probe_path, "order_book")
        validate_order_book(ob_all)
        clean_bytes += ob_probe_path.stat().st_size
    if not tr_all.empty:
        write_parquet(tr_all, tr_probe_path, "series")
        validate_series(tr_all, allow_nan_values=False)
        clean_bytes += tr_probe_path.stat().st_size

    t0 = _parse_utc(probe_start)
    t1 = _parse_utc(probe_end)
    probe_minutes = max((t1 - t0).total_seconds() / 60.0, 0.1)

    return {
        "symbols": [s.strip().upper() for s in symbols],
        "probe_start": probe_start,
        "probe_end": probe_end,
        "probe_minutes": probe_minutes,
        "quotes_count": total_q,
        "trades_count": total_t,
        "raw_bytes": raw_bytes,
        "clean_bytes": clean_bytes,
    }


def run_download(
    *,
    symbols: Sequence[str],
    start_date: str,
    end_date: str | None = None,
    mode: str = "sample",
    snapshot_minutes: int = 60,
    snapshot_lookback_seconds: int = 120,
    snapshot_limit: int = 5,
    drop_locked: bool = False,
    known_lag_seconds: float = 1.0,
    raw_dir: Path | None = None,
    clean_dir: Path | None = None,
    resume_file: Path | None = None,
    feed: str = DEFAULT_FEED,
    rps: float = DEFAULT_RPS,
    client: AlpacaQuotesClient | None = None,
) -> DownloadSummary:
    """Resumably download Alpaca SIP quotes & trades, writing raw JSONL and validated Parquet."""
    raw_root = raw_dir or (DATA_RAW_DIR / SOURCE_NAME)
    clean_root = clean_dir or (DATA_CLEAN_DIR / SOURCE_NAME)
    quotes_raw_dir = raw_root / "quotes"
    trades_raw_dir = raw_root / "trades"
    shards_dir = clean_root / "shards"
    for d in (quotes_raw_dir, trades_raw_dir, shards_dir):
        d.mkdir(parents=True, exist_ok=True)

    end_tag = end_date or datetime.now(UTC).date().isoformat()
    state_path = resume_file or (raw_root / f"resume_{mode}_{start_date}_{end_tag}.json")
    state = ResumeState(state_path)
    summary = DownloadSummary()

    owns_client = client is None
    if client is None:
        key_id, secret = load_alpaca_credentials()
        client = AlpacaQuotesClient(key_id, secret, rps=rps)

    clock = getattr(client, "_clock", None)
    snapshot_windows: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    if mode == "sample" or snapshot_minutes > 0:
        snapshot_windows = build_rth_snapshot_windows(
            start_date,
            end_tag,
            interval_minutes=max(snapshot_minutes, 1),
            lookback_seconds=snapshot_lookback_seconds,
            clock=clock,
        )

    ob_frames: list[pd.DataFrame] = []
    tr_frames: list[pd.DataFrame] = []

    try:
        for raw_sym in symbols:
            sym = raw_sym.strip().upper()
            item_key = f"{sym}:{mode}:{snapshot_minutes}:{start_date}:{end_tag}"
            q_raw_path = quotes_raw_dir / f"{sym}_{start_date}_{end_tag}.jsonl"
            t_raw_path = trades_raw_dir / f"{sym}_{start_date}_{end_tag}.jsonl"
            ob_shard_path = shards_dir / f"{sym}_order_book.parquet"
            tr_shard_path = shards_dir / f"{sym}_trades_series.parquet"

            if (
                state.is_done(item_key)
                and q_raw_path.is_file()
                and t_raw_path.is_file()
                and ob_shard_path.is_file()
                and tr_shard_path.is_file()
            ):
                summary.skipped_resumed += 1
                summary.raw_bytes += q_raw_path.stat().st_size + t_raw_path.stat().st_size
                ob_df = pd.read_parquet(ob_shard_path)
                tr_df = pd.read_parquet(tr_shard_path)
                if not ob_df.empty:
                    ob_df = coerce_utc_timestamps(ob_df, ("time",))
                    ob_frames.append(ob_df)
                if not tr_df.empty:
                    tr_df = coerce_utc_timestamps(tr_df, ("event_time", "known_time"))
                    tr_frames.append(tr_df)
                summary.symbol_quote_rows[sym] = len(ob_df)
                summary.symbol_trade_rows[sym] = len(tr_df)
                continue

            q_items_all: list[dict[str, Any]] = []
            q_pages_all: list[str] = []
            t_items_all: list[dict[str, Any]] = []
            t_pages_all: list[str] = []

            if mode == "sample" or snapshot_minutes > 0:
                for win_start, win_end in snapshot_windows:
                    qs, qp = client.fetch_symbol_quotes(
                        sym,
                        win_start,
                        win_end,
                        feed=feed,
                        limit=snapshot_limit,
                        sort="desc",
                        single_page=True,
                    )
                    q_pages_all.extend(qp)
                    # Keep latest valid quote from this snapshot window
                    valid_qs, _ = filter_quotes(qs, drop_locked=drop_locked)
                    if valid_qs:
                        q_items_all.append(valid_qs[0])
                    elif qs:
                        # Still pass raw quotes to normalize_quotes_to_order_book so stats record drops
                        q_items_all.append(qs[0])

                    ts, tp = client.fetch_symbol_trades(
                        sym,
                        win_start,
                        win_end,
                        feed=feed,
                        limit=snapshot_limit,
                        sort="desc",
                        single_page=True,
                    )
                    t_pages_all.extend(tp)
                    valid_ts = [tr for tr in ts if _parse_valid_trade(tr) is not None]
                    if valid_ts:
                        t_items_all.append(valid_ts[0])
            else:
                q_items_all, q_pages_all = client.fetch_symbol_quotes(
                    sym,
                    start_date,
                    end_date,
                    feed=feed,
                    sort="asc",
                )
                t_items_all, t_pages_all = client.fetch_symbol_trades(
                    sym,
                    start_date,
                    end_date,
                    feed=feed,
                    sort="asc",
                )

            summary.raw_bytes += _write_raw_jsonl(q_raw_path, q_pages_all)
            summary.raw_bytes += _write_raw_jsonl(t_raw_path, t_pages_all)

            ob_df = normalize_quotes_to_order_book(
                sym,
                q_items_all,
                drop_locked=drop_locked,
                stats_out=summary.raw_quotes_filtered,
            )
            tr_df = normalize_trades_to_series(
                sym,
                t_items_all,
                known_lag_seconds=known_lag_seconds,
            )

            if ob_df.empty:
                _write_empty_parquet(ob_shard_path, "order_book")
            else:
                tmp_ob = ob_shard_path.with_suffix(".parquet.tmp")
                write_parquet(ob_df, tmp_ob, "order_book")
                tmp_ob.replace(ob_shard_path)
                ob_frames.append(ob_df)

            if tr_df.empty:
                _write_empty_parquet(tr_shard_path, "series")
            else:
                tmp_tr = tr_shard_path.with_suffix(".parquet.tmp")
                write_parquet(tr_df, tmp_tr, "series")
                tmp_tr.replace(tr_shard_path)
                tr_frames.append(tr_df)

            if ob_df.empty and tr_df.empty:
                summary.empty_symbols.append(sym)

            summary.symbol_quote_rows[sym] = len(ob_df)
            summary.symbol_trade_rows[sym] = len(tr_df)
            state.mark_done(item_key)
    finally:
        if owns_client:
            client.close()

    ob_out_path = clean_root / "order_book.parquet"
    tr_out_path = clean_root / "trades_series.parquet"

    if ob_frames:
        ob_all = (
            pd.concat(ob_frames, ignore_index=True)
            .sort_values(["asset_id", "time", "side"])
            .drop_duplicates(subset=["asset_id", "time", "side", "level"], keep="last")
            .reset_index(drop=True)
        )
        tmp_ob = ob_out_path.with_suffix(".parquet.tmp")
        write_parquet(ob_all, tmp_ob, "order_book")
        tmp_ob.replace(ob_out_path)
        validate_order_book(ob_all)
        summary.quote_rows = len(ob_all)
        s_min, s_max = ob_all["time"].min(), ob_all["time"].max()
        summary.min_time = s_min if summary.min_time is None else min(summary.min_time, s_min)
        summary.max_time = s_max if summary.max_time is None else max(summary.max_time, s_max)
    else:
        _write_empty_parquet(ob_out_path, "order_book")

    if tr_frames:
        tr_all = (
            pd.concat(tr_frames, ignore_index=True)
            .sort_values(["asset_id", "event_time", "field"])
            .drop_duplicates(subset=["asset_id", "field", "event_time"], keep="last")
            .reset_index(drop=True)
        )
        tmp_tr = tr_out_path.with_suffix(".parquet.tmp")
        write_parquet(tr_all, tmp_tr, "series")
        tmp_tr.replace(tr_out_path)
        validate_series(tr_all, allow_nan_values=False)
        summary.trade_rows = len(tr_all)
        s_min, s_max = tr_all["event_time"].min(), tr_all["event_time"].max()
        summary.min_time = s_min if summary.min_time is None else min(summary.min_time, s_min)
        summary.max_time = s_max if summary.max_time is None else max(summary.max_time, s_max)
    else:
        _write_empty_parquet(tr_out_path, "series")

    summary.clean_bytes = ob_out_path.stat().st_size + tr_out_path.stat().st_size
    return summary


def build_o2_session_windows(
    start_date: str | date,
    end_date: str | date,
    *,
    checkpoint_offsets_sec: Sequence[int] = DEFAULT_O2_CHECKPOINT_OFFSETS_SEC,
    window_seconds: int = 4,
    clock: Callable[[], datetime] | None = None,
) -> dict[str, list[tuple[pd.Timestamp, pd.Timestamp]]]:
    """Build per-session RTH snapshot windows aligned to O2 fill-survival time buckets."""
    cal = get_xnys()
    s0 = pd.Timestamp(start_date).date().isoformat()
    s1 = pd.Timestamp(end_date).date().isoformat()
    sessions = cal.sessions_in_range(s0, s1)
    now_utc = pd.Timestamp((clock or (lambda: datetime.now(UTC)))())
    now_utc = now_utc.tz_localize("UTC") if now_utc.tzinfo is None else now_utc.tz_convert("UTC")
    guard = now_utc - pd.Timedelta(minutes=RECENT_GUARD_MINUTES)
    win_td = pd.Timedelta(seconds=max(window_seconds, 1))

    by_day: dict[str, list[tuple[pd.Timestamp, pd.Timestamp]]] = {}
    for sess in sessions:
        day_str = pd.Timestamp(sess).date().isoformat()
        s_open = pd.Timestamp(cal.session_open(sess)).tz_convert("UTC")
        s_close = pd.Timestamp(cal.session_close(sess)).tz_convert("UTC")
        cutoff = min(s_close - pd.Timedelta(minutes=1), guard)
        windows: list[tuple[pd.Timestamp, pd.Timestamp]] = []
        for off in checkpoint_offsets_sec:
            w_start = s_open + pd.Timedelta(seconds=int(off))
            w_end = min(w_start + win_td, cutoff)
            if w_start < w_end:
                windows.append((w_start, w_end))
        # On early-close sessions (e.g., 13:00 ET), ensure a close-anchor checkpoint is included.
        close_anchor = s_close - pd.Timedelta(minutes=5)
        if close_anchor > s_open and (not windows or close_anchor > windows[-1][1] + pd.Timedelta(minutes=10)):
            w_end = min(close_anchor + win_td, cutoff)
            if close_anchor < w_end:
                windows.append((close_anchor, w_end))
        if windows:
            by_day[day_str] = windows
    return by_day


def _subsample_window_quotes(valid_quotes: Sequence[dict[str, Any]], max_items: int) -> list[dict[str, Any]]:
    """Keep up to `max_items` evenly spaced quotes (always retaining first and last) per window."""
    n = len(valid_quotes)
    if n <= max_items or max_items <= 0:
        return list(valid_quotes)
    if max_items == 1:
        return [valid_quotes[-1]]
    indices = sorted({int(round(i * (n - 1) / (max_items - 1))) for i in range(max_items)})
    return [valid_quotes[i] for i in indices]


def _subsample_window_trades(raw_trades: Sequence[dict[str, Any]], max_items: int) -> list[dict[str, Any]]:
    """Keep up to `max_items` valid trades per window, always preserving first, last, min-price, and max-price."""
    valid = [(tr, parsed) for tr in raw_trades if (parsed := _parse_valid_trade(tr)) is not None]
    n = len(valid)
    if n <= max_items or max_items <= 0:
        return [tr for tr, _ in valid]
    if max_items == 1:
        return [valid[-1][0]]
    min_idx = min(range(n), key=lambda i: valid[i][1][1])
    max_idx = max(range(n), key=lambda i: valid[i][1][1])
    keep: set[int] = {0, n - 1, min_idx, max_idx}
    step_count = max_items
    for i in range(step_count):
        if len(keep) >= max_items:
            break
        keep.add(int(round(i * (n - 1) / max(step_count - 1, 1))))
    return [valid[i][0] for i in sorted(keep)[:max_items]]


def run_batched_snapshot_backfill(
    *,
    symbols: Sequence[str],
    start_date: str,
    end_date: str,
    batch_size: int = 25,
    window_seconds: int = 4,
    max_quotes_per_window: int = 4,
    max_trades_per_window: int = 10,
    drop_locked: bool = True,
    known_lag_seconds: float = 1.0,
    raw_dir: Path | None = None,
    clean_dir: Path | None = None,
    resume_file: Path | None = None,
    feed: str = DEFAULT_FEED,
    rps: float = DEFAULT_RPS,
    progress_every: int = 5,
    client: AlpacaQuotesClient | None = None,
) -> DownloadSummary:
    """Resumably backfill multi-symbol O2-aligned RTH L1 quote & trade snapshots across N sessions."""
    raw_root = raw_dir or (DATA_RAW_DIR / SOURCE_NAME)
    clean_root = clean_dir or (DATA_CLEAN_DIR / SOURCE_NAME)
    sess_raw_dir = raw_root / "sessions"
    sess_clean_dir = clean_root / "session_shards"
    for d in (sess_raw_dir, sess_clean_dir):
        d.mkdir(parents=True, exist_ok=True)

    state_path = resume_file or (raw_root / f"resume_batched_{len(symbols)}sym_{start_date}_{end_date}.json")
    state = ResumeState(state_path)
    summary = DownloadSummary()

    owns_client = client is None
    if client is None:
        key_id, secret = load_alpaca_credentials()
        client = AlpacaQuotesClient(key_id, secret, rps=rps)

    clock = getattr(client, "_clock", None)
    session_windows = build_o2_session_windows(
        start_date,
        end_date,
        window_seconds=window_seconds,
        clock=clock,
    )
    batches = split_balanced_batches(symbols, batch_size=batch_size)
    canonical_syms = list(dict.fromkeys(s.strip().upper() for s in symbols if s.strip()))

    ob_frames: list[pd.DataFrame] = []
    tr_frames: list[pd.DataFrame] = []
    total_days = len(session_windows)

    try:
        for day_idx, (day_str, windows) in enumerate(sorted(session_windows.items()), start=1):
            item_key = f"session:{day_str}:{len(canonical_syms)}:w{window_seconds}:dl{int(drop_locked)}"
            q_raw_path = sess_raw_dir / f"{day_str}_quotes.jsonl"
            t_raw_path = sess_raw_dir / f"{day_str}_trades.jsonl"
            ob_shard_path = sess_clean_dir / f"{day_str}_order_book.parquet"
            tr_shard_path = sess_clean_dir / f"{day_str}_trades_series.parquet"

            if (
                state.is_done(item_key)
                and q_raw_path.is_file()
                and t_raw_path.is_file()
                and ob_shard_path.is_file()
                and tr_shard_path.is_file()
            ):
                summary.skipped_resumed += 1
                summary.raw_bytes += q_raw_path.stat().st_size + t_raw_path.stat().st_size
                ob_df = pd.read_parquet(ob_shard_path)
                tr_df = pd.read_parquet(tr_shard_path)
                if not ob_df.empty:
                    ob_frames.append(coerce_utc_timestamps(ob_df, ("time",)))
                if not tr_df.empty:
                    tr_frames.append(coerce_utc_timestamps(tr_df, ("event_time", "known_time")))
                continue

            day_q_pages: list[str] = []
            day_t_pages: list[str] = []
            day_quotes_by_sym: dict[str, list[dict[str, Any]]] = {s: [] for s in canonical_syms}
            day_trades_by_sym: dict[str, list[dict[str, Any]]] = {s: [] for s in canonical_syms}

            for win_start, win_end in windows:
                for batch in batches:
                    q_map, q_pages = client.fetch_multi_symbol_quotes(
                        batch,
                        win_start,
                        win_end,
                        feed=feed,
                        sort="asc",
                    )
                    day_q_pages.extend(q_pages)
                    for sym in batch:
                        raw_qs = q_map.get(sym, [])
                        valid_qs, q_stats = filter_quotes(raw_qs, drop_locked=drop_locked)
                        for k, v in q_stats.items():
                            summary.raw_quotes_filtered[k] = summary.raw_quotes_filtered.get(k, 0) + v
                        if valid_qs:
                            day_quotes_by_sym[sym].extend(_subsample_window_quotes(valid_qs, max_quotes_per_window))

                    t_map, t_pages = client.fetch_multi_symbol_trades(
                        batch,
                        win_start,
                        win_end,
                        feed=feed,
                        sort="asc",
                    )
                    day_t_pages.extend(t_pages)
                    for sym in batch:
                        raw_ts = t_map.get(sym, [])
                        if raw_ts:
                            day_trades_by_sym[sym].extend(_subsample_window_trades(raw_ts, max_trades_per_window))

            summary.raw_bytes += _write_raw_jsonl(q_raw_path, day_q_pages)
            summary.raw_bytes += _write_raw_jsonl(t_raw_path, day_t_pages)

            day_ob_parts: list[pd.DataFrame] = []
            day_tr_parts: list[pd.DataFrame] = []
            for sym in canonical_syms:
                ob_s = normalize_quotes_to_order_book(sym, day_quotes_by_sym[sym], drop_locked=drop_locked)
                tr_s = normalize_trades_to_series(sym, day_trades_by_sym[sym], known_lag_seconds=known_lag_seconds)
                if not ob_s.empty:
                    day_ob_parts.append(ob_s)
                if not tr_s.empty:
                    day_tr_parts.append(tr_s)

            if day_ob_parts:
                day_ob = (
                    pd.concat(day_ob_parts, ignore_index=True)
                    .sort_values(["asset_id", "time", "side"])
                    .drop_duplicates(subset=["asset_id", "time", "side", "level"], keep="last")
                    .reset_index(drop=True)
                )
                validate_order_book(day_ob)
                tmp_ob = ob_shard_path.with_suffix(".parquet.tmp")
                write_parquet(day_ob, tmp_ob, "order_book")
                tmp_ob.replace(ob_shard_path)
                ob_frames.append(day_ob)
            else:
                _write_empty_parquet(ob_shard_path, "order_book")

            if day_tr_parts:
                day_tr = (
                    pd.concat(day_tr_parts, ignore_index=True)
                    .sort_values(["asset_id", "event_time", "field"])
                    .drop_duplicates(subset=["asset_id", "field", "event_time"], keep="last")
                    .reset_index(drop=True)
                )
                validate_series(day_tr, allow_nan_values=False)
                tmp_tr = tr_shard_path.with_suffix(".parquet.tmp")
                write_parquet(day_tr, tmp_tr, "series")
                tmp_tr.replace(tr_shard_path)
                tr_frames.append(day_tr)
            else:
                _write_empty_parquet(tr_shard_path, "series")

            state.mark_done(item_key)
            if progress_every > 0 and (day_idx % progress_every == 0 or day_idx == total_days):
                print(
                    f"[D2 batched] {day_idx}/{total_days} ({day_str}) raw_mb={summary.raw_bytes / 1e6:.1f}",
                    flush=True,
                )
    finally:
        if owns_client:
            client.close()

    ob_out_path = clean_root / "order_book.parquet"
    tr_out_path = clean_root / "trades_series.parquet"

    if ob_frames:
        ob_all = (
            pd.concat(ob_frames, ignore_index=True)
            .sort_values(["asset_id", "time", "side"])
            .drop_duplicates(subset=["asset_id", "time", "side", "level"], keep="last")
            .reset_index(drop=True)
        )
        tmp_ob = ob_out_path.with_suffix(".parquet.tmp")
        write_parquet(ob_all, tmp_ob, "order_book")
        tmp_ob.replace(ob_out_path)
        validate_order_book(ob_all)
        summary.quote_rows = len(ob_all)
        for sym, cnt in ob_all.groupby("asset_id").size().items():
            summary.symbol_quote_rows[str(sym)] = int(cnt)
        s_min, s_max = ob_all["time"].min(), ob_all["time"].max()
        summary.min_time = s_min if summary.min_time is None else min(summary.min_time, s_min)
        summary.max_time = s_max if summary.max_time is None else max(summary.max_time, s_max)
    else:
        _write_empty_parquet(ob_out_path, "order_book")

    if tr_frames:
        tr_all = (
            pd.concat(tr_frames, ignore_index=True)
            .sort_values(["asset_id", "event_time", "field"])
            .drop_duplicates(subset=["asset_id", "field", "event_time"], keep="last")
            .reset_index(drop=True)
        )
        tmp_tr = tr_out_path.with_suffix(".parquet.tmp")
        write_parquet(tr_all, tmp_tr, "series")
        tmp_tr.replace(tr_out_path)
        validate_series(tr_all, allow_nan_values=False)
        summary.trade_rows = len(tr_all)
        for sym, cnt in tr_all.groupby("asset_id").size().items():
            summary.symbol_trade_rows[str(sym)] = int(cnt)
        s_min, s_max = tr_all["event_time"].min(), tr_all["event_time"].max()
        summary.min_time = s_min if summary.min_time is None else min(summary.min_time, s_min)
        summary.max_time = s_max if summary.max_time is None else max(summary.max_time, s_max)
    else:
        _write_empty_parquet(tr_out_path, "series")

    for sym in canonical_syms:
        if summary.symbol_quote_rows.get(sym, 0) == 0 and summary.symbol_trade_rows.get(sym, 0) == 0:
            summary.empty_symbols.append(sym)

    summary.clean_bytes = ob_out_path.stat().st_size + tr_out_path.stat().st_size
    return summary


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Task D2: Alpaca SIP L1 quotes & trades downloader")
    p.add_argument(
        "--mode",
        choices=("sample", "full", "probe", "backfill-snapshots"),
        default="sample",
        help="sample=RTH snapshot-sampled; backfill-snapshots=batched 50-stock x 60-session O2 snapshots; full=paginated ticks; probe=1-min density benchmark",
    )
    p.add_argument("--start", default=None, help="Start date/timestamp (default: 9d ago for sample, 2026-10-01 for backfill-snapshots)")
    p.add_argument("--end", default=None, help="End date/timestamp (default: now - 16m SIP guard, 2026-12-24 for backfill-snapshots)")
    p.add_argument("--symbols", nargs="+", default=None, help="Explicit list of ticker symbols")
    p.add_argument("--symbols-file", type=Path, default=None, help="Path to CSV/Parquet/txt symbol list")
    p.add_argument("--universe", choices=("sample", "50"), default="sample", help="Built-in universe when --symbols omitted")
    p.add_argument("--snapshot-minutes", type=int, default=60, help="Snapshot interval in minutes (0 for full ticks)")
    p.add_argument("--batch-size", type=int, default=25, help="Symbols per multi-symbol request in backfill-snapshots mode")
    p.add_argument("--window-seconds", type=int, default=4, help="Checkpoint window width in seconds for backfill-snapshots")
    p.add_argument("--rps", type=float, default=DEFAULT_RPS, help="HTTP requests/sec limit (must be <= 2.5)")
    p.add_argument("--drop-locked", action="store_true", help="Drop locked quotes (bp == ap) in addition to crossed")
    p.add_argument("--progress-every", type=int, default=5, help="Print progress every N sessions in backfill-snapshots")
    p.add_argument("--log-waiting-for-dom", action="store_true", help="Log disk/pagination limit to reports/waiting-for-dom.md")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.symbols:
        symbols = [s.strip().upper() for s in args.symbols]
    elif args.symbols_file:
        symbols = load_symbols_from_file(args.symbols_file)
    elif args.universe == "50" or args.mode == "backfill-snapshots":
        symbols = load_50_stock_universe()
    else:
        symbols = load_sample_symbols()

    now_utc = datetime.now(UTC)
    if args.mode == "backfill-snapshots":
        start = args.start or "2026-10-01"
        end = args.end or "2026-12-24"
        summary = run_batched_snapshot_backfill(
            symbols=symbols,
            start_date=start,
            end_date=end,
            batch_size=args.batch_size,
            window_seconds=args.window_seconds,
            drop_locked=True,
            rps=args.rps,
            progress_every=args.progress_every,
        )
        print(
            json.dumps(
                {
                    "mode": args.mode,
                    "symbols": len(symbols),
                    "quote_rows": summary.quote_rows,
                    "trade_rows": summary.trade_rows,
                    "raw_quotes_filtered": summary.raw_quotes_filtered,
                    "raw_bytes": summary.raw_bytes,
                    "clean_bytes": summary.clean_bytes,
                    "min_time": summary.min_time.isoformat() if summary.min_time else None,
                    "max_time": summary.max_time.isoformat() if summary.max_time else None,
                    "skipped_resumed": summary.skipped_resumed,
                    "empty_symbols": summary.empty_symbols,
                },
                indent=2,
            )
        )
        return 0
    if args.mode == "probe":
        probe_start = args.start or "2026-12-23T16:00:00Z"
        probe_end = args.end or "2026-12-23T16:01:00Z"
        probe_res = run_density_probe(
            symbols=symbols[:3],
            probe_start=probe_start,
            probe_end=probe_end,
            rps=args.rps,
        )
        est_50_60 = estimate_quotes_footprint(
            probe_raw_bytes=probe_res["raw_bytes"],
            probe_clean_bytes=probe_res["clean_bytes"],
            probe_quotes_count=probe_res["quotes_count"],
            probe_trades_count=probe_res["trades_count"],
            probe_symbols=len(probe_res["symbols"]),
            probe_minutes=probe_res["probe_minutes"],
            target_stocks=50,
            target_days=60,
            rps=args.rps,
        )
        est_500_10y = estimate_quotes_footprint(
            probe_raw_bytes=probe_res["raw_bytes"],
            probe_clean_bytes=probe_res["clean_bytes"],
            probe_quotes_count=probe_res["quotes_count"],
            probe_trades_count=probe_res["trades_count"],
            probe_symbols=len(probe_res["symbols"]),
            probe_minutes=probe_res["probe_minutes"],
            target_stocks=500,
            target_days=2520,
            rps=args.rps,
        )
        print(
            json.dumps(
                {
                    "probe": probe_res,
                    "estimate_50_stocks_60_days": est_50_60.__dict__,
                    "estimate_500_stocks_10_years": est_500_10y.__dict__,
                },
                indent=2,
            )
        )
        if args.log_waiting_for_dom and (not est_50_60.within_budget or est_50_60.estimated_hours_at_rps > 2.0):
            log_waiting_for_dom(
                "D2",
                f"Full raw SIP ticks for 50 stocks x 60 days projected at "
                f"{est_50_60.projected_total_gb:.2f} GB (~{est_50_60.estimated_hours_at_rps:.1f} h at {args.rps} req/s); "
                f"500 stocks x 10 yr projected at {est_500_10y.projected_total_gb:.2f} GB. "
                f"Retained validated 1-week snapshot sample; resumable CLI ready.",
            )
        return 0

    start = args.start or (now_utc.date() - timedelta(days=9)).isoformat()
    end = args.end
    snap_mins = 0 if args.mode == "full" else args.snapshot_minutes
    summary = run_download(
        symbols=symbols,
        start_date=start,
        end_date=end,
        mode=args.mode,
        snapshot_minutes=snap_mins,
        drop_locked=args.drop_locked,
        rps=args.rps,
    )
    print(
        json.dumps(
            {
                "mode": args.mode,
                "symbols": len(symbols),
                "quote_rows": summary.quote_rows,
                "trade_rows": summary.trade_rows,
                "raw_quotes_filtered": summary.raw_quotes_filtered,
                "raw_bytes": summary.raw_bytes,
                "clean_bytes": summary.clean_bytes,
                "min_time": summary.min_time.isoformat() if summary.min_time else None,
                "max_time": summary.max_time.isoformat() if summary.max_time else None,
                "skipped_resumed": summary.skipped_resumed,
                "empty_symbols": summary.empty_symbols,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
