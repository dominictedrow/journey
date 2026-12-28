"""Crypto L2 order-book depth downloader (Task D4).

Supports two free, point-in-time-safe L2 order-book depth sources for approved crypto coins
(`BTC/USD`, `ETH/USD`, `SOL/USD`, plus optional alts in `configs/assets.yaml`):

1. **OKX Public Order Book (`okx_l2_books` & `okx_l2_history`):**
   - Live L2 depth snapshots via `GET https://www.okx.com/api/v5/market/books`
     (public, no API key, up to 400 levels, rate-limited at 40 req / 2s per IP).
   - Historical daily 400-level L2 order book `.tar.gz` archives since March 2023 via
     `GET https://www.okx.com/api/v5/public/market-data-history` (`module=4`, SPOT,
     hosted on `https://static.okx.com/cdn/okx/match/orderbook/...`) as well as
     legacy `/cdn/okex/traderecords/orderbook/...` URLs.

2. **CryptoHFTData Public Order Book Archives (`cryptohftdata_*`):**
   - Hourly Parquet/Zstd L2 order-book archives since June 28, 2025 via
     `GET https://api.cryptohftdata.com/v1/download?file={exchange}/{YYYY-MM-DD}/{HH}/{symbol}_orderbook.parquet`
     (anonymous tier free, 60 files/min per IP; optional free `CRYPTOHFTDATA_API_KEY` from `.env`
     for higher throughput), plus compatible HuggingFace sample Parquet files
     (`cryptohftdata/hyperliquid-perps-top10`, `cryptohftdata/binance-futures-top10`, CC BY-NC-SA 4.0).

Design invariants:
- Raw `.tar.gz`, `.json`, and `.parquet` files saved untouched under `data/raw/d4_crypto_orderbook/`.
- Clean Parquet files written strictly to `contracts.schemas.ORDER_BOOK_SCHEMA` under
  `data/clean/d4_crypto_orderbook/`, retaining top-N (`DEFAULT_TOP_LEVELS = 10`) bid/ask levels
  ordered best-to-worst (`level=0` is best bid / best ask), rejecting crossed books (`best_bid > best_ask`)
  and invalid prices/sizes, and validating with `contracts.validators.validate_order_book`.
- Strict point-in-time timestamping: CryptoHFTData rows use `max(received_time, event_time)` in UTC;
  OKX snapshots use the exchange UTC timestamp `ts` (or observation UTC time if absent).
- Resumable via `src.ingest.common.ResumeState` and guarded via `check_disk_budget`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import io
import json
import math
import tarfile
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

try:
    import orjson as _orjson
except ImportError:  # pragma: no cover
    _orjson = None

from contracts.schemas import ORDER_BOOK_COLUMNS, coerce_utc_timestamps, write_parquet
from contracts.validators import validate_order_book
from src.ingest.common import (
    RateLimitedClient,
    ResumeState,
    check_disk_budget,
    get_env_key,
    log_waiting_for_dom,
)
from src.paths import CONFIGS_DIR, DATA_CLEAN_DIR, DATA_RAW_DIR

SOURCE_NAME = "d4_crypto_orderbook"
OKX_BOOKS_SOURCE = "okx_l2_books"
OKX_HISTORY_SOURCE = "okx_l2_history"
CHD_OKX_SOURCE = "cryptohftdata_okx_spot"
CHD_BINANCE_SOURCE = "cryptohftdata_binance_spot"
CHD_HF_SOURCE = "cryptohftdata_hf"

OKX_BOOKS_URL = "https://www.okx.com/api/v5/market/books"
OKX_HISTORY_URL = "https://www.okx.com/api/v5/public/market-data-history"
OKX_LEGACY_CDN_BASE = "https://www.okx.com/cdn/okex/traderecords/orderbook"
CHD_API_BASE = "https://api.cryptohftdata.com/v1"
CHD_OAUTH_URL = "https://www.cryptohftdata.com/oauth/token"

DEFAULT_OKX_START_DATE = "2023-03-01"
DEFAULT_CHD_START_DATE = "2025-06-28"
DEFAULT_TOP_LEVELS = 10
DEFAULT_SAMPLE_INTERVAL_SECONDS = 60

DEFAULT_OKX_BOOKS_RPS = 5.0  # Safely under 40 req / 2s (20 req/s)
DEFAULT_OKX_HISTORY_RPS = 1.2  # Conservative under OKX history metadata rate limit
DEFAULT_CHD_ANON_RPS = 0.85  # ~51 req/min, safely under 60 files/min anonymous IP cap
DEFAULT_CHD_AUTH_RPS = 8.0


@dataclass(frozen=True)
class OrderBookSizeEstimate:
    """Projected full-history raw + clean disk footprint extrapolated from sample measurements."""

    source_label: str
    sample_days_or_hours: str
    sample_raw_bytes: int
    sample_clean_bytes: int
    target_coins: int
    target_days: int
    projected_raw_gb: float
    projected_clean_gb: float
    projected_total_gb: float
    within_budget: bool
    free_disk_gb: float
    budget_message: str


@dataclass
class DownloadSummary:
    """Summary statistics from a D4 order-book download run."""

    total_rows: int = 0
    snapshots_kept: int = 0
    dropped_crossed: int = 0
    dropped_locked: int = 0
    dropped_incomplete: int = 0
    dropped_invalid_levels: int = 0
    raw_bytes: int = 0
    clean_bytes: int = 0
    asset_row_counts: dict[str, int] = field(default_factory=dict)
    source_row_counts: dict[str, int] = field(default_factory=dict)
    min_time: pd.Timestamp | None = None
    max_time: pd.Timestamp | None = None
    skipped_resumed: int = 0
    clean_files: list[str] = field(default_factory=list)
    size_estimates: list[OrderBookSizeEstimate] = field(default_factory=list)
    budget_blocked: bool = False


def normalize_asset_id(symbol: str) -> str:
    """Normalize exchange/dataset symbol into canonical 'BASE/USD' (e.g., 'BTC-USDT' -> 'BTC/USD')."""
    s = symbol.strip().upper().replace("_", "-")
    if "/" in s:
        base, quote = s.split("/", 1)
        if quote in ("USDT", "USDC", "USD"):
            return f"{base}/USD"
        return f"{base}/{quote}"
    if "-" in s:
        parts = s.split("-")
        base = parts[0]
        quote = parts[1] if len(parts) > 1 else "USD"
        if quote in ("USDT", "USDC", "USD"):
            return f"{base}/USD"
        return f"{base}/{quote}"
    for suffix in ("USDT", "USDC", "USD"):
        if s.endswith(suffix) and len(s) > len(suffix):
            return f"{s[: -len(suffix)]}/USD"
    if s.isalpha() and 2 <= len(s) <= 8:
        return f"{s}/USD"
    raise ValueError(f"Cannot normalize crypto symbol '{symbol}' to BASE/USD")


def to_okx_inst_id(asset_id: str, quote: str = "USDT") -> str:
    """Convert canonical 'BTC/USD' -> 'BTC-USDT' for OKX spot endpoints."""
    base = normalize_asset_id(asset_id).split("/", 1)[0]
    return f"{base}-{quote.upper()}"


def to_binance_symbol(asset_id: str, quote: str = "USDT") -> str:
    """Convert canonical 'BTC/USD' -> 'BTCUSDT' for Binance / CryptoHFTData binance_spot."""
    base = normalize_asset_id(asset_id).split("/", 1)[0]
    return f"{base}{quote.upper()}"


def to_chd_symbol(asset_id: str, exchange: str) -> str:
    """Map canonical asset_id to exchange-specific symbol used in CryptoHFTData paths."""
    ex = exchange.strip().lower()
    if ex.startswith("okx"):
        return to_okx_inst_id(asset_id, "USDT")
    if ex.startswith("binance") or ex.startswith("bybit") or ex.startswith("bitget"):
        return to_binance_symbol(asset_id, "USDT")
    if ex.startswith("hyperliquid"):
        return normalize_asset_id(asset_id).split("/", 1)[0]
    if ex.startswith("kraken"):
        return to_okx_inst_id(asset_id, "USD")
    return to_binance_symbol(asset_id, "USDT")


def asset_file_stem(asset_id: str) -> str:
    """Filesystem-safe asset stem ('BTC/USD' -> 'BTC_USD')."""
    return normalize_asset_id(asset_id).replace("/", "_")


def load_core_crypto_universe(
    assets_yaml: Path | None = None,
    *,
    include_alts: bool = False,
) -> list[str]:
    """Load approved crypto_core (BTC/USD, ETH/USD, SOL/USD) and optionally alts from configs/assets.yaml."""
    cfg_path = assets_yaml or (CONFIGS_DIR / "assets.yaml")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    ordered: list[str] = list(cfg.get("crypto_core", []))
    if include_alts:
        ordered.extend(cfg.get("crypto_alts_candidates", []))
    return list(dict.fromkeys(normalize_asset_id(str(s)) for s in ordered if str(s).strip()))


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


def _epoch_to_utc_ns(raw_val: int | float | str | np.integer) -> int:
    """Convert 10-digit s, 13-digit ms, 16-digit us, or 19-digit ns epoch into exact UTC nanoseconds.

    Preserves full 64-bit integer precision for 19-digit nanosecond epochs (never casts ints or
    integer strings through IEEE-754 float64).
    """
    if isinstance(raw_val, (bool, np.bool_)):
        raise ValueError(f"Boolean is not a valid epoch timestamp: {raw_val!r}")
    if isinstance(raw_val, (int, np.integer)):
        val = int(raw_val)
    elif isinstance(raw_val, str):
        s = raw_val.strip()
        if not s:
            raise ValueError("Empty epoch string")
        try:
            val = int(s)
        except ValueError:
            # Handle decimal epoch string (e.g., "1798322820.123") without float64 rounding on 19-digit ints
            if "." in s and "e" not in s.lower():
                int_part, frac_part = s.split(".", 1)
                base = int(int_part)
                if base >= 10**17:
                    val = base
                elif base >= 10**14:
                    frac_ns = int((frac_part + "000")[:3])
                    val = base * 1_000 + frac_ns
                    return val
                elif base >= 10**11:
                    frac_ns = int((frac_part + "000000")[:6])
                    val = base * 1_000_000 + frac_ns
                    return val
                else:
                    frac_ns = int((frac_part + "000000000")[:9])
                    val = base * 1_000_000_000 + frac_ns
                    return val
            else:
                val = int(float(s))
    else:
        fval = float(raw_val)
        if not math.isfinite(fval):
            raise ValueError(f"Non-finite epoch value: {raw_val!r}")
        val = int(fval)

    if val >= 10**17:
        return val  # already ns
    if val >= 10**14:
        return val * 1_000  # us -> ns
    if val >= 10**11:
        return val * 1_000_000  # ms -> ns
    return val * 1_000_000_000  # s -> ns


def _series_to_utc_ns(series: pd.Series) -> np.ndarray:
    """Vectorized exact int64 conversion of a timestamp Series to UTC nanoseconds (zero float64 drift)."""
    if len(series) == 0:
        return np.empty(0, dtype=np.int64)

    if pd.api.types.is_datetime64_any_dtype(series.dtype):
        ts = pd.to_datetime(series, utc=True)
        ns = ts.astype("int64").to_numpy(dtype=np.int64)
        return np.where(ts.isna().to_numpy(), 0, ns)

    if pd.api.types.is_integer_dtype(series.dtype):
        if pd.isna(series).any():
            arr = series.fillna(0).to_numpy(dtype=np.int64)
        else:
            arr = series.to_numpy(dtype=np.int64)
        out = np.zeros(len(arr), dtype=np.int64)
        pos = arr > 0
        vals = arr[pos]
        scaled = np.where(
            vals >= 10**17,
            vals,
            np.where(
                vals >= 10**14,
                vals * np.int64(1_000),
                np.where(vals >= 10**11, vals * np.int64(1_000_000), vals * np.int64(1_000_000_000)),
            ),
        )
        out[pos] = scaled
        return out

    out = np.zeros(len(series), dtype=np.int64)
    for idx, raw in enumerate(series.tolist()):
        if raw is None or (isinstance(raw, float) and not math.isfinite(raw)):
            continue
        if pd.isna(raw):
            continue
        try:
            val = _epoch_to_utc_ns(raw)
        except (TypeError, ValueError):
            continue
        if val > 0:
            out[idx] = val
    return out


def _parse_level_pair(entry: Sequence[Any]) -> tuple[float, float] | None:
    """Parse [price, size, ...] entry into finite (price, size) with price > 0 and size >= 0."""
    if len(entry) < 2:
        return None
    try:
        px = float(entry[0])
        sz = float(entry[1])
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(px) and math.isfinite(sz) and px > 0.0 and sz >= 0.0):
        return None
    return px, sz


class OrderBookState:
    """Incremental L2 order-book state reconstructor with top-K level emission and crossed-book guard."""

    def __init__(self) -> None:
        self.bids: dict[float, float] = {}
        self.asks: dict[float, float] = {}
        self.initialized: bool = False

    def apply_snapshot(
        self,
        bid_levels: Iterable[Sequence[Any]],
        ask_levels: Iterable[Sequence[Any]],
        *,
        stats: dict[str, int] | None = None,
    ) -> None:
        """Replace current book with a full snapshot."""
        self.bids.clear()
        self.asks.clear()
        for entry in bid_levels:
            parsed = _parse_level_pair(entry)
            if parsed is None:
                if stats is not None:
                    stats["dropped_invalid_levels"] = stats.get("dropped_invalid_levels", 0) + 1
                continue
            px, sz = parsed
            if sz > 0.0:
                self.bids[px] = sz
        for entry in ask_levels:
            parsed = _parse_level_pair(entry)
            if parsed is None:
                if stats is not None:
                    stats["dropped_invalid_levels"] = stats.get("dropped_invalid_levels", 0) + 1
                continue
            px, sz = parsed
            if sz > 0.0:
                self.asks[px] = sz
        self.initialized = True

    def apply_updates(
        self,
        bid_levels: Iterable[Sequence[Any]],
        ask_levels: Iterable[Sequence[Any]],
        *,
        stats: dict[str, int] | None = None,
    ) -> None:
        """Apply incremental L2 price-level deltas (size == 0 deletes level; size > 0 sets level)."""
        isfinite = math.isfinite
        invalid = 0
        for side_map, levels in ((self.bids, bid_levels), (self.asks, ask_levels)):
            for entry in levels:
                if len(entry) < 2:
                    invalid += 1
                    continue
                try:
                    px = float(entry[0])
                    sz = float(entry[1])
                except (TypeError, ValueError):
                    invalid += 1
                    continue
                if px > 0.0 and sz >= 0.0 and isfinite(px) and isfinite(sz):
                    if sz == 0.0:
                        side_map.pop(px, None)
                    else:
                        side_map[px] = sz
                else:
                    invalid += 1
        if invalid and stats is not None:
            stats["dropped_invalid_levels"] = stats.get("dropped_invalid_levels", 0) + invalid

    def emit_top_levels(
        self,
        asset_id: str,
        ts_ns: int,
        *,
        top_levels: int = DEFAULT_TOP_LEVELS,
        source: str,
        drop_locked: bool = False,
        stats: dict[str, int] | None = None,
    ) -> list[dict[str, Any]]:
        """Extract top-K bid & ask rows if uncrossed and both sides exist."""
        if not self.bids or not self.asks:
            if stats is not None:
                stats["dropped_incomplete"] = stats.get("dropped_incomplete", 0) + 1
            return []

        sorted_bids = sorted(self.bids.items(), key=lambda kv: kv[0], reverse=True)
        sorted_asks = sorted(self.asks.items(), key=lambda kv: kv[0])
        best_bid = sorted_bids[0][0]
        best_ask = sorted_asks[0][0]

        if best_bid > best_ask:
            if stats is not None:
                stats["dropped_crossed"] = stats.get("dropped_crossed", 0) + 1
            return []
        if drop_locked and best_bid == best_ask:
            if stats is not None:
                stats["dropped_locked"] = stats.get("dropped_locked", 0) + 1
            return []

        rows: list[dict[str, Any]] = []
        for lvl, (px, sz) in enumerate(sorted_bids[:top_levels]):
            rows.append(
                {
                    "asset_id": asset_id,
                    "time": ts_ns,
                    "side": "bid",
                    "level": lvl,
                    "price": px,
                    "size": sz,
                    "source": source,
                }
            )
        for lvl, (px, sz) in enumerate(sorted_asks[:top_levels]):
            rows.append(
                {
                    "asset_id": asset_id,
                    "time": ts_ns,
                    "side": "ask",
                    "level": lvl,
                    "price": px,
                    "size": sz,
                    "source": source,
                }
            )
        if stats is not None:
            stats["snapshots_kept"] = stats.get("snapshots_kept", 0) + 1
        return rows


def finalize_order_book_df(rows: Sequence[dict[str, Any]]) -> pd.DataFrame:
    """Convert emitted level dicts into a validated ORDER_BOOK_SCHEMA DataFrame."""
    if not rows:
        return _empty_order_book_df()
    df = pd.DataFrame(rows)
    df["time"] = pd.to_datetime(df["time"], unit="ns", utc=True)
    df = coerce_utc_timestamps(df, ("time",))
    df["level"] = df["level"].astype("int32")
    df["price"] = df["price"].astype("float64")
    df["size"] = df["size"].astype("float64")
    df = df.loc[:, list(ORDER_BOOK_COLUMNS)]
    df = (
        df.sort_values(["asset_id", "time", "side", "level"])
        .drop_duplicates(subset=["asset_id", "time", "side", "level"], keep="last")
        .reset_index(drop=True)
    )
    validate_order_book(df)
    return df


def parse_okx_books_response(
    payload: dict[str, Any],
    asset_id: str,
    *,
    top_levels: int = DEFAULT_TOP_LEVELS,
    source: str = OKX_BOOKS_SOURCE,
    drop_locked: bool = False,
    observed_at_utc: pd.Timestamp | datetime | None = None,
    stats: dict[str, int] | None = None,
) -> pd.DataFrame:
    """Parse OKX `/api/v5/market/books` JSON payload into validated ORDER_BOOK_SCHEMA."""
    if str(payload.get("code", "0")) != "0":
        raise RuntimeError(f"OKX books error response: {payload.get('msg') or payload}")

    norm_asset = normalize_asset_id(asset_id)
    entries = payload.get("data") or []
    rows: list[dict[str, Any]] = []
    obs_ns: int | None = None
    if observed_at_utc is not None:
        obs_ts = pd.Timestamp(observed_at_utc)
        obs_ts = obs_ts.tz_localize("UTC") if obs_ts.tzinfo is None else obs_ts.tz_convert("UTC")
        obs_ns = int(obs_ts.value)

    for entry in entries:
        ts_raw = entry.get("ts")
        if ts_raw:
            ts_ns = _epoch_to_utc_ns(ts_raw)
        elif obs_ns is not None:
            ts_ns = obs_ns
        else:
            continue
        book = OrderBookState()
        book.apply_snapshot(entry.get("bids") or [], entry.get("asks") or [], stats=stats)
        rows.extend(
            book.emit_top_levels(
                norm_asset,
                ts_ns,
                top_levels=top_levels,
                source=source,
                drop_locked=drop_locked,
                stats=stats,
            )
        )
    return finalize_order_book_df(rows)


def parse_okx_history_stream(
    lines: Iterable[str | bytes],
    asset_id: str,
    *,
    top_levels: int = DEFAULT_TOP_LEVELS,
    sample_interval_seconds: int = DEFAULT_SAMPLE_INTERVAL_SECONDS,
    source: str = OKX_HISTORY_SOURCE,
    drop_locked: bool = False,
    max_snapshots: int | None = None,
    stats: dict[str, int] | None = None,
) -> pd.DataFrame:
    """Stream OKX L2 history JSON lines (`snapshot` + `update`) into sampled top-K ORDER_BOOK_SCHEMA."""
    norm_asset = normalize_asset_id(asset_id)
    book = OrderBookState()
    rows: list[dict[str, Any]] = []
    interval_ns = max(0, int(sample_interval_seconds)) * 1_000_000_000
    last_emit_ns: int | None = None
    emitted_snaps = 0

    loads_fn = _orjson.loads if _orjson is not None else json.loads
    for raw_line in lines:
        if isinstance(raw_line, bytes):
            raw_stripped = raw_line.strip()
            if not raw_stripped:
                continue
            rec = loads_fn(raw_stripped)
        else:
            text = raw_line.strip()
            if not text:
                continue
            rec = loads_fn(text)
        ts_raw = rec.get("ts")
        if not ts_raw:
            continue
        ts_ns = _epoch_to_utc_ns(ts_raw)
        action = str(rec.get("action", "snapshot")).lower()
        bids = rec.get("bids") or []
        asks = rec.get("asks") or []

        if action == "snapshot":
            book.apply_snapshot(bids, asks, stats=stats)
        elif action == "update":
            if not book.initialized:
                continue
            book.apply_updates(bids, asks, stats=stats)
        else:
            continue

        should_emit = (
            interval_ns == 0
            or last_emit_ns is None
            or (ts_ns - last_emit_ns) >= interval_ns
        )
        if should_emit:
            emitted = book.emit_top_levels(
                norm_asset,
                ts_ns,
                top_levels=top_levels,
                source=source,
                drop_locked=drop_locked,
                stats=stats,
            )
            if emitted:
                rows.extend(emitted)
                last_emit_ns = ts_ns
                emitted_snaps += 1
                if max_snapshots is not None and emitted_snaps >= max_snapshots:
                    break

    return finalize_order_book_df(rows)


def parse_okx_history_tar_gz(
    tar_gz_path: Path | bytes,
    asset_id: str,
    *,
    top_levels: int = DEFAULT_TOP_LEVELS,
    sample_interval_seconds: int = DEFAULT_SAMPLE_INTERVAL_SECONDS,
    source: str = OKX_HISTORY_SOURCE,
    drop_locked: bool = False,
    max_snapshots: int | None = None,
    stats: dict[str, int] | None = None,
) -> pd.DataFrame:
    """Stream an OKX `*.tar.gz` historical L2 archive directly without extracting huge `.data` files."""
    if isinstance(tar_gz_path, bytes):
        tf = tarfile.open(fileobj=io.BytesIO(tar_gz_path), mode="r:gz")
    else:
        tf = tarfile.open(name=tar_gz_path, mode="r:gz")

    frames: list[pd.DataFrame] = []
    with tf:
        for member in tf:
            if not member.isfile():
                continue
            fobj = tf.extractfile(member)
            if fobj is None:
                continue
            with fobj:
                df_part = parse_okx_history_stream(
                    fobj,
                    asset_id,
                    top_levels=top_levels,
                    sample_interval_seconds=sample_interval_seconds,
                    source=source,
                    drop_locked=drop_locked,
                    max_snapshots=max_snapshots,
                    stats=stats,
                )
            if not df_part.empty:
                frames.append(df_part)
                if max_snapshots is not None:
                    break
    if not frames:
        return _empty_order_book_df()
    combined = pd.concat(frames, ignore_index=True)
    validate_order_book(combined)
    return combined


def parse_cryptohftdata_parquet(
    source_obj: Path | bytes,
    asset_id: str | None = None,
    *,
    top_levels: int = DEFAULT_TOP_LEVELS,
    sample_interval_seconds: int = DEFAULT_SAMPLE_INTERVAL_SECONDS,
    source: str = CHD_OKX_SOURCE,
    drop_locked: bool = False,
    max_snapshots: int | None = None,
    stats: dict[str, int] | None = None,
) -> pd.DataFrame:
    """Parse CryptoHFTData L2 orderbook Parquet (snapshot-only or snapshot+update) to ORDER_BOOK_SCHEMA."""
    if isinstance(source_obj, bytes):
        tbl = pq.read_table(io.BytesIO(source_obj))
    else:
        tbl = pq.read_table(source_obj)
    if tbl.num_rows == 0:
        return _empty_order_book_df()

    df = tbl.to_pandas()
    if asset_id is None:
        sym_col = df["symbol"].dropna().iloc[0]
        norm_asset = normalize_asset_id(str(sym_col))
    else:
        norm_asset = normalize_asset_id(asset_id)

    ev_ns = _series_to_utc_ns(df["event_time"])

    if "received_time" in df.columns and df["received_time"].notna().any():
        rc_ns = _series_to_utc_ns(df["received_time"])
        # Strict point-in-time: observation timestamp is at least event_time
        ts_ns_arr = np.maximum(rc_ns, ev_ns)
    else:
        ts_ns_arr = ev_ns

    valid_mask = ts_ns_arr > 0
    if not valid_mask.all():
        df = df.loc[valid_mask].copy()
        ts_ns_arr = ts_ns_arr[valid_mask]
    if df.empty:
        return _empty_order_book_df()

    ev_type_arr = (
        df["event_type"].astype(str).str.lower().to_numpy()
        if "event_type" in df.columns
        else np.full(len(df), "snapshot", dtype=object)
    )
    side_arr = df["side"].astype(str).str.lower().to_numpy()
    qty_col = "quantity" if "quantity" in df.columns else "size"
    px_arr = pd.to_numeric(df["price"], errors="coerce").to_numpy(dtype=np.float64)
    sz_arr = pd.to_numeric(df[qty_col], errors="coerce").to_numpy(dtype=np.float64)

    # Preserve chronological timestamp order while grouping rows at the same timestamp
    order_idx = np.argsort(ts_ns_arr, kind="mergesort")
    ts_sorted = ts_ns_arr[order_idx]
    ev_sorted = ev_type_arr[order_idx]
    side_sorted = side_arr[order_idx]
    px_sorted = px_arr[order_idx]
    sz_sorted = sz_arr[order_idx]

    splits = np.flatnonzero(ts_sorted[1:] != ts_sorted[:-1]) + 1
    starts = np.concatenate(([0], splits))
    ends = np.concatenate((splits, [len(ts_sorted)]))

    book = OrderBookState()
    rows: list[dict[str, Any]] = []
    interval_ns = max(0, int(sample_interval_seconds)) * 1_000_000_000
    last_emit_ns: int | None = None
    emitted_snaps = 0

    for s_idx, e_idx in zip(starts, ends):
        batch_ts = int(ts_sorted[s_idx])
        batch_types = ev_sorted[s_idx:e_idx]
        has_snapshot = bool(np.any(batch_types == "snapshot"))

        bid_pairs: list[tuple[float, float]] = []
        ask_pairs: list[tuple[float, float]] = []
        for i in range(s_idx, e_idx):
            px = float(px_sorted[i])
            sz = float(sz_sorted[i])
            if not (math.isfinite(px) and math.isfinite(sz) and px > 0.0 and sz >= 0.0):
                if stats is not None:
                    stats["dropped_invalid_levels"] = stats.get("dropped_invalid_levels", 0) + 1
                continue
            sd = side_sorted[i]
            if sd == "bid":
                bid_pairs.append((px, sz))
            elif sd == "ask":
                ask_pairs.append((px, sz))

        if has_snapshot:
            book.apply_snapshot(bid_pairs, ask_pairs, stats=stats)
        else:
            if not book.initialized:
                continue
            book.apply_updates(bid_pairs, ask_pairs, stats=stats)

        should_emit = (
            interval_ns == 0
            or last_emit_ns is None
            or (batch_ts - last_emit_ns) >= interval_ns
        )
        if should_emit:
            emitted = book.emit_top_levels(
                norm_asset,
                batch_ts,
                top_levels=top_levels,
                source=source,
                drop_locked=drop_locked,
                stats=stats,
            )
            if emitted:
                rows.extend(emitted)
                last_emit_ns = batch_ts
                emitted_snaps += 1
                if max_snapshots is not None and emitted_snaps >= max_snapshots:
                    break

    return finalize_order_book_df(rows)


def _date_windows(start_d: date, end_d: date, chunk_days: int = 7) -> Iterator[tuple[date, date]]:
    cur = start_d
    while cur <= end_d:
        nxt = min(end_d, cur + timedelta(days=chunk_days - 1))
        yield cur, nxt
        cur = nxt + timedelta(days=1)


class OkxOrderBookClient:
    """Rate-limited OKX public L2 live snapshot and historical archive client."""

    def __init__(
        self,
        *,
        books_rps: float = DEFAULT_OKX_BOOKS_RPS,
        history_rps: float = DEFAULT_OKX_HISTORY_RPS,
        http_client: Any | None = None,
    ) -> None:
        self._owns_clients = http_client is None
        headers = {"User-Agent": "portfolio-manager-v2/d4-crypto-orderbook"}
        self.books_http = http_client or RateLimitedClient(rps=books_rps, timeout=30.0, headers=headers)
        self.history_http = http_client or RateLimitedClient(rps=history_rps, timeout=60.0, headers=headers)

    def close(self) -> None:
        if self._owns_clients:
            if hasattr(self.books_http, "close"):
                self.books_http.close()
            if hasattr(self.history_http, "close"):
                self.history_http.close()

    def __enter__(self) -> "OkxOrderBookClient":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def fetch_live_book(self, inst_id: str, *, sz: int = 20) -> dict[str, Any]:
        """Fetch one live L2 order book snapshot from `/api/v5/market/books`."""
        resp = self.books_http.get(OKX_BOOKS_URL, params={"instId": inst_id, "sz": str(sz)})
        resp.raise_for_status()
        return resp.json()

    def list_history_archives(
        self,
        inst_ids: Sequence[str],
        start_date: str | date,
        end_date: str | date,
        *,
        module: str = "4",
        inst_type: str = "SPOT",
    ) -> list[dict[str, Any]]:
        """Query OKX `/api/v5/public/market-data-history` in 7-day chunks for exact archive metadata."""
        s_d = date.fromisoformat(start_date) if isinstance(start_date, str) else start_date
        e_d = date.fromisoformat(end_date) if isinstance(end_date, str) else end_date
        joined_ids = ",".join(inst_ids)
        records: list[dict[str, Any]] = []
        seen_urls: set[str] = set()

        for w_start, w_end in _date_windows(s_d, e_d, chunk_days=7):
            beg_ms = int(datetime(w_start.year, w_start.month, w_start.day, tzinfo=UTC).timestamp() * 1000)
            end_ms = int(datetime(w_end.year, w_end.month, w_end.day, tzinfo=UTC).timestamp() * 1000)
            resp = self.history_http.get(
                OKX_HISTORY_URL,
                params={
                    "module": module,
                    "instType": inst_type,
                    "instIdList": joined_ids,
                    "dateAggrType": "daily",
                    "begin": str(beg_ms),
                    "end": str(end_ms),
                },
            )
            resp.raise_for_status()
            payload = resp.json()
            if str(payload.get("code", "0")) != "0":
                raise RuntimeError(f"OKX market-data-history error: {payload}")
            for block in payload.get("data") or []:
                for det in block.get("details") or []:
                    inst_id = str(det.get("instId", ""))
                    for g in det.get("groupDetails") or []:
                        url = str(g.get("url", ""))
                        if not url or url in seen_urls:
                            continue
                        seen_urls.add(url)
                        records.append(
                            {
                                "instId": inst_id,
                                "dateTs": g.get("dateTs"),
                                "filename": g.get("filename"),
                                "sizeMB": float(g.get("sizeMB", 0.0)),
                                "url": url,
                            }
                        )
        return sorted(records, key=lambda r: (str(r["instId"]), str(r["filename"])))

    def download_archive_to_path(self, url: str, dest_path: Path) -> int:
        """Download raw `.tar.gz` archive to `dest_path` atomically; returns byte size."""
        resp = self.history_http.get(url)
        resp.raise_for_status()
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest_path.with_suffix(dest_path.suffix + ".tmp")
        tmp.write_bytes(resp.content)
        tmp.replace(dest_path)
        return dest_path.stat().st_size

    def download_archive_stream_with_sha256(self, url: str, dest_path: Path) -> tuple[int, str]:
        """Download `.tar.gz` archive atomically and return `(byte_size, sha256_hex)`."""
        resp = self.history_http.get(url)
        resp.raise_for_status()
        payload = resp.content
        digest = hashlib.sha256(payload).hexdigest()
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest_path.with_suffix(dest_path.suffix + ".tmp")
        tmp.write_bytes(payload)
        tmp.replace(dest_path)
        return len(payload), digest


class CryptoHFTDataClient:
    """Rate-limited CryptoHFTData REST client (anonymous free tier or optional API key)."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        rps: float | None = None,
        http_client: Any | None = None,
    ) -> None:
        key = api_key if api_key is not None else get_env_key("CRYPTOHFTDATA_API_KEY")
        self._has_key = bool(key)
        self._headers: dict[str, str] = {"User-Agent": "portfolio-manager-v2/d4-crypto-orderbook"}
        if key:
            self._headers["Authorization"] = f"Bearer {key}"
        eff_rps = rps if rps is not None else (DEFAULT_CHD_AUTH_RPS if key else DEFAULT_CHD_ANON_RPS)
        self._owns_client = http_client is None
        self.http = http_client or RateLimitedClient(rps=eff_rps, timeout=60.0, headers=self._headers)

    def close(self) -> None:
        if self._owns_client and hasattr(self.http, "close"):
            self.http.close()

    def __enter__(self) -> "CryptoHFTDataClient":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def get_status(self) -> dict[str, Any]:
        resp = self.http.get(f"{CHD_API_BASE}/status")
        resp.raise_for_status()
        return resp.json()

    def list_symbols(self, exchange: str, *, data_type: str = "orderbook") -> list[str]:
        resp = self.http.get(
            f"{CHD_API_BASE}/symbols",
            params={"exchange": exchange, "data_type": data_type},
        )
        resp.raise_for_status()
        return list(resp.json().get("symbols") or [])

    @staticmethod
    def object_path(exchange: str, day_str: str, hour: int, symbol: str, data_type: str = "orderbook") -> str:
        return f"{exchange}/{day_str}/{hour:02d}/{symbol}_{data_type}.parquet"

    def download_object(self, object_path: str) -> bytes | None:
        """Download a CryptoHFTData Parquet object; returns None on HTTP 404."""
        resp = self.http.get(f"{CHD_API_BASE}/download", params={"file": object_path})
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        return bytes(resp.content)


def estimate_full_history_size(
    *,
    source_label: str,
    sample_raw_bytes: int,
    sample_clean_bytes: int,
    sample_units: float,
    target_units: float,
    target_coins: int,
    target_days: int,
    sample_description: str,
    data_dir: Path | None = None,
) -> OrderBookSizeEstimate:
    """Extrapolate full-history raw + clean footprint and validate against the 20 GB / 50 GB disk guard."""
    scale = target_units / max(sample_units, 1e-6)
    proj_raw_gb = (sample_raw_bytes * scale) / (1024**3)
    proj_clean_gb = (sample_clean_bytes * scale) / (1024**3)
    proj_total_gb = proj_raw_gb + proj_clean_gb
    ok, free_gb, msg = check_disk_budget(proj_total_gb, data_dir=data_dir)
    return OrderBookSizeEstimate(
        source_label=source_label,
        sample_days_or_hours=sample_description,
        sample_raw_bytes=sample_raw_bytes,
        sample_clean_bytes=sample_clean_bytes,
        target_coins=target_coins,
        target_days=target_days,
        projected_raw_gb=proj_raw_gb,
        projected_clean_gb=proj_clean_gb,
        projected_total_gb=proj_total_gb,
        within_budget=ok,
        free_disk_gb=free_gb,
        budget_message=msg,
    )


def _merge_stats(summary: DownloadSummary, stats: dict[str, int]) -> None:
    summary.snapshots_kept += stats.get("snapshots_kept", 0)
    summary.dropped_crossed += stats.get("dropped_crossed", 0)
    summary.dropped_locked += stats.get("dropped_locked", 0)
    summary.dropped_incomplete += stats.get("dropped_incomplete", 0)
    summary.dropped_invalid_levels += stats.get("dropped_invalid_levels", 0)


def _write_clean_asset_parquet(
    frames: Sequence[pd.DataFrame],
    out_path: Path,
) -> tuple[pd.DataFrame, int]:
    if not frames:
        empty = _empty_order_book_df()
        return empty, 0
    combined = pd.concat(frames, ignore_index=True)
    combined = (
        combined.sort_values(["asset_id", "time", "side", "level"])
        .drop_duplicates(subset=["asset_id", "time", "side", "level"], keep="last")
        .reset_index(drop=True)
    )
    validate_order_book(combined)
    tmp_path = out_path.with_suffix(".parquet.tmp")
    write_parquet(combined, tmp_path, "order_book")
    tmp_path.replace(out_path)
    return combined, out_path.stat().st_size


def _chd_source_tag(exchange: str) -> str:
    ex = exchange.strip().lower()
    if ex == "okx_spot":
        return CHD_OKX_SOURCE
    if ex == "binance_spot":
        return CHD_BINANCE_SOURCE
    return f"cryptohftdata_{ex}"


def _record_clean_summary(summary: DownloadSummary, df: pd.DataFrame, out_path: Path, clean_sz: int) -> None:
    if df.empty:
        return
    summary.clean_bytes += clean_sz
    summary.clean_files.append(str(out_path))
    summary.total_rows += len(df)
    for aid, cnt in df.groupby("asset_id").size().items():
        summary.asset_row_counts[str(aid)] = summary.asset_row_counts.get(str(aid), 0) + int(cnt)
    for src, cnt in df.groupby("source").size().items():
        summary.source_row_counts[str(src)] = summary.source_row_counts.get(str(src), 0) + int(cnt)
    t0, t1 = df["time"].min(), df["time"].max()
    if summary.min_time is None or t0 < summary.min_time:
        summary.min_time = t0
    if summary.max_time is None or t1 > summary.max_time:
        summary.max_time = t1


def _process_okx_stream_archive_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Process a single OKX `.tar.gz` archive (download/hash/parse/shard/cleanup) for parallel backfill."""
    item = task["item"]
    aid = task["aid"]
    fname = str(item["filename"])
    existing_raw = Path(task["existing_raw"])
    tmp_path = Path(task["tmp_path"])
    shard_path = Path(task["shard_path"])
    top_levels = int(task["top_levels"])
    sample_interval_seconds = int(task["sample_interval_seconds"])
    drop_locked = bool(task["drop_locked"])

    is_temp = False
    if existing_raw.is_file():
        tar_path = existing_raw
        payload_bytes = existing_raw.read_bytes()
        f_bytes = len(payload_bytes)
        sha256_hex = hashlib.sha256(payload_bytes).hexdigest()
    else:
        with OkxOrderBookClient() as okx_c:
            f_bytes, sha256_hex = okx_c.download_archive_stream_with_sha256(item["url"], tmp_path)
        tar_path = tmp_path
        is_temp = True

    try:
        local_stats: dict[str, int] = {}
        df_part = parse_okx_history_tar_gz(
            tar_path,
            aid,
            top_levels=top_levels,
            sample_interval_seconds=sample_interval_seconds,
            source=OKX_HISTORY_SOURCE,
            drop_locked=drop_locked,
            stats=local_stats,
        )
        out_df = df_part if not df_part.empty else _empty_order_book_df()
        tmp_pq = shard_path.with_suffix(".parquet.tmp")
        write_parquet(out_df, tmp_pq, "order_book")
        tmp_pq.replace(shard_path)
        return {
            "aid": aid,
            "resume_key": task["resume_key"],
            "shard_path": str(shard_path),
            "f_bytes": f_bytes,
            "local_stats": local_stats,
            "rec": {
                "instId": item["instId"],
                "asset_id": aid,
                "filename": fname,
                "url": item["url"],
                "size_bytes": f_bytes,
                "sha256": sha256_hex,
                "rows_emitted": len(df_part),
                "snapshots_kept": local_stats.get("snapshots_kept", 0),
                "retained_raw": not is_temp,
            },
        }
    finally:
        if is_temp and tar_path.is_file():
            tar_path.unlink(missing_ok=True)


def run_download(
    *,
    mode: str = "sample",
    symbols: Sequence[str] | None = None,
    chd_exchange: str = "okx_spot",
    start_date: str | None = None,
    end_date: str | None = None,
    sample_hours: Sequence[int] = (22,),
    sample_date: str | None = None,
    top_levels: int = DEFAULT_TOP_LEVELS,
    sample_interval_seconds: int = DEFAULT_SAMPLE_INTERVAL_SECONDS,
    live_snapshots: int = 2,
    include_okx_history_sample: bool = True,
    allow_over_budget: bool = False,
    drop_locked: bool = False,
    workers: int = 1,
    progress_every: int = 5,
    raw_dir: Path | None = None,
    clean_dir: Path | None = None,
    okx_client: OkxOrderBookClient | None = None,
    chd_client: CryptoHFTDataClient | None = None,
) -> DownloadSummary:
    """Run resumable D4 crypto L2 order-book download across OKX and CryptoHFTData."""
    if mode not in ("sample", "okx-live", "okx-history", "okx-stream-backfill", "cryptohftdata"):
        raise ValueError(f"Unsupported mode '{mode}'")

    core_assets = [normalize_asset_id(s) for s in (symbols or load_core_crypto_universe())]
    r_dir = raw_dir or (DATA_RAW_DIR / SOURCE_NAME)
    c_dir = clean_dir or (DATA_CLEAN_DIR / SOURCE_NAME)
    r_dir.mkdir(parents=True, exist_ok=True)
    c_dir.mkdir(parents=True, exist_ok=True)

    state = ResumeState(r_dir / "resume_state.json")
    summary = DownloadSummary()

    today_utc = datetime.now(UTC).date()
    yesterday_str = (today_utc - timedelta(days=1)).isoformat()
    eff_sample_date = sample_date or yesterday_str

    own_okx = okx_client is None and mode in ("sample", "okx-live", "okx-history", "okx-stream-backfill")
    own_chd = chd_client is None and mode in ("sample", "cryptohftdata")
    okx_c = okx_client or (OkxOrderBookClient() if own_okx else None)
    chd_c = chd_client or (CryptoHFTDataClient() if own_chd else None)

    asset_frames: dict[str, list[pd.DataFrame]] = {a: [] for a in core_assets}
    chd_raw_bytes = 0
    chd_clean_bytes_est = 0
    chd_hours_sampled = 0
    okx_hist_raw_bytes = 0
    okx_hist_clean_bytes_est = 0
    okx_hist_days_sampled = 0

    try:
        # 0. Streaming bounded OKX Historical L2 backfill (keeps disk << 20 GB cap via SHA256-logged stream-extract)
        if mode == "okx-stream-backfill":
            assert okx_c is not None
            inst_ids = [to_okx_inst_id(a) for a in core_assets]
            s_d = start_date or (today_utc - timedelta(days=36)).isoformat()
            e_d = end_date or yesterday_str
            n_days = max((date.fromisoformat(e_d) - date.fromisoformat(s_d)).days + 1, 1)
            # Clean output (~0.35 MB/coin/day at 60s cadence) + 0.5 GB transient download buffer
            est_clean_gb = (n_days * len(core_assets) * 0.35) / 1024.0 + 0.5
            ok, free_gb, msg = check_disk_budget(est_clean_gb, data_dir=c_dir)
            if not allow_over_budget and not ok:
                summary.budget_blocked = True
                log_waiting_for_dom("D4", f"OKX stream backfill ({s_d}..{e_d}) blocked by disk guard: {msg}")
                return summary

            meta_path = r_dir / "okx_history" / f"metadata_{s_d}_{e_d}.json"
            if meta_path.is_file():
                archives = json.loads(meta_path.read_text(encoding="utf-8"))
                summary.skipped_resumed += 1
            else:
                archives = okx_c.list_history_archives(inst_ids, s_d, e_d, module="4")
                meta_path.parent.mkdir(parents=True, exist_ok=True)
                meta_path.write_text(json.dumps(archives, indent=2), encoding="utf-8")

            shards_dir = c_dir / "shards"
            tmp_dir = r_dir / "okx_history" / "_stream_tmp"
            shards_dir.mkdir(parents=True, exist_ok=True)
            tmp_dir.mkdir(parents=True, exist_ok=True)
            manifest_jsonl = r_dir / "okx_stream_manifest.jsonl"

            total_archives = len(archives)
            pending_tasks: list[dict[str, Any]] = []
            for item in archives:
                aid = normalize_asset_id(item["instId"])
                if aid not in asset_frames:
                    asset_frames[aid] = []
                fname = str(item["filename"])
                shard_path = shards_dir / f"{asset_file_stem(aid)}_{fname}.parquet"
                resume_key = f"okx_stream:{fname}:lv{top_levels}:s{sample_interval_seconds}:dl{int(drop_locked)}"

                if state.is_done(resume_key) and shard_path.is_file():
                    summary.skipped_resumed += 1
                    df_part = pd.read_parquet(shard_path)
                    if not df_part.empty:
                        df_part = coerce_utc_timestamps(df_part, ("time",))
                        asset_frames[aid].append(df_part)
                    continue

                pending_tasks.append(
                    {
                        "item": item,
                        "aid": aid,
                        "resume_key": resume_key,
                        "existing_raw": str(r_dir / "okx_history" / item["instId"] / fname),
                        "tmp_path": str(tmp_dir / fname),
                        "shard_path": str(shard_path),
                        "top_levels": top_levels,
                        "sample_interval_seconds": sample_interval_seconds,
                        "drop_locked": drop_locked,
                    }
                )

            done_count = summary.skipped_resumed

            def _record_worker_result(res: dict[str, Any]) -> None:
                nonlocal done_count
                done_count += 1
                _merge_stats(summary, res["local_stats"])
                summary.raw_bytes += int(res["f_bytes"])
                df_part = pd.read_parquet(res["shard_path"])
                if not df_part.empty:
                    df_part = coerce_utc_timestamps(df_part, ("time",))
                    asset_frames[res["aid"]].append(df_part)
                with manifest_jsonl.open("a", encoding="utf-8") as mf:
                    mf.write(json.dumps(res["rec"]) + "\n")
                state.mark_done(res["resume_key"])
                if progress_every > 0 and (done_count % progress_every == 0 or done_count == total_archives):
                    print(
                        f"[D4 stream] {done_count}/{total_archives} ({res['rec']['filename']}) "
                        f"snaps={summary.snapshots_kept:,} streamed_mb={summary.raw_bytes / 1e6:.1f}",
                        flush=True,
                    )

            if workers > 1 and okx_client is None and len(pending_tasks) > 1:
                with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
                    fut_map = {pool.submit(_process_okx_stream_archive_worker, t): t for t in pending_tasks}
                    for fut in concurrent.futures.as_completed(fut_map):
                        _record_worker_result(fut.result())
            else:
                for t in pending_tasks:
                    item = t["item"]
                    aid = t["aid"]
                    fname = str(item["filename"])
                    shard_path = Path(t["shard_path"])
                    existing_raw = Path(t["existing_raw"])
                    tmp_path = Path(t["tmp_path"])
                    is_temp = False
                    if existing_raw.is_file():
                        tar_path = existing_raw
                        payload_bytes = existing_raw.read_bytes()
                        f_bytes = len(payload_bytes)
                        sha256_hex = hashlib.sha256(payload_bytes).hexdigest()
                    else:
                        tar_path = tmp_path
                        f_bytes, sha256_hex = okx_c.download_archive_stream_with_sha256(item["url"], tar_path)
                        is_temp = True
                    try:
                        local_stats: dict[str, int] = {}
                        df_part = parse_okx_history_tar_gz(
                            tar_path,
                            aid,
                            top_levels=top_levels,
                            sample_interval_seconds=sample_interval_seconds,
                            source=OKX_HISTORY_SOURCE,
                            drop_locked=drop_locked,
                            stats=local_stats,
                        )
                        out_df = df_part if not df_part.empty else _empty_order_book_df()
                        tmp_pq = shard_path.with_suffix(".parquet.tmp")
                        write_parquet(out_df, tmp_pq, "order_book")
                        tmp_pq.replace(shard_path)
                        _record_worker_result(
                            {
                                "aid": aid,
                                "resume_key": t["resume_key"],
                                "shard_path": str(shard_path),
                                "f_bytes": f_bytes,
                                "local_stats": local_stats,
                                "rec": {
                                    "instId": item["instId"],
                                    "asset_id": aid,
                                    "filename": fname,
                                    "url": item["url"],
                                    "size_bytes": f_bytes,
                                    "sha256": sha256_hex,
                                    "rows_emitted": len(df_part),
                                    "snapshots_kept": local_stats.get("snapshots_kept", 0),
                                    "retained_raw": not is_temp,
                                },
                            }
                        )
                    finally:
                        if is_temp and tar_path.is_file():
                            tar_path.unlink(missing_ok=True)

            # Re-parse any existing audited local raw CryptoHFTData Parquets & OKX live JSONs with exact int64 ns
            chd_root = r_dir / "cryptohftdata"
            if chd_root.is_dir():
                for raw_pq in sorted(chd_root.rglob("*_orderbook.parquet")):
                    ex_name = raw_pq.relative_to(chd_root).parts[0]
                    src_tag = _chd_source_tag(ex_name)
                    local_stats = {}
                    df_chd = parse_cryptohftdata_parquet(
                        raw_pq,
                        top_levels=top_levels,
                        sample_interval_seconds=sample_interval_seconds,
                        source=src_tag,
                        drop_locked=drop_locked,
                        stats=local_stats,
                    )
                    _merge_stats(summary, local_stats)
                    if not df_chd.empty:
                        aid = str(df_chd["asset_id"].iloc[0])
                        if aid in asset_frames:
                            asset_frames[aid].append(df_chd)

            live_root = r_dir / "okx_books"
            if live_root.is_dir():
                for raw_json in sorted(live_root.glob("*.json")):
                    stem = raw_json.stem
                    inst_prefix = stem.split("_", 1)[0]
                    try:
                        aid = normalize_asset_id(inst_prefix)
                    except ValueError:
                        continue
                    if aid not in asset_frames:
                        continue
                    payload = json.loads(raw_json.read_text(encoding="utf-8"))
                    local_stats = {}
                    df_live = parse_okx_books_response(
                        payload,
                        aid,
                        top_levels=top_levels,
                        source=OKX_BOOKS_SOURCE,
                        drop_locked=drop_locked,
                        stats=local_stats,
                    )
                    _merge_stats(summary, local_stats)
                    if not df_live.empty:
                        asset_frames[aid].append(df_live)
        # 1. CryptoHFTData hourly Parquet ingestion (sample or bounded range)
        if mode in ("sample", "cryptohftdata"):
            assert chd_c is not None
            ex = chd_exchange.strip().lower()
            src_tag = _chd_source_tag(ex)

            if mode == "sample":
                target_dates = [eff_sample_date]
                target_hours = list(sample_hours)
            else:
                s_d = date.fromisoformat(start_date or DEFAULT_CHD_START_DATE)
                e_d = date.fromisoformat(end_date or yesterday_str)
                n_days = max((e_d - s_d).days + 1, 1)
                target_hours = list(range(24))
                # Guard full-history requests (> 20 GB estimate) before downloading thousands of files
                if not allow_over_budget and n_days > 7:
                    est_total_gb = (n_days * len(target_hours) * len(core_assets) * 2.6) / 1024.0
                    ok, free_gb, msg = check_disk_budget(est_total_gb, data_dir=c_dir)
                    if not ok:
                        summary.budget_blocked = True
                        est_obj = OrderBookSizeEstimate(
                            source_label=f"CryptoHFTData ({ex})",
                            sample_days_or_hours=f"conservative 2.6 MB/hr prior ({len(core_assets)} coins)",
                            sample_raw_bytes=0,
                            sample_clean_bytes=0,
                            target_coins=len(core_assets),
                            target_days=n_days,
                            projected_raw_gb=est_total_gb * 0.96,
                            projected_clean_gb=est_total_gb * 0.04,
                            projected_total_gb=est_total_gb,
                            within_budget=False,
                            free_disk_gb=free_gb,
                            budget_message=msg,
                        )
                        summary.size_estimates.append(est_obj)
                        log_waiting_for_dom(
                            "D4",
                            f"CryptoHFTData `{ex}` full backfill ({n_days} days × {len(core_assets)} coins) "
                            f"estimated at ~{est_total_gb:.1f} GB ({msg}); kept validated sample only.",
                        )
                        target_dates = []
                    else:
                        target_dates = [(s_d + timedelta(days=i)).isoformat() for i in range(n_days)]
                else:
                    target_dates = [(s_d + timedelta(days=i)).isoformat() for i in range(n_days)]

            missing_chd: list[str] = state.data.setdefault("meta", {}).setdefault("missing_chd", [])
            missing_chd_set = set(missing_chd)

            for d_str in target_dates:
                for hr in target_hours:
                    for asset_id in core_assets:
                        chd_sym = to_chd_symbol(asset_id, ex)
                        obj_path = chd_c.object_path(ex, d_str, hr, chd_sym)
                        raw_file = r_dir / "cryptohftdata" / obj_path
                        resume_key = f"chd:{obj_path}"
                        if state.is_done(resume_key) and (raw_file.is_file() or obj_path in missing_chd_set):
                            summary.skipped_resumed += 1
                            if not raw_file.is_file():
                                continue
                            raw_bytes = raw_file.read_bytes()
                        else:
                            raw_bytes = chd_c.download_object(obj_path)
                            if raw_bytes is None:
                                if obj_path not in missing_chd_set:
                                    missing_chd.append(obj_path)
                                    missing_chd_set.add(obj_path)
                                state.mark_done(resume_key)
                                continue
                            raw_file.parent.mkdir(parents=True, exist_ok=True)
                            tmp = raw_file.with_suffix(".parquet.tmp")
                            tmp.write_bytes(raw_bytes)
                            tmp.replace(raw_file)
                            state.mark_done(resume_key)

                        summary.raw_bytes += len(raw_bytes)
                        chd_raw_bytes += len(raw_bytes)
                        chd_hours_sampled += 1
                        local_stats: dict[str, int] = {}
                        df_part = parse_cryptohftdata_parquet(
                            raw_file,
                            asset_id,
                            top_levels=top_levels,
                            sample_interval_seconds=sample_interval_seconds,
                            source=src_tag,
                            stats=local_stats,
                        )
                        _merge_stats(summary, local_stats)
                        if not df_part.empty:
                            asset_frames[asset_id].append(df_part)
                            chd_clean_bytes_est += max(int(len(df_part) * 28), 1024)

        # 2. OKX Live L2 Snapshot Sampler (`/api/v5/market/books`)
        if mode in ("sample", "okx-live"):
            assert okx_c is not None
            live_dir = r_dir / "okx_books"
            live_dir.mkdir(parents=True, exist_ok=True)
            for round_idx in range(max(live_snapshots, 1)):
                for asset_id in core_assets:
                    inst_id = to_okx_inst_id(asset_id)
                    obs_utc = pd.Timestamp.now(tz="UTC")
                    snap_tag = f"{eff_sample_date}_r{round_idx:02d}"
                    raw_json_path = live_dir / f"{inst_id}_{snap_tag}.json"
                    resume_key = f"okx_books:{inst_id}:{snap_tag}"
                    if state.is_done(resume_key) and raw_json_path.is_file():
                        summary.skipped_resumed += 1
                        payload = json.loads(raw_json_path.read_text(encoding="utf-8"))
                        raw_len = raw_json_path.stat().st_size
                    else:
                        payload = okx_c.fetch_live_book(inst_id, sz=max(top_levels * 2, 20))
                        raw_text = json.dumps(payload)
                        tmp = raw_json_path.with_suffix(".json.tmp")
                        tmp.write_text(raw_text, encoding="utf-8")
                        tmp.replace(raw_json_path)
                        raw_len = raw_json_path.stat().st_size
                        state.mark_done(resume_key)

                    summary.raw_bytes += raw_len
                    local_stats = {}
                    df_part = parse_okx_books_response(
                        payload,
                        asset_id,
                        top_levels=top_levels,
                        source=OKX_BOOKS_SOURCE,
                        observed_at_utc=obs_utc,
                        stats=local_stats,
                    )
                    _merge_stats(summary, local_stats)
                    if not df_part.empty:
                        asset_frames[asset_id].append(df_part)

        # 3. OKX Historical 400-level L2 Archives (`/api/v5/public/market-data-history?module=4`)
        if mode == "okx-history" or (mode == "sample" and include_okx_history_sample):
            assert okx_c is not None
            inst_ids = [to_okx_inst_id(a) for a in core_assets]
            if mode == "sample":
                # Sample 1 recent day of SOL-USDT (smallest of the 3 coins, ~28-35 MB) + query 7d metadata for all 3
                s_meta = (date.fromisoformat(eff_sample_date) - timedelta(days=6)).isoformat()
                meta_path = r_dir / "okx_history" / f"metadata_{s_meta}_{eff_sample_date}.json"
                if meta_path.is_file():
                    archives = json.loads(meta_path.read_text(encoding="utf-8"))
                    summary.skipped_resumed += 1
                else:
                    archives = okx_c.list_history_archives(inst_ids, s_meta, eff_sample_date, module="4")
                    meta_path.parent.mkdir(parents=True, exist_ok=True)
                    meta_path.write_text(json.dumps(archives, indent=2), encoding="utf-8")
                summary.raw_bytes += meta_path.stat().st_size

                # Pick 1 SOL-USDT file from the sample window for real tar.gz end-to-end verification
                sol_archives = [a for a in archives if a["instId"] == "SOL-USDT"]
                chosen = sol_archives[-1:] if sol_archives else archives[:1]
            else:
                s_d = start_date or DEFAULT_OKX_START_DATE
                e_d = end_date or yesterday_str
                archives = okx_c.list_history_archives(inst_ids, s_d, e_d, module="4")
                est_raw_gb = sum(float(a["sizeMB"]) for a in archives) / 1024.0
                est_clean_gb = est_raw_gb * 0.03
                est_total_gb = est_raw_gb + est_clean_gb
                ok, free_gb, msg = check_disk_budget(est_total_gb, data_dir=c_dir)
                n_days = max((date.fromisoformat(e_d) - date.fromisoformat(s_d)).days + 1, 1)
                if not allow_over_budget and not ok:
                    summary.budget_blocked = True
                    summary.size_estimates.append(
                        OrderBookSizeEstimate(
                            source_label="OKX Historical L2 400lv (module=4)",
                            sample_days_or_hours=f"{len(archives)} daily archives queried",
                            sample_raw_bytes=0,
                            sample_clean_bytes=0,
                            target_coins=len(core_assets),
                            target_days=n_days,
                            projected_raw_gb=est_raw_gb,
                            projected_clean_gb=est_clean_gb,
                            projected_total_gb=est_total_gb,
                            within_budget=False,
                            free_disk_gb=free_gb,
                            budget_message=msg,
                        )
                    )
                    log_waiting_for_dom(
                        "D4",
                        f"OKX historical L2 400lv archive ({s_d}..{e_d}, {len(archives)} daily files, "
                        f"{est_raw_gb:.1f} GB raw) exceeds disk cap ({msg}); kept validated sample only.",
                    )
                    chosen = []
                else:
                    chosen = archives

            for item in chosen:
                aid = normalize_asset_id(item["instId"])
                fname = str(item["filename"])
                raw_tar = r_dir / "okx_history" / item["instId"] / fname
                resume_key = f"okx_history:{fname}"
                if state.is_done(resume_key) and raw_tar.is_file():
                    summary.skipped_resumed += 1
                    f_bytes = raw_tar.stat().st_size
                else:
                    f_bytes = okx_c.download_archive_to_path(item["url"], raw_tar)
                    state.mark_done(resume_key)

                summary.raw_bytes += f_bytes
                okx_hist_raw_bytes += f_bytes
                okx_hist_days_sampled += 1
                local_stats = {}
                df_part = parse_okx_history_tar_gz(
                    raw_tar,
                    aid,
                    top_levels=top_levels,
                    sample_interval_seconds=sample_interval_seconds,
                    source=OKX_HISTORY_SOURCE,
                    stats=local_stats,
                )
                _merge_stats(summary, local_stats)
                if not df_part.empty:
                    asset_frames[aid].append(df_part)
                    okx_hist_clean_bytes_est += max(int(len(df_part) * 28), 1024)

            if mode == "sample" and archives:
                # Extrapolate full March 2023 -> today OKX footprint from the queried 7-day metadata
                total_7d_mb = sum(float(a["sizeMB"]) for a in archives)
                unique_days = max(len({str(a["dateTs"]) for a in archives}), 1)
                avg_daily_bytes = (total_7d_mb / unique_days) * (1024**2)
                full_okx_days = max((today_utc - date.fromisoformat(DEFAULT_OKX_START_DATE)).days, 1)
                clean_ratio = (
                    (okx_hist_clean_bytes_est / okx_hist_raw_bytes)
                    if okx_hist_raw_bytes > 0
                    else 0.015
                )
                est_okx = estimate_full_history_size(
                    source_label="OKX Historical L2 400lv (2023-03-01 to present)",
                    sample_raw_bytes=int(avg_daily_bytes * unique_days),
                    sample_clean_bytes=int(avg_daily_bytes * unique_days * clean_ratio),
                    sample_units=float(unique_days),
                    target_units=float(full_okx_days),
                    target_coins=len(core_assets),
                    target_days=full_okx_days,
                    sample_description=f"{unique_days}d x {len(core_assets)} coins ({len(archives)} tar.gz files)",
                    data_dir=c_dir,
                )
                summary.size_estimates.append(est_okx)

        # Write per-asset clean Parquet files
        for asset_id, frames in asset_frames.items():
            if not frames:
                continue
            out_path = c_dir / f"{asset_file_stem(asset_id)}_orderbook.parquet"
            df_clean, clean_sz = _write_clean_asset_parquet(frames, out_path)
            _record_clean_summary(summary, df_clean, out_path, clean_sz)

        # Extrapolate full CryptoHFTData footprint from real downloaded hours
        if chd_hours_sampled > 0:
            full_chd_days = max((today_utc - date.fromisoformat(DEFAULT_CHD_START_DATE)).days, 1)
            target_hours = float(full_chd_days * 24 * len(core_assets))
            est_chd = estimate_full_history_size(
                source_label=f"CryptoHFTData {chd_exchange} (2025-06-28 to present)",
                sample_raw_bytes=chd_raw_bytes,
                sample_clean_bytes=max(chd_clean_bytes_est, summary.clean_bytes),
                sample_units=float(chd_hours_sampled),
                target_units=target_hours,
                target_coins=len(core_assets),
                target_days=full_chd_days,
                sample_description=f"{chd_hours_sampled} coin-hours sampled",
                data_dir=c_dir,
            )
            summary.size_estimates.append(est_chd)

        # Log to waiting-for-dom.md whenever any full-history estimate exceeds 20 GB cap
        for est in summary.size_estimates:
            if not est.within_budget:
                log_waiting_for_dom(
                    "D4",
                    f"{est.source_label} full download ({est.target_coins} coins × {est.target_days} days) "
                    f"estimated at {est.projected_total_gb:.1f} GB ({est.projected_raw_gb:.1f} GB raw + "
                    f"{est.projected_clean_gb:.2f} GB clean; {est.budget_message}). "
                    f"Validated sample kept on disk; resumable CLI ready in `src/ingest/d4_crypto_orderbook/downloader.py`.",
                )

        manifest = {
            "source": SOURCE_NAME,
            "mode": mode,
            "top_levels": top_levels,
            "sample_interval_seconds": sample_interval_seconds,
            "total_rows": summary.total_rows,
            "snapshots_kept": summary.snapshots_kept,
            "dropped_crossed": summary.dropped_crossed,
            "dropped_locked": summary.dropped_locked,
            "dropped_incomplete": summary.dropped_incomplete,
            "dropped_invalid_levels": summary.dropped_invalid_levels,
            "raw_bytes": summary.raw_bytes,
            "clean_bytes": summary.clean_bytes,
            "asset_row_counts": summary.asset_row_counts,
            "source_row_counts": summary.source_row_counts,
            "min_time": summary.min_time.isoformat() if summary.min_time is not None else None,
            "max_time": summary.max_time.isoformat() if summary.max_time is not None else None,
            "size_estimates": [
                {
                    "source_label": e.source_label,
                    "sample_days_or_hours": e.sample_days_or_hours,
                    "target_coins": e.target_coins,
                    "target_days": e.target_days,
                    "projected_raw_gb": round(e.projected_raw_gb, 3),
                    "projected_clean_gb": round(e.projected_clean_gb, 3),
                    "projected_total_gb": round(e.projected_total_gb, 3),
                    "within_budget": e.within_budget,
                    "free_disk_gb": round(e.free_disk_gb, 2),
                    "budget_message": e.budget_message,
                }
                for e in summary.size_estimates
            ],
        }
        (c_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    finally:
        if own_okx and okx_c is not None:
            okx_c.close()
        if own_chd and chd_c is not None:
            chd_c.close()

    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Task D4 Crypto L2 Order-Book Depth Downloader")
    parser.add_argument(
        "--mode",
        choices=("sample", "okx-live", "okx-history", "okx-stream-backfill", "cryptohftdata"),
        default="sample",
    )
    parser.add_argument("--symbols", nargs="*", help="Symbols (default: crypto_core from configs/assets.yaml)")
    parser.add_argument("--chd-exchange", default="okx_spot", help="CryptoHFTData exchange (e.g., okx_spot, binance_spot)")
    parser.add_argument("--start-date", default=None)
    parser.add_argument("--end-date", default=None)
    parser.add_argument("--sample-date", default=None, help="UTC date YYYY-MM-DD for sample mode")
    parser.add_argument("--sample-hours", nargs="*", type=int, default=[22], help="UTC hours 0..23 for sample mode")
    parser.add_argument("--top-levels", type=int, default=DEFAULT_TOP_LEVELS, help="Top bid/ask levels to keep (e.g., 5 or 10)")
    parser.add_argument("--sample-interval-seconds", type=int, default=DEFAULT_SAMPLE_INTERVAL_SECONDS)
    parser.add_argument("--live-snapshots", type=int, default=2, help="Number of OKX live /books rounds")
    parser.add_argument("--skip-okx-history-sample", action="store_true")
    parser.add_argument("--allow-over-budget", action="store_true")
    parser.add_argument("--drop-locked", action="store_true", help="Drop locked books (best_bid == best_ask)")
    parser.add_argument("--workers", type=int, default=1, help="Parallel worker processes for okx-stream-backfill")
    parser.add_argument("--progress-every", type=int, default=5, help="Print progress every N archives in stream mode")
    args = parser.parse_args(argv)

    summary = run_download(
        mode=args.mode,
        symbols=args.symbols,
        chd_exchange=args.chd_exchange,
        start_date=args.start_date,
        end_date=args.end_date,
        sample_hours=args.sample_hours,
        sample_date=args.sample_date,
        top_levels=args.top_levels,
        sample_interval_seconds=args.sample_interval_seconds,
        live_snapshots=args.live_snapshots,
        include_okx_history_sample=not args.skip_okx_history_sample,
        allow_over_budget=args.allow_over_budget,
        drop_locked=args.drop_locked,
        workers=args.workers,
        progress_every=args.progress_every,
    )
    print(
        json.dumps(
            {
                "total_rows": summary.total_rows,
                "snapshots_kept": summary.snapshots_kept,
                "dropped_crossed": summary.dropped_crossed,
                "raw_bytes": summary.raw_bytes,
                "clean_bytes": summary.clean_bytes,
                "asset_row_counts": summary.asset_row_counts,
                "source_row_counts": summary.source_row_counts,
                "budget_blocked": summary.budget_blocked,
                "clean_files": summary.clean_files,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
