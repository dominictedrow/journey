"""Alpaca Market Data v2 downloader for 1Day and 30Min equity/ETF bars (Task D1).

Design invariants:
- Paper-only credential guard: ALPACA_API_KEY_ID must start with 'PK'; keys are never printed.
- Single-symbol requests to avoid Alpaca multi-symbol rename deduplication (e.g. FB/META).
- Consistent corporate-action adjustment (`adjustment='all'`) across 1Day and 30Min bars.
- Free SIP recent guard: clamps `end` <= now_utc - 16 minutes to avoid 403 on recent prints.
- Raw API responses saved untouched as JSONL under `data/raw/d1_alpaca_bars/`.
- Clean Parquet files written strictly to `contracts.schemas.SERIES_SCHEMA` under
  `data/clean/d1_alpaca_bars/`, with `event_time = bar_close_utc` and
  `known_time = bar_close_utc + 1s >= event_time`.
- Resumable via `src.ingest.common.ResumeState` and disk-guarded via `check_disk_budget`.
"""

from __future__ import annotations

import argparse
import functools
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import numpy as np
import pandas as pd
import yaml

from contracts.calendar import get_xnys
from contracts.schemas import SERIES_SCHEMA, coerce_utc_timestamps, write_parquet
from contracts.validators import validate_series
from src.ingest.common import (
    RateLimitedClient,
    ResumeState,
    check_disk_budget,
    get_env_key,
    log_waiting_for_dom,
)
from src.paths import CONFIGS_DIR, DATA_CLEAN_DIR, DATA_RAW_DIR

SOURCE_NAME = "d1_alpaca_bars"
SERIES_SOURCE = "alpaca_sip_all"
ALPACA_DATA_URL = "https://data.alpaca.markets"
ALPACA_PAPER_URL = "https://paper-api.alpaca.markets"

DEFAULT_FEED = "sip"
DEFAULT_ADJUSTMENT = "all"
DEFAULT_RPS = 2.8  # ~168 req/min, safely under Alpaca Basic 200 req/min limit
PAGE_LIMIT = 10000
RECENT_GUARD_MINUTES = 16
DEFAULT_START_DATE = "2016-01-01"
MAX_PAGES_PER_SYMBOL = 500

NY_TZ = ZoneInfo("America/New_York")

FIELD_MAP_1D: tuple[tuple[str, str], ...] = (
    ("o", "open_1d"),
    ("h", "high_1d"),
    ("l", "low_1d"),
    ("c", "close_1d"),
    ("v", "volume_1d"),
)

FIELD_MAP_30M: tuple[tuple[str, str], ...] = (
    ("o", "open_30m"),
    ("h", "high_30m"),
    ("l", "low_30m"),
    ("c", "close_30m"),
    ("v", "volume_30m"),
)


@dataclass(frozen=True)
class SizeEstimate:
    """Projected disk footprint extrapolated from a real downloaded sample."""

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
    """Summary statistics from a download run."""

    timeframe_counts: dict[str, int] = field(default_factory=dict)
    symbol_row_counts: dict[str, int] = field(default_factory=dict)
    raw_bytes: int = 0
    clean_bytes: int = 0
    min_event_time: pd.Timestamp | None = None
    max_event_time: pd.Timestamp | None = None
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


def load_core_symbols(assets_yaml: Path | None = None) -> list[str]:
    """Load deduplicated SPY + 9 country ETFs + 11 sector ETFs + 10 Fat Caps + DAT stocks."""
    cfg_path = assets_yaml or (CONFIGS_DIR / "assets.yaml")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    ordered: list[str] = []
    ordered.append(cfg["benchmarks"]["sp500"])
    ordered.extend(cfg["international_etfs"].values())
    ordered.extend(cfg["sector_etfs"].values())
    ordered.extend(cfg["fat_caps"])
    ordered.extend(cfg["dat_stocks"])
    return list(dict.fromkeys(str(s).strip().upper() for s in ordered if str(s).strip()))


def load_symbols_from_file(path: Path) -> list[str]:
    """Load unique equity ticker symbols from a CSV/Parquet/txt file."""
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


def load_full_universe_symbols(
    assets_yaml: Path | None = None,
    d12_intervals_path: Path | None = None,
) -> list[str]:
    """Load deduplicated union of core symbols (36) + all D12 historical & current S&P 500 symbols."""
    ordered = list(load_core_symbols(assets_yaml))
    iv_path = d12_intervals_path or (DATA_CLEAN_DIR / "d12_sp500_membership" / "membership_intervals.parquet")
    if iv_path.is_file():
        ordered.extend(load_symbols_from_file(iv_path))
    return list(dict.fromkeys(s.strip().upper() for s in ordered if s.strip()))


def to_alpaca_symbol(symbol: str) -> str:
    """Convert canonical share-class ticker (e.g., BRK-B or BRK.B) to Alpaca dot-notation query symbol."""
    return symbol.strip().upper().replace("-", ".")


def _parse_utc(ts_str: str) -> pd.Timestamp:
    ts = pd.Timestamp(ts_str)
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


@functools.lru_cache(maxsize=8192)
def _session_bounds_for_date(d: date) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    cal = get_xnys()
    ny_day = pd.Timestamp(d)
    if ny_day < cal.first_session or ny_day > cal.last_session:
        return None
    if not cal.is_session(ny_day):
        return None
    s_open = pd.Timestamp(cal.session_open(ny_day)).tz_convert("UTC")
    s_close = pd.Timestamp(cal.session_close(ny_day)).tz_convert("UTC")
    return s_open, s_close


def _session_bounds_utc(ny_day: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    return _session_bounds_for_date(ny_day.date())


def _bar_close_utc(bar_start_utc: pd.Timestamp, timeframe: str, *, rth_only: bool) -> pd.Timestamp | None:
    """Compute exact UTC bar close time; returns None if filtered out by RTH check."""
    ny_dt = bar_start_utc.tz_convert(NY_TZ)
    ny_day = pd.Timestamp(ny_dt.date())
    bounds = _session_bounds_utc(ny_day)

    if timeframe == "1Day":
        if bounds is not None:
            return bounds[1]
        # Fallback outside calendar bounds: 16:00 America/New_York
        close_ny = datetime(ny_day.year, ny_day.month, ny_day.day, 16, 0, tzinfo=NY_TZ)
        return pd.Timestamp(close_ny).tz_convert("UTC")

    if timeframe == "30Min":
        if bounds is not None:
            s_open, s_close = bounds
            if s_open <= bar_start_utc < s_close:
                return min(bar_start_utc + pd.Timedelta(minutes=30), s_close)
            if rth_only:
                return None
            return bar_start_utc + pd.Timedelta(minutes=30)
        if rth_only:
            return None
        return bar_start_utc + pd.Timedelta(minutes=30)

    raise ValueError(f"Unsupported timeframe '{timeframe}'; expected '1Day' or '30Min'")


@functools.lru_cache(maxsize=1)
def _get_xnys_bounds_maps() -> tuple[dict[date, int], dict[date, int]]:
    """Precompute UTC nanosecond (open_ns, close_ns) lookup maps for every XNYS calendar session."""
    cal = get_xnys()
    sessions = cal.sessions
    opens = pd.DatetimeIndex(cal.opens).tz_convert("UTC").as_unit("ns").asi8
    closes = pd.DatetimeIndex(cal.closes).tz_convert("UTC").as_unit("ns").asi8
    dates = [pd.Timestamp(s).date() for s in sessions]
    return dict(zip(dates, opens.tolist())), dict(zip(dates, closes.tolist()))


def normalize_bars_to_series(
    symbol: str,
    timeframe: str,
    raw_bars: Sequence[dict[str, Any]],
    *,
    rth_only: bool = True,
    source: str = SERIES_SOURCE,
) -> pd.DataFrame:
    """Convert raw Alpaca bar dicts into a validated SERIES_SCHEMA DataFrame.

    Sets `event_time` = bar close UTC and `known_time` = `event_time + 1s`.
    """
    field_map = FIELD_MAP_1D if timeframe == "1Day" else FIELD_MAP_30M if timeframe == "30Min" else None
    if field_map is None:
        raise ValueError(f"Unsupported timeframe '{timeframe}'")

    if not raw_bars:
        empty = pd.DataFrame(
            {
                "asset_id": pd.Series(dtype="object"),
                "event_time": pd.Series(dtype="datetime64[ns, UTC]"),
                "known_time": pd.Series(dtype="datetime64[ns, UTC]"),
                "field": pd.Series(dtype="object"),
                "value": pd.Series(dtype="float64"),
                "source": pd.Series(dtype="object"),
            }
        )
        return empty

    sym = symbol.strip().upper()
    open_map, close_map = _get_xnys_bounds_maps()

    starts = pd.to_datetime([str(b["t"]) for b in raw_bars], utc=True).as_unit("ns")
    start_ns = starts.asi8
    ny_dates = starts.tz_convert(NY_TZ).date

    s_open_ns = np.fromiter((open_map.get(d, -1) for d in ny_dates), dtype=np.int64, count=len(raw_bars))
    s_close_ns = np.fromiter((close_map.get(d, -1) for d in ny_dates), dtype=np.int64, count=len(raw_bars))

    if timeframe == "1Day":
        close_ns = s_close_ns.copy()
        missing = close_ns < 0
        if missing.any():
            for idx in np.flatnonzero(missing):
                d = ny_dates[idx]
                fallback_utc = datetime(d.year, d.month, d.day, 16, 0, tzinfo=NY_TZ).astimezone(UTC)
                close_ns[idx] = int(pd.Timestamp(fallback_utc).value)
        kept_bars: Sequence[dict[str, Any]] = raw_bars
    else:
        step_ns = np.int64(30 * 60 * 1_000_000_000)
        in_rth = (s_open_ns >= 0) & (start_ns >= s_open_ns) & (start_ns < s_close_ns)
        if rth_only:
            if not in_rth.any():
                return normalize_bars_to_series(symbol, timeframe, [], rth_only=rth_only, source=source)
            close_ns = np.minimum(start_ns[in_rth] + step_ns, s_close_ns[in_rth])
            kept_bars = [b for b, keep in zip(raw_bars, in_rth) if keep]
        else:
            close_ns = np.where(in_rth, np.minimum(start_ns + step_ns, s_close_ns), start_ns + step_ns)
            kept_bars = raw_bars

    ev_idx = pd.to_datetime(close_ns, unit="ns", utc=True)
    kn_idx = pd.to_datetime(close_ns + np.int64(1_000_000_000), unit="ns", utc=True)
    chunks: list[pd.DataFrame] = []

    for raw_key, field_name in field_map:
        vals = np.fromiter(
            (float(b[raw_key]) if b.get(raw_key) is not None else np.nan for b in kept_bars),
            dtype=np.float64,
            count=len(kept_bars),
        )
        valid = np.isfinite(vals)
        if not valid.any():
            continue
        chunks.append(
            pd.DataFrame(
                {
                    "asset_id": sym,
                    "event_time": ev_idx[valid],
                    "known_time": kn_idx[valid],
                    "field": field_name,
                    "value": vals[valid],
                    "source": source,
                }
            )
        )

    if not chunks:
        return normalize_bars_to_series(symbol, timeframe, [], rth_only=rth_only, source=source)

    df = pd.concat(chunks, ignore_index=True)
    df = coerce_utc_timestamps(df, ("event_time", "known_time"))
    df = (
        df.sort_values(["event_time", "field"])
        .drop_duplicates(subset=["asset_id", "field", "event_time"], keep="first")
        .reset_index(drop=True)
    )
    validate_series(df, allow_nan_values=False)
    return df


class AlpacaBarsClient:
    """Thin rate-limited Alpaca v2 stock bars client (single-symbol, paginated, SIP-guarded)."""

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
        self.data_url = data_url.rstrip("/")
        self._headers = {"APCA-API-KEY-ID": key_id, "APCA-API-SECRET-KEY": secret}
        self._clock = clock or (lambda: datetime.now(UTC))
        self._owns_client = http_client is None
        self._client = http_client or RateLimitedClient(rps=rps, headers=self._headers)

    def close(self) -> None:
        if self._owns_client and hasattr(self._client, "close"):
            self._client.close()

    def __enter__(self) -> "AlpacaBarsClient":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def clamped_end_utc(self, end: date | datetime | str | None) -> str:
        """Clamp end timestamp to at least 16 minutes before now (free SIP delay guard)."""
        guard = self._clock() - timedelta(minutes=RECENT_GUARD_MINUTES)
        if end is not None:
            if isinstance(end, str):
                parsed = pd.Timestamp(end)
                if parsed.tzinfo is None:
                    # Treat date-only string as end-of-day NY
                    stop = datetime(parsed.year, parsed.month, parsed.day, 23, 59, 59, tzinfo=NY_TZ).astimezone(
                        UTC
                    )
                else:
                    stop = parsed.tz_convert(UTC).to_pydatetime()
            elif isinstance(end, datetime):
                stop = end.astimezone(UTC) if end.tzinfo else end.replace(tzinfo=UTC)
            else:
                stop = datetime(end.year, end.month, end.day, 23, 59, 59, tzinfo=NY_TZ).astimezone(UTC)
            guard = min(guard, stop)
        return guard.strftime("%Y-%m-%dT%H:%M:%SZ")

    def fetch_symbol_bars(
        self,
        symbol: str,
        timeframe: str,
        start: date | datetime | str,
        end: date | datetime | str | None = None,
        *,
        feed: str = DEFAULT_FEED,
        adjustment: str = DEFAULT_ADJUSTMENT,
        limit: int = PAGE_LIMIT,
        max_pages: int = MAX_PAGES_PER_SYMBOL,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """Fetch all bars for one symbol, returning (bars, raw_json_page_strings)."""
        query_sym = to_alpaca_symbol(symbol)
        if isinstance(start, datetime):
            start_iso = (start.astimezone(UTC) if start.tzinfo else start.replace(tzinfo=UTC)).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            )
        elif isinstance(start, date):
            start_iso = f"{start.isoformat()}T00:00:00Z"
        else:
            start_iso = str(start)

        end_iso = self.clamped_end_utc(end)
        url = f"{self.data_url}/v2/stocks/bars"
        bars: list[dict[str, Any]] = []
        raw_pages: list[str] = []
        token: str | None = None
        seen_tokens: set[str] = set()

        for _ in range(max_pages):
            params: dict[str, Any] = {
                "symbols": query_sym,
                "timeframe": timeframe,
                "start": start_iso,
                "end": end_iso,
                "adjustment": adjustment,
                "feed": feed,
                "limit": limit,
            }
            if token:
                params["page_token"] = token
            resp = self._client.get(url, params=params, headers=self._headers)
            if resp.status_code in (400, 404, 422):
                # Unserved / invalid historical delisted ticker on Alpaca SIP
                raw_pages.append(resp.text)
                return bars, raw_pages
            try:
                resp.raise_for_status()
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code in (400, 404, 422):
                    raw_pages.append(resp.text)
                    return bars, raw_pages
                raise
            raw_text = resp.text
            raw_pages.append(raw_text)
            payload = resp.json()
            bars_map = payload.get("bars") or {}
            sym_bars = bars_map.get(query_sym) or bars_map.get(symbol.strip().upper()) or []
            bars.extend(sym_bars)

            next_token = payload.get("next_page_token")
            if not next_token:
                return bars, raw_pages
            if next_token in seen_tokens:
                raise RuntimeError(f"Repeated Alpaca page_token for {query_sym} ({timeframe})")
            seen_tokens.add(next_token)
            token = next_token

        raise RuntimeError(f"Exceeded max_pages={max_pages} fetching {query_sym} ({timeframe})")


def _write_raw_jsonl(raw_path: Path, raw_pages: Sequence[str]) -> int:
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = raw_path.with_suffix(raw_path.suffix + ".tmp")
    content = "\n".join(page.rstrip("\r\n") for page in raw_pages) + ("\n" if raw_pages else "")
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(raw_path)
    return raw_path.stat().st_size


def estimate_full_history_size(
    *,
    sample_raw_bytes: int,
    sample_clean_bytes: int,
    sample_symbols: int,
    sample_days: int,
    target_symbols: int,
    target_years: float = 11.0,
    trading_days_per_year: int = 252,
    data_dir: Path | None = None,
) -> SizeEstimate:
    """Extrapolate full 2016-to-now disk footprint from a downloaded sample."""
    eff_days = max(sample_days, 1)
    eff_syms = max(sample_symbols, 1)
    scale = (target_symbols / eff_syms) * ((target_years * trading_days_per_year) / eff_days)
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


def run_download(
    *,
    symbols: Sequence[str],
    timeframes: Sequence[str],
    start_date: str,
    end_date: str | None = None,
    raw_dir: Path | None = None,
    clean_dir: Path | None = None,
    resume_file: Path | None = None,
    rth_only: bool = True,
    feed: str = DEFAULT_FEED,
    adjustment: str = DEFAULT_ADJUSTMENT,
    rps: float = DEFAULT_RPS,
    client: AlpacaBarsClient | None = None,
    progress_every: int = 0,
) -> DownloadSummary:
    """Resumably download raw JSONL and clean SERIES_SCHEMA Parquet for (symbols x timeframes)."""
    raw_root = raw_dir or (DATA_RAW_DIR / SOURCE_NAME)
    clean_root = clean_dir or (DATA_CLEAN_DIR / SOURCE_NAME)
    raw_root.mkdir(parents=True, exist_ok=True)
    clean_root.mkdir(parents=True, exist_ok=True)

    end_tag = end_date or "now"
    state_path = resume_file or (raw_root / f"resume_{start_date}_{end_tag}.json")
    state = ResumeState(state_path)
    summary = DownloadSummary()

    owns_client = client is None
    if client is None:
        key_id, secret = load_alpaca_credentials()
        client = AlpacaBarsClient(key_id, secret, rps=rps)

    try:
        total_syms = len(symbols)
        for tf in timeframes:
            summary.timeframe_counts.setdefault(tf, 0)
            tf_raw_dir = raw_root / tf
            tf_raw_dir.mkdir(parents=True, exist_ok=True)

            for idx, raw_sym in enumerate(symbols, start=1):
                sym = raw_sym.strip().upper()
                item_key = f"{sym}:{tf}:{start_date}:{end_tag}"
                raw_path = tf_raw_dir / f"{sym}_{start_date}_{end_tag}.jsonl"
                clean_path = clean_root / f"{sym}_{tf}.parquet"

                if state.is_done(item_key) and raw_path.is_file() and clean_path.is_file():
                    summary.skipped_resumed += 1
                    existing = pd.read_parquet(clean_path, columns=["event_time"])
                    n_rows = len(existing)
                    summary.timeframe_counts[tf] += n_rows
                    summary.symbol_row_counts[item_key] = n_rows
                    summary.raw_bytes += raw_path.stat().st_size
                    summary.clean_bytes += clean_path.stat().st_size
                    if n_rows > 0:
                        ev = pd.to_datetime(existing["event_time"], utc=True)
                        s_min, s_max = ev.min(), ev.max()
                        summary.min_event_time = s_min if summary.min_event_time is None else min(summary.min_event_time, s_min)
                        summary.max_event_time = s_max if summary.max_event_time is None else max(summary.max_event_time, s_max)
                    else:
                        summary.empty_symbols.append(f"{sym}:{tf}")
                    continue

                bars, raw_pages = client.fetch_symbol_bars(
                    sym,
                    tf,
                    start_date,
                    end_date,
                    feed=feed,
                    adjustment=adjustment,
                )
                raw_sz = _write_raw_jsonl(raw_path, raw_pages)
                summary.raw_bytes += raw_sz

                df = normalize_bars_to_series(sym, tf, bars, rth_only=rth_only)
                if df.empty:
                    summary.empty_symbols.append(f"{sym}:{tf}")
                    # Write valid empty schema parquet so resume knows it completed cleanly
                    empty_tbl = SERIES_SCHEMA.empty_table()
                    import pyarrow.parquet as pq

                    tmp_pq = clean_path.with_suffix(".parquet.tmp")
                    pq.write_table(empty_tbl, tmp_pq, compression="zstd")
                    tmp_pq.replace(clean_path)
                else:
                    tmp_pq = clean_path.with_suffix(".parquet.tmp")
                    write_parquet(df, tmp_pq, "series")
                    tmp_pq.replace(clean_path)
                    validate_series(df, allow_nan_values=False)

                    s_min = df["event_time"].min()
                    s_max = df["event_time"].max()
                    summary.min_event_time = s_min if summary.min_event_time is None else min(summary.min_event_time, s_min)
                    summary.max_event_time = s_max if summary.max_event_time is None else max(summary.max_event_time, s_max)

                n_rows = len(df)
                summary.timeframe_counts[tf] += n_rows
                summary.symbol_row_counts[item_key] = n_rows
                summary.clean_bytes += clean_path.stat().st_size
                state.mark_done(item_key)
                if progress_every > 0 and (idx % progress_every == 0 or idx == total_syms):
                    print(
                        f"[D1 {tf}] {idx}/{total_syms} ({sym}) rows={summary.timeframe_counts[tf]:,} "
                        f"empty={len(summary.empty_symbols)} raw_mb={summary.raw_bytes / 1e6:.1f} "
                        f"clean_mb={summary.clean_bytes / 1e6:.1f}",
                        flush=True,
                    )
    finally:
        if owns_client:
            client.close()

    return summary


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Task D1: Alpaca 1Day & 30Min bar downloader")
    p.add_argument(
        "--mode",
        choices=("sample", "backfill-1d", "backfill-30m", "backfill-all", "custom"),
        default="sample",
        help="Download preset or custom run",
    )
    p.add_argument(
        "--universe",
        choices=("core", "full"),
        default="core",
        help="Symbol universe when --symbols/--symbols-file not provided (core=36, full=core+D12 S&P 500)",
    )
    p.add_argument("--start", default=None, help="Start date YYYY-MM-DD (default: 7d ago for sample, 2016-01-01 for backfill)")
    p.add_argument("--end", default=None, help="End date YYYY-MM-DD (default: now - 16m guard)")
    p.add_argument("--timeframes", nargs="+", default=None, help="Timeframes (1Day, 30Min)")
    p.add_argument("--symbols", nargs="+", default=None, help="Explicit list of ticker symbols")
    p.add_argument("--symbols-file", type=Path, default=None, help="Path to CSV/Parquet/txt symbol list")
    p.add_argument("--rps", type=float, default=DEFAULT_RPS, help="HTTP requests per second limit")
    p.add_argument("--progress-every", type=int, default=25, help="Print progress every N symbols (0 to disable)")
    p.add_argument("--include-extended-hours", action="store_true", help="Keep pre/post-market 30Min bars in clean Parquet")
    p.add_argument("--log-waiting-for-dom", action="store_true", help="Append size-budget note to reports/waiting-for-dom.md if needed")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.symbols:
        symbols = [s.strip().upper() for s in args.symbols]
    elif args.symbols_file:
        symbols = load_symbols_from_file(args.symbols_file)
    elif args.universe == "full":
        symbols = load_full_universe_symbols()
    else:
        symbols = load_core_symbols()

    now_utc = datetime.now(UTC)
    if args.mode == "sample":
        start = args.start or (now_utc.date() - timedelta(days=9)).isoformat()
        end = args.end
        timeframes = args.timeframes or ["1Day", "30Min"]
    elif args.mode == "backfill-1d":
        start = args.start or DEFAULT_START_DATE
        end = args.end
        timeframes = args.timeframes or ["1Day"]
    elif args.mode == "backfill-30m":
        start = args.start or DEFAULT_START_DATE
        end = args.end
        timeframes = args.timeframes or ["30Min"]
    elif args.mode == "backfill-all":
        start = args.start or DEFAULT_START_DATE
        end = args.end
        timeframes = args.timeframes or ["1Day", "30Min"]
    else:
        start = args.start or DEFAULT_START_DATE
        end = args.end
        timeframes = args.timeframes or ["1Day", "30Min"]

    summary = run_download(
        symbols=symbols,
        timeframes=timeframes,
        start_date=start,
        end_date=end,
        rth_only=not args.include_extended_hours,
        rps=args.rps,
        progress_every=args.progress_every,
    )
    print(
        json.dumps(
            {
                "mode": args.mode,
                "symbols": len(symbols),
                "timeframes": summary.timeframe_counts,
                "raw_bytes": summary.raw_bytes,
                "clean_bytes": summary.clean_bytes,
                "min_event_time": summary.min_event_time.isoformat() if summary.min_event_time else None,
                "max_event_time": summary.max_event_time.isoformat() if summary.max_event_time else None,
                "skipped_resumed": summary.skipped_resumed,
                "empty_symbols": summary.empty_symbols,
            },
            indent=2,
        )
    )
    if args.log_waiting_for_dom and args.mode == "sample":
        est = estimate_full_history_size(
            sample_raw_bytes=summary.raw_bytes,
            sample_clean_bytes=summary.clean_bytes,
            sample_symbols=len(symbols),
            sample_days=5,
            target_symbols=750,
        )
        if not est.within_budget:
            log_waiting_for_dom("D1", est.budget_message)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
