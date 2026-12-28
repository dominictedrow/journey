"""Alpaca News API v1beta1 downloader for stock & crypto news (Task D6).

Design invariants:
- Paper-only credential guard: ALPACA_API_KEY_ID must start with 'PK'; keys are never printed.
- Queries `https://data.alpaca.markets/v1beta1/news` with `include_content=true`,
  `exclude_contentless=false`, `sort=asc`, and `limit=50` (Alpaca News API max).
- Rate-limited <= 2.5 req/s (`DEFAULT_RPS = 2.4`, ~144 req/min, safely under 200 req/min).
- Saves every raw JSON response page untouched under `data/raw/d6_alpaca_news/`.
- Normalizes and deduplicates articles strictly to `contracts.schemas.ARTICLES_SCHEMA`
  under `data/clean/d6_alpaca_news/articles.parquet` with `source='alpaca_news'`,
  `published_time` in UTC, `known_time = published_time + 1s` (strictly >= published_time),
  and `body = None` whenever article content is missing or whitespace-only.
- Tracks missing/empty body counts and percentages in helper metadata and summary stats.
- Resumable at both window and page-token granularity via `src.ingest.common.ResumeState`,
  and disk-guarded via `src.ingest.common.check_disk_budget`.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from contracts.schemas import ARTICLES_COLUMNS, coerce_utc_timestamps, read_parquet, write_parquet
from contracts.validators import validate_articles
from src.ingest.common import (
    RateLimitedClient,
    ResumeState,
    check_disk_budget,
    get_env_key,
    log_waiting_for_dom,
)
from src.paths import DATA_CLEAN_DIR, DATA_RAW_DIR

SOURCE_NAME = "d6_alpaca_news"
ARTICLES_SOURCE = "alpaca_news"
ALPACA_NEWS_URL = "https://data.alpaca.markets/v1beta1/news"

DEFAULT_RPS = 2.4  # <= 2.5 req/s (~144 req/min), safely below Alpaca Basic 200 req/min
MAX_ALLOWED_RPS = 2.5
PAGE_LIMIT = 50  # Alpaca News API v1beta1 maximum limit per page
DEFAULT_START_DATE = "2015-01-01"
MAX_PAGES_PER_WINDOW = 5000


@dataclass(frozen=True)
class BodyTextStats:
    """Statistics on missing/empty body text across normalized articles."""

    total_articles: int
    present_body_count: int
    missing_body_count: int
    missing_body_pct: float
    has_missing_body_articles: bool


@dataclass(frozen=True)
class SizeEstimate:
    """Projected disk footprint extrapolated from a real downloaded sample."""

    sample_days: float
    sample_articles: int
    sample_raw_bytes: int
    sample_clean_bytes: int
    target_years: float
    projected_raw_gb: float
    projected_clean_gb: float
    projected_total_gb: float
    within_budget: bool
    free_disk_gb: float
    budget_message: str


@dataclass
class DownloadSummary:
    """Summary statistics from a D6 download/consolidation run."""

    windows_total: int = 0
    windows_completed: int = 0
    windows_skipped_resumed: int = 0
    pages_fetched: int = 0
    stopped_early_time_limit: bool = False
    raw_bytes: int = 0
    clean_bytes: int = 0
    body_stats: BodyTextStats = field(
        default_factory=lambda: BodyTextStats(0, 0, 0, 0.0, False)
    )
    min_published_time: pd.Timestamp | None = None
    max_published_time: pd.Timestamp | None = None
    min_known_time: pd.Timestamp | None = None
    max_known_time: pd.Timestamp | None = None
    discovered_earliest_time: pd.Timestamp | None = None
    clean_path: Path | None = None
    metadata_path: Path | None = None


def load_alpaca_credentials() -> tuple[str, str]:
    """Load and validate paper-only Alpaca credentials from environment / .env."""
    key_id = get_env_key("ALPACA_API_KEY_ID")
    secret = get_env_key("ALPACA_API_SECRET_KEY")
    if not key_id or not secret:
        raise ValueError("Missing ALPACA_API_KEY_ID or ALPACA_API_SECRET_KEY in environment/.env")
    if not key_id.startswith("PK"):
        raise ValueError("ALPACA_API_KEY_ID must be a paper trading key starting with 'PK'")
    return key_id, secret


def _parse_utc(ts_value: str | datetime | pd.Timestamp) -> pd.Timestamp:
    ts = pd.Timestamp(ts_value)
    if pd.isna(ts):
        raise ValueError(f"Invalid timestamp: {ts_value!r}")
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def _format_iso_utc(ts: datetime | pd.Timestamp) -> str:
    utc_ts = _parse_utc(ts)
    return utc_ts.strftime("%Y-%m-%dT%H:%M:%SZ")


def build_date_windows(
    start: str | datetime | pd.Timestamp,
    end: str | datetime | pd.Timestamp,
    *,
    window_days: int = 1,
) -> list[tuple[pd.Timestamp, pd.Timestamp, str]]:
    """Split [start, end) into deterministic UTC windows for resumable pagination."""
    if window_days <= 0:
        raise ValueError("window_days must be >= 1")
    start_ts = _parse_utc(start)
    end_ts = _parse_utc(end)
    if end_ts <= start_ts:
        return []

    windows: list[tuple[pd.Timestamp, pd.Timestamp, str]] = []
    cur = start_ts
    step = pd.Timedelta(days=window_days)
    while cur < end_ts:
        nxt = min(cur + step, end_ts)
        key = f"{cur.strftime('%Y%m%dT%H%M%SZ')}__{nxt.strftime('%Y%m%dT%H%M%SZ')}"
        windows.append((cur, nxt, key))
        cur = nxt
    return windows


class AlpacaNewsClient:
    """Rate-limited Alpaca News API v1beta1 client."""

    def __init__(
        self,
        api_key_id: str,
        api_secret_key: str,
        *,
        rps: float = DEFAULT_RPS,
        base_url: str = ALPACA_NEWS_URL,
        http_client: Any | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if not api_key_id.startswith("PK"):
            raise ValueError("ALPACA_API_KEY_ID must be a paper trading key starting with 'PK'")
        if rps <= 0:
            raise ValueError("rps must be positive")
        self.rps = min(float(rps), MAX_ALLOWED_RPS)
        self.base_url = base_url.rstrip("/")
        self._headers = {
            "APCA-API-KEY-ID": api_key_id,
            "APCA-API-SECRET-KEY": api_secret_key,
        }
        self._owns_client = http_client is None
        self._http = http_client or RateLimitedClient(rps=self.rps, timeout=30.0, headers=self._headers)
        self._clock = clock or (lambda: datetime.now(UTC))

    def close(self) -> None:
        if self._owns_client:
            self._http.close()

    def __enter__(self) -> "AlpacaNewsClient":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def now_utc(self) -> datetime:
        now = self._clock()
        if now.tzinfo is None:
            return now.replace(tzinfo=UTC)
        return now.astimezone(UTC)

    def fetch_page(
        self,
        *,
        start: str | datetime | pd.Timestamp,
        end: str | datetime | pd.Timestamp | None = None,
        symbols: Sequence[str] | None = None,
        page_token: str | None = None,
        limit: int = PAGE_LIMIT,
        sort: str = "asc",
        include_content: bool = True,
        exclude_contentless: bool = False,
    ) -> tuple[dict[str, Any], bytes]:
        """Fetch a single raw JSON page from Alpaca News API."""
        if limit < 1 or limit > PAGE_LIMIT:
            raise ValueError(f"limit must be between 1 and {PAGE_LIMIT}, got {limit}")

        params: dict[str, Any] = {
            "start": _format_iso_utc(start),
            "sort": sort,
            "limit": int(limit),
            "include_content": "true" if include_content else "false",
            "exclude_contentless": "true" if exclude_contentless else "false",
        }
        if end is not None:
            params["end"] = _format_iso_utc(end)
        if symbols:
            clean_syms = [str(s).strip().upper() for s in symbols if str(s).strip()]
            if clean_syms:
                params["symbols"] = ",".join(clean_syms)
        if page_token:
            params["page_token"] = page_token

        resp = self._http.get(self.base_url, params=params, headers=self._headers)
        resp.raise_for_status()
        payload = resp.json()
        raw_content = getattr(resp, "content", None)
        if isinstance(raw_content, (bytes, bytearray)):
            raw_bytes = bytes(raw_content)
        else:
            raw_text = getattr(resp, "text", None)
            raw_bytes = raw_text.encode("utf-8") if isinstance(raw_text, str) else json.dumps(payload).encode("utf-8")
        return payload, raw_bytes

    def fetch_window(
        self,
        *,
        start: str | datetime | pd.Timestamp,
        end: str | datetime | pd.Timestamp | None = None,
        symbols: Sequence[str] | None = None,
        limit: int = PAGE_LIMIT,
        max_pages: int = MAX_PAGES_PER_WINDOW,
    ) -> tuple[list[dict[str, Any]], list[bytes]]:
        """Fetch all pages in a time window with cycle detection."""
        articles: list[dict[str, Any]] = []
        raw_pages: list[bytes] = []
        seen_tokens: set[str] = set()
        token: str | None = None

        for _ in range(max_pages):
            payload, raw_bytes = self.fetch_page(
                start=start,
                end=end,
                symbols=symbols,
                page_token=token,
                limit=limit,
            )
            raw_pages.append(raw_bytes)
            articles.extend(payload.get("news", []) or [])
            next_token = payload.get("next_page_token")
            if not next_token:
                break
            if next_token in seen_tokens:
                raise RuntimeError(f"Repeated pagination token detected for Alpaca news: {next_token}")
            seen_tokens.add(next_token)
            token = next_token

        return articles, raw_pages


def _clean_symbols(raw_symbols: Any) -> list[str]:
    if not raw_symbols:
        return []
    if isinstance(raw_symbols, str):
        items = [raw_symbols]
    else:
        items = list(raw_symbols)
    out: list[str] = []
    seen: set[str] = set()
    for s in items:
        norm = str(s).strip().upper()
        if norm and norm not in seen:
            seen.add(norm)
            out.append(norm)
    return out


def _clean_body(raw_content: Any) -> str | None:
    if raw_content is None:
        return None
    text = str(raw_content).strip()
    return text if text else None


def flag_missing_body(df: pd.DataFrame) -> pd.Series:
    """Return a boolean Series (True where body text is missing or whitespace-only)."""
    if df.empty:
        return pd.Series(dtype=bool, index=df.index)
    body = df["body"]
    return body.isna() | (body.astype(str).str.strip() == "")


def compute_body_stats(df: pd.DataFrame) -> BodyTextStats:
    """Compute exact counts and percentage of articles lacking body text."""
    total = int(len(df))
    if total == 0:
        return BodyTextStats(
            total_articles=0,
            present_body_count=0,
            missing_body_count=0,
            missing_body_pct=0.0,
            has_missing_body_articles=False,
        )
    missing_mask = flag_missing_body(df)
    missing = int(missing_mask.sum())
    present = total - missing
    pct = round((missing / total) * 100.0, 4)
    return BodyTextStats(
        total_articles=total,
        present_body_count=present,
        missing_body_count=missing,
        missing_body_pct=pct,
        has_missing_body_articles=missing > 0,
    )


def normalize_news_to_articles(
    raw_articles: Iterable[dict[str, Any]],
    *,
    source: str = ARTICLES_SOURCE,
) -> pd.DataFrame:
    """Normalize raw Alpaca News API objects into the frozen ARTICLES_SCHEMA DataFrame.

    - `published_time`: UTC `created_at` (fallback `updated_at`).
    - `known_time`: UTC `published_time + 1s` (strictly > published_time; never event_time).
    - `body`: `content.strip()` when non-empty, else `None` (flagging missing body text).
    - Deduplicates by `article_id` and sorts deterministically by `(published_time, article_id)`.
    """
    rows: list[dict[str, Any]] = []
    for item in raw_articles:
        raw_id = item.get("id")
        if raw_id is None:
            continue
        article_id = str(raw_id).strip()
        if not article_id:
            continue

        ts_raw = item.get("created_at") or item.get("updated_at")
        if not ts_raw:
            continue
        pub_ts = _parse_utc(ts_raw)
        known_ts = pub_ts + pd.Timedelta(seconds=1)

        headline_raw = item.get("headline")
        headline = str(headline_raw).strip() if headline_raw is not None else ""
        if not headline:
            summary_raw = item.get("summary")
            headline = str(summary_raw).strip() if summary_raw is not None else ""
        if not headline:
            headline = "(untitled)"

        rows.append(
            {
                "article_id": article_id,
                "published_time": pub_ts,
                "known_time": known_ts,
                "symbols": _clean_symbols(item.get("symbols")),
                "headline": headline,
                "body": _clean_body(item.get("content")),
                "source": source,
            }
        )

    if not rows:
        empty = pd.DataFrame(columns=list(ARTICLES_COLUMNS))
        return coerce_utc_timestamps(empty, ("published_time", "known_time"))

    df = pd.DataFrame(rows, columns=list(ARTICLES_COLUMNS))
    df = coerce_utc_timestamps(df, ("published_time", "known_time"))
    df = df.drop_duplicates(subset=["article_id"], keep="first")
    df = df.sort_values(["published_time", "article_id"], kind="mergesort").reset_index(drop=True)
    return df


def consolidate_raw_to_clean(
    raw_dir: Path,
    clean_dir: Path,
    *,
    source: str = ARTICLES_SOURCE,
) -> tuple[pd.DataFrame, BodyTextStats, Path, Path, int]:
    """Read all untouched raw JSON page files under raw_dir and write articles.parquet + metadata."""
    json_files = sorted(p for p in Path(raw_dir).rglob("page_*.json") if p.is_file())
    raw_bytes = sum(p.stat().st_size for p in json_files)

    raw_articles: list[dict[str, Any]] = []
    for jf in json_files:
        payload = json.loads(jf.read_text(encoding="utf-8"))
        batch = payload.get("news", [])
        if isinstance(batch, list):
            raw_articles.extend(batch)

    df = normalize_news_to_articles(raw_articles, source=source)
    clean_dir = Path(clean_dir)
    clean_dir.mkdir(parents=True, exist_ok=True)
    out_parquet = clean_dir / "articles.parquet"
    write_parquet(df, out_parquet, "articles")

    # Round-trip through read_parquet + contract validator to verify persisted Parquet
    verified_df = read_parquet(out_parquet, "articles")
    validate_articles(verified_df)

    stats = compute_body_stats(verified_df)
    meta_path = clean_dir / "articles_metadata.json"
    meta_payload: dict[str, Any] = {
        "source": source,
        "raw_page_files": len(json_files),
        "raw_bytes": raw_bytes,
        "clean_bytes": out_parquet.stat().st_size if out_parquet.is_file() else 0,
        "min_published_time": (
            verified_df["published_time"].min().isoformat() if not verified_df.empty else None
        ),
        "max_published_time": (
            verified_df["published_time"].max().isoformat() if not verified_df.empty else None
        ),
        "min_known_time": (
            verified_df["known_time"].min().isoformat() if not verified_df.empty else None
        ),
        "max_known_time": (
            verified_df["known_time"].max().isoformat() if not verified_df.empty else None
        ),
        "body_text_stats": asdict(stats),
    }
    meta_path.write_text(json.dumps(meta_payload, indent=2, sort_keys=True), encoding="utf-8")
    return verified_df, stats, out_parquet, meta_path, raw_bytes


def consolidate_unified_articles(
    *,
    d6_path: Path | None = None,
    d7_path: Path | None = None,
    d11_8k_path: Path | None = None,
    output_path: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build unified ``data/clean/articles.parquet`` combining D6, D7, and D11 8-K articles.

    Concatenates all available clean article tables, deduplicates strictly on ``article_id``,
    sorts deterministically by ``(known_time, article_id)``, writes via ``write_parquet``,
    and validates via ``read_parquet`` + ``contracts.validators.validate_articles``.
    """
    inputs = [
        ("d6_alpaca_news", Path(d6_path) if d6_path else (DATA_CLEAN_DIR / "d6_alpaca_news" / "articles.parquet")),
        ("d7_gdelt_fed", Path(d7_path) if d7_path else (DATA_CLEAN_DIR / "d7_gdelt_fed" / "articles.parquet")),
        ("d11_sec_8k", Path(d11_8k_path) if d11_8k_path else (DATA_CLEAN_DIR / "d11_earnings" / "articles_8k.parquet")),
    ]
    out_pq = Path(output_path) if output_path else (DATA_CLEAN_DIR / "articles.parquet")
    out_pq.parent.mkdir(parents=True, exist_ok=True)

    frames: list[pd.DataFrame] = []
    input_counts: dict[str, int] = {}
    for label, path in inputs:
        if path.is_file():
            part = read_parquet(path, "articles")
            validate_articles(part)
            input_counts[label] = int(len(part))
            if not part.empty:
                frames.append(part)
        else:
            input_counts[label] = 0

    if frames:
        combined = pd.concat(frames, ignore_index=True)
        combined = coerce_utc_timestamps(combined, ("published_time", "known_time"))
        combined = (
            combined.sort_values(["known_time", "article_id"], kind="mergesort")
            .drop_duplicates(subset=["article_id"], keep="first")
            .reset_index(drop=True)
        )
    else:
        combined = coerce_utc_timestamps(
            pd.DataFrame(columns=list(ARTICLES_COLUMNS)),
            ("published_time", "known_time"),
        )

    validate_articles(combined)
    write_parquet(combined, out_pq, "articles")
    verified = read_parquet(out_pq, "articles")
    validate_articles(verified)

    meta = {
        "output_path": str(out_pq),
        "output_bytes": int(out_pq.stat().st_size),
        "total_rows": int(len(verified)),
        "input_counts": input_counts,
        "by_source": verified["source"].value_counts().to_dict() if not verified.empty else {},
        "min_published_time": verified["published_time"].min().isoformat() if not verified.empty else None,
        "max_published_time": verified["published_time"].max().isoformat() if not verified.empty else None,
        "min_known_time": verified["known_time"].min().isoformat() if not verified.empty else None,
        "max_known_time": verified["known_time"].max().isoformat() if not verified.empty else None,
    }
    return verified, meta


def estimate_full_history_size(
    *,
    sample_days: float,
    sample_articles: int,
    sample_raw_bytes: int,
    sample_clean_bytes: int,
    target_years: float = 12.0,
    data_dir: Path | None = None,
) -> SizeEstimate:
    """Extrapolate full multi-year disk size from a real downloaded sample and check disk budget."""
    eff_days = max(float(sample_days), 1.0)
    scale = (target_years * 365.25) / eff_days
    proj_raw_gb = (sample_raw_bytes * scale) / (1024**3)
    proj_clean_gb = (sample_clean_bytes * scale) / (1024**3)
    proj_total_gb = proj_raw_gb + proj_clean_gb
    within, free_gb, msg = check_disk_budget(proj_total_gb, data_dir=data_dir)
    return SizeEstimate(
        sample_days=sample_days,
        sample_articles=sample_articles,
        sample_raw_bytes=sample_raw_bytes,
        sample_clean_bytes=sample_clean_bytes,
        target_years=target_years,
        projected_raw_gb=proj_raw_gb,
        projected_clean_gb=proj_clean_gb,
        projected_total_gb=proj_total_gb,
        within_budget=within,
        free_disk_gb=free_gb,
        budget_message=msg,
    )


def run_download(
    *,
    start: str | datetime | pd.Timestamp = DEFAULT_START_DATE,
    end: str | datetime | pd.Timestamp | None = None,
    symbols: Sequence[str] | None = None,
    window_days: int = 1,
    raw_dir: Path | None = None,
    clean_dir: Path | None = None,
    state_path: Path | None = None,
    client: AlpacaNewsClient | None = None,
    resume: bool = True,
    discover_earliest: bool = True,
    max_runtime_seconds: float | None = None,
    max_pages_per_window: int = MAX_PAGES_PER_WINDOW,
    rps: float = DEFAULT_RPS,
) -> DownloadSummary:
    """Download Alpaca news incrementally with raw persistence, resume state, and clean Parquet output."""
    raw_root = Path(raw_dir) if raw_dir else (DATA_RAW_DIR / SOURCE_NAME)
    clean_root = Path(clean_dir) if clean_dir else (DATA_CLEAN_DIR / SOURCE_NAME)
    raw_root.mkdir(parents=True, exist_ok=True)
    clean_root.mkdir(parents=True, exist_ok=True)

    state = ResumeState(state_path or (raw_root / "resume_state.json"))
    owns_client = client is None
    if client is None:
        key_id, secret = load_alpaca_credentials()
        client = AlpacaNewsClient(key_id, secret, rps=rps)

    summary = DownloadSummary()
    t0 = time.monotonic()

    try:
        run_now = _parse_utc(client.now_utc())
        end_ts = _parse_utc(end) if end is not None else run_now
        windows = build_date_windows(start, end_ts, window_days=window_days)
        summary.windows_total = len(windows)

        effective_windows = windows
        if discover_earliest and len(windows) > 7 and not state.data.get("meta", {}).get("earliest_probed"):
            probe_payload, _ = client.fetch_page(
                start=start,
                end=end_ts,
                symbols=symbols,
                limit=1,
                sort="asc",
            )
            summary.pages_fetched += 1
            probe_news = probe_payload.get("news") or []
            meta = state.data.setdefault("meta", {})
            meta["earliest_probed"] = True
            if probe_news:
                first_raw = probe_news[0].get("created_at") or probe_news[0].get("updated_at")
                if first_raw:
                    earliest_ts = _parse_utc(first_raw)
                    summary.discovered_earliest_time = earliest_ts
                    meta["discovered_earliest_time"] = earliest_ts.isoformat()
                    cutoff = earliest_ts - pd.Timedelta(days=1)
                    for w_start, w_end, w_key in windows:
                        if w_end <= cutoff and w_end <= run_now and not state.is_done(w_key):
                            state.data.setdefault("completed", []).append(w_key)
                            summary.windows_skipped_resumed += 1
                    effective_windows = [w for w in windows if w[1] > cutoff]
            else:
                meta["discovered_earliest_time"] = None
                for _, w_end, w_key in windows:
                    if w_end <= run_now and not state.is_done(w_key):
                        state.data.setdefault("completed", []).append(w_key)
                        summary.windows_skipped_resumed += 1
                effective_windows = []
            state.save()
        elif state.data.get("meta", {}).get("discovered_earliest_time"):
            summary.discovered_earliest_time = _parse_utc(
                state.data["meta"]["discovered_earliest_time"]
            )

        cursors: dict[str, Any] = state.data.setdefault("cursors", {})

        for win_start, win_end, win_key in effective_windows:
            if resume and state.is_done(win_key):
                summary.windows_skipped_resumed += 1
                continue

            if max_runtime_seconds is not None and (time.monotonic() - t0) >= max_runtime_seconds:
                summary.stopped_early_time_limit = True
                break

            win_dir = raw_root / win_key
            win_dir.mkdir(parents=True, exist_ok=True)

            cur_state = cursors.get(win_key, {}) if resume else {}
            page_token: str | None = cur_state.get("next_page_token")
            page_idx: int = int(cur_state.get("page_idx", 0))
            seen_tokens: set[str] = set()
            if page_token:
                seen_tokens.add(page_token)

            window_finished = False
            for _ in range(max_pages_per_window):
                if max_runtime_seconds is not None and (time.monotonic() - t0) >= max_runtime_seconds:
                    summary.stopped_early_time_limit = True
                    break

                payload, raw_bytes = client.fetch_page(
                    start=win_start,
                    end=win_end,
                    symbols=symbols,
                    page_token=page_token,
                    limit=PAGE_LIMIT,
                )
                page_file = win_dir / f"page_{page_idx:05d}.json"
                page_file.write_bytes(raw_bytes)
                summary.pages_fetched += 1

                next_token = payload.get("next_page_token")
                if not next_token:
                    window_finished = True
                    break
                if next_token in seen_tokens:
                    raise RuntimeError(f"Repeated pagination token detected in {win_key}: {next_token}")
                seen_tokens.add(next_token)
                page_token = next_token
                page_idx += 1

                cursors[win_key] = {"next_page_token": page_token, "page_idx": page_idx}
                state.save()

            if summary.stopped_early_time_limit:
                break

            if window_finished:
                cursors.pop(win_key, None)
                if win_end <= run_now:
                    state.mark_done(win_key)
                else:
                    state.save()
                summary.windows_completed += 1

        df, stats, out_parquet, meta_path, total_raw_bytes = consolidate_raw_to_clean(
            raw_root, clean_root, source=ARTICLES_SOURCE
        )
        summary.raw_bytes = total_raw_bytes
        summary.clean_bytes = out_parquet.stat().st_size if out_parquet.is_file() else 0
        summary.body_stats = stats
        summary.clean_path = out_parquet
        summary.metadata_path = meta_path
        if not df.empty:
            summary.min_published_time = df["published_time"].min()
            summary.max_published_time = df["published_time"].max()
            summary.min_known_time = df["known_time"].min()
            summary.max_known_time = df["known_time"].max()

        return summary
    finally:
        if owns_client:
            client.close()


def _parse_cli(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Task D6 Alpaca News downloader")
    parser.add_argument(
        "--mode",
        choices=("sample", "backfill", "rebuild-clean", "consolidate-all"),
        default="sample",
        help="sample=7d sample + size estimate; backfill=full range; rebuild-clean=re-normalize raw JSON; consolidate-all=build unified data/clean/articles.parquet",
    )
    parser.add_argument("--start", default=DEFAULT_START_DATE, help="UTC start date/timestamp")
    parser.add_argument("--end", default=None, help="UTC end date/timestamp (default: now UTC)")
    parser.add_argument("--symbols", default=None, help="Optional comma-separated symbols filter")
    parser.add_argument("--window-days", type=int, default=1, help="Date window size in days (default: 1)")
    parser.add_argument("--max-seconds", type=float, default=None, help="Optional wall-clock budget in seconds")
    parser.add_argument("--rps", type=float, default=DEFAULT_RPS, help="Requests/sec cap (<= 2.5)")
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing ResumeState")
    parser.add_argument("--raw-dir", default=None, help="Override raw output directory")
    parser.add_argument("--clean-dir", default=None, help="Override clean output directory")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_cli(argv)
    raw_dir = Path(args.raw_dir) if args.raw_dir else (DATA_RAW_DIR / SOURCE_NAME)
    clean_dir = Path(args.clean_dir) if args.clean_dir else (DATA_CLEAN_DIR / SOURCE_NAME)
    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()] if args.symbols else None

    if args.mode == "consolidate-all":
        _, meta = consolidate_unified_articles()
        print(json.dumps(meta, indent=2))
        return 0

    if args.mode == "rebuild-clean":
        df, stats, out_pq, meta_path, raw_bytes = consolidate_raw_to_clean(raw_dir, clean_dir)
        print(
            json.dumps(
                {
                    "mode": "rebuild-clean",
                    "rows": len(df),
                    "raw_bytes": raw_bytes,
                    "clean_bytes": out_pq.stat().st_size,
                    "body_stats": asdict(stats),
                    "metadata_path": str(meta_path),
                },
                indent=2,
            )
        )
        return 0

    if args.mode == "sample":
        end_ts = _parse_utc(args.end) if args.end else _parse_utc(datetime.now(UTC))
        start_ts = end_ts - pd.Timedelta(days=7)
        summary = run_download(
            start=start_ts,
            end=end_ts,
            symbols=symbols,
            window_days=args.window_days,
            raw_dir=raw_dir,
            clean_dir=clean_dir,
            resume=not args.no_resume,
            max_runtime_seconds=args.max_seconds,
            rps=args.rps,
        )
        est = estimate_full_history_size(
            sample_days=7.0,
            sample_articles=summary.body_stats.total_articles,
            sample_raw_bytes=summary.raw_bytes,
            sample_clean_bytes=summary.clean_bytes,
            target_years=12.0,
            data_dir=clean_dir,
        )
        if not est.within_budget:
            log_waiting_for_dom(
                "D6",
                f"Projected Alpaca News full download size ({est.projected_total_gb:.2f} GB) failed disk guard: "
                f"{est.budget_message}. Kept 1-week sample.",
            )
        print(
            json.dumps(
                {
                    "mode": "sample",
                    "pages_fetched": summary.pages_fetched,
                    "windows_completed": summary.windows_completed,
                    "windows_skipped_resumed": summary.windows_skipped_resumed,
                    "raw_bytes": summary.raw_bytes,
                    "clean_bytes": summary.clean_bytes,
                    "body_stats": asdict(summary.body_stats),
                    "min_published_time": (
                        summary.min_published_time.isoformat() if summary.min_published_time else None
                    ),
                    "max_published_time": (
                        summary.max_published_time.isoformat() if summary.max_published_time else None
                    ),
                    "estimate_12y": asdict(est),
                },
                indent=2,
            )
        )
        return 0

    summary = run_download(
        start=args.start,
        end=args.end,
        symbols=symbols,
        window_days=args.window_days,
        raw_dir=raw_dir,
        clean_dir=clean_dir,
        resume=not args.no_resume,
        max_runtime_seconds=args.max_seconds,
        rps=args.rps,
    )
    print(
        json.dumps(
            {
                "mode": "backfill",
                "windows_total": summary.windows_total,
                "windows_completed": summary.windows_completed,
                "windows_skipped_resumed": summary.windows_skipped_resumed,
                "pages_fetched": summary.pages_fetched,
                "stopped_early_time_limit": summary.stopped_early_time_limit,
                "raw_bytes": summary.raw_bytes,
                "clean_bytes": summary.clean_bytes,
                "body_stats": asdict(summary.body_stats),
                "min_published_time": (
                    summary.min_published_time.isoformat() if summary.min_published_time else None
                ),
                "max_published_time": (
                    summary.max_published_time.isoformat() if summary.max_published_time else None
                ),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
