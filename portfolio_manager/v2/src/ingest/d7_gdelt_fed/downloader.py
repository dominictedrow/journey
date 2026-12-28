"""Resumable, rate-limited downloader for Federal Reserve FOMC statements & GDELT 2.0 Doc API news (Task D7).

Sources:
1. Federal Reserve (`federalreserve.gov`):
   - FOMC calendars (`fomccalendars.htm`) + historical year pages (`fomchistorical{year}.htm`, 2016–2020)
     + monetary policy RSS (`feeds/press_monetary.xml`) + individual statement HTML pages.
   - Extracts exact UTC release timestamps (e.g., 14:00 America/New_York = 18:00 EDT / 19:00 EST UTC,
     unscheduled releases such as 10:00 EST / 17:00 EDT / 08:00 EDT, or RSS `<pubDate>` fallback —
     never midnight dates alone).
   - Writes clean rows to BOTH:
     - `data/clean/d7_gdelt_fed/articles.parquet` (`ARTICLES_SCHEMA`, `source="fed_fomc"`)
     - `data/clean/d7_gdelt_fed/series.parquet` (`SERIES_SCHEMA`, `asset_id="MACRO"`,
       `field="fomc_statement_flag"` and `field="fomc_tone"`, `source="fed_fomc"`)
2. GDELT 2.0 Doc API (`https://api.gdeltproject.org/api/v2/doc/doc`):
   - Enforces GDELT's >= 5-second per-request rate limit (`DEFAULT_GDELT_RPS = 1 / 6.5`) and 429 backoff.
   - Saves untouched raw JSON responses under `data/raw/d7_gdelt_fed/gdelt/`.
   - Normalizes articles strictly to `ARTICLES_SCHEMA` (`source="gdelt"`, UTC `seendate`,
     `known_time = published_time + 15min` to respect GDELT's 15-minute batching cadence).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any
from urllib.parse import urljoin
from zoneinfo import ZoneInfo

import httpx
import pandas as pd
from bs4 import BeautifulSoup

from contracts.schemas import (
    ARTICLES_COLUMNS,
    SERIES_COLUMNS,
    coerce_utc_timestamps,
    read_parquet,
    write_parquet,
)
from contracts.validators import validate_articles, validate_series
from src.ingest.common import (
    RateLimitedClient,
    ResumeState,
    check_disk_budget,
    log_waiting_for_dom,
)
from src.paths import DATA_CLEAN_DIR, DATA_RAW_DIR

SOURCE_NAME = "d7_gdelt_fed"
ARTICLES_SOURCE_FED = "fed_fomc"
ARTICLES_SOURCE_GDELT = "gdelt"

FED_BASE_URL = "https://www.federalreserve.gov"
FED_CALENDARS_URL = f"{FED_BASE_URL}/monetarypolicy/fomccalendars.htm"
FED_HISTORICAL_URL_TEMPLATE = f"{FED_BASE_URL}/monetarypolicy/fomchistorical{{year}}.htm"
FED_RSS_URL = f"{FED_BASE_URL}/feeds/press_monetary.xml"

GDELT_DOC_URL = "https://api.gdeltproject.org/api/v2/doc/doc"
GDELT_MAX_RECORDS = 250
DEFAULT_GDELT_QUERY = (
    '(geopolitics OR "central bank" OR inflation OR tariffs OR sanctions OR '
    '"federal reserve" OR "rate hike" OR "rate cut") sourcelang:eng'
)

DEFAULT_FED_RPS = 2.0
DEFAULT_GDELT_RPS = 1.0 / 6.5  # GDELT enforces <= 1 req / 5s; 6.5s leaves safety margin
DEFAULT_GDELT_BATCH_LAG = pd.Timedelta(minutes=15)

NY_TZ = ZoneInfo("America/New_York")
_FIXED_TZ = {
    "EST": timezone(timedelta(hours=-5)),
    "EDT": timezone(timedelta(hours=-4)),
    "CST": timezone(timedelta(hours=-6)),
    "CDT": timezone(timedelta(hours=-5)),
}

_RELEASE_TIME_RE = re.compile(
    r"For\s+release\s+at\s+(\d{1,2}):(\d{2})\s*(a\.?m\.?|p\.?m\.?)\s*(EST|EDT|ET)?",
    re.IGNORECASE,
)
_MONTH_DATE_RE = re.compile(
    r"\b("
    r"January|February|March|April|May|June|July|August|September|October|November|December"
    r")\s+(\d{1,2}),\s+(20\d{2})\b"
)
_URL_DATE_RE = re.compile(r"monetary(20\d{2})(\d{2})(\d{2})([a-z0-9]*)")

_HAWKISH_PATTERNS = (
    r"\braise\b",
    r"\btighten(?:ing)?\b",
    r"\binflation remains elevated\b",
    r"\belevated inflation\b",
    r"\bupside risks?\b",
    r"\bfurther (?:policy )?firming\b",
    r"\badditional policy firming\b",
    r"\brestrictive\b",
    r"\bhigher for longer\b",
    r"\bincrease(?:d|s)? the target range\b",
)
_DOVISH_PATTERNS = (
    r"\blower(?:ed|ing)? the target range\b",
    r"\bcut(?:ting)?\b",
    r"\baccommodative\b",
    r"\bdownside risks?\b",
    r"\beasing\b",
    r"\bslowed\b",
    r"\bweakened\b",
    r"\bmoderated\b",
    r"\bsupportive\b",
    r"\bpatient\b",
)

_SYMBOL_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("USOIL", ("oil", "opec", "crude", "brent", "wti", "petroleum")),
    ("XAUUSD", ("gold", "bullion", "precious metal")),
    ("SPY", ("federal reserve", "fomc", "u.s. economy", "us economy", "wall street", "s&p 500", "treasury")),
    ("BTC/USD", ("bitcoin", "crypto", "cryptocurrency", "digital asset")),
)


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
    """Summary statistics from a D7 download/consolidation run."""

    fed_statements_discovered: int = 0
    fed_statements_fetched: int = 0
    fed_statements_resumed: int = 0
    fed_articles_count: int = 0
    fed_series_count: int = 0
    gdelt_windows_total: int = 0
    gdelt_windows_fetched: int = 0
    gdelt_windows_resumed: int = 0
    gdelt_windows_rate_limited: int = 0
    gdelt_windows_empty: int = 0
    gdelt_articles_count: int = 0
    raw_bytes: int = 0
    clean_articles_bytes: int = 0
    clean_series_bytes: int = 0
    articles_path: Path | None = None
    series_path: Path | None = None
    metadata_path: Path | None = None


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _parse_utc(ts_value: str | datetime | pd.Timestamp) -> pd.Timestamp:
    ts = pd.Timestamp(ts_value)
    if pd.isna(ts):
        raise ValueError(f"Invalid timestamp: {ts_value!r}")
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def _clean_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\xa0", " ").replace("\u202f", " ")).strip()


def _date_from_stem(stem_or_url: str) -> date | None:
    m = _URL_DATE_RE.search(stem_or_url)
    if not m:
        return None
    return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))


def parse_fed_release_datetime_utc(
    text: str,
    *,
    fallback_date: date | None = None,
    rss_pub_utc: datetime | pd.Timestamp | None = None,
) -> tuple[pd.Timestamp, str]:
    """Parse exact UTC release timestamp from a Fed statement page or RSS pubDate.

    Never returns a naive or midnight-only fallback for scheduled statements:
    1. Explicit `"For release at H:MM a.m./p.m. EST|EDT|ET"` + statement date -> exact UTC.
    2. RSS `<pubDate>` (exact timestamp) if HTML lacks explicit release time.
    3. Scheduled FOMC convention (`14:00 America/New_York`, DST-aware -> 18:00 or 19:00 UTC).
    """
    normalized = _clean_whitespace(text)
    parsed_date: date | None = fallback_date
    dm = _MONTH_DATE_RE.search(normalized)
    if dm:
        parsed_date = datetime.strptime(f"{dm.group(1)} {dm.group(2)} {dm.group(3)}", "%B %d %Y").date()

    tm = _RELEASE_TIME_RE.search(normalized)
    if tm and parsed_date is not None:
        hour = int(tm.group(1))
        minute = int(tm.group(2))
        ampm = tm.group(3).lower().replace(".", "")
        tz_label = (tm.group(4) or "ET").upper()
        if ampm == "pm" and hour != 12:
            hour += 12
        elif ampm == "am" and hour == 12:
            hour = 0
        tz = _FIXED_TZ.get(tz_label, NY_TZ)
        local_dt = datetime(parsed_date.year, parsed_date.month, parsed_date.day, hour, minute, tzinfo=tz)
        return pd.Timestamp(local_dt.astimezone(UTC)), f"html_explicit:{tz_label}"

    if rss_pub_utc is not None:
        return _parse_utc(rss_pub_utc), "rss_pubdate"

    if parsed_date is not None:
        local_dt = datetime(parsed_date.year, parsed_date.month, parsed_date.day, 14, 0, tzinfo=NY_TZ)
        return pd.Timestamp(local_dt.astimezone(UTC)), "scheduled_1400_et"

    raise ValueError("Unable to determine FOMC release timestamp from HTML, RSS, or filename")


def compute_fomc_tone(statement_text: str) -> float:
    """Deterministic, point-in-time lexical hawkish (+1) vs dovish (-1) score in [-1.0, 1.0]."""
    lowered = statement_text.lower()
    hawk = sum(len(re.findall(pat, lowered)) for pat in _HAWKISH_PATTERNS)
    dove = sum(len(re.findall(pat, lowered)) for pat in _DOVISH_PATTERNS)
    total = hawk + dove
    if total == 0:
        return 0.0
    score = (hawk - dove) / float(total)
    return max(-1.0, min(1.0, float(score)))


def extract_fomc_statement_links_from_calendars(html: str, base_url: str = FED_BASE_URL) -> list[str]:
    """Extract FOMC statement HTML URLs from `fomccalendars.htm` (excluding Implementation Notes/Minutes)."""
    soup = BeautifulSoup(html, "html.parser")
    urls: list[str] = []
    seen: set[str] = set()

    for row in soup.select(".fomc-meeting"):
        for a in row.find_all("a", href=True):
            href = a["href"].strip()
            if not re.search(r"/newsevents/pressreleases/monetary\d{8}[a-z0-9]*\.htm$", href, re.IGNORECASE):
                continue
            link_text = _clean_whitespace(a.get_text(" "))
            parent_text = _clean_whitespace(a.parent.get_text(" ")) if a.parent else ""
            is_main_stmt = (
                (link_text.upper() == "HTML" and "Statement:" in parent_text)
                or (
                    link_text.lower().startswith("statement")
                    and "longer-run" not in link_text.lower()
                    and "implementation" not in link_text.lower()
                )
            )
            if is_main_stmt:
                full = urljoin(base_url, href)
                if full not in seen:
                    seen.add(full)
                    urls.append(full)
    return urls


def extract_fomc_statement_links_from_historical(html: str, base_url: str = FED_BASE_URL) -> list[str]:
    """Extract FOMC statement HTML URLs from a `fomchistorical{year}.htm` page."""
    soup = BeautifulSoup(html, "html.parser")
    urls: list[str] = []
    seen: set[str] = set()

    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if not re.search(r"/newsevents/pressreleases/monetary\d{8}[a-z0-9]*\.htm$", href, re.IGNORECASE):
            continue
        link_text = _clean_whitespace(a.get_text(" "))
        lowered = link_text.lower()
        if (
            lowered.startswith("statement")
            and "longer-run" not in lowered
            and "implementation" not in lowered
        ):
            full = urljoin(base_url, href)
            if full not in seen:
                seen.add(full)
                urls.append(full)
    return urls


def parse_rss_items(xml_text: str) -> list[dict[str, Any]]:
    """Parse Federal Reserve `press_monetary.xml` RSS items with exact UTC `<pubDate>`."""
    root = ET.fromstring(xml_text.lstrip("\ufeff \t\r\n"))
    items: list[dict[str, Any]] = []
    for item in root.findall("./channel/item"):
        title = _clean_whitespace(item.findtext("title") or "")
        link = _clean_whitespace(item.findtext("link") or "")
        pub_raw = _clean_whitespace(item.findtext("pubDate") or "")
        desc = _clean_whitespace(item.findtext("description") or "")
        pub_utc: pd.Timestamp | None = None
        if pub_raw:
            dt = parsedate_to_datetime(pub_raw)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=UTC)
            pub_utc = pd.Timestamp(dt.astimezone(UTC))
        items.append({"title": title, "link": link, "pub_utc": pub_utc, "description": desc})
    return items


def parse_fomc_statement_html(
    html: str,
    url: str,
    *,
    rss_pub_utc: datetime | pd.Timestamp | None = None,
) -> dict[str, Any]:
    """Parse a single Fed FOMC statement HTML page into structured fields with exact UTC release time."""
    soup = BeautifulSoup(html, "html.parser")
    stem = Path(url).stem
    fallback_date = _date_from_stem(stem)

    article_div = soup.find("div", id="article") or soup.find("main") or soup.body or soup
    header_text = _clean_whitespace(article_div.get_text(" "))
    release_utc, time_source = parse_fed_release_datetime_utc(
        header_text,
        fallback_date=fallback_date,
        rss_pub_utc=rss_pub_utc,
    )

    h3 = article_div.find(["h3", "h2", "h1"])
    headline_base = _clean_whitespace(h3.get_text(" ")) if h3 else "Federal Reserve issues FOMC statement"
    headline = f"{headline_base} ({release_utc.strftime('%Y-%m-%d %H:%M UTC')})"

    # Extract clean paragraph text from the statement body
    body_paragraphs: list[str] = []
    content_container = article_div.find("div", class_=re.compile(r"col-xs-12\s+col-sm-8|article"))
    target = content_container if content_container is not None else article_div
    for p in target.find_all("p"):
        classes = " ".join(p.get("class") or [])
        if any(skip in classes for skip in ("article__time", "lastUpdate", "share")):
            continue
        p_txt = _clean_whitespace(p.get_text(" "))
        if not p_txt:
            continue
        if p_txt.lower().startswith("for release at") or p_txt.lower().startswith("last update:"):
            continue
        if _MONTH_DATE_RE.fullmatch(p_txt):
            continue
        body_paragraphs.append(p_txt)

    body = "\n\n".join(body_paragraphs).strip()
    if not body:
        body = header_text

    return {
        "article_id": f"{ARTICLES_SOURCE_FED}:{stem}",
        "url": url,
        "stem": stem,
        "release_utc": release_utc,
        "time_source": time_source,
        "headline": headline,
        "body": body,
        "tone": compute_fomc_tone(body),
    }


def normalize_fomc_statements(parsed_items: list[dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build validated `ARTICLES_SCHEMA` and `SERIES_SCHEMA` DataFrames from parsed FOMC statements."""
    if not parsed_items:
        empty_articles = coerce_utc_timestamps(
            pd.DataFrame(columns=list(ARTICLES_COLUMNS)), ("published_time", "known_time")
        )
        empty_series = coerce_utc_timestamps(
            pd.DataFrame(columns=list(SERIES_COLUMNS)), ("event_time", "known_time")
        )
        return empty_articles, empty_series

    dedup: dict[str, dict[str, Any]] = {}
    for item in parsed_items:
        aid = str(item["article_id"])
        existing = dedup.get(aid)
        if existing is None or _parse_utc(item["release_utc"]) < _parse_utc(existing["release_utc"]):
            dedup[aid] = item

    article_rows: list[dict[str, Any]] = []
    series_rows: list[dict[str, Any]] = []
    for item in sorted(dedup.values(), key=lambda r: (_parse_utc(r["release_utc"]), r["article_id"])):
        rel_utc = _parse_utc(item["release_utc"])
        article_rows.append(
            {
                "article_id": str(item["article_id"]),
                "published_time": rel_utc,
                "known_time": rel_utc,
                "symbols": ["MACRO", "SPY", "USD"],
                "headline": str(item["headline"]),
                "body": str(item["body"]),
                "source": ARTICLES_SOURCE_FED,
            }
        )
        series_rows.append(
            {
                "asset_id": "MACRO",
                "event_time": rel_utc,
                "known_time": rel_utc,
                "field": "fomc_statement_flag",
                "value": 1.0,
                "source": ARTICLES_SOURCE_FED,
            }
        )
        series_rows.append(
            {
                "asset_id": "MACRO",
                "event_time": rel_utc,
                "known_time": rel_utc,
                "field": "fomc_tone",
                "value": float(item["tone"]),
                "source": ARTICLES_SOURCE_FED,
            }
        )

    articles_df = coerce_utc_timestamps(
        pd.DataFrame(article_rows, columns=list(ARTICLES_COLUMNS)),
        ("published_time", "known_time"),
    )
    series_df = coerce_utc_timestamps(
        pd.DataFrame(series_rows, columns=list(SERIES_COLUMNS)),
        ("event_time", "known_time"),
    )
    validate_articles(articles_df)
    validate_series(series_df, allow_nan_values=False)
    return articles_df, series_df


def _infer_macro_symbols(headline: str) -> list[str]:
    lowered = headline.lower()
    syms = ["MACRO"]
    for sym, kws in _SYMBOL_KEYWORDS:
        if any(kw in lowered for kw in kws) and sym not in syms:
            syms.append(sym)
    return syms


def _parse_gdelt_seendate(raw_seendate: str) -> pd.Timestamp:
    s = raw_seendate.strip()
    if re.fullmatch(r"\d{8}T\d{6}Z", s):
        return pd.to_datetime(s, format="%Y%m%dT%H%M%SZ", utc=True)
    return _parse_utc(s)


def normalize_gdelt_articles(
    raw_articles: list[dict[str, Any]],
    *,
    batch_lag: pd.Timedelta = DEFAULT_GDELT_BATCH_LAG,
) -> pd.DataFrame:
    """Normalize raw GDELT Doc API article dicts into `ARTICLES_SCHEMA`."""
    if batch_lag < pd.Timedelta(0):
        raise ValueError("batch_lag must be non-negative")
    if not raw_articles:
        return coerce_utc_timestamps(
            pd.DataFrame(columns=list(ARTICLES_COLUMNS)),
            ("published_time", "known_time"),
        )

    # Deduplicate by URL-hash article_id first, then collapse syndicated (headline, published_time)
    # collisions across multiple wire/aggregator URLs (C2 remediation).
    dedup_url: dict[str, dict[str, Any]] = {}
    for item in raw_articles:
        url = str(item.get("url") or "").strip()
        seendate_raw = str(item.get("seendate") or "").strip()
        if not url or not seendate_raw:
            continue
        pub_ts = _parse_gdelt_seendate(seendate_raw)
        known_ts = pub_ts + batch_lag
        title = _clean_whitespace(str(item.get("title") or "")) or url
        digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:24]
        aid = f"{ARTICLES_SOURCE_GDELT}:{digest}"
        existing = dedup_url.get(aid)
        if existing is None or known_ts < existing["known_time"]:
            dedup_url[aid] = {
                "article_id": aid,
                "published_time": pub_ts,
                "known_time": known_ts,
                "symbols": _infer_macro_symbols(title),
                "headline": title,
                "body": None,
                "source": ARTICLES_SOURCE_GDELT,
            }

    if not dedup_url:
        return coerce_utc_timestamps(
            pd.DataFrame(columns=list(ARTICLES_COLUMNS)),
            ("published_time", "known_time"),
        )

    ordered = sorted(
        dedup_url.values(),
        key=lambda r: (r["known_time"], r["published_time"], r["article_id"]),
    )
    seen_syndicated: set[tuple[str, pd.Timestamp]] = set()
    rows: list[dict[str, Any]] = []
    for rec in ordered:
        syn_key = (rec["headline"].casefold().strip(), rec["published_time"])
        if syn_key in seen_syndicated:
            continue
        seen_syndicated.add(syn_key)
        rows.append(rec)

    df = coerce_utc_timestamps(
        pd.DataFrame(rows, columns=list(ARTICLES_COLUMNS)),
        ("published_time", "known_time"),
    )
    validate_articles(df)
    return df


def build_gdelt_windows(
    start: str | datetime | pd.Timestamp,
    end: str | datetime | pd.Timestamp,
    *,
    window_days: int = 7,
) -> list[tuple[pd.Timestamp, pd.Timestamp, str]]:
    """Split [start, end) into deterministic UTC windows for resumable GDELT Doc queries."""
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


class FomcClient:
    """Polite rate-limited client for Federal Reserve FOMC calendars, RSS, and statement pages."""

    def __init__(
        self,
        *,
        rps: float = DEFAULT_FED_RPS,
        http_client: Any | None = None,
    ) -> None:
        self.rps = float(rps)
        self._owns_client = http_client is None
        self._http = http_client or RateLimitedClient(
            rps=self.rps,
            timeout=25.0,
            headers={"User-Agent": "portfolio-manager-v2/0.1 (research)"},
        )

    def close(self) -> None:
        if self._owns_client:
            self._http.close()

    def __enter__(self) -> "FomcClient":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def get_text(self, url: str) -> tuple[int, str]:
        resp = self._http.get(url)
        return int(resp.status_code), resp.text


class GdeltDocClient:
    """Rate-limited GDELT 2.0 Doc API client honoring the >= 5s interval & 429 cooldown."""

    def __init__(
        self,
        *,
        rps: float = DEFAULT_GDELT_RPS,
        base_url: str = GDELT_DOC_URL,
        http_client: Any | None = None,
        max_429_retries: int = 3,
        backoff_base_seconds: float = 8.0,
        sleeper: Any = time.sleep,
    ) -> None:
        self.rps = min(float(rps), 1.0 / 5.1)  # Never exceed GDELT's 1 req / 5s limit
        self.base_url = base_url
        self.max_429_retries = max_429_retries
        self.backoff_base_seconds = backoff_base_seconds
        self._sleep = sleeper
        self._owns_client = http_client is None
        self._http = http_client or RateLimitedClient(
            rps=self.rps,
            timeout=35.0,
            max_retries=0,
            headers={
                "User-Agent": "portfolio-manager-v2/0.1 (research)",
                "Connection": "close",
            },
        )

    def close(self) -> None:
        if self._owns_client:
            self._http.close()

    def __enter__(self) -> "GdeltDocClient":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def fetch_window(
        self,
        *,
        start: pd.Timestamp,
        end: pd.Timestamp,
        query: str = DEFAULT_GDELT_QUERY,
        maxrecords: int = GDELT_MAX_RECORDS,
    ) -> tuple[int, str, dict[str, Any] | None]:
        params = {
            "query": query,
            "mode": "artlist",
            "maxrecords": str(maxrecords),
            "format": "json",
            "sort": "datedesc",
            "startdatetime": start.strftime("%Y%m%d%H%M%S"),
            "enddatetime": end.strftime("%Y%m%d%H%M%S"),
        }
        last_resp = None
        last_exc: Exception | None = None
        for attempt in range(self.max_429_retries + 1):
            try:
                resp = self._http.get(self.base_url, params=params)
                last_resp = resp
                last_exc = None
            except httpx.HTTPError as exc:
                last_exc = exc
                if attempt < self.max_429_retries:
                    delay = min(self.backoff_base_seconds * (2**attempt), 60.0)
                    self._sleep(delay)
                    continue
                return 599, f"{type(exc).__name__}: {exc}", None

            if resp.status_code in (429, 500, 502, 503, 504) and attempt < self.max_429_retries:
                delay = min(self.backoff_base_seconds * (2**attempt), 60.0)
                self._sleep(delay)
                continue
            break

        if last_resp is None:
            return 599, str(last_exc or "Unknown HTTP failure"), None
        status = int(last_resp.status_code)
        raw_text = last_resp.text
        if status != 200:
            return status, raw_text, None

        stripped = raw_text.strip()
        if not stripped:
            return status, raw_text, {"articles": []}
        try:
            payload = last_resp.json()
        except Exception:
            return status, raw_text, None
        if not isinstance(payload, dict):
            return status, raw_text, None
        return status, raw_text, payload


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def estimate_full_history_size(
    *,
    sample_days: float,
    sample_articles: int,
    sample_raw_bytes: int,
    sample_clean_bytes: int,
    target_years: float = 11.0,
    data_dir: Path | None = None,
) -> SizeEstimate:
    """Extrapolate 11-year (2016–2026) footprint and run `check_disk_budget`."""
    safe_days = max(sample_days, 1.0)
    scale = (target_years * 365.25) / safe_days
    proj_raw_gb = (sample_raw_bytes * scale) / (1024**3)
    proj_clean_gb = (sample_clean_bytes * scale) / (1024**3)
    proj_total_gb = proj_raw_gb + proj_clean_gb
    ok, free_gb, msg = check_disk_budget(proj_total_gb, data_dir=data_dir)
    return SizeEstimate(
        sample_days=sample_days,
        sample_articles=sample_articles,
        sample_raw_bytes=sample_raw_bytes,
        sample_clean_bytes=sample_clean_bytes,
        target_years=target_years,
        projected_raw_gb=proj_raw_gb,
        projected_clean_gb=proj_clean_gb,
        projected_total_gb=proj_total_gb,
        within_budget=ok,
        free_disk_gb=free_gb,
        budget_message=msg,
    )


def consolidate_raw_to_clean(
    *,
    raw_dir: Path | None = None,
    clean_dir: Path | None = None,
    rss_pub_map: dict[str, pd.Timestamp] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read all untouched raw Fed HTML/RSS and GDELT JSON files and emit validated clean Parquet."""
    rdir = Path(raw_dir or (DATA_RAW_DIR / SOURCE_NAME))
    cdir = Path(clean_dir or (DATA_CLEAN_DIR / SOURCE_NAME))
    cdir.mkdir(parents=True, exist_ok=True)

    # Load RSS pubDates from raw XML if not supplied
    pub_map: dict[str, pd.Timestamp] = dict(rss_pub_map or {})
    rss_file = rdir / "fed" / "rss" / "press_monetary.xml"
    if rss_file.is_file():
        for item in parse_rss_items(rss_file.read_text(encoding="utf-8", errors="replace")):
            if item["link"] and item["pub_utc"] is not None:
                pub_map.setdefault(Path(item["link"]).stem, item["pub_utc"])

    parsed_fed: list[dict[str, Any]] = []
    fed_stmt_dir = rdir / "fed" / "statements"
    if fed_stmt_dir.is_dir():
        for html_file in sorted(fed_stmt_dir.glob("*.html")):
            stem = html_file.stem
            url = f"{FED_BASE_URL}/newsevents/pressreleases/{stem}.htm"
            html_text = html_file.read_text(encoding="utf-8", errors="replace")
            parsed_fed.append(
                parse_fomc_statement_html(html_text, url, rss_pub_utc=pub_map.get(stem))
            )

    fed_articles_df, fed_series_df = normalize_fomc_statements(parsed_fed)

    raw_gdelt_items: list[dict[str, Any]] = []
    gdelt_dir = rdir / "gdelt"
    if gdelt_dir.is_dir():
        for json_file in sorted(gdelt_dir.glob("*.json")):
            try:
                payload = json.loads(json_file.read_text(encoding="utf-8"))
            except Exception:
                continue
            arts = payload.get("articles") if isinstance(payload, dict) else None
            if isinstance(arts, list):
                raw_gdelt_items.extend(arts)

    gdelt_articles_df = normalize_gdelt_articles(raw_gdelt_items)

    combined_articles = pd.concat([fed_articles_df, gdelt_articles_df], ignore_index=True)
    if not combined_articles.empty:
        combined_articles = (
            combined_articles.sort_values(["known_time", "published_time", "article_id"])
            .drop_duplicates(subset=["article_id"], keep="first")
            .reset_index(drop=True)
        )
        combined_articles = coerce_utc_timestamps(combined_articles, ("published_time", "known_time"))
    else:
        combined_articles = coerce_utc_timestamps(
            pd.DataFrame(columns=list(ARTICLES_COLUMNS)),
            ("published_time", "known_time"),
        )

    validate_articles(combined_articles)
    validate_series(fed_series_df, allow_nan_values=False)

    write_parquet(combined_articles, cdir / "articles.parquet", "articles")
    write_parquet(fed_series_df, cdir / "series.parquet", "series")
    return combined_articles, fed_series_df


def run_download(
    *,
    fed_years: tuple[int, ...] = tuple(range(2016, 2027)),
    gdelt_start: str | datetime | pd.Timestamp = "2026-12-20T00:00:00Z",
    gdelt_end: str | datetime | pd.Timestamp = "2026-12-27T00:00:00Z",
    gdelt_window_days: int = 1,
    gdelt_query: str = DEFAULT_GDELT_QUERY,
    gdelt_max_seconds: float | None = None,
    include_fed: bool = True,
    include_gdelt: bool = True,
    check_budget: bool = True,
    raw_dir: Path | None = None,
    clean_dir: Path | None = None,
    fomc_client: FomcClient | None = None,
    gdelt_client: GdeltDocClient | None = None,
) -> DownloadSummary:
    """Run resumable FOMC + GDELT download, raw persistence, normalization, and validation."""
    rdir = Path(raw_dir or (DATA_RAW_DIR / SOURCE_NAME))
    cdir = Path(clean_dir or (DATA_CLEAN_DIR / SOURCE_NAME))
    rdir.mkdir(parents=True, exist_ok=True)
    cdir.mkdir(parents=True, exist_ok=True)

    state = ResumeState(rdir / "_resume_state.json")
    summary = DownloadSummary()
    rss_pub_map: dict[str, pd.Timestamp] = {}

    # ---------------- 1. Federal Reserve FOMC ----------------
    if include_fed:
        owns_fed = fomc_client is None
        fc = fomc_client or FomcClient()
        try:
            cal_dir = rdir / "fed" / "calendars"
            rss_dir = rdir / "fed" / "rss"
            stmt_dir = rdir / "fed" / "statements"
            cal_dir.mkdir(parents=True, exist_ok=True)
            rss_dir.mkdir(parents=True, exist_ok=True)
            stmt_dir.mkdir(parents=True, exist_ok=True)

            stmt_urls: list[str] = []
            seen_urls: set[str] = set()

            def _add_url(u: str) -> None:
                if u not in seen_urls:
                    seen_urls.add(u)
                    stmt_urls.append(u)

            # RSS feed (exact pubDates + recent FOMC statements)
            rss_path = rss_dir / "press_monetary.xml"
            if not state.is_done("fed:rss") or not rss_path.is_file():
                status, rss_xml = fc.get_text(FED_RSS_URL)
                if status == 200 and rss_xml.strip():
                    rss_path.write_text(rss_xml, encoding="utf-8")
                    state.mark_done("fed:rss")
            if rss_path.is_file():
                for item in parse_rss_items(rss_path.read_text(encoding="utf-8", errors="replace")):
                    if item["link"] and item["pub_utc"] is not None:
                        rss_pub_map[Path(item["link"]).stem] = item["pub_utc"]
                    if "fomc statement" in item["title"].lower() and item["link"]:
                        _add_url(item["link"])

            # Current calendars page (~2021-2026+)
            cal_path = cal_dir / "fomccalendars.html"
            if not state.is_done("fed:fomccalendars") or not cal_path.is_file():
                status, cal_html = fc.get_text(FED_CALENDARS_URL)
                if status == 200 and cal_html.strip():
                    cal_path.write_text(cal_html, encoding="utf-8")
                    state.mark_done("fed:fomccalendars")
            if cal_path.is_file():
                for u in extract_fomc_statement_links_from_calendars(
                    cal_path.read_text(encoding="utf-8", errors="replace")
                ):
                    _add_url(u)

            # Historical year pages (2016-2020, or any requested year <= 2020)
            for yr in fed_years:
                if yr > 2020:
                    continue
                hist_key = f"fed:fomchistorical:{yr}"
                hist_path = cal_dir / f"fomchistorical_{yr}.html"
                if not state.is_done(hist_key) or not hist_path.is_file():
                    status, hist_html = fc.get_text(FED_HISTORICAL_URL_TEMPLATE.format(year=yr))
                    if status == 200 and hist_html.strip():
                        hist_path.write_text(hist_html, encoding="utf-8")
                        state.mark_done(hist_key)
                if hist_path.is_file():
                    for u in extract_fomc_statement_links_from_historical(
                        hist_path.read_text(encoding="utf-8", errors="replace")
                    ):
                        _add_url(u)

            # Filter to requested year span
            allowed_years = set(fed_years)
            filtered_urls = [
                u for u in stmt_urls if (d := _date_from_stem(u)) is not None and d.year in allowed_years
            ]
            summary.fed_statements_discovered = len(filtered_urls)

            for u in sorted(filtered_urls):
                stem = Path(u).stem
                stmt_key = f"fed:stmt:{stem}"
                stmt_file = stmt_dir / f"{stem}.html"
                if state.is_done(stmt_key) and stmt_file.is_file():
                    summary.fed_statements_resumed += 1
                    continue
                status, html = fc.get_text(u)
                if status == 200 and html.strip():
                    stmt_file.write_text(html, encoding="utf-8")
                    state.mark_done(stmt_key)
                    summary.fed_statements_fetched += 1
        finally:
            if owns_fed:
                fc.close()

    # ---------------- 2. GDELT 2.0 Doc API ----------------
    if include_gdelt:
        windows = build_gdelt_windows(gdelt_start, gdelt_end, window_days=gdelt_window_days)
        summary.gdelt_windows_total = len(windows)
        gdelt_dir = rdir / "gdelt"
        gdelt_dir.mkdir(parents=True, exist_ok=True)

        owns_gdelt = gdelt_client is None
        gc = gdelt_client or GdeltDocClient()
        gdelt_t0 = time.monotonic()
        try:
            for win_start, win_end, win_key in windows:
                resume_key = f"gdelt:{win_key}"
                out_json = gdelt_dir / f"{win_key}.json"
                if state.is_done(resume_key) and out_json.is_file():
                    summary.gdelt_windows_resumed += 1
                    continue

                if gdelt_max_seconds is not None and (time.monotonic() - gdelt_t0) >= gdelt_max_seconds:
                    break

                status, raw_text, payload = gc.fetch_window(
                    start=win_start,
                    end=win_end,
                    query=gdelt_query,
                )
                if status == 429:
                    summary.gdelt_windows_rate_limited += 1
                    if summary.gdelt_windows_rate_limited >= 3:
                        break
                    continue
                if status == 200 and payload is not None:
                    out_json.write_text(raw_text, encoding="utf-8")
                    state.mark_done(resume_key)
                    summary.gdelt_windows_fetched += 1
                    if not payload.get("articles"):
                        summary.gdelt_windows_empty += 1
        finally:
            if owns_gdelt:
                gc.close()

    # ---------------- 3. Consolidate & Validate ----------------
    articles_df, series_df = consolidate_raw_to_clean(
        raw_dir=rdir,
        clean_dir=cdir,
        rss_pub_map=rss_pub_map,
    )

    # Re-read from disk via DuckDB/PyArrow contract reader and validate strictly
    articles_path = cdir / "articles.parquet"
    series_path = cdir / "series.parquet"
    reloaded_articles = read_parquet(articles_path, "articles")
    reloaded_series = read_parquet(series_path, "series")
    validate_articles(reloaded_articles)
    validate_series(reloaded_series, allow_nan_values=False)

    summary.fed_articles_count = int((reloaded_articles["source"] == ARTICLES_SOURCE_FED).sum())
    summary.gdelt_articles_count = int((reloaded_articles["source"] == ARTICLES_SOURCE_GDELT).sum())
    summary.fed_series_count = int(len(reloaded_series))
    summary.raw_bytes = _dir_size_bytes(rdir)
    summary.clean_articles_bytes = articles_path.stat().st_size if articles_path.is_file() else 0
    summary.clean_series_bytes = series_path.stat().st_size if series_path.is_file() else 0
    summary.articles_path = articles_path
    summary.series_path = series_path

    # Size estimate & disk guard (extrapolate GDELT sample separately from fixed 11-year Fed archive)
    gdelt_span_days = max(
        (_parse_utc(gdelt_end) - _parse_utc(gdelt_start)).total_seconds() / 86400.0,
        1.0,
    )
    gdelt_raw_bytes = _dir_size_bytes(rdir / "gdelt")
    est = estimate_full_history_size(
        sample_days=gdelt_span_days,
        sample_articles=summary.gdelt_articles_count,
        sample_raw_bytes=gdelt_raw_bytes,
        sample_clean_bytes=summary.clean_articles_bytes,
        target_years=11.0,
        data_dir=rdir,
    )
    if check_budget and not est.within_budget:
        log_waiting_for_dom(
            "D7",
            f"Disk budget guard triggered ({est.free_disk_gb:.2f} GB free; est. 11y GDELT Doc-API footprint "
            f"{est.projected_total_gb:.3f} GB): {est.budget_message}. Kept validated sample + full Fed FOMC.",
        )
    if check_budget and summary.gdelt_windows_rate_limited > 0:
        log_waiting_for_dom(
            "D7",
            f"GDELT 2.0 Doc API (`api.gdeltproject.org/api/v2/doc/doc`) returned HTTP 429 rate-limit on "
            f"{summary.gdelt_windows_rate_limited}/{summary.gdelt_windows_total} window(s); Fed FOMC 2016-2026 "
            f"({summary.fed_articles_count} statements, {summary.fed_series_count} series rows) is complete and "
            f"validated. Re-run `python -m src.ingest.d7_gdelt_fed.downloader --skip-fed` after GDELT cooldown "
            f"or switch historical geopolitics backfill to GDELT GKG bulk files (`data.gdeltproject.org/gdeltv2/`, "
            f"~163 MB/day compressed).",
        )

    meta = {
        "updated_at_utc": _utc_now().isoformat(),
        "summary": {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(summary).items()},
        "size_estimate": asdict(est),
        "articles_by_source": reloaded_articles["source"].value_counts().to_dict()
        if not reloaded_articles.empty
        else {},
        "series_by_field": reloaded_series["field"].value_counts().to_dict()
        if not reloaded_series.empty
        else {},
    }
    meta_path = cdir / "metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True, default=str), encoding="utf-8")
    summary.metadata_path = meta_path
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Task D7 Fed FOMC + GDELT Doc API downloader")
    parser.add_argument("--gdelt-start", default="2026-12-20T00:00:00Z")
    parser.add_argument("--gdelt-end", default="2026-12-27T00:00:00Z")
    parser.add_argument("--gdelt-window-days", type=int, default=1)
    parser.add_argument("--gdelt-max-seconds", type=float, default=None)
    parser.add_argument("--skip-fed", action="store_true")
    parser.add_argument("--skip-gdelt", action="store_true")
    parser.add_argument("--no-budget-log", action="store_true")
    args = parser.parse_args(argv)

    summary = run_download(
        gdelt_start=args.gdelt_start,
        gdelt_end=args.gdelt_end,
        gdelt_window_days=args.gdelt_window_days,
        gdelt_max_seconds=args.gdelt_max_seconds,
        include_fed=not args.skip_fed,
        include_gdelt=not args.skip_gdelt,
        check_budget=not args.no_budget_log,
    )
    print(json.dumps(asdict(summary), indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
