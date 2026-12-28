"""Wave 1 Task D10: Sentiment, positioning, MOVE index, and crypto ETF flow downloader.

Sub-sources & frozen ``configs/assets.yaml`` fields (all stored with ``asset_id="MACRO"``):
1. ``move_index``: Yahoo Finance ``^MOVE`` daily close (2016-to-now).
   ``event_time`` = US Treasury bond-market close + settlement buffer in UTC (``14:30 ET`` on
   early-close sessions, ``16:30 ET`` on regular sessions); ``known_time`` = ``max(event_time + 1s,
   regularMarketTime + 1s)`` on the latest bar date so clean ``known_time`` never precedes Yahoo's
   observed ``regularMarketTime`` (C5 F3 remediation).
2. ``cftc_sp500_net_pos``: CFTC Traders in Financial Futures (TFF) E-mini S&P 500
   (``CFTC_Contract_Market_Code == "13874A"``, 2016-to-now).
   Value = ``100.0 * ((Asset_Mgr_Long - Asset_Mgr_Short) + (Lev_Money_Long - Lev_Money_Short)) / Open_Interest_All``.
   ``event_time`` = Tuesday ``Report_Date_as_YYYY-MM-DD`` 00:00 UTC;
   ``known_time`` = following Friday 15:30 ``America/New_York``, shifted forward to the next open
   US federal/XNYS business day at 15:30 ET on federal/exchange holidays (incl. Thanksgiving week)
   and overridden with actual CFTC catch-up publication dates during the 2018–2019 and Oct–Dec 2025
   US federal government shutdowns (C5 F2 remediation).
3. ``cftc_btc_net_pos``: CFTC TFF CME Bitcoin futures (``CFTC_Contract_Market_Code == "133741"``,
   starts 2018-04-10). Same positioning formula and Friday 15:30 ET release rule.
4. ``fear_greed_index``: Alternative.me Crypto Fear & Greed Index (starts 2018-02-01).
   ``event_time`` = snapshot 00:00 UTC; ``known_time`` = ``event_time + 5 minutes``.
5. ``crypto_etf_net_flow``: US spot BTC + ETH ETF daily net inflow in USD (starts 2024-01-11).
   Combines SoSoValue API (``SOSOVALUE_API_KEY``, exact USD for recent ~20 trading days) with
   Farside Investors HTML tables (backfill since 2024-01-11 BTC / 2024-07-23 ETH, scaled from US$m
   to USD), preferring SoSoValue on overlapping dates.
   ``event_time`` = trade date 00:00 ET in UTC; ``known_time`` = ``trade_date + 1 day`` at 09:00 ET in UTC.
6. ``aaii_bull_bear``: AAII Investor Sentiment Bull-Bear Spread (% pts). Probes public AAII /
   Nasdaq Data Link endpoints (never bypassing anti-bot/Cloudflare gates); logs blocked status
   to ``reports/waiting-for-dom.md`` and imports any local CSV/XLS/XLSX placed in
   ``data/raw/d10_sentiment_flows/aaii/`` or passed via ``--aaii-file``.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import logging
import math
import shutil
import zipfile
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from contracts.calendar import get_xnys
from contracts.schemas import SERIES_COLUMNS, write_parquet
from contracts.validators import validate_series
from src.ingest.common import (
    RateLimitedClient,
    ResumeState,
    check_disk_budget,
    get_env_key,
    log_waiting_for_dom,
)
from src.paths import DATA_CLEAN_DIR, DATA_RAW_DIR

log = logging.getLogger(__name__)

ET_TZ = ZoneInfo("America/New_York")

DEFAULT_START_DATE = "2016-01-01"
DEFAULT_ETF_START_DATE = "2024-01-11"
DEFAULT_RAW_DIR = DATA_RAW_DIR / "d10_sentiment_flows"
DEFAULT_CLEAN_PATH = DATA_CLEAN_DIR / "d10_sentiment_flows" / "series.parquet"

YAHOO_MOVE_URL = "https://query1.finance.yahoo.com/v8/finance/chart/%5EMOVE"
CFTC_TFF_ZIP_TEMPLATE = "https://www.cftc.gov/files/dea/history/fut_fin_txt_{year}.zip"
FEAR_GREED_URL = "https://api.alternative.me/fng/"
SOSOVALUE_HISTORY_URL = "https://openapi.sosovalue.com/openapi/v1/etfs/summary-history"
FARSIDE_BTC_URL = "https://farside.co.uk/bitcoin-etf-flow-all-data/"
FARSIDE_ETH_URL = "https://farside.co.uk/ethereum-etf-flow-all-data/"
AAII_XLS_URL = "https://www.aaii.com/files/surveys/sentiment.xls"
NASDAQ_AAII_URL = "https://data.nasdaq.com/api/v3/datasets/AAII/AAII_SENTIMENT.json"

CFTC_SP500_CODE = "13874A"
CFTC_BTC_CODE = "133741"

DEFAULT_RPS = 1.5

# Explicit actual CFTC COT catch-up release dates (15:30 ET) during US federal government shutdowns:
# 1. Dec 22, 2018 – Jan 25, 2019 shutdown (suspended COT; twice-weekly catch-up Feb 1 – Mar 8, 2019).
# 2. Oct 1 – Nov 12, 2025 shutdown (suspended COT; accelerated catch-up Nov 19 – Dec 29, 2025).
CFTC_SHUTDOWN_RELEASE_OVERRIDES: dict[date, date] = {
    # 2018–2019 federal shutdown backlog
    date(2018, 12, 24): date(2019, 2, 1),
    date(2018, 12, 31): date(2019, 2, 5),
    date(2019, 1, 8): date(2019, 2, 8),
    date(2019, 1, 15): date(2019, 2, 15),
    date(2019, 1, 22): date(2019, 2, 22),
    date(2019, 1, 29): date(2019, 3, 1),
    date(2019, 2, 5): date(2019, 3, 5),
    date(2019, 2, 12): date(2019, 3, 8),
    date(2019, 2, 19): date(2019, 3, 8),
    date(2019, 2, 26): date(2019, 3, 8),
    date(2019, 3, 5): date(2019, 3, 8),
    # Oct–Nov 2025 federal shutdown backlog
    date(2025, 9, 30): date(2025, 11, 19),
    date(2025, 10, 7): date(2025, 11, 21),
    date(2025, 10, 14): date(2025, 11, 25),
    date(2025, 10, 21): date(2025, 12, 2),
    date(2025, 10, 28): date(2025, 12, 5),
    date(2025, 11, 4): date(2025, 12, 9),
    date(2025, 11, 10): date(2025, 12, 10),
    date(2025, 11, 18): date(2025, 12, 12),
    date(2025, 11, 25): date(2025, 12, 15),
    date(2025, 12, 2): date(2025, 12, 17),
    date(2025, 12, 9): date(2025, 12, 19),
    date(2025, 12, 16): date(2025, 12, 23),
    date(2025, 12, 23): date(2025, 12, 29),
}


@lru_cache(maxsize=1)
def _us_federal_holidays() -> frozenset[date]:
    """Return US federal holiday dates (2015–2030), including Juneteenth from 2021 onward."""
    cal = USFederalHolidayCalendar()
    hols = {ts.date() for ts in cal.holidays(start="2015-01-01", end="2030-12-31")}
    # Juneteenth (June 19) became a federal holiday on June 17, 2021; federal observed closure was Fri 2021-06-18.
    for yr in range(2021, 2031):
        j = date(yr, 6, 19)
        if j.weekday() == 5:
            hols.add(date(yr, 6, 18))
        elif j.weekday() == 6:
            hols.add(date(yr, 6, 20))
        else:
            hols.add(j)
    return frozenset(hols)


def is_cftc_holiday_or_weekend(d: date) -> bool:
    """True if ``d`` is a weekend, US federal holiday, or XNYS exchange holiday closure."""
    if d.weekday() >= 5:
        return True
    if d in _us_federal_holidays():
        return True
    cal = get_xnys()
    return not bool(cal.is_session(pd.Timestamp(d)))


@dataclass
class DownloadSummary:
    """Summary statistics from a D10 download run."""

    mode: str
    total_rows: int = 0
    field_counts: dict[str, int] = field(default_factory=dict)
    field_date_ranges: dict[str, tuple[str, str]] = field(default_factory=dict)
    raw_bytes: int = 0
    clean_bytes: int = 0
    estimated_full_gb: float = 0.0
    free_disk_gb: float = 0.0
    aaii_status: str = "not_checked"
    requests_made: int = 0
    resumed_items: int = 0
    output_path: Path | None = None


def _utc_now(now_utc: datetime | None = None) -> pd.Timestamp:
    if now_utc is None:
        return pd.Timestamp.now(tz="UTC")
    ts = pd.Timestamp(now_utc)
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def move_bar_close_utc(trade_date: date) -> pd.Timestamp:
    """Return conservative US Treasury bond-market close + buffer in UTC for ^MOVE.

    - Early-close sessions (where XNYS closes before 16:00 ET, e.g. 13:00 ET equity close /
      14:00 ET bond close): ``14:30:00 America/New_York`` -> UTC.
    - Regular sessions: ``16:30:00 America/New_York`` -> UTC.
    """
    cal = get_xnys()
    day_ts = pd.Timestamp(trade_date)
    is_early_close = False
    if cal.is_session(day_ts):
        xnys_close_et = pd.Timestamp(cal.session_close(day_ts)).tz_convert(ET_TZ)
        is_early_close = xnys_close_et.hour < 16
    close_t = time(14, 30) if is_early_close else time(16, 30)
    close_dt = datetime.combine(trade_date, close_t, tzinfo=ET_TZ).astimezone(UTC)
    return pd.Timestamp(close_dt)


def cftc_release_known_time(report_date: date) -> pd.Timestamp:
    """Return actual/conservative CFTC COT release timestamp (15:30 ET in UTC).

    Rules (C5 F2 remediation):
    1. Explicit US federal shutdown catch-up schedules (2018–2019 & Oct–Dec 2025).
    2. Otherwise start with the Friday strictly following ``report_date``. If the preceding
       Thursday is a US federal holiday (e.g., Thanksgiving / mid-week holiday shift), push
       the candidate release date to Monday.
    3. While the candidate release date falls on a weekend, US federal holiday, or XNYS
       exchange holiday closure (Good Friday, Christmas, New Year's, Juneteenth, July 4, etc.),
       advance forward day-by-day to the next open business day at ``15:30 America/New_York``.
    """
    override_date = CFTC_SHUTDOWN_RELEASE_OVERRIDES.get(report_date)
    if override_date is not None:
        release_dt = datetime.combine(override_date, time(15, 30), tzinfo=ET_TZ).astimezone(UTC)
        return pd.Timestamp(release_dt)

    days_until_friday = (4 - report_date.weekday()) % 7
    if days_until_friday == 0:
        days_until_friday = 7
    release_date = report_date + timedelta(days=days_until_friday)

    # Thanksgiving / Thursday federal holidays push CFTC Friday COT releases to the following Monday.
    thursday = release_date - timedelta(days=1)
    if thursday > report_date and thursday in _us_federal_holidays():
        release_date = release_date + timedelta(days=3)

    while is_cftc_holiday_or_weekend(release_date):
        release_date += timedelta(days=1)

    release_dt = datetime.combine(release_date, time(15, 30), tzinfo=ET_TZ).astimezone(UTC)
    return pd.Timestamp(release_dt)


def sosovalue_known_time(trade_date: date) -> pd.Timestamp:
    """Return T+1 day 09:00 ET in UTC for spot crypto ETF daily flow publication (v1 PIT rule)."""
    release_date = trade_date + timedelta(days=1)
    release_dt = datetime.combine(release_date, time(9, 0), tzinfo=ET_TZ).astimezone(UTC)
    return pd.Timestamp(release_dt)


def _empty_series_df() -> pd.DataFrame:
    df = pd.DataFrame(columns=list(SERIES_COLUMNS))
    df["event_time"] = pd.to_datetime(df["event_time"], utc=True).astype("datetime64[ns, UTC]")
    df["known_time"] = pd.to_datetime(df["known_time"], utc=True).astype("datetime64[ns, UTC]")
    df["value"] = pd.to_numeric(df["value"], errors="coerce").astype("float64")
    return df


def _finalize_series_rows(rows: list[dict[str, Any]]) -> pd.DataFrame:
    if not rows:
        return _empty_series_df()
    df = pd.DataFrame(rows, columns=list(SERIES_COLUMNS))
    df["event_time"] = pd.to_datetime(df["event_time"], utc=True).astype("datetime64[ns, UTC]")
    df["known_time"] = pd.to_datetime(df["known_time"], utc=True).astype("datetime64[ns, UTC]")
    df["value"] = pd.to_numeric(df["value"], errors="coerce").astype("float64")
    df = df.dropna(subset=["value", "event_time", "known_time"])
    df = df[df["known_time"] >= df["event_time"]]
    df = df.sort_values(["field", "event_time", "known_time", "source"], kind="mergesort")
    df = df.drop_duplicates(subset=["asset_id", "field", "event_time"], keep="first")
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# 1. MOVE Index (Yahoo Finance ^MOVE)
# ---------------------------------------------------------------------------


def parse_yahoo_move_json(
    payload: dict[str, Any],
    *,
    start_date: str = DEFAULT_START_DATE,
    now_utc: datetime | None = None,
) -> pd.DataFrame:
    """Parse Yahoo Finance v8 chart JSON for ^MOVE into SERIES_SCHEMA DataFrame."""
    cutoff_ts = _utc_now(now_utc)
    start_d = date.fromisoformat(start_date)
    chart = payload.get("chart", {})
    if chart.get("error"):
        raise RuntimeError(f"Yahoo Finance ^MOVE error: {chart['error']}")
    results = chart.get("result") or []
    if not results:
        return _empty_series_df()

    res0 = results[0]
    meta = res0.get("meta") or {}
    raw_rmt = meta.get("regularMarketTime")
    rmt_utc: pd.Timestamp | None = None
    rmt_ny_date: date | None = None
    if raw_rmt is not None:
        rmt_dt = datetime.fromtimestamp(int(raw_rmt), tz=UTC)
        rmt_utc = pd.Timestamp(rmt_dt)
        rmt_ny_date = rmt_dt.astimezone(ET_TZ).date()

    timestamps = res0.get("timestamp") or []
    quotes = (res0.get("indicators") or {}).get("quote") or []
    closes = (quotes[0].get("close") if quotes else None) or []

    rows: list[dict[str, Any]] = []
    for ts_sec, close_val in zip(timestamps, closes):
        if ts_sec is None or close_val is None:
            continue
        val = float(close_val)
        if not math.isfinite(val):
            continue
        bar_dt_ny = datetime.fromtimestamp(int(ts_sec), tz=UTC).astimezone(ET_TZ)
        trade_d = bar_dt_ny.date()
        if trade_d < start_d:
            continue
        close_utc = move_bar_close_utc(trade_d)
        known_utc = close_utc + pd.Timedelta(seconds=1)
        if rmt_utc is not None and trade_d == rmt_ny_date:
            known_utc = max(known_utc, rmt_utc + pd.Timedelta(seconds=1))
        if known_utc > cutoff_ts:
            continue
        rows.append(
            {
                "asset_id": "MACRO",
                "event_time": close_utc,
                "known_time": known_utc,
                "field": "move_index",
                "value": val,
                "source": "yahoo_move",
            }
        )
    return _finalize_series_rows(rows)


def fetch_move_raw(
    client: RateLimitedClient,
    raw_path: Path,
    resume: ResumeState,
    *,
    start_date: str = DEFAULT_START_DATE,
    end_dt: datetime | None = None,
    refresh: bool = False,
) -> tuple[dict[str, Any], bool]:
    """Download ^MOVE JSON from Yahoo chart v8 API (or load cached raw JSON on resume)."""
    item_key = "move:^MOVE"
    if not refresh and resume.is_done(item_key) and raw_path.is_file():
        return json.loads(raw_path.read_text(encoding="utf-8")), True

    start_epoch = int(datetime.combine(date.fromisoformat(start_date), time(0, 0), tzinfo=UTC).timestamp())
    end_epoch = int((end_dt or datetime.now(tz=UTC) + timedelta(days=2)).timestamp())
    resp = client.get(
        YAHOO_MOVE_URL,
        params={"period1": start_epoch, "period2": end_epoch, "interval": "1d"},
        headers={"User-Agent": "Mozilla/5.0 (compatible; PortfolioManagerV2/1.0)"},
    )
    resp.raise_for_status()
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path.write_bytes(resp.content)
    resume.mark_done(item_key)
    return resp.json(), False


# ---------------------------------------------------------------------------
# 2 & 3. CFTC Traders in Financial Futures (TFF)
# ---------------------------------------------------------------------------


def parse_cftc_tff_csv(
    csv_bytes: bytes | str,
    *,
    start_date: str = DEFAULT_START_DATE,
    now_utc: datetime | None = None,
) -> pd.DataFrame:
    """Parse CFTC TFF CSV bytes/text into S&P 500 & BTC net positioning (% of Open Interest)."""
    cutoff_ts = _utc_now(now_utc)
    start_d = date.fromisoformat(start_date)
    buf = io.BytesIO(csv_bytes) if isinstance(csv_bytes, bytes) else io.StringIO(csv_bytes)
    df = pd.read_csv(buf, low_memory=False)
    if df.empty:
        return _empty_series_df()

    code_col = df["CFTC_Contract_Market_Code"].astype(str).str.strip()
    targets = {CFTC_SP500_CODE: "cftc_sp500_net_pos", CFTC_BTC_CODE: "cftc_btc_net_pos"}
    sub = df[code_col.isin(targets.keys())].copy()
    if sub.empty:
        return _empty_series_df()

    req_cols = (
        "Report_Date_as_YYYY-MM-DD",
        "Open_Interest_All",
        "Asset_Mgr_Positions_Long_All",
        "Asset_Mgr_Positions_Short_All",
        "Lev_Money_Positions_Long_All",
        "Lev_Money_Positions_Short_All",
    )
    for col in req_cols:
        if col not in sub.columns:
            raise ValueError(f"Missing CFTC TFF column: {col}")

    codes = code_col.loc[sub.index].tolist()
    rep_dates = sub["Report_Date_as_YYYY-MM-DD"].tolist()
    oi_vals = pd.to_numeric(sub["Open_Interest_All"], errors="coerce").tolist()
    am_l = pd.to_numeric(sub["Asset_Mgr_Positions_Long_All"], errors="coerce").tolist()
    am_s = pd.to_numeric(sub["Asset_Mgr_Positions_Short_All"], errors="coerce").tolist()
    lm_l = pd.to_numeric(sub["Lev_Money_Positions_Long_All"], errors="coerce").tolist()
    lm_s = pd.to_numeric(sub["Lev_Money_Positions_Short_All"], errors="coerce").tolist()

    rows: list[dict[str, Any]] = []
    for code, raw_dt, oi, a_l, a_s, l_l, l_s in zip(codes, rep_dates, oi_vals, am_l, am_s, lm_l, lm_s):
        raw_d = str(raw_dt).strip()[:10]
        if not raw_d or raw_d.lower() == "nan":
            continue
        report_d = date.fromisoformat(raw_d)
        if report_d < start_d:
            continue
        if oi is None or not math.isfinite(float(oi)) or float(oi) <= 0.0:
            continue
        if any(v is None or not math.isfinite(float(v)) for v in (a_l, a_s, l_l, l_s)):
            continue
        net_pct_oi = 100.0 * ((float(a_l) - float(a_s)) + (float(l_l) - float(l_s))) / float(oi)
        if not math.isfinite(net_pct_oi):
            continue

        event_ts = pd.Timestamp(datetime.combine(report_d, time(0, 0), tzinfo=UTC))
        known_ts = cftc_release_known_time(report_d)
        if known_ts > cutoff_ts:
            continue
        rows.append(
            {
                "asset_id": "MACRO",
                "event_time": event_ts,
                "known_time": known_ts,
                "field": targets[code],
                "value": float(net_pct_oi),
                "source": "cftc_tff",
            }
        )
    return _finalize_series_rows(rows)


def _extract_cftc_zip_bytes(zip_bytes: bytes) -> bytes:
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        names = [n for n in zf.namelist() if not n.endswith("/")]
        if not names:
            raise ValueError("Empty CFTC zip archive")
        with zf.open(names[0]) as fh:
            return fh.read()


def fetch_cftc_years(
    client: RateLimitedClient,
    raw_dir: Path,
    resume: ResumeState,
    *,
    start_year: int = 2016,
    end_year: int | None = None,
    start_date: str = DEFAULT_START_DATE,
    now_utc: datetime | None = None,
    refresh: bool = False,
) -> tuple[pd.DataFrame, int, int]:
    """Download annual CFTC TFF zip archives (2016..end_year) and parse into SERIES_SCHEMA."""
    target_end_year = end_year or _utc_now(now_utc).year
    cftc_dir = raw_dir / "cftc"
    cftc_dir.mkdir(parents=True, exist_ok=True)
    frames: list[pd.DataFrame] = []
    requests_made = 0
    resumed_count = 0

    for yr in range(start_year, target_end_year + 1):
        zip_path = cftc_dir / f"fut_fin_txt_{yr}.zip"
        item_key = f"cftc:{yr}"
        if not refresh and resume.is_done(item_key) and zip_path.is_file():
            zip_bytes = zip_path.read_bytes()
            resumed_count += 1
        else:
            url = CFTC_TFF_ZIP_TEMPLATE.format(year=yr)
            resp = client.get(url, headers={"User-Agent": "PortfolioManagerV2/1.0"})
            requests_made += 1
            if resp.status_code == 404:
                log.warning("CFTC TFF archive not published yet for %s (404)", yr)
                continue
            resp.raise_for_status()
            zip_bytes = resp.content
            zip_path.write_bytes(zip_bytes)
            resume.mark_done(item_key)

        csv_bytes = _extract_cftc_zip_bytes(zip_bytes)
        frames.append(parse_cftc_tff_csv(csv_bytes, start_date=start_date, now_utc=now_utc))

    non_empty = [f for f in frames if not f.empty]
    if not non_empty:
        return _empty_series_df(), requests_made, resumed_count
    combined = pd.concat(non_empty, ignore_index=True)
    return _finalize_series_rows(combined.to_dict("records")), requests_made, resumed_count


# ---------------------------------------------------------------------------
# 4. Crypto Fear & Greed Index (Alternative.me)
# ---------------------------------------------------------------------------


def parse_fear_greed_json(
    payload: dict[str, Any],
    *,
    start_date: str = DEFAULT_START_DATE,
    now_utc: datetime | None = None,
) -> pd.DataFrame:
    """Parse Alternative.me /fng/?limit=0&format=json payload into SERIES_SCHEMA."""
    cutoff_ts = _utc_now(now_utc)
    start_d = date.fromisoformat(start_date)
    items = payload.get("data")
    if not isinstance(items, list):
        raise ValueError("Unexpected Fear & Greed JSON payload: missing 'data' list")

    rows: list[dict[str, Any]] = []
    for item in items:
        raw_ts = item.get("timestamp")
        raw_val = item.get("value")
        if raw_ts is None or raw_val is None:
            continue
        ts_sec = int(raw_ts)
        val = float(raw_val)
        if not math.isfinite(val):
            continue
        ev_dt = datetime.fromtimestamp(ts_sec, tz=UTC)
        if ev_dt.date() < start_d:
            continue
        event_ts = pd.Timestamp(ev_dt)
        known_ts = event_ts + pd.Timedelta(minutes=5)
        if known_ts > cutoff_ts:
            continue
        rows.append(
            {
                "asset_id": "MACRO",
                "event_time": event_ts,
                "known_time": known_ts,
                "field": "fear_greed_index",
                "value": val,
                "source": "alternative_me",
            }
        )
    return _finalize_series_rows(rows)


def fetch_fear_greed_raw(
    client: RateLimitedClient,
    raw_path: Path,
    resume: ResumeState,
    *,
    refresh: bool = False,
) -> tuple[dict[str, Any], bool]:
    """Fetch Alternative.me Fear & Greed full history JSON (or load cached raw file)."""
    item_key = "fear_greed:all"
    if not refresh and resume.is_done(item_key) and raw_path.is_file():
        return json.loads(raw_path.read_text(encoding="utf-8")), True

    resp = client.get(FEAR_GREED_URL, params={"limit": 0, "format": "json"})
    resp.raise_for_status()
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path.write_bytes(resp.content)
    resume.mark_done(item_key)
    return resp.json(), False


# ---------------------------------------------------------------------------
# 5. Crypto ETF Flows (SoSoValue API + Farside HTML backfill)
# ---------------------------------------------------------------------------


def _parse_farside_number(raw: Any) -> float | None:
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return None
    text = str(raw).strip()
    if not text or text in {"-", "—", "–", "N/A", "nan", "NaN", "None"}:
        return 0.0
    neg = text.startswith("(") and text.endswith(")")
    cleaned = text.strip("()").replace(",", "").replace("$", "").strip()
    if not cleaned or cleaned == "-":
        return 0.0
    try:
        num = float(cleaned)
    except ValueError:
        return None
    return -num if neg else num


def parse_sosovalue_json(payload: Any) -> dict[date, float]:
    """Parse SoSoValue /etfs/summary-history response into {trade_date: total_net_inflow_usd}."""
    if isinstance(payload, list):
        items = payload
    elif isinstance(payload, dict) and payload.get("code") == 0 and isinstance(payload.get("data"), list):
        items = payload["data"]
    else:
        raise RuntimeError(f"Unexpected SoSoValue payload: {str(payload)[:200]}")

    out: dict[date, float] = {}
    for row in items:
        raw_d = row.get("date")
        val = row.get("total_net_inflow")
        if not raw_d or val is None:
            continue
        fval = float(val)
        if not math.isfinite(fval):
            continue
        out[date.fromisoformat(str(raw_d)[:10])] = fval
    return out


def parse_farside_html(html_text: str) -> dict[date, float]:
    """Parse Farside Investors BTC/ETH ETF flow HTML table into {trade_date: total_flow_usd}."""
    tables = pd.read_html(io.StringIO(html_text))
    if not tables:
        return {}
    df = max(tables, key=lambda t: t.shape[0])
    flat_cols: list[str] = []
    for col in df.columns:
        if isinstance(col, tuple):
            parts = [str(p).strip() for p in col if not str(p).startswith("Unnamed:")]
            flat_cols.append(" ".join(parts).strip() or str(col[0]))
        else:
            flat_cols.append(str(col).strip())
    df.columns = flat_cols

    date_col = flat_cols[0]
    total_candidates = [c for c in flat_cols if c.lower() == "total" or "total" in c.lower()]
    total_col = total_candidates[-1] if total_candidates else flat_cols[-1]

    out: dict[date, float] = {}
    for _, row in df.iterrows():
        raw_d = str(row[date_col]).strip()
        if not raw_d or raw_d.lower() in {"nan", "total", "average", "maximum", "minimum", "seed", "fee"}:
            continue
        parsed_dt = pd.to_datetime(raw_d, format="%d %b %Y", errors="coerce")
        if pd.isna(parsed_dt):
            continue
        val_m = _parse_farside_number(row[total_col])
        if val_m is None or not math.isfinite(val_m):
            continue
        out[parsed_dt.date()] = float(val_m) * 1_000_000.0
    return out


def build_crypto_etf_flows_df(
    btc_soso: dict[date, float],
    eth_soso: dict[date, float],
    btc_farside: dict[date, float],
    eth_farside: dict[date, float],
    *,
    start_date: str = DEFAULT_ETF_START_DATE,
    now_utc: datetime | None = None,
) -> pd.DataFrame:
    """Combine BTC + ETH spot ETF flows (SoSoValue primary, Farside historical backfill)."""
    cutoff_ts = _utc_now(now_utc)
    start_d = date.fromisoformat(start_date)
    all_dates = sorted(
        d
        for d in (set(btc_soso) | set(eth_soso) | set(btc_farside) | set(eth_farside))
        if d >= start_d
    )

    rows: list[dict[str, Any]] = []
    for d in all_dates:
        used_sources: set[str] = set()
        if d in btc_soso:
            btc_val = btc_soso[d]
            used_sources.add("sosovalue")
        elif d in btc_farside:
            btc_val = btc_farside[d]
            used_sources.add("farside")
        else:
            btc_val = 0.0

        if d in eth_soso:
            eth_val = eth_soso[d]
            used_sources.add("sosovalue")
        elif d in eth_farside:
            eth_val = eth_farside[d]
            used_sources.add("farside")
        else:
            eth_val = 0.0

        if not used_sources:
            continue
        total_usd = float(btc_val + eth_val)
        if not math.isfinite(total_usd):
            continue
        event_ts = pd.Timestamp(datetime.combine(d, time(0, 0), tzinfo=ET_TZ).astimezone(UTC))
        known_ts = sosovalue_known_time(d)
        if known_ts > cutoff_ts:
            continue
        if used_sources == {"sosovalue"}:
            src_tag = "sosovalue"
        elif used_sources == {"farside"}:
            src_tag = "farside"
        else:
            src_tag = "sosovalue+farside"

        rows.append(
            {
                "asset_id": "MACRO",
                "event_time": event_ts,
                "known_time": known_ts,
                "field": "crypto_etf_net_flow",
                "value": total_usd,
                "source": src_tag,
            }
        )
    return _finalize_series_rows(rows)


def fetch_etf_flows(
    client: RateLimitedClient,
    raw_dir: Path,
    resume: ResumeState,
    *,
    start_date: str = DEFAULT_ETF_START_DATE,
    now_utc: datetime | None = None,
    refresh: bool = False,
) -> tuple[pd.DataFrame, int, int]:
    """Fetch SoSoValue (BTC, ETH) + Farside historical ETF flows into SERIES_SCHEMA."""
    etf_dir = raw_dir / "etf_flows"
    etf_dir.mkdir(parents=True, exist_ok=True)
    requests_made = 0
    resumed_count = 0

    soso_key = get_env_key("SOSOVALUE_API_KEY")
    soso_maps: dict[str, dict[date, float]] = {"BTC": {}, "ETH": {}}
    if soso_key:
        headers = {"x-soso-api-key": soso_key}
        for sym in ("BTC", "ETH"):
            raw_p = etf_dir / f"sosovalue_{sym}.json"
            item_key = f"etf:sosovalue_{sym}"
            if not refresh and resume.is_done(item_key) and raw_p.is_file():
                payload = json.loads(raw_p.read_text(encoding="utf-8"))
                resumed_count += 1
            else:
                resp = client.get(
                    SOSOVALUE_HISTORY_URL,
                    params={"symbol": sym, "country_code": "US", "limit": 300},
                    headers=headers,
                )
                requests_made += 1
                resp.raise_for_status()
                raw_p.write_bytes(resp.content)
                payload = resp.json()
                resume.mark_done(item_key)
            soso_maps[sym] = parse_sosovalue_json(payload)
    else:
        log.warning("SOSOVALUE_API_KEY not set; falling back to Farside HTML for crypto ETF flows")
        log_waiting_for_dom(
            "D10",
            "`SOSOVALUE_API_KEY` not set in `.env`; crypto ETF flows used Farside HTML fallback only.",
        )

    farside_maps: dict[str, dict[date, float]] = {"BTC": {}, "ETH": {}}
    for sym, url in (("BTC", FARSIDE_BTC_URL), ("ETH", FARSIDE_ETH_URL)):
        raw_p = etf_dir / f"farside_{sym.lower()}.html"
        item_key = f"etf:farside_{sym.lower()}"
        if not refresh and resume.is_done(item_key) and raw_p.is_file():
            html_text = raw_p.read_text(encoding="utf-8", errors="replace")
            resumed_count += 1
        else:
            resp = client.get(url, headers={"User-Agent": "PortfolioManagerV2/1.0"})
            requests_made += 1
            if resp.status_code == 200 and "<table" in resp.text.lower():
                raw_p.write_bytes(resp.content)
                html_text = resp.text
                resume.mark_done(item_key)
            else:
                log.warning("Farside %s fetch returned status=%s; skipping", sym, resp.status_code)
                html_text = ""
        if html_text:
            farside_maps[sym] = parse_farside_html(html_text)

    df = build_crypto_etf_flows_df(
        soso_maps["BTC"],
        soso_maps["ETH"],
        farside_maps["BTC"],
        farside_maps["ETH"],
        start_date=start_date,
        now_utc=now_utc,
    )
    return df, requests_made, resumed_count


# ---------------------------------------------------------------------------
# 6. AAII Investor Sentiment (probe + local CSV/XLS/XLSX importer hook)
# ---------------------------------------------------------------------------


def _parse_pct_value(raw: Any) -> float | None:
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return None
    s = str(raw).strip()
    if not s or s.lower() in {"nan", "none", "-", "n/a"}:
        return None
    has_pct = s.endswith("%")
    s_clean = s.rstrip("%").replace(",", "").strip()
    try:
        v = float(s_clean)
    except ValueError:
        return None
    if not math.isfinite(v):
        return None
    if not has_pct and abs(v) <= 1.0:
        return v * 100.0
    return v


def parse_aaii_dataframe(
    raw_df: pd.DataFrame,
    *,
    start_date: str = DEFAULT_START_DATE,
    source: str = "aaii_local",
    now_utc: datetime | None = None,
) -> pd.DataFrame:
    """Normalize an AAII sentiment table (CSV/XLS/XLSX or Nasdaq Data Link) to SERIES_SCHEMA."""
    if raw_df.empty:
        return _empty_series_df()
    cutoff_ts = _utc_now(now_utc)
    start_d = date.fromisoformat(start_date)

    df = raw_df.copy()
    cols_lower = {str(c).strip().lower(): c for c in df.columns}
    date_col = next((cols_lower[k] for k in cols_lower if "date" in k), df.columns[0])
    spread_col = next((cols_lower[k] for k in cols_lower if "bull-bear" in k or "spread" in k), None)
    bull_col = next((cols_lower[k] for k in cols_lower if k == "bullish" or "bullish" in k), None)
    bear_col = next((cols_lower[k] for k in cols_lower if k == "bearish" or "bearish" in k), None)

    if spread_col is None and (bull_col is None or bear_col is None):
        raise ValueError(f"AAII table missing Bull-Bear Spread or Bullish/Bearish columns: {list(df.columns)}")

    rows: list[dict[str, Any]] = []
    for _, rec in df.iterrows():
        dt_val = pd.to_datetime(rec[date_col], errors="coerce")
        if pd.isna(dt_val):
            continue
        rep_d = dt_val.date()
        if rep_d < start_d:
            continue
        if spread_col is not None:
            spread = _parse_pct_value(rec[spread_col])
            if spread is None and bull_col is not None and bear_col is not None:
                bull = _parse_pct_value(rec[bull_col])
                bear = _parse_pct_value(rec[bear_col])
                spread = (bull - bear) if (bull is not None and bear is not None) else None
        else:
            bull = _parse_pct_value(rec[bull_col])
            bear = _parse_pct_value(rec[bear_col])
            spread = (bull - bear) if (bull is not None and bear is not None) else None
        if spread is None or not math.isfinite(spread):
            continue

        event_ts = pd.Timestamp(datetime.combine(rep_d, time(0, 0), tzinfo=UTC))
        known_ts = pd.Timestamp(datetime.combine(rep_d, time(8, 30), tzinfo=ET_TZ).astimezone(UTC))
        if known_ts > cutoff_ts:
            continue
        rows.append(
            {
                "asset_id": "MACRO",
                "event_time": event_ts,
                "known_time": known_ts,
                "field": "aaii_bull_bear",
                "value": float(spread),
                "source": source,
            }
        )
    return _finalize_series_rows(rows)


def _find_aaii_header_row(df_preview: pd.DataFrame) -> int:
    for idx, row in df_preview.iterrows():
        joined = " ".join(str(v).lower() for v in row.tolist() if pd.notna(v))
        if ("bullish" in joined and "bearish" in joined) or "bull-bear" in joined:
            return int(idx)
    return 0


def _find_aaii_header_row_csv(src_path: Path) -> int:
    with src_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.reader(fh)
        for idx, row in enumerate(reader):
            if idx >= 20:
                break
            joined = " ".join(str(v).lower() for v in row if v is not None)
            if ("bullish" in joined and "bearish" in joined) or "bull-bear" in joined:
                return idx
    return 0


def import_aaii_file(
    file_path: Path | str,
    raw_aaii_dir: Path | None = None,
    *,
    start_date: str = DEFAULT_START_DATE,
    now_utc: datetime | None = None,
) -> pd.DataFrame:
    """Import a user-supplied AAII CSV/XLS/XLSX file into SERIES_SCHEMA and preserve raw file untouched."""
    src_path = Path(file_path)
    if not src_path.is_file():
        raise FileNotFoundError(f"AAII local file not found: {src_path}")

    if raw_aaii_dir is not None:
        raw_aaii_dir.mkdir(parents=True, exist_ok=True)
        dest = raw_aaii_dir / src_path.name
        if src_path.resolve() != dest.resolve():
            shutil.copy2(src_path, dest)

    suffix = src_path.suffix.lower()
    if suffix == ".csv":
        hdr = _find_aaii_header_row_csv(src_path)
        raw_df = pd.read_csv(src_path, skiprows=hdr)
    elif suffix in {".xls", ".xlsx"}:
        preview = pd.read_excel(src_path, header=None, nrows=15)
        hdr = _find_aaii_header_row(preview)
        raw_df = pd.read_excel(src_path, header=hdr)
    else:
        raise ValueError(f"Unsupported AAII file extension '{suffix}' (expected .csv, .xls, or .xlsx)")

    return parse_aaii_dataframe(raw_df, start_date=start_date, source="aaii_local", now_utc=now_utc)


def fetch_or_import_aaii(
    client: RateLimitedClient,
    raw_dir: Path,
    resume: ResumeState,
    *,
    aaii_file: Path | None = None,
    start_date: str = DEFAULT_START_DATE,
    now_utc: datetime | None = None,
    refresh: bool = False,
) -> tuple[pd.DataFrame, str, int]:
    """Load local AAII file if provided/present, else probe public AAII/Nasdaq endpoints without bypassing blocks."""
    aaii_dir = raw_dir / "aaii"
    aaii_dir.mkdir(parents=True, exist_ok=True)

    if aaii_file is not None:
        df = import_aaii_file(aaii_file, aaii_dir, start_date=start_date, now_utc=now_utc)
        return df, f"imported_local:{aaii_file.name}", 0

    local_files = sorted(
        p for p in aaii_dir.iterdir() if p.is_file() and p.suffix.lower() in {".csv", ".xls", ".xlsx"}
    )
    if local_files:
        df = import_aaii_file(local_files[-1], None, start_date=start_date, now_utc=now_utc)
        return df, f"imported_local:{local_files[-1].name}", 0

    item_key = "aaii:probe"
    if not refresh and resume.is_done(item_key):
        cached_status = str(resume.data.get("meta", {}).get("aaii_status", "blocked"))
        return _empty_series_df(), cached_status, 0

    requests_made = 0
    nasdaq_key = get_env_key("NASDAQ_DATA_LINK_API_KEY")
    if nasdaq_key:
        resp_nq = client.get(NASDAQ_AAII_URL, params={"api_key": nasdaq_key})
        requests_made += 1
        if resp_nq.status_code == 200:
            payload = resp_nq.json()
            raw_json_p = aaii_dir / "nasdaq_aaii.json"
            raw_json_p.write_bytes(resp_nq.content)
            ds = payload.get("dataset") or {}
            cols = ds.get("column_names") or []
            data = ds.get("data") or []
            if cols and data:
                df = parse_aaii_dataframe(
                    pd.DataFrame(data, columns=cols),
                    start_date=start_date,
                    source="nasdaq_data_link_aaii",
                    now_utc=now_utc,
                )
                resume.data.setdefault("meta", {})["aaii_status"] = "nasdaq_data_link_ok"
                resume.mark_done(item_key)
                return df, "nasdaq_data_link_ok", requests_made

    resp = client.get(AAII_XLS_URL, headers={"User-Agent": "PortfolioManagerV2/1.0"})
    requests_made += 1
    content_type = resp.headers.get("content-type", "").lower()
    is_html_challenge = "text/html" in content_type or b"<html" in resp.content[:300].lower()
    if resp.status_code == 200 and not is_html_challenge and len(resp.content) > 2048:
        xls_p = aaii_dir / "sentiment.xls"
        xls_p.write_bytes(resp.content)
        df = import_aaii_file(xls_p, None, start_date=start_date, now_utc=now_utc)
        resume.data.setdefault("meta", {})["aaii_status"] = "aaii_direct_ok"
        resume.mark_done(item_key)
        return df, "aaii_direct_ok", requests_made

    status_msg = f"blocked_http_{resp.status_code}"
    log.warning(
        "AAII public endpoint returned HTTP %s (anti-bot/Cloudflare/login wall); not bypassing.",
        resp.status_code,
    )
    canonical_aaii_dir = DEFAULT_RAW_DIR / "aaii"
    log_waiting_for_dom(
        "D10",
        f"AAII Sentiment Survey (`aaii_bull_bear`) blocked automated HTTP download (`HTTP {resp.status_code}` "
        "anti-bot challenge on `aaii.com` & `data.nasdaq.com`). Download the official AAII `sentiment.xls` / CSV "
        f"manually and drop it into `{canonical_aaii_dir}` (or run `--aaii-file <path>`) to ingest `aaii_bull_bear`.",
    )
    resume.data.setdefault("meta", {})["aaii_status"] = status_msg
    resume.mark_done(item_key)
    return _empty_series_df(), status_msg, requests_made


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _slice_sample_week(df: pd.DataFrame, *, days: int = 7) -> pd.DataFrame:
    if df.empty:
        return df
    max_ev = df["event_time"].max()
    cutoff = max_ev - pd.Timedelta(days=days)
    parts: list[pd.DataFrame] = []
    for _, grp in df.groupby("field"):
        recent = grp[grp["event_time"] >= cutoff]
        if recent.empty:
            recent = grp.tail(1)
        parts.append(recent)
    out = pd.concat(parts, ignore_index=True)
    return _finalize_series_rows(out.to_dict("records"))


def run_download(
    *,
    mode: str = "full",
    raw_dir: Path | str | None = None,
    clean_path: Path | str | None = None,
    start_date: str = DEFAULT_START_DATE,
    etf_start_date: str = DEFAULT_ETF_START_DATE,
    aaii_file: Path | str | None = None,
    rps: float = DEFAULT_RPS,
    refresh: bool = False,
    now_utc: datetime | None = None,
    client: RateLimitedClient | None = None,
) -> DownloadSummary:
    """Run D10 downloader in ``sample`` (1-week validation + size estimate) or ``full`` mode."""
    if mode not in {"sample", "full"}:
        raise ValueError(f"Unsupported mode '{mode}'; expected 'sample' or 'full'")

    raw_root = Path(raw_dir) if raw_dir is not None else DEFAULT_RAW_DIR
    clean_target = Path(clean_path) if clean_path is not None else DEFAULT_CLEAN_PATH
    if mode == "sample":
        raw_root = raw_root / "_sample_week"
        clean_target = clean_target.parent / "sample_week_series.parquet"
    raw_root.mkdir(parents=True, exist_ok=True)
    clean_target.parent.mkdir(parents=True, exist_ok=True)

    resume = ResumeState(raw_root / "_resume_state.json")
    summary = DownloadSummary(mode=mode)
    own_client = client is None
    http = client or RateLimitedClient(rps=rps, timeout=30.0, max_retries=4)

    try:
        effective_start = start_date
        if mode == "sample":
            anchor = (_utc_now(now_utc) - pd.Timedelta(days=14)).date().isoformat()
            effective_start = max(start_date, anchor)

        # 1. MOVE Index
        move_raw_path = raw_root / "move" / "yahoo_move.json"
        move_payload, move_resumed = fetch_move_raw(
            http,
            move_raw_path,
            resume,
            start_date=effective_start,
            end_dt=now_utc,
            refresh=refresh,
        )
        summary.resumed_items += int(move_resumed)
        summary.requests_made += int(not move_resumed)
        df_move = parse_yahoo_move_json(move_payload, start_date=effective_start, now_utc=now_utc)

        # 2 & 3. CFTC TFF (S&P 500 + BTC)
        start_yr = date.fromisoformat(effective_start).year
        end_yr = _utc_now(now_utc).year
        df_cftc, cftc_reqs, cftc_res = fetch_cftc_years(
            http,
            raw_root,
            resume,
            start_year=start_yr,
            end_year=end_yr,
            start_date=effective_start,
            now_utc=now_utc,
            refresh=refresh,
        )
        summary.requests_made += cftc_reqs
        summary.resumed_items += cftc_res

        # 4. Crypto Fear & Greed
        fg_raw_path = raw_root / "fear_greed" / "fng_all.json"
        fg_payload, fg_resumed = fetch_fear_greed_raw(http, fg_raw_path, resume, refresh=refresh)
        summary.resumed_items += int(fg_resumed)
        summary.requests_made += int(not fg_resumed)
        df_fg = parse_fear_greed_json(fg_payload, start_date=effective_start, now_utc=now_utc)

        # 5. Crypto ETF Flows (SoSoValue + Farside)
        etf_start = max(etf_start_date, effective_start) if mode == "sample" else etf_start_date
        df_etf, etf_reqs, etf_res = fetch_etf_flows(
            http,
            raw_root,
            resume,
            start_date=etf_start,
            now_utc=now_utc,
            refresh=refresh,
        )
        summary.requests_made += etf_reqs
        summary.resumed_items += etf_res

        # 6. AAII Investor Sentiment (local hook or polite probe)
        df_aaii, aaii_status, aaii_reqs = fetch_or_import_aaii(
            http,
            raw_root,
            resume,
            aaii_file=Path(aaii_file) if aaii_file is not None else None,
            start_date=effective_start,
            now_utc=now_utc,
            refresh=refresh,
        )
        summary.aaii_status = aaii_status
        summary.requests_made += aaii_reqs

        non_empty = [d for d in (df_move, df_cftc, df_fg, df_etf, df_aaii) if not d.empty]
        combined = _finalize_series_rows(
            pd.concat(non_empty, ignore_index=True).to_dict("records") if non_empty else []
        )
        if mode == "sample":
            combined = _slice_sample_week(combined, days=7)

        validate_series(combined, allow_nan_values=False)
        write_parquet(combined, clean_target, "series")

        raw_bytes = _dir_size_bytes(raw_root)
        clean_bytes = clean_target.stat().st_size if clean_target.is_file() else 0
        est_full_gb = (raw_bytes + clean_bytes) / (1024**3) if mode == "full" else 0.015
        within_budget, free_gb, budget_msg = check_disk_budget(est_full_gb, raw_root)
        if not within_budget:
            log_waiting_for_dom("D10", f"Disk budget blocked full download ({free_gb:.2f} GB free): {budget_msg}")
            raise RuntimeError(f"Disk budget check failed: {budget_msg}")

        summary.total_rows = int(len(combined))
        summary.raw_bytes = raw_bytes
        summary.clean_bytes = clean_bytes
        summary.estimated_full_gb = est_full_gb
        summary.free_disk_gb = free_gb
        summary.output_path = clean_target
        if not combined.empty:
            for fld, grp in combined.groupby("field"):
                summary.field_counts[str(fld)] = int(len(grp))
                summary.field_date_ranges[str(fld)] = (
                    grp["event_time"].min().date().isoformat(),
                    grp["event_time"].max().date().isoformat(),
                )
        return summary
    finally:
        if own_client:
            http.close()


def _build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Download D10 sentiment, positioning, MOVE, and ETF flows.")
    p.add_argument("--mode", choices=("sample", "full"), default="full")
    p.add_argument("--start-date", default=DEFAULT_START_DATE)
    p.add_argument("--etf-start-date", default=DEFAULT_ETF_START_DATE)
    p.add_argument("--raw-dir", default=str(DEFAULT_RAW_DIR))
    p.add_argument("--clean-path", default=str(DEFAULT_CLEAN_PATH))
    p.add_argument("--aaii-file", default=None, help="Optional local AAII CSV/XLS/XLSX file to import.")
    p.add_argument("--rps", type=float, default=DEFAULT_RPS)
    p.add_argument("--refresh", action="store_true", help="Ignore resume cache and re-download raw files.")
    return p


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = _build_cli().parse_args()
    summary = run_download(
        mode=args.mode,
        raw_dir=Path(args.raw_dir),
        clean_path=Path(args.clean_path),
        start_date=args.start_date,
        etf_start_date=args.etf_start_date,
        aaii_file=Path(args.aaii_file) if args.aaii_file else None,
        rps=args.rps,
        refresh=args.refresh,
    )
    print(
        json.dumps(
            {
                "mode": summary.mode,
                "total_rows": summary.total_rows,
                "field_counts": summary.field_counts,
                "field_date_ranges": summary.field_date_ranges,
                "raw_bytes": summary.raw_bytes,
                "clean_bytes": summary.clean_bytes,
                "estimated_full_gb": round(summary.estimated_full_gb, 6),
                "free_disk_gb": round(summary.free_disk_gb, 2),
                "aaii_status": summary.aaii_status,
                "requests_made": summary.requests_made,
                "resumed_items": summary.resumed_items,
                "output_path": str(summary.output_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
