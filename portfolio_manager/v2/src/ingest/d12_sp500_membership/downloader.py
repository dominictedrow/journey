"""Task D12 downloader: S&P 500 PIT membership, GICS sectors, Alpaca asset flags & XNYS calendar.

Sources:
- fja05680/sp500 (MIT): historical daily-ticker constituent snapshots since 1996 + ticker intervals.
- Wikipedia List of S&P 500 companies (CC BY-SA 4.0): current constituents + GICS sectors (+ optional changes).
- Alpaca Paper Trading v2 `/v2/assets` (PK* key guard): current `tradable`, `shortable`, `easy_to_borrow`.
- `exchange_calendars` (`XNYS`): exact NYSE trading sessions and early-close dates (2016-2027).

Outputs under `data/clean/d12_sp500_membership/`:
- `series.parquet`: strict `contracts.schemas.SERIES_SCHEMA` (`sp500_member`, `sector_code`,
  `tradable`, `shortable`, `easy_to_borrow`, `xnys_is_open`, `xnys_is_early_close`).
- `membership_intervals.parquet`: `(symbol, start_date_utc, end_date_utc, sector, known_time)`
  for fast point-in-time membership lookups.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import exchange_calendars as xcals
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from bs4 import BeautifulSoup

from contracts.schemas import UTC_TS, coerce_utc_timestamps, write_parquet
from contracts.validators import ContractViolationError, validate_series
from src.ingest.common import (
    RateLimitedClient,
    ResumeState,
    check_disk_budget,
    get_env_key,
    log_waiting_for_dom,
)
from src.paths import CONFIGS_DIR, DATA_CLEAN_DIR, DATA_RAW_DIR, PORTFOLIO_MANAGER_ROOT

SOURCE_NAME = "d12_sp500_membership"

FJA_HISTORICAL_URL = (
    "https://raw.githubusercontent.com/fja05680/sp500/master/"
    "S%26P%20500%20Historical%20Components.csv"
)
FJA_INTERVALS_URL = (
    "https://raw.githubusercontent.com/fja05680/sp500/master/"
    "S%26P%20500%20Ticker%20Intervals.csv"
)
FJA_CURRENT_URL = (
    "https://raw.githubusercontent.com/fja05680/sp500/master/"
    "S%26P%20500%20Current%20Components.csv"
)
WIKIPEDIA_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
ALPACA_PAPER_URL = "https://paper-api.alpaca.markets"

DEFAULT_USER_AGENT = "PortfolioManagerV2/1.0 (research-data-ingest)"
DEFAULT_START_DATE = date(2016, 1, 1)
DEFAULT_CALENDAR_END_DATE = date(2027, 12, 31)
DEFAULT_RPS = 2.0
NY_TZ = ZoneInfo("America/New_York")

GICS_SECTOR_CODES: dict[str, int] = {
    "Energy": 10,
    "Materials": 15,
    "Industrials": 20,
    "Consumer Discretionary": 25,
    "Consumer Staples": 30,
    "Health Care": 35,
    "Financials": 40,
    "Information Technology": 45,
    "Communication Services": 50,
    "Utilities": 55,
    "Real Estate": 60,
}

# Historical GICS taxonomy effective dates and member reclassifications (PIT anti-leakage).
GICS_2018_COMM_SERVICES_DATE = date(2018, 9, 28)
GICS_2023_FINANCIALS_DATE = date(2023, 3, 17)

# Legacy Telecommunication Services (GICS 50 prior to 2018-09-28).
GICS_LEGACY_TELECOM_TICKERS: frozenset[str] = frozenset({"T", "VZ", "CTL", "FTR", "LVLT"})

# Information Technology (45) -> Communication Services (50) effective 2018-09-28.
GICS_2018_IT_TO_COMM_TICKERS: frozenset[str] = frozenset(
    {"ATVI", "EA", "FB", "GOOG", "GOOGL", "TTWO", "TWTR"}
)

# Consumer Discretionary (25) -> Communication Services (50) effective 2018-09-28.
GICS_2018_CD_TO_COMM_TICKERS: frozenset[str] = frozenset(
    {
        "CBS",
        "CHTR",
        "CMCSA",
        "DIS",
        "DISCA",
        "DISCK",
        "DISH",
        "FOX",
        "FOXA",
        "IPG",
        "NFLX",
        "NWS",
        "NWSA",
        "OMC",
        "TRIP",
        "VIAB",
    }
)

# Information Technology (45) -> Financials (40) payment-processor reshuffle effective 2023-03-17.
GICS_2023_IT_TO_FIN_TICKERS: frozenset[str] = frozenset(
    {"FIS", "FISV", "FI", "FLT", "CPAY", "GPN", "JKHY", "MA", "PYPL", "V"}
)

_GICS_EXTRA_SECTOR_CODES: dict[str, int] = {
    "Telecommunication Services": 50,
}

_GICS_RESHUFFLE_EVENTS: tuple[tuple[date, str, frozenset[str], str, str], ...] = (
    (
        GICS_2018_COMM_SERVICES_DATE,
        "Information Technology",
        GICS_2018_IT_TO_COMM_TICKERS,
        "Communication Services",
        "gics_2018_09_28_reshuffle",
    ),
    (
        GICS_2018_COMM_SERVICES_DATE,
        "Consumer Discretionary",
        GICS_2018_CD_TO_COMM_TICKERS,
        "Communication Services",
        "gics_2018_09_28_reshuffle",
    ),
    (
        GICS_2023_FINANCIALS_DATE,
        "Information Technology",
        GICS_2023_IT_TO_FIN_TICKERS,
        "Financials",
        "gics_2023_03_17_reshuffle",
    ),
)

_SECTOR_ALIASES: dict[str, str] = {
    "telecommunications services": "Communication Services",
    "telecommunication services": "Communication Services",
    "information technology": "Information Technology",
    "health care": "Health Care",
    "consumer discretionary": "Consumer Discretionary",
    "consumer staples": "Consumer Staples",
    "communication services": "Communication Services",
    "real estate": "Real Estate",
    "financials": "Financials",
    "industrials": "Industrials",
    "materials": "Materials",
    "energy": "Energy",
    "utilities": "Utilities",
}

# Ticker renames / share classes whose current GICS sector is carried by the successor symbol.
RENAME_CANONICAL_MAP: dict[str, str] = {
    "ABC": "COR",
    "ACE": "CB",
    "ANTM": "ELV",
    "BHGE": "BKR",
    "BHI": "BKR",
    "BK": "BNY",
    "BLL": "BALL",
    "CBG": "CBRE",
    "COH": "TPR",
    "FB": "META",
    "FI": "FISV",
    "FLT": "CPAY",
    "HCN": "WELL",
    "HRS": "LHX",
    "JEC": "J",
    "LUK": "JEF",
    "MHFI": "SPGI",
    "MMC": "MRSH",
    "NLOK": "GEN",
    "PCLN": "BKNG",
    "PEAK": "DOC",
    "PKI": "RVTY",
    "RE": "EG",
    "TMK": "GL",
    "TSO": "ANDV",
    "TYC": "JCI",
    "UA.C": "UA",
    "UTX": "RTX",
    "WLTW": "WTW",
}

# Curated historical GICS sectors for former/acquired 2016+ S&P 500 tickers not in current tables.
HISTORICAL_SECTOR_MAP: dict[str, str] = {
    "AA": "Materials",
    "AES": "Utilities",
    "ARE": "Real Estate",
    "BMS": "Materials",
    "DLPH": "Consumer Discretionary",
    "DPS": "Consumer Staples",
    "DWDP": "Materials",
    "EQR": "Real Estate",
    "FBIN": "Industrials",
    "MBC": "Industrials",
    "MOS": "Materials",
    "TECH": "Health Care",
    "TFCF": "Communication Services",
    "TFCFA": "Communication Services",
    "WRK": "Materials",
    "WYN": "Consumer Discretionary",
    "YHOO": "Information Technology",
}

INTERVALS_COLUMNS: tuple[str, ...] = (
    "symbol",
    "start_date_utc",
    "end_date_utc",
    "sector",
    "known_time",
)

INTERVALS_SCHEMA = pa.schema(
    [
        pa.field("symbol", pa.string(), nullable=False),
        pa.field("start_date_utc", UTC_TS, nullable=False),
        pa.field("end_date_utc", UTC_TS, nullable=True),
        pa.field("sector", pa.string(), nullable=True),
        pa.field("known_time", UTC_TS, nullable=False),
    ]
)


@dataclass(frozen=True)
class D12Config:
    """Configuration for D12 S&P 500 membership, sector, Alpaca metadata, and calendar download."""

    start_date: date = DEFAULT_START_DATE
    calendar_end_date: date = DEFAULT_CALENDAR_END_DATE
    rps: float = DEFAULT_RPS
    wikipedia_min_rows: int = 450
    enforce_disk_budget: bool = True
    raw_dir: Path = DATA_RAW_DIR / SOURCE_NAME
    clean_dir: Path = DATA_CLEAN_DIR / SOURCE_NAME
    assets_yaml: Path = CONFIGS_DIR / "assets.yaml"
    v1_sector_overrides: Path = PORTFOLIO_MANAGER_ROOT / "v1" / "configs" / "sector_overrides.yaml"
    fja_historical_url: str = FJA_HISTORICAL_URL
    fja_intervals_url: str = FJA_INTERVALS_URL
    fja_current_url: str = FJA_CURRENT_URL
    wikipedia_url: str = WIKIPEDIA_URL
    alpaca_paper_url: str = ALPACA_PAPER_URL


@dataclass
class DownloadSummary:
    """Counts, date ranges, and file paths produced by a D12 run."""

    series_rows: int = 0
    intervals_rows: int = 0
    unique_sp500_tickers: int = 0
    current_sp500_tickers: int = 0
    removed_sp500_tickers: int = 0
    alpaca_assets_matched: int = 0
    xnys_days: int = 0
    xnys_open_sessions: int = 0
    min_event_time: pd.Timestamp | None = None
    max_event_time: pd.Timestamp | None = None
    raw_bytes: int = 0
    clean_bytes: int = 0
    skipped_resumed: list[str] = field(default_factory=list)
    series_path: Path | None = None
    intervals_path: Path | None = None


def _et_midnight_utc(d: date) -> pd.Timestamp:
    """Convert NY wall-clock 00:00:00 on date `d` to a UTC pandas Timestamp."""
    return pd.Timestamp(datetime.combine(d, time(0, 0, 0), tzinfo=NY_TZ).astimezone(UTC))


def load_alpaca_credentials() -> tuple[str, str]:
    """Load and validate paper-only Alpaca credentials from environment / .env."""
    key_id = get_env_key("ALPACA_API_KEY_ID")
    secret = get_env_key("ALPACA_API_SECRET_KEY")
    if not key_id or not secret:
        raise ValueError("Missing ALPACA_API_KEY_ID or ALPACA_API_SECRET_KEY in environment/.env")
    if not key_id.startswith("PK"):
        raise ValueError("ALPACA_API_KEY_ID must be a paper trading key starting with 'PK'")
    return key_id, secret


def normalize_sector_name(raw_sector: str | None) -> str | None:
    """Normalize a GICS sector label to one of the 11 canonical GICS sector strings."""
    if raw_sector is None:
        return None
    cleaned = " ".join(str(raw_sector).strip().split())
    if not cleaned or cleaned.lower() in ("nan", "none"):
        return None
    if cleaned in GICS_SECTOR_CODES:
        return cleaned
    return _SECTOR_ALIASES.get(cleaned.lower(), cleaned)


def parse_fja_historical(text: str) -> list[tuple[date, frozenset[str]]]:
    """Parse `S&P 500 Historical Components.csv` into sorted `(effective_date, tickers)` tuples."""
    rows: list[tuple[date, frozenset[str]]] = []
    reader = csv.DictReader(io.StringIO(text))
    for row in reader:
        raw_date = (row.get("date") or "").strip()
        raw_tickers = row.get("tickers") or ""
        if not raw_date:
            continue
        dt = date.fromisoformat(raw_date)
        tickers = frozenset(t.strip().upper() for t in raw_tickers.split(",") if t.strip())
        if tickers:
            rows.append((dt, tickers))
    rows.sort(key=lambda item: item[0])
    if not rows:
        raise ValueError("fja05680 historical CSV yielded no snapshots")
    return rows


def parse_fja_intervals(text: str) -> list[dict[str, Any]]:
    """Parse `S&P 500 Ticker Intervals.csv` into normalized interval dicts."""
    out: list[dict[str, Any]] = []
    reader = csv.DictReader(io.StringIO(text))
    for row in reader:
        sym = (row.get("ticker") or "").strip().upper()
        s_raw = (row.get("start_date") or "").strip()
        e_raw = (row.get("end_date") or "").strip()
        if not sym or not s_raw:
            continue
        out.append(
            {
                "symbol": sym,
                "company": (row.get("company") or "").strip(),
                "start_date": date.fromisoformat(s_raw),
                "end_date": date.fromisoformat(e_raw) if e_raw else None,
            }
        )
    return out


def parse_fja_current(text: str) -> list[dict[str, str]]:
    """Parse `S&P 500 Current Components.csv` for symbol + GICS sector metadata."""
    out: list[dict[str, str]] = []
    reader = csv.DictReader(io.StringIO(text))
    for row in reader:
        sym = (row.get("Symbol") or "").strip().upper()
        sec = normalize_sector_name(row.get("GICS Sector"))
        if sym:
            out.append({"symbol": sym, "sector": sec or "", "name": (row.get("Security") or "").strip()})
    return out


def parse_wikipedia_constituents(html: str, *, min_rows: int = 450) -> list[dict[str, Any]]:
    """Parse Wikipedia's `constituents` table into symbol, name, GICS sector, and CIK."""
    soup = BeautifulSoup(html, "lxml")
    table = soup.find("table", {"id": "constituents"})
    if table is None:
        raise ValueError("Wikipedia HTML missing table#constituents")
    df = pd.read_html(io.StringIO(str(table)), flavor="lxml")[0]
    required = {"Symbol", "Security", "GICS Sector"}
    if not required.issubset(set(df.columns)):
        raise ValueError(f"Wikipedia constituents columns changed: {list(df.columns)}")
    out: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        sym = str(row["Symbol"]).strip().upper()
        if not sym or sym == "NAN":
            continue
        cik_val = row.get("CIK")
        cik_str = f"{int(cik_val):010d}" if pd.notna(cik_val) else None
        out.append(
            {
                "symbol": sym,
                "name": str(row["Security"]).strip(),
                "sector": normalize_sector_name(str(row["GICS Sector"])),
                "cik": cik_str,
            }
        )
    if len(out) < min_rows:
        raise ValueError(f"Wikipedia constituents returned only {len(out)} rows (< {min_rows})")
    return out


def parse_wikipedia_changes(html: str) -> list[dict[str, Any]]:
    """Parse optional Wikipedia `changes` table if present on the page (returns [] if absent)."""
    soup = BeautifulSoup(html, "lxml")
    table = soup.find("table", {"id": "changes"})
    if table is None:
        return []
    df = pd.read_html(io.StringIO(str(table)), flavor="lxml")[0]
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = ["_".join(str(c).strip() for c in col if str(c).strip()) for col in df.columns]
    records: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        vals = {str(k).lower(): str(v).strip() for k, v in row.items() if pd.notna(v)}
        records.append(vals)
    return records


def load_v1_sector_overrides(path: Path | None) -> dict[str, str]:
    """Load read-only historical GICS sectors from v1 sector_overrides.yaml when present."""
    if path is None or not path.is_file():
        return {}
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    out: dict[str, str] = {}
    for entry in raw.get("entries", []):
        sec = normalize_sector_name(entry.get("sector"))
        if not sec or sec not in GICS_SECTOR_CODES:
            continue
        ticker = str(entry.get("ticker", "")).strip().upper()
        if ticker:
            out.setdefault(ticker, sec)
        sec_key = str(entry.get("security_key", "")).strip()
        if ":" in sec_key:
            key_ticker = sec_key.split(":")[1].strip().upper()
            if key_ticker:
                out.setdefault(key_ticker, sec)
    return out


def resolve_sector_map(
    tickers: Sequence[str],
    *,
    wiki_rows: Sequence[dict[str, Any]] = (),
    fja_current_rows: Sequence[dict[str, Any]] = (),
    v1_overrides_path: Path | None = None,
) -> dict[str, tuple[str, str]]:
    """Resolve `symbol -> (gics_sector_name, source_tag)` across current, v1, rename, and historical maps."""
    direct: dict[str, tuple[str, str]] = {}

    for row in fja_current_rows:
        sym = str(row.get("symbol", "")).strip().upper()
        sec = normalize_sector_name(row.get("sector"))
        if sym and sec in GICS_SECTOR_CODES:
            direct[sym] = (sec, "fja_current_gics")

    for row in wiki_rows:
        sym = str(row.get("symbol", "")).strip().upper()
        sec = normalize_sector_name(row.get("sector"))
        if sym and sec in GICS_SECTOR_CODES:
            direct[sym] = (sec, "wikipedia_gics")

    v1_map = load_v1_sector_overrides(v1_overrides_path)
    resolved: dict[str, tuple[str, str]] = {}

    for raw_sym in tickers:
        sym = raw_sym.strip().upper()
        if sym in direct:
            resolved[sym] = direct[sym]
            continue
        if sym in v1_map:
            resolved[sym] = (v1_map[sym], "v1_sector_overrides")
            continue
        canon = RENAME_CANONICAL_MAP.get(sym)
        if canon:
            if canon in direct:
                resolved[sym] = (direct[canon][0], "rename_canonical_gics")
                continue
            if canon in v1_map:
                resolved[sym] = (v1_map[canon], "rename_canonical_gics")
                continue
        hist_sec = HISTORICAL_SECTOR_MAP.get(sym)
        if hist_sec and hist_sec in GICS_SECTOR_CODES:
            resolved[sym] = (hist_sec, "historical_gics_map")
    return resolved


def _load_core_equity_symbols(assets_yaml: Path | None) -> list[str]:
    if assets_yaml is None or not assets_yaml.is_file():
        return []
    cfg = yaml.safe_load(assets_yaml.read_text(encoding="utf-8")) or {}
    syms: list[str] = []
    bench = (cfg.get("benchmarks") or {}).get("sp500")
    if bench:
        syms.append(str(bench))
    for group in ("international_etfs", "sector_etfs"):
        vals = cfg.get(group) or {}
        if isinstance(vals, dict):
            syms.extend(str(v) for v in vals.values())
    for group in ("fat_caps", "dat_stocks"):
        vals = cfg.get(group) or []
        if isinstance(vals, list):
            syms.extend(str(v) for v in vals)
    return list(dict.fromkeys(s.strip().upper() for s in syms if str(s).strip()))


def sector_name_to_code(sector_name: str | None) -> int | None:
    """Map a canonical or historical PIT GICS sector name to its integer GICS code."""
    if not sector_name:
        return None
    if sector_name in GICS_SECTOR_CODES:
        return GICS_SECTOR_CODES[sector_name]
    return _GICS_EXTRA_SECTOR_CODES.get(sector_name)


def resolve_pit_sector_name(symbol: str, current_sector: str | None, as_of_date: date) -> str | None:
    """Return the point-in-time GICS sector name valid on `as_of_date` without future reshuffle leakage."""
    if not current_sector:
        return None
    sym = symbol.strip().upper()
    if as_of_date < GICS_2018_COMM_SERVICES_DATE:
        if sym in GICS_2018_IT_TO_COMM_TICKERS:
            return "Information Technology"
        if sym in GICS_2018_CD_TO_COMM_TICKERS:
            return "Consumer Discretionary"
        if current_sector == "Communication Services" or sym in GICS_LEGACY_TELECOM_TICKERS:
            return "Telecommunication Services"
    if as_of_date < GICS_2023_FINANCIALS_DATE and sym in GICS_2023_IT_TO_FIN_TICKERS:
        return "Information Technology"
    return current_sector


def build_membership_intervals(
    snapshots: Sequence[tuple[date, frozenset[str]]],
    *,
    sector_map: dict[str, tuple[str, str]],
    start_date: date = DEFAULT_START_DATE,
) -> pd.DataFrame:
    """Derive clean PIT membership intervals overlapping `[start_date, ...]` from snapshots."""
    ordered = sorted(snapshots, key=lambda item: item[0])
    open_spells: dict[str, date] = {}
    intervals: list[dict[str, Any]] = []

    for snap_date, members in ordered:
        for sym in sorted(members - open_spells.keys()):
            open_spells[sym] = snap_date
        for sym in sorted(open_spells.keys() - members):
            s_dt = open_spells.pop(sym)
            if snap_date >= start_date:
                intervals.append({"symbol": sym, "start_date": s_dt, "end_date": snap_date})

    for sym, s_dt in sorted(open_spells.items()):
        intervals.append({"symbol": sym, "start_date": s_dt, "end_date": None})

    rows: list[dict[str, Any]] = []
    one_sec = pd.Timedelta(seconds=1)
    for item in intervals:
        sym = item["symbol"]
        s_utc = _et_midnight_utc(item["start_date"])
        e_utc = _et_midnight_utc(item["end_date"]) if item["end_date"] is not None else pd.NaT
        sec_info = sector_map.get(sym)
        pit_sector = (
            resolve_pit_sector_name(sym, sec_info[0], item["start_date"])
            if sec_info
            else None
        )
        rows.append(
            {
                "symbol": sym,
                "start_date_utc": s_utc,
                "end_date_utc": e_utc,
                "sector": pit_sector,
                "known_time": s_utc + one_sec,
            }
        )

    if not rows:
        df = pd.DataFrame(
            {
                "symbol": pd.Series(dtype="object"),
                "start_date_utc": pd.Series(dtype="datetime64[ns, UTC]"),
                "end_date_utc": pd.Series(dtype="datetime64[ns, UTC]"),
                "sector": pd.Series(dtype="object"),
                "known_time": pd.Series(dtype="datetime64[ns, UTC]"),
            }
        )
    else:
        df = pd.DataFrame(rows)
        df = coerce_utc_timestamps(df, ("start_date_utc", "end_date_utc", "known_time"))
        df = df.sort_values(["start_date_utc", "symbol"]).reset_index(drop=True)

    validate_membership_intervals(df)
    return df


def validate_membership_intervals(df: pd.DataFrame) -> None:
    """Validate `membership_intervals.parquet` schema and causality invariants."""
    missing = [c for c in INTERVALS_COLUMNS if c not in df.columns]
    if missing:
        raise ContractViolationError(f"[membership_intervals] Missing columns: {missing}")
    if df.empty:
        return
    for col in ("start_date_utc", "known_time"):
        if df[col].isna().any():
            raise ContractViolationError(f"[membership_intervals] Null values in '{col}'")
        if not isinstance(df[col].dtype, pd.DatetimeTZDtype):
            raise ContractViolationError(f"[membership_intervals] '{col}' must be UTC tz-aware")
    if not isinstance(df["end_date_utc"].dtype, pd.DatetimeTZDtype):
        raise ContractViolationError("[membership_intervals] 'end_date_utc' must be UTC tz-aware")
    if df["symbol"].isna().any() or (df["symbol"].astype(str).str.len() == 0).any():
        raise ContractViolationError("[membership_intervals] Empty symbol detected")
    if (df["known_time"] < df["start_date_utc"]).any():
        raise ContractViolationError("[membership_intervals] known_time precedes start_date_utc")
    has_end = df["end_date_utc"].notna()
    if (df.loc[has_end, "end_date_utc"] <= df.loc[has_end, "start_date_utc"]).any():
        raise ContractViolationError("[membership_intervals] end_date_utc must be after start_date_utc")


def get_sp500_members_as_of(intervals_df: pd.DataFrame, as_of_utc: pd.Timestamp | str) -> list[str]:
    """Return sorted S&P 500 symbols active strictly point-in-time at `as_of_utc`."""
    ts = pd.Timestamp(as_of_utc)
    if ts.tzinfo is None:
        raise ContractViolationError("as_of_utc must be timezone-aware UTC")
    ts_utc = ts.tz_convert("UTC")
    mask = (
        (intervals_df["known_time"] <= ts_utc)
        & (intervals_df["start_date_utc"] <= ts_utc)
        & (intervals_df["end_date_utc"].isna() | (ts_utc < intervals_df["end_date_utc"]))
    )
    return sorted(intervals_df.loc[mask, "symbol"].astype(str).unique().tolist())


def is_sp500_member_as_of(
    intervals_df: pd.DataFrame, symbol: str, as_of_utc: pd.Timestamp | str
) -> bool:
    """Return True if `symbol` was an S&P 500 member strictly point-in-time at `as_of_utc`."""
    sym = symbol.strip().upper()
    return sym in set(get_sp500_members_as_of(intervals_df, as_of_utc))


def build_xnys_calendar_rows(start_date: date, end_date: date) -> tuple[list[dict[str, Any]], int]:
    """Build `xnys_is_open` and `xnys_is_early_close` rows for every calendar day in `[start_date, end_date]`."""
    cal = xcals.get_calendar("XNYS", start=start_date.isoformat(), end=end_date.isoformat())
    session_set = {pd.Timestamp(s).date() for s in cal.sessions}
    rows: list[dict[str, Any]] = []
    one_sec = pd.Timedelta(seconds=1)
    open_count = 0

    for d_ts in pd.date_range(start_date, end_date, freq="D"):
        d = d_ts.date()
        ev = _et_midnight_utc(d)
        kn = ev + one_sec
        is_open = d in session_set
        is_early = False
        if is_open:
            open_count += 1
            close_ny = pd.Timestamp(cal.session_close(pd.Timestamp(d))).tz_convert(NY_TZ)
            is_early = close_ny.hour < 16
        rows.append(
            {
                "asset_id": "XNYS",
                "event_time": ev,
                "known_time": kn,
                "field": "xnys_is_open",
                "value": 1.0 if is_open else 0.0,
                "source": "exchange_calendars_xnys",
            }
        )
        rows.append(
            {
                "asset_id": "XNYS",
                "event_time": ev,
                "known_time": kn,
                "field": "xnys_is_early_close",
                "value": 1.0 if is_early else 0.0,
                "source": "exchange_calendars_xnys",
            }
        )
    return rows, open_count


def _build_membership_series_rows(
    snapshots: Sequence[tuple[date, frozenset[str]]],
    *,
    wiki_tickers: frozenset[str] | None,
    wiki_fetch_utc: pd.Timestamp | None,
    sector_map: dict[str, tuple[str, str]],
    start_date: date,
) -> list[dict[str, Any]]:
    """Build PIT transition rows for `sp500_member` and entry rows for `sector_code`."""
    ordered = sorted(snapshots, key=lambda item: item[0])
    idx_base = max((i for i, (d, _) in enumerate(ordered) if d <= start_date), default=0)
    window_snaps = ordered[idx_base:]
    if not window_snaps:
        return []

    rows: list[dict[str, Any]] = []
    one_sec = pd.Timedelta(seconds=1)
    base_date, base_members = window_snaps[0]
    base_ev = _et_midnight_utc(base_date)
    base_kn = base_ev + one_sec
    seen_tickers: set[str] = set()

    def _emit_sector(sym: str, ev: pd.Timestamp, kn: pd.Timestamp, eff_date: date) -> None:
        if sym in seen_tickers:
            return
        seen_tickers.add(sym)
        sec_info = sector_map.get(sym)
        if not sec_info:
            return
        pit_sec_name = resolve_pit_sector_name(sym, sec_info[0], eff_date)
        pit_code = sector_name_to_code(pit_sec_name)
        if pit_code is not None:
            rows.append(
                {
                    "asset_id": sym,
                    "event_time": ev,
                    "known_time": kn,
                    "field": "sector_code",
                    "value": float(pit_code),
                    "source": sec_info[1],
                }
            )

    for sym in sorted(base_members):
        rows.append(
            {
                "asset_id": sym,
                "event_time": base_ev,
                "known_time": base_kn,
                "field": "sp500_member",
                "value": 1.0,
                "source": "fja05680_sp500",
            }
        )
        _emit_sector(sym, base_ev, base_kn, base_date)

    prev = base_members
    for snap_date, curr in window_snaps[1:]:
        ev = _et_midnight_utc(snap_date)
        kn = ev + one_sec
        for sym in sorted(curr - prev):
            rows.append(
                {
                    "asset_id": sym,
                    "event_time": ev,
                    "known_time": kn,
                    "field": "sp500_member",
                    "value": 1.0,
                    "source": "fja05680_sp500",
                }
            )
            _emit_sector(sym, ev, kn, snap_date)
        for sym in sorted(prev - curr):
            rows.append(
                {
                    "asset_id": sym,
                    "event_time": ev,
                    "known_time": kn,
                    "field": "sp500_member",
                    "value": 0.0,
                    "source": "fja05680_sp500",
                }
            )
        prev = curr

    # Emit PIT GICS reclassification transitions on their true effective dates for active constituents.
    latest_snap_date = window_snaps[-1][0]
    for eff_date, _pre_sec, tickers, post_sec, src_tag in _GICS_RESHUFFLE_EVENTS:
        if eff_date <= base_date or eff_date > latest_snap_date:
            continue
        idx_eff = max((i for i, (d, _) in enumerate(ordered) if d <= eff_date), default=-1)
        if idx_eff < 0:
            continue
        active_on_eff = ordered[idx_eff][1]
        post_code = sector_name_to_code(post_sec)
        if post_code is None:
            continue
        r_ev = _et_midnight_utc(eff_date)
        r_kn = r_ev + one_sec
        for sym in sorted(active_on_eff & tickers):
            rows.append(
                {
                    "asset_id": sym,
                    "event_time": r_ev,
                    "known_time": r_kn,
                    "field": "sector_code",
                    "value": float(post_code),
                    "source": src_tag,
                }
            )

    # If live Wikipedia constituents differ from the latest fja05680 snapshot, record the delta at fetch time.
    if wiki_tickers and wiki_fetch_utc is not None and wiki_tickers != prev:
        w_kn = wiki_fetch_utc.tz_convert("UTC")
        w_ev = w_kn - one_sec
        w_date = w_ev.tz_convert(NY_TZ).date()
        for sym in sorted(wiki_tickers - prev):
            rows.append(
                {
                    "asset_id": sym,
                    "event_time": w_ev,
                    "known_time": w_kn,
                    "field": "sp500_member",
                    "value": 1.0,
                    "source": "wikipedia_sp500",
                }
            )
            _emit_sector(sym, w_ev, w_kn, w_date)
        for sym in sorted(prev - wiki_tickers):
            rows.append(
                {
                    "asset_id": sym,
                    "event_time": w_ev,
                    "known_time": w_kn,
                    "field": "sp500_member",
                    "value": 0.0,
                    "source": "wikipedia_sp500",
                }
            )

    return rows


def _build_alpaca_metadata_rows(
    symbols: Sequence[str],
    alpaca_assets: dict[str, dict[str, Any]],
    fetch_utc: pd.Timestamp,
) -> tuple[list[dict[str, Any]], int]:
    """Build current-snapshot `tradable`, `shortable`, and `easy_to_borrow` series rows."""
    kn = fetch_utc.tz_convert("UTC")
    ev = kn - pd.Timedelta(seconds=1)
    rows: list[dict[str, Any]] = []
    matched = 0

    for raw_sym in sorted({s.strip().upper() for s in symbols if s.strip()}):
        asset = alpaca_assets.get(raw_sym)
        if asset is not None:
            matched += 1
            src = "alpaca_assets"
            vals = (
                ("tradable", 1.0 if bool(asset.get("tradable")) else 0.0),
                ("shortable", 1.0 if bool(asset.get("shortable")) else 0.0),
                ("easy_to_borrow", 1.0 if bool(asset.get("easy_to_borrow")) else 0.0),
            )
        else:
            src = "alpaca_assets_unlisted"
            vals = (("tradable", 0.0), ("shortable", 0.0), ("easy_to_borrow", 0.0))

        for field_name, val in vals:
            rows.append(
                {
                    "asset_id": raw_sym,
                    "event_time": ev,
                    "known_time": kn,
                    "field": field_name,
                    "value": val,
                    "source": src,
                }
            )
    return rows, matched


def _write_bytes_atomic(path: Path, payload: bytes) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(payload)
    tmp.replace(path)
    return path.stat().st_size


def _write_intervals_parquet(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = coerce_utc_timestamps(df.loc[:, list(INTERVALS_COLUMNS)], ("start_date_utc", "end_date_utc", "known_time"))
    table = pa.Table.from_pandas(ordered, schema=INTERVALS_SCHEMA, preserve_index=False)
    tmp = path.with_suffix(".parquet.tmp")
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(path)
    return path


def _fetch_raw_if_needed(
    *,
    key: str,
    raw_path: Path,
    state: ResumeState,
    force: bool,
    fetcher: Callable[[], bytes],
    skipped_resumed: list[str],
) -> bytes:
    if not force and state.is_done(key) and raw_path.is_file():
        skipped_resumed.append(key)
        return raw_path.read_bytes()
    payload = fetcher()
    _write_bytes_atomic(raw_path, payload)
    state.mark_done(key)
    return payload


def download_all(
    cfg: D12Config | None = None,
    *,
    force: bool = False,
    http_client: Any | None = None,
    clock: Callable[[], datetime] | None = None,
    alpaca_creds: tuple[str, str] | None = None,
) -> DownloadSummary:
    """Resumably download S&P 500 membership, GICS sectors, Alpaca metadata, and XNYS calendar."""
    conf = cfg or D12Config()
    conf.raw_dir.mkdir(parents=True, exist_ok=True)
    conf.clean_dir.mkdir(parents=True, exist_ok=True)

    if conf.enforce_disk_budget:
        ok, free_gb, msg = check_disk_budget(0.05, data_dir=conf.clean_dir.parent)
        if not ok:
            log_waiting_for_dom("D12", f"Disk budget blocked before download (free={free_gb:.2f} GB): {msg}")
            raise RuntimeError(msg)

    now_fn = clock or (lambda: datetime.now(UTC))
    state = ResumeState(conf.raw_dir / "resume_state.json")
    summary = DownloadSummary()
    key_id, secret = alpaca_creds or load_alpaca_credentials()
    if not key_id.startswith("PK"):
        raise ValueError("ALPACA_API_KEY_ID must be a paper trading key starting with 'PK'")

    alpaca_headers = {"APCA-API-KEY-ID": key_id, "APCA-API-SECRET-KEY": secret}
    owns_client = http_client is None
    client = http_client or RateLimitedClient(
        rps=conf.rps,
        headers={"User-Agent": DEFAULT_USER_AGENT},
    )

    try:
        def _get_bytes(url: str, *, params: dict[str, Any] | None = None, headers: dict[str, str] | None = None) -> bytes:
            resp = client.get(url, params=params, headers=headers)
            resp.raise_for_status()
            return resp.content

        fja_hist_bytes = _fetch_raw_if_needed(
            key="fja_historical_components",
            raw_path=conf.raw_dir / "fja_historical_components.csv",
            state=state,
            force=force,
            fetcher=lambda: _get_bytes(conf.fja_historical_url),
            skipped_resumed=summary.skipped_resumed,
        )
        fja_int_bytes = _fetch_raw_if_needed(
            key="fja_ticker_intervals",
            raw_path=conf.raw_dir / "fja_ticker_intervals.csv",
            state=state,
            force=force,
            fetcher=lambda: _get_bytes(conf.fja_intervals_url),
            skipped_resumed=summary.skipped_resumed,
        )
        fja_curr_bytes = _fetch_raw_if_needed(
            key="fja_current_components",
            raw_path=conf.raw_dir / "fja_current_components.csv",
            state=state,
            force=force,
            fetcher=lambda: _get_bytes(conf.fja_current_url),
            skipped_resumed=summary.skipped_resumed,
        )

        wiki_meta = state.data.setdefault("meta", {})
        wiki_bytes = _fetch_raw_if_needed(
            key="wikipedia_sp500",
            raw_path=conf.raw_dir / "wikipedia_sp500.html",
            state=state,
            force=force,
            fetcher=lambda: _get_bytes(conf.wikipedia_url),
            skipped_resumed=summary.skipped_resumed,
        )
        if "wikipedia_fetch_utc" not in wiki_meta or force:
            wiki_meta["wikipedia_fetch_utc"] = now_fn().astimezone(UTC).isoformat()
            state.save()
        wiki_fetch_utc = pd.Timestamp(wiki_meta["wikipedia_fetch_utc"]).tz_convert("UTC")

        active_bytes = _fetch_raw_if_needed(
            key="alpaca_assets_active",
            raw_path=conf.raw_dir / "alpaca_assets_active.json",
            state=state,
            force=force,
            fetcher=lambda: _get_bytes(
                f"{conf.alpaca_paper_url.rstrip('/')}/v2/assets",
                params={"asset_class": "us_equity", "status": "active"},
                headers=alpaca_headers,
            ),
            skipped_resumed=summary.skipped_resumed,
        )
        inactive_bytes = _fetch_raw_if_needed(
            key="alpaca_assets_inactive",
            raw_path=conf.raw_dir / "alpaca_assets_inactive.json",
            state=state,
            force=force,
            fetcher=lambda: _get_bytes(
                f"{conf.alpaca_paper_url.rstrip('/')}/v2/assets",
                params={"asset_class": "us_equity", "status": "inactive"},
                headers=alpaca_headers,
            ),
            skipped_resumed=summary.skipped_resumed,
        )
        if "alpaca_fetch_utc" not in wiki_meta or force:
            wiki_meta["alpaca_fetch_utc"] = now_fn().astimezone(UTC).isoformat()
            state.save()
        alpaca_fetch_utc = pd.Timestamp(wiki_meta["alpaca_fetch_utc"]).tz_convert("UTC")
    finally:
        if owns_client and hasattr(client, "close"):
            client.close()

    # Parse raw payloads
    snapshots = parse_fja_historical(fja_hist_bytes.decode("utf-8"))
    _ = parse_fja_intervals(fja_int_bytes.decode("utf-8"))
    fja_current_rows = parse_fja_current(fja_curr_bytes.decode("utf-8"))
    wiki_html = wiki_bytes.decode("utf-8", errors="replace")
    wiki_rows = parse_wikipedia_constituents(wiki_html, min_rows=conf.wikipedia_min_rows)
    _ = parse_wikipedia_changes(wiki_html)

    wiki_tickers = frozenset(r["symbol"] for r in wiki_rows)
    latest_fja_date, latest_fja_tickers = snapshots[-1]
    all_snapshots = list(snapshots)
    if wiki_tickers != latest_fja_tickers:
        wiki_day = wiki_fetch_utc.tz_convert(NY_TZ).date()
        if wiki_day > latest_fja_date:
            all_snapshots.append((wiki_day, wiki_tickers))

    # Universe of S&P 500 tickers active on or after start_date
    idx_base = max((i for i, (d, _) in enumerate(all_snapshots) if d <= conf.start_date), default=0)
    sp500_tickers_window = sorted({sym for _, mem in all_snapshots[idx_base:] for sym in mem})
    current_members = sorted(all_snapshots[-1][1])
    removed_members = sorted(set(sp500_tickers_window) - set(current_members))

    sector_map = resolve_sector_map(
        sp500_tickers_window,
        wiki_rows=wiki_rows,
        fja_current_rows=fja_current_rows,
        v1_overrides_path=conf.v1_sector_overrides,
    )

    # Alpaca asset map (active overwrites inactive if symbol was reused)
    alpaca_assets: dict[str, dict[str, Any]] = {}
    for raw_json in (inactive_bytes, active_bytes):
        for asset in json.loads(raw_json.decode("utf-8")):
            sym = str(asset.get("symbol", "")).strip().upper()
            if sym:
                alpaca_assets[sym] = asset

    core_equities = _load_core_equity_symbols(conf.assets_yaml)
    alpaca_universe = sorted(set(sp500_tickers_window) | set(core_equities))

    # Build clean tables
    intervals_df = build_membership_intervals(
        all_snapshots,
        sector_map=sector_map,
        start_date=conf.start_date,
    )
    intervals_path = _write_intervals_parquet(intervals_df, conf.clean_dir / "membership_intervals.parquet")

    series_rows: list[dict[str, Any]] = []
    series_rows.extend(
        _build_membership_series_rows(
            snapshots,
            wiki_tickers=wiki_tickers,
            wiki_fetch_utc=wiki_fetch_utc,
            sector_map=sector_map,
            start_date=conf.start_date,
        )
    )
    alpaca_rows, matched_count = _build_alpaca_metadata_rows(alpaca_universe, alpaca_assets, alpaca_fetch_utc)
    series_rows.extend(alpaca_rows)
    cal_rows, open_sessions = build_xnys_calendar_rows(conf.start_date, conf.calendar_end_date)
    series_rows.extend(cal_rows)

    series_df = pd.DataFrame(series_rows)
    series_df = coerce_utc_timestamps(series_df, ("event_time", "known_time"))
    series_df = (
        series_df.sort_values(["event_time", "asset_id", "field"])
        .drop_duplicates(subset=["asset_id", "field", "event_time"], keep="last")
        .reset_index(drop=True)
    )
    validate_series(series_df, allow_nan_values=False)
    series_path = write_parquet(series_df, conf.clean_dir / "series.parquet", "series")
    state.mark_done("build_clean_parquet")

    raw_bytes = sum(p.stat().st_size for p in conf.raw_dir.iterdir() if p.is_file() and p.name != "resume_state.json")
    clean_bytes = series_path.stat().st_size + intervals_path.stat().st_size

    summary.series_rows = len(series_df)
    summary.intervals_rows = len(intervals_df)
    summary.unique_sp500_tickers = len(sp500_tickers_window)
    summary.current_sp500_tickers = len(current_members)
    summary.removed_sp500_tickers = len(removed_members)
    summary.alpaca_assets_matched = matched_count
    summary.xnys_days = (conf.calendar_end_date - conf.start_date).days + 1
    summary.xnys_open_sessions = open_sessions
    summary.min_event_time = series_df["event_time"].min()
    summary.max_event_time = series_df["event_time"].max()
    summary.raw_bytes = raw_bytes
    summary.clean_bytes = clean_bytes
    summary.series_path = series_path
    summary.intervals_path = intervals_path
    return summary


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Task D12: S&P 500 membership, sectors, Alpaca assets & XNYS calendar")
    p.add_argument("--start-date", default=DEFAULT_START_DATE.isoformat(), help="History start date YYYY-MM-DD")
    p.add_argument("--calendar-end-date", default=DEFAULT_CALENDAR_END_DATE.isoformat(), help="XNYS end date YYYY-MM-DD")
    p.add_argument("--rps", type=float, default=DEFAULT_RPS, help="HTTP requests per second limit")
    p.add_argument("--force", action="store_true", help="Re-download raw sources instead of resuming from disk")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    cfg = D12Config(
        start_date=date.fromisoformat(args.start_date),
        calendar_end_date=date.fromisoformat(args.calendar_end_date),
        rps=args.rps,
    )
    summary = download_all(cfg, force=args.force)
    print(
        json.dumps(
            {
                "series_rows": summary.series_rows,
                "intervals_rows": summary.intervals_rows,
                "unique_sp500_tickers": summary.unique_sp500_tickers,
                "current_sp500_tickers": summary.current_sp500_tickers,
                "removed_sp500_tickers": summary.removed_sp500_tickers,
                "alpaca_assets_matched": summary.alpaca_assets_matched,
                "xnys_days": summary.xnys_days,
                "xnys_open_sessions": summary.xnys_open_sessions,
                "min_event_time": summary.min_event_time.isoformat() if summary.min_event_time else None,
                "max_event_time": summary.max_event_time.isoformat() if summary.max_event_time else None,
                "raw_bytes": summary.raw_bytes,
                "clean_bytes": summary.clean_bytes,
                "skipped_resumed": summary.skipped_resumed,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
