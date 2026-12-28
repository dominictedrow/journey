"""D11 downloader: SEC EDGAR companyfacts + submissions acceptanceDateTime & Alpha Vantage EARNINGS.

Point-in-time rules:
- SEC EDGAR: ``event_time`` is period ``end`` date (00:00:00 UTC). ``known_time`` is the filing's
  exact UTC ``acceptanceDateTime`` from ``submissions/CIK##########.json`` (including paginated
  historical submission files), falling back conservatively to ``filed + 1 day`` at 00:00 ET
  converted to UTC if ``acceptanceDateTime`` is unavailable. Rows where ``known_time <= event_time``
  (e.g., erroneous forward-dated XBRL tags) are rejected and counted.
- Alpha Vantage ``EARNINGS``: ``event_time`` is ``fiscalDateEnding`` (00:00:00 UTC). ``known_time``
  is derived conservatively from ``reportedDate`` + ``reportTime`` in ``America/New_York``:
  ``bmo`` -> 09:30 ET, ``amc`` -> 20:00 ET, unknown -> ``reportedDate + 1 day`` 00:00 ET, converted
  to UTC.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import yaml

from contracts.schemas import SERIES_SCHEMA, write_parquet
from contracts.validators import validate_series
from src.ingest.common import (
    RateLimitedClient,
    ResumeState,
    check_disk_budget,
    get_env_key,
    log_waiting_for_dom,
)
from src.paths import (
    CONFIGS_DIR,
    DATA_CLEAN_DIR,
    DATA_RAW_DIR,
    PORTFOLIO_MANAGER_ROOT,
    WAITING_FOR_DOM_PATH,
)

log = logging.getLogger(__name__)

UTC = timezone.utc
ET = ZoneInfo("America/New_York")

SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
SEC_SUBMISSIONS_PAGE_URL = "https://data.sec.gov/submissions/{name}"
SEC_COMPANYFACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
AV_BASE_URL = "https://www.alphavantage.co/query"

ALLOWED_FORMS: frozenset[str] = frozenset(
    {"10-Q", "10-Q/A", "10-K", "10-K/A", "20-F", "20-F/A", "40-F", "40-F/A"}
)

# Ordered fallback groups: (output_base_field, kind ["duration"|"instant"], expected_unit, [concepts...])
CONCEPT_GROUPS: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    (
        "eps_diluted",
        "duration",
        "USD/shares",
        ("us-gaap:EarningsPerShareDiluted",),
    ),
    (
        "eps_basic",
        "duration",
        "USD/shares",
        ("us-gaap:EarningsPerShareBasic",),
    ),
    (
        "revenue",
        "duration",
        "USD",
        (
            "us-gaap:Revenues",
            "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax",
            "us-gaap:SalesRevenueNet",
            "us-gaap:RevenuesNetOfInterestExpense",
        ),
    ),
    (
        "gross_profit",
        "duration",
        "USD",
        ("us-gaap:GrossProfit",),
    ),
    (
        "cost_of_revenue",
        "duration",
        "USD",
        (
            "us-gaap:CostOfRevenue",
            "us-gaap:CostOfGoodsAndServicesSold",
            "us-gaap:CostOfGoodsAndServiceExcludingDepreciationDepletionAndAmortization",
        ),
    ),
    (
        "operating_income",
        "duration",
        "USD",
        ("us-gaap:OperatingIncomeLoss",),
    ),
    (
        "net_income",
        "duration",
        "USD",
        (
            "us-gaap:NetIncomeLoss",
            "us-gaap:NetIncomeLossAvailableToCommonStockholdersBasic",
            "us-gaap:ProfitLoss",
        ),
    ),
    (
        "operating_cash_flow",
        "duration",
        "USD",
        ("us-gaap:NetCashProvidedByUsedInOperatingActivities",),
    ),
    (
        "capex",
        "duration",
        "USD",
        (
            "us-gaap:PaymentsToAcquirePropertyPlantAndEquipment",
            "us-gaap:PaymentsToAcquireProductiveAssets",
        ),
    ),
    (
        "depreciation_amortization",
        "duration",
        "USD",
        (
            "us-gaap:DepreciationDepletionAndAmortization",
            "us-gaap:DepreciationAndAmortization",
        ),
    ),
    (
        "income_tax",
        "duration",
        "USD",
        ("us-gaap:IncomeTaxExpenseBenefit",),
    ),
    (
        "shares_diluted",
        "duration",
        "shares",
        ("us-gaap:WeightedAverageNumberOfDilutedSharesOutstanding",),
    ),
    (
        "dividends_per_share",
        "duration",
        "USD/shares",
        ("us-gaap:CommonStockDividendsPerShareDeclared",),
    ),
    (
        "total_assets",
        "instant",
        "USD",
        ("us-gaap:Assets",),
    ),
    (
        "total_liabilities",
        "instant",
        "USD",
        ("us-gaap:Liabilities",),
    ),
    (
        "stockholders_equity",
        "instant",
        "USD",
        ("us-gaap:StockholdersEquity",),
    ),
    (
        "cash_and_equivalents",
        "instant",
        "USD",
        (
            "us-gaap:CashAndCashEquivalentsAtCarryingValue",
            "us-gaap:CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
        ),
    ),
    (
        "long_term_debt",
        "instant",
        "USD",
        (
            "us-gaap:LongTermDebt",
            "us-gaap:LongTermDebtNoncurrent",
            "us-gaap:LongTermDebtAndCapitalLeaseObligations",
        ),
    ),
    (
        "short_term_debt",
        "instant",
        "USD",
        (
            "us-gaap:LongTermDebtCurrent",
            "us-gaap:DebtCurrent",
            "us-gaap:ShortTermBorrowings",
            "us-gaap:LongTermDebtAndCapitalLeaseObligationsCurrent",
        ),
    ),
    (
        "shares_outstanding",
        "instant",
        "shares",
        ("dei:EntityCommonStockSharesOutstanding",),
    ),
)

# 25 major S&P 500 CIKs: all 10 Fat Caps from configs/assets.yaml + 15 cross-sector anchors
DEFAULT_SAMPLE_TICKERS: tuple[str, ...] = (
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
    "JPM",
    "BAC",
    "V",
    "UNH",
    "LLY",
    "JNJ",
    "XOM",
    "CVX",
    "WMT",
    "COST",
    "PG",
    "HD",
    "CAT",
    "NEE",
    "BRK-B",
)

# Holding-company reorganizations: fetch predecessor CIK for period ends strictly before until_date
PREDECESSOR_CIKS: dict[str, tuple[tuple[str, str], ...]] = {
    "XOM": (("0000034088", "2026-04-01"),),
    "BLK": (("0001364742", "2024-07-01"),),
    "BG": (("0001144519", "2023-10-01"),),
    "APA": (("0000006769", "2021-01-01"),),
}

# Well-known S&P 500 ticker renames mapped to their current SEC-listed ticker
TICKER_ALIASES: dict[str, str] = {
    "ABC": "COR",
    "ACE": "CB",
    "ANTM": "ELV",
    "BHGE": "BKR",
    "BK": "BNY",
    "BLL": "BALL",
    "CBG": "CBRE",
    "CDAY": "DAY",
    "COH": "TPR",
    "CTL": "LUMN",
    "DWDP": "DD",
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
    "UA.C": "UA",
    "UTX": "RTX",
    "WLTW": "WTW",
    "WYN": "TNL",
}

# Verified SEC CIKs for S&P 500 incumbents/delisted tickers absent from SEC company_tickers.json
HISTORICAL_CIK_OVERRIDES: dict[str, str] = {
    "AES": "0000874761",
    "BBBY": "0000886158",
    "BCR": "0000009892",
    "BHI": "0000808362",
    "BMS": "0000011199",
    "BRCM": "0001054374",
    "CVC": "0001053112",
    "DFS": "0001393612",
    "DLPH": "0001521332",
    "DNB": "0001115222",
    "DPS": "0001418135",
    "EQR": "0000906107",
    "HAR": "0000800459",
    "HOT": "0000316206",
    "MJN": "0001452575",
    "MXIM": "0000743316",
    "TECH": "0000842023",
    "TFCF": "0001308161",
    "TFCFA": "0001308161",
    "TSO": "0000050104",
    "TYC": "0000833444",
    "VIAB": "0001339947",
    "WRK": "0001732845",
    "YHOO": "0001011006",
}

# XBRL Outlier & Scale Guard thresholds (C3 remediation)
SHARE_COUNT_FIELDS: frozenset[str] = frozenset(
    {"shares_outstanding", "shares_diluted_q", "shares_diluted_fy"}
)
EPS_FIELDS: frozenset[str] = frozenset(
    {"eps_diluted_q", "eps_diluted_fy", "eps_basic_q", "eps_basic_fy"}
)
NON_NEGATIVE_DEBT_FIELDS: frozenset[str] = frozenset({"short_term_debt", "long_term_debt"})
MAX_PLAUSIBLE_SHARES = 1.0e12
SHARE_SCALE_RATIO_THRESHOLD = 500.0
MAX_PLAUSIBLE_ABS_EPS = 500.0

# Full S&P 500 current + historical removed members (~750-800 unique CIKs)
ESTIMATED_FULL_UNIVERSE_CIKS = 780
AVG_RAW_MB_PER_CIK_FALLBACK = 8.0


@dataclass
class D11Config:
    """Configuration for D11 SEC EDGAR + Alpha Vantage downloader."""

    raw_dir: Path = field(default_factory=lambda: DATA_RAW_DIR / "d11_earnings")
    clean_dir: Path = field(default_factory=lambda: DATA_CLEAN_DIR / "d11_earnings")
    sec_rps: float = 8.0
    av_rps: float = 0.08  # <= 5 req/min (12.5s spacing)
    av_daily_limit: int = 25
    min_period_end: str = "2010-01-01"
    sec_fallback_days: int = 1
    refresh: bool = False

    def __post_init__(self) -> None:
        self.raw_dir = Path(self.raw_dir)
        self.clean_dir = Path(self.clean_dir)
        if self.sec_rps > 8.0:
            raise ValueError(f"sec_rps={self.sec_rps} exceeds 8.0 req/s cap")


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(payload)
    tmp.replace(path)


def _normalize_ticker(ticker: str) -> str:
    return ticker.strip().upper()


def _ticker_variants(ticker: str) -> tuple[str, ...]:
    t = _normalize_ticker(ticker)
    if "-" in t:
        return (t, t.replace("-", "."))
    if "." in t:
        return (t, t.replace(".", "-"))
    return (t,)


def load_fat_caps_and_sample() -> list[str]:
    """Load fat_caps from configs/assets.yaml merged with DEFAULT_SAMPLE_TICKERS."""
    assets_path = CONFIGS_DIR / "assets.yaml"
    tickers: list[str] = []
    if assets_path.is_file():
        cfg = yaml.safe_load(assets_path.read_text(encoding="utf-8")) or {}
        tickers.extend(str(t) for t in cfg.get("fat_caps", []))
    for t in DEFAULT_SAMPLE_TICKERS:
        if t not in tickers:
            tickers.append(t)
    return tickers


def load_sp500_full_universe(
    membership_path: Path | None = None,
) -> list[str]:
    """Build the full deduplicated S&P 500 + configured equities ticker universe.

    Reads ``data/clean/d12_sp500_membership/membership_intervals.parquet`` read-only
    and merges with ``configs/assets.yaml`` equities (``fat_caps``, ``dat_stocks``) and
    ``DEFAULT_SAMPLE_TICKERS``.
    """
    mpath = Path(membership_path) if membership_path else (
        DATA_CLEAN_DIR / "d12_sp500_membership" / "membership_intervals.parquet"
    )
    tickers: set[str] = set()
    if mpath.is_file():
        mdf = pd.read_parquet(mpath)
        col = "symbol" if "symbol" in mdf.columns else "asset_id"
        tickers.update(_normalize_ticker(str(s)) for s in mdf[col].dropna().tolist())

    assets_path = CONFIGS_DIR / "assets.yaml"
    if assets_path.is_file():
        cfg = yaml.safe_load(assets_path.read_text(encoding="utf-8")) or {}
        for section in ("fat_caps", "dat_stocks"):
            tickers.update(_normalize_ticker(str(t)) for t in cfg.get(section, []))

    tickers.update(_normalize_ticker(t) for t in DEFAULT_SAMPLE_TICKERS)
    return sorted(t for t in tickers if t)


def load_cik_overrides(path: Path | None = None) -> dict[str, str]:
    """Read-only helper to load delisted/former S&P 500 CIK overrides from v1 if available."""
    target = path or (PORTFOLIO_MANAGER_ROOT / "v1" / "configs" / "cik_overrides.yaml")
    if not target.is_file():
        return {}
    raw = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    out: dict[str, str] = {}
    for entry in raw.get("entries", []):
        t = _normalize_ticker(str(entry.get("ticker", "")))
        cik = str(entry.get("cik", "")).strip()
        if t and cik.isdigit():
            out[t] = cik.zfill(10)
    return out


def validate_sec_user_agent(user_agent: str | None) -> str:
    """Verify SEC_EDGAR_USER_AGENT meets SEC fair-access policy (non-empty and contains '@')."""
    ua = (user_agent or "").strip()
    if "@" not in ua:
        raise RuntimeError(
            "SEC_EDGAR_USER_AGENT must be set in .env and contain a contact email with '@'."
        )
    return ua


def _parse_utc_ts(val: str) -> pd.Timestamp:
    ts = pd.Timestamp(val)
    if ts.tzinfo is None:
        return ts.tz_localize(UTC)
    return ts.tz_convert(UTC)


def _date_to_utc_midnight(d: date) -> pd.Timestamp:
    return pd.Timestamp(datetime.combine(d, time(0), tzinfo=UTC))


def _et_to_utc(d: date, hh: int, mm: int) -> pd.Timestamp:
    return pd.Timestamp(datetime(d.year, d.month, d.day, hh, mm, tzinfo=ET).astimezone(UTC))


def extract_acceptance_map(pages: list[dict[str, Any]]) -> dict[str, pd.Timestamp]:
    """Build accessionNumber -> UTC acceptanceDateTime lookup from SEC submission pages."""
    out: dict[str, pd.Timestamp] = {}
    for page in pages:
        accns = page.get("accessionNumber") or []
        accepts = page.get("acceptanceDateTime") or []
        for accn, ts_str in zip(accns, accepts):
            if accn and ts_str:
                try:
                    out[str(accn)] = _parse_utc_ts(str(ts_str))
                except Exception:
                    continue
    return out


def _concepts_digest() -> str:
    all_tags = sorted(c for _, _, _, tags in CONCEPT_GROUPS for c in tags)
    return hashlib.sha256("|".join(all_tags).encode("utf-8")).hexdigest()[:12]


def _duration_suffix(start_str: str | None, end_str: str) -> str | None:
    if not start_str:
        return None
    try:
        d_start = date.fromisoformat(start_str)
        d_end = date.fromisoformat(end_str)
    except ValueError:
        return None
    days = (d_end - d_start).days
    if 75 <= days <= 105:
        return "_q"
    if 340 <= days <= 385:
        return "_fy"
    return None


def resolve_ciks(
    tickers: list[str],
    client: RateLimitedClient,
    raw_dir: Path,
    *,
    refresh: bool = False,
    overrides_path: Path | None = None,
) -> dict[str, str]:
    """Resolve ticker -> 10-digit CIK using SEC company_tickers.json + optional v1 overrides."""
    tickers_file = raw_dir / "sec" / "company_tickers.json"
    if refresh or not tickers_file.is_file():
        resp = client.get(SEC_TICKERS_URL)
        resp.raise_for_status()
        _atomic_write_bytes(tickers_file, resp.content)

    raw_map = json.loads(tickers_file.read_text(encoding="utf-8"))
    sec_lookup: dict[str, str] = {}
    for item in raw_map.values():
        sym = _normalize_ticker(str(item.get("ticker", "")))
        cik = item.get("cik_str")
        if sym and cik is not None:
            sec_lookup[sym] = str(cik).zfill(10)

    overrides = load_cik_overrides(overrides_path)
    resolved: dict[str, str] = {}
    for ticker in tickers:
        norm = _normalize_ticker(ticker)
        cik10 = None
        candidates = list(_ticker_variants(norm))
        alias = TICKER_ALIASES.get(norm)
        if alias:
            candidates.extend(_ticker_variants(alias))
        for var in candidates:
            if var in sec_lookup:
                cik10 = sec_lookup[var]
                break
        if cik10 is None:
            for var in candidates:
                if var in overrides:
                    cik10 = overrides[var]
                    break
        if cik10 is None:
            for var in candidates:
                if var in HISTORICAL_CIK_OVERRIDES:
                    cik10 = HISTORICAL_CIK_OVERRIDES[var]
                    break
        if cik10 is not None:
            resolved[norm] = cik10
        else:
            log.warning("Could not resolve CIK for ticker %s", norm)
    return resolved


def _filter_share_scale_outliers(
    rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Drop 1,000x unit-scale typos on share counts within a ticker's time series.

    Computes each share field's reference scale from per-``event_time`` medians so
    comparative multi-vintage rows do not skew the median, and drops any row off by
    ``>= SHARE_SCALE_RATIO_THRESHOLD`` (500x) from its own field scale (or from
    ``shares_outstanding`` when a diluted-share field has < 3 distinct periods).
    """
    field_scales: dict[str, float] = {}
    for sf in SHARE_COUNT_FIELDS:
        by_ev: dict[pd.Timestamp, list[float]] = {}
        for r in rows:
            if r["field"] == sf:
                by_ev.setdefault(r["event_time"], []).append(float(r["value"]))
        if len(by_ev) >= 3:
            ev_meds = sorted(
                float(pd.Series(vals).median()) for vals in by_ev.values()
            )
            field_scales[sf] = float(pd.Series(ev_meds).median())

    fallback_scale = field_scales.get("shares_outstanding")
    cleaned: list[dict[str, Any]] = []
    dropped = 0
    for r in rows:
        fld = r["field"]
        if fld in SHARE_COUNT_FIELDS:
            val = float(r["value"])
            ref = field_scales.get(fld) or fallback_scale
            if ref is not None and ref > 0.0:
                if val <= ref / SHARE_SCALE_RATIO_THRESHOLD or val >= ref * SHARE_SCALE_RATIO_THRESHOLD:
                    dropped += 1
                    continue
        cleaned.append(r)
    return cleaned, dropped


def normalize_companyfacts(
    asset_id: str,
    facts_json: dict[str, Any],
    accepted: dict[str, pd.Timestamp],
    *,
    min_period_end: str = "2010-01-01",
    fallback_days: int = 1,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Normalize SEC companyfacts JSON into SERIES_SCHEMA-compatible row dicts with XBRL outlier guards."""
    stats = {
        "accepted_rows": 0,
        "fallback_known_time": 0,
        "dropped_causality": 0,
        "dropped_untimeable": 0,
        "dropped_nonfinite": 0,
        "dropped_outlier_shares": 0,
        "dropped_outlier_share_scale": 0,
        "dropped_outlier_balance_sheet": 0,
        "dropped_outlier_eps": 0,
    }
    min_end_date = date.fromisoformat(min_period_end)
    facts_root = facts_json.get("facts") or {}

    # Priority deduplication per (event_time, known_time, field) so fallback tags never collide
    seen_keys: set[tuple[pd.Timestamp, pd.Timestamp, str]] = set()
    rows: list[dict[str, Any]] = []

    for base_field, kind, expected_unit, concept_list in CONCEPT_GROUPS:
        for priority_idx, concept in enumerate(concept_list):
            taxonomy, tag = concept.split(":", 1)
            units_dict = ((facts_root.get(taxonomy) or {}).get(tag) or {}).get("units") or {}
            items = units_dict.get(expected_unit) or []
            for item in items:
                form = str(item.get("form") or "")
                if form not in ALLOWED_FORMS:
                    continue
                accn = item.get("accn")
                end_str = item.get("end")
                raw_val = item.get("val")
                if not accn or not end_str or raw_val is None:
                    continue
                try:
                    end_date = date.fromisoformat(str(end_str))
                    val = float(raw_val)
                except (ValueError, TypeError):
                    continue
                if not math.isfinite(val):
                    stats["dropped_nonfinite"] += 1
                    continue
                if end_date < min_end_date:
                    continue

                if kind == "duration":
                    suffix = _duration_suffix(item.get("start"), str(end_str))
                    if suffix is None:
                        continue
                    out_field = f"{base_field}{suffix}"
                else:
                    if item.get("start") is not None:
                        continue
                    out_field = base_field

                # XBRL Outlier & Sign Guards (C3 remediation; raw files untouched)
                if out_field in SHARE_COUNT_FIELDS:
                    if val <= 0.0 or val > MAX_PLAUSIBLE_SHARES:
                        stats["dropped_outlier_shares"] += 1
                        continue
                elif out_field in NON_NEGATIVE_DEBT_FIELDS and val < 0.0:
                    stats["dropped_outlier_balance_sheet"] += 1
                    continue
                elif out_field == "total_assets" and val <= 0.0:
                    stats["dropped_outlier_balance_sheet"] += 1
                    continue
                elif out_field in EPS_FIELDS and abs(val) > MAX_PLAUSIBLE_ABS_EPS:
                    stats["dropped_outlier_eps"] += 1
                    continue

                event_ts = _date_to_utc_midnight(end_date)
                known_ts = accepted.get(str(accn))
                used_acceptance = known_ts is not None
                if not used_acceptance:
                    filed_str = item.get("filed")
                    if not filed_str:
                        stats["dropped_untimeable"] += 1
                        continue
                    try:
                        filed_date = date.fromisoformat(str(filed_str))
                    except ValueError:
                        stats["dropped_untimeable"] += 1
                        continue
                    known_ts = _et_to_utc(filed_date + timedelta(days=fallback_days), 0, 0)

                if known_ts <= event_ts:
                    stats["dropped_causality"] += 1
                    continue

                if used_acceptance:
                    stats["accepted_rows"] += 1
                else:
                    stats["fallback_known_time"] += 1

                key = (event_ts, known_ts, out_field)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                rows.append(
                    {
                        "asset_id": asset_id,
                        "event_time": event_ts,
                        "known_time": known_ts,
                        "field": out_field,
                        "value": val,
                        "source": "sec_edgar",
                    }
                )

    rows, dropped_scale = _filter_share_scale_outliers(rows)
    stats["dropped_outlier_share_scale"] = dropped_scale
    return rows, stats


def download_sec_edgar(
    ticker_to_cik: dict[str, str],
    cfg: D11Config,
    *,
    user_agent: str,
    client: RateLimitedClient | None = None,
    predecessor_ciks: dict[str, tuple[tuple[str, str], ...]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fetch SEC EDGAR submissions + companyfacts with ResumeState and normalize to SERIES rows."""
    validate_sec_user_agent(user_agent)
    sec_raw = cfg.raw_dir / "sec"
    sub_dir = sec_raw / "submissions"
    facts_dir = sec_raw / "companyfacts"
    sub_dir.mkdir(parents=True, exist_ok=True)
    facts_dir.mkdir(parents=True, exist_ok=True)

    resume = ResumeState(cfg.raw_dir / "sec_resume_state.json")
    concepts_sha = _concepts_digest()
    latest_map: dict[str, str] = resume.data.setdefault("meta", {}).setdefault("latest_accession", {})
    pred_map = predecessor_ciks if predecessor_ciks is not None else PREDECESSOR_CIKS

    # Group (asset_id, until_date | None) by CIK so dual-class stocks & predecessors share fetches
    cik_targets: dict[str, list[tuple[str, pd.Timestamp | None]]] = {}
    for ticker, cik in ticker_to_cik.items():
        norm = _normalize_ticker(ticker)
        cik_targets.setdefault(str(cik).zfill(10), []).append((norm, None))
        for pred_cik, until_str in pred_map.get(norm, ()):
            until_ts = _date_to_utc_midnight(date.fromisoformat(until_str))
            cik_targets.setdefault(str(pred_cik).zfill(10), []).append((norm, until_ts))

    own_client = client is None
    if own_client:
        client = RateLimitedClient(rps=cfg.sec_rps, headers={"User-Agent": user_agent})

    all_rows: list[dict[str, Any]] = []
    agg_stats: dict[str, Any] = {
        "ciks_requested": len(cik_targets),
        "ciks_downloaded": 0,
        "ciks_resumed_from_disk": 0,
        "ciks_no_companyfacts": [],
        "ciks_failed": [],
        "http_requests": 0,
        "accepted_rows": 0,
        "fallback_known_time": 0,
        "dropped_causality": 0,
        "dropped_untimeable": 0,
        "dropped_nonfinite": 0,
        "dropped_outlier_shares": 0,
        "dropped_outlier_share_scale": 0,
        "dropped_outlier_balance_sheet": 0,
        "dropped_outlier_eps": 0,
    }
    no_facts_set: set[str] = set(resume.data.setdefault("meta", {}).setdefault("no_companyfacts", []))

    try:
        total_ciks = len(cik_targets)
        for idx, (cik10, targets) in enumerate(sorted(cik_targets.items()), start=1):
            sub_path = sub_dir / f"CIK{cik10}.json"
            facts_path = facts_dir / f"CIK{cik10}.json"
            item_key = f"sec:{cik10}:{concepts_sha}"

            try:
                has_cached = resume.is_done(item_key) and sub_path.is_file() and (
                    facts_path.is_file() or cik10 in no_facts_set
                )
                need_download = cfg.refresh or not has_cached
                if need_download:
                    sub_resp = client.get(SEC_SUBMISSIONS_URL.format(cik=cik10))
                    agg_stats["http_requests"] += 1
                    sub_resp.raise_for_status()
                    _atomic_write_bytes(sub_path, sub_resp.content)
                    sub_json = json.loads(sub_path.read_text(encoding="utf-8"))

                    recent = (sub_json.get("filings") or {}).get("recent") or {}
                    accns = recent.get("accessionNumber") or []
                    newest_accn = str(accns[0]) if accns else ""

                    # Extra historical filing pages never change once published
                    for page_meta in (sub_json.get("filings") or {}).get("files") or []:
                        page_name = str(page_meta.get("name") or "")
                        if not page_name:
                            continue
                        page_path = sub_dir / page_name
                        if not page_path.is_file():
                            p_resp = client.get(SEC_SUBMISSIONS_PAGE_URL.format(name=page_name))
                            agg_stats["http_requests"] += 1
                            p_resp.raise_for_status()
                            _atomic_write_bytes(page_path, p_resp.content)

                    if (
                        not facts_path.is_file()
                        or cfg.refresh
                        or latest_map.get(cik10) != newest_accn
                    ):
                        facts_resp = client.get(SEC_COMPANYFACTS_URL.format(cik=cik10))
                        agg_stats["http_requests"] += 1
                        if facts_resp.status_code == 404:
                            log.warning("No companyfacts 404 for CIK %s", cik10)
                            no_facts_set.add(cik10)
                            resume.data["meta"]["no_companyfacts"] = sorted(no_facts_set)
                            agg_stats["ciks_no_companyfacts"].append(cik10)
                            resume.mark_done(item_key)
                            continue
                        facts_resp.raise_for_status()
                        _atomic_write_bytes(facts_path, facts_resp.content)

                    latest_map[cik10] = newest_accn
                    resume.mark_done(item_key)
                    agg_stats["ciks_downloaded"] += 1
                else:
                    sub_json = json.loads(sub_path.read_text(encoding="utf-8"))
                    agg_stats["ciks_resumed_from_disk"] += 1

                if not facts_path.is_file():
                    if cik10 in no_facts_set and cik10 not in agg_stats["ciks_no_companyfacts"]:
                        agg_stats["ciks_no_companyfacts"].append(cik10)
                    continue

                pages = [(sub_json.get("filings") or {}).get("recent") or {}]
                for page_meta in (sub_json.get("filings") or {}).get("files") or []:
                    page_name = str(page_meta.get("name") or "")
                    page_path = sub_dir / page_name
                    if page_path.is_file():
                        pages.append(json.loads(page_path.read_text(encoding="utf-8")))

                accepted = extract_acceptance_map(pages)
                facts_json = json.loads(facts_path.read_text(encoding="utf-8"))
                for asset_id, until_ts in targets:
                    rows, st = normalize_companyfacts(
                        asset_id,
                        facts_json,
                        accepted,
                        min_period_end=cfg.min_period_end,
                        fallback_days=cfg.sec_fallback_days,
                    )
                    if until_ts is not None:
                        rows = [r for r in rows if r["event_time"] < until_ts]
                    all_rows.extend(rows)
                    for k in (
                        "accepted_rows",
                        "fallback_known_time",
                        "dropped_causality",
                        "dropped_untimeable",
                        "dropped_nonfinite",
                        "dropped_outlier_shares",
                        "dropped_outlier_share_scale",
                        "dropped_outlier_balance_sheet",
                        "dropped_outlier_eps",
                    ):
                        agg_stats[k] += st[k]
            except Exception as exc:
                log.warning("SEC EDGAR failed for CIK %s: %s", cik10, exc)
                agg_stats["ciks_failed"].append({"cik": cik10, "error": str(exc)})

            if idx % 50 == 0 or idx == total_ciks:
                log.info(
                    "SEC EDGAR progress: %d/%d CIKs (downloaded=%d, resumed=%d, rows=%d, http=%d)",
                    idx,
                    total_ciks,
                    agg_stats["ciks_downloaded"],
                    agg_stats["ciks_resumed_from_disk"],
                    len(all_rows),
                    agg_stats["http_requests"],
                )
    finally:
        if own_client:
            client.close()

    return all_rows, agg_stats


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.lower() in {"none", "null", "nan", "n/a", "-"}:
        return None
    try:
        num = float(s)
    except ValueError:
        return None
    return num if math.isfinite(num) else None


def _av_known_time(reported_date_str: str, report_time: str | None) -> pd.Timestamp | None:
    try:
        rep_date = date.fromisoformat(reported_date_str.strip())
    except ValueError:
        return None
    rt = (report_time or "").strip().lower()
    if rt in {"bmo", "pre-market", "premarket"}:
        return _et_to_utc(rep_date, 9, 30)
    if rt in {"amc", "post-market", "postmarket"}:
        return _et_to_utc(rep_date, 20, 0)
    return _et_to_utc(rep_date + timedelta(days=1), 0, 0)


def av_earnings_to_rows(asset_id: str, payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Normalize an Alpha Vantage EARNINGS JSON payload into SERIES_SCHEMA row dicts."""
    rows: list[dict[str, Any]] = []
    seen: set[tuple[pd.Timestamp, pd.Timestamp, str]] = set()
    field_map = (
        ("reportedEPS", "eps_actual"),
        ("estimatedEPS", "eps_estimate"),
        ("surprise", "eps_surprise"),
        ("surprisePercentage", "eps_surprise_pct"),
    )
    for q in payload.get("quarterlyEarnings") or []:
        f_end_str = q.get("fiscalDateEnding")
        rep_date_str = q.get("reportedDate")
        if not f_end_str or not rep_date_str:
            continue
        try:
            f_end_date = date.fromisoformat(str(f_end_str).strip())
        except ValueError:
            continue
        event_ts = _date_to_utc_midnight(f_end_date)
        known_ts = _av_known_time(str(rep_date_str), q.get("reportTime"))
        if known_ts is None or known_ts <= event_ts:
            continue
        for json_key, out_field in field_map:
            val = _safe_float(q.get(json_key))
            if val is None:
                continue
            key = (event_ts, known_ts, out_field)
            if key in seen:
                continue
            seen.add(key)
            rows.append(
                {
                    "asset_id": asset_id,
                    "event_time": event_ts,
                    "known_time": known_ts,
                    "field": out_field,
                    "value": val,
                    "source": "alpha_vantage",
                }
            )
    return rows


def download_alpha_vantage_earnings(
    tickers: list[str],
    cfg: D11Config,
    *,
    api_key: str | None = None,
    client: RateLimitedClient | None = None,
    today_utc: date | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Resumable Alpha Vantage EARNINGS downloader enforcing the 25 req/day free quota.

    If ``api_key`` is missing, skips HTTP requests cleanly and still normalizes any existing raw
    Alpha Vantage files already cached under ``data/raw/d11_earnings/alphavantage/``.
    """
    av_dir = cfg.raw_dir / "alphavantage"
    av_dir.mkdir(parents=True, exist_ok=True)
    resume = ResumeState(cfg.raw_dir / "av_resume_state.json")
    day_key = (today_utc or datetime.now(UTC).date()).isoformat()
    daily_counts: dict[str, int] = resume.data.setdefault("meta", {}).setdefault("daily_counts", {})

    stats: dict[str, Any] = {
        "status": "skipped_missing_key" if not api_key else "ok",
        "requests_made_today": int(daily_counts.get(day_key, 0)),
        "daily_limit": cfg.av_daily_limit,
        "downloaded": 0,
        "resumed_from_disk": 0,
        "rate_limit_stopped": False,
        "rows": 0,
    }

    norm_tickers = [_normalize_ticker(t) for t in tickers]
    if api_key:
        own_client = client is None
        if own_client:
            client = RateLimitedClient(rps=cfg.av_rps)
        try:
            for sym in norm_tickers:
                raw_path = av_dir / f"{sym}.json"
                item_key = f"av:{sym}"
                if not cfg.refresh and resume.is_done(item_key) and raw_path.is_file():
                    stats["resumed_from_disk"] += 1
                    continue
                used_today = int(daily_counts.get(day_key, 0))
                if used_today >= cfg.av_daily_limit:
                    stats["rate_limit_stopped"] = True
                    stats["status"] = "daily_quota_reached"
                    break

                resp = client.get(
                    AV_BASE_URL,
                    params={"function": "EARNINGS", "symbol": sym, "apikey": api_key},
                )
                daily_counts[day_key] = used_today + 1
                stats["requests_made_today"] = daily_counts[day_key]
                resume.save()

                if resp.status_code == 429:
                    stats["rate_limit_stopped"] = True
                    stats["status"] = "http_429_rate_limited"
                    break
                resp.raise_for_status()
                payload = resp.json()
                # Alpha Vantage returns HTTP 200 with "Information" or "Note" when quota is hit
                if "Information" in payload or "Note" in payload:
                    stats["rate_limit_stopped"] = True
                    stats["status"] = "api_notice_rate_limited"
                    break
                if "Error Message" in payload and "quarterlyEarnings" not in payload:
                    log.warning("Alpha Vantage error for %s: %s", sym, payload.get("Error Message"))
                    continue

                _atomic_write_bytes(raw_path, resp.content)
                resume.mark_done(item_key)
                stats["downloaded"] += 1
        finally:
            if own_client:
                client.close()

    rows: list[dict[str, Any]] = []
    for raw_file in sorted(av_dir.glob("*.json")):
        sym = raw_file.stem.upper()
        try:
            payload = json.loads(raw_file.read_text(encoding="utf-8"))
        except Exception:
            continue
        rows.extend(av_earnings_to_rows(sym, payload))
    stats["rows"] = len(rows)
    return rows, stats


def estimate_full_universe_gb(
    raw_dir: Path,
    sample_ciks_count: int,
    full_universe_ciks: int = ESTIMATED_FULL_UNIVERSE_CIKS,
) -> dict[str, float]:
    """Estimate full S&P 500 + delisted universe raw + clean Parquet disk usage in GB."""
    total_raw_bytes = sum(p.stat().st_size for p in raw_dir.rglob("*") if p.is_file())
    if sample_ciks_count > 0 and total_raw_bytes > 0:
        avg_mb_per_cik = (total_raw_bytes / (1024**2)) / sample_ciks_count
    else:
        avg_mb_per_cik = AVG_RAW_MB_PER_CIK_FALLBACK
    est_raw_gb = (avg_mb_per_cik * full_universe_ciks) / 1024.0
    # Zstd Parquet is typically ~4-6% of raw companyfacts+submissions JSON size
    est_clean_gb = est_raw_gb * 0.05
    return {
        "sample_raw_mb": round(total_raw_bytes / (1024**2), 3),
        "avg_raw_mb_per_cik": round(avg_mb_per_cik, 3),
        "full_universe_ciks": float(full_universe_ciks),
        "estimated_raw_gb": round(est_raw_gb, 3),
        "estimated_clean_gb": round(est_clean_gb, 3),
        "estimated_total_gb": round(est_raw_gb + est_clean_gb, 3),
    }


def build_series_dataframe(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Create and validate a DataFrame conforming strictly to contracts.schemas.SERIES_SCHEMA."""
    if not rows:
        empty = pd.DataFrame({col: pd.Series(dtype="object") for col in SERIES_SCHEMA.names})
        empty["event_time"] = pd.to_datetime(empty["event_time"], utc=True).astype("datetime64[ns, UTC]")
        empty["known_time"] = pd.to_datetime(empty["known_time"], utc=True).astype("datetime64[ns, UTC]")
        empty["value"] = pd.to_numeric(empty["value"], errors="coerce").astype("float64")
        validate_series(empty)
        return empty
    df = pd.DataFrame(rows)
    df["event_time"] = pd.to_datetime(df["event_time"], utc=True).astype("datetime64[ns, UTC]")
    df["known_time"] = pd.to_datetime(df["known_time"], utc=True).astype("datetime64[ns, UTC]")
    df["value"] = pd.to_numeric(df["value"], errors="coerce").astype("float64")
    df = df.drop_duplicates(
        subset=["asset_id", "event_time", "known_time", "field", "source"], keep="first"
    )
    df = df.sort_values(["asset_id", "known_time", "event_time", "field"]).reset_index(drop=True)
    validate_series(df, allow_nan_values=False)
    return df


def download_all(
    tickers: list[str] | None = None,
    cfg: D11Config | None = None,
    *,
    sec_user_agent: str | None = None,
    av_api_key: str | None = None,
    sec_client: RateLimitedClient | None = None,
    av_client: RateLimitedClient | None = None,
    notify_dom: bool = True,
    enforce_full_disk_budget: bool = False,
) -> dict[str, Any]:
    """Run D11 SEC EDGAR + Alpha Vantage pipeline, validate Parquet, and check disk budget."""
    cfg = cfg or D11Config()
    cfg.raw_dir.mkdir(parents=True, exist_ok=True)
    cfg.clean_dir.mkdir(parents=True, exist_ok=True)

    target_tickers = tickers or load_fat_caps_and_sample()
    ua = validate_sec_user_agent(sec_user_agent or get_env_key("SEC_EDGAR_USER_AGENT"))
    av_key = av_api_key if av_api_key is not None else get_env_key("ALPHA_VANTAGE_API_KEY")

    # Pre-download disk budget check: sample always runs unless critically low (< 2 GB) or
    # enforce_full_disk_budget=True, while full-universe expansion is gated strictly by check_disk_budget.
    sample_est_gb = max(0.05, (len(target_tickers) * AVG_RAW_MB_PER_CIK_FALLBACK) / 1024.0)
    ok_disk, free_gb, disk_msg = check_disk_budget(sample_est_gb, data_dir=cfg.raw_dir)
    if not ok_disk:
        log.warning("Sample disk budget warning (free=%.2f GB): %s", free_gb, disk_msg)
        if free_gb < 2.0 or enforce_full_disk_budget:
            if notify_dom:
                log_waiting_for_dom("D11", f"Disk budget blocked download: {disk_msg}")
            raise RuntimeError(f"Disk budget check failed: {disk_msg}")

    own_sec = sec_client is None
    if own_sec:
        sec_client = RateLimitedClient(rps=cfg.sec_rps, headers={"User-Agent": ua})

    try:
        ticker_to_cik = resolve_ciks(
            target_tickers,
            sec_client,
            cfg.raw_dir,
            refresh=cfg.refresh,
        )
        sec_rows, sec_stats = download_sec_edgar(
            ticker_to_cik,
            cfg,
            user_agent=ua,
            client=sec_client,
        )
    finally:
        if own_sec:
            sec_client.close()

    if av_key is None and notify_dom:
        existing_dom = (
            WAITING_FOR_DOM_PATH.read_text(encoding="utf-8")
            if WAITING_FOR_DOM_PATH.is_file()
            else ""
        )
        if "ALPHA_VANTAGE_API_KEY" not in existing_dom:
            log_waiting_for_dom(
                "D11",
                "ALPHA_VANTAGE_API_KEY not set in .env; SEC EDGAR actuals collected, "
                "Alpha Vantage estimates hook waiting for key.",
            )
    av_rows, av_stats = download_alpha_vantage_earnings(
        target_tickers,
        cfg,
        api_key=av_key,
        client=av_client,
    )

    combined_rows = sec_rows + av_rows
    df = build_series_dataframe(combined_rows)
    out_parquet = cfg.clean_dir / "series.parquet"
    write_parquet(df, out_parquet, "series")

    size_est = estimate_full_universe_gb(
        cfg.raw_dir,
        sample_ciks_count=int(sec_stats.get("ciks_requested", len(set(ticker_to_cik.values())))),
    )
    full_ok, full_free_gb, full_msg = check_disk_budget(
        size_est["estimated_total_gb"],
        data_dir=cfg.raw_dir,
    )
    if not full_ok and notify_dom:
        log_waiting_for_dom("D11", f"Full universe size exceeds disk cap ({full_msg}); sample retained.")

    return {
        "tickers_requested": len(target_tickers),
        "ciks_resolved": len(ticker_to_cik),
        "ticker_to_cik": ticker_to_cik,
        "sec_stats": sec_stats,
        "av_stats": av_stats,
        "total_rows": len(df),
        "sec_rows": len(sec_rows),
        "av_rows": len(av_rows),
        "parquet_path": str(out_parquet),
        "parquet_mb": round(out_parquet.stat().st_size / (1024**2), 3),
        "min_event_time": df["event_time"].min().isoformat() if not df.empty else None,
        "max_event_time": df["event_time"].max().isoformat() if not df.empty else None,
        "min_known_time": df["known_time"].min().isoformat() if not df.empty else None,
        "max_known_time": df["known_time"].max().isoformat() if not df.empty else None,
        "size_estimate": size_est,
        "full_universe_disk_ok": full_ok,
        "disk_free_gb": round(full_free_gb, 2),
        "disk_msg": full_msg,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="D11 SEC EDGAR + Alpha Vantage downloader")
    parser.add_argument(
        "--universe",
        choices=("sample", "sp500"),
        default="sample",
        help="Ticker universe: sample (25 anchors) or sp500 (all ~777 S&P 500 + configured equities)",
    )
    parser.add_argument("--tickers", nargs="*", help="Optional override list of tickers")
    parser.add_argument("--refresh", action="store_true", help="Force re-download ignoring resume state")
    parser.add_argument("--extract-8k", action="store_true", help="Also extract 2016-2026 SEC 8-K articles")
    parser.add_argument("--no-notify-dom", action="store_true", help="Skip appending to reports/waiting-for-dom.md")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = D11Config(refresh=args.refresh)
    target_tickers = args.tickers or (load_sp500_full_universe() if args.universe == "sp500" else None)
    summary = download_all(
        tickers=target_tickers,
        cfg=cfg,
        notify_dom=not args.no_notify_dom,
    )
    if args.extract_8k:
        from src.ingest.d11_earnings.edgar_8k import extract_sec_8k_articles

        _, stats_8k = extract_sec_8k_articles(
            raw_dir=cfg.raw_dir,
            clean_dir=cfg.clean_dir,
            ticker_to_cik=summary["ticker_to_cik"],
            predecessor_ciks=PREDECESSOR_CIKS,
            write_output=True,
        )
        summary["sec_8k_stats"] = stats_8k
    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
