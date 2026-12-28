"""Wave 1 Task D9: Foreign central bank policy rates and first-published GDP downloader.

Covers all 10 economies in ``configs/assets.yaml`` (``CN, JP, EU, UK, DE, IN, KR, CA, US, TW``):
- Policy rates (``field="policy_rate"``):
  - BIS ``WS_CBPOL`` (via ``stats.bis.org`` SDMX REST API with automatic fallback to official
    ``data.bis.org/static/bulk/WS_CBPOL_csv_flat.zip`` when ``stats.bis.org`` returns 5xx) for
    ``US, EU (XM), DE (XM/ECB), UK (GB), JP, CN, IN, KR, CA``.
  - ALFRED ``IRSTCB01JPM156N`` (``2016-01``..``2016-08``) filling Japan's pre-Sept 2016 gap before
    BIS ``WS_CBPOL`` begins on ``2016-09-21``.
  - Central Bank of the Republic of China (Taiwan) JSON API (``EG28D01en`` exact decision dates
    + ``EG2AM01en`` monthly confirmations) for ``TW``.
- First-published quarterly real GDP QoQ growth (``field="gdp_first_pub"``, 8/10 true-vintage economies):
  - ALFRED ``output_type=4`` initial-release vintages for ``US, IN, JP, UK, DE, KR, CA``
    (``NAEXKP01{US,IN,JP,GB,DE,KR,CA}Q657S``) and ``EU`` ``2016-Q1..2023-Q1`` (``NAEXKP01EZQ657S``).
  - OECD ``DSD_STES_REVISIONS@DF_STES_REVISIONS`` (``EA19``/``EA20``, earliest ``EDITION`` QoQ from ``B1GQ_Q``)
    for ``EU`` ``2016-Q1..2017-Q3`` and ``2023-Q2..2026-Q3``.
- Point-in-time leak guard (C5 F1 remediation):
  - Latest-vintage revised ``field="gdp_qoq"`` (OECD ``DF_QNA_EXPENDITURE_GROWTH_OECD`` and Taiwan DGBAS
    ``saqr``) is **never** emitted into clean ``data/clean/d9_foreign_macro/series.parquet`` or
    ``sample_week_series.parquet`` because it carries post-release benchmark revisions stamped with synthetic
    ``quarter_end + 60d`` ``known_time``s. Raw files remain preserved untouched under ``data/raw/d9_foreign_macro/``.
    ``CN`` and ``TW`` lack public first-published quarterly GDP vintage archives (documented in ``reports/D9.md``).
"""

from __future__ import annotations

import argparse
import calendar
import io
import json
import logging
import math
import re
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from contracts.schemas import SERIES_COLUMNS, read_parquet, write_parquet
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
# Suppress httpx INFO request logging so query params (e.g., FRED_API_KEY) are never logged.
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

ECONOMIES: tuple[str, ...] = ("CN", "JP", "EU", "UK", "DE", "IN", "KR", "CA", "US", "TW")

DEFAULT_OBS_START = "2016-01-01"
DEFAULT_REALTIME_START = "2016-01-01"
DEFAULT_REALTIME_END = "9999-12-31"
DEFAULT_QUARTER_START = "2016-Q1"
DEFAULT_RAW_DIR = DATA_RAW_DIR / "d9_foreign_macro"
DEFAULT_CLEAN_PATH = DATA_CLEAN_DIR / "d9_foreign_macro" / "series.parquet"

ET_TZ = ZoneInfo("America/New_York")
FRED_BASE_URL = "https://api.stlouisfed.org/fred"

BIS_SDMX_URL = (
    "https://stats.bis.org/api/v1/data/WS_CBPOL/D.US+XM+GB+JP+CN+IN+KR+CA"
    "?startPeriod=2016-01-01&format=csv"
)
BIS_BULK_ZIP_URL = "https://data.bis.org/static/bulk/WS_CBPOL_csv_flat.zip"

OECD_QNA_URL = (
    "https://sdmx.oecd.org/public/rest/data/"
    "OECD.SDD.NAD,DSD_NAMAIN1@DF_QNA_EXPENDITURE_GROWTH_OECD/"
    "Q..CHN+EA+GBR+DEU+IND+JPN+KOR+CAN+USA...B1GQ......G1."
)
OECD_STES_REV_EA_URL = (
    "https://sdmx.oecd.org/public/rest/data/"
    "OECD.SDD.STES,DSD_STES_REVISIONS@DF_STES_REVISIONS/"
    "EA19+EA20.Q.B1GQ_Q..."
)

CBC_TW_DAILY_URL = "https://cpx.cbc.gov.tw/API/DataAPI/Get?FileName=EG28D01en"
CBC_TW_MONTHLY_URL = "https://cpx.cbc.gov.tw/API/DataAPI/Get?FileName=EG2AM01en"
DGBAS_TW_SAAR_XLSX_URL = (
    "https://ws.dgbas.gov.tw/001/Upload/464/relfile/10320/2739/webdata2008saar(060).xlsx"
)

BIS_AREA_TO_ASSETS: dict[str, tuple[str, ...]] = {
    "US": ("US",),
    "XM": ("EU", "DE"),
    "GB": ("UK",),
    "JP": ("JP",),
    "CN": ("CN",),
    "IN": ("IN",),
    "KR": ("KR",),
    "CA": ("CA",),
}

OECD_AREA_TO_ASSET: dict[str, str] = {
    "CHN": "CN",
    "JPN": "JP",
    "EA": "EU",
    "GBR": "UK",
    "DEU": "DE",
    "IND": "IN",
    "KOR": "KR",
    "CAN": "CA",
    "USA": "US",
}


@dataclass(frozen=True)
class AlfredGdpSpec:
    """ALFRED first-published quarterly GDP growth series specification."""

    asset_id: str
    series_id: str
    release_time_et: str = "18:00"
    end_date: str | None = None


ALFRED_GDP_SPECS: tuple[AlfredGdpSpec, ...] = (
    AlfredGdpSpec("US", "NAEXKP01USQ657S"),
    AlfredGdpSpec("IN", "NAEXKP01INQ657S"),
    AlfredGdpSpec("JP", "NAEXKP01JPQ657S"),
    AlfredGdpSpec("UK", "NAEXKP01GBQ657S"),
    AlfredGdpSpec("DE", "NAEXKP01DEQ657S"),
    AlfredGdpSpec("KR", "NAEXKP01KRQ657S"),
    AlfredGdpSpec("CA", "NAEXKP01CAQ657S"),
    # NAEXKP01EZQ657S has live initial releases starting 2017-Q4 (earlier quarters backfilled 2018-01-02).
    AlfredGdpSpec("EU", "NAEXKP01EZQ657S", end_date="2023-01-01"),
)


def _finite_float(raw: object) -> float | None:
    if raw is None:
        return None
    s = str(raw).strip()
    if s in ("", ".", "-", "－", "NaN", "nan", "null", "None"):
        return None
    try:
        val = float(s)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def _utc_midnight(d: date) -> pd.Timestamp:
    return pd.Timestamp(datetime.combine(d, time(0, 0), tzinfo=UTC))


def _utc_et(d: date, hhmm: str) -> pd.Timestamp:
    parts = [int(p) for p in hhmm.split(":")]
    local_dt = datetime.combine(d, time(*parts), tzinfo=ET_TZ)
    return pd.Timestamp(local_dt.astimezone(UTC))


def _quarter_start_end(q_str: str) -> tuple[date, date]:
    """Parse '2026-Q3' or '2026Q3' (ignoring trailing '(p)'/'(r)') into (start_date, end_date)."""
    m = re.match(r"^\s*(\d{4})-?Q([1-4])\s*(?:\([rp]\))?\s*$", str(q_str), re.IGNORECASE)
    if not m:
        raise ValueError(f"Unrecognized quarter label: {q_str!r}")
    year = int(m.group(1))
    quarter = int(m.group(2))
    start_month = (quarter - 1) * 3 + 1
    end_month = quarter * 3
    end_day = calendar.monthrange(year, end_month)[1]
    return date(year, start_month, 1), date(year, end_month, end_day)


def _month_end(year: int, month: int) -> date:
    return date(year, month, calendar.monthrange(year, month)[1])


def _normalize_area_code(raw: object) -> str:
    s = str(raw or "").strip()
    if ":" in s:
        s = s.split(":", 1)[0].strip()
    return s


def _normalize_freq_code(raw: object) -> str:
    s = str(raw or "").strip()
    if ":" in s:
        s = s.split(":", 1)[0].strip()
    return s


def _empty_series_df() -> pd.DataFrame:
    df = pd.DataFrame(columns=list(SERIES_COLUMNS))
    df["event_time"] = pd.to_datetime(df["event_time"], utc=True).astype("datetime64[ns, UTC]")
    df["known_time"] = pd.to_datetime(df["known_time"], utc=True).astype("datetime64[ns, UTC]")
    df["value"] = df["value"].astype("float64")
    return df


def _finalize_series(rows: list[dict[str, Any]], *, dedup_keep: str = "first") -> pd.DataFrame:
    if not rows:
        return _empty_series_df()
    df = pd.DataFrame(rows, columns=list(SERIES_COLUMNS))
    df["event_time"] = pd.to_datetime(df["event_time"], utc=True).astype("datetime64[ns, UTC]")
    df["known_time"] = pd.to_datetime(df["known_time"], utc=True).astype("datetime64[ns, UTC]")
    df["value"] = pd.to_numeric(df["value"], errors="coerce").astype("float64")
    df = df.dropna(subset=["value"]).copy()
    # Enforce causal invariant known_time >= event_time
    bad = df["known_time"] < df["event_time"]
    if bad.any():
        log.warning("Clamping %d rows where known_time < event_time.", int(bad.sum()))
        df.loc[bad, "known_time"] = df.loc[bad, "event_time"]
    df = (
        df.sort_values(["asset_id", "field", "event_time", "known_time", "source"])
        .drop_duplicates(subset=["asset_id", "field", "event_time"], keep=dedup_keep)
        .reset_index(drop=True)
    )
    validate_series(df, allow_nan_values=False)
    return df


def parse_bis_cbpol_csv(
    csv_source: str | bytes | io.IOBase,
    *,
    start_date: str = DEFAULT_OBS_START,
    end_date: str | None = None,
) -> pd.DataFrame:
    """Parse BIS WS_CBPOL flat bulk CSV or SDMX CSV response into SERIES_SCHEMA policy_rate rows."""
    if isinstance(csv_source, bytes):
        buf: Any = io.BytesIO(csv_source)
    elif isinstance(csv_source, str):
        buf = io.StringIO(csv_source)
    else:
        buf = csv_source

    header_df = pd.read_csv(buf, nrows=0)
    cols = list(header_df.columns)
    col_map: dict[str, str] = {}
    for target in ("FREQ", "REF_AREA", "TIME_PERIOD", "OBS_VALUE"):
        match = next((c for c in cols if c == target or c.startswith(f"{target}:")), None)
        if match is None:
            raise ValueError(f"BIS CSV missing column '{target}' (found {cols[:10]})")
        col_map[target] = match

    if isinstance(csv_source, bytes):
        buf = io.BytesIO(csv_source)
    elif isinstance(csv_source, str):
        buf = io.StringIO(csv_source)
    else:
        csv_source.seek(0)
        buf = csv_source

    raw_df = pd.read_csv(buf, usecols=list(col_map.values()), low_memory=False)
    raw_df = raw_df.rename(columns={v: k for k, v in col_map.items()})
    raw_df["FREQ"] = raw_df["FREQ"].map(_normalize_freq_code)
    raw_df["REF_AREA"] = raw_df["REF_AREA"].map(_normalize_area_code)
    raw_df = raw_df.loc[
        (raw_df["FREQ"] == "D") & (raw_df["REF_AREA"].isin(BIS_AREA_TO_ASSETS))
    ].copy()
    if raw_df.empty:
        return _empty_series_df()

    raw_df["TIME_PERIOD"] = raw_df["TIME_PERIOD"].astype(str).str.strip()
    raw_df = raw_df.loc[raw_df["TIME_PERIOD"] >= start_date]
    if end_date is not None:
        raw_df = raw_df.loc[raw_df["TIME_PERIOD"] <= end_date]

    rows: list[dict[str, Any]] = []
    for rec in raw_df.itertuples(index=False):
        val = _finite_float(rec.OBS_VALUE)
        if val is None:
            continue
        obs_d = date.fromisoformat(str(rec.TIME_PERIOD))
        ev_ts = _utc_midnight(obs_d)
        # Conservative next-day 06:00 UTC ensures publication after local close in all timezones.
        kn_ts = _utc_midnight(obs_d + timedelta(days=1)) + pd.Timedelta(hours=6)
        area = str(rec.REF_AREA)
        src = f"bis:WS_CBPOL:{area}"
        for asset_id in BIS_AREA_TO_ASSETS[area]:
            rows.append(
                {
                    "asset_id": asset_id,
                    "event_time": ev_ts,
                    "known_time": kn_ts,
                    "field": "policy_rate",
                    "value": val,
                    "source": src,
                }
            )
    return _finalize_series(rows)


def parse_bis_zip_bytes(
    zip_bytes: bytes,
    *,
    start_date: str = DEFAULT_OBS_START,
    end_date: str | None = None,
) -> pd.DataFrame:
    """Extract and parse WS_CBPOL CSV from the official BIS bulk ZIP archive."""
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        csv_members = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not csv_members:
            raise ValueError("BIS bulk ZIP contains no CSV file.")
        with zf.open(csv_members[0]) as fh:
            return parse_bis_cbpol_csv(fh, start_date=start_date, end_date=end_date)


def parse_alfred_observations(
    observations: Iterable[Mapping[str, Any]],
    *,
    asset_id: str,
    field: str,
    series_id: str,
    release_time_et: str = "18:00",
    start_date: str = DEFAULT_OBS_START,
    end_date: str | None = None,
) -> pd.DataFrame:
    """Parse ALFRED JSON observations (earliest realtime_start wins per date)."""
    rows: list[dict[str, Any]] = []
    source_name = f"alfred:{series_id}"
    for obs in observations:
        val = _finite_float(obs.get("value"))
        if val is None:
            continue
        obs_str = str(obs["date"]).strip()
        if obs_str < start_date:
            continue
        if end_date is not None and obs_str > end_date:
            continue
        obs_d = date.fromisoformat(obs_str)
        rt_d = date.fromisoformat(str(obs["realtime_start"]).strip())
        ev_ts = _utc_midnight(obs_d)
        kn_ts = _utc_et(rt_d, release_time_et)
        if kn_ts < ev_ts:
            kn_ts = ev_ts
        rows.append(
            {
                "asset_id": asset_id,
                "event_time": ev_ts,
                "known_time": kn_ts,
                "field": field,
                "value": val,
                "source": source_name,
            }
        )
    return _finalize_series(rows, dedup_keep="first")


def parse_cbc_tw_policy_rates(
    daily_payload: Mapping[str, Any],
    monthly_payload: Mapping[str, Any] | None = None,
    *,
    start_date: str = DEFAULT_OBS_START,
    end_date: str | None = None,
) -> pd.DataFrame:
    """Parse Taiwan CBC EG28D01en (decision change dates) + EG2AM01en (monthly)."""
    rows: list[dict[str, Any]] = []
    start_d = date.fromisoformat(start_date)
    end_d = date.fromisoformat(end_date) if end_date else None

    daily_sets = daily_payload.get("data", {}).get("dataSets", [])
    prior_val: float | None = None
    prior_date: date | None = None
    for item in daily_sets:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        raw_d = str(item[0]).strip()
        if not re.match(r"^\d{8}$", raw_d):
            continue
        d = date(int(raw_d[:4]), int(raw_d[4:6]), int(raw_d[6:8]))
        val = _finite_float(item[1])
        if val is None:
            continue
        if d < start_d:
            if prior_date is None or d >= prior_date:
                prior_date = d
                prior_val = val
            continue
        if end_d is not None and d > end_d:
            continue
        ev_ts = _utc_midnight(d)
        kn_ts = _utc_midnight(d + timedelta(days=1)) + pd.Timedelta(hours=6)
        rows.append(
            {
                "asset_id": "TW",
                "event_time": ev_ts,
                "known_time": kn_ts,
                "field": "policy_rate",
                "value": val,
                "source": "cbc_tw:EG28D01en",
            }
        )

    # Carry forward active rate at start_date if latest change happened before start_date.
    if prior_val is not None and prior_date is not None:
        ev_ts = _utc_midnight(start_d)
        kn_ts = ev_ts + pd.Timedelta(hours=6)
        rows.append(
            {
                "asset_id": "TW",
                "event_time": ev_ts,
                "known_time": kn_ts,
                "field": "policy_rate",
                "value": prior_val,
                "source": "cbc_tw:EG28D01en",
            }
        )

    # Monthly confirmations from EG2AM01en fill ongoing months after last rate change.
    if monthly_payload is not None:
        monthly_sets = monthly_payload.get("data", {}).get("dataSets", [])
        for item in monthly_sets:
            if not isinstance(item, (list, tuple)) or len(item) < 2:
                continue
            m_str = str(item[0]).strip()
            m = re.match(r"^(\d{4})M(\d{2})$", m_str)
            if not m:
                continue
            yr, mo = int(m.group(1)), int(m.group(2))
            d = date(yr, mo, 1)
            if d < start_d or (end_d is not None and d > end_d):
                continue
            val = _finite_float(item[1])
            if val is None:
                continue
            ev_ts = _utc_midnight(d)
            kn_ts = _utc_midnight(_month_end(yr, mo) + timedelta(days=1)) + pd.Timedelta(hours=6)
            rows.append(
                {
                    "asset_id": "TW",
                    "event_time": ev_ts,
                    "known_time": kn_ts,
                    "field": "policy_rate",
                    "value": val,
                    "source": "cbc_tw:EG2AM01en",
                }
            )

    if not rows:
        return _empty_series_df()
    # Prefer exact EG28D01en precision if both land on the same date (e.g. 2016-01-01).
    df = pd.DataFrame(rows, columns=list(SERIES_COLUMNS))
    df["_prio"] = df["source"].map({"cbc_tw:EG28D01en": 0, "cbc_tw:EG2AM01en": 1}).fillna(2)
    df = df.sort_values(["event_time", "_prio", "known_time"]).drop_duplicates(
        subset=["asset_id", "field", "event_time"], keep="first"
    )
    df = df.drop(columns=["_prio"]).reset_index(drop=True)
    return _finalize_series(df.to_dict("records"))


def parse_oecd_stes_revisions_ea_qoq(
    csv_text: str,
    *,
    ref_area: str = "EA20",
    min_quarter: str = "2023-Q2",
    max_quarter: str | None = None,
) -> pd.DataFrame:
    """Compute first-published EA19/EA20 QoQ real GDP growth from OECD DF_STES_REVISIONS.

    Within the earliest ``EDITION`` (``YYYYMM``) where quarter ``t`` first appears,
    computes ``100 * (B1GQ_Q[t] / B1GQ_Q[t-1] - 1)`` using only that edition's
    consistent vintage level series. ``known_time`` is set conservatively to the
    first day of the month following ``EDITION`` (``00:00:00Z``).
    """
    if not csv_text.strip():
        return _empty_series_df()
    df = pd.read_csv(io.StringIO(csv_text), low_memory=False)
    required = {"REF_AREA", "MEASURE", "EDITION", "TIME_PERIOD", "OBS_VALUE"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"OECD STES_REVISIONS CSV missing columns: {sorted(missing)}")

    df = df.loc[(df["REF_AREA"] == ref_area) & (df["MEASURE"] == "B1GQ_Q")].copy()
    df["OBS_VALUE"] = pd.to_numeric(df["OBS_VALUE"], errors="coerce")
    df["EDITION"] = df["EDITION"].astype(str).str.strip()
    df["TIME_PERIOD"] = df["TIME_PERIOD"].astype(str).str.strip()
    df = df.dropna(subset=["OBS_VALUE"])
    if df.empty:
        return _empty_series_df()

    ed_piv = df.pivot_table(
        index="EDITION", columns="TIME_PERIOD", values="OBS_VALUE", aggfunc="first"
    ).sort_index()

    rows: list[dict[str, Any]] = []
    for tp in sorted(ed_piv.columns):
        if tp < min_quarter:
            continue
        if max_quarter is not None and tp > max_quarter:
            continue
        m = re.match(r"^(\d{4})-Q([1-4])$", tp)
        if not m:
            continue
        yr, q = int(m.group(1)), int(m.group(2))
        py, pq = (yr - 1, 4) if q == 1 else (yr, q - 1)
        prev_tp = f"{py}-Q{pq}"
        if prev_tp not in ed_piv.columns:
            continue

        # Earliest edition containing non-null values for both t and t-1.
        valid_eds = ed_piv.index[ed_piv[tp].notna() & ed_piv[prev_tp].notna()]
        if len(valid_eds) == 0:
            continue
        first_ed = str(valid_eds[0])
        v_t = float(ed_piv.loc[first_ed, tp])
        v_prev = float(ed_piv.loc[first_ed, prev_tp])
        if v_prev <= 0 or not (math.isfinite(v_t) and math.isfinite(v_prev)):
            continue
        qoq = (v_t / v_prev - 1.0) * 100.0

        ed_m = re.match(r"^(\d{4})(\d{2})$", first_ed)
        if not ed_m:
            continue
        ed_yr, ed_mo = int(ed_m.group(1)), int(ed_m.group(2))
        known_d = _month_end(ed_yr, ed_mo) + timedelta(days=1)
        q_start, _ = _quarter_start_end(tp)

        rows.append(
            {
                "asset_id": "EU",
                "event_time": _utc_midnight(q_start),
                "known_time": _utc_midnight(known_d),
                "field": "gdp_first_pub",
                "value": qoq,
                "source": f"oecd:DF_STES_REVISIONS:{ref_area}",
            }
        )
    return _finalize_series(rows)


def parse_oecd_stes_revisions_ea20_qoq(
    csv_text: str,
    *,
    min_quarter: str = "2023-Q2",
    max_quarter: str | None = None,
) -> pd.DataFrame:
    """Backward-compatible wrapper for EA20 OECD DF_STES_REVISIONS parsing."""
    return parse_oecd_stes_revisions_ea_qoq(
        csv_text, ref_area="EA20", min_quarter=min_quarter, max_quarter=max_quarter
    )


def parse_oecd_qna_growth_csv(
    csv_text: str,
    *,
    start_quarter: str = DEFAULT_QUARTER_START,
    pub_lag_days: int = 60,
) -> pd.DataFrame:
    """Parse OECD DF_QNA_EXPENDITURE_GROWTH_OECD CSV (latest-vintage QoQ real GDP growth)."""
    if not csv_text.strip():
        return _empty_series_df()
    df = pd.read_csv(io.StringIO(csv_text), low_memory=False)
    required = {"REF_AREA", "TIME_PERIOD", "OBS_VALUE"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"OECD QNA CSV missing columns: {sorted(missing)}")

    df = df.loc[df["REF_AREA"].isin(OECD_AREA_TO_ASSET)].copy()
    df["TIME_PERIOD"] = df["TIME_PERIOD"].astype(str).str.strip()
    df = df.loc[df["TIME_PERIOD"] >= start_quarter]

    rows: list[dict[str, Any]] = []
    for rec in df.itertuples(index=False):
        val = _finite_float(rec.OBS_VALUE)
        if val is None:
            continue
        q_start, q_end = _quarter_start_end(str(rec.TIME_PERIOD))
        asset_id = OECD_AREA_TO_ASSET[str(rec.REF_AREA)]
        rows.append(
            {
                "asset_id": asset_id,
                "event_time": _utc_midnight(q_start),
                "known_time": _utc_midnight(q_end + timedelta(days=pub_lag_days)),
                "field": "gdp_qoq",
                "value": val,
                "source": "oecd:DF_QNA_EXPENDITURE_GROWTH_OECD",
            }
        )
    return _finalize_series(rows)


def _read_xlsx_sheet_rows(xlsx_bytes: bytes, sheet_index: int) -> list[list[str]]:
    """Lightweight stdlib XLSX sheet reader requiring no openpyxl dependency."""
    ns = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(io.BytesIO(xlsx_bytes)) as zf:
        strings: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            strings = [
                "".join(t.text or "" for t in si.findall(".//x:t", ns))
                for si in ss_root.findall("x:si", ns)
            ]
        sheet_files = sorted(
            [
                n
                for n in zf.namelist()
                if re.match(r"^xl/worksheets/sheet\d+\.xml$", n)
            ],
            key=lambda p: int(re.search(r"(\d+)\.xml$", p).group(1)),  # type: ignore[union-attr]
        )
        if sheet_index >= len(sheet_files):
            raise IndexError(
                f"Sheet index {sheet_index} out of range (found {len(sheet_files)} sheets)."
            )
        sh_root = ET.fromstring(zf.read(sheet_files[sheet_index]))
        parsed_rows: list[list[str]] = []
        for row in sh_root.findall(".//x:sheetData/x:row", ns):
            vals: list[str] = []
            for cell in row.findall("x:c", ns):
                v = cell.find("x:v", ns)
                if v is None or v.text is None:
                    continue
                if cell.attrib.get("t") == "s":
                    vals.append(strings[int(v.text)])
                else:
                    vals.append(v.text)
            if vals:
                parsed_rows.append(vals)
        return parsed_rows


def parse_dgbas_tw_saqr_xlsx(
    xlsx_bytes: bytes,
    *,
    start_quarter: str = "2016Q1",
    pub_lag_days: int = 60,
) -> pd.DataFrame:
    """Parse Taiwan DGBAS webdata2008saar(060).xlsx sheet 5 (連鎖實質增率saqr(realGDP)).

    Filters out forecast ``(f)`` rows and retains only realized/preliminary quarters
    (``YYYYQ1``..``YYYYQ4``, optionally marked ``(r)`` or ``(p)``).
    """
    sheet_rows = _read_xlsx_sheet_rows(xlsx_bytes, sheet_index=5)
    rows: list[dict[str, Any]] = []
    for cells in sheet_rows:
        for idx, cell in enumerate(cells):
            s = str(cell).strip()
            # Exclude forecasts marked '(f)' strictly.
            if "(f)" in s.lower():
                break
            m = re.match(r"^(\d{4})Q([1-4])(?:\(([rp])\))?$", s, re.IGNORECASE)
            if not m:
                continue
            q_key = f"{m.group(1)}Q{m.group(2)}"
            if q_key < start_quarter:
                break
            if idx + 1 >= len(cells):
                break
            val = _finite_float(cells[idx + 1])
            if val is None:
                break
            q_start, q_end = _quarter_start_end(q_key)
            rows.append(
                {
                    "asset_id": "TW",
                    "event_time": _utc_midnight(q_start),
                    "known_time": _utc_midnight(q_end + timedelta(days=pub_lag_days)),
                    "field": "gdp_qoq",
                    "value": val,
                    "source": "dgbas_tw:saqr",
                }
            )
            break
    return _finalize_series(rows)


class D9Downloader:
    """Resumable, rate-limited downloader for Wave 1 Task D9."""

    def __init__(
        self,
        *,
        raw_dir: Path | None = None,
        clean_path: Path | None = None,
        fred_api_key: str | None = None,
        rps: float = 1.5,
    ) -> None:
        self.raw_dir = Path(raw_dir) if raw_dir else DEFAULT_RAW_DIR
        self.clean_path = Path(clean_path) if clean_path else DEFAULT_CLEAN_PATH
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.clean_path.parent.mkdir(parents=True, exist_ok=True)
        self.fred_api_key = fred_api_key or get_env_key("FRED_API_KEY")
        self.state = ResumeState(self.raw_dir / "_resume_state.json")
        self.client = RateLimitedClient(
            rps=rps,
            timeout=60.0,
            max_retries=4,
            headers={"User-Agent": "Mozilla/5.0 (compatible; portfolio-manager-v2/1.0)"},
        )

    def close(self) -> None:
        self.client.close()

    def __enter__(self) -> D9Downloader:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def fetch_bis_policy_rates(self, *, force: bool = False) -> tuple[Path, str]:
        """Fetch BIS WS_CBPOL policy rates (try SDMX API first, fall back to official bulk ZIP)."""
        bis_dir = self.raw_dir / "bis"
        bis_dir.mkdir(parents=True, exist_ok=True)
        zip_path = bis_dir / "WS_CBPOL_csv_flat.zip"
        csv_path = bis_dir / "WS_CBPOL_sdmx.csv"

        if not force:
            if self.state.is_done("bis_sdmx") and csv_path.is_file():
                return csv_path, "csv"
            if self.state.is_done("bis_bulk_zip") and zip_path.is_file():
                return zip_path, "zip"

        # Probe BIS SDMX v1 endpoint first per PLAN/task spec.
        resp = self.client.get(BIS_SDMX_URL)
        if resp.status_code == 200 and "OBS_VALUE" in resp.text[:500]:
            csv_path.write_bytes(resp.content)
            self.state.mark_done("bis_sdmx")
            return csv_path, "csv"

        log.warning(
            "BIS SDMX endpoint %s returned HTTP %s; falling back to official bulk ZIP %s",
            BIS_SDMX_URL,
            resp.status_code,
            BIS_BULK_ZIP_URL,
        )
        log_waiting_for_dom(
            "D9",
            f"BIS SDMX REST endpoint `{BIS_SDMX_URL}` returned HTTP {resp.status_code}; "
            f"used official BIS bulk ZIP `{BIS_BULK_ZIP_URL}` instead.",
        )
        bulk_resp = self.client.get(BIS_BULK_ZIP_URL)
        bulk_resp.raise_for_status()
        zip_path.write_bytes(bulk_resp.content)
        self.state.mark_done("bis_bulk_zip")
        return zip_path, "zip"

    def fetch_alfred_series(
        self,
        series_id: str,
        *,
        start_date: str = DEFAULT_OBS_START,
        end_date: str | None = None,
        force: bool = False,
    ) -> Path:
        """Fetch ALFRED initial-release observations (output_type=4) and save raw JSON."""
        alf_dir = self.raw_dir / "alfred"
        alf_dir.mkdir(parents=True, exist_ok=True)
        out_path = alf_dir / f"{series_id}.json"
        item_key = f"alfred:{series_id}"

        if not force and self.state.is_done(item_key) and out_path.is_file():
            return out_path
        if not self.fred_api_key:
            raise RuntimeError("FRED_API_KEY is not set in environment/.env.")

        params: dict[str, Any] = {
            "series_id": series_id,
            "api_key": self.fred_api_key,
            "file_type": "json",
            "observation_start": start_date,
            "realtime_start": DEFAULT_REALTIME_START,
            "realtime_end": DEFAULT_REALTIME_END,
            "output_type": 4,
            "limit": 100000,
        }
        if end_date is not None:
            params["observation_end"] = end_date

        resp = self.client.get(f"{FRED_BASE_URL}/series/observations", params=params)
        resp.raise_for_status()
        out_path.write_bytes(resp.content)
        self.state.mark_done(item_key)
        return out_path

    def fetch_oecd_csv(
        self,
        item_key: str,
        url: str,
        params: dict[str, str],
        filename: str,
        *,
        force: bool = False,
    ) -> Path:
        oecd_dir = self.raw_dir / "oecd"
        oecd_dir.mkdir(parents=True, exist_ok=True)
        out_path = oecd_dir / filename
        if not force and self.state.is_done(item_key) and out_path.is_file():
            return out_path

        resp = self.client.get(
            url,
            params=params,
            headers={"Accept": "application/vnd.sdmx.data+csv;version=1.0.0"},
        )
        resp.raise_for_status()
        out_path.write_bytes(resp.content)
        self.state.mark_done(item_key)
        return out_path

    def fetch_raw_file(
        self,
        item_key: str,
        url: str,
        rel_path: str,
        *,
        force: bool = False,
    ) -> Path:
        out_path = self.raw_dir / rel_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if not force and self.state.is_done(item_key) and out_path.is_file():
            return out_path
        resp = self.client.get(url)
        resp.raise_for_status()
        out_path.write_bytes(resp.content)
        self.state.mark_done(item_key)
        return out_path

    def download_all(
        self,
        *,
        start_date: str = DEFAULT_OBS_START,
        end_date: str | None = None,
        force: bool = False,
    ) -> pd.DataFrame:
        """Download all raw files (resumable) and build validated SERIES_SCHEMA Parquet."""
        # 1. Policy rates: BIS (9 economies incl. DE=XM) + ALFRED JP pre-Sept 2016 + TW CBC
        bis_path, bis_kind = self.fetch_bis_policy_rates(force=force)
        jp_gap_path = self.fetch_alfred_series(
            "IRSTCB01JPM156N", start_date=start_date, end_date="2016-08-31", force=force
        )
        tw_daily_path = self.fetch_raw_file(
            "tw_cbc_daily", CBC_TW_DAILY_URL, "taiwan/cbc_EG28D01en.json", force=force
        )
        tw_monthly_path = self.fetch_raw_file(
            "tw_cbc_monthly", CBC_TW_MONTHLY_URL, "taiwan/cbc_EG2AM01en.json", force=force
        )

        # 2. First-published GDP: ALFRED (8 economies) + OECD STES_REVISIONS EA19/EA20
        alfred_gdp_paths: dict[AlfredGdpSpec, Path] = {}
        for spec in ALFRED_GDP_SPECS:
            spec_start = "2017-10-01" if spec.series_id == "NAEXKP01EZQ657S" else start_date
            alfred_gdp_paths[spec] = self.fetch_alfred_series(
                spec.series_id,
                start_date=spec_start,
                end_date=spec.end_date or end_date,
                force=force,
            )
        oecd_stes_path = self.fetch_oecd_csv(
            "oecd_stes_ea",
            OECD_STES_REV_EA_URL,
            {"startPeriod": "2015-Q4"},
            "DF_STES_REVISIONS_EA_B1GQ_Q.csv",
            force=force,
        )

        # 3. Latest-vintage QoQ GDP: OECD QNA (9 economies incl. CN) + TW DGBAS saqr
        oecd_qna_path = self.fetch_oecd_csv(
            "oecd_qna_growth",
            OECD_QNA_URL,
            {"startPeriod": DEFAULT_QUARTER_START},
            "DF_QNA_EXPENDITURE_GROWTH_OECD.csv",
            force=force,
        )
        tw_dgbas_path = self.fetch_raw_file(
            "tw_dgbas_saar",
            DGBAS_TW_SAAR_XLSX_URL,
            "taiwan/dgbas_webdata2008saar_060.xlsx",
            force=force,
        )

        df = build_d9_dataframe(
            bis_path=bis_path,
            bis_kind=bis_kind,
            jp_gap_path=jp_gap_path,
            tw_daily_path=tw_daily_path,
            tw_monthly_path=tw_monthly_path,
            alfred_gdp_paths=alfred_gdp_paths,
            oecd_stes_path=oecd_stes_path,
            oecd_qna_path=oecd_qna_path,
            tw_dgbas_path=tw_dgbas_path,
            start_date=start_date,
            end_date=end_date,
        )
        write_parquet(df, self.clean_path, "series")
        read_back = read_parquet(self.clean_path, "series")
        validate_series(read_back, allow_nan_values=False)
        log.info(
            "D9 clean series written (%d rows; fields=%s). CN/TW first-published GDP gap documented in reports/D9.md.",
            len(read_back),
            sorted(read_back["field"].unique().tolist()),
        )
        return read_back


def build_d9_dataframe(
    *,
    bis_path: Path,
    bis_kind: str,
    jp_gap_path: Path,
    tw_daily_path: Path,
    tw_monthly_path: Path,
    alfred_gdp_paths: Mapping[AlfredGdpSpec, Path],
    oecd_stes_path: Path,
    oecd_qna_path: Path | None = None,
    tw_dgbas_path: Path | None = None,
    start_date: str = DEFAULT_OBS_START,
    end_date: str | None = None,
) -> pd.DataFrame:
    """Assemble and validate PIT-safe D9 raw artifacts into a single SERIES_SCHEMA DataFrame.

    Emits strictly ``policy_rate`` (all 10 economies) and true first-published ``gdp_first_pub``
    (8 economies: ``US, IN, JP, UK, DE, KR, CA, EU``). Latest-vintage revised ``gdp_qoq`` files
    (``oecd_qna_path``, ``tw_dgbas_path``) are preserved untouched in ``data/raw/`` and intentionally
    excluded from clean output to prevent revision lookahead (C5 F1).
    """
    _ = (oecd_qna_path, tw_dgbas_path)
    frames: list[pd.DataFrame] = []

    if bis_kind == "zip":
        frames.append(parse_bis_zip_bytes(bis_path.read_bytes(), start_date=start_date, end_date=end_date))
    else:
        frames.append(
            parse_bis_cbpol_csv(
                bis_path.read_text(encoding="utf-8"), start_date=start_date, end_date=end_date
            )
        )

    jp_obs = json.loads(jp_gap_path.read_text(encoding="utf-8")).get("observations", [])
    frames.append(
        parse_alfred_observations(
            jp_obs,
            asset_id="JP",
            field="policy_rate",
            series_id="IRSTCB01JPM156N",
            start_date=start_date,
            end_date="2016-08-31",
        )
    )

    tw_daily = json.loads(tw_daily_path.read_text(encoding="utf-8"))
    tw_monthly = json.loads(tw_monthly_path.read_text(encoding="utf-8"))
    frames.append(
        parse_cbc_tw_policy_rates(
            tw_daily, tw_monthly, start_date=start_date, end_date=end_date
        )
    )

    for spec, path in alfred_gdp_paths.items():
        obs = json.loads(path.read_text(encoding="utf-8")).get("observations", [])
        spec_start = "2017-10-01" if spec.series_id == "NAEXKP01EZQ657S" else start_date
        frames.append(
            parse_alfred_observations(
                obs,
                asset_id=spec.asset_id,
                field="gdp_first_pub",
                series_id=spec.series_id,
                release_time_et=spec.release_time_et,
                start_date=spec_start,
                end_date=spec.end_date or end_date,
            )
        )

    stes_csv = oecd_stes_path.read_text(encoding="utf-8")
    frames.append(
        parse_oecd_stes_revisions_ea_qoq(
            stes_csv, ref_area="EA19", min_quarter="2016-Q1", max_quarter="2017-Q3"
        )
    )
    frames.append(
        parse_oecd_stes_revisions_ea_qoq(
            stes_csv, ref_area="EA20", min_quarter="2023-Q2"
        )
    )

    non_empty = [f for f in frames if not f.empty]
    if not non_empty:
        return _empty_series_df()

    combined = pd.concat(non_empty, ignore_index=True)
    combined = (
        combined.sort_values(["asset_id", "field", "event_time", "known_time", "source"])
        .drop_duplicates(subset=["asset_id", "field", "event_time"], keep="first")
        .reset_index(drop=True)
    )
    validate_series(combined, allow_nan_values=False)
    return combined


def run_download(
    *,
    mode: str = "full",
    raw_dir: Path | None = None,
    clean_path: Path | None = None,
    sample_start: str = "2026-12-14",
    sample_end: str = "2026-12-21",
    force: bool = False,
) -> pd.DataFrame:
    """Execute sample-first or full D9 download with disk budget guard."""
    base_raw = Path(raw_dir) if raw_dir else DEFAULT_RAW_DIR
    base_clean = Path(clean_path) if clean_path else DEFAULT_CLEAN_PATH

    if mode == "sample":
        sample_raw = base_raw / "_sample_week"
        sample_clean = base_clean.parent / "sample_week_series.parquet"
        with D9Downloader(raw_dir=sample_raw, clean_path=sample_clean) as dl:
            df = dl.download_all(start_date="2016-01-01", force=force)
            # Slice a 1-week window on known_time/event_time for sample validation & size estimation.
            s_ts = pd.Timestamp(sample_start, tz="UTC")
            e_ts = pd.Timestamp(sample_end, tz="UTC") + pd.Timedelta(days=1)
            mask = (df["event_time"] >= s_ts) & (df["event_time"] < e_ts)
            sample_df = df.loc[mask].reset_index(drop=True)
            if sample_df.empty:
                sample_df = df.tail(50).reset_index(drop=True)
            write_parquet(sample_df, sample_clean, "series")
            validate_series(read_parquet(sample_clean, "series"), allow_nan_values=False)
            raw_bytes = sum(p.stat().st_size for p in sample_raw.rglob("*") if p.is_file())
            est_gb = (raw_bytes / (1024**3)) * 1.2
            ok, free_gb, msg = check_disk_budget(est_gb, data_dir=base_raw.parent)
            log.info(
                "Sample validated (%d rows; full raw %.2f MB; est %.4f GB; free %.2f GB): %s",
                len(sample_df),
                raw_bytes / (1024**2),
                est_gb,
                free_gb,
                msg,
            )
            return sample_df

    if mode == "full":
        # Conservative < 0.05 GB estimate for macro series (bulk ZIP ~4 MB + CSV/JSON ~3 MB).
        ok, free_gb, msg = check_disk_budget(0.05, data_dir=base_raw.parent)
        if not ok:
            log_waiting_for_dom("D9", f"Disk budget blocked full download ({free_gb:.2f} GB free): {msg}")
            raise RuntimeError(msg)
        with D9Downloader(raw_dir=base_raw, clean_path=base_clean) as dl:
            return dl.download_all(start_date=DEFAULT_OBS_START, force=force)

    raise ValueError(f"Unsupported mode: {mode!r} (expected 'sample' or 'full')")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download D9 foreign policy rates & GDP.")
    parser.add_argument("--mode", choices=("sample", "full"), default="full")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    df = run_download(mode=args.mode, force=args.force)
    print(f"D9 {args.mode} complete: {len(df)} rows across {df['asset_id'].nunique()} economies.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
