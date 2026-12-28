"""Extract 2016–2026 SEC EDGAR Form 8-K / 8-K/A historical articles from raw submission archives.

Reads untouched raw SEC submissions JSON files under ``data/raw/d11_earnings/sec/submissions/``
with ZERO additional SEC HTTP requests, normalizes to ``contracts.schemas.ARTICLES_SCHEMA``
(``source="sec_edgar_8k"``), and writes ``data/clean/d11_earnings/articles_8k.parquet``.

Point-in-time rules:
- ``published_time``: exact UTC ``acceptanceDateTime`` from SEC EDGAR submission records.
  If a legacy filing lacks ``acceptanceDateTime``, falls back conservatively to
  ``filingDate + 1 day`` at ``00:00 America/New_York`` converted to UTC (never ``filingDate``
  at ``00:00 UTC``).
- ``known_time``: ``published_time + 1 second`` (strictly > ``published_time``).
- Filtered strictly to ``published_time >= 2016-01-01T00:00:00Z`` and ``known_time <= now_utc``.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from contracts.schemas import ARTICLES_COLUMNS, coerce_utc_timestamps, read_parquet, write_parquet
from contracts.validators import validate_articles
from src.paths import DATA_CLEAN_DIR, DATA_RAW_DIR

log = logging.getLogger(__name__)

ET = ZoneInfo("America/New_York")

ARTICLES_SOURCE_SEC_8K = "sec_edgar_8k"
ALLOWED_8K_FORMS: frozenset[str] = frozenset({"8-K", "8-K/A"})
DEFAULT_MIN_PUBLISHED_UTC = pd.Timestamp("2016-01-01T00:00:00Z")

SEC_8K_ITEM_DESCRIPTIONS: dict[str, str] = {
    "1.01": "Entry into a Material Definitive Agreement",
    "1.02": "Termination of a Material Definitive Agreement",
    "1.03": "Bankruptcy or Receivership",
    "1.04": "Mine Safety Reporting",
    "1.05": "Material Cybersecurity Incidents",
    "2.01": "Completion of Acquisition or Disposition of Assets",
    "2.02": "Results of Operations and Financial Condition (Earnings)",
    "2.03": "Creation of a Direct Financial Obligation",
    "2.04": "Triggering Events That Accelerate or Increase a Direct Financial Obligation",
    "2.05": "Costs Associated with Exit or Disposal Activities",
    "2.06": "Material Impairments",
    "3.01": "Notice of Delisting or Failure to Satisfy a Continued Listing Rule or Standard",
    "3.02": "Unregistered Sales of Equity Securities",
    "3.03": "Material Modification to Rights of Security Holders",
    "4.01": "Changes in Registrant's Certifying Accountant",
    "4.02": "Non-Reliance on Previously Issued Financial Statements or a Related Audit Report (Restatement)",
    "5.01": "Changes in Control of Registrant",
    "5.02": "Departure of Directors or Certain Officers; Election of Directors; Appointment of Certain Officers",
    "5.03": "Amendments to Articles of Incorporation or Bylaws; Change in Fiscal Year",
    "5.04": "Temporary Suspension of Trading Under Registrant's Employee Benefit Plans",
    "5.05": "Amendments to the Registrant's Code of Ethics",
    "5.06": "Change in Shell Company Status",
    "5.07": "Submission of Matters to a Vote of Security Holders",
    "5.08": "Shareholder Director Nominations",
    "6.01": "ABS Informational and Computational Material",
    "6.02": "Change of Servicer or Trustee",
    "6.03": "Change in Credit Enhancement or Other External Support",
    "6.04": "Failure to Make a Required Distribution",
    "6.05": "Securities Act Updating Disclosure",
    "7.01": "Regulation FD Disclosure (Guidance / Investor Presentation)",
    "8.01": "Other Material Events",
    "9.01": "Financial Statements and Exhibits",
}


def _parse_utc_ts(val: str) -> pd.Timestamp:
    ts = pd.Timestamp(val)
    if ts.tzinfo is None:
        return ts.tz_localize(UTC)
    return ts.tz_convert(UTC)


def _et_midnight_utc(d: date) -> pd.Timestamp:
    return pd.Timestamp(datetime(d.year, d.month, d.day, 0, 0, tzinfo=ET).astimezone(UTC))


def _normalize_items(raw_items: Any) -> list[str]:
    if not raw_items:
        return []
    if isinstance(raw_items, str):
        parts = [p.strip() for p in raw_items.replace(";", ",").split(",")]
    elif isinstance(raw_items, (list, tuple)):
        parts = [str(p).strip() for p in raw_items]
    else:
        return []
    seen: set[str] = set()
    out: list[str] = []
    for p in parts:
        if p and p not in seen:
            seen.add(p)
            out.append(p)
    return out


def describe_8k_items(items: list[str]) -> tuple[str, list[str]]:
    """Convert raw SEC 8-K item codes into a concise title string and detailed bullet lines."""
    if not items:
        return "Current Report", []
    titles: list[str] = []
    lines: list[str] = []
    for code in items:
        desc = SEC_8K_ITEM_DESCRIPTIONS.get(code, f"Item {code}")
        titles.append(f"Item {code} ({desc})")
        lines.append(f"- Item {code}: {desc}")
    return "; ".join(titles), lines


def _extract_8k_from_submission_pages(
    cik10: str,
    company_name: str,
    symbols_with_cutoffs: list[tuple[str, pd.Timestamp | None]],
    pages: list[dict[str, Any]],
    *,
    min_published_utc: pd.Timestamp = DEFAULT_MIN_PUBLISHED_UTC,
    now_utc: pd.Timestamp | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Parse 8-K and 8-K/A filings from one CIK's submission pages."""
    cutoff_utc = now_utc or pd.Timestamp.now(tz="UTC")
    stats = {
        "filings_scanned": 0,
        "accepted_ts": 0,
        "fallback_ts": 0,
        "dropped_untimeable": 0,
        "dropped_window": 0,
    }
    records: list[dict[str, Any]] = []

    for page in pages:
        forms = page.get("form") or []
        accns = page.get("accessionNumber") or []
        accepts = page.get("acceptanceDateTime") or []
        filing_dates = page.get("filingDate") or []
        report_dates = page.get("reportDate") or []
        items_col = page.get("items") or []
        prim_descs = page.get("primaryDocDescription") or []
        prim_docs = page.get("primaryDocument") or []

        n = min(len(forms), len(accns))
        for i in range(n):
            form = str(forms[i] or "").strip().upper()
            if form not in ALLOWED_8K_FORMS:
                continue
            stats["filings_scanned"] += 1
            accn = str(accns[i] or "").strip()
            if not accn:
                stats["dropped_untimeable"] += 1
                continue

            raw_accept = str(accepts[i] or "").strip() if i < len(accepts) else ""
            raw_filed = str(filing_dates[i] or "").strip() if i < len(filing_dates) else ""
            raw_report = str(report_dates[i] or "").strip() if i < len(report_dates) else ""
            raw_items = items_col[i] if i < len(items_col) else []
            raw_desc = str(prim_descs[i] or "").strip() if i < len(prim_descs) else ""
            raw_doc = str(prim_docs[i] or "").strip() if i < len(prim_docs) else ""

            pub_ts: pd.Timestamp | None = None
            used_accept = False
            if raw_accept:
                try:
                    pub_ts = _parse_utc_ts(raw_accept)
                    used_accept = True
                except Exception:
                    pub_ts = None

            if pub_ts is None:
                if not raw_filed:
                    stats["dropped_untimeable"] += 1
                    continue
                try:
                    filed_d = date.fromisoformat(raw_filed[:10])
                except ValueError:
                    stats["dropped_untimeable"] += 1
                    continue
                # Conservative PIT fallback: filed + 1 day 00:00 America/New_York -> UTC (never 00:00 UTC on filed)
                pub_ts = _et_midnight_utc(filed_d + timedelta(days=1))

            known_ts = pub_ts + pd.Timedelta(seconds=1)
            if pub_ts < min_published_utc or known_ts > cutoff_utc:
                stats["dropped_window"] += 1
                continue

            active_syms = sorted(
                {
                    sym
                    for sym, until_ts in symbols_with_cutoffs
                    if until_ts is None or pub_ts < until_ts
                }
            )
            if not active_syms:
                continue

            if used_accept:
                stats["accepted_ts"] += 1
            else:
                stats["fallback_ts"] += 1

            items = _normalize_items(raw_items)
            item_title_str, item_lines = describe_8k_items(items)
            clean_company = company_name.strip() or f"CIK {cik10}"
            ticker_str = "/".join(active_syms)
            headline_detail = item_title_str if items else (raw_desc or "Current Report")
            headline = f"{ticker_str} ({clean_company}) Form {form}: {headline_detail}"

            body_parts = [
                f"Company: {clean_company} (Tickers: {', '.join(active_syms)}; CIK: {cik10})",
                f"Filing: SEC Form {form} | Accession: {accn}",
                f"Filed Date: {raw_filed or pub_ts.date().isoformat()} | Acceptance UTC: {pub_ts.isoformat()}",
            ]
            if raw_report:
                body_parts.append(f"Report Date: {raw_report}")
            if item_lines:
                body_parts.append("Reported SEC Form 8-K Items:\n" + "\n".join(item_lines))
            else:
                body_parts.append("Reported SEC Form 8-K Items: Current Report")
            if raw_desc:
                body_parts.append(f"Primary Document Description: {raw_desc}")
            if raw_doc:
                body_parts.append(f"Primary Document: {raw_doc}")
            body = "\n".join(body_parts)

            records.append(
                {
                    "article_id": f"sec_8k:{accn}",
                    "published_time": pub_ts,
                    "known_time": known_ts,
                    "symbols": active_syms,
                    "headline": headline,
                    "body": body,
                    "source": ARTICLES_SOURCE_SEC_8K,
                }
            )
    return records, stats


def extract_sec_8k_articles(
    *,
    raw_dir: Path | None = None,
    clean_dir: Path | None = None,
    ticker_to_cik: Mapping[str, str] | None = None,
    predecessor_ciks: Mapping[str, tuple[tuple[str, str], ...]] | None = None,
    min_published_utc: str | pd.Timestamp = DEFAULT_MIN_PUBLISHED_UTC,
    now_utc: datetime | pd.Timestamp | None = None,
    write_output: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Extract 2016–2026 SEC EDGAR 8-K / 8-K/A articles from cached raw submissions JSON files."""
    rdir = Path(raw_dir or (DATA_RAW_DIR / "d11_earnings"))
    cdir = Path(clean_dir or (DATA_CLEAN_DIR / "d11_earnings"))
    sub_dir = rdir / "sec" / "submissions"

    min_ts = _parse_utc_ts(str(min_published_utc)) if not isinstance(min_published_utc, pd.Timestamp) else (
        min_published_utc.tz_convert(UTC) if min_published_utc.tzinfo else min_published_utc.tz_localize(UTC)
    )
    cutoff_ts = (
        pd.Timestamp.now(tz="UTC")
        if now_utc is None
        else (pd.Timestamp(now_utc).tz_convert(UTC) if pd.Timestamp(now_utc).tzinfo else pd.Timestamp(now_utc).tz_localize(UTC))
    )

    # Build CIK -> [(symbol, until_ts | None)] lookup
    cik_to_targets: dict[str, list[tuple[str, pd.Timestamp | None]]] = {}
    if ticker_to_cik:
        for ticker, cik in ticker_to_cik.items():
            sym = str(ticker).strip().upper()
            cik10 = str(cik).zfill(10)
            cik_to_targets.setdefault(cik10, []).append((sym, None))
            if predecessor_ciks:
                for pred_cik, until_str in predecessor_ciks.get(sym, ()):
                    until_ts = pd.Timestamp(f"{until_str}T00:00:00Z")
                    cik_to_targets.setdefault(str(pred_cik).zfill(10), []).append((sym, until_ts))

    agg_stats: dict[str, Any] = {
        "ciks_scanned": 0,
        "filings_scanned": 0,
        "accepted_ts": 0,
        "fallback_ts": 0,
        "dropped_untimeable": 0,
        "dropped_window": 0,
        "articles_count": 0,
    }

    merged_by_id: dict[str, dict[str, Any]] = {}
    if sub_dir.is_dir():
        main_files = sorted(
            p for p in sub_dir.glob("CIK*.json") if "-submissions-" not in p.name
        )
        for sub_path in main_files:
            cik10 = sub_path.stem.replace("CIK", "").zfill(10)
            try:
                sub_json = json.loads(sub_path.read_text(encoding="utf-8"))
            except Exception as exc:
                log.warning("Failed reading %s: %s", sub_path, exc)
                continue

            company_name = str(sub_json.get("name") or "").strip()
            targets = list(cik_to_targets.get(cik10, []))
            if not targets:
                # Fallback to SEC submissions tickers list if ticker_to_cik didn't map this CIK
                raw_tickers = sub_json.get("tickers") or []
                for t in raw_tickers:
                    tsym = str(t or "").strip().upper()
                    if tsym:
                        targets.append((tsym, None))
            if not targets:
                continue

            pages = [(sub_json.get("filings") or {}).get("recent") or {}]
            for page_meta in (sub_json.get("filings") or {}).get("files") or []:
                page_name = str(page_meta.get("name") or "")
                if not page_name:
                    continue
                page_path = sub_dir / page_name
                if page_path.is_file():
                    try:
                        pages.append(json.loads(page_path.read_text(encoding="utf-8")))
                    except Exception:
                        continue

            agg_stats["ciks_scanned"] += 1
            recs, st = _extract_8k_from_submission_pages(
                cik10,
                company_name,
                targets,
                pages,
                min_published_utc=min_ts,
                now_utc=cutoff_ts,
            )
            for k in ("filings_scanned", "accepted_ts", "fallback_ts", "dropped_untimeable", "dropped_window"):
                agg_stats[k] += st[k]

            for rec in recs:
                aid = rec["article_id"]
                existing = merged_by_id.get(aid)
                if existing is None:
                    merged_by_id[aid] = rec
                else:
                    # Merge symbols for shared CIK / multi-class accession into one unique article_id
                    combined_syms = sorted(set(existing["symbols"]) | set(rec["symbols"]))
                    existing["symbols"] = combined_syms
                    if rec["published_time"] < existing["published_time"]:
                        existing["published_time"] = rec["published_time"]
                        existing["known_time"] = rec["known_time"]

    if not merged_by_id:
        df = coerce_utc_timestamps(
            pd.DataFrame(columns=list(ARTICLES_COLUMNS)),
            ("published_time", "known_time"),
        )
    else:
        rows = sorted(
            merged_by_id.values(),
            key=lambda r: (r["known_time"], r["published_time"], r["article_id"]),
        )
        df = coerce_utc_timestamps(
            pd.DataFrame(rows, columns=list(ARTICLES_COLUMNS)),
            ("published_time", "known_time"),
        )

    validate_articles(df)
    agg_stats["articles_count"] = int(len(df))

    if write_output:
        cdir.mkdir(parents=True, exist_ok=True)
        out_path = cdir / "articles_8k.parquet"
        write_parquet(df, out_path, "articles")
        verified = read_parquet(out_path, "articles")
        validate_articles(verified)
        agg_stats["output_path"] = str(out_path)
        agg_stats["output_bytes"] = int(out_path.stat().st_size)
        return verified, agg_stats

    return df, agg_stats
