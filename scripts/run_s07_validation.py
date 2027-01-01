"""S07: validate PortWatch's Bosporus counts against the Turkish Straits authority counts.

    conda run --no-capture-output -n ceo_stim python scripts/heavy.py \
        python scripts/run_s07_validation.py

Harvests the workbook links from the Turkish Straits listing page (never guessed), downloads
each workbook once into ``data/cache/turkish_straits/`` (gitignored; the files are all rights
reserved and are never committed), parses the Istanbul Strait monthly vessel counts, sums
PortWatch ``n_total`` for ``chokepoint3`` over exactly the same days, and writes:

* ``results/runs/s07_validation.csv`` one row per month (gitignored): it carries the
  authority's monthly counts, which are all rights reserved, so it is never committed.
* ``results/s07_validation.json`` the summary, per-file parse log and provenance. It holds
  no raw authority count: disagreements between files are a relative spread only.

**Validation only (D-019).** Nothing here feeds a model.

The quarterly files are year-to-date: "2025 III. Çeyrek" covers January-September 2025 month
by month, so the same month appears in up to four quarterly files plus the annual file. One
value per month is kept, from the file covering the most months of that year (ties: first in
page order, which puts the annual file first), and every disagreement between files is
counted and listed in the JSON, because a revised month is information about the source.

Options:
  --offline           use only cached listing and workbooks; no network at all.
  --skip-unreadable   skip workbooks this environment cannot read (legacy .xls without
                      ``xlrd``) instead of stopping. The output is then labelled partial.
  --dry-run           print the summary; write nothing (no results, no manifest row).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, date, datetime
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import pandas as pd

from chokepoint import fetch
from chokepoint import portwatch as pw
from chokepoint import results as rs
from chokepoint.validation import target_family as tf

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CACHE = fetch.CACHE_DIR / "turkish_straits"
LISTING_URL = (
    "https://denizcilikistatistikleri.uab.gov.tr/istatistikler/"
    "turk-bogazlari-gemi-gecis-istatistikleri/"
)
PORTWATCH_SNAPSHOT = date(2026, 12, 31)
SOURCE = "turkish_straits"
#: Seconds between live requests. ~40 files once, then everything is served from the cache.
REQUEST_PAUSE_SECONDS = 3.0
#: The one listed workbook that is not a monthly series (year-by-year comparison).
NOT_MONTHLY = "karsilastirma-tablosu"


def _client() -> httpx.Client:
    return httpx.Client(
        timeout=fetch.DEFAULT_TIMEOUT,
        headers={"User-Agent": fetch.USER_AGENT},
        follow_redirects=True,
    )


def _get_bytes(client: httpx.Client, url: str) -> bytes:
    last: Exception | None = None
    for attempt in range(4):
        if attempt:
            time.sleep(min(2.0 ** (attempt + 1), 30.0))
        try:
            response = client.get(url)
            if response.status_code in (429, 500, 502, 503, 504):
                last = fetch.FetchError(f"{response.status_code} from {url}")
                continue
            response.raise_for_status()
            return response.content
        except httpx.HTTPError as exc:
            last = exc
    raise fetch.FetchError(f"giving up on {url}: {last}")


def cache_name(url: str) -> str:
    """``/media/<site>/<slug>/<file>`` -> ``<slug>_<file>``; the slug keeps names unique."""
    parts = [p for p in urlsplit(url).path.split("/") if p]
    return "_".join(parts[-2:]) if len(parts) >= 2 else parts[-1]


def listing_html(client: httpx.Client | None, *, offline: bool) -> tuple[str, Path]:
    """The listing page, cached per UTC day; offline falls back to the newest cached copy."""
    CACHE.mkdir(parents=True, exist_ok=True)
    today = CACHE / f"listing_{datetime.now(UTC).date().isoformat()}.html"
    if today.is_file():
        return today.read_text(encoding="utf-8"), today
    if offline:
        cached = sorted(p for p in CACHE.glob("listing*.html") if not p.name.startswith("._"))
        if not cached:
            raise SystemExit(f"--offline but no cached listing in {CACHE}")
        return cached[-1].read_text(encoding="utf-8"), cached[-1]
    assert client is not None
    text = _get_bytes(client, LISTING_URL).decode("utf-8")
    today.write_text(text, encoding="utf-8")
    return text, today


def _xlrd_available() -> bool:
    try:
        import xlrd  # noqa: F401
    except ImportError:
        return False
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--skip-unreadable", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    client = None if args.offline else _client()
    try:
        html, listing_path = listing_html(client, offline=args.offline)
        urls = tf.turkish_straits_file_urls(html, base_url=LISTING_URL)
        if not urls:
            raise SystemExit("the listing page has no workbook links; the page changed")
        print(f"{len(urls)} workbook links on {LISTING_URL}")

        legacy = [u for u in urls if urlsplit(u).path.lower().endswith(".xls")]
        if legacy and not _xlrd_available() and not args.skip_unreadable:
            raise SystemExit(
                f"{len(legacy)} of {len(urls)} workbooks are legacy .xls and 'xlrd' is not "
                "installed. Install it (pyproject.toml, then scripts/heavy.py pip install "
                "xlrd) or rerun with --skip-unreadable for a labelled partial result."
            )

        parsed: list[pd.DataFrame] = []
        log: list[dict[str, object]] = []
        fetched_live = 0
        for order, url in enumerate(urls):
            path = CACHE / cache_name(url)
            entry: dict[str, object] = {"order": order, "url": url, "file": path.name}
            if NOT_MONTHLY in url.lower():
                # "Yillara gore karsilastirma tablosu": annual totals across years, not a
                # monthly series. Skipped by name, before any download, and logged.
                entry["status"] = "skipped: year-comparison table, not monthly"
                log.append(entry)
                continue
            if not path.is_file():
                if args.offline:
                    entry["status"] = "not cached (offline)"
                    log.append(entry)
                    continue
                if path.suffix.lower() == ".xls" and not _xlrd_available():
                    entry["status"] = "skipped: needs xlrd"
                    log.append(entry)
                    continue
                if fetched_live:
                    time.sleep(REQUEST_PAUSE_SECONDS)
                assert client is not None
                path.write_bytes(_get_bytes(client, url))
                fetched_live += 1
            try:
                frame = tf.parse_turkish_straits_xls(path)
            except tf.ValidationError as exc:
                if "xlrd" in str(exc) and args.skip_unreadable:
                    entry["status"] = "skipped: needs xlrd"
                    log.append(entry)
                    continue
                raise
            frame["_order"] = order
            frame["_months_in_file"] = len(frame)
            parsed.append(frame)
            entry.update(
                status="parsed",
                months=len(frame),
                first=str(frame["period_start"].min().date()),
                last=str(frame["period_end"].max().date()),
            )
            log.append(entry)
            print(f"  {path.name}: {len(frame)} months")
    finally:
        if client is not None:
            client.close()

    if not parsed:
        raise SystemExit("no workbook could be parsed")
    every = pd.concat(parsed, ignore_index=True)

    disagreements = []
    for start, group in every.groupby("period_start"):
        if group["transits"].nunique() > 1:
            disagreements.append({
                "period_start": str(pd.Timestamp(start).date()),
                "n_files": len(group),
                # Relative spread only: the counts themselves are not republished (D-008).
                "spread_pct": round(float(100 * (group["transits"].max()
                                                 / group["transits"].min() - 1)), 4),
            })
    chosen = (
        every.sort_values(["period_start", "_months_in_file", "_order"],
                          ascending=[True, False, True], kind="stable")
        .drop_duplicates(subset=["chokepoint", "period_start"], keep="first")
    )
    validation = chosen.loc[:, list(tf.VALIDATION_COLUMNS)].reset_index(drop=True)

    daily = pw.load_daily(snapshot_date=PORTWATCH_SNAPSHOT)
    comparison = tf.compare_to_portwatch(validation, daily)
    summary = tf.summarise(comparison)
    partial = any(str(e.get("status", "")).startswith(("skipped: needs", "not cached"))
                  for e in log)
    print(summary.to_string(index=False))
    if partial:
        print("PARTIAL: some workbooks were not parsed; see the file log")
    if args.dry_run:
        return 0

    entry = fetch.write_snapshot(
        validation, source=SOURCE, sort_by=["chokepoint", "period_start"], url=LISTING_URL,
        date_col="period_start",
        note="Istanbul Strait monthly vessel counts parsed from the Turkish Straits workbooks "
             "(all rights reserved; snapshot local only, never committed)",
    )
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "runs").mkdir(parents=True, exist_ok=True)
    comparison.to_csv(RESULTS / "runs" / "s07_validation.csv", index=False, date_format="%Y-%m-%d",
                      float_format="%.6f")
    report = {
        "what": "PortWatch n_total (chokepoint3, Bosporus) summed over each calendar month vs "
                "the Istanbul Strait 'Gemi Adedi / Number Of Vessels' total, all vessel types",
        "rule": "validation series only, never a feature (D-019)",
        "partial": partial,
        "listing_url": LISTING_URL,
        "listing_cache": listing_path.name,
        "n_links": len(urls),
        "portwatch_snapshot": PORTWATCH_SNAPSHOT.isoformat(),
        "dedup_rule": "one value per month, from the file covering the most months of that "
                      "year; ties to the first in page order",
        "n_disagreeing_months": len(disagreements),
        "disagreements": disagreements,
        "files": log,
        "summary": json.loads(summary.to_json(orient="records", date_format="iso")),
        "validation_manifest_sha256": entry.sha256,
        "provenance": {
            "portwatch": rs.provenance(source=pw.SOURCE),
            "turkish_straits": rs.provenance(source=SOURCE),
            "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
        "licence": "Source workbooks: T.C. Ulaştırma ve Altyapı Bakanlığı / Kıyı Emniyeti, all "
                   "rights reserved; not redistributed. Only derived comparisons are published.",
    }
    (RESULTS / "s07_validation.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"wrote {RESULTS / 's07_validation.json'} and runs/s07_validation.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
