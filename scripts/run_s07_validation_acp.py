"""S07: validate PortWatch's Panama counts against the ACP's Monthly Canal Operations Summaries.

    conda run --no-capture-output -n ceo_stim python scripts/run_s07_validation_acp.py

The summary links are harvested from the ACP advisory index that S04 cached
(``data/cache/acp/index_*.html``, newest), never guessed. Each PDF is downloaded once into
``data/cache/acp_ops/`` (gitignored), parsed by
``target_family.parse_acp_operations_summary`` (month total of oceangoing transits, checked
against the document's own daily average), and compared with PortWatch ``n_total`` for
``chokepoint2`` summed over the same days. Writes:

* ``results/runs/s07_validation_panama.csv``: one row per month (gitignored). The ACP's
  reuse terms are unverified (RESEARCH §12), so its monthly counts are not committed.
* ``results/s07_validation_panama.json``: summary, per-file log and provenance, no raw count.

This replaces the fiscal-year-to-date route PLAN assumed: the summaries state each month's
total directly, so nothing is differenced (D-050). **Validation only (D-019).**

Options: ``--offline`` (cache only, no network), ``--dry-run`` (print, write nothing).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, date, datetime
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd
import pypdf

from chokepoint import fetch
from chokepoint import portwatch as pw
from chokepoint import results as rs
from chokepoint.validation import target_family as tf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_s07_validation import REQUEST_PAUSE_SECONDS, _client, _get_bytes

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
INDEX_DIR = fetch.CACHE_DIR / "acp"
CACHE = fetch.CACHE_DIR / "acp_ops"
INDEX_BASE = "https://pancanal.com/en/maritime-services/advisory-to-shipping/"
PORTWATCH_SNAPSHOT = date(2026, 12, 31)
SOURCE = "acp_operations_summary"


def _pdf_text(path: Path) -> str:
    return "\n".join(page.extract_text() or "" for page in pypdf.PdfReader(path).pages)


def _advisory_number(note: str) -> int:
    head = note.split(";")[0]
    try:
        return int(head.split("-")[1])
    except (IndexError, ValueError):
        return -1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    indexes = sorted(p for p in INDEX_DIR.glob("index_*.html") if not p.name.startswith("._"))
    if not indexes:
        raise SystemExit(f"no cached ACP advisory index in {INDEX_DIR}; run the S04 fetch")
    index = indexes[-1]
    urls = tf.acp_operations_summary_urls(index.read_text(encoding="utf-8"),
                                          base_url=INDEX_BASE)
    print(f"{len(urls)} operations-summary links on {index.name}")
    CACHE.mkdir(parents=True, exist_ok=True)

    parsed, log, fetched = [], [], 0
    client = None if args.offline else _client()
    try:
        for order, url in enumerate(urls):
            path = CACHE / Path(urlsplit(url).path).name
            entry: dict[str, object] = {"order": order, "url": url, "file": path.name}
            if not path.is_file():
                if args.offline:
                    entry["status"] = "not cached (offline)"
                    log.append(entry)
                    continue
                if fetched:
                    time.sleep(REQUEST_PAUSE_SECONDS)
                assert client is not None
                path.write_bytes(_get_bytes(client, url))
                fetched += 1
            try:
                row = tf.parse_acp_operations_summary(_pdf_text(path), note=path.name)
            except (tf.ValidationError, pypdf.errors.PdfReadError) as exc:
                entry["status"] = f"refused: {exc}"
                log.append(entry)
                print(f"  REFUSED {path.name}: {exc}")
                continue
            parsed.append(row)
            entry.update(status="parsed", month=str(row["period_start"].iloc[0].date()))
            log.append(entry)
    finally:
        if client is not None:
            client.close()
    print(f"fetched {fetched} live, parsed {len(parsed)}, refused "
          f"{sum(str(e['status']).startswith('refused') for e in log)}")
    if not parsed:
        raise SystemExit("no summary could be parsed")

    every = pd.concat(parsed, ignore_index=True)
    every["_adv"] = every["note"].map(_advisory_number)
    duplicates = []
    for start, group in every.groupby("period_start"):
        if len(group) > 1:
            duplicates.append({
                "period_start": str(pd.Timestamp(start).date()),
                "n_files": len(group),
                "agree": bool(group["transits"].nunique() == 1),
            })
    # A later advisory for the same month supersedes an earlier one.
    validation = (every.sort_values(["period_start", "_adv"], ascending=[True, False])
                  .drop_duplicates("period_start", keep="first")
                  .loc[:, list(tf.VALIDATION_COLUMNS)].reset_index(drop=True))
    months = pd.period_range(validation["period_start"].min(),
                             validation["period_start"].max(), freq="M")
    have = set(validation["period_start"].dt.to_period("M"))
    gaps = [str(m) for m in months if m not in have]

    daily = pw.load_daily(snapshot_date=PORTWATCH_SNAPSHOT)
    comparison = tf.compare_to_portwatch(validation, daily)
    summary = tf.summarise(comparison)
    print(summary.to_string(index=False))
    yearly = (comparison.assign(year=comparison["period_start"].dt.year)
              .groupby("year")
              .agg(n_months=("ratio", "size"), median_ratio=("ratio", "median"),
                   median_pct_diff=("pct_diff", "median"))
              .round(4).reset_index())
    print(yearly.to_string(index=False))
    if gaps:
        print(f"months with no summary on the index: {gaps}")
    if args.dry_run:
        return 0

    entry = fetch.write_snapshot(
        validation, source=SOURCE, sort_by=["chokepoint", "period_start"], url=INDEX_BASE,
        date_col="period_start",
        note="ACP Monthly Canal Operations Summary, total oceangoing transits per month "
             "(reuse terms unverified; snapshot local only, never committed)",
    )
    (RESULTS / "runs").mkdir(parents=True, exist_ok=True)
    comparison.to_csv(RESULTS / "runs" / "s07_validation_panama.csv", index=False,
                      date_format="%Y-%m-%d", float_format="%.6f")
    report = {
        "what": "PortWatch n_total (chokepoint2, Panama) summed over each calendar month vs "
                "the ACP's total oceangoing transits for the month",
        "rule": "validation series only, never a feature (D-019)",
        "index_cache": index.name,
        "n_links": len(urls),
        "portwatch_snapshot": PORTWATCH_SNAPSHOT.isoformat(),
        "parse_check": "month total / days must equal the document's printed daily average",
        "dedup_rule": "one value per month; a later advisory supersedes an earlier one",
        "duplicate_months": duplicates,
        "gap_months": gaps,
        "files": log,
        "summary": json.loads(summary.to_json(orient="records", date_format="iso")),
        "by_year": yearly.to_dict(orient="records"),
        "validation_manifest_sha256": entry.sha256,
        "provenance": {
            "portwatch": rs.provenance(source=pw.SOURCE),
            SOURCE: rs.provenance(source=SOURCE),
            "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
        "licence": "Source: Autoridad del Canal de Panamá advisories to shipping; reuse terms "
                   "unverified, so monthly counts are not redistributed. Only derived "
                   "comparisons are published.",
    }
    (RESULTS / "s07_validation_panama.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {RESULTS / 's07_validation_panama.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
