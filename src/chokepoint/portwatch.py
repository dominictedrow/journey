"""The target variable: IMF PortWatch daily chokepoint transits.

Sources: Kpler; UN Global Platform; IMF PortWatch (portwatch.imf.org).

PortWatch is the **target and the baseline, never a feature** (CLAUDE.md). This module is
the only place in the project allowed to read it, so that constraint is enforceable by
inspection: if a model module imports this one, the premise has been broken.

What this module guarantees
---------------------------
*   The paging loop follows ``exceededTransferLimit`` and advances by the number of rows
    the server actually returned. The layer's ``maxRecordCount`` reads 10,000 while the
    published FAQ says 1,000; code that trusts either number is one server-side config
    change away from silently losing data.
*   The assembled row count is checked against a ``returnCountOnly`` query made in the
    same session. A short page that clears the flag early is the failure mode that looks
    like success, and this is the check that catches it.
*   ``(portid, date)`` is unique. ArcGIS ``resultOffset`` paging is only well defined under
    a deterministic sort, so the loop orders by ``ObjectId``, and this assertion is what
    proves the ordering held.

Target set
----------
Three of the 28 chokepoints are dropped from the target set, per ``docs/RESEARCH.md`` §1:
**Bering** (zero transits on 63% of days — a forecasting problem about whether the ice
cleared, not about trade), **Magellan** (~4 ships/day, so one ship moves WAPE by 25
points), and **Kerch** (very noisy). They are still fetched and still snapshotted; they are
excluded from scoring, not from the data, and :data:`EXCLUDED_TARGETS` carries the reason
next to each so a reader does not have to take the exclusion on trust.

**Hormuz after 2026-03-01 is excluded from headline scoring** (D-007), but that is a
scoring decision applied in the backtest, not a data decision applied here — the rows are
real and the Hormuz series is reported separately.

Counts, not tonnes
------------------
Weekly ``n_total`` is the primary target; ``capacity`` is secondary (D-002). ``capacity`` is
not ship capacity, it is modelled cargo: payload share inferred from crew-reported draft,
dimensions and block coefficient, times deadweight tonnage, with a ballast adjustment.
Draft is typed in by hand and is often wrong, and no chokepoint-level validation of it
against canal-authority figures was found.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import date

import httpx
import pandas as pd

from chokepoint import fetch
from chokepoint.fetch import FetchError

__all__ = [
    "CAPACITY_COLUMNS",
    "CHOKEPOINTS",
    "COUNT_COLUMNS",
    "EXCLUDED_TARGETS",
    "PRIMARY_TARGETS",
    "QUERY_URL",
    "SOURCE",
    "TARGET_CHOKEPOINTS",
    "TIDY_COLUMNS",
    "fetch_daily",
    "load_daily",
    "snapshot",
    "tidy",
]

SERVICE_ROOT = "https://services9.arcgis.com/weJ1QsnbMYJlCHdG/arcgis/rest/services"
LAYER = "Daily_Chokepoints_Data/FeatureServer/0"
QUERY_URL = f"{SERVICE_ROOT}/{LAYER}/query"
SOURCE = "portwatch_daily_chokepoints"

ATTRIBUTION = "Sources: Kpler; UN Global Platform; IMF PortWatch (portwatch.imf.org)."

#: All 28 chokepoint ids, as PortWatch names them.
CHOKEPOINTS: dict[str, str] = {
    "chokepoint1": "Suez Canal",
    "chokepoint2": "Panama Canal",
    "chokepoint3": "Bosporus Strait",
    "chokepoint4": "Bab el-Mandeb Strait",
    "chokepoint5": "Strait of Malacca",
    "chokepoint6": "Strait of Hormuz",
    "chokepoint7": "Cape of Good Hope",
    "chokepoint8": "Strait of Gibraltar",
    "chokepoint9": "Dover Strait",
    "chokepoint10": "Oresund Strait",
    "chokepoint11": "Taiwan Strait",
    "chokepoint12": "Korea Strait",
    "chokepoint13": "Tsugaru Strait",
    "chokepoint14": "Luzon Strait",
    "chokepoint15": "Lombok Strait",
    "chokepoint16": "Ombai Strait",
    "chokepoint17": "Bohai Strait",
    "chokepoint18": "Torres Strait",
    "chokepoint19": "Sunda Strait",
    "chokepoint20": "Makassar Strait",
    "chokepoint21": "Strait of Magellan",
    "chokepoint22": "Yucatan Channel",
    "chokepoint23": "Windward Passage",
    "chokepoint24": "Mona Passage",
    "chokepoint25": "Balabac Strait",
    "chokepoint26": "Bering Strait",
    "chokepoint27": "Mindoro Strait",
    "chokepoint28": "Kerch Strait",
}

#: Fetched and snapshotted, but never scored. The reason is the point of the mapping.
EXCLUDED_TARGETS: dict[str, str] = {
    "chokepoint26": (
        "Bering Strait: zero transits on 63% of days. Forecasting it is forecasting the "
        "ice season, and a percentage error on a near-zero denominator is meaningless."
    ),
    "chokepoint21": (
        "Strait of Magellan: ~4 ships/day, so a single vessel moves WAPE by ~25 points. "
        "The metric would be dominated by integer granularity, not by skill."
    ),
    "chokepoint28": (
        "Kerch Strait: very noisy, and the series is confounded by wartime closure and "
        "AIS behaviour in the Black Sea rather than by anything exogenous data could carry."
    ),
}

#: The 25 chokepoints eligible for scoring.
TARGET_CHOKEPOINTS: tuple[str, ...] = tuple(
    portid for portid in CHOKEPOINTS if portid not in EXCLUDED_TARGETS
)

#: The six series the RESEARCH §6 baseline table is quoted on, and the headline set.
PRIMARY_TARGETS: tuple[str, ...] = (
    "chokepoint1",  # Suez
    "chokepoint2",  # Panama
    "chokepoint4",  # Bab el-Mandeb
    "chokepoint6",  # Hormuz, headline-excluded after 2026-03-01 (D-007)
    "chokepoint5",  # Malacca
    "chokepoint7",  # Cape of Good Hope
)

COUNT_COLUMNS: tuple[str, ...] = (
    "n_container",
    "n_dry_bulk",
    "n_general_cargo",
    "n_roro",
    "n_tanker",
    "n_cargo",
    "n_total",
)

CAPACITY_COLUMNS: tuple[str, ...] = (
    "capacity_container",
    "capacity_dry_bulk",
    "capacity_general_cargo",
    "capacity_roro",
    "capacity_tanker",
    "capacity_cargo",
    "capacity",
)

#: The frozen tidy schema. Every later session imports this and nothing else.
#:
#: ``ObjectId`` and ``year``/``month``/``day`` are dropped deliberately. The date parts are
#: derivable from ``date``, and ``ObjectId`` is a server-side row identifier that changes
#: when PortWatch reloads the layer even if not one value moved — keeping it would make the
#: canonical hash track the server's bookkeeping rather than the data.
TIDY_COLUMNS: tuple[str, ...] = ("date", "portid", "portname", *COUNT_COLUMNS, *CAPACITY_COLUMNS)

#: The canonical sort key for hashing and for every stored snapshot.
SORT_KEY: tuple[str, ...] = ("portid", "date")

_RAW_FIELDS = ",".join(("date", "portid", "portname", *COUNT_COLUMNS, *CAPACITY_COLUMNS))


def _where(portids: Sequence[str] | None, start: str | None, end: str | None) -> str:
    clauses: list[str] = []
    if portids:
        unknown = sorted(set(portids) - set(CHOKEPOINTS))
        if unknown:
            raise ValueError(f"unknown chokepoint ids: {unknown}")
        quoted = ",".join(f"'{portid}'" for portid in portids)
        clauses.append(f"portid IN ({quoted})")
    if start:
        clauses.append(f"date >= DATE '{date.fromisoformat(start).isoformat()}'")
    if end:
        clauses.append(f"date <= DATE '{date.fromisoformat(end).isoformat()}'")
    return " AND ".join(clauses) if clauses else "1=1"


def tidy(rows: Sequence[dict]) -> pd.DataFrame:
    """Turn raw ArcGIS attribute dicts into the frozen tidy frame.

    Counts stay nullable ``Int64`` rather than becoming floats. A missing day and a
    zero-transit day are different facts — the blackout days of 2022-05-12, 2023-02-14 and
    2024-01-09 are the first kind — and ``int64`` cannot hold that distinction.
    """
    if not rows:
        raise FetchError("PortWatch returned no rows at all; refusing to build an empty frame")

    frame = pd.DataFrame(list(rows))
    missing = [column for column in TIDY_COLUMNS if column not in frame.columns]
    if missing:
        raise FetchError(
            f"PortWatch response is missing expected fields {missing}. The layer schema "
            "changed; check docs/RESEARCH.md §1 before adapting the loader."
        )

    frame = frame.loc[:, list(TIDY_COLUMNS)].copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    if frame["date"].isna().any():
        raise FetchError(f"{int(frame['date'].isna().sum())} unparseable dates in the response")

    for column in (*COUNT_COLUMNS, *CAPACITY_COLUMNS):
        frame[column] = pd.to_numeric(frame[column], errors="coerce").astype("Int64")

    frame["portid"] = frame["portid"].astype("string")
    frame["portname"] = frame["portname"].astype("string")

    duplicated = frame.duplicated(subset=["portid", "date"], keep=False)
    if duplicated.any():
        sample = frame.loc[duplicated, ["portid", "date"]].head(5).to_dict("records")
        raise FetchError(
            f"{int(duplicated.sum())} duplicate (portid, date) rows, e.g. {sample}. "
            "The paging loop overlapped: resultOffset paging is only well defined under a "
            "deterministic sort, so check orderByFields before trusting any of this data."
        )

    return frame.sort_values(list(SORT_KEY), kind="stable").reset_index(drop=True)


def expected_row_count(
    where: str = "1=1", *, client: httpx.Client | None = None
) -> int:
    """Ask the server how many rows the query should return, before paging it."""
    payload = fetch.get_json(
        QUERY_URL,
        {"where": where, "returnCountOnly": "true", "f": "json"},
        client=client,
    )
    count = payload.get("count")
    if count is None:
        raise FetchError(f"returnCountOnly gave no count: {payload}")
    return int(count)


def fetch_daily(
    portids: Sequence[str] | None = None,
    *,
    start: str | None = None,
    end: str | None = None,
    client: httpx.Client | None = None,
    verify_count: bool = True,
) -> pd.DataFrame:
    """Fetch daily chokepoint transits as the frozen tidy frame.

    Defaults to every chokepoint over the full history: ~82k rows in 9 pages, which is one
    modest pull a week. IMF terms prohibit automated bulk download without permission, so
    do not loop this (CLAUDE.md, Data).
    """
    where = _where(portids, start, end)
    owned = client is None
    client = client or httpx.Client(
        timeout=fetch.DEFAULT_TIMEOUT,
        headers={"User-Agent": fetch.USER_AGENT},
        follow_redirects=True,
    )
    try:
        expected = expected_row_count(where, client=client) if verify_count else None
        params = {
            "where": where,
            "outFields": _RAW_FIELDS,
            # ObjectId, not date: resultOffset paging needs a unique deterministic order,
            # and date ties across 28 chokepoints every single day.
            "orderByFields": "ObjectId",
            "returnGeometry": "false",
        }
        rows: list[dict] = []
        for page in fetch.page_arcgis(QUERY_URL, params, client=client):
            rows.extend(page)
    finally:
        if owned:
            client.close()

    if expected is not None and len(rows) != expected:
        raise FetchError(
            f"paging returned {len(rows)} rows but the server counted {expected} for the "
            "same query. Do not use this data: a page boundary was lost or duplicated."
        )
    return tidy(rows)


def load_daily(*, snapshot_date: date | None = None) -> pd.DataFrame:
    """Read the newest (or a named) stored snapshot back as the tidy frame."""
    frame = fetch.load_snapshot(SOURCE, snapshot_date=snapshot_date)
    frame["date"] = pd.to_datetime(frame["date"])
    return frame.sort_values(list(SORT_KEY), kind="stable").reset_index(drop=True)


def snapshot(
    *,
    snapshot_date: date | None = None,
    client: httpx.Client | None = None,
) -> fetch.ManifestEntry:
    """Fetch the full history, write a dated snapshot, record the manifest row (D-004)."""
    frame = fetch_daily(client=client)
    entry = fetch.write_snapshot(
        frame,
        source=SOURCE,
        sort_by=SORT_KEY,
        url=QUERY_URL,
        snapshot_date=snapshot_date,
        note=ATTRIBUTION,
    )
    return entry


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--snapshot",
        action="store_true",
        help="fetch the full history and write a dated snapshot plus a manifest row",
    )
    args = parser.parse_args(argv)
    if not args.snapshot:
        parser.print_help()
        return 2

    entry = snapshot()
    print(f"{entry.source}: {entry.rows:,} rows, {entry.date_min} -> {entry.date_max}")
    print(f"  sha256 {entry.sha256}")
    print(f"  path   {entry.path}")
    print(f"  {ATTRIBUTION}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
