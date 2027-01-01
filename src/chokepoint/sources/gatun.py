"""Gatun Lake: daily level history and the ACP water-level projection.

Two files from the Panama Canal Authority (ACP), endpoints and fields per
``docs/RESEARCH.md`` section 2:

*   **History** (``DATE_LOG, GATUN_LAKE_LEVEL(FEET)``), daily from 1965-01-01, ISO dates.
*   **Projection** (``projected_date, projected_gatun_water_level, surcharge_pcent,
    max_neopanamax_draft_ft, max_panamax_draft_ft``), two preamble lines before the
    header, ``MM/DD/YYYY`` dates, about two months ahead. The draft limits are announced
    capacity information, not traffic counts.

No licence statement was found, so both are fetched at run time and nothing is committed.

Availability, history
---------------------
A weekly mean is published ``HISTORY_LAG_DAYS = 3`` days after the Saturday that ends the
week (the Tuesday). Basis: one observation on 2026-12-31, where the file's HTTP
``Last-Modified`` was that day and its last row was the day before, i.e. next-day
publication. Weekend and holiday behaviour was not observed, so 3 days is an assumption on
the late side. A week needs ``HISTORY_MIN_DAYS = 5`` observed days, and a week whose
Saturday is after the last date in the frame is dropped as unfinished. The file is the
current vintage only: if ACP has revised past levels, the revised value is stamped with the
first-publication date. That is a residual leak.

Availability, projection
------------------------
The file carries no issue date and only the current vintage is served. A vintage's date is
therefore the UTC day it was downloaded (never earlier), carried in ``vintage_date``. Every
fetch archives its vintage under ``data/snapshots/<date>/`` and returns all archived ones,
so the point-in-time series only grows while somebody keeps fetching.

Many vintages cover one target week. They reduce to one row per ``(feature, week_start)``
by fixed lead: ``..._lead2w`` for week W is taken from the newest vintage issued on or
before ``W - 14 days`` (``_lead4w``: ``W - 28 days``), and ``available_at`` is that
vintage's date. Value and date come from the same vintage, so nothing is known before it
was issued. A later, better vintage never replaces the row, and a training week means the
same thing as a future week. The leads match the harness horizons (2 and 4 weeks). A week
with no vintage old enough gets no row. A week needs ``PROJECTION_MIN_DAYS = 4`` projected
days in the chosen vintage.

``surcharge_pcent`` is passed through as published; its unit (percent or fraction) is not
stated in the file and was not verified.
"""

from __future__ import annotations

import io
from datetime import UTC, date, datetime
from typing import Any

import httpx
import pandas as pd

from chokepoint import features, fetch
from chokepoint.fetch import FetchError

__all__ = ["SOURCE", "GatunSource", "parse_history", "parse_projection"]

BASE_URL = "https://evtms-rpts.pancanal.com/eng/h2o"
HISTORY_FILE = "Download_Gatun_Lake_Water_Level_History.csv"
PROJECTION_FILE = "Gatun_Water_Level_Projection.csv"
HISTORY_URL = f"{BASE_URL}/{HISTORY_FILE}"
PROJECTION_URL = f"{BASE_URL}/{PROJECTION_FILE}"

HISTORY_SNAPSHOT = "gatun_history"
PROJECTION_SNAPSHOT = "gatun_projection"

HISTORY_LAG_DAYS = 3
HISTORY_MIN_DAYS = 5
PROJECTION_MIN_DAYS = 4
LEAD_WEEKS = (2, 4)

GEOGRAPHY = "gatun_lake"

_HISTORY_COLUMNS = {"DATE_LOG": "date", "GATUN_LAKE_LEVEL(FEET)": "level_ft"}
_PROJECTION_COLUMNS = {
    "projected_date": "date",
    "projected_gatun_water_level": "projected_level_ft",
    "surcharge_pcent": "projected_surcharge_pct",
    "max_neopanamax_draft_ft": "projected_neopanamax_draft_ft",
    "max_panamax_draft_ft": "projected_panamax_draft_ft",
}
PROJECTION_VARIABLES = tuple(name for name in _PROJECTION_COLUMNS.values() if name != "date")

RAW_COLUMNS = ("record", "date", "vintage_date", "level_ft", *PROJECTION_VARIABLES)


def _read_csv(text: str, columns: dict[str, str], *, date_format: str, what: str) -> pd.DataFrame:
    """Read the CSV starting at its header line, so preamble lines are skipped."""
    lines = text.lstrip("\ufeff").splitlines()
    first = next(iter(columns))
    start = next((i for i, line in enumerate(lines) if line.startswith(first)), None)
    if start is None:
        raise FetchError(f"{what}: no header line starting {first!r}; the format changed")
    frame = pd.read_csv(io.StringIO("\n".join(lines[start:])), skipinitialspace=True)
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise FetchError(f"{what}: columns {missing} are missing; the format changed")
    frame = frame.loc[:, list(columns)].rename(columns=columns).dropna(subset=["date"])
    if frame.empty:
        raise FetchError(f"{what}: header but no rows")
    frame["date"] = pd.to_datetime(frame["date"], format=date_format)
    for column in frame.columns.drop("date"):
        frame[column] = pd.to_numeric(frame[column], errors="raise").astype("float64")
    return frame.reset_index(drop=True)


def parse_history(text: str) -> pd.DataFrame:
    """History CSV text to ``date, level_ft``."""
    return _read_csv(text, _HISTORY_COLUMNS, date_format="%Y-%m-%d", what="Gatun history")


def parse_projection(text: str, *, vintage_date: date) -> pd.DataFrame:
    """Projection CSV text to tidy rows stamped with the day the vintage was obtained."""
    frame = _read_csv(
        text, _PROJECTION_COLUMNS, date_format="%m/%d/%Y", what="Gatun projection"
    )
    frame.insert(0, "vintage_date", pd.Timestamp(vintage_date))
    return frame


def _today() -> date:
    return datetime.now(UTC).date()


def _download(url: str, filename: str, *, today: date, client: httpx.Client | None) -> str:
    if client is not None:
        response = client.get(url)
        response.raise_for_status()
        return response.content.decode("utf-8-sig", errors="replace")
    # The dated fname matters: pooch would otherwise serve the first download forever.
    path = fetch.fetch_file(url, source="gatun", fname=f"{today.isoformat()}_{filename}")
    return path.read_bytes().decode("utf-8-sig", errors="replace")


def _archived_vintages() -> pd.DataFrame:
    paths = sorted(fetch.SNAPSHOT_ROOT.glob(f"*/{PROJECTION_SNAPSHOT}.parquet"))
    vintages = pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True)
    return vintages.drop_duplicates(["vintage_date", "date"], keep="last")


def _weekly_level(level: pd.DataFrame) -> pd.DataFrame:
    weekly = features.weekly_from_daily(
        level,
        value_columns=["level_ft"],
        available_lag_days=HISTORY_LAG_DAYS,
        min_days=HISTORY_MIN_DAYS,
    )
    finished = weekly["week_start"] + pd.Timedelta(days=6) <= pd.to_datetime(level["date"]).max()
    return weekly.loc[finished]


def _weekly_vintages(projection: pd.DataFrame) -> pd.DataFrame:
    """One row per ``(vintage_date, week_start)``: the mean of the projected days."""
    frame = projection.drop_duplicates(["vintage_date", "date"], keep="last").copy()
    frame["vintage_date"] = pd.to_datetime(frame["vintage_date"])
    if frame["vintage_date"].isna().any():
        raise features.FeatureError("gatun: a projection row has no vintage_date")
    frame["week_start"] = features.week_start_of(pd.to_datetime(frame["date"]))
    grouped = frame.groupby(["vintage_date", "week_start"], as_index=False).agg(
        {**{name: "mean" for name in PROJECTION_VARIABLES}, "date": "nunique"}
    )
    return grouped.loc[grouped["date"] >= PROJECTION_MIN_DAYS].drop(columns="date")


class GatunSource:
    """``features.CovariateSource`` for the two Gatun Lake files."""

    meta = features.SourceMeta(
        name="gatun",
        url=BASE_URL,
        licence="No licence statement found (unverified); fetched at run time, not committed.",
        cadence="History daily; projection re-issued in place (current vintage only).",
        publication=(
            "level_ft: weekly mean, available 3 days after the week's Saturday (next-day "
            "publication observed once, weekend margin assumed); current vintage, so any "
            "revision is a residual leak. projected_*: available on the day the vintage was "
            "downloaded; the lead{N}w row for a week comes from the newest vintage issued at "
            "least N weeks before that week starts."
        ),
        lead="level_ft: none (lagging). projected_*: 2 and 4 weeks, by variable name.",
        geographies=(GEOGRAPHY,),
        variables=(
            "level_ft",
            *(f"{name}_lead{lead}w" for lead in LEAD_WEEKS for name in PROJECTION_VARIABLES),
        ),
    )

    def fetch(
        self,
        *,
        start: date,
        end: date,
        snapshot_date: date | None = None,
        client: Any | None = None,
    ) -> pd.DataFrame:
        """Download both files, archive today's copies, return them with every old vintage.

        ``start``/``end`` trim the history; ``start`` also trims projected days. ``end``
        does not trim the projection, whose rows are about the future by construction.
        """
        today = _today()
        if snapshot_date is not None and snapshot_date < today:
            raise ValueError(
                f"snapshot_date {snapshot_date} is in the past: only the current files are "
                "served, and writing them there would back-date (or overwrite) a vintage."
            )
        stamp = snapshot_date or today

        projection = parse_projection(
            _download(PROJECTION_URL, PROJECTION_FILE, today=today, client=client),
            vintage_date=today,
        )
        # The projection is archived first: it is the one that cannot be re-fetched later.
        fetch.write_snapshot(
            projection,
            source=PROJECTION_SNAPSHOT,
            sort_by=["vintage_date", "date"],
            url=PROJECTION_URL,
            snapshot_date=stamp,
            note=f"vintage downloaded {today.isoformat()}",
        )
        history = parse_history(_download(HISTORY_URL, HISTORY_FILE, today=today, client=client))
        fetch.write_snapshot(
            history,
            source=HISTORY_SNAPSHOT,
            sort_by=["date"],
            url=HISTORY_URL,
            snapshot_date=stamp,
        )

        history = history.loc[history["date"].between(pd.Timestamp(start), pd.Timestamp(end))]
        vintages = _archived_vintages()
        vintages = vintages.loc[vintages["date"] >= pd.Timestamp(start)]
        raw = pd.concat(
            [history.assign(record="history"), vintages.assign(record="projection")],
            ignore_index=True,
        )
        return raw.reindex(columns=list(RAW_COLUMNS))

    def to_features(self, raw: pd.DataFrame) -> pd.DataFrame:
        """Pure: the combined raw frame to feature rows. See the module docstring."""
        unknown = sorted(set(raw["record"]) - {"history", "projection"})
        if unknown:
            raise features.FeatureError(f"gatun: unknown record types {unknown}")
        blocks: list[pd.DataFrame] = []

        level = raw.loc[raw["record"] == "history", ["date", "level_ft"]].dropna()
        if len(level):
            blocks.append(
                features.as_feature_rows(
                    _weekly_level(level),
                    source=self.meta.name,
                    geography=GEOGRAPHY,
                    variables=["level_ft"],
                )
            )

        projection = raw.loc[raw["record"] == "projection"]
        if len(projection):
            weekly = _weekly_vintages(projection)
            for lead in LEAD_WEEKS:
                age = weekly["week_start"] - weekly["vintage_date"]
                chosen = (
                    weekly.loc[age >= pd.Timedelta(weeks=lead)]
                    .sort_values("vintage_date", kind="stable")
                    .drop_duplicates("week_start", keep="last")
                    .rename(columns={"vintage_date": "available_at"})
                )
                if len(chosen):
                    blocks.append(
                        features.as_feature_rows(
                            chosen,
                            source=self.meta.name,
                            geography=GEOGRAPHY,
                            variables={n: f"{n}_lead{lead}w" for n in PROJECTION_VARIABLES},
                        )
                    )

        if not blocks:
            blocks = [pd.DataFrame({column: [] for column in features.FEATURE_COLUMNS})]
        return features.validate_features(
            pd.concat(blocks, ignore_index=True), source=self.meta.name
        )


SOURCE = GatunSource()
