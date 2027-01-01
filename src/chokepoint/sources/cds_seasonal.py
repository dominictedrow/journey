"""ECMWF SEAS5 seasonal monthly forecasts from the Copernicus Climate Data Store.

Dataset ``seasonal-monthly-single-levels``, ``originating_centre=ecmwf``, ``system=51``,
``leadtime_month`` 1-6: precipitation and 2 m temperature over the Panama watershed, and
sea-surface temperature over Nino-3.4 (RESEARCH §11.1 item 2). No other centre is used.

**Blocker: the download cannot be decoded here.** The service returns GRIB or netCDF
(netCDF-4), and neither ``cfgrib``/``eccodes`` nor ``netCDF4``/``h5netcdf`` is installed
(D-027). :func:`fetch` submits the jobs, polls, downloads the GRIB files into the cache and
then raises :class:`~chokepoint.fetch.FetchError` naming the missing dependency. No GRIB
decoder is hand-written. :func:`to_features` is complete, but has only ever seen a
hand-built tidy payload, never real CDS output.

The raw frame contract (what a decoder must produce)
----------------------------------------------------
One row per forecast value, **already averaged over ensemble members and grid points**
(``product_type=monthly_mean`` returns members; average them, then take a cos-latitude
weighted box mean, over ocean points only for SST):

``issue_date``      first of the month the run is nominally initialised (CDS convention)
``target_month``    first of the month the value describes
``leadtime_month``  1-6; **1 is the issue month itself**, so target = issue + (lead - 1)
``variable``        CDS name: ``total_precipitation``, ``2m_temperature``,
                    ``sea_surface_temperature``
``box``             ``panama_watershed`` (first two variables) or ``nino34`` (SST)
``value``           CDS native units: precipitation as a rate in m s-1, temperatures in K

Conversions, applied in :func:`to_features`: m s-1 x 1000 x 86400 = mm/day;
K - 273.15 = degrees C. Values are the model's absolute forecasts: not bias corrected and
not anomalies. The lead is part of the feature name, so lead-dependent drift does not mix.

Why ``monthly_mean`` rather than ``ensemble_mean``: the CDS constraints file lists
``ensemble_mean`` for system 51 only from 2017, and ``monthly_mean`` from 1981.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

import httpx
import pandas as pd

from chokepoint import features, fetch
from chokepoint.fetch import FetchError

__all__ = ["SOURCE", "CdsSeasonal", "release_date"]

NAME = "cds_seasonal"
CENTRE = "ecmwf"
SYSTEM = "51"
DATASET = "seasonal-monthly-single-levels"
API_ROOT = "https://cds.climate.copernicus.eu/api/retrieve/v1"
EXECUTION_URL = f"{API_ROOT}/processes/{DATASET}/execution"
TOKEN_ENV = "CDSAPI_KEY"

#: CDS ``area`` order is [north, west, south, east]. Both boxes are this module's choice for
#: the service's 1-degree grid. The watershed box is an assumption (RESEARCH records none).
AREAS: dict[str, list[float]] = {
    "panama_watershed": [10, -81, 8, -79],
    "nino34": [5, -170, -5, -120],
}
BOX_VARIABLES: dict[str, tuple[str, ...]] = {
    "panama_watershed": ("total_precipitation", "2m_temperature"),
    "nino34": ("sea_surface_temperature",),
}

#: CDS name -> (feature variable stem, scale, offset).
CONVERSIONS: dict[str, tuple[str, float, float]] = {
    "total_precipitation": ("precipitation_mm_per_day", 1000.0 * 86400.0, 0.0),
    "2m_temperature": ("temperature_2m_c", 1.0, -273.15),
    "sea_surface_temperature": ("sst_c", 1.0, -273.15),
}
LEADS = range(1, 7)
FIRST_ISSUE = pd.Timestamp("1981-01-01")

#: ECMWF data has been released on the 6th at 12 UTC since March 2023; before that the
#: ECMWF system description gives the 13th.
EARLIER_SCHEDULE_UNTIL = pd.Timestamp("2023-03-01")
EARLIER_RELEASE_DAY = 13
RELEASE_DAY = 6

RAW_COLUMNS = ("issue_date", "target_month", "leadtime_month", "variable", "box", "value")

POLL_SECONDS = 30.0
MAX_POLLS = 240  # two hours; CDS queues are slow


def release_date(issue: pd.Timestamp | date) -> pd.Timestamp:
    """The day the run initialised in ``issue``'s month was (or would have been) published."""
    month = pd.Timestamp(issue).normalize().replace(day=1)
    day = EARLIER_RELEASE_DAY if month < EARLIER_SCHEDULE_UNTIL else RELEASE_DAY
    return month.replace(day=day)


# --------------------------------------------------------------------------------------
# Network
# --------------------------------------------------------------------------------------


def _requests(start: date, end: date, today: date) -> list[tuple[str, dict[str, Any]]]:
    """One CDS request per box and per distinct set of published issue months.

    Years sharing the same months go in one request, so the whole 1981-present history is
    a handful of jobs. (The costing endpoint priced one year of two variables at 144
    against a limit of 10,000.) Months not yet released are never asked for.
    """
    first = max(pd.Timestamp(start).replace(day=1), FIRST_ISSUE)
    months = [
        month
        for month in pd.date_range(first, pd.Timestamp(end), freq="MS")
        if release_date(month) <= pd.Timestamp(today)
    ]
    by_year: dict[int, list[str]] = {}
    for month in months:
        by_year.setdefault(month.year, []).append(f"{month.month:02d}")
    groups: dict[tuple[str, ...], list[str]] = {}
    for year, listed in by_year.items():
        groups.setdefault(tuple(listed), []).append(str(year))

    return [
        (
            box,
            {
                "originating_centre": CENTRE,
                "system": SYSTEM,
                "variable": list(BOX_VARIABLES[box]),
                "product_type": ["monthly_mean"],
                "year": years,
                "month": list(listed),
                "leadtime_month": [str(lead) for lead in LEADS],
                "area": area,
                "data_format": "grib",
            },
        )
        for box, area in AREAS.items()
        for listed, years in groups.items()
    ]


def _api(
    client: httpx.Client, method: str, url: str, token: str, **kwargs: Any
) -> dict[str, Any]:
    """One authenticated CDS call. Only GETs are retried: a repeated POST is a second job."""
    attempts = 4 if method == "GET" else 1
    for attempt in range(attempts):
        if attempt:
            fetch._sleep(2.0**attempt)
        try:
            response = client.request(method, url, headers={"PRIVATE-TOKEN": token}, **kwargs)
        except httpx.HTTPError as exc:
            problem = str(exc)
            continue
        if response.status_code in (429, 500, 502, 503, 504):
            problem = f"HTTP {response.status_code}"
            continue
        if response.status_code >= 400:
            raise FetchError(
                f"CDS {method} {url} returned {response.status_code}: {response.text[:400]} "
                f"(check {TOKEN_ENV}, and accept the dataset licence on the CDS website)"
            )
        return response.json()
    raise FetchError(f"CDS {method} {url} failed after {attempts} attempt(s): {problem}")


def _retrieve(client: httpx.Client, token: str, request: dict[str, Any], stem: str) -> Path:
    """Submit one job, wait for it, stream the result into the cache."""
    job = _api(client, "POST", EXECUTION_URL, token, json={"inputs": request})
    job_url = f"{API_ROOT}/jobs/{job['jobID']}"
    status = job["status"]
    for _ in range(MAX_POLLS):
        if status not in ("accepted", "running"):
            break
        fetch._sleep(POLL_SECONDS)
        status = _api(client, "GET", job_url, token)["status"]
    if status != "successful":
        raise FetchError(f"CDS job {job['jobID']} ended with status {status!r}")

    results_url = f"{job_url}/results"
    asset = _api(client, "GET", results_url, token)["asset"]["value"]

    path = fetch.CACHE_DIR / NAME / f"{stem}_{job['jobID']}.grib"
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    # The asset lives on an object store: the token is deliberately not sent to it.
    try:
        with client.stream("GET", urljoin(results_url, asset["href"])) as response:
            response.raise_for_status()
            with partial.open("wb") as handle:
                for chunk in response.iter_bytes():
                    handle.write(chunk)
    except httpx.HTTPError as exc:
        raise FetchError(f"download of CDS job {job['jobID']} failed: {exc}") from exc
    size = asset.get("file:size")
    if size is not None and partial.stat().st_size != int(size):
        raise FetchError(f"truncated CDS download: {partial} is not {size} bytes")
    partial.replace(path)
    return path


def _decode(files: list[tuple[str, Path]]) -> pd.DataFrame:
    """``(box, grib path)`` pairs -> the raw frame. Not implementable without a decoder."""
    listed = ", ".join(str(path) for _, path in files)
    raise FetchError(
        "cannot decode CDS GRIB: the missing dependency is cfgrib with eccodes (and xarray), "
        "none of which is installed (D-027). The netCDF option needs netCDF4 or h5netcdf, "
        f"also absent. Downloaded files are kept at: {listed}"
    )


# --------------------------------------------------------------------------------------
# The source
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class CdsSeasonal:
    meta: features.SourceMeta

    def fetch(
        self,
        *,
        start: date,
        end: date,
        snapshot_date: date | None = None,
        client: httpx.Client | None = None,
    ) -> pd.DataFrame:
        """Runs issued from ``start``'s month to ``end``. Currently raises after download."""
        token = os.environ.get(TOKEN_ENV, "").strip()
        if not token:
            raise FetchError(
                f"no CDS token: set the {TOKEN_ENV} environment variable to the personal "
                "access token of a free Climate Data Store account"
            )
        today = datetime.now(UTC).date()
        stamp = (snapshot_date or today).isoformat()
        requests = _requests(start, end, today)
        if not requests:
            raise FetchError(f"no SEAS5 run has been released between {start} and {end}")

        owned = client is None
        client = client or httpx.Client(
            timeout=fetch.DEFAULT_TIMEOUT,
            headers={"User-Agent": fetch.USER_AGENT},
            follow_redirects=True,
        )
        try:
            files = [
                (box, _retrieve(client, token, request, f"{stamp}_{box}"))
                for box, request in requests
            ]
        finally:
            if owned:
                client.close()

        frame = _decode(files)
        fetch.write_snapshot(
            frame,
            source=NAME,
            sort_by=["variable", "box", "issue_date", "leadtime_month"],
            url=EXECUTION_URL,
            snapshot_date=snapshot_date,
            date_col="issue_date",
            note=f"{CENTRE} system {SYSTEM}, monthly_mean averaged over members and box",
        )
        return frame

    def to_features(self, raw: pd.DataFrame) -> pd.DataFrame:
        """Raw frame (see the module docstring) -> one row per Sunday of each target month."""
        missing = [column for column in RAW_COLUMNS if column not in raw.columns]
        if missing:
            raise features.FeatureError(f"{NAME} raw frame is missing {missing}")
        # Another centre has another release day, so it must not pass as ECMWF.
        for column, expected in (("originating_centre", CENTRE), ("system", SYSTEM)):
            if column in raw.columns and set(raw[column].astype(str)) - {expected}:
                raise features.FeatureError(f"{NAME} only handles {column}={expected}")

        rows: list[dict[str, Any]] = []
        for record in raw.loc[raw["value"].notna(), list(RAW_COLUMNS)].itertuples(index=False):
            issue = pd.Timestamp(record.issue_date)
            target = pd.Timestamp(record.target_month)
            lead = int(record.leadtime_month)
            if issue != issue.normalize().replace(day=1) or issue < FIRST_ISSUE:
                raise features.FeatureError(
                    f"{NAME}: issue_date {issue} is not the first of a month from 1981"
                )
            if lead != record.leadtime_month or lead not in LEADS:
                raise features.FeatureError(f"{NAME}: bad leadtime_month {record.leadtime_month}")
            if target != issue + pd.DateOffset(months=lead - 1):
                raise features.FeatureError(
                    f"{NAME}: target_month {target.date()} does not match issue "
                    f"{issue.date()} at leadtime_month {lead} (lead 1 is the issue month)"
                )
            if record.variable not in BOX_VARIABLES.get(record.box, ()):
                raise features.FeatureError(
                    f"{NAME}: unexpected {record.variable!r} over {record.box!r}"
                )
            stem, scale, offset = CONVERSIONS[record.variable]
            name = self.meta.feature(record.box, f"{stem}_lead{lead}m")
            value = float(record.value) * scale + offset
            available = release_date(issue)
            for week in pd.date_range(target, target + pd.offsets.MonthEnd(0), freq="W-SUN"):
                rows.append(
                    {
                        "week_start": week,
                        "feature": name,
                        "value": value,
                        "available_at": available,
                    }
                )

        frame = pd.DataFrame(rows, columns=list(features.FEATURE_COLUMNS))
        return features.validate_features(frame, source=NAME)


SOURCE = CdsSeasonal(
    meta=features.SourceMeta(
        name=NAME,
        url=f"https://cds.climate.copernicus.eu/datasets/{DATASET}",
        licence=(
            "CC-BY 4.0 (ECMWF contribution; non-European centres, not used here, carry an "
            "additional licence). Credit the Copernicus Climate Change Service."
        ),
        cadence="monthly",
        publication=(
            "One run a month, nominally initialised on the 1st. available_at is the release "
            "day, not the 1st: the 6th (12 UTC) from March 2023 (CDS dataset page and ECMWF "
            "forum announcement), the 13th before that (ECMWF system description, seen only "
            "as a search-result excerpt; also the later, cautious choice). Delays past the "
            "scheduled day are not modelled. SEAS5 system 51 became operational in November "
            "2022: every earlier issue, including the 1981-2016 reforecasts, was NOT "
            "published at the time and is stamped as if it had been operational. That is a "
            "residual leak: the model and its initial conditions benefit from hindsight. "
            "Reforecasts also have a smaller ensemble than real-time runs, so their means "
            "are noisier."
        ),
        lead=(
            "leadtime_month 1-6, where 1 is the issue month; up to about six months ahead. "
            "Each lead is a separate feature, repeated on every Sunday of its target month."
        ),
        geographies=("panama_watershed", "nino34"),
        variables=tuple(
            f"{stem}_lead{lead}m" for stem, _, _ in CONVERSIONS.values() for lead in LEADS
        ),
        notes=(
            "BLOCKED: fetch cannot decode GRIB without cfgrib/eccodes; to_features is tested "
            "only on a hand-built payload."
        ),
        extras={"originating_centre": CENTRE, "system": SYSTEM},
    )
)
