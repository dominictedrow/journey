"""Economic covariates: EIA oil prices and STEO, NY Fed GSCPI, GPR, TPU and the OECD CLI.

Six sub-sources, six publication stories. They share one long raw frame
(:data:`RAW_COLUMNS`: ``subsource, series, date, value, vintage``) and nothing else:
:func:`to_features` applies a different, stated availability rule to each. No FRED (D-008).

What a reader of a backtest has to know
---------------------------------------
*   **GSCPI is the only series here that is point in time.** The NY Fed CSV carries one
    column per monthly release, so each reference month takes the value from the *first*
    release that printed it, dated to that release. The index was first released in
    January 2022, so every earlier month is available then and not before.
*   **The CLI, GPR, TPU and the spot prices are current vintage** stamped with an assumed
    first-release date. That is a residual leak. It is largest for the CLI, which is
    smoothed by a filter and re-estimated at every release.
*   **STEO is dated to the day we retrieved it**, not to the day EIA issued it. The API
    carries no issue date, and the retrieval day is never earlier than the issue. So a
    backtest of past origins gets no STEO at all until snapshots have accumulated.
    ``backtest.assert_features_usable`` refuses a feature that no origin can reach, so
    drop the STEO rows from a historical run that ends before the first snapshot.

GPR is read from the Stata file the authors publish next to the ``.xls`` (``xlrd`` is not a
dependency, D-027). A sub-source that fails to fetch is warned about and left out; the
others are still returned.
"""

from __future__ import annotations

import os
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
from pandas.tseries.offsets import CustomBusinessDay

from chokepoint import features, fetch
from chokepoint.fetch import FetchError

__all__ = ["RAW_COLUMNS", "SOURCE", "EconomicSource"]

NAME = "economic"
RAW_COLUMNS = ("subsource", "series", "date", "value", "vintage")

EIA_SPOT_URL = "https://api.eia.gov/v2/petroleum/pri/spt/data/"
EIA_STEO_URL = "https://api.eia.gov/v2/steo/data/"
GSCPI_URL = (
    "https://www.newyorkfed.org/medialibrary/research/interactives/data/gscpi/"
    "gscpi_interactive_data.csv"
)
GPR_URL = "https://www.matteoiacoviello.com/gpr_files/data_gpr_daily_recent.dta"
TPU_URL = "https://www.policyuncertainty.com/media/All_Daily_TPU_Data.csv"
CLI_URL = (
    "https://sdmx.oecd.org/public/rest/data/OECD.SDD.STES,DSD_STES@DF_CLI,/"
    "USA+CHN+G4E+A5M+G20.M.LI...AA...H?startPeriod={start}&format=csvfile"
)

# --------------------------------------------------------------------------------------
# Series: upstream id -> (geography, variable)
# --------------------------------------------------------------------------------------

SPOT_SERIES = {
    "RBRTE": ("global", "brent_usd_bbl"),
    "RWTC": ("us", "wti_usd_bbl"),
    "EER_EPD2DXL0_PF4_Y35NY_DPG": ("us", "diesel_nyh_usd_gal"),
    "EER_EPJK_PF4_RGC_DPG": ("us", "jet_usgc_usd_gal"),
}
STEO_SERIES = {
    "BREPUUS": ("global", "brent_fcst_usd_bbl"),
    "WTIPUUS": ("us", "wti_fcst_usd_bbl"),
    "PAPR_WORLD": ("global", "oil_production_fcst_mbd"),
    "PATC_WORLD": ("global", "oil_consumption_fcst_mbd"),
    "PATC_CH": ("china", "oil_consumption_fcst_mbd"),
}
GPR_SERIES = {
    "GPRD": ("global", "gpr_index"),
    "GPRD_ACT": ("global", "gpr_acts"),
    "GPRD_THREAT": ("global", "gpr_threats"),
}
TPU_SERIES = {"daily_tpu_index": ("us", "trade_policy_uncertainty")}
# G4E is Germany, France, Italy and the UK; A5M is China, India, Indonesia, Japan and Korea.
CLI_SERIES = {
    "USA": ("us", "cli"),
    "CHN": ("china", "cli"),
    "G4E": ("europe", "cli"),
    "A5M": ("asia", "cli"),
    "G20": ("global", "cli"),
}

# --------------------------------------------------------------------------------------
# Publication lags
# --------------------------------------------------------------------------------------

#: Days from the Saturday that ends the week. Assumption: EIA refreshes the spot table
#: weekly, normally Wednesday (+4); Thursday covers a holiday week.
SPOT_LAG_DAYS = 5
#: The authors' page: daily data "updated every Monday", or later after a holiday. Tuesday.
GPR_LAG_DAYS = 3
#: Assumption. One observation showed next-day posting; no schedule is documented.
TPU_LAG_DAYS = 7
#: A trading week has 5 days, 4 with a holiday, 3 around Christmas.
SPOT_MIN_DAYS = 3
#: The NY Fed page: "10:00 a.m. on the fourth business day of each month".
GSCPI_BUSINESS_DAY = 4
#: Assumption: reference month M is taken as public on the 15th of month M+2.
CLI_MONTHS_AFTER, CLI_DAY = 2, 15
#: Forecast leads emitted, in months after the month of retrieval. Lead 0 is that month.
STEO_MAX_LEAD = 6

_META = features.SourceMeta(
    name=NAME,
    url="https://www.eia.gov/opendata/",
    licence=(
        "EIA: US government public domain. NY Fed, Caldara-Iacoviello (GPR), Baker-Bloom-Davis "
        "(TPU) and OECD: cite the authors; fetched at run time and never committed (D-008)."
    ),
    cadence="daily (spot, GPR, TPU) and monthly (STEO, GSCPI, CLI), aggregated to Sunday weeks",
    publication=(
        f"Spot: weekly mean, available {SPOT_LAG_DAYS} days after the week's Saturday "
        "(assumed weekly Wednesday release plus a holiday day); current vintage. "
        f"GPR: {GPR_LAG_DAYS} days after Saturday (documented Monday update, later on "
        "holidays); current vintage, and whether updates were weekly in earlier years is "
        f"unverified. TPU: {TPU_LAG_DAYS} days after Saturday (assumed); current vintage. "
        f"GSCPI: first-release value, on US business day {GSCPI_BUSINESS_DAY} of the release "
        "month; history before the January 2022 launch is available from then. "
        f"CLI: day {CLI_DAY} of month M+{CLI_MONTHS_AFTER} (assumed); CURRENT VINTAGE stamped "
        "with that date, a residual revision leak. STEO: the retrieval date, never earlier "
        "than the issue date; only the current vintage is served."
    ),
    lead=(
        f"STEO only: forecasts 0-{STEO_MAX_LEAD} months ahead, lead in the variable name. "
        "All other series have no lead."
    ),
    geographies=("global", "us", "china", "europe", "asia"),
    variables=tuple(
        dict.fromkeys(
            [v for _, v in SPOT_SERIES.values()]
            + [f"{v}_lead{k}m" for _, v in STEO_SERIES.values() for k in range(STEO_MAX_LEAD + 1)]
            + [v for _, v in GPR_SERIES.values()]
            + [v for _, v in TPU_SERIES.values()]
            + ["gscpi", "cli"]
        )
    ),
    extras={
        "publication": {
            "eia_spot": f"Saturday + {SPOT_LAG_DAYS} days (assumption)",
            "steo": "retrieval date (conservative)",
            "gscpi": f"first vintage, business day {GSCPI_BUSINESS_DAY} (documented)",
            "gpr": f"Saturday + {GPR_LAG_DAYS} days (documented Monday update)",
            "tpu": f"Saturday + {TPU_LAG_DAYS} days (assumption)",
            "oecd_cli": f"M+{CLI_MONTHS_AFTER} day {CLI_DAY} (assumption, revised series)",
        }
    },
)


# --------------------------------------------------------------------------------------
# Parsers: one upstream shape -> RAW_COLUMNS
# --------------------------------------------------------------------------------------


def _raw(subsource: str, series: Any, dates: Any, values: Any, vintage: Any = pd.NaT):
    frame = pd.DataFrame({"series": series, "date": dates, "value": values})
    frame.insert(0, "subsource", subsource)
    frame["vintage"] = vintage
    frame["date"] = pd.to_datetime(frame["date"]).astype("datetime64[ns]")
    frame["vintage"] = pd.to_datetime(frame["vintage"]).astype("datetime64[ns]")
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    return frame.dropna(subset=["date", "value"]).loc[:, list(RAW_COLUMNS)].reset_index(drop=True)


def parse_eia_spot(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """``response.data`` rows of the spot route: ``period``, ``series``, ``value``."""
    table = pd.DataFrame(rows)
    return _raw("eia_spot", table["series"], table["period"], table["value"])


def parse_steo(rows: list[dict[str, Any]], *, retrieved: date) -> pd.DataFrame:
    """``response.data`` rows of the STEO route: ``period`` (YYYY-MM), ``seriesId``, ``value``."""
    table = pd.DataFrame(rows)
    months = pd.to_datetime(table["period"], format="%Y-%m")
    return _raw("steo", table["seriesId"], months, table["value"], pd.Timestamp(retrieved))


def parse_gscpi(path: Path) -> pd.DataFrame:
    """Month-end rows by one column per release; ``#N/A`` where a release has no value."""
    table = pd.read_csv(path, na_values=["#N/A"])
    table["Date"] = pd.to_datetime(table["Date"], format="%d-%b-%y", errors="coerce")
    table = table.dropna(subset=["Date"])
    columns = [c for c in table.columns if c != "Date" and not str(c).startswith("Unnamed")]
    long = table.melt(id_vars="Date", value_vars=columns, var_name="release", value_name="v")
    release = pd.to_datetime(long["release"], format="%m/%d/%Y")
    return _raw("gscpi", "gscpi", long["Date"], long["v"], release)


def _melt_daily(subsource: str, table: pd.DataFrame, series: dict) -> pd.DataFrame:
    long = table.melt(id_vars="date", value_vars=list(series), var_name="series", value_name="v")
    return _raw(subsource, long["series"], long["date"], long["v"])


def parse_gpr(path: Path) -> pd.DataFrame:
    """The Stata file: ``date``, ``GPRD``, ``GPRD_ACT``, ``GPRD_THREAT`` among others."""
    return _melt_daily("gpr", pd.read_stata(path), GPR_SERIES)


def parse_tpu(path: Path) -> pd.DataFrame:
    """``day,month,year,daily_tpu_index``."""
    table = pd.read_csv(path).dropna(subset=["day", "month", "year"])
    table["date"] = pd.to_datetime(table[["year", "month", "day"]].astype(int))
    return _melt_daily("tpu", table, TPU_SERIES)


def parse_cli(path: Path) -> pd.DataFrame:
    """SDMX CSV: ``REF_AREA``, ``TIME_PERIOD`` (YYYY-MM), ``OBS_VALUE``."""
    table = pd.read_csv(path)
    months = pd.to_datetime(table["TIME_PERIOD"], format="%Y-%m")
    return _raw("oecd_cli", table["REF_AREA"], months, table["OBS_VALUE"])


# --------------------------------------------------------------------------------------
# Availability
# --------------------------------------------------------------------------------------


def _block(weeks: Any, place: tuple[str, str], values: Any, available: Any) -> pd.DataFrame:
    geography, variable = place
    return pd.DataFrame(
        {
            "week_start": weeks,
            "feature": features.feature_name(NAME, geography, variable),
            "value": values,
            "available_at": available,
        }
    )


def _daily_blocks(
    raw: pd.DataFrame, series: dict, *, lag_days: int, min_days: int
) -> list[pd.DataFrame]:
    blocks = []
    for key, place in series.items():
        daily = raw.loc[raw["series"] == key].drop_duplicates("date")
        if daily.empty:
            continue
        weekly = features.weekly_from_daily(
            daily, value_columns=["value"], available_lag_days=lag_days, min_days=min_days
        )
        blocks.append(_block(weekly["week_start"], place, weekly["value"], weekly["available_at"]))
    return blocks


def _sundays(month: pd.Timestamp) -> pd.DatetimeIndex:
    """Every Sunday week_start that falls inside ``month``."""
    first = month.to_period("M").start_time
    return pd.date_range(first, first + pd.offsets.MonthEnd(0), freq="W-SUN")


def _monthly_block(records: list[tuple], place: tuple[str, str]) -> pd.DataFrame:
    """``(reference month, value, available_at)`` -> one row per Sunday of that month."""
    rows = [(week, value, when) for month, value, when in records for week in _sundays(month)]
    weeks, values, available = zip(*rows, strict=True)
    return _block(list(weeks), place, list(values), list(available))


def _gscpi_release_day(release_month: pd.Timestamp) -> pd.Timestamp:
    business = CustomBusinessDay(calendar=USFederalHolidayCalendar())
    first = release_month.to_period("M").start_time
    return pd.date_range(first, periods=GSCPI_BUSINESS_DAY, freq=business)[-1]


def _gscpi_blocks(raw: pd.DataFrame) -> list[pd.DataFrame]:
    if raw.empty:
        return []
    first = raw.sort_values(["date", "vintage"]).drop_duplicates("date", keep="first")
    records = [
        (row.date, row.value, _gscpi_release_day(row.vintage)) for row in first.itertuples()
    ]
    return [_monthly_block(records, ("global", "gscpi"))]


def _cli_blocks(raw: pd.DataFrame) -> list[pd.DataFrame]:
    blocks = []
    for key, place in CLI_SERIES.items():
        series = raw.loc[raw["series"] == key].drop_duplicates("date")
        records = [
            (
                row.date,
                row.value,
                row.date.to_period("M").start_time
                + pd.DateOffset(months=CLI_MONTHS_AFTER, days=CLI_DAY - 1),
            )
            for row in series.itertuples()
        ]
        if records:
            blocks.append(_monthly_block(records, place))
    return blocks


def _steo_blocks(raw: pd.DataFrame) -> list[pd.DataFrame]:
    if raw.empty:
        return []
    if raw["vintage"].isna().any():
        raise features.FeatureError("economic: a STEO row without a retrieval date")
    table = raw.assign(issue=raw["vintage"].dt.to_period("M"))
    table["lead"] = (table["date"].dt.year - table["issue"].dt.year) * 12 + (
        table["date"].dt.month - table["issue"].dt.month
    )
    table = table.loc[table["lead"].between(0, STEO_MAX_LEAD)]
    # Several snapshots in one month would collide on (lead, target month). Keep the first
    # one retrieved: its value and its date belong together.
    table = table.sort_values("vintage").drop_duplicates(["series", "date", "lead"], keep="first")
    blocks = []
    for (key, lead), group in table.groupby(["series", "lead"]):
        if key not in STEO_SERIES:
            continue
        geography, variable = STEO_SERIES[key]
        records = [(row.date, row.value, row.vintage) for row in group.itertuples()]
        blocks.append(_monthly_block(records, (geography, f"{variable}_lead{int(lead)}m")))
    return blocks


# --------------------------------------------------------------------------------------
# Source
# --------------------------------------------------------------------------------------


def _eia_rows(
    url: str,
    facet: str,
    series: dict,
    extra: dict[str, Any],
    client: httpx.Client | None,
) -> list[dict[str, Any]]:
    """Every row of one EIA v2 query. The key is kept out of any error message."""
    key = os.environ.get("EIA_API_KEY")
    if not key:
        raise FetchError("EIA_API_KEY is not set")
    params = {
        "api_key": key,
        "data[0]": "value",
        f"facets[{facet}][]": list(series),
        "sort[0][column]": "period",
        "sort[1][column]": facet,
        "length": 5000,
        **extra,
    }
    rows: list[dict[str, Any]] = []
    for _ in range(20):
        try:
            body = fetch.get_json(url, {**params, "offset": len(rows)}, client=client, retries=3)
        except FetchError as exc:
            raise FetchError(str(exc).replace(key, "***")) from None
        page = body["response"]["data"]
        rows.extend(page)
        total = int(body["response"]["total"])
        if len(rows) >= total:
            return rows
        if not page:
            break
    raise FetchError(f"EIA returned {len(rows)} rows of a longer result from {url}")


def _download(url: str, stem: str, suffix: str) -> Path:
    # Dated by the real day, so a cached copy is never archived under a later date.
    today = datetime.now(UTC).date().isoformat()
    return fetch.fetch_file(url, source=NAME, fname=f"{stem}_{today}.{suffix}")


@dataclass(frozen=True)
class EconomicSource:
    """:class:`chokepoint.features.CovariateSource` for the economic covariates."""

    meta: features.SourceMeta = _META

    def fetch(
        self,
        *,
        start: date,
        end: date,
        snapshot_date: date | None = None,
        client: httpx.Client | None = None,
    ) -> pd.DataFrame:
        """Pull all six sub-sources, keep those that answer, and snapshot the result.

        ``client`` is used for the EIA API; the file downloads go through ``pooch``. STEO is
        not trimmed to ``end`` (it is a forecast) and is also snapshotted on its own, so a
        later run that loses EIA cannot overwrite the day's archived vintage.
        """
        window = {"start": start.isoformat(), "end": end.isoformat()}
        pulls: dict[str, Callable[[], pd.DataFrame]] = {
            "eia_spot": lambda: parse_eia_spot(
                _eia_rows(
                    EIA_SPOT_URL,
                    "series",
                    SPOT_SERIES,
                    {"frequency": "daily", **window},
                    client,
                )
            ),
            "steo": lambda: parse_steo(
                _eia_rows(
                    EIA_STEO_URL,
                    "seriesId",
                    STEO_SERIES,
                    {"frequency": "monthly", "start": f"{datetime.now(UTC):%Y-%m}"},
                    client,
                ),
                retrieved=datetime.now(UTC).date(),
            ),
            "gscpi": lambda: parse_gscpi(_download(GSCPI_URL, "gscpi", "csv")),
            "gpr": lambda: parse_gpr(_download(GPR_URL, "gpr_daily", "dta")),
            "tpu": lambda: parse_tpu(_download(TPU_URL, "tpu_daily", "csv")),
            "oecd_cli": lambda: parse_cli(
                _download(CLI_URL.format(start=f"{start:%Y-%m}"), f"cli_{start:%Y%m}", "csv")
            ),
        }
        frames: dict[str, pd.DataFrame] = {}
        failed: list[str] = []
        for name, pull in pulls.items():
            try:
                frame = pull()
                if name != "steo":
                    inside = frame["date"].between(pd.Timestamp(start), pd.Timestamp(end))
                    frame = frame.loc[inside]
                if frame.empty:
                    raise FetchError("no rows")
                frames[name] = frame
            except (FetchError, httpx.HTTPError, OSError, ValueError, KeyError) as exc:
                failed.append(name)
                warnings.warn(f"economic: {name} skipped: {exc}", stacklevel=2)
        if not frames:
            raise FetchError(f"economic: every sub-source failed: {failed}")

        raw = pd.concat(frames.values(), ignore_index=True)
        archives = [(NAME, raw)]
        if "steo" in frames:
            archives.append((f"{NAME}_steo", frames["steo"]))
        for source, frame in archives:
            fetch.write_snapshot(
                frame,
                source=source,
                sort_by=["subsource", "series", "date", "vintage"],
                url=self.meta.url,
                snapshot_date=snapshot_date,
                note=f"missing sub-sources: {', '.join(failed)}" if failed else "",
            )
        return raw

    def to_features(self, raw: pd.DataFrame) -> pd.DataFrame:
        """Pure. Each sub-source's availability rule is applied here and nowhere else."""
        missing = [column for column in RAW_COLUMNS if column not in raw.columns]
        if missing:
            raise features.FeatureError(f"economic: raw frame is missing {missing}")
        part = {
            name: raw.loc[raw["subsource"] == name]
            for name in ("eia_spot", "steo", "gscpi", "gpr", "tpu", "oecd_cli")
        }
        blocks = [
            *_daily_blocks(
                part["eia_spot"], SPOT_SERIES, lag_days=SPOT_LAG_DAYS, min_days=SPOT_MIN_DAYS
            ),
            *_daily_blocks(part["gpr"], GPR_SERIES, lag_days=GPR_LAG_DAYS, min_days=7),
            *_daily_blocks(part["tpu"], TPU_SERIES, lag_days=TPU_LAG_DAYS, min_days=7),
            *_gscpi_blocks(part["gscpi"]),
            *_cli_blocks(part["oecd_cli"]),
            *_steo_blocks(part["steo"]),
        ]
        if not blocks:
            blocks = [pd.DataFrame({column: [] for column in features.FEATURE_COLUMNS})]
        return features.validate_features(pd.concat(blocks, ignore_index=True), source=NAME)


SOURCE = EconomicSource()
