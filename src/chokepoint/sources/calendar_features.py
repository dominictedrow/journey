"""Calendar covariates: Chinese holidays, Ramadan and US grain marketing years.

Not :mod:`chokepoint.calendar`, which is week handling.

Features
--------
``calendar_features.china.holiday_days``
    Days of the week (0-7) the State Council notices mark as off (``isOffDay: true``).
``calendar_features.china.makeup_workdays``
    Saturdays and Sundays (0-2) the notices turn into working days. A separate variable:
    a make-up weekend is front-loading ahead of a holiday, not a smaller holiday. Weeks
    are Sunday-anchored (D-022), so a Sunday make-up day and the following Saturday one
    are counted in the same row. Weekday ``isOffDay: false`` entries (2020-02-03, the
    return to work) are not make-up days and are not counted.
``calendar_features.middle_east.ramadan_days``
    Days of the week (0-7) inside Ramadan.
``calendar_features.us_gulf.wheat_marketing_year_elapsed`` and
``calendar_features.us_gulf.corn_soybean_marketing_year_elapsed``
    Fraction [0, 1) of the USDA FAS marketing year elapsed at the week's Wednesday. FAS
    gives a start and end day and no harvest sub-window, so none is invented here. Corn
    and soybeans share one boundary and get one feature. No export volumes are read.

A covered week with no holiday is an observation of 0 and is emitted. A week with any day
outside coverage gets no row.

When each value was available
-----------------------------
**China.** The date of the notice, read from the ``papers`` URLs holiday-cn cites:

*   ``/2018-12/06/`` gives that day; ``/202611/``, which carries no day, is read as the
    **last** day of the month (assumption, deliberately late).
*   Where the URL date falls *after* the first day the file lists, it is a gov.cn
    re-upload and not the issue date (2007, 2008, 2014). **Assumed**: 31 December of the
    previous year, later than the real November/December issue.
*   Mid-year amendments (:data:`AMENDED_DAYS`: 2015, 2019, 2020) stamp the weeks they
    changed with the amendment's date. The files hold only the final schedule, so such a
    week has **no row** before the amendment; the originally announced value is lost
    rather than reconstructed. Every other week of the year keeps the original date.
*   A year citing an amendment that :data:`AMENDED_DAYS` does not know has all its weeks
    stamped with the latest paper, until someone lists the days.

A week needs every notice that covers one of its days or lists one, and takes the latest.

**Ramadan and marketing years.** Both are computable or fixed years ahead, but neither
source states a publication date. **Assumed**: 1 December of the year before the week's
``week_start``, which is later than the truth.

Ramadan uses aladhan's Umm al-Qura method (``UAQ``), computed in advance, and not its
default (``HJCoSA``), which follows the Saudi judiciary's announcements and so may embed
moon sightings made the day before. The civil calendar can differ from the sighted month
by a day or two.

The FAS boundaries are today's lookup applied to every year. A boundary FAS had changed
in the past would be a residual error that nothing here can see.
"""

from __future__ import annotations

import json
import re
import ssl
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any

import httpx
import pandas as pd

from chokepoint import features, fetch

__all__ = ["AMENDED_DAYS", "SOURCE", "CalendarSource", "raw_from_payloads"]

NAME = "calendar_features"
HOLIDAY_URL = "https://raw.githubusercontent.com/NateScarlet/holiday-cn/master/{year}.json"
RAMADAN_URL = "https://api.aladhan.com/v1/hToGCalendar/9/{hijri_year}?calendarMethod=UAQ"
FAS_URL = "https://esrqs.fas.usda.gov/api/lookups/Commodities"
FIRST_HOLIDAY_YEAR = 2007

RAW_COLUMNS = ["kind", "year", "date", "end_date", "name", "code", "is_off_day", "papers"]

#: Amendment date -> the days whose status it changed. The holiday-cn files merge the
#: amendment into the year and do not say which days moved, so they are listed by hand.
AMENDED_DAYS: dict[str, tuple[str, ...]] = {
    # 70th anniversary of victory: 3-5 September off, 6 September worked.
    "2015-05-13": ("2015-09-03", "2015-09-04", "2015-09-05", "2015-09-06"),
    # Labour Day widened from one day to four, with two make-up days.
    "2019-03-22": ("2019-04-28", "2019-05-02", "2019-05-03", "2019-05-04", "2019-05-05"),
    # Spring Festival extension; 1 February stops being a make-up day.
    "2020-01-27": ("2020-01-31", "2020-02-01", "2020-02-02", "2020-02-03"),
}

#: FAS commodity codes: ALL WHEAT, CORN - UNMILLED, SOYBEANS.
WHEAT_CODE, CORN_CODE, SOYBEAN_CODE = 107, 401, 801

_PAPER_DAY = re.compile(r"/(\d{4})-(\d{2})/(\d{2})/")
_PAPER_MONTH = re.compile(r"/(\d{4})(\d{2})/content")


# --------------------------------------------------------------------------------------
# Payloads to raw
# --------------------------------------------------------------------------------------


def raw_from_payloads(
    *,
    holidays: Mapping[int, Mapping[str, Any]],
    ramadan: Mapping[int, Mapping[str, Any]],
    commodities: Sequence[Mapping[str, Any]],
    start: date,
    end: date,
) -> pd.DataFrame:
    """Flatten the three services' JSON into one long raw frame.

    ``start`` and ``end`` bound Ramadan and marketing-year coverage by whole years, so the
    caller must have supplied every Ramadan falling in them. China's coverage is the set
    of years in ``holidays``.
    """
    rows: list[dict[str, Any]] = []
    for year, payload in holidays.items():
        rows.append(
            {
                "kind": "cn_notice",
                "year": year,
                "date": date(year, 1, 1),
                "papers": " ".join(payload["papers"]),
            }
        )
        rows.extend(
            {
                "kind": "cn_day",
                "year": year,
                "date": day["date"],
                "name": day["name"],
                "is_off_day": day["isOffDay"],
            }
            for day in payload["days"]
        )
    for hijri_year, payload in ramadan.items():
        days = [
            datetime.strptime(item["gregorian"]["date"], "%d-%m-%Y").date()
            for item in payload["data"]
        ]
        rows.append(
            {
                "kind": "ramadan",
                "year": hijri_year,
                "date": min(days),
                "end_date": max(days),
            }
        )
    wanted = {WHEAT_CODE, CORN_CODE, SOYBEAN_CODE}
    rows.extend(
        {
            "kind": "fas",
            "date": item["myStartDate"][:10],
            "end_date": item["myEndDate"][:10],
            "name": item["commodityName"],
            "code": item["commodityCode"],
        }
        for item in commodities
        if item["commodityCode"] in wanted
    )
    rows.append(
        {
            "kind": "coverage",
            "date": date(start.year, 1, 1),
            "end_date": date(end.year, 12, 31),
        }
    )

    raw = pd.DataFrame(rows).reindex(columns=RAW_COLUMNS)
    raw["date"] = pd.to_datetime(raw["date"])
    raw["end_date"] = pd.to_datetime(raw["end_date"])
    raw["year"] = raw["year"].astype("Int64")
    raw["code"] = raw["code"].astype("Int64")
    raw["is_off_day"] = raw["is_off_day"].astype("boolean")
    raw["name"] = raw["name"].astype("string")
    raw["papers"] = raw["papers"].astype("string")
    return raw


# --------------------------------------------------------------------------------------
# China
# --------------------------------------------------------------------------------------


def _paper_date(url: str) -> pd.Timestamp:
    if match := _PAPER_DAY.search(url):
        return pd.Timestamp("-".join(match.groups()))
    if match := _PAPER_MONTH.search(url):
        year, month = map(int, match.groups())
        return pd.Timestamp(year, month, 1) + pd.offsets.MonthEnd(0)
    raise features.FeatureError(f"no publication date can be read from the notice URL {url!r}")


def _notice_dates(
    year: int, papers: Sequence[str], first_listed: pd.Timestamp
) -> tuple[pd.Timestamp, list[pd.Timestamp]]:
    """``(date the year's schedule was known, amendment dates not in AMENDED_DAYS)``."""
    if not papers:
        raise features.FeatureError(f"holiday-cn {year} cites no notice, so it has no date")
    dates = sorted(_paper_date(url) for url in papers)
    original = dates[0]
    if original > first_listed:
        original = pd.Timestamp(year - 1, 12, 31)
    unknown = [d for d in dates[1:] if d.strftime("%Y-%m-%d") not in AMENDED_DAYS]
    return original, unknown


def _china(raw: pd.DataFrame, weeks: pd.DatetimeIndex) -> pd.DataFrame:
    notices = raw.loc[raw["kind"] == "cn_notice"]
    days = raw.loc[raw["kind"] == "cn_day"]

    published: dict[int, pd.Timestamp] = {}
    last_year = (weeks.max() + pd.Timedelta(days=6)).year if len(weeks) else None
    for row in notices.itertuples():
        year = int(row.year)
        papers = row.papers if isinstance(row.papers, str) else ""
        if not papers.split() and last_year is not None and year > last_year:
            # A schedule listed ahead of its notice (holiday-cn carried 2028 on 2027-01-01)
            # describes no requested week, so it is skipped. A year that a requested week
            # falls in still raises in _notice_dates: it would have no publication date.
            continue
        listed = days.loc[days["year"] == year, "date"]
        first = listed.min() if len(listed) else pd.Timestamp(year, 1, 1)
        original, unknown = _notice_dates(year, papers.split(), first)
        published[year] = max([original, *unknown])

    off = set(days.loc[days["is_off_day"].fillna(False), "date"])
    worked = set(days.loc[~days["is_off_day"].fillna(True), "date"])
    listed_in: dict[pd.Timestamp, set[int]] = {}
    for row in days.itertuples():
        listed_in.setdefault(row.date, set()).add(int(row.year))
    amended = {
        pd.Timestamp(day): pd.Timestamp(when)
        for when, changed in AMENDED_DAYS.items()
        for day in changed
    }

    out = []
    for week in weeks:
        span = pd.date_range(week, periods=7)
        if not {d.year for d in span} <= published.keys():
            continue
        years = {d.year for d in span}.union(*(listed_in.get(d, set()) for d in span))
        available = max(
            [published[y] for y in years] + [amended[d] for d in span if d in amended]
        )
        out.append(
            {
                "week_start": week,
                "available_at": available,
                "holiday_days": sum(d in off for d in span),
                "makeup_workdays": sum(d in worked and d.day_of_week >= 5 for d in span),
            }
        )
    return pd.DataFrame(
        out, columns=["week_start", "available_at", "holiday_days", "makeup_workdays"]
    )


# --------------------------------------------------------------------------------------
# Ramadan and marketing years
# --------------------------------------------------------------------------------------


def _assumed_publication(weeks: pd.DatetimeIndex) -> list[pd.Timestamp]:
    """1 December of the year before each week (assumption; see the module docstring)."""
    return [pd.Timestamp(week.year - 1, 12, 1) for week in weeks]


def _ramadan(raw: pd.DataFrame, weeks: pd.DatetimeIndex) -> pd.DataFrame:
    months = raw.loc[raw["kind"] == "ramadan"]
    inside = {d for row in months.itertuples() for d in pd.date_range(row.date, row.end_date)}
    return pd.DataFrame(
        {
            "week_start": weeks,
            "available_at": _assumed_publication(weeks),
            "ramadan_days": [sum(d in inside for d in pd.date_range(w, periods=7)) for w in weeks],
        }
    )


def _elapsed(day: pd.Timestamp, month: int, first_day: int) -> float:
    begin = pd.Timestamp(day.year, month, first_day)
    if begin > day:
        begin = pd.Timestamp(day.year - 1, month, first_day)
    length = (begin + pd.DateOffset(years=1) - begin).days
    return (day - begin).days / length


def _marketing_years(raw: pd.DataFrame, weeks: pd.DatetimeIndex) -> pd.DataFrame:
    rows = raw.loc[raw["kind"] == "fas"]
    starts = {int(row.code): row.date for row in rows.itertuples()}
    missing = {WHEAT_CODE, CORN_CODE, SOYBEAN_CODE} - starts.keys()
    if missing:
        raise features.FeatureError(f"FAS lookup lacks commodity codes {sorted(missing)}")
    corn, soy = starts[CORN_CODE], starts[SOYBEAN_CODE]
    if (corn.month, corn.day) != (soy.month, soy.day):
        raise features.FeatureError(
            "FAS now starts the corn and soybean marketing years on different days; "
            "they need two features"
        )
    wednesdays = weeks + pd.Timedelta(days=3)
    wheat = starts[WHEAT_CODE]
    return pd.DataFrame(
        {
            "week_start": weeks,
            "available_at": _assumed_publication(weeks),
            "wheat": [_elapsed(d, wheat.month, wheat.day) for d in wednesdays],
            "corn_soybean": [_elapsed(d, corn.month, corn.day) for d in wednesdays],
        }
    )


# --------------------------------------------------------------------------------------
# FAS transport
# --------------------------------------------------------------------------------------


def _fas_client() -> httpx.Client:
    """A client that verifies FAS against the operating system's trust store.

    esrqs.fas.usda.gov sends its leaf certificate without the intermediate, so Python's
    CA bundle cannot build the chain while the OS verifier can. Verification stays on.
    ``truststore`` is not a declared dependency: without it the default verifier is used
    and the fetch fails loudly.
    """
    options: dict[str, Any] = {}
    try:
        import truststore
    except ImportError:
        pass
    else:
        options["verify"] = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    return httpx.Client(
        timeout=fetch.DEFAULT_TIMEOUT,
        headers={"User-Agent": fetch.USER_AGENT},
        follow_redirects=True,
        **options,
    )


# --------------------------------------------------------------------------------------
# The source
# --------------------------------------------------------------------------------------


META = features.SourceMeta(
    name=NAME,
    url=(
        "https://github.com/NateScarlet/holiday-cn ; https://api.aladhan.com ; "
        "https://apps.fas.usda.gov/esrqs/"
    ),
    licence=(
        "holiday-cn MIT (source: PRC State Council notices); aladhan free keyless API; "
        "USDA FAS US Government public domain"
    ),
    cadence="weekly rows from annual notices and fixed calendars",
    publication=(
        "china.holiday_days and china.makeup_workdays: date of the State Council notice "
        "from its gov.cn URL (month end where the URL has no day; assumed 31 December of "
        "the prior year for re-uploaded 2007, 2008 and 2014 notices); weeks changed by "
        "the 2015, 2019 and 2020 amendments carry the amendment date and have no earlier "
        "row. middle_east.ramadan_days: assumed 1 December of the prior year; Umm al-Qura "
        "civil calendar, which can differ from moon sighting by a day or two. "
        "us_gulf marketing-year features: assumed 1 December of the prior year; current "
        "FAS boundaries applied to all years."
    ),
    lead="known in advance: about one to thirteen months, shorter for amended weeks",
    geographies=("china", "middle_east", "us_gulf"),
    variables=(
        "holiday_days",
        "makeup_workdays",
        "ramadan_days",
        "wheat_marketing_year_elapsed",
        "corn_soybean_marketing_year_elapsed",
    ),
)


@dataclass(frozen=True)
class CalendarSource:
    meta: features.SourceMeta = META

    def fetch(
        self,
        *,
        start: date,
        end: date,
        snapshot_date: date | None = None,
        client: Any | None = None,
    ) -> pd.DataFrame:
        """Pull notices, Ramadan months and the FAS lookup, and snapshot them.

        One request per holiday year, one per uncached Ramadan and one for FAS. A Ramadan
        month under a computed calendar does not change, so it is cached for good; the
        other two can be amended and are fetched each time.
        """
        today = datetime.now(UTC).date()
        owned = client is None
        client = client or httpx.Client(
            timeout=fetch.DEFAULT_TIMEOUT,
            headers={"User-Agent": fetch.USER_AGENT},
            follow_redirects=True,
        )
        try:
            holidays: dict[int, Any] = {}
            # One year past `end`: its notice can re-designate late-December days.
            last = min(end.year + 1, today.year + 1)
            for year in range(max(start.year, FIRST_HOLIDAY_YEAR), last + 1):
                try:
                    holidays[year] = fetch.get_json(HOLIDAY_URL.format(year=year), client=client)
                except fetch.FetchError:
                    if year <= today.year:
                        raise
                    # Next year's notice is not out until about November.

            ramadan: dict[int, Any] = {}
            first_hijri = int((start.year - 622) * 33 / 32) - 1
            last_hijri = int((end.year + 1 - 622) * 33 / 32) + 1
            cache = fetch.CACHE_DIR / NAME
            cache.mkdir(parents=True, exist_ok=True)
            for hijri_year in range(first_hijri, last_hijri + 1):
                path = cache / f"ramadan_uaq_{hijri_year}.json"
                if path.is_file():
                    ramadan[hijri_year] = json.loads(path.read_text(encoding="utf-8"))
                    continue
                payload = fetch.get_json(RAMADAN_URL.format(hijri_year=hijri_year), client=client)
                path.write_text(json.dumps(payload), encoding="utf-8")
                ramadan[hijri_year] = payload
                fetch._sleep(fetch.PAGE_PAUSE_SECONDS)

            if owned:
                with _fas_client() as fas_client:
                    commodities = fetch.get_json(FAS_URL, client=fas_client)
            else:
                commodities = fetch.get_json(FAS_URL, client=client)
        finally:
            if owned:
                client.close()

        raw = raw_from_payloads(
            holidays=holidays,
            ramadan=ramadan,
            commodities=commodities,
            start=start,
            end=end,
        )
        fetch.write_snapshot(
            raw,
            source=NAME,
            sort_by=["kind", "date", "year", "code"],
            url=self.meta.url,
            snapshot_date=snapshot_date,
            note="holiday-cn notices, Umm al-Qura Ramadan months, FAS marketing years",
        )
        return raw

    def to_features(self, raw: pd.DataFrame) -> pd.DataFrame:
        coverage = raw.loc[raw["kind"] == "coverage"].iloc[0]
        # Sundays whose whole week lies inside coverage.
        weeks = pd.date_range(
            coverage["date"], coverage["end_date"] - pd.Timedelta(days=6), freq="W-SUN"
        )
        china_column = {name: name for name in ("holiday_days", "makeup_workdays")}
        blocks = [
            (_china(raw, weeks), "china", china_column),
            (_ramadan(raw, weeks), "middle_east", {"ramadan_days": "ramadan_days"}),
            (
                _marketing_years(raw, weeks),
                "us_gulf",
                {
                    "wheat": "wheat_marketing_year_elapsed",
                    "corn_soybean": "corn_soybean_marketing_year_elapsed",
                },
            ),
        ]
        melted = [
            features.as_feature_rows(
                wide, source=NAME, geography=geography, variables=variables
            )
            for wide, geography, variables in blocks
            if len(wide)
        ]
        return features.validate_features(pd.concat(melted, ignore_index=True), source=NAME)


SOURCE = CalendarSource()
