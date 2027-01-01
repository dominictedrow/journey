"""ENSO: the CPC Diagnostic Discussion archive, plus observed ONI and weekly SST.

Source: NOAA/NWS Climate Prediction Center (cpc.ncep.noaa.gov). US government work.

Why the Discussion is the feature and ONI is the contrast
---------------------------------------------------------
The monthly ENSO Diagnostic Discussion is what a forecaster actually had on the day: it
is dated, and an issued page is not recomputed when the SST record is. Observed ONI and
weekly SST are served as **current vintage only**. Their history is revised, and ONI's
climatological base period moves, so the value here for a past week is not the value
printed at the time. They carry ``current_vintage`` in their variable names so that nobody
reads them as point-in-time. Stamping them with a first-release date does not remove that
leak (see ``meta.publication``).

Variables (all ``enso.nino34.<variable>``)
------------------------------------------
``alert_el_nino``, ``alert_la_nina``
    The ``ENSO Alert System Status`` string, one level per event:
    0 = not stated for this event (including "Not Active"), 1 = Watch, 2 = Advisory.
    A combined status sets both: "El Nino Advisory / La Nina Watch" is (2, 1).
``alert_final``
    +1 = "Final El Nino Advisory", -1 = "Final La Nina Advisory", 0 = neither. A Final
    Advisory announces that the event has ended, so that event's level is 0.
``headline_prob_el_nino``, ``headline_prob_la_nina``, ``headline_prob_neutral``
    The **first** percentage in the Synopsis, in percent, filed under the state it refers
    to. Only one of the three exists for a given issue. A range ("50-60%") is its
    midpoint; "greater than 81%" is 81. The number is P(that state) **over whatever
    season, and at whatever strength, the sentence names**: the horizon is not fixed from
    issue to issue, and a strength-qualified probability is filed under its state.
``oni_current_vintage``
    Observed ONI, a 3-month centred running mean, placed on its centre month.
``weekly_sst_current_vintage``, ``weekly_ssta_current_vintage``
    Weekly Nino-3.4 SST and anomaly (1991-2020 base), degrees C.

A missing status or probability is **no row**, never zero. Issues before the alert system
existed have no status rows; issues before the Synopsis carried a number have no
probability rows. A status string outside the mapping raises, so that format drift is
loud. A percentage with no identifiable state gives no row.

CPC has moved its current discussions towards a relative ONI (RONI); ``oni.ascii.txt`` is
still the traditional ONI, so the two need not agree in recent years.
"""

from __future__ import annotations

import html
import re
import unicodedata
import warnings
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from urllib.parse import urljoin

import httpx
import pandas as pd

from chokepoint import features, fetch
from chokepoint.fetch import FetchError

__all__ = [
    "ARCHIVE_URL",
    "ONI_URL",
    "SOURCE",
    "WKSST_URL",
    "EnsoSource",
    "parse_alert_status",
    "parse_discussion",
    "parse_headline_probability",
]

_ROOT = "https://www.cpc.ncep.noaa.gov"
ARCHIVE_URL = f"{_ROOT}/products/expert_assessment/ENSO_DD_archive.php"
ONI_URL = f"{_ROOT}/data/indices/oni.ascii.txt"
WKSST_URL = f"{_ROOT}/data/indices/wksst9120.for"

GEOGRAPHY = "nino34"
RAW_COLUMNS = ("kind", "key", "date", "url", "text")

#: Assumed ONI release: this day of the month after the season's last month. The file's
#: Last-Modified read 3 Dec 2026 with SON 2026 as its last row; 10 is deliberately later.
ONI_RELEASE_DAY = 10
#: Weekly SST: days from the week's Sunday to the following Monday.
WKSST_LAG_DAYS = 8
#: A statement is carried until the next issue, and never for more than this many weeks.
MAX_STATEMENT_WEEKS = 5
#: A printed date further than this outside the issue's month is treated as a typo.
DATE_SLACK_DAYS = 7
PAUSE_SECONDS = 1.0
RETRIES = 4

_VARIABLES = (
    "alert_el_nino",
    "alert_la_nina",
    "alert_final",
    "headline_prob_el_nino",
    "headline_prob_la_nina",
    "headline_prob_neutral",
    "oni_current_vintage",
    "weekly_sst_current_vintage",
    "weekly_ssta_current_vintage",
)
_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
_SEASONS = ("DJF", "JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA", "JAS", "ASO", "SON", "OND", "NDJ")


# --------------------------------------------------------------------------------------
# Text
# --------------------------------------------------------------------------------------


def _plain(markup: str) -> str:
    """Tags out, entities decoded, "El Niño" (however mis-encoded) spelled "El Nino"."""
    text = re.sub(r"<[^>]*>", "", markup)
    text = unicodedata.normalize("NFKD", html.unescape(text))
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\bNi[^A-Za-z ]{1,3}o\b", "Nino", text)
    text = re.sub(r"\bNi[^A-Za-z ]{1,3}a\b", "Nina", text)
    return text.strip()


_VIEW_SOURCE_LINE = re.compile(r'(?is)<td class="line-content">(.*?)</td>')


def _unwrap_view_source(page: str) -> str:
    """The original HTML, if ``page`` is a browser view-source rendering of it.

    At least one archived discussion (March 2019) is served as a view-source dump: the
    page's own markup escaped inside ``<td class="line-content">`` cells. Parsed as it is,
    an escaped ``</font>`` reads as the alert status. The cells are joined, their wrapper
    tags dropped and the escaped markup decoded, which gives back the page as published.
    """
    if 'class="line-content"' not in page:
        return page
    lines = [re.sub(r"<[^>]*>", "", cell) for cell in _VIEW_SOURCE_LINE.findall(page)]
    return html.unescape("\n".join(lines))


def _strip_hidden(page: str) -> str:
    return re.sub(r"(?is)<!--.*?-->|<(script|style)\b.*?</\1>", " ", page)


def _decode(body: bytes) -> str:
    try:
        return body.decode("utf-8")
    except UnicodeDecodeError:
        return body.decode("cp1252", errors="replace")


# --------------------------------------------------------------------------------------
# The discussion
# --------------------------------------------------------------------------------------

_MONTH_NAME = (
    "(January|February|March|April|May|June|July|August|September|October|November|December)"
)
_DATE = re.compile(
    rf"\b(\d{{1,2}})\s+{_MONTH_NAME},?\s+(\d{{4}})|{_MONTH_NAME}\s+(\d{{1,2}}),?\s+(\d{{4}})"
)


def _issue_date(page: str) -> pd.Timestamp | None:
    text = _plain(page)
    start = text.lower().find("issued by")
    if start < 0:
        return None
    match = _DATE.search(text, start, start + 400)
    if match is None:
        return None
    day, month, year = match.group(1, 2, 3) if match.group(1) else match.group(5, 4, 6)
    return pd.Timestamp(year=int(year), month=_MONTHS.index(month[:3].lower()) + 1, day=int(day))


def parse_alert_status(status: str) -> dict[str, float]:
    """``'El Nino Advisory / La Nina Watch'`` -> the three ``alert_*`` values."""
    out = {"alert_el_nino": 0.0, "alert_la_nina": 0.0, "alert_final": 0.0}
    text = _plain(status).strip(" .:").lower()
    if text in {"not active", "n/a", "none"}:
        return out
    for part in re.split(r"\s*(?:/|&|\band\b)\s*", text):
        match = re.fullmatch(r"(final )?(el nino|la nina) (watch|advisory)", part.strip())
        if match is None:
            raise features.FeatureError(
                f"unrecognised ENSO Alert System Status {status!r}: add it to the mapping "
                "in chokepoint.sources.enso rather than letting it read as inactive"
            )
        final, event, level = match.groups()
        event = event.replace(" ", "_")
        if final:
            out["alert_final"] = 1.0 if event == "el_nino" else -1.0
        else:
            out[f"alert_{event}"] = 1.0 if level == "watch" else 2.0
    return out


def _status_string(page: str) -> str | None:
    match = re.search(r"(?i)Alert\s+System\s+Status\s*:?", page)
    if match is None:
        return None
    block = re.split(
        r"(?i)</td\b|</p\b|<p\b|<br\b|</tr\b|Synopsis|Spanish", page[match.end() :], maxsplit=1
    )[0]
    return _plain(block) or None


def _synopsis(page: str) -> str | None:
    match = re.search(r"(?i)Synopsis", page)
    if match is None:
        return None
    for chunk in re.split(r"(?i)</?(?:p|td|tr)\b[^>]*>", page[match.end() :]):
        text = _plain(chunk).lstrip(": ")
        if text:
            return text
    return None


_PERCENT = re.compile(r"(?:(\d{1,3})\s*%?\s*(?:-|–|—|to)\s*)?(\d{1,3})\s*(?:%|percent\b)")
_STATE = re.compile(r"(?i)\b(el nino|la nina|neutral)\b")
_FOLLOWING = re.compile(
    r"(?i)^\s*(?:(?:chance|probability|likelihood)s?\s*)?(?:of|for|that)\s+"
    r"(?:(?:a|an|the|weak|moderate|strong|very|historic)[\s-]+){0,4}"
    r"(?:ENSO[\s-]+)?(el nino|la nina|neutral)\b"
)


def parse_headline_probability(synopsis: str) -> tuple[str, float] | None:
    """``(state, percent)`` for the first percentage in a Synopsis, or ``None``.

    The state is the one the number is "of" ("65% chance of El Nino"), otherwise the one
    named most recently before it in the same sentence, so that "a transition from El
    Nino to ENSO-neutral is likely (85% chance)" is read as neutral.
    """
    for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z])", _plain(synopsis)):
        match = _PERCENT.search(sentence)
        if match is None:
            continue
        low, high = match.groups()
        value = (float(low) + float(high)) / 2 if low else float(high)
        following = _FOLLOWING.match(sentence[match.end() :])
        if following:
            state = following.group(1)
        else:
            preceding = _STATE.findall(sentence[: match.start()])
            state = preceding[-1] if preceding else None
        if state is None or value > 100:
            return None
        return state.lower().replace(" ", "_"), value
    return None


def parse_discussion(page: str) -> dict[str, object]:
    """One discussion page -> ``published`` date plus whatever variables it states."""
    page = _strip_hidden(_unwrap_view_source(page))
    values: dict[str, float] = {}
    status = _status_string(page)
    if status is not None:
        values.update(parse_alert_status(status))
    synopsis = _synopsis(page)
    headline = parse_headline_probability(synopsis) if synopsis else None
    if headline is not None:
        state, value = headline
        values[f"headline_prob_{state}"] = value
    return {"published": _issue_date(page), "values": values}


def _discussion_rows(raw: pd.DataFrame) -> list[tuple[pd.Timestamp, str, float, pd.Timestamp]]:
    issues = []
    for record in raw.loc[raw["kind"] == "discussion"].itertuples():
        parsed = parse_discussion(record.text)
        published = parsed["published"]
        month = pd.Timestamp(record.date)
        slack = pd.Timedelta(days=DATE_SLACK_DAYS)
        if published is None or not (
            month - slack <= published <= month + pd.offsets.MonthEnd(0) + slack
        ):
            warnings.warn(
                f"enso: issue {record.key} has no believable publication date "
                f"({published}); no rows emitted for it",
                stacklevel=3,
            )
            continue
        issues.append((published, parsed["values"]))
    issues.sort(key=lambda item: item[0])

    week = pd.Timedelta(days=7)
    rows = []
    for index, (published, values) in enumerate(issues):
        first = features.week_start_of(pd.Series([published])).iloc[0]
        end = first + MAX_STATEMENT_WEEKS * week  # exclusive
        if index + 1 < len(issues):
            following = features.week_start_of(pd.Series([issues[index + 1][0]])).iloc[0]
            end = min(end, following)
        current = first
        while current < end:
            rows += [(current, name, value, published) for name, value in values.items()]
            current += week
    return rows


# --------------------------------------------------------------------------------------
# Observed indices
# --------------------------------------------------------------------------------------


def _parse_oni_line(line: str) -> tuple[pd.Timestamp, float] | None:
    """``'  SON 2026  29.44   2.73'`` -> (centre month, anomaly). Header lines -> None."""
    parts = line.split()
    if len(parts) != 4 or parts[0] not in _SEASONS:
        return None
    # YR is the year of the centre month: DJF 1950 centres on January 1950.
    month = pd.Timestamp(year=int(parts[1]), month=_SEASONS.index(parts[0]) + 1, day=1)
    return month, float(parts[3])


def _parse_wksst_line(line: str) -> tuple[pd.Timestamp, float, float] | None:
    """Fixed width -> (week_start, Nino3.4 SST, SSTA). Header lines -> None."""
    if not re.match(r" \d{2}[A-Z]{3}\d{4} ", line):
        return None
    day, month, year = line[1:3], line[3:6], line[6:10]
    centre = pd.Timestamp(year=int(year), month=_MONTHS.index(month.lower()) + 1, day=int(day))
    if centre.day_name() != "Wednesday":
        raise features.FeatureError(f"wksst week {centre.date()} is not centred on a Wednesday")
    return centre - pd.Timedelta(days=3), float(line[41:45]), float(line[45:49])


def _oni_rows(raw: pd.DataFrame) -> list[tuple[pd.Timestamp, str, float, pd.Timestamp]]:
    rows = []
    for line in raw.loc[raw["kind"] == "oni", "text"]:
        parsed = _parse_oni_line(line)
        if parsed is None:
            continue
        month, value = parsed
        # Centre month + 1 is the season's last month; released the month after that.
        released = month + pd.DateOffset(months=2, days=ONI_RELEASE_DAY - 1)
        sunday = month + pd.Timedelta(days=(6 - month.day_of_week) % 7)
        while sunday.month == month.month:
            rows.append((sunday, "oni_current_vintage", value, released))
            sunday += pd.Timedelta(days=7)
    return rows


def _wksst_rows(raw: pd.DataFrame) -> list[tuple[pd.Timestamp, str, float, pd.Timestamp]]:
    rows = []
    for line in raw.loc[raw["kind"] == "wksst", "text"]:
        parsed = _parse_wksst_line(line)
        if parsed is None:
            continue
        week_start, sst, ssta = parsed
        available = week_start + pd.Timedelta(days=WKSST_LAG_DAYS)
        rows.append((week_start, "weekly_sst_current_vintage", sst, available))
        rows.append((week_start, "weekly_ssta_current_vintage", ssta, available))
    return rows


# --------------------------------------------------------------------------------------
# Network
# --------------------------------------------------------------------------------------


def _get(client: httpx.Client, url: str) -> bytes | None:
    """Paused GET with backoff. ``None`` on 404; a refusal (403 etc.) raises."""
    last: object = None
    for attempt in range(RETRIES):
        fetch._sleep(PAUSE_SECONDS if not attempt else 2.0**attempt)
        try:
            response = client.get(url)
        except httpx.TransportError as exc:
            last = exc
            continue
        if response.status_code == 404:
            return None
        if response.status_code in (429, 500, 502, 503, 504):
            last = response.status_code
            continue
        if response.status_code != 200:
            raise FetchError(f"{response.status_code} from {url}")
        return response.content
    raise FetchError(f"giving up on {url} after {RETRIES} attempts: {last}")


def _discussion_page(client: httpx.Client, issue: str) -> tuple[str, str] | None:
    """``(url, html)`` for one issue, cached: an issued discussion is fetched once."""
    index_url = f"{_ROOT}/products/analysis_monitoring/enso_disc_{issue}/"
    cached: Path = fetch.CACHE_DIR / "enso" / f"{issue}.html"
    if cached.is_file():
        return index_url, _decode(cached.read_bytes())

    body = _get(client, index_url)
    if body is None:
        return None
    page = _strip_hidden(_decode(body))
    if "issued by" not in _plain(page).lower():
        # Most issues from about 2006 on: the directory page only links to the text.
        link = re.search(r"(?i)href=\"([^\"]*ensodisc\.s?html)\"", page)
        if link is None:
            return None
        body = _get(client, urljoin(index_url, link.group(1)))
        if body is None:
            return None
    cached.parent.mkdir(parents=True, exist_ok=True)
    partial = cached.with_suffix(".part")
    partial.write_bytes(body)
    partial.replace(cached)
    return index_url, _decode(body)


# --------------------------------------------------------------------------------------
# The source
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class EnsoSource:
    meta: features.SourceMeta

    def fetch(
        self,
        *,
        start: date,
        end: date,
        snapshot_date: date | None = None,
        client: httpx.Client | None = None,
    ) -> pd.DataFrame:
        """Discussions whose issue month, and index rows whose period, fall in the window.

        The first run over the full archive is about 300 issues at one request a second,
        two for most; later runs read issued pages from the cache. ONI and weekly SST are
        re-read every time because CPC serves only the current vintage, and the whole raw
        frame is snapshotted.
        """
        first = pd.Timestamp(start).replace(day=1)
        last = pd.Timestamp(end)
        owned = client is None
        client = client or httpx.Client(
            timeout=fetch.DEFAULT_TIMEOUT,
            headers={"User-Agent": fetch.USER_AGENT},
            follow_redirects=True,
        )
        rows: list[tuple[str, str, pd.Timestamp, str, str]] = []
        try:
            bodies = {}
            for url in (ARCHIVE_URL, ONI_URL, WKSST_URL):
                body = _get(client, url)
                if body is None:
                    raise FetchError(f"404 from {url}")
                bodies[url] = _decode(body)

            issues = set(
                re.findall(rf"enso_disc_({'|'.join(_MONTHS)})(\d{{4}})/", bodies[ARCHIVE_URL])
            )
            if not issues:
                raise FetchError(f"no discussion links found on {ARCHIVE_URL}")
            for month_name, year in sorted(issues, key=lambda i: (i[1], _MONTHS.index(i[0]))):
                month = pd.Timestamp(year=int(year), month=_MONTHS.index(month_name) + 1, day=1)
                if not first <= month <= last:
                    continue
                issue = f"{month_name}{year}"
                page = _discussion_page(client, issue)
                if page is None:
                    warnings.warn(f"enso: no HTML text for issue {issue}", stacklevel=2)
                    continue
                rows.append(("discussion", issue, month, *page))

            for line in bodies[ONI_URL].splitlines():
                oni = _parse_oni_line(line)
                if oni and first <= oni[0] <= last:
                    rows.append(("oni", f"{oni[0]:%Y-%m}", oni[0], ONI_URL, line))
            for line in bodies[WKSST_URL].splitlines():
                sst = _parse_wksst_line(line)
                if sst and first <= sst[0] <= last:
                    rows.append(("wksst", f"{sst[0]:%Y-%m-%d}", sst[0], WKSST_URL, line))
        finally:
            if owned:
                client.close()

        raw = pd.DataFrame(rows, columns=list(RAW_COLUMNS))
        fetch.write_snapshot(
            raw,
            source=self.meta.name,
            sort_by=["kind", "key"],
            url=ARCHIVE_URL,
            snapshot_date=snapshot_date,
            note="CPC ENSO discussions (HTML) plus current-vintage ONI and weekly SST lines",
        )
        return raw

    def to_features(self, raw: pd.DataFrame) -> pd.DataFrame:
        """Pure. Raw ``(kind, key, date, url, text)`` rows to feature rows."""
        missing = [column for column in RAW_COLUMNS if column not in raw.columns]
        if missing:
            raise features.FeatureError(f"enso.to_features: raw frame lacks {missing}")
        rows = _discussion_rows(raw) + _oni_rows(raw) + _wksst_rows(raw)
        frame = pd.DataFrame(rows, columns=["week_start", "variable", "value", "available_at"])
        names = {v: self.meta.feature(GEOGRAPHY, v) for v in frame["variable"].unique()}
        frame["feature"] = frame["variable"].map(names)
        return features.validate_features(
            frame.loc[:, list(features.FEATURE_COLUMNS)], source=self.meta.name
        )


SOURCE = EnsoSource(
    meta=features.SourceMeta(
        name="enso",
        url=ARCHIVE_URL,
        licence="US government work (NOAA/NWS CPC), public domain; credit NOAA CPC",
        cadence="discussion monthly; ONI monthly; SST weekly",
        publication=(
            "alert_* and headline_prob_*: available_at is the date printed in the "
            "discussion (usually the second Thursday); one row per week from that week "
            f"until the next issue, at most {MAX_STATEMENT_WEEKS} weeks. Read from the "
            "page as served today, so a later silent correction would not be seen. "
            "oni_current_vintage: a season centred on month M is stamped day "
            f"{ONI_RELEASE_DAY} of month M+2 (assumption; observed release was earlier). "
            f"weekly_sst*_current_vintage: week_start + {WKSST_LAG_DAYS} days, the "
            "following Monday (assumed schedule, holidays ignored). RESIDUAL LEAK: ONI "
            "and weekly SST are today's revised values under a first-release date; they "
            "are hindsight-contaminated and are not what was known at the time."
        ),
        lead=(
            "Statements: rows for weeks after publication are known on the issue date (up "
            "to the next issue). The headline probability refers to a season months ahead "
            "that is not fixed between issues. ONI and SST have no lead."
        ),
        geographies=(GEOGRAPHY,),
        variables=_VARIABLES,
    )
)
