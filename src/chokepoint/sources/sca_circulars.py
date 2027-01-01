"""Suez Canal Authority navigation circulars, parsed into announced dues, surcharges and rebates.

What the site serves (verified 2026-12-31; corrects ``docs/RESEARCH.md`` section 11.2)
--------------------------------------------------------------------------------------
*   **Index.** ``NavigationCirculars/Pages/default.aspx`` embeds a SharePoint
    ``<dsQueryResponse ListContentViewer_TotalItemsCount="N">`` holding six
    ``<Row ID Title Brief PublishingDate ServerUrl FileLeafRef ...>`` per page, attributes
    HTML-escaped. Later pages are ASP.NET postbacks: POST the same URL with every hidden
    input of the previous response plus ``__EVENTTARGET=<...$_aspNetContentPager>`` and
    ``__EVENTARGUMENT=<page>``. The pager control name is read from the page's own
    ``__doPostBack`` links, never assumed. The harvest must end with exactly N unique IDs.
*   **Slugs are not a function of the circular number**, so ``ServerUrl`` is harvested and
    never constructed.
*   **Item pages are AngularJS shells.** Text and the amendment graph come from
    ``/SCAAPI/api/values/GetUpdatedCircularsAndArticles?circularSPID=<ID>&lang=English&
    publishingDate=<MM/dd/yyyy>``. ``DependencyType`` 1 = amended, 2 = renewed,
    3 = cancelled/suspended. The graph is incomplete on the site itself, so every measure
    is read from the **text**; the graph only adds to ``revises``.

Parsing rules (precision over recall: a wrong number is worse than a missing one)
------------------------------------------------------------------------------------
One document is read as exactly one of:

1.  a **suspension/cancellation** of a named circular -> ``cancel`` rows for every measure
    that lineage has set so far (read from ``prior``), from the stated start date;
2.  a **renewal** ("shall remain in force until D") -> the lineage's last value for each of
    its measures, ``effective_from = announced_on``, ``effective_to = D``;
3.  a **setter**: dues change ("increasing the normal transit dues by X% for ... types"),
    surcharge ("surcharge of X%", "amended to be X% ... rather than Y%" -> X), route
    exemption ("exempted from the X% increase"), rebate ("rebate of X%"). A rebate tied to
    ports or voyages is a **route** rebate, keyed by the base circular's lineage with the
    largest percentage the document grants; a rebate "upon transit" with no route is an
    unconditional ``rebate_pct``. Anything else — pilotage, mooring, waste, yachts,
    electronic-service fees, request procedures — emits nothing.

A segment is taken from a transit-dues rate code where the text gives one (``Rate (1L)``,
``rate 2L``, ``Rate (13)``), otherwise from the vessel-type name; a clause that names more
than one segment, or none, emits nothing. Route-rebate and exemption dates are **sailing
dates from the port of origin**, as the circulars state; they are used as the effective
range and say so in ``note``. Every row's ``note`` starts with ``lineage=c<N>_<YYYY>``,
which is how a later renewal or suspension finds what it renews or suspends.

Publication and lead
--------------------
A circular is known on its index ``PublishingDate`` (the date in the title can differ by a
day; the index date is taken). Most are issued 1-13 weeks before they take effect.
Features are resolved point-in-time at fixed lead by :func:`announcements.weekly_at_lead`
(D-034, D-035): ``_lead2w`` for week W is what the archive said about W at ``W - 14 d``.

No robots.txt and no published terms were found: requests are spaced
``REQUEST_PAUSE_SECONDS`` apart, payloads are cached under ``fetch.CACHE_DIR / "sca"``, and
nothing from the site is committed.
"""

from __future__ import annotations

import html as html_lib
import json
import re
from collections.abc import Iterable, Mapping
from datetime import UTC, date, datetime
from typing import Any

import httpx
import numpy as np
import pandas as pd

from chokepoint import announcements, features, fetch
from chokepoint.announcements import ANNOUNCEMENT_COLUMNS, SCA_KINDS, SCA_SEGMENTS
from chokepoint.fetch import FetchError

__all__ = [
    "SOURCE",
    "ScaCircularsSource",
    "harvest_index",
    "html_to_text",
    "parse_circular",
    "parse_index_page",
    "parse_payloads",
    "postback_form",
]

NAME = "sca_circulars"
GEOGRAPHY = "suez"
SITE = "https://www.suezcanal.gov.eg"
INDEX_URL = f"{SITE}/English/Navigation/NavigationCirculars/Pages/default.aspx"
API_URL = f"{SITE}/SCAAPI/api/values/GetUpdatedCircularsAndArticles"
REQUEST_PAUSE_SECONDS = 2.0
MAX_INDEX_PAGES = 200
LEAD_WEEKS = (2, 4)

INDEX_COLUMNS = ("id", "title", "brief", "publishing_date", "server_url", "file_leaf_ref")
#: ``fetched_on`` is the UTC day of the harvest: the archive is known to be complete up to it,
#: so features run to ``fetched_on`` + the longest lead and no further.
RAW_COLUMNS = (*INDEX_COLUMNS, "payload", "fetched_on")
_ROW_FIELDS = {
    "ID": "id",
    "Title": "title",
    "Brief": "brief",
    "PublishingDate": "publishing_date",
    "ServerUrl": "server_url",
    "FileLeafRef": "file_leaf_ref",
}

SINGLE_KINDS = ("dues_change_pct", "surcharge_pct", "rebate_pct")
ROUTE_KINDS = ("route_rebate_max_pct", "route_exemption_pct")
#: Feature slug of the "how many lineages are in force" count, per route kind.
ROUTE_COUNT_SLUG = {
    "route_rebate_max_pct": "route_rebates_active",
    "route_exemption_pct": "route_exemptions_active",
}
#: No surcharge announced is 0% surcharge; no rebate announced is 0% rebate. A dues change
#: has no default: "no document" is not "no change" when the window starts mid-history.
SINGLE_DEFAULTS = {"surcharge_pct": 0.0, "rebate_pct": 0.0}

# --------------------------------------------------------------------------------------
# Index page
# --------------------------------------------------------------------------------------

_TOTAL_RE = re.compile(r'ListContentViewer_TotalItemsCount="(\d+)"')
_ROW_RE = re.compile(r"<Row\s+([^>]*)>", re.IGNORECASE)
_ATTR_RE = re.compile(r'([A-Za-z_][\w:.-]*)\s*=\s*"([^"]*)"')
_INPUT_RE = re.compile(r"<input\b[^>]*>", re.IGNORECASE)
_PAGER_RE = re.compile(r"__doPostBack\(\s*'([^']*_aspNetContentPager)'\s*,\s*'(\d+)'\s*\)")


def _attrs(tag_body: str) -> dict[str, str]:
    return {key: html_lib.unescape(value) for key, value in _ATTR_RE.findall(tag_body)}


def _clean_attr(value: str) -> str:
    return re.sub(r"\s+", " ", value.replace("\xa0", " ")).strip()


def parse_index_page(
    page_html: str,
) -> tuple[pd.DataFrame, int, dict[str, str], str | None]:
    """One index page -> ``(rows, total_count, hidden form fields, pager event target)``.

    ``rows`` has :data:`INDEX_COLUMNS`, ``publishing_date`` as a Timestamp. ``pager_target``
    is ``None`` when the page carries no pager links (a one-page archive).
    """
    total_match = _TOTAL_RE.search(page_html)
    if total_match is None:
        raise FetchError("SCA index: no ListContentViewer_TotalItemsCount; the page changed")
    total = int(total_match.group(1))

    records: list[dict[str, str]] = []
    for match in _ROW_RE.finditer(page_html):
        attrs = _attrs(match.group(1))
        if "ID" not in attrs or "ServerUrl" not in attrs:
            continue
        records.append({new: _clean_attr(attrs.get(old, "")) for old, new in _ROW_FIELDS.items()})
    rows = pd.DataFrame(records, columns=list(INDEX_COLUMNS))
    if len(rows):
        rows["publishing_date"] = pd.to_datetime(rows["publishing_date"], format="%d %B %Y")
    else:
        rows["publishing_date"] = pd.Series(dtype="datetime64[ns]")

    form: dict[str, str] = {}
    for match in _INPUT_RE.finditer(page_html):
        attrs = _attrs(match.group(0)[len("<input") : -1])
        if attrs.get("type", "").lower() == "hidden" and "name" in attrs:
            form[attrs["name"]] = attrs.get("value", "")

    targets = {target for target, _ in _PAGER_RE.findall(page_html)}
    if len(targets) > 1:
        raise FetchError(f"SCA index: several pager controls {sorted(targets)}; ambiguous")
    return rows, total, form, (next(iter(targets)) if targets else None)


def postback_form(form: Mapping[str, str], pager_target: str, page: int) -> dict[str, str]:
    """The POST body that asks the ASP.NET pager for ``page``, carrying the page state."""
    for required in ("__VIEWSTATE", "__EVENTVALIDATION"):
        if required not in form:
            raise FetchError(f"SCA index: the page has no {required}; cannot page")
    body = dict(form)
    body["__EVENTTARGET"] = pager_target
    body["__EVENTARGUMENT"] = str(page)
    return body


def _client() -> httpx.Client:
    return httpx.Client(
        timeout=fetch.DEFAULT_TIMEOUT,
        headers={"User-Agent": fetch.USER_AGENT},
        follow_redirects=True,
    )


def _request(client: httpx.Client, method: str, url: str, **kwargs: Any) -> httpx.Response:
    last: Exception | None = None
    for attempt in range(3):
        if attempt:
            fetch._sleep(REQUEST_PAUSE_SECONDS * 2**attempt)
        try:
            response = client.request(method, url, **kwargs)
        except httpx.HTTPError as exc:
            last = exc
            continue
        if response.status_code in (429, 500, 502, 503, 504):
            last = FetchError(f"{response.status_code} from {fetch.redact(url)}")
            continue
        response.raise_for_status()
        return response
    raise FetchError(f"giving up on {fetch.redact(url)}: {last}")


def _cache_dir():
    path = fetch.CACHE_DIR / "sca"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _today() -> date:
    return datetime.now(UTC).date()


def harvest_index(client: httpx.Client | None = None, *, use_cache: bool = True) -> pd.DataFrame:
    """Every index row, by paging the ASP.NET list. Network; cached per UTC day.

    Raises :class:`FetchError` unless the harvest holds exactly ``TotalItemsCount`` unique
    IDs: a short harvest would silently drop circulars, and a renewal whose base is missing
    parses to nothing.
    """
    cache = _cache_dir() / f"index_{_today().isoformat()}.json"
    if use_cache and cache.is_file():
        frame = pd.DataFrame(json.loads(cache.read_text(encoding="utf-8")))
        frame["publishing_date"] = pd.to_datetime(frame["publishing_date"])
        return frame.reindex(columns=list(INDEX_COLUMNS))

    owned = client is None
    client = client or _client()
    try:
        response = _request(client, "GET", INDEX_URL)
        rows, total, form, target = parse_index_page(response.text)
        pages = [rows]
        seen = set(rows["id"])
        page = 1
        while len(seen) < total:
            if target is None:
                raise FetchError(
                    f"SCA index: {len(seen)} of {total} rows on page 1 and no pager link"
                )
            page += 1
            if page > MAX_INDEX_PAGES:
                raise FetchError(f"SCA index: still short after {MAX_INDEX_PAGES} pages")
            fetch._sleep(REQUEST_PAUSE_SECONDS)
            response = _request(
                client, "POST", INDEX_URL, data=postback_form(form, target, page)
            )
            rows, _, form, found = parse_index_page(response.text)
            target = found or target
            new = set(rows["id"]) - seen
            if not new:
                raise FetchError(f"SCA index: page {page} returned no new rows")
            pages.append(rows)
            seen |= new
        frame = pd.concat(pages, ignore_index=True).drop_duplicates("id", keep="first")
    finally:
        if owned:
            client.close()
    check_count(frame, total)
    serialisable = frame.assign(publishing_date=frame["publishing_date"].dt.strftime("%Y-%m-%d"))
    cache.write_text(json.dumps(serialisable.to_dict("records")), encoding="utf-8")
    return frame.reset_index(drop=True)


def check_count(frame: pd.DataFrame, total: int) -> None:
    """Fail loudly unless the harvest has exactly ``total`` unique IDs."""
    unique = frame["id"].nunique()
    if unique != total or len(frame) != total:
        raise FetchError(
            f"SCA index: harvested {len(frame)} rows ({unique} unique IDs) but the site "
            f"reports TotalItemsCount={total}"
        )


def _api_params(row: Mapping[str, Any]) -> dict[str, str]:
    published = pd.Timestamp(_field(row, "publishing_date"))
    return {
        "circularSPID": str(_field(row, "id")),
        "lang": "English",  # "en" returns an empty body
        "publishingDate": published.strftime("%m/%d/%Y"),
    }


def fetch_payload(
    row: Mapping[str, Any], *, client: httpx.Client | None = None
) -> dict[str, Any]:
    """The JSON article payload for one index row, from the local cache when present."""
    path = _cache_dir() / f"{_field(row, 'id')}.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    fetch._sleep(REQUEST_PAUSE_SECONDS)
    payload = fetch.get_json(API_URL, params=_api_params(row), client=client)
    if not isinstance(payload, dict) or "Articles" not in payload:
        raise FetchError(f"SCA API: no 'Articles' for ID {_field(row, 'id')}")
    path.write_text(json.dumps(payload), encoding="utf-8")
    return payload


# --------------------------------------------------------------------------------------
# Text
# --------------------------------------------------------------------------------------

_BLOCK_TAG = re.compile(
    r"(?i)<\s*/?\s*(?:br|p|div|h[1-6]|li|ul|ol|tr|td|th|table|tbody)\b[^>]*>"
)


def html_to_text(fragment: str | None) -> str:
    """Article HTML -> one line of plain text: block tags become spaces, inline tags vanish,
    entities decoded, nbsp and bidi marks normalised, whitespace collapsed."""
    if not fragment:
        return ""
    text = re.sub(r"(?is)<(script|style)\b.*?</\1\s*>", " ", fragment)
    text = re.sub(r"(?s)<!--.*?-->", " ", text)
    text = _BLOCK_TAG.sub(" ", text)
    text = re.sub(r"<[^>]*>", "", text)
    text = html_lib.unescape(text)
    text = text.replace("\xa0", " ").replace("\u202f", " ")
    text = re.sub(r"[\u200b-\u200f\u202a-\u202e\ufeff]", "", text)
    text = text.replace("-->", " ")
    return re.sub(r"\s+", " ", text).strip()


def _article_body(article: Mapping[str, Any]) -> str:
    """The operative text of an article: "To view ... click here" link tails cut off."""
    text = html_to_text(article.get("ArticleText"))
    return re.split(r"(?i)\bto\s+view\b", text, maxsplit=1)[0].strip(" -.")


_MONTHS = (
    "january|february|march|april|may|june|july|august|september|october|november|december"
)
_DATE = rf"(\d{{1,2}})\s*(?:st|nd|rd|th)?\s*(?:of\s+)?({_MONTHS})\s*,?\s*(\d{{4}})"
_START_RE = re.compile(
    rf"(?i)(?:from|as\s+of|effective\s+from|with\s+effect\s+from)\s+(?:the\s+)?{_DATE}"
)
_END_RE = re.compile(rf"(?i)^\s*,?\s*(?:and\s+)?(?:until|till)\s+(?:the\s+)?{_DATE}")
_PERIOD_RE = re.compile(r"(?i)^\s*,?\s*(?:and\s+)?for\s+a\s+period\s+of\s+(\d+)\s+(days?|months?)")
_RENEW_RE = re.compile(rf"(?i)remain\s*in\s*force\s+(?:until|till)\s+(?:the\s+)?{_DATE}")
_CANCEL_RE = re.compile(
    r"(?i)\b(?:suspension|suspend(?:s|ed|ing)?|cancell?ation|cancel(?:s|l?ed|l?ing)?)\s+"
    r"(?:of\s+)?(?:the\s+)?(?:circular|periodical)"
)
_REF_RE = re.compile(r"(?i)\b(?:circular|circ\.?)\s*(?:no\.?\s*)?\(?\s*(\d{1,3})\s*/\s*(\d{4})")
_OWN_RE = re.compile(r"(?i)^\s*circular\s*(?:no\.?\s*)?\(?\s*(\d{1,3})\s*/\s*(\d{4})")
_PCT = r"(\d{1,3}(?:\.\d+)?)\s*%"


def _date(day: str, month: str, year: str) -> pd.Timestamp:
    return pd.Timestamp(datetime.strptime(f"{int(day)} {month} {year}", "%d %B %Y"))


def _ref(number: str, year: str) -> str:
    return f"c{int(number)}_{year}"


def _effective_range(text: str) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    """The first "from D1 [until D2 | for a period of N days]" in ``text``."""
    match = _START_RE.search(text)
    if match is None:
        return None
    start = _date(*match.groups())
    rest = text[match.end() :]
    end = pd.NaT
    until = _END_RE.search(rest)
    period = _PERIOD_RE.search(rest)
    if until:
        end = _date(*until.groups())
    elif period:
        count, unit = int(period.group(1)), period.group(2).lower()
        if unit.startswith("day"):
            end = start + pd.Timedelta(days=count - 1)
        else:
            end = start + pd.DateOffset(months=count) - pd.Timedelta(days=1)
    return start, end


# --------------------------------------------------------------------------------------
# Segments
# --------------------------------------------------------------------------------------

#: Transit dues schedule rate groups, as the 2022 and 2026 circular briefs name them.
#: Rate (11) is not named by any brief in the archive and is left out on purpose.
RATE_SEGMENTS: dict[int, str] = {
    1: "crude_tanker",
    2: "product_tanker",
    3: "dry_bulk",
    4: "lpg",
    5: "lng",
    6: "chemical",
    7: "container",
    8: "general_cargo",
    9: "roro",
    10: "vehicle_carrier",
    12: "sfu",
    13: "other",
}
_RATE_RE = re.compile(r"(?i)\brate\s*\(?\s*(\d{1,2})\s*([LB])?\s*\)")
_RATE_BARE_RE = re.compile(r"(?i)\brate\s+(\d{1,2})([LB])\b")

_SEGMENT_WORDS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (segment, re.compile(pattern, re.IGNORECASE))
    for segment, pattern in (
        ("container", r"container\s*ships?"),
        ("crude_tanker", r"\bcrude\b"),
        ("lpg", r"\blpg\b|liquefied\s+petroleum\s+gas"),
        ("lng", r"\blng\b|liquefied\s+natural\s+gas"),
        ("product_tanker", r"petroleum\s+products?\b"),
        ("chemical", r"\bchemical"),
        ("vehicle_carrier", r"vehicles?\s+carriers?|\bcar\s+carriers?"),
        ("cruise", r"\bcruise|\bpassenger\s+(?:ships?|vessels?)"),
        ("sfu", r"special\s+floating\s+units?"),
        ("dry_bulk", r"dry\s+bulk|\bbulk\s+carriers?"),
        ("general_cargo", r"general\s+cargo"),
        ("roro", r"\bro\s*[-/]?\s*ro\b|roll[\s-]*on"),
        ("other", r"\bother\s+vessels\b"),
    )
)
_130K_RE = re.compile(r"130[,.\s]?000")


def _condition(base: str, text: str, suffix: str | None = None) -> str:
    """Pick the laden/ballast variant of ``base`` where the vocabulary has one."""
    if suffix is None:
        laden = re.search(r"(?i)\bladen\b", text) is not None
        ballast = re.search(r"(?i)\bballast\b", text) is not None
        suffix = "L" if laden and not ballast else "B" if ballast and not laden else None
    if suffix:
        variant = f"{base}_{'laden' if suffix.upper() == 'L' else 'ballast'}"
        if variant in SCA_SEGMENTS:
            return variant
    return base


def segments_in(text: str) -> set[str]:
    """The SCA segments a piece of text is about: rate codes first, then type names."""
    codes = [(int(n), s or None) for n, s in _RATE_RE.findall(text)]
    codes += [(int(n), s) for n, s in _RATE_BARE_RE.findall(text)]
    if codes:
        by_base: dict[str, set[str | None]] = {}
        for number, suffix in codes:
            if number not in RATE_SEGMENTS:
                return set()  # a rate we cannot name: say nothing rather than guess
            base = RATE_SEGMENTS[number]
            if base == "container" and _130K_RE.search(text):
                base = "container_130k"
            by_base.setdefault(base, set()).add(suffix.upper() if suffix else None)
        found: set[str] = set()
        for base, suffixes in by_base.items():
            concrete = {s for s in suffixes if s}
            if not concrete:
                found.add(_condition(base, text))
            elif len(concrete) == 1 and None not in suffixes:
                found.add(_condition(base, text, next(iter(concrete))))
            else:  # "laden (6L) \ ballast (6B)": one segment, both conditions
                found.add(base)
        return found
    found = {segment for segment, pattern in _SEGMENT_WORDS if pattern.search(text)}
    if "container" in found and _130K_RE.search(text):
        found = (found - {"container"}) | {"container_130k"}
    if len(found) == 1:
        return {_condition(next(iter(found)), text)}
    return found


def _one_segment(text: str) -> str | None:
    found = segments_in(text)
    return next(iter(found)) if len(found) == 1 else None


# --------------------------------------------------------------------------------------
# One circular
# --------------------------------------------------------------------------------------


def _field(row: Mapping[str, Any], name: str) -> Any:
    if name in row:
        return row[name]
    for site_name, ours in _ROW_FIELDS.items():
        if ours == name and site_name in row:
            return row[site_name]
    raise KeyError(f"index row has no {name!r}")


def _graph_refs(payload: Mapping[str, Any]) -> list[str]:
    """Circular numbers this document says it updates, from the (incomplete) graph."""
    refs: list[str] = []
    for article in payload.get("Articles") or []:
        for link in article.get("ArticlesUpdatedByThisArticle") or []:
            for circular in link.get("Circulars") or []:
                for number, year in _REF_RE.findall(circular.get("Name") or ""):
                    refs.append(_ref(number, year))
    return refs


def _unique(items: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(item for item in items if item))


_CLAUSE_SPLIT = re.compile(r"(?:(?<=\s)|^)(?:\d{1,2}|[a-h])\s?[\)\-]\s*(?=\S)|(?<=\.)\s+(?=\d\s?[\)\.]\s)")


def _clauses(text: str) -> list[str]:
    return [part.strip() for part in _CLAUSE_SPLIT.split(text) if part and part.strip()]


def _balanced(text: str, start: int) -> str | None:
    """The contents of the parenthesis opening at ``text[start]``."""
    if start >= len(text) or text[start] != "(":
        return None
    depth = 0
    for position in range(start, len(text)):
        if text[position] == "(":
            depth += 1
        elif text[position] == ")":
            depth -= 1
            if depth == 0:
                return text[start + 1 : position]
    return None


_DUES_RE = re.compile(
    r"(?i)\b(increas|rais|reduc|decreas)\w*\s+(?:of\s+)?(?:the\s+)?normal\s+"
    r"(?:suez\s+canal\s+)?transit\s+(?:dues|tolls)\s+by\s+" + _PCT
)
_SURCHARGE_SET_RE = re.compile(
    r"(?i)(?:amended|reduced|increased|raised|decreased)\s+to\s+(?:be\s+)?" + _PCT
)
_SURCHARGE_OF_RE = re.compile(r"(?i)\bsurcharge\s+of\s+" + _PCT)
_EXEMPT_RE = re.compile(r"(?i)exempted\s+from\s+(?:the\s+)?" + _PCT + r"\s+increase")
_REBATE_RE = re.compile(r"(?i)\brebates?\s+(?:of|percentages?\s+of)\s+" + _PCT)
_ROUTE_WORDS = re.compile(
    r"(?i)\bports?\b|coming\s+from|heading\s+to|operating\s+(?:directly\s+)?between|\bvoyages?\b"
)
_UPON_TRANSIT = re.compile(r"(?i)upon\s+transit")


def _dues_rows(text: str) -> list[tuple[str, float, str]]:
    """``(measure, value, evidence)`` for "increasing the normal transit dues by X% for ..."."""
    out: list[tuple[str, float, str]] = []
    for match in _DUES_RE.finditer(text):
        sign = -1.0 if match.group(1).lower() in ("reduc", "decreas") else 1.0
        value = sign * float(match.group(2))
        tail = text[match.end() : match.end() + 2000]
        opening = re.match(r"(?i)\s*for\s+(?:the\s+)?following\s+vessels?\W*\s*types?\s*:?\s*", tail)
        items: list[str] = []
        if opening and tail[opening.end() : opening.end() + 1] == "(":
            listed = _balanced(tail, opening.end())
            # " - " separates types; a hyphen inside a name ("Roll-On/Roll-Off") has no space.
            items = re.split(r"\s+-\s*|\s*-\s+|\s*;\s*", listed) if listed else []
        else:
            clause = re.match(r"(?i)\s*for\s+([^.;]{3,200})", tail)
            items = [clause.group(1)] if clause else []
        for item in items:
            segment = _one_segment(item)
            if segment is not None:
                out.append((f"dues_change_pct.{segment}", value, item.strip()))
    return out


def _surcharge_rows(text: str) -> list[tuple[str, float, str]]:
    out: list[tuple[str, float, str]] = []
    for clause in _clauses(text):
        if not re.search(r"(?i)surcharge", clause):
            continue
        match = _SURCHARGE_SET_RE.search(clause) or _SURCHARGE_OF_RE.search(clause)
        if match is None:
            continue
        segment = _one_segment(clause[: match.start()])
        if segment is not None:
            out.append((f"surcharge_pct.{segment}", float(match.group(1)), clause[: 240]))
    return out


def _exemption_rows(text: str, lineage: str | None) -> list[tuple[str, float, str]]:
    if lineage is None:
        return []
    out: list[tuple[str, float, str]] = []
    for clause in _clauses(text):
        match = _EXEMPT_RE.search(clause)
        if match is None:
            continue
        segment = _one_segment(clause[: match.start()])
        if segment is not None:
            out.append(
                (f"route_exemption_pct.{segment}.{lineage}", float(match.group(1)), clause[:240])
            )
    return out


def _rebate_rows(
    articles: list[str], lineage: str | None
) -> list[tuple[str, float, str]]:
    bearing = [text for text in articles if _REBATE_RE.search(text)]
    if not bearing:
        return []
    joined = " ".join(bearing)
    values = [float(v) for v in _REBATE_RE.findall(joined)]
    segment = _one_segment(joined)
    if segment is None:
        return []
    if _ROUTE_WORDS.search(joined):
        if lineage is None:
            return []
        shown = " / ".join(f"{v:g}" for v in values)
        return [(f"route_rebate_max_pct.{segment}.{lineage}", max(values), f"rebates {shown}")]
    if _UPON_TRANSIT.search(joined) and len(set(values)) == 1:
        return [(f"rebate_pct.{segment}", values[0], "unconditional, upon transit")]
    return []


def _lineage_measures(prior: pd.DataFrame | None, lineage: str) -> list[tuple[str, float]]:
    """``(measure, last set value)`` for every measure ``lineage`` has set in ``prior``."""
    if prior is None or prior.empty:
        return []
    frame = announcements.validate_announcements(prior)
    tagged = frame["note"].str.contains(rf"(?:^|;\s*)lineage={lineage}(?:;|$)", regex=True)
    keyed = frame["measure"].str.endswith(f".{lineage}")
    rows = frame.loc[(tagged | keyed) & (frame["action"] == "set")]
    last = rows.drop_duplicates("measure", keep="last")
    return list(zip(last["measure"], last["value"], strict=True))


def _fallback_measures(text: str, lineage: str) -> list[tuple[str, float]]:
    """A renewal or suspension with no ``prior``: only when the text names one rate."""
    values = {float(v) for v in re.findall(_PCT, text)}
    segment = _one_segment(text)
    if segment is None or not re.search(r"(?i)rebate", text) or len(values) > 1:
        return []
    value = next(iter(values)) if values else np.nan
    if _ROUTE_WORDS.search(text):
        return [(f"route_rebate_max_pct.{segment}.{lineage}", value)]
    return [(f"rebate_pct.{segment}", value)]


def _empty() -> pd.DataFrame:
    return announcements.validate_announcements(
        pd.DataFrame({column: [] for column in ANNOUNCEMENT_COLUMNS})
    )


def parse_circular(
    index_row: Mapping[str, Any],
    payload: Mapping[str, Any],
    *,
    prior: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """One circular page -> announcement rows. Pure. See the module docstring for rules.

    ``prior`` is every row parsed from earlier documents; a renewal or suspension reads
    its lineage's measures and last values from it.
    """
    source_id = f"SCA-{_field(index_row, 'id')}"
    announced = pd.Timestamp(_field(index_row, "publishing_date")).normalize()
    title = _clean_attr(str(_field(index_row, "title") or ""))
    brief = _clean_attr(str(_field(index_row, "brief") or ""))
    articles = [_article_body(a) for a in payload.get("Articles") or []]
    articles = [text for text in articles if text]
    text = " ".join(articles)
    if not text:
        return _empty()

    own_match = _OWN_RE.search(title)
    own = _ref(*own_match.groups()) if own_match else None
    lineage_match = next(
        (m for m in (_REF_RE.search(part) for part in (title, brief, text)) if m), None
    )
    lineage = _ref(*lineage_match.groups()) if lineage_match else None
    revises = ";".join(r for r in _unique([*_graph_refs(payload), *(
        _ref(n, y) for n, y in _REF_RE.findall(text))]) if r != own)
    sailing = bool(re.search(r"(?i)sailing\s+from", text))

    def note(detail: str, measure: str) -> str:
        parts = [f"lineage={lineage}" if lineage else "", detail]
        if measure.startswith("route_") and sailing:
            parts.append("effective dates are sailing dates from the port of origin")
        return "; ".join(p.replace(";", ",") for p in parts if p)

    records: list[dict[str, Any]] = []

    def emit(measure: str, value: float, start, end, action: str, detail: str) -> None:
        kind, segment = measure.split(".")[:2]
        if kind not in SCA_KINDS or segment not in SCA_SEGMENTS:
            return
        if pd.notna(end) and end < start:
            return
        if any(r["measure"] == measure and r["effective_from"] == start for r in records):
            return
        records.append(
            {
                "source_id": source_id,
                "announced_on": announced,
                "measure": measure,
                "value": np.nan if action == "cancel" else float(value),
                "effective_from": start,
                "effective_to": end,
                "action": action,
                "revises": revises,
                "note": note(detail, measure),
            }
        )

    cancel = _CANCEL_RE.search(text)
    renew = _RENEW_RE.search(text)
    if cancel is not None:
        named = _REF_RE.search(text, cancel.start())
        target = _ref(*named.groups()) if named else lineage
        span = _effective_range(text[cancel.start() :])
        start = span[0] if span else None
        if target is not None and start is not None:
            lineage = target
            measures = _lineage_measures(prior, target) or _fallback_measures(text, target)
            for measure, _ in measures:
                emit(measure, np.nan, start, pd.NaT, "cancel", f"suspends {target}")
    elif renew is not None:
        end = _date(*renew.groups())
        if lineage is not None:
            from_prior = _lineage_measures(prior, lineage)
            measures = from_prior or _fallback_measures(text, lineage)
            source = "value carried from lineage" if from_prior else "value read from renewal text"
            for measure, value in measures:
                if pd.notna(value):
                    emit(measure, value, announced, end, "set", f"renewal to {end.date()}, {source}")
    else:
        span = _effective_range(text)
        if span is not None:
            start, end = span
            found = [
                *_dues_rows(text),
                *_surcharge_rows(text),
                *_exemption_rows(text, lineage),
                *_rebate_rows(articles, lineage),
            ]
            for measure, value, detail in found:
                if measure.startswith("dues_change_pct."):
                    detail = f"normal dues {value:+g}%: {detail}"
                emit(measure, value, start, end, "set", detail)

    if not records:
        return _empty()
    return announcements.validate_announcements(
        pd.DataFrame(records, columns=list(ANNOUNCEMENT_COLUMNS)),
        measures=announcements.SCA_MEASURE_PATTERN,
        name=source_id,
    )


def parse_payloads(index: pd.DataFrame, payloads: Mapping[str, Mapping[str, Any]]) -> pd.DataFrame:
    """Every index row with a payload, in announced order, each seeing all earlier rows."""
    frame = index.copy()
    frame["publishing_date"] = pd.to_datetime(frame["publishing_date"])
    frame["_order"] = pd.to_numeric(frame["id"], errors="coerce")
    frame = frame.sort_values(["publishing_date", "_order"], kind="stable")
    parsed = _empty()
    for row in frame.to_dict("records"):
        payload = payloads.get(str(row["id"]))
        if payload is None:
            continue
        rows = parse_circular(row, payload, prior=parsed)
        if len(rows):
            parsed = announcements.validate_announcements(
                pd.concat([parsed, rows], ignore_index=True),
                measures=announcements.SCA_MEASURE_PATTERN,
            )
    return parsed


# --------------------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------------------


def _weeks(frame: pd.DataFrame, known_until: pd.Timestamp | None) -> pd.DatetimeIndex:
    """Sundays from the first document to ``known_until`` + the longest lead.

    Past ``known_until`` (the harvest day, or the last document if that is unknown) a
    feature would assert that nothing was published in days nobody has read.
    """
    last_known = frame["announced_on"].max()
    if known_until is not None and pd.notna(known_until):
        last_known = max(last_known, pd.Timestamp(known_until).normalize())
    first = features.week_start_of(pd.Series([frame["announced_on"].min()])).iloc[0]
    last = features.week_start_of(pd.Series([last_known])).iloc[0]
    return pd.date_range(first, last + pd.Timedelta(weeks=max(LEAD_WEEKS)), freq="7D")


def _route_features(
    parsed: pd.DataFrame, kind: str, segment: str, weeks: pd.DatetimeIndex, lead: int
) -> pd.DataFrame:
    prefix = f"{kind}.{segment}."
    lineages = sorted(m for m in set(parsed["measure"]) if m.startswith(prefix))
    per_lineage = announcements.weekly_at_lead(
        parsed,
        source=NAME,
        geography=GEOGRAPHY,
        variables={m: m.replace(".", "_") for m in lineages},
        weeks=weeks,
        lead_weeks=lead,
        defaults={m: 0.0 for m in lineages},
    )
    as_of = per_lineage["week_start"] - pd.Timedelta(weeks=lead)
    per_lineage = per_lineage.assign(
        contributing=per_lineage["value"] > 0,
        stamp=per_lineage["available_at"].where(per_lineage["value"] > 0, pd.NaT),
        as_of=as_of,
    )
    grouped = per_lineage.groupby("week_start").agg(
        value=("value", "max"),
        active=("contributing", "sum"),
        stamp=("stamp", "max"),
        as_of=("as_of", "first"),
    )
    available = grouped["stamp"].fillna(grouped["as_of"])
    out = []
    for slug, column in ((f"{kind}_{segment}", "value"), (f"{ROUTE_COUNT_SLUG[kind]}_{segment}", "active")):
        out.append(
            pd.DataFrame(
                {
                    "week_start": grouped.index,
                    "feature": features.feature_name(NAME, GEOGRAPHY, f"{slug}_lead{lead}w"),
                    "value": grouped[column].astype("float64").to_numpy(),
                    "available_at": available.to_numpy(),
                }
            )
        )
    return pd.concat(out, ignore_index=True)


def announcements_to_features(
    parsed: pd.DataFrame, *, known_until: pd.Timestamp | None = None
) -> pd.DataFrame:
    """Parsed announcements -> feature rows at each lead. Pure."""
    parsed = announcements.validate_announcements(
        parsed, measures=announcements.SCA_MEASURE_PATTERN
    )
    if parsed.empty:
        return features.validate_features(
            pd.DataFrame({column: [] for column in features.FEATURE_COLUMNS}), source=NAME
        )
    weeks = _weeks(parsed, known_until)
    measures = sorted(set(parsed["measure"]))
    singles = [m for m in measures if m.split(".")[0] in SINGLE_KINDS]
    routes = sorted({tuple(m.split(".")[:2]) for m in measures if m.split(".")[0] in ROUTE_KINDS})
    blocks: list[pd.DataFrame] = []
    for lead in LEAD_WEEKS:
        if singles:
            blocks.append(
                announcements.weekly_at_lead(
                    parsed,
                    source=NAME,
                    geography=GEOGRAPHY,
                    variables={m: m.replace(".", "_") for m in singles},
                    weeks=weeks,
                    lead_weeks=lead,
                    defaults={
                        m: SINGLE_DEFAULTS[m.split(".")[0]]
                        for m in singles
                        if m.split(".")[0] in SINGLE_DEFAULTS
                    },
                )
            )
        for kind, segment in routes:
            blocks.append(_route_features(parsed, kind, segment, weeks, lead))
    return features.validate_features(pd.concat(blocks, ignore_index=True), source=NAME)


def _all_variables() -> tuple[str, ...]:
    names = []
    for lead in LEAD_WEEKS:
        for segment in SCA_SEGMENTS:
            for kind in SINGLE_KINDS:
                names.append(f"{kind}_{segment}_lead{lead}w")
            for kind in ROUTE_KINDS:
                names.append(f"{kind}_{segment}_lead{lead}w")
                names.append(f"{ROUTE_COUNT_SLUG[kind]}_{segment}_lead{lead}w")
    return tuple(names)


def split_raw(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """The raw frame back into ``(index, payloads)``."""
    missing = [column for column in RAW_COLUMNS if column not in raw.columns]
    if missing:
        raise features.FeatureError(f"{NAME}: raw frame is missing {missing}")
    index = raw.loc[:, list(INDEX_COLUMNS)].copy()
    index["id"] = index["id"].astype(str)
    payloads = {
        str(row_id): json.loads(text)
        for row_id, text in zip(raw["id"], raw["payload"], strict=True)
        if isinstance(text, str) and text
    }
    return index, payloads


class ScaCircularsSource:
    """``features.CovariateSource`` for the SCA navigation circulars archive."""

    meta = features.SourceMeta(
        name=NAME,
        url=INDEX_URL,
        licence="No robots.txt and no published terms found; fetched politely at run time, "
        "cached locally, never committed or rehosted.",
        cadence="Irregular: circulars and periodicals, often in batches (June/December "
        "renewals).",
        publication=(
            "Each circular is available on its index PublishingDate (not the date in its "
            "title, which can differ by a day). The lead{N}w row for week W is what the "
            "archive, read up to W - N weeks, said about W's seven days; available_at is "
            "the latest PublishingDate among the documents that set W's value, or W - N "
            "weeks where only a default (0% surcharge, 0% rebate) fills it."
        ),
        lead="Typically 1-13 weeks between PublishingDate and effect; features at 2 and 4 "
        "weeks by variable name. Route-rebate dates are sailing dates from the port of "
        "origin, so transits lag them by the voyage time.",
        geographies=(GEOGRAPHY,),
        variables=_all_variables(),
        notes="Parsed from article text, not the amendment graph, which the site leaves "
        "incomplete. Precision over recall: unparseable documents emit nothing.",
    )

    def fetch(
        self,
        *,
        start: date,
        end: date,
        snapshot_date: date | None = None,
        client: Any | None = None,
    ) -> pd.DataFrame:
        """Harvest the index, fetch each in-range circular's JSON, snapshot the raw frame.

        Every circular published on or before ``end`` is retrieved, **whatever ``start``
        says**. A renewal's value comes from earlier documents in its lineage (a 2024
        renewal of circular 2/2016 states no percentage), so honouring a late ``start``
        would silently parse those renewals to nothing — and ``build_features.py``'s
        default start is 2018. Later documents never change how an earlier one parses, so
        reading the whole history costs nothing but cached requests; ``to_features``
        decides which weeks are emitted. ``start`` is kept for the source interface.
        """
        owned = client is None
        client = client or _client()
        try:
            index = harvest_index(client)
            in_range = index.loc[index["publishing_date"] <= pd.Timestamp(end)].copy()
            in_range["payload"] = [
                json.dumps(fetch_payload(row, client=client), sort_keys=True)
                for row in in_range.to_dict("records")
            ]
        finally:
            if owned:
                client.close()
        in_range["fetched_on"] = pd.Timestamp(_today())
        raw = in_range.reindex(columns=list(RAW_COLUMNS)).reset_index(drop=True)
        if raw.empty:
            raise FetchError(f"SCA: no circulars published on or before {end}")
        fetch.write_snapshot(
            raw,
            source=NAME,
            sort_by=["publishing_date", "id"],
            url=INDEX_URL,
            snapshot_date=snapshot_date,
            date_col="publishing_date",
            note=f"{len(index)} index rows harvested; payloads via {API_URL}",
        )
        return raw

    def to_features(self, raw: pd.DataFrame) -> pd.DataFrame:
        """Pure: raw frame -> :func:`parse_payloads` -> fixed-lead features."""
        index, payloads = split_raw(raw)
        fetched = pd.to_datetime(raw["fetched_on"], errors="coerce").max()
        return announcements_to_features(
            parse_payloads(index, payloads), known_until=None if pd.isna(fetched) else fetched
        )


SOURCE = ScaCircularsSource()
