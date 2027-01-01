"""ACP advisories to shipping: announced draft limits, booking slots and lane outages.

The Panama Canal Authority publishes every operational change as a numbered *Advisory to
Shipping* PDF, listed on one ninja-table index page (``INDEX_URL``). This module turns
those PDFs into :mod:`chokepoint.announcements` rows — one per measure the document sets
for a range of days — and those into lead-shifted weekly features. Measures and their
units are :data:`announcements.ACP_MEASURES`; the hand-coded specification is
``data/acp_ground_truth.csv``.

What the parser trusts
----------------------
*   **The document, never the index.** The advisory number and its date come from the
    header ("Advisory to Shipping No. A-48-2023 / October 30, 2023"). The index row labelled
    A-22-2024 serves A-43-2024's PDF, and page footers ("OP, April 9, 2023") can carry the
    wrong year, so neither is read.
*   **Prose over tables.** A value is taken from a sentence that ties a number to a date
    ("effective May 24, 2023, ... 13.56 m (44.5 feet) TFW"; "from November 7 to November
    30, 2023, the number of booking slots will be reduced to 24"). Tables are read only as
    a supplement: a slot table's **Total** row is used when its columns add up, and its
    Neopanamax / Panamax (supers + regulars) rows only when every row adds up, the three
    add to the total, and the prose says that lock set's slots are changing (a table that
    merely restates an unchanged lock set is not a new announcement). If a table disagrees
    with the prose about any day, every table in that document is dropped — A-48-2023's
    tables split November 7/8 differently from its own sentence, and the sentence wins.
*   **Feet, not metres.** Drafts are printed "14.63 m (48.0 feet)"; the feet figure is the
    value (A-25-2023 misprints "13.26 m (43.0 feet)").
*   **Precision over recall.** A number with no date cue, a number describing the past
    ("since July 30"), the current state ("below the current 13.41m"), a per-customer or
    per-direction limit, an auction mechanic, or a monthly summary is not emitted. A wrong
    number costs more than a missing one.

Dates
-----
"effective <date>", "effective immediately" (the announcement date), "from X to Y",
"for booking dates beginning X", "until further notice" (open), "will remain in effect
until X" (announcement date to X), "in effect for X". Within one document, consecutive
steps of one measure are chained: each ends the day before the next starts, the last is
open unless an end is stated, and adjacent steps with the same value are merged (A-12-2024
prints 32 slots for June 1 - July 14 and again from July 15; that is one step).

Older advisories (2019-2020) add "will remain at X until D", "Thereafter, effective D" and
misprints such as "May, 1, 2020". A draft value belongs to the lock set named in its own
phrase ("13.41 m (44.0 feet) TFW for vessels transiting the Neopanamax locks and 12.04m
(39.5 feet) TFW for vessels transiting the Panamax locks"); when that is ambiguous the
value is not emitted. A **suspended** or cancelled step is an indefinite postponement:
its value is never emitted, and the value said to remain in effect is.

Postponements ("postpone until June 13 the 44.0 feet scheduled for May 30") move a step to
its new date. The value in force before the original date continues over [original, new -
1]; when the document restates it (A-22-2023: "44.5 will remain in effect until June 12"),
that row covers the gap. When it does not (A-29-2026), the value is read from the
advisories parsed so far: :func:`announcements.resolve` with ``as_of`` the day before this
document, **on the day before the original date** — on the original date itself the prior
archive holds the very step being postponed.

Availability
------------
An advisory is available on its printed date (``announced_on``). The weekly features are
:func:`announcements.weekly_at_lead` at 2 and 4 weeks, so ``_lead4w`` for week W is what
the archive said about W's days as of ``W - 28`` days; lead time in the archive itself
varies, typically 2-6 weeks for drafts and slot changes, 0 for "effective immediately".
"""

from __future__ import annotations

import hashlib
import html as html_lib
import io
import re
import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

import httpx
import pandas as pd

from chokepoint import announcements, features, fetch
from chokepoint.announcements import ACP_MEASURES, ANNOUNCEMENT_COLUMNS
from chokepoint.fetch import FetchError

__all__ = [
    "DEFAULT_CATEGORIES",
    "INDEX_URL",
    "SOURCE",
    "AcpAdvisoriesSource",
    "extract_text",
    "parse_advisory",
    "parse_header",
    "parse_index",
    "parse_texts",
]

NAME = "acp_advisories"
GEOGRAPHY = "panama"
INDEX_URL = "https://pancanal.com/en/maritime-services/advisory-to-shipping/"
LEAD_WEEKS = (2, 4)
REQUEST_PAUSE_SECONDS = 1.0
RETRIES = 4

#: Index categories fetched by default. Monthly operations summaries, tariffs and Safe
#: Boarding Week notices set no measure; every coded advisory is in one of these three.
DEFAULT_CATEGORIES: tuple[str, ...] = ("Reservation Booking System", "Maintenance", "Information")

INDEX_COLUMNS = ("row_id", "index_no", "year", "title", "category", "categories", "url")
RAW_COLUMNS = (
    "url", "index_no", "year", "title", "category", "source_id", "announced_on", "text",
)

LANE_MEASURES = tuple(m for m in ACP_MEASURES if m.startswith("lane_outage_"))

# --------------------------------------------------------------------------------------
# Index page
# --------------------------------------------------------------------------------------

_ROW = re.compile(r"<tr\b[^>]*\bdata-row_id=\"(\d+)\"[^>]*>(.*?)</tr>", re.DOTALL | re.IGNORECASE)
_CELL = re.compile(r"<td\b[^>]*>(.*?)</td>", re.DOTALL | re.IGNORECASE)
_HREF = re.compile(r"href\s*=\s*\"([^\"]+)\"", re.IGNORECASE)
_TAG = re.compile(r"<[^>]+>")


def _cell_text(cell: str) -> str:
    return re.sub(r"\s+", " ", html_lib.unescape(_TAG.sub(" ", cell))).strip()


def parse_index(html: str, *, base_url: str = INDEX_URL) -> pd.DataFrame:
    """The advisory index table: one row per distinct PDF URL.

    Columns :data:`INDEX_COLUMNS`. ``index_no`` is the site's label and is **not** the
    advisory number (see the module docstring). An advisory listed under two categories
    appears once, with ``category`` its first listing and ``categories`` all of them,
    ``;``-joined.
    """
    records: list[dict[str, Any]] = []
    for row_id, body in _ROW.findall(html):
        cells = _CELL.findall(body)
        if len(cells) < 5:
            continue
        link = _HREF.search(cells[4]) or _HREF.search(body)
        if link is None:
            continue
        year_text = _cell_text(cells[1])
        records.append(
            {
                "row_id": row_id,
                "index_no": _cell_text(cells[0]),
                "year": int(year_text) if year_text.isdigit() else pd.NA,
                "title": _cell_text(cells[2]),
                "category": _cell_text(cells[3]),
                "url": urljoin(base_url, html_lib.unescape(link.group(1)).strip()),
            }
        )
    if not records:
        raise FetchError("ACP index: no advisory rows found; the page layout changed")
    frame = pd.DataFrame(records)
    frame["categories"] = frame.groupby("url", sort=False)["category"].transform(
        lambda cats: ";".join(dict.fromkeys(cats))
    )
    frame = frame.drop_duplicates("url", keep="first").reset_index(drop=True)
    frame["year"] = frame["year"].astype("Int64")
    return frame.loc[:, list(INDEX_COLUMNS)]


# --------------------------------------------------------------------------------------
# PDF text
# --------------------------------------------------------------------------------------


def extract_text(pdf_bytes: bytes) -> str:
    """Page texts joined by newlines, as pypdf extracts them. Image-only tables are lost."""
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(pdf_bytes))
    return "\n".join((page.extract_text() or "") for page in reader.pages)


# --------------------------------------------------------------------------------------
# Dates
# --------------------------------------------------------------------------------------

_MONTHS = (
    "January", "February", "March", "April", "May", "June", "July", "August", "September",
    "October", "November", "December",
)
_MONTH_NUMBER = {name: index + 1 for index, name in enumerate(_MONTHS)}
# Month names are matched case-sensitively: "may be allowed" is not a date.
_DATE = re.compile(
    rf"\b(?P<month>{'|'.join(_MONTHS)}),?\s+(?P<day>\d{{1,2}})(?:st|nd|rd|th)?\b"
    r"(?:\s*,?\s*(?P<year>(?:19|20)\d{2})\b)?"
)
_WEEKDAY = r"(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)"
# "from 0001 hours on Tuesday, May 7" — what may sit between a cue word and its date.
_DATE_PREFIX = re.compile(
    rf"(?:\bat\s+)?(?:\d{{4}}\s+hours\s+(?:on\s+)?)?(?:{_WEEKDAY},?\s+)?$", re.IGNORECASE
)
_BARE_END = re.compile(
    r"\s*(?:to|through|-)\s+(?P<day>\d{1,2})(?:st|nd|rd|th)?(?:\s*,\s*(?P<year>(?:19|20)\d{2}))?(?![\d:])"
)
_RANGE_GAP = re.compile(
    rf"^\s*,?\s*(?:\(\s*\d+\s*(?:days?|hours?)\s*\)\s*,?\s*)?(?:to|until|through|and)\s+"
    rf"(?:\d{{4}}\s+hours\s+(?:on\s+)?)?(?:{_WEEKDAY},?\s+)?$",
    re.IGNORECASE,
)
_RANGE_LEAD = re.compile(
    r"(?:\bfrom|\bbeginning|\bbetween|\bstarting|\b(?:booking|transit)\s+dates?)\s*$", re.IGNORECASE
)
_ORIGINAL_CUE = re.compile(r"scheduled\s+to\s+(?:become\s+)?(?:be\s+)?effective\s+(?:on\s+)?$", re.IGNORECASE)
_UNTIL_CUE = re.compile(r"\buntil\s*$", re.IGNORECASE)
_STRONG_START = re.compile(
    r"(?:\beffective(?:\s+(?:on|from|as\s+of))?|\bin\s+effect\s+(?:for|from|on|as\s+of)"
    r"|\b(?:booking|transit)\s+dates?(?:\s+(?:from|beginning(?:\s+on)?|starting(?:\s+on)?|effective))?)\s*$",
    re.IGNORECASE,
)
_WEAK_START = re.compile(r"(?:\bbeginning(?:\s+on)?|\bstarting(?:\s+on)?|\bfrom|\bas\s+of|\bcommencing(?:\s+on)?)\s*$", re.IGNORECASE)
_NOT_EFFECTIVE = re.compile(
    r"competition|opening|application|auction|tiebreaker|\bheld\b|published|\boffered\b", re.IGNORECASE
)
_IMMEDIATELY = re.compile(r"\beffective\s+immediately\b|\bimmediately\s+effective\b", re.IGNORECASE)
_FURTHER_NOTICE = re.compile(r"\buntil\s+further\s+notice\b", re.IGNORECASE)
_BOOKING_LEAD = re.compile(r"\b(?:booking|transit)\s+dates?\b", re.IGNORECASE)


@dataclass
class _Cue:
    """A date in a sentence and what it means there."""

    pos: int
    kind: str  # start | range | until | original | open | other
    start: pd.Timestamp | None = None
    end: pd.Timestamp | None = None
    booking: bool = False  # introduced by "booking/transit date(s)"


def _ts(year: int, month: int, day: int) -> pd.Timestamp | None:
    try:
        return pd.Timestamp(year=year, month=month, day=day)
    except ValueError:
        return None


@dataclass
class _Hit:
    pos: int
    end: int
    month: int
    day: int
    year: int | None
    date: pd.Timestamp | None = None
    bare_end: tuple[int, int | None, int] | None = None  # (day, year, end offset)


def _date_hits(text: str, announced: pd.Timestamp) -> list[_Hit]:
    hits: list[_Hit] = []
    for match in _DATE.finditer(text):
        year = int(match.group("year")) if match.group("year") else None
        hit = _Hit(match.start(), match.end(), _MONTH_NUMBER[match.group("month")],
                   int(match.group("day")), year)
        if year is None:
            bare = _BARE_END.match(text, match.end())
            if bare and not _DATE.match(text, bare.start("day")):
                bare_year = int(bare.group("year")) if bare.group("year") else None
                hit.bare_end = (int(bare.group("day")), bare_year, bare.end())
                if bare_year is not None:
                    hit.year = bare_year
        hits.append(hit)
    # A date printed without its year takes the year of the next dated date in the
    # sentence ("from November 7 to November 30, 2023"), then the previous one, then the
    # announcement's, rolled forward if that would put it months in the past.
    for index, hit in enumerate(hits):
        if hit.year is not None:
            continue
        later = next((h for h in hits[index + 1:] if h.year is not None), None)
        earlier = next((h for h in reversed(hits[:index]) if h.year is not None), None)
        if later is not None:
            hit.year = later.year - (1 if (hit.month, hit.day) > (later.month, later.day) else 0)
        elif earlier is not None:
            hit.year = earlier.year + (1 if (hit.month, hit.day) < (earlier.month, earlier.day) else 0)
        else:
            hit.year = announced.year
            candidate = _ts(hit.year, hit.month, hit.day)
            if candidate is not None and candidate < announced - pd.Timedelta(days=120):
                hit.year += 1
    for hit in hits:
        hit.date = _ts(hit.year, hit.month, hit.day)
    return [hit for hit in hits if hit.date is not None]


def _cues(text: str, announced: pd.Timestamp) -> list[_Cue]:
    """Every date cue in one sentence, in order."""
    hits = _date_hits(text, announced)
    cues: list[_Cue] = []
    used: set[int] = set()
    for index, hit in enumerate(hits):
        if index in used:
            continue
        pre_raw = text[max(0, hit.pos - 80): hit.pos]
        pre = _DATE_PREFIX.sub("", pre_raw)
        pre_norm = re.sub(r"\s+", " ", pre)
        booking = bool(re.search(r"\b(?:booking|transit)\s+dates?\b[\w\s]{0,25}$", pre_norm, re.IGNORECASE))

        # A range: cue word, date, "to/until/through/and", date (or a bare day).
        nxt = hits[index + 1] if index + 1 < len(hits) else None
        if _RANGE_LEAD.search(pre_norm) or booking:
            if hit.bare_end is not None:
                day, year, _ = hit.bare_end
                end = _ts(year or hit.year, hit.month, day)
                if end is not None and end >= hit.date:
                    cues.append(_Cue(hit.pos, "range", hit.date, end, booking))
                    continue
            if (
                nxt is not None
                and _RANGE_GAP.match(text[hit.end: nxt.pos])
                and nxt.date >= hit.date
            ):
                cues.append(_Cue(hit.pos, "range", hit.date, nxt.date, booking))
                used.add(index + 1)
                continue

        # "June 25, 2023 and July 9, 2023 respectively": the second date shares the first's role.
        previous = cues[-1] if cues else None
        if (
            previous is not None
            and previous.kind in ("original", "start", "until")
            and index > 0
            and re.fullmatch(r"\s*(?:,|and|,\s*and)\s*", text[hits[index - 1].end: hit.pos])
        ):
            cues.append(_Cue(hit.pos, previous.kind, hit.date, None, previous.booking))
            continue

        if _ORIGINAL_CUE.search(pre_norm):
            kind = "original"
        elif _UNTIL_CUE.search(pre_norm):
            kind = "until"
        elif _STRONG_START.search(pre_norm) or booking:
            kind = "start"
        elif _WEAK_START.search(pre_norm):
            lead = _WEAK_START.search(pre_norm)
            before = pre_norm[max(0, lead.start() - 40): lead.start()]
            kind = "other" if _NOT_EFFECTIVE.search(before) else "start"
        else:
            kind = "other"
        cues.append(_Cue(hit.pos, kind, hit.date, None, booking))

    for match in _IMMEDIATELY.finditer(text):
        cues.append(_Cue(match.start(), "start", announced, None, False))
    for match in _FURTHER_NOTICE.finditer(text):
        cues.append(_Cue(match.start(), "open"))
    return sorted(cues, key=lambda cue: cue.pos)


# --------------------------------------------------------------------------------------
# Header and body
# --------------------------------------------------------------------------------------

_HEADER = re.compile(
    r"Advisory\s+to\s+Shipping\s+No\.?\s*:?\s*(?:A|ADV)\s*-\s*(?P<number>\d{1,3})\s*-\s*(?P<year>\d{4})",
    re.IGNORECASE,
)
_HEADER_DATE = re.compile(
    rf"\b(?P<month>{'|'.join(_MONTHS)}),?\s+(?P<day>\d{{1,2}})(?:st|nd|rd|th)?\s*,?\s*(?P<year>(?:19|20)\d{{2}})\b"
)
_ADVISORY_REF = re.compile(r"\bA-\s*(\d{1,3})\s*-\s*(\d{4})\b")


def _advisory_id(number: str, year: str) -> str:
    return f"A-{int(number):02d}-{year}"


def parse_header(text: str) -> tuple[str, pd.Timestamp, int] | None:
    """``(source_id, announced_on, offset of the body)`` from the first-page header.

    The date is the first full date within a few lines of the number — never a footer's.
    ``None`` when the text has no advisory header.
    """
    match = _HEADER.search(text)
    if match is None:
        return None
    window = text[match.end(): match.end() + 300]
    found = _HEADER_DATE.search(window)
    if found is None:
        return None
    announced = _ts(int(found.group("year")), _MONTH_NUMBER[found.group("month")], int(found.group("day")))
    if announced is None:
        return None
    return _advisory_id(match.group("number"), match.group("year")), announced, match.end() + found.end()


_DROP_LINE = re.compile(
    r"^\s*(?:ADVISORIES\s+ARE\s+AVAILABLE|FOR\s+ETAS\s+OR\s+DIRECT|\d{4}-A\s*\(OP-I\)"
    r"|V\.\s*\d{1,2}/\d{1,2}/\d{4}|\d{1,2}\s*$|ORIGINAL\s+SIGNED|For:\s*$)",
    re.IGNORECASE,
)
_TABLE_JUNK = re.compile(r"\b\d{1,2}-[A-Z][a-z]{2}-\d{2}\b")
_SLOT_ROW = re.compile(
    r"^\s*(?P<label>Neopanamax|Supers?|Regulars?|Regulares|Total)\s+(?P<cells>(?:(?:N/?A|-|\d{1,3}\**|\*+)\s*)+)$",
    re.IGNORECASE,
)
_DRAFT_VALUE = re.compile(
    r"(?P<metres>\d{1,2}[.,]\d{1,2})\s*(?:m\b|meters\b|metres\b)?\.?\s*\(\s*(?P<feet>\d{2}(?:\.\d{1,2})?)\s*(?:feet|foot|ft)\.?\s*\)",
    re.IGNORECASE,
)
_DRAFT_ROW = re.compile(
    rf"^\s*(?P<until>Until\s+)?(?P<date>(?:{'|'.join(_MONTHS)})\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+(?:19|20)\d{{2}})\s+(?P<rest>\d.*)$"
)
_DRAFT_CONTINUATION = re.compile(r"^\s*\d{1,2}[.,]\d{1,2}\s*(?:m\b|meters\b)?\s*\(")
_LOCK_SECTION = re.compile(r"^\s*(NEOPANAMAX|PANAMAX)\s+LOCKS\s*$")
_TABLE_HEADER = re.compile(
    rf"^\s*(?:Table\s+\d+\s*[-\u2013]\s*)?(?:Effective\s+(?:{'|'.join(_MONTHS)})\s+\d{{1,2}},?\s+\d{{4}}\s*,\s*)?"
    r"(?i:for\s+booking\s+dates)\b(?P<body>[^:]*?)(?:,?\s*(?i:the\s+following\s+booking\s+slots\s+will\s+be\s+offered))?\s*[:.]?\s*$"
)
_MONTH_DAY = rf"(?:{'|'.join(_MONTHS)})\s+\d{{1,2}}(?:st|nd|rd|th)?(?:\s*,?\s*\d{{4}})?"
# What may follow "For booking dates" on a table's own heading line: a date or a period.
_TABLE_HEADER_BODY = re.compile(
    rf"^\s*(?:from\s+|beginning\s+(?:on\s+)?)?{_MONTH_DAY}"
    rf"(?:\s*,?\s*(?:to|until|through)\s+(?:{_MONTH_DAY}|\d{{1,2}}(?:\s*,\s*\d{{4}})?|further\s+notice))?\s*,?\s*$",
    re.IGNORECASE,
)
_NEO = re.compile(r"\bneo-?\s?panamax\b", re.IGNORECASE)
_PMX = re.compile(r"(?<![a-z-])panamax\b(?!\s+plus)", re.IGNORECASE)
_PMX_FAMILY = re.compile(r"(?<![a-z-])panamax\b(?!\s+plus)|\bsupers?\b|\bregulars?\b", re.IGNORECASE)


@dataclass
class _Table:
    """A slot table: its rows as lists of numbers, and where in the prose it sits."""

    rows: dict[str, list[int]]
    prose_offset: int
    line: int


@dataclass
class _Header:
    text: str
    prose_offset: int
    line: int


@dataclass
class _Body:
    prose: str
    tables: list[_Table] = field(default_factory=list)
    headers: list[_Header] = field(default_factory=list)
    draft_rows: list[tuple[str, str, str, str | None]] = field(default_factory=list)
    # (date text, rest of line, "until" or "", section lock)


def _split_body(text: str, offset: int) -> tuple[_Body, str]:
    """Separate the prose from tables, headers, footers and the subject line."""
    lines = text[offset:].splitlines()
    subject = ""
    prose_lines: list[str] = []
    body = _Body(prose="")
    prose_len = 0
    skip_continuation = 0
    in_subject = False
    section_lock: str | None = None
    last_draft_date: str | None = None
    current_table: dict[str, list[int]] | None = None
    current_table_line = 0

    def close_table() -> None:
        nonlocal current_table
        if current_table:
            body.tables.append(_Table(current_table, prose_len, current_table_line))
        current_table = None

    for number, raw in enumerate(lines):
        line = raw.rstrip()
        stripped = line.strip()
        if not stripped:
            in_subject = False
            skip_continuation = 0
            continue
        # A wrapped subject line continues on one short line ("the Canal Watershed");
        # a long next line is already the body (A-22-2026 has no blank line between).
        if in_subject or skip_continuation:
            was_subject = in_subject
            in_subject, skip_continuation = False, 0
            if len(stripped) < 70 and not _DROP_LINE.match(line):
                if was_subject:
                    subject += " " + stripped
                continue
        if re.match(r"^\s*SUBJECT\s*:", line) and not subject:
            subject = stripped.split(":", 1)[1]
            in_subject = not stripped.endswith(".")
            continue
        if re.match(r"^\s*TO\s*:", line):
            continue
        if re.match(r"^\s*OP\s*,", line):
            continue
        if re.match(r"^\s*Subject\s*:", line):
            skip_continuation = 0 if stripped.endswith(".") else 1
            continue
        if _DROP_LINE.match(line):
            continue

        slot = _SLOT_ROW.match(line)
        if slot and len(re.findall(r"\d+", slot.group("cells"))) >= 2:
            label = slot.group("label").lower()
            label = {"super": "supers", "regular": "regulars", "regulares": "regulars"}.get(label, label)
            if current_table is None:
                current_table, current_table_line = {}, number
            current_table[label] = [int(cell.strip("*")) for cell in re.findall(r"\d+\**", slot.group("cells"))]
            if label == "total":
                close_table()
            continue
        close_table()

        draft = _DRAFT_ROW.match(line)
        if draft and _DRAFT_VALUE.match(draft.group("rest")):
            body.draft_rows.append((draft.group("date"), draft.group("rest"),
                                    "until" if draft.group("until") else "", section_lock))
            last_draft_date = draft.group("date")
            continue
        if last_draft_date and _DRAFT_CONTINUATION.match(line) and body.draft_rows:
            body.draft_rows.append((last_draft_date, stripped, "", section_lock))
            continue
        last_draft_date = None
        section = _LOCK_SECTION.match(line)
        if section:
            section_lock = "neo" if section.group(1) == "NEOPANAMAX" else "pmx"
            continue
        header_match = _TABLE_HEADER.match(line)
        if header_match and _TABLE_HEADER_BODY.match(header_match.group("body")):
            body.headers.append(_Header(stripped, prose_len, number))
            continue
        if _TABLE_JUNK.search(line) or (
            not re.search(r"[a-z]", line) and len(re.findall(r"[A-Z]", line)) >= 3
        ):
            continue  # transaction-date tables and all-caps table headings
        prose_lines.append(stripped)
        prose_len += len(stripped) + 1
    close_table()
    body.prose = re.sub(r"\s+", " ", " ".join(prose_lines))
    return body, re.sub(r"\s+", " ", subject).strip()


def _sentences(prose: str) -> list[tuple[int, str]]:
    """``(offset, sentence)`` pairs. "No." and decimals do not end a sentence."""
    protected = re.sub(r"\b(No|no|Nos)\.", lambda m: m.group(1) + "\x00", prose)
    out: list[tuple[int, str]] = []
    start = 0
    for match in re.finditer(r"(?<=[.:])\s+(?=[A-Z\u2022\d])|\s*\u2022\s*", protected):
        piece = protected[start: match.start()].strip()
        if piece:
            out.append((start, piece.replace("\x00", ".")))
        start = match.end()
    tail = protected[start:].strip()
    if tail:
        out.append((start, tail.replace("\x00", ".")))
    return out


# --------------------------------------------------------------------------------------
# Numbers
# --------------------------------------------------------------------------------------

_UNITS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
          "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
          "eighteen", "nineteen"]
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50}
_WORDS: dict[str, int] = {word: index for index, word in enumerate(_UNITS)}
for _tens_word, _tens_value in _TENS.items():
    _WORDS[_tens_word] = _tens_value
    for _unit in range(1, 10):
        _WORDS[f"{_tens_word}-{_UNITS[_unit]}"] = _tens_value + _unit

# A count: "24", "nine (9)", "twenty-five (25)" or a bare word. The parenthesised digits win.
NUM = r"(?:(?P<{0}w>[a-z]+(?:-[a-z]+)?)\s*\(\s*(?P<{0}p>\d{{1,3}})\s*\)|(?P<{0}d>\d{{1,3}})(?![\d.,]\d)|(?P<{0}b>[a-z]+(?:-[a-z]+)?))"


def _num(name: str) -> str:
    return NUM.format(name)


def _value(match: re.Match[str], name: str) -> int | None:
    groups = match.groupdict()
    if groups.get(f"{name}p"):
        return int(groups[f"{name}p"])
    if groups.get(f"{name}d"):
        return int(groups[f"{name}d"])
    word = groups.get(f"{name}b")
    if word:
        return _WORDS.get(word.lower())
    return None


_LOCK = r"(?P<lock>neo-?\s?panamax|panamax)"
_SLOT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    # "increasing the total number of daily transits within ... to 33";
    # "increase in the total number of daily booking slots to 36"; "total daily capacity to 33"
    ("total", re.compile(
        r"\btotal\s+(?:daily\s+)?(?:number\s+of\s+(?:daily\s+)?(?:booking\s+)?(?:slots|transits|daily\s+transits)|capacity)\b"
        rf"[^.;]{{0,90}}?\b(?:to|at)\s+{_num('n')}(?=\s*(?:transit\s+|booking\s+|daily\s+)?(?:slots|transits|vessels|per\s+day|,|\.|$|\s+in\b))",
        re.IGNORECASE)),
    # "the number of booking slots will (further) be reduced to 25"
    ("total", re.compile(
        r"\bnumber\s+of\s+(?:daily\s+)?booking\s+slots\s+will\s+(?:further\s+)?be\s+(?:further\s+)?"
        rf"(?:reduced|increased|adjusted)\s+(?:further\s+)?to\s+{_num('n')}",
        re.IGNORECASE)),
    # "the number of booking slots for the Panamax locks will be reduced to 17";
    # "the number of daily slots available at the Neopanamax Locks will be adjusted to nine (9)"
    ("lock", re.compile(
        rf"\bnumber\s+of\s+(?:daily\s+)?(?:booking\s+)?slots\s+(?:available\s+)?(?:at|in|for)\s+the\s+{_LOCK}\s+locks\s+"
        rf"will\s+(?:be\s+)?(?:reduced|increased|adjusted|set)\s+to\s+{_num('n')}",
        re.IGNORECASE)),
    # "the 20 slots for the Panamax locks will be reinstated"
    ("lock", re.compile(
        rf"\bthe\s+{_num('n')}\s+(?:booking\s+)?slots\s+for\s+the\s+{_LOCK}\s+locks\s+will\s+be\s+reinstated",
        re.IGNORECASE)),
]
_SUPERS_REGULARS: list[re.Pattern[str]] = [
    # "the total number of slots available to supers and regulars will be 13 and 3 respectively"
    re.compile(
        rf"\bslots\s+available\s+(?:to|for)\s+supers\s+and\s+regulars?\s+(?:vessels\s+)?will\s+be\s+{_num('s')}\s+and\s+{_num('r')}\s+respectively",
        re.IGNORECASE),
    # "the number of slots available for supers will be reduced to 10, and the number of
    # slots for regulars will be reduced to 4"
    re.compile(
        rf"\bslots\s+(?:available\s+)?for\s+supers\s+will\s+be\s+(?:reduced|increased|adjusted)\s+to\s+{_num('s')}"
        rf"\s*,?\s+and\s+the\s+number\s+of\s+slots\s+(?:available\s+)?for\s+regulars?(?:\s+vessels)?\s+will\s+be\s+(?:reduced|increased|adjusted)\s+to\s+{_num('r')}",
        re.IGNORECASE),
    # "the 20 slots for supers and the 6 slots for regular vessels will be reinstated"
    re.compile(
        rf"\bthe\s+{_num('s')}\s+slots\s+for\s+supers\s+and\s+the\s+{_num('r')}\s+slots\s+for\s+regulars?(?:\s+vessels)?\s+will\s+be\s+reinstated",
        re.IGNORECASE),
]
# "in a distribution of 10 slots for Neopanamax, 20 for Super and 6 for Regular vessels"
_DISTRIBUTION = re.compile(
    rf"\bdistribution\s+of\s+{_num('n')}\s+slots\s+for\s+neo-?\s?panamax\s*,\s*{_num('s')}\s+(?:slots\s+)?for\s+supers?\s*,?\s+and\s+{_num('r')}\s+(?:slots\s+)?for\s+regulars?",
    re.IGNORECASE,
)
# "increasing daily capacity from nine to ten slots" (lock named earlier in the sentence)
_CAPACITY_FROM_TO = re.compile(
    rf"\b(?:increas|reduc|adjust)\w*\s+(?P<total>total\s+)?daily\s+capacity\s+from\s+{_num('a')}\s+to\s+{_num('n')}\s+(?:transit\s+)?slots",
    re.IGNORECASE,
)
# "the daily transit capacity will be adjusted to an average of 32 vessels per day"
_TRANSIT_CAPACITY = re.compile(
    rf"\b(?:daily\s+)?transit\s+capacity\s+will\s+be\s+(?:adjusted|reduced|increased|set)\s+to\s+(?:an\s+average\s+of\s+|approximately\s+)?{_num('n')}\s+vessels",
    re.IGNORECASE,
)
_LIMIT_WORDS = re.compile(r"per\s+customer|no\s+more\s+than|per\s+direction|may\s+not\s+exceed|auction", re.IGNORECASE)

_LANE = re.compile(
    r"\b(?P<lane>west|east|center|centre|middle)\s+lanes?\s+of\s+(?:the\s+)?"
    r"(?P<lock>gatun|pedro\s+miguel|miraflores|agua\s+clara|cocol[ií])\s+locks\b",
    re.IGNORECASE,
)
_BOTH_LANES = re.compile(
    r"\bboth\s+lanes\s+of\s+(?:the\s+)?(?P<lock>gatun|pedro\s+miguel|miraflores)\s+locks\b", re.IGNORECASE
)
_SINGLE_LANE_LOCK = re.compile(
    r"\b(?P<lock>agua\s+clara|cocol[ií])\s+locks\s+will\s+be\s+(?:out\s+of\s+service|closed)", re.IGNORECASE
)
_OUTAGE_WORDS = re.compile(r"out\s+of\s+service|maintenance|outage|dry\s+chamber|closed|unavailable", re.IGNORECASE)
_LOCK_MEASURE = {
    "gatun": "lane_outage_gatun",
    "pedro miguel": "lane_outage_pedro_miguel",
    "miraflores": "lane_outage_miraflores",
    "agua clara": "lane_outage_agua_clara",
    "cocoli": "lane_outage_cocoli",
    "cocolí": "lane_outage_cocoli",
}
_REVISION_WORDS = re.compile(
    r"postpon|suspen|cancel|replac|correct|update|move\s+forward|bring\s+forward|brought\s+forward|supersed",
    re.IGNORECASE,
)
_REMAIN = re.compile(r"\bremains?\s+in\s+effect\b", re.IGNORECASE)
_CONDITION_UNTIL = re.compile(
    r"\b(?:this|the|these)\s+(?:condition|measure|reduction|distribution|restriction)s?\s+will\s+remain\s+in\s+effect\s+until\b",
    re.IGNORECASE,
)
_REMAIN_AT = re.compile(r"\bremains?\s+at\s*$", re.IGNORECASE)
_POSTPONING = re.compile(r"postpon|suspen|cancel|rescind|withdr", re.IGNORECASE)
# "Vessels arriving after March 13 ... may be allowed to transit": a condition, not a step.
_CONDITIONAL = re.compile(r"\bvessels\s+arriving\b|\bmay\s+be\s+allowed\b", re.IGNORECASE)
_PAST = re.compile(r"\bsince\b|\bcurrent(?:ly)?\b|\bover\b|\babove\b|\bbelow\b|\bup\s+to\b", re.IGNORECASE)


# --------------------------------------------------------------------------------------
# Rows before chaining
# --------------------------------------------------------------------------------------


@dataclass
class _Step:
    measure: str
    value: float
    start: pd.Timestamp
    end: pd.Timestamp | None
    note: str
    origin: str  # prose | table | implied
    explicit_end: bool = False


@dataclass
class _Postponed:
    measure: str
    original: pd.Timestamp | None
    new: pd.Timestamp | None


def _short(sentence: str, limit: int = 160) -> str:
    sentence = re.sub(r"\s+", " ", sentence).strip()
    return sentence if len(sentence) <= limit else sentence[: limit - 3].rstrip() + "..."


def _start_cues(cues: Sequence[_Cue]) -> list[_Cue]:
    return [cue for cue in cues if cue.kind in ("start", "range")]


def _nearest_cue(cues: Sequence[_Cue], pos: int) -> _Cue | None:
    before = [cue for cue in _start_cues(cues) if cue.pos < pos]
    if before:
        return before[-1]
    after = [cue for cue in _start_cues(cues) if cue.pos > pos]
    return after[0] if after else None


def _inherited_cue(cue_lists: Sequence[list[_Cue]], index: int) -> _Cue | None:
    """The governing date of a sentence that states none: the nearest earlier sentence's.

    If that sentence states one period, its range is taken; if several (A-42-2026 rolls one
    slot out over three booking windows), only its first booking-date start.
    """
    for back in range(1, 5):
        if index - back < 0:
            break
        starts = _start_cues(cue_lists[index - back])
        if not starts:
            continue
        if len(starts) == 1:
            return starts[0]
        booking = [cue for cue in starts if cue.booking]
        first = (booking or starts)[0]
        return _Cue(first.pos, "start", first.start, None, first.booking)
    return None


def _lock_sets(text: str) -> set[str]:
    found = set()
    if _NEO.search(text):
        found.add("neo")
    if _PMX.search(text):
        found.add("pmx")
    return found


# Where the phrase that qualifies a value ends: "44.0 feet) TFW for vessels transiting the
# Neopanamax locks | and 12.04m (39.5 feet) ...".
_CLAUSE_END = re.compile(r"[,;]|\band\b|\bwhich\b|\buntil\b|\bscheduled\b", re.IGNORECASE)


def _value_locks(sentence: str, values: Sequence[re.Match[str]]) -> list[str | None]:
    """The lock set each draft value belongs to: ``neo``, ``pmx``, or ``None`` if unknown.

    The phrase right after a value ("... TFW for vessels transiting the Panamax locks") is
    read first, then the phrase before it back to the previous value's phrase ("the
    maximum authorized draft for the Neopanamax locks will be ..."). A phrase naming both
    lock sets is ambiguous, and so is a value with no lock of its own in a sentence that
    names both: those get ``"?"`` and are not emitted.
    """
    names_both = _lock_sets(sentence) == {"neo", "pmx"}
    out: list[str | None] = []
    previous_end = 0
    for index, match in enumerate(values):
        hi = values[index + 1].start() if index + 1 < len(values) else len(sentence)
        tail = sentence[match.end(): hi]
        cut = _CLAUSE_END.search(tail)
        tail_end = match.end() + (cut.start() if cut else min(len(tail), 80))
        trailing = _lock_sets(sentence[match.end(): tail_end])
        leading = _lock_sets(sentence[max(previous_end, match.start() - 140): match.start()])
        previous_end = tail_end
        if len(trailing) == 1:
            out.append(next(iter(trailing)))
        elif trailing:
            out.append("?")
        elif len(leading) == 1:
            out.append(next(iter(leading)))
        elif leading or names_both:
            out.append("?")
        else:
            out.append(None)
    return out


def _draft_steps(
    sentence: str, cues: list[_Cue], announced: pd.Timestamp, default_lock: list[str]
) -> tuple[list[_Step], list[_Postponed]]:
    if not re.search(r"\bmaximum\b", sentence, re.IGNORECASE) or not re.search(r"\bdraft", sentence, re.IGNORECASE):
        return [], []
    values = [
        match for match in _DRAFT_VALUE.finditer(sentence)
        if not _PAST.search(sentence[max(0, match.start() - 25): match.start()])
    ]
    if not values:
        return [], []
    if _CONDITIONAL.search(sentence):
        return [], []
    # A suspended or cancelled step is a postponement with no new date.
    postponing = bool(_POSTPONING.search(sentence))
    originals = [cue for cue in cues if cue.kind == "original"]
    untils = [cue for cue in cues if cue.kind == "until"]
    steps: list[_Step] = []
    postponed: list[_Postponed] = []
    note = _short(sentence)
    locks = _value_locks(sentence, values)
    for index, match in enumerate(values):
        hi = values[index + 1].start() if index + 1 < len(values) else len(sentence)
        if locks[index] == "?":
            continue  # a wrong lock set is worse than no value
        lock = locks[index] or default_lock[0]
        default_lock[0] = lock
        measure = "draft_neopanamax_ft" if lock == "neo" else "draft_panamax_ft"
        feet = float(match.group("feet"))
        segment = sentence[match.end(): hi]
        if postponing:
            original = originals[min(index, len(originals) - 1)].start if originals else None
            new = untils[0].start if untils else None
            postponed.append(_Postponed(measure, original, new))
            if new is not None:
                steps.append(_Step(measure, feet, new, None, note, "prose"))
            continue
        # "X for the Neopanamax locks and Y for the Panamax locks will remain in effect": a
        # shared predicate after the last value also governs the earlier ones, unless a
        # value has a start date of its own.
        later = _REMAIN.search(sentence, match.end())
        shared = later is not None and not any(
            cue.kind in ("start", "range") and cue.pos < later.start() for cue in cues
        )
        if (
            _REMAIN.search(segment)
            or shared
            or _REMAIN_AT.search(sentence[max(0, match.start() - 20): match.start()])
        ):
            after = [cue for cue in cues if cue.pos > match.end() and cue.kind in ("until", "open")]
            end = after[0].start if after and after[0].kind == "until" else None
            steps.append(_Step(measure, feet, announced, end, note, "prose", explicit_end=end is not None))
            continue
        cue = _nearest_cue(cues, match.start())
        if cue is None:
            continue
        steps.append(_Step(measure, feet, cue.start, cue.end, note, "prose", explicit_end=cue.end is not None))
    return steps, postponed


def _slot_values(sentence: str) -> list[tuple[int, str, float]]:
    """``(position, measure, value)`` for every slot or capacity number the sentence sets."""
    found: list[tuple[int, str, float]] = []

    def keep(match: re.Match[str]) -> bool:
        return not _LIMIT_WORDS.search(match.group(0))

    for kind, pattern in _SLOT_PATTERNS:
        for match in pattern.finditer(sentence):
            value = _value(match, "n")
            if value is None or not keep(match):
                continue
            if kind == "total":
                found.append((match.start(), "booking_slots_total", float(value)))
            else:
                lock = "neo" if _NEO.fullmatch(match.group("lock")) else "pmx"
                found.append((match.start(), f"booking_slots_{'neopanamax' if lock == 'neo' else 'panamax'}", float(value)))
    for pattern in _SUPERS_REGULARS:
        for match in pattern.finditer(sentence):
            supers, regulars = _value(match, "s"), _value(match, "r")
            if supers is not None and regulars is not None and keep(match):
                found.append((match.start(), "booking_slots_panamax", float(supers + regulars)))
    for match in _DISTRIBUTION.finditer(sentence):
        neo, supers, regulars = _value(match, "n"), _value(match, "s"), _value(match, "r")
        if None not in (neo, supers, regulars):
            found.append((match.start(), "booking_slots_neopanamax", float(neo)))
            found.append((match.start() + 1, "booking_slots_panamax", float(supers + regulars)))
    for match in _CAPACITY_FROM_TO.finditer(sentence):
        value = _value(match, "n")
        if value is None:
            continue
        if match.group("total"):
            found.append((match.start(), "booking_slots_total", float(value)))
            continue
        before = sentence[: match.start()]
        named = [(m.start(), "neo") for m in _NEO.finditer(before)] + [
            (m.start(), "fam") for m in _PMX_FAMILY.finditer(before)
        ]
        if not named:
            continue
        lock = max(named)[1]
        if lock == "neo":  # a Panamax-family change names supers or regulars, not a lock total
            found.append((match.start(), "booking_slots_neopanamax", float(value)))
    for match in _TRANSIT_CAPACITY.finditer(sentence):
        value = _value(match, "n")
        if value is not None and not _PAST.search(sentence[: match.start()][-60:]):
            found.append((match.start(), "transit_capacity_daily", float(value)))
    # A total may be matched by two patterns at the same place; keep one per (pos, measure).
    unique = {(pos, measure): value for pos, measure, value in found}
    return sorted((pos, measure, value) for (pos, measure), value in unique.items())


def _lane_steps(sentence: str, cues: list[_Cue]) -> list[_Step]:
    if not _OUTAGE_WORDS.search(sentence):
        return []
    lanes: dict[str, set[str]] = {}
    for match in _LANE.finditer(sentence):
        lock = re.sub(r"\s+", " ", match.group("lock").lower())
        lanes.setdefault(lock, set()).add(match.group("lane").lower())
    for match in _BOTH_LANES.finditer(sentence):
        lock = re.sub(r"\s+", " ", match.group("lock").lower())
        lanes.setdefault(lock, set()).update({"first", "second"})
    for match in _SINGLE_LANE_LOCK.finditer(sentence):
        lock = re.sub(r"\s+", " ", match.group("lock").lower())
        lanes.setdefault(lock, set()).add("only")
    if not lanes:
        return []
    ranges = [cue for cue in cues if cue.kind == "range"]
    if len(ranges) != 1:
        return []  # an outage is always bounded; without one stated period, emit nothing
    period = ranges[0]
    return [
        _Step(_LOCK_MEASURE[lock], float(len(names)), period.start, period.end, _short(sentence),
              "prose", explicit_end=True)
        for lock, names in lanes.items()
        if lock in _LOCK_MEASURE
    ]


def _table_header_range(header: str, announced: pd.Timestamp) -> _Cue | None:
    cues = [cue for cue in _cues(header, announced) if cue.kind in ("start", "range")]
    booking = [cue for cue in cues if cue.booking] or cues
    return booking[-1] if booking else None


def _row_total(cells: list[int]) -> int | None:
    """The row's TOTAL if its cells add up to it (with or without a subtotal column)."""
    if len(cells) < 2:
        return None
    if sum(cells[:-1]) == cells[-1]:
        return cells[-1]
    if len(cells) >= 4 and sum(cells[:-3]) == cells[-3] and cells[-3] + cells[-2] == cells[-1]:
        return cells[-1]
    return None


def _locks_changing(prose: str) -> set[str]:
    """Lock sets whose slots the prose says are changing: a slot named with one lock set."""
    named: set[str] = set()
    for match in re.finditer(r"\bslots?\b", prose, re.IGNORECASE):
        window = prose[match.end(): match.end() + 45]
        neo = bool(_NEO.search(window))
        family = bool(_PMX_FAMILY.search(window))
        if neo and not family:
            named.add("neo")
        elif family and not neo:
            named.add("pmx")
    return named


def _table_steps(body: _Body, announced: pd.Timestamp) -> list[_Step]:
    if not body.tables:
        return []
    prose = body.prose
    changing = _locks_changing(prose)
    paired = len(body.headers) == len(body.tables)
    booking_dates = [
        hit.date
        for hit in _date_hits(prose, announced)
        if re.search(r"\b(?:booking|transit)\s+dates?\s+(?:(?:from|beginning|starting)\s+(?:on\s+)?)?$",
                     prose[max(0, hit.pos - 40): hit.pos], re.IGNORECASE)
    ]
    steps: list[_Step] = []
    for index, table in enumerate(body.tables):
        header: _Header | None
        if paired:
            header = body.headers[index]
        else:
            earlier = [h for h in body.headers if h.line < table.line]
            header = earlier[-1] if earlier else None
        period: _Cue | None = None
        note = "table"
        if header is not None:
            period = _table_header_range(header.text, announced)
            note = f"table: {_short(header.text, 100)}"
            if period is not None and _FURTHER_NOTICE.search(header.text):
                period = _Cue(period.pos, "start", period.start, None, period.booking)
        if period is None and booking_dates:
            # The table is the whole new distribution, in place once its last piece is.
            period = _Cue(0, "start", max(booking_dates), None, True)
            note = "table; dated by the latest booking/transit date in the text"
        if period is None:
            ranges = [
                cue for cue in _cues(prose[: table.prose_offset], announced) if cue.kind == "range"
            ]
            if ranges:
                period = ranges[-1]
                note = "table; dated by the period stated just before it"
        if period is None:
            continue
        total = table.rows.get("total")
        total_value = _row_total(total) if total else None
        if total_value is None:
            continue
        explicit = period.end is not None
        steps.append(_Step("booking_slots_total", float(total_value), period.start, period.end,
                           note, "table", explicit))
        parts = {label: _row_total(table.rows[label]) if label in table.rows else None
                 for label in ("neopanamax", "supers", "regulars")}
        if None in parts.values() or sum(parts.values()) != total_value:
            continue
        if "neo" in changing:
            steps.append(_Step("booking_slots_neopanamax", float(parts["neopanamax"]), period.start,
                               period.end, note, "table", explicit))
        if "pmx" in changing:
            steps.append(_Step("booking_slots_panamax", float(parts["supers"] + parts["regulars"]),
                               period.start, period.end, note, "table", explicit))
    return steps


def _draft_table_steps(body: _Body, announced: pd.Timestamp, default_lock: str) -> list[_Step]:
    steps: list[_Step] = []
    for date_text, rest, until, section in body.draft_rows:
        value = _DRAFT_VALUE.search(rest)
        hits = _date_hits(date_text, announced)
        if value is None or not hits:
            continue
        after = rest[value.end():]
        if _PMX.search(after) and not _NEO.search(after):
            lock = "pmx"
        elif _NEO.search(after):
            lock = "neo"
        else:
            lock = section or default_lock
        measure = "draft_neopanamax_ft" if lock == "neo" else "draft_panamax_ft"
        feet = float(value.group("feet"))
        if until:
            steps.append(_Step(measure, feet, announced, hits[0].date, f"table: Until {date_text}",
                               "table", True))
        else:
            steps.append(_Step(measure, feet, hits[0].date, None, f"table: {date_text}", "table"))
    return steps


def _chain(steps: list[_Step]) -> list[_Step]:
    """Per measure: end each open step the day before the next starts, merge equal neighbours."""
    out: list[_Step] = []
    for measure in dict.fromkeys(step.measure for step in steps):
        mine = sorted((s for s in steps if s.measure == measure), key=lambda s: s.start)
        for index, step in enumerate(mine):
            if step.end is None and index + 1 < len(mine):
                step.end = mine[index + 1].start - pd.Timedelta(days=1)
        merged: list[_Step] = []
        for step in mine:
            last = merged[-1] if merged else None
            if (
                last is not None
                and last.value == step.value
                and last.end is not None
                and last.end + pd.Timedelta(days=1) == step.start
            ):
                last.end = step.end
                last.explicit_end = step.explicit_end
                continue
            merged.append(step)
        out.extend(merged)
    return out


def _dedupe(steps: list[_Step]) -> list[_Step]:
    """One step per (measure, start): prose beats table, the first sentence beats later ones."""
    rank = {"prose": 0, "implied": 1, "table": 2}
    chosen: dict[tuple[str, pd.Timestamp], _Step] = {}
    for step in sorted(steps, key=lambda s: rank[s.origin]):
        key = (step.measure, step.start)
        if key not in chosen:
            chosen[key] = step
        elif step.end is not None and chosen[key].end is None and step.value == chosen[key].value:
            chosen[key].end, chosen[key].explicit_end = step.end, step.explicit_end
    return list(chosen.values())


def _schedule(
    steps: list[_Step], measure: str, *, open_days: int = 60
) -> dict[pd.Timestamp, float]:
    """Day -> value for one measure's chained steps; an open end covers ``open_days`` days."""
    mine = [s for s in steps if s.measure == measure]
    if not mine:
        return {}
    days: dict[pd.Timestamp, float] = {}
    for step in sorted(mine, key=lambda s: s.start):
        last = step.end if step.end is not None else step.start + pd.Timedelta(days=open_days - 1)
        for day in pd.date_range(step.start, last):
            days[day] = step.value
    return days


def _tables_conflict(prose: list[_Step], table: list[_Step]) -> bool:
    for measure in {s.measure for s in table} & {s.measure for s in prose}:
        # An open-ended prose step says nothing about days a later table step covers.
        said = _schedule(_chain([_copy(s) for s in prose]), measure, open_days=1)
        shown = _schedule(_chain([_copy(s) for s in table]), measure)
        if any(day in said and said[day] != value for day, value in shown.items()):
            return True
    return False


def _copy(step: _Step) -> _Step:
    return _Step(step.measure, step.value, step.start, step.end, step.note, step.origin, step.explicit_end)


def _empty() -> pd.DataFrame:
    return announcements.validate_announcements(
        pd.DataFrame({column: [] for column in ANNOUNCEMENT_COLUMNS}), measures=list(ACP_MEASURES)
    )


def parse_advisory(text: str, *, prior: pd.DataFrame | None = None) -> pd.DataFrame:
    """One advisory's text to :data:`announcements.ANNOUNCEMENT_COLUMNS` rows. Pure.

    ``prior`` is every announcement parsed from earlier documents; it is read only to fill
    the gap a postponement leaves when the document does not restate the value then in
    force. A document that sets no measure yields zero rows. Raises ``ValueError`` if the
    text has no advisory header.
    """
    header = parse_header(text)
    if header is None:
        raise ValueError("no 'Advisory to Shipping No. A-nn-yyyy' header with a date")
    source_id, announced, offset = header
    body, subject = _split_body(text, offset)
    default_lock = ["pmx" if _PMX.search(subject) and not _NEO.search(subject) else "neo"]

    sentences = _sentences(body.prose)
    cue_lists = [_cues(sentence, announced) for _, sentence in sentences]
    prose_steps: list[_Step] = []
    postponed: list[_Postponed] = []
    revises: list[str] = []
    per_sentence: list[list[_Step]] = []
    for index, (_, sentence) in enumerate(sentences):
        cues = cue_lists[index]
        mine: list[_Step] = []
        drafts, moved = _draft_steps(sentence, cues, announced, default_lock)
        mine.extend(drafts)
        postponed.extend(moved)
        for pos, measure, value in _slot_values(sentence):
            if _REMAIN.search(sentence[pos:]):
                after = [c for c in cues if c.pos > pos and c.kind in ("until", "open")]
                end = after[0].start if after and after[0].kind == "until" else None
                mine.append(_Step(measure, value, announced, end, _short(sentence), "prose", end is not None))
                continue
            cue = _nearest_cue(cues, pos) or _inherited_cue(cue_lists, index)
            if cue is None:
                continue
            mine.append(_Step(measure, value, cue.start, cue.end, _short(sentence), "prose", cue.end is not None))
        mine.extend(_lane_steps(sentence, cues))

        # "This condition will remain in effect until August 21": ends what was just set.
        if not mine and _CONDITION_UNTIL.search(sentence):
            until = [c for c in cues if c.kind == "until"]
            if until:
                for earlier in per_sentence[-2:]:
                    for step in earlier:
                        if step.end is None and step.start <= until[0].start:
                            step.end, step.explicit_end = until[0].start, True
        if _REVISION_WORDS.search(sentence):
            for number, year in _ADVISORY_REF.findall(sentence):
                revises.append(_advisory_id(number, year))
        per_sentence.append(mine)
        prose_steps.extend(mine)

    table_steps = _table_steps(body, announced) + _draft_table_steps(body, announced, default_lock[0])
    if table_steps and _tables_conflict(prose_steps, table_steps):
        table_steps = []
    steps = _chain(_dedupe(prose_steps + table_steps))

    # A postponed step leaves the value then in force running until its new date.
    implied: list[_Step] = []
    for move in postponed:
        if move.original is None:
            continue
        gap_end = move.new - pd.Timedelta(days=1) if move.new is not None else move.original
        if gap_end < move.original:
            continue
        covered = _schedule(steps, move.measure)
        gap = pd.date_range(move.original, gap_end)
        if all(day in covered for day in gap):
            continue
        if prior is None or prior.empty:
            continue
        before = announced - pd.Timedelta(days=1)
        known = announcements.resolve(
            prior, as_of=before, start=move.original - pd.Timedelta(days=1), end=move.original,
            measures=[move.measure],
        )
        value = known["value"].iloc[0]
        if pd.isna(value):
            continue
        scheduler = known["source_id"].iloc[1]
        if scheduler:
            revises.append(str(scheduler))
        implied.append(
            _Step(move.measure, float(value), move.original,
                  gap_end if move.new is not None else None,
                  f"implied: postponing the {move.original.date()} step leaves {value:g} in force",
                  "implied", move.new is not None)
        )
    if implied:
        steps = _chain(_dedupe(steps + implied))

    steps = [s for s in steps if s.end is None or s.end >= announced]
    if not steps:
        return _empty()
    revised = ";".join(dict.fromkeys(r for r in revises if r != source_id))
    frame = pd.DataFrame(
        {
            "source_id": source_id,
            "announced_on": announced,
            "measure": [s.measure for s in steps],
            "value": [s.value for s in steps],
            "effective_from": [s.start for s in steps],
            "effective_to": [s.end if s.end is not None else pd.NaT for s in steps],
            "action": "set",
            "revises": revised,
            "note": [s.note for s in steps],
        }
    )
    frame = frame.sort_values(["measure", "effective_from"], kind="stable")
    return announcements.validate_announcements(frame, measures=list(ACP_MEASURES), name=source_id)


def parse_texts(texts: Mapping[str, str]) -> pd.DataFrame:
    """Many documents, parsed in announcement order with the archive so far as ``prior``.

    ``texts`` maps any key (a URL, a file name) to extracted text. Documents are identified
    by the advisory number in their own header; two keys holding the same advisory are
    parsed once (the first in key order). A text without a header is skipped with a
    warning.
    """
    documents: list[tuple[pd.Timestamp, int, str, str]] = []
    seen: set[str] = set()
    for key in sorted(texts):
        text = texts[key]
        header = parse_header(text or "")
        if header is None:
            warnings.warn(f"acp_advisories: no advisory header in {key!r}; skipped", stacklevel=2)
            continue
        source_id, announced, _ = header
        if source_id in seen:
            continue
        seen.add(source_id)
        number = int(source_id.split("-")[1])
        documents.append((announced, number, source_id, text))
    documents.sort(key=lambda doc: (doc[0], doc[1]))

    frames: list[pd.DataFrame] = []
    prior = _empty()
    for _, _, _, text in documents:
        parsed = parse_advisory(text, prior=prior)
        if len(parsed):
            frames.append(parsed)
            prior = announcements.validate_announcements(
                pd.concat(frames, ignore_index=True), measures=list(ACP_MEASURES)
            )
    return prior


# --------------------------------------------------------------------------------------
# Network
# --------------------------------------------------------------------------------------


def _get(client: httpx.Client, url: str) -> bytes:
    """GET with backoff; any final failure raises."""
    last: object = None
    for attempt in range(RETRIES):
        if attempt:
            fetch._sleep(2.0**attempt)
        try:
            response = client.get(url)
        except httpx.TransportError as exc:
            last = exc
            continue
        if response.status_code in (429, 500, 502, 503, 504):
            last = response.status_code
            continue
        if response.status_code != 200:
            raise FetchError(f"{response.status_code} from {fetch.redact(url)}")
        return response.content
    raise FetchError(f"giving up on {fetch.redact(url)} after {RETRIES} attempts: {last}")


def _cache_stem(url: str) -> str:
    name = Path(urlparse(url).path).name or "advisory"
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).stem)[:100]
    return f"{stem}_{hashlib.sha256(url.encode('utf-8')).hexdigest()[:8]}"


def _cached_text(client: httpx.Client, url: str, cache: Path, pause: list[bool]) -> str:
    """The PDF's text, downloading the PDF only if it is not cached yet."""
    stem = _cache_stem(url)
    text_path = cache / f"{stem}.txt"
    if text_path.is_file():
        return text_path.read_text(encoding="utf-8")
    pdf_path = cache / f"{stem}.pdf"
    if not pdf_path.is_file():
        if pause[0]:
            fetch._sleep(REQUEST_PAUSE_SECONDS)
        pause[0] = True
        body = _get(client, url)
        partial = pdf_path.with_suffix(".part")
        partial.write_bytes(body)
        partial.replace(pdf_path)
    text = extract_text(pdf_path.read_bytes())
    text_path.write_text(text, encoding="utf-8")
    return text


class AcpAdvisoriesSource:
    """``features.CovariateSource`` for the ACP advisory archive."""

    meta = features.SourceMeta(
        name=NAME,
        url=INDEX_URL,
        licence="No licence statement found (unverified); fetched at run time, not committed.",
        cadence="Irregular: an advisory whenever an operational rule changes (about 40 a year).",
        publication=(
            "Each advisory is available on the date printed in its header (announced_on), "
            "never the index label or page footers. A _lead{N}w row for week W is the value "
            "the archive stated for W's days as of W - 7N days; available_at is the latest "
            "announced_on among the documents that set it (weekly_at_lead)."
        ),
        lead=(
            "Varies by document: typically 2-6 weeks between announcement and effective date "
            "for drafts and slot changes, 0 for 'effective immediately'. Features are read at "
            "fixed leads of 2 and 4 weeks, by variable name."
        ),
        geographies=(GEOGRAPHY,),
        variables=tuple(f"{measure}_lead{lead}w" for lead in LEAD_WEEKS for measure in ACP_MEASURES),
        notes=(
            "Lane outages default to 0 lanes out when no document covers a day; other "
            "measures have no default. Measures and units: announcements.ACP_MEASURES."
        ),
    )

    def fetch(
        self,
        *,
        start: date,
        end: date,
        snapshot_date: date | None = None,
        client: Any | None = None,
        categories: Iterable[str] = DEFAULT_CATEGORIES,
    ) -> pd.DataFrame:
        """Harvest the index, download new PDFs politely, return one row per document.

        Index rows are filtered by their listed ``year`` to ``[start.year, end.year]`` and
        by category. PDFs and their extracted text are cached under
        ``fetch.CACHE_DIR / "acp"``, so a re-run downloads only PDFs it has not seen; a
        download waits ``REQUEST_PAUSE_SECONDS`` after the previous one. The index itself
        is fetched every time (the archive only grows).
        """
        owned = client is None
        client = client or httpx.Client(
            timeout=fetch.DEFAULT_TIMEOUT,
            headers={"User-Agent": fetch.USER_AGENT},
            follow_redirects=True,
        )
        cache = fetch.CACHE_DIR / "acp"
        cache.mkdir(parents=True, exist_ok=True)
        try:
            page = _get(client, INDEX_URL).decode("utf-8", errors="replace")
            stamp = datetime.now(UTC).date().isoformat()
            (cache / f"index_{stamp}.html").write_text(page, encoding="utf-8")
            index = parse_index(page)
            wanted = set(categories)
            in_years = index["year"].between(start.year, end.year).fillna(False).astype(bool)
            in_categories = index["categories"].map(lambda cats: bool(wanted & set(cats.split(";"))))
            index = index.loc[in_years & in_categories].reset_index(drop=True)
            pause = [True]  # the index request just went out
            texts = [_cached_text(client, url, cache, pause) for url in index["url"]]
        finally:
            if owned:
                client.close()

        raw = index.assign(text=texts)
        headers = [parse_header(text) for text in texts]
        raw["source_id"] = pd.array([h[0] if h else None for h in headers], dtype="string")
        raw["announced_on"] = pd.to_datetime([h[1] if h else pd.NaT for h in headers])
        raw = raw.reindex(columns=list(RAW_COLUMNS))
        if len(raw):
            fetch.write_snapshot(
                raw,
                source=NAME,
                sort_by=["url"],
                url=INDEX_URL,
                snapshot_date=snapshot_date,
                date_col="announced_on",
                note=f"{len(raw)} advisories, index years {start.year}-{end.year}",
            )
        return raw

    def to_features(self, raw: pd.DataFrame) -> pd.DataFrame:
        """Pure: documents to lead-2 and lead-4 weekly features for every ACP measure."""
        texts = {str(key): str(text) for key, text in zip(raw["url"], raw["text"], strict=True)
                 if isinstance(text, str)}
        parsed = parse_texts(texts)
        if parsed.empty:
            return features.validate_features(
                pd.DataFrame({column: [] for column in features.FEATURE_COLUMNS}), source=NAME
            )
        first = parsed["effective_from"].min()
        # Far enough that the newest document reaches every lead.
        last = max(
            parsed["effective_from"].max(),
            parsed["effective_to"].max() if parsed["effective_to"].notna().any() else first,
            parsed["announced_on"].max() + pd.Timedelta(days=7 * max(LEAD_WEEKS)),
        )
        weeks = pd.date_range(
            features.week_start_of(pd.DatetimeIndex([first]))[0],
            features.week_start_of(pd.DatetimeIndex([last]))[0],
            freq="7D",
        )
        blocks = [
            announcements.weekly_at_lead(
                parsed,
                source=NAME,
                geography=GEOGRAPHY,
                variables={measure: measure for measure in ACP_MEASURES},
                weeks=weeks,
                lead_weeks=lead,
                defaults={measure: 0.0 for measure in LANE_MEASURES},
            )
            for lead in LEAD_WEEKS
        ]
        return features.validate_features(pd.concat(blocks, ignore_index=True), source=NAME)


SOURCE = AcpAdvisoriesSource()

