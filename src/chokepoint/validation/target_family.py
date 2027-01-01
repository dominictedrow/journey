"""Validate PortWatch's AIS-derived counts against canal and strait authority counts.

**These are validation series only, never features** (D-019). A transit count from a canal
authority is the target in another costume, so nothing in this module may be imported by
``models/``, ``features.py`` or any ``sources/`` module. ``tests/test_target_family.py``
enforces that.

Interface frozen by the lead (S07). Builders fill in the bodies and must not change a
signature, a column name or a constant's meaning.

The long validation schema, one row per authority-reported period:

``chokepoint``   PortWatch id, e.g. ``chokepoint3`` (Bosporus).
``period_start`` first day the count covers, inclusive, ``datetime64[ns]``.
``period_end``   last day the count covers, inclusive, ``datetime64[ns]``.
``source``       e.g. ``turkish_straits``, ``acp_fytd``.
``transits``     vessels counted in the period, float64 (the authority's total, all types).
``published_at`` when the figure was published, ``NaT`` if unknown. Reported, not used for
                 scoring: validation is retrospective, so publication lag does not matter here.
``note``         free text: file name, sheet, row label.
"""

from __future__ import annotations

import re
import unicodedata
import zipfile
from collections.abc import Iterable
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlsplit
from xml.etree import ElementTree

import numpy as np
import pandas as pd

__all__ = [
    "COMPARISON_COLUMNS",
    "VALIDATION_COLUMNS",
    "ValidationError",
    "acp_monthly_from_fytd",
    "acp_operations_summary_urls",
    "compare_to_portwatch",
    "parse_acp_operations_summary",
    "parse_turkish_straits_xls",
    "summarise",
    "turkish_straits_file_urls",
]

VALIDATION_COLUMNS: tuple[str, ...] = (
    "chokepoint", "period_start", "period_end", "source", "transits", "published_at", "note",
)

#: One row per validation period, with PortWatch summed over exactly the same days.
COMPARISON_COLUMNS: tuple[str, ...] = (
    "chokepoint", "source", "period_start", "period_end", "days",
    "portwatch_transits", "validation_transits", "ratio", "pct_diff", "portwatch_days_missing",
)

BOSPORUS = "chokepoint3"
PANAMA = "chokepoint2"


class ValidationError(ValueError):
    """A validation file or frame that does not have the shape this module expects."""


# --------------------------------------------------------------------------------------
# Private helpers
# --------------------------------------------------------------------------------------

_SPREADSHEET_SUFFIXES = (".xls", ".xlsx")

#: English month names as they appear after the "/" in the workbooks' month labels
#: ("Ocak / January", "Mart/ March", "Aralık /December").
_MONTHS = (
    "JANUARY", "FEBRUARY", "MARCH", "APRIL", "MAY", "JUNE",
    "JULY", "AUGUST", "SEPTEMBER", "OCTOBER", "NOVEMBER", "DECEMBER",
)
_TR_MONTHS = (
    "OCAK", "SUBAT", "MART", "NISAN", "MAYIS", "HAZIRAN",
    "TEMMUZ", "AGUSTOS", "EYLUL", "EKIM", "KASIM", "ARALIK",
)

#: The one layout seen in the real files (2020-III .xlsx; 2025-III and 2025 annual .xls by
#: their text labels): sheet "A-Genel Geçiş-General Passage" holds two blocks, Istanbul
#: Strait then Çanakkale Strait, each a title row, a two-row header starting "AYLAR /
#: Months", twelve month rows and a "Toplam / Total" row. The total vessel count is the
#: column headed "Gemi Adedi / Number Of Vessels".
_LAYOUT = "general_passage_v1"
_GENERAL_SHEET_KEY = "GENERAL PASSAGE"
_VESSELS_HEADER_KEY = "NUMBER OF VESSELS"
_MONTHS_HEADER_KEY = "AYLAR"
_TOTAL_KEY = "TOPLAM"

_XLSX_NS = {
    "m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "pr": "http://schemas.openxmlformats.org/package/2006/relationships",
}

Grid = list[list[object]]


def _norm(text: object) -> str:
    """Upper-case ASCII fold: 'İSTANBUL BOĞAZI' -> 'ISTANBUL BOGAZI', 'Eylül' -> 'EYLUL'.

    Turkish dotless ı has no decomposition, so it is mapped by hand before folding.
    """
    if text is None:
        return ""
    raw = str(text).replace("ı", "i").replace("İ", "I")
    decomposed = unicodedata.normalize("NFKD", raw)
    ascii_only = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", ascii_only).strip().upper()


def _is_blank(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and np.isnan(value):
        return True
    return isinstance(value, str) and not value.strip()


class _LinkCollector(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.hrefs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() != "a":
            return
        for name, value in attrs:
            if name.lower() == "href" and value:
                self.hrefs.append(value.strip())


def _column_index(ref: str) -> int:
    letters = re.match(r"[A-Z]+", ref)
    if letters is None:
        raise ValidationError(f"unreadable cell reference {ref!r}")
    index = 0
    for ch in letters.group():
        index = index * 26 + (ord(ch) - 64)
    return index - 1


def _read_xlsx(path: Path) -> dict[str, Grid]:
    """Every sheet of an .xlsx as a dense grid of cell values, with the standard library.

    ``openpyxl`` is not installed in ``ceo_stim`` and the project does not add packages for
    one validation series, so the SpreadsheetML is read directly. Only cached values are
    read (``<v>``), which is what Excel shows; formulas are never evaluated.
    """
    m = _XLSX_NS["m"]
    try:
        book = zipfile.ZipFile(path)
    except zipfile.BadZipFile as exc:
        raise ValidationError(f"{path.name}: not an .xlsx (zip) file") from exc
    with book:
        names = set(book.namelist())
        shared: list[str] = []
        if "xl/sharedStrings.xml" in names:
            root = ElementTree.fromstring(book.read("xl/sharedStrings.xml"))
            for item in root.findall("m:si", _XLSX_NS):
                shared.append("".join(t.text or "" for t in item.iter(f"{{{m}}}t")))
        try:
            workbook = ElementTree.fromstring(book.read("xl/workbook.xml"))
            rels = ElementTree.fromstring(book.read("xl/_rels/workbook.xml.rels"))
        except KeyError as exc:
            raise ValidationError(f"{path.name}: workbook parts missing ({exc})") from exc
        targets = {rel.get("Id"): rel.get("Target", "") for rel in rels}
        sheets_node = workbook.find("m:sheets", _XLSX_NS)
        if sheets_node is None:
            raise ValidationError(f"{path.name}: workbook lists no sheets")
        grids: dict[str, Grid] = {}
        for sheet in sheets_node:
            target = targets.get(sheet.get(f"{{{_XLSX_NS['r']}}}id"), "")
            target = target.lstrip("/")
            part = target if target.startswith("xl/") else f"xl/{target}"
            if part not in names:
                raise ValidationError(f"{path.name}: sheet part {part!r} missing")
            root = ElementTree.fromstring(book.read(part))
            cells: dict[tuple[int, int], object] = {}
            for row in root.iter(f"{{{m}}}row"):
                row_index = int(row.get("r", "0")) - 1
                for cell in row.findall("m:c", _XLSX_NS):
                    kind = cell.get("t")
                    col_index = _column_index(cell.get("r", ""))
                    value: object
                    if kind == "inlineStr":
                        value = "".join(t.text or "" for t in cell.iter(f"{{{m}}}t"))
                    else:
                        node = cell.find("m:v", _XLSX_NS)
                        if node is None or node.text is None:
                            continue
                        if kind == "s":
                            value = shared[int(node.text)]
                        elif kind in ("str", "e"):
                            value = node.text
                        elif kind == "b":
                            value = float(node.text)
                        else:
                            value = float(node.text)
                    cells[(row_index, col_index)] = value
            n_rows = 1 + max((r for r, _ in cells), default=-1)
            n_cols = 1 + max((c for _, c in cells), default=-1)
            grid: Grid = [[None] * n_cols for _ in range(n_rows)]
            for (r, c), value in cells.items():
                grid[r][c] = value
            grids[sheet.get("name", "")] = grid
    return grids


def _read_xls(path: Path) -> dict[str, Grid]:
    """Every sheet of a legacy BIFF .xls, through pandas' ``xlrd`` engine."""
    try:
        import xlrd  # noqa: F401
    except ImportError as exc:
        raise ValidationError(
            f"{path.name}: reading a legacy .xls needs the 'xlrd' package, which is not "
            "installed in this environment. Add it to pyproject.toml and install it "
            "(CLAUDE.md, Environment) rather than guessing at the binary layout."
        ) from exc
    frames = pd.read_excel(path, sheet_name=None, header=None, engine="xlrd")
    return {
        str(name): [[None if _is_blank(v) else v for v in row] for row in frame.itertuples(
            index=False, name=None
        )]
        for name, frame in frames.items()
    }


def _read_grids(path: Path) -> dict[str, Grid]:
    with Path(path).open("rb") as handle:
        magic = handle.read(8)
    if magic[:4] == b"PK\x03\x04":
        return _read_xlsx(path)
    if magic == b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1":
        return _read_xls(path)
    raise ValidationError(f"{Path(path).name}: neither an .xlsx nor a BIFF .xls file")


def _cell(grid: Grid, row: int, col: int) -> object:
    if row >= len(grid) or col >= len(grid[row]):
        return None
    return grid[row][col]


def _month_of(label: object) -> int | None:
    words = set(re.findall(r"[A-Z]+", _norm(label)))
    for index, (english, turkish) in enumerate(zip(_MONTHS, _TR_MONTHS, strict=True)):
        if english in words or turkish in words:
            return index + 1
    return None


def _as_count(value: object, where: str) -> float | None:
    if _is_blank(value):
        return None
    if isinstance(value, bool):
        raise ValidationError(f"{where}: boolean where a vessel count was expected")
    if isinstance(value, (int, float, np.integer, np.floating)):
        number = float(value)
    else:
        text = str(value).strip().replace(".", "").replace(",", "")
        if not re.fullmatch(r"\d+", text):
            raise ValidationError(f"{where}: {value!r} is not a vessel count")
        number = float(text)
    if number < 0 or number != round(number):
        raise ValidationError(f"{where}: {value!r} is not a whole non-negative count")
    return number


_COVERAGE = re.compile(r"\((\d{4}) 1 OCAK\s*-\s*(\d{1,2}) ([A-Z]+)")


def _parse_block(
    grid: Grid, title_row: int, *, year: int, where: str
) -> list[tuple[int, float, str]]:
    """(month, vessels, row label) for one strait block starting at ``title_row``."""
    header_row = next(
        (
            r for r in range(title_row + 1, min(title_row + 4, len(grid)))
            if _norm(_cell(grid, r, 0)).startswith(_MONTHS_HEADER_KEY)
        ),
        None,
    )
    if header_row is None:
        raise ValidationError(f"{where}: no 'AYLAR / Months' header under the block title")
    vessel_cols = [
        c for c, value in enumerate(grid[header_row]) if _VESSELS_HEADER_KEY in _norm(value)
    ]
    if len(vessel_cols) != 1:
        raise ValidationError(
            f"{where}: expected one 'Number Of Vessels' column, found {len(vessel_cols)}"
        )
    col = vessel_cols[0]

    coverage = _COVERAGE.search(_norm(_cell(grid, title_row, 0)))
    last_month = 12
    if coverage is not None:
        if int(coverage.group(1)) != year:
            raise ValidationError(f"{where}: coverage year differs from the title year")
        covered = _month_of(coverage.group(3))
        if covered is None:
            raise ValidationError(f"{where}: unreadable coverage end {coverage.group(0)!r}")
        last_month = covered

    months: list[tuple[int, float, str]] = []
    seen: list[int] = []
    total: float | None = None
    for r in range(header_row + 1, len(grid)):
        label = _cell(grid, r, 0)
        norm_label = _norm(label)
        if not norm_label:
            continue
        if norm_label.startswith(_TOTAL_KEY):
            total = _as_count(_cell(grid, r, col), f"{where} total row")
            break
        month = _month_of(label)
        if month is None:
            # A row neither a month nor the total, inside the block: this is not the layout.
            raise ValidationError(f"{where}: unexpected row label {label!r} in the month list")
        seen.append(month)
        value = _as_count(_cell(grid, r, col), f"{where} {label!r}")
        if value is not None and month <= last_month:
            months.append((month, value, str(label).strip()))
    if seen != list(range(1, 13)):
        raise ValidationError(f"{where}: month rows are {seen}, expected January..December")
    if total is None:
        raise ValidationError(f"{where}: no 'Toplam / Total' row closing the block")
    if not months:
        raise ValidationError(f"{where}: no month in the block carries a count")
    if [m for m, _, _ in months] != list(range(1, len(months) + 1)):
        raise ValidationError(f"{where}: reported months {[m for m, _, _ in months]} have a gap")
    summed = sum(value for _, value, _ in months)
    if summed != total:
        raise ValidationError(
            f"{where}: months sum to {summed:.0f} but the total row says {total:.0f}"
        )
    return months


def _validation_frame(rows: Iterable[dict[str, object]]) -> pd.DataFrame:
    frame = pd.DataFrame(list(rows), columns=list(VALIDATION_COLUMNS))
    frame["period_start"] = pd.to_datetime(frame["period_start"]).astype("datetime64[ns]")
    frame["period_end"] = pd.to_datetime(frame["period_end"]).astype("datetime64[ns]")
    frame["published_at"] = pd.to_datetime(frame["published_at"]).astype("datetime64[ns]")
    frame["transits"] = frame["transits"].astype("float64")
    for column in ("chokepoint", "source", "note"):
        frame[column] = frame[column].astype(object)
    return frame.sort_values(["chokepoint", "period_start"], kind="stable").reset_index(
        drop=True
    )


def turkish_straits_file_urls(listing_html: str, *, base_url: str) -> list[str]:
    """The XLS/XLSX links on the Turkish Straits statistics listing page, absolute, deduplicated,
    in page order. Harvested from the page, never guessed (CLAUDE.md)."""
    collector = _LinkCollector()
    collector.feed(listing_html)
    collector.close()
    urls: list[str] = []
    seen: set[str] = set()
    for href in collector.hrefs:
        absolute = urljoin(base_url, href)
        parts = urlsplit(absolute)
        if parts.scheme not in ("http", "https"):
            continue
        if not parts.path.lower().endswith(_SPREADSHEET_SUFFIXES):
            continue
        absolute = parts._replace(fragment="").geturl()
        if absolute in seen:
            continue
        seen.add(absolute)
        urls.append(absolute)
    return urls


def parse_turkish_straits_xls(path: Path) -> pd.DataFrame:
    """One Turkish Straits statistics workbook -> :data:`VALIDATION_COLUMNS` rows for the
    Istanbul Strait (Bosporus) only, ``chokepoint = "chokepoint3"``. Çanakkale (Dardanelles)
    rows are not PortWatch's Bosporus and are dropped. Raises :class:`ValidationError` on a
    layout it does not recognise rather than guessing."""
    path = Path(path)
    grids = _read_grids(path)
    general = [name for name in grids if _GENERAL_SHEET_KEY in _norm(name)]
    if len(general) != 1:
        raise ValidationError(
            f"{path.name}: expected one 'General Passage' sheet ({_LAYOUT}), found "
            f"{general or 'none'} among {list(grids)}"
        )
    sheet = general[0]
    grid = grids[sheet]
    where = f"{path.name} [{sheet}]"

    istanbul: list[tuple[int, int]] = []  # (row, year)
    canakkale = 0
    for r, row in enumerate(grid):
        title = _norm(row[0] if row else None)
        if "BOGAZI" not in title or "YILI" not in title:
            continue
        year_match = re.match(r"(\d{4}) YILI", title)
        if year_match is None:
            raise ValidationError(f"{where}: block title {title[:60]!r} carries no year")
        if "ISTANBUL" in title:
            istanbul.append((r, int(year_match.group(1))))
        elif "CANAKKALE" in title:
            canakkale += 1  # the Dardanelles: not PortWatch's Bosporus, dropped
        else:
            raise ValidationError(f"{where}: block for an unknown strait {title[:60]!r}")
    if len(istanbul) != 1:
        raise ValidationError(
            f"{where}: expected one Istanbul Strait block ({_LAYOUT}), found {len(istanbul)}"
        )
    if canakkale > 1:
        raise ValidationError(f"{where}: {canakkale} Çanakkale blocks, expected at most one")

    title_row, year = istanbul[0]
    months = _parse_block(grid, title_row, year=year, where=f"{where} Istanbul")
    rows = []
    for month, vessels, label in months:
        start = pd.Timestamp(year=year, month=month, day=1)
        rows.append(
            {
                "chokepoint": BOSPORUS,
                "period_start": start,
                "period_end": start + pd.offsets.MonthEnd(0),
                "source": "turkish_straits",
                "transits": vessels,
                "published_at": pd.NaT,
                "note": f"{path.name}; sheet {sheet}; row {label}",
            }
        )
    return _validation_frame(rows)


def acp_monthly_from_fytd(fytd: pd.DataFrame) -> pd.DataFrame:
    """ACP fiscal-year-to-date transit totals -> monthly :data:`VALIDATION_COLUMNS` rows.

    ``fytd`` has columns ``as_of`` (the last day the cumulative total covers), and
    ``fytd_transits``. The ACP fiscal year starts 1 October. A month's count is the
    difference of consecutive month-end cumulative values **within one fiscal year**; October
    is its own cumulative value. A month whose predecessor is missing is dropped, never
    interpolated. ``chokepoint = "chokepoint2"``, ``source = "acp_fytd"``.
    """
    missing = {"as_of", "fytd_transits"} - set(fytd.columns)
    if missing:
        raise ValidationError(f"FYTD frame lacks columns {sorted(missing)}")
    frame = fytd.copy()
    frame["as_of"] = pd.to_datetime(frame["as_of"], errors="coerce")
    frame["fytd_transits"] = pd.to_numeric(frame["fytd_transits"], errors="coerce")
    frame = frame.dropna(subset=["as_of", "fytd_transits"])
    not_month_end = frame["as_of"] != frame["as_of"] + pd.offsets.MonthEnd(0)
    if not_month_end.any():
        sample = frame.loc[not_month_end, "as_of"].dt.date.astype(str).head(3).tolist()
        raise ValidationError(f"FYTD as_of dates must be month ends, got e.g. {sample}")
    frame["as_of"] = frame["as_of"].dt.normalize()
    if frame["as_of"].duplicated().any():
        raise ValidationError("FYTD frame has more than one value for the same month end")
    has_published = "published_at" in frame.columns
    cumulative = frame.set_index("as_of")["fytd_transits"]

    rows = []
    for as_of, total in cumulative.sort_index().items():
        fiscal_year = as_of.year + 1 if as_of.month >= 10 else as_of.year
        if as_of.month == 10:
            count, how = float(total), "October = FYTD"
        else:
            previous = (as_of - pd.offsets.MonthEnd(1)).normalize()
            if previous not in cumulative.index:
                continue  # predecessor missing: drop, never interpolate
            count = float(total) - float(cumulative[previous])
            how = f"FYTD {previous.date()} -> {as_of.date()}"
            if count < 0:
                raise ValidationError(
                    f"FY{fiscal_year} cumulative total fell from {cumulative[previous]} to "
                    f"{total} at {as_of.date()}; a restatement, not a month"
                )
        published = pd.NaT
        if has_published:
            published = frame.loc[frame["as_of"] == as_of, "published_at"].iloc[0]
        rows.append(
            {
                "chokepoint": PANAMA,
                "period_start": as_of.replace(day=1),
                "period_end": as_of,
                "source": "acp_fytd",
                "transits": count,
                "published_at": published,
                "note": f"FY{fiscal_year}; {how}",
            }
        )
    return _validation_frame(rows)


_OPS_LINK = re.compile(r"mont?h?ly-canal-operations-summary|canal-operations-summary", re.IGNORECASE)
_OPS_SUBJECT = re.compile(
    r"Operations\s+Summary\s*[\u2013\u2014\-:]*\s*([A-Za-z]+)\s*,?\s*(\d{4})", re.IGNORECASE)
_OPS_TOTAL = re.compile(r"Total:\s*([\d,]+)\s+([\d.]+)\s+100")
_OPS_CLASS_ROW = re.compile(
    r"(?:less than 91\W beam|to under 107\W beam|107\W beam and over\))\s+([\d,]+)\s+[\d.]+\s+[\d.]+",
    re.IGNORECASE)
#: The daily-average check confirms the month: a 30- vs 31-day mix-up moves it by 3.3%.
#: 1% absorbs the ACP's own one-decimal printing from 2024 and the ~0.3% by which its
#: printed average disagrees with its own total in June and July 2024.
_OPS_DAILY_TOLERANCE = 0.01
_OPS_ADVISORY = re.compile(r"Advisory\s+to\s+Shipping\s+No\.?\s*(A-\d+-\d{4})", re.IGNORECASE)
#: Misspellings seen in the ACP's own subject lines and file names.
_MONTH_ALIASES = {"JUNY": "JUNE", "FEBURARY": "FEBRUARY"}


def acp_operations_summary_urls(index_html: str, *, base_url: str) -> list[str]:
    """Monthly Canal Operations Summary PDF links on the ACP advisory index, in page order.

    Harvested from the page, never guessed: the file names are irregular ("Montly",
    "Juny", "ADV-46-26-Canal-Operations-Summary"). Advisories whose name merely mentions
    operations (e.g. mooring operations) are not summaries and do not match.
    """
    collector = _LinkCollector()
    collector.feed(index_html)
    urls: list[str] = []
    for href in collector.hrefs:
        absolute = urljoin(base_url, href)
        path = urlsplit(absolute).path
        if path.lower().endswith(".pdf") and _OPS_LINK.search(path) and absolute not in urls:
            urls.append(absolute)
    return urls


def parse_acp_operations_summary(text: str, *, note: str = "") -> pd.DataFrame:
    """One Monthly Canal Operations Summary's text -> one :data:`VALIDATION_COLUMNS` row.

    ``transits`` is the month's **total oceangoing transits**, all three beam classes. The
    month comes from the subject line. Two checks against the document itself: the three
    beam-class rows must sum exactly to the total (the row was read right), and total /
    days-in-month must match the printed daily average within 1% (the month was read
    right; see ``_OPS_DAILY_TOLERANCE``). A document failing either is refused, not
    guessed at. ``chokepoint = "chokepoint2"``,
    ``source = "acp_operations_summary"``.
    """
    subject = _OPS_SUBJECT.search(text)
    if not subject:
        raise ValidationError(f"{note}: no 'Operations Summary <Month> <Year>' subject")
    month_name = _norm(subject.group(1))
    month_name = _MONTH_ALIASES.get(month_name, month_name)
    month = _month_of(month_name)
    if month is None:
        raise ValidationError(f"{note}: unreadable month {subject.group(1)!r}")
    start = pd.Timestamp(int(subject.group(2)), month, 1)
    end = start + pd.offsets.MonthEnd(0)
    total = _OPS_TOTAL.search(text)
    if not total:
        raise ValidationError(f"{note}: no oceangoing 'Total:' row")
    transits = float(total.group(1).replace(",", ""))
    daily = float(total.group(2))
    block = text[text.find("Oceangoing Transits:"):total.start()]
    classes = [float(c.replace(",", "")) for c in _OPS_CLASS_ROW.findall(block)]
    if len(classes) != 3 or sum(classes) != transits:
        raise ValidationError(
            f"{note}: beam-class rows {classes} do not sum to the total {transits:.0f}")
    days = (end - start).days + 1
    if abs(transits / (days * daily) - 1) > _OPS_DAILY_TOLERANCE:
        raise ValidationError(
            f"{note}: total {transits:.0f} over {days} days is {transits / days:.2f}/day, "
            f"but the document says {daily}/day; wrong month or a misread row"
        )
    advisory = _OPS_ADVISORY.search(text)
    label = advisory.group(1) if advisory else "advisory number unread"
    return _validation_frame([{
        "chokepoint": PANAMA,
        "period_start": start,
        "period_end": end,
        "source": "acp_operations_summary",
        "transits": transits,
        "published_at": pd.NaT,
        "note": f"{label}; {note}".rstrip("; "),
    }])


def compare_to_portwatch(validation: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    """Sum PortWatch ``n_total`` over each validation period's exact days.

    ``daily`` is :func:`chokepoint.portwatch.load_daily`'s frame (``portid``, ``date``,
    ``n_total``, ...). ``ratio = portwatch / validation``, ``pct_diff = 100 * (ratio - 1)``.
    A period with any PortWatch day missing keeps its row, with ``portwatch_days_missing``
    counting them, and ``ratio``/``pct_diff`` NaN. Returns :data:`COMPARISON_COLUMNS`.
    """
    missing = {"portid", "date", "n_total"} - set(daily.columns)
    if missing:
        raise ValidationError(f"PortWatch frame lacks columns {sorted(missing)}")
    absent = set(VALIDATION_COLUMNS) - set(validation.columns)
    if absent:
        raise ValidationError(f"validation frame lacks columns {sorted(absent)}")

    pw = daily.loc[:, ["portid", "date", "n_total"]].copy()
    pw["date"] = pd.to_datetime(pw["date"]).dt.normalize()
    pw["n_total"] = pd.to_numeric(pw["n_total"], errors="coerce").astype("float64")
    pw = pw.dropna(subset=["n_total"])  # an NA count is a missing day, not a zero
    if pw.duplicated(subset=["portid", "date"]).any():
        raise ValidationError("PortWatch frame has duplicate (portid, date) rows")
    by_port = {
        str(port): group.set_index("date")["n_total"] for port, group in pw.groupby("portid")
    }

    rows = []
    for record in validation.itertuples(index=False):
        start = pd.Timestamp(record.period_start).normalize()
        end = pd.Timestamp(record.period_end).normalize()
        if end < start:
            raise ValidationError(f"period ends before it starts: {start.date()}..{end.date()}")
        days = int((end - start).days) + 1
        series = by_port.get(str(record.chokepoint), pd.Series(dtype="float64"))
        window = series.loc[(series.index >= start) & (series.index <= end)]
        days_missing = days - len(window)
        # The partial sum is kept so a reader can see how much was there; the ratio is not.
        pw_total = float(window.sum())
        truth = float(record.transits)
        if days_missing == 0 and truth > 0:
            ratio = pw_total / truth
            pct = 100.0 * (ratio - 1.0)
        else:
            ratio = pct = np.nan
        rows.append(
            {
                "chokepoint": record.chokepoint,
                "source": record.source,
                "period_start": start,
                "period_end": end,
                "days": days,
                "portwatch_transits": pw_total,
                "validation_transits": truth,
                "ratio": ratio,
                "pct_diff": pct,
                "portwatch_days_missing": days_missing,
            }
        )
    out = pd.DataFrame(rows, columns=list(COMPARISON_COLUMNS))
    out["period_start"] = pd.to_datetime(out["period_start"]).astype("datetime64[ns]")
    out["period_end"] = pd.to_datetime(out["period_end"]).astype("datetime64[ns]")
    out["days"] = out["days"].astype("int64")
    out["portwatch_days_missing"] = out["portwatch_days_missing"].astype("int64")
    for column in ("portwatch_transits", "validation_transits", "ratio", "pct_diff"):
        out[column] = out[column].astype("float64")
    return out.sort_values(["chokepoint", "source", "period_start"], kind="stable").reset_index(
        drop=True
    )


def summarise(comparison: pd.DataFrame) -> pd.DataFrame:
    """Per ``(chokepoint, source)``: ``n_periods``, ``first``, ``last``, ``median_ratio``,
    ``median_abs_pct_diff``, ``p90_abs_pct_diff``, ``pearson_r`` and ``spearman_r`` of the two
    counts, and ``bias_pct`` = 100 * (sum portwatch / sum validation - 1). Complete periods only.
    """
    columns = [
        "chokepoint", "source", "n_periods", "first", "last", "median_ratio",
        "median_abs_pct_diff", "p90_abs_pct_diff", "pearson_r", "spearman_r", "bias_pct",
    ]
    rows = []
    for (chokepoint, source), group in comparison.groupby(["chokepoint", "source"], sort=True):
        complete = group.loc[(group["portwatch_days_missing"] == 0) & group["ratio"].notna()]
        n = len(complete)
        pw = complete["portwatch_transits"].astype("float64")
        truth = complete["validation_transits"].astype("float64")
        abs_pct = complete["pct_diff"].abs()
        rows.append(
            {
                "chokepoint": chokepoint,
                "source": source,
                "n_periods": n,
                "first": complete["period_start"].min() if n else pd.NaT,
                "last": complete["period_end"].max() if n else pd.NaT,
                "median_ratio": float(complete["ratio"].median()) if n else np.nan,
                "median_abs_pct_diff": float(abs_pct.median()) if n else np.nan,
                "p90_abs_pct_diff": float(abs_pct.quantile(0.9)) if n else np.nan,
                "pearson_r": float(pw.corr(truth, method="pearson")) if n >= 2 else np.nan,
                "spearman_r": float(pw.corr(truth, method="spearman")) if n >= 2 else np.nan,
                "bias_pct": 100.0 * (pw.sum() / truth.sum() - 1.0) if n else np.nan,
            }
        )
    out = pd.DataFrame(rows, columns=columns)
    out["n_periods"] = out["n_periods"].astype("int64")
    out["first"] = pd.to_datetime(out["first"]).astype("datetime64[ns]")
    out["last"] = pd.to_datetime(out["last"]).astype("datetime64[ns]")
    return out
