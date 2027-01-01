"""Tests for the target-family validation module (S07, Builder B).

Everything here is offline and synthetic. The Turkish Straits workbooks are all rights
reserved, so the fixtures under ``tests/fixtures/payloads/turkish_straits/`` are workbooks
written by :func:`write_general_passage_xlsx` below with made-up numbers, in the layout of the
real files (sheet "A-Genel Geçiş-General Passage", an Istanbul block then a Çanakkale block).
"""

from __future__ import annotations

import re
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd
import pytest

from chokepoint.validation import target_family as tf

FIXTURES = Path(__file__).parent / "fixtures" / "payloads" / "turkish_straits"
SRC = Path(__file__).resolve().parent.parent / "src" / "chokepoint"
BASE = "https://example.gov.tr/istatistikler/turk-bogazlari/"

MONTH_LABELS = [
    "Ocak / January", "Şubat / February", "Mart/ March", "Nisan / April", "Mayıs / May",
    "Haziran / June", "Temmuz / July", "Ağustos / August", "Eylül / September",
    "Ekim / October", "Kasım / November", "Aralık /December",
]
COVERAGE_END = {3: "31 Mart / 31 March", 6: "30 Haziran / 30 June",
                9: "30 Eylül / 30 September", 12: "31 Aralık / 31 December"}
HEADER = [
    "AYLAR / Months", "Gemi Adedi / Number Of Vessels", "Toplam Gros Ton / Total Gross Tonnage",
    "Kılavuz Alan / With Pılot",
]


# --------------------------------------------------------------------------------------
# Synthetic workbook writer (standard library; openpyxl is not installed in ceo_stim)
# --------------------------------------------------------------------------------------


def _col(index: int) -> str:
    name = ""
    index += 1
    while index:
        index, rem = divmod(index - 1, 26)
        name = chr(65 + rem) + name
    return name


def _sheet_xml(rows: list[list[object]]) -> str:
    out = []
    for r, row in enumerate(rows, start=1):
        cells = []
        for c, value in enumerate(row):
            if value is None:
                continue
            ref = f"{_col(c)}{r}"
            if isinstance(value, (int, float)):
                cells.append(f'<c r="{ref}"><v>{value}</v></c>')
            else:
                cells.append(f'<c r="{ref}" t="inlineStr"><is><t>{escape(str(value))}</t></is></c>')
        out.append(f'<row r="{r}">{"".join(cells)}</row>')
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f'<sheetData>{"".join(out)}</sheetData></worksheet>'
    )


def write_xlsx(path: Path, sheets: dict[str, list[list[object]]]) -> Path:
    """A minimal valid .xlsx with inline strings; one part per sheet."""
    ns_main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    ns_rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    sheet_entries = "".join(
        f'<sheet name="{escape(name)}" sheetId="{i}" r:id="rId{i}"/>'
        for i, name in enumerate(sheets, start=1)
    )
    rels = "".join(
        f'<Relationship Id="rId{i}" Type="{ns_rel}/worksheet" Target="worksheets/sheet{i}.xml"/>'
        for i in range(1, len(sheets) + 1)
    )
    overrides = "".join(
        f'<Override PartName="/xl/worksheets/sheet{i}.xml" ContentType="application/'
        'vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        for i in range(1, len(sheets) + 1)
    )
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as book:
        book.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.'
            'org/package/2006/content-types"><Default Extension="rels" ContentType="application/'
            'vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" '
            'ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType='
            '"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
            f"{overrides}</Types>",
        )
        book.writestr(
            "_rels/.rels",
            '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.'
            'openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="'
            f'{ns_rel}/officeDocument" Target="xl/workbook.xml"/></Relationships>',
        )
        book.writestr(
            "xl/workbook.xml",
            f'<?xml version="1.0" encoding="UTF-8"?><workbook xmlns="{ns_main}" '
            f'xmlns:r="{ns_rel}"><sheets>{sheet_entries}</sheets></workbook>',
        )
        book.writestr(
            "xl/_rels/workbook.xml.rels",
            '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.'
            f'openxmlformats.org/package/2006/relationships">{rels}</Relationships>',
        )
        for i, rows in enumerate(sheets.values(), start=1):
            book.writestr(f"xl/worksheets/sheet{i}.xml", _sheet_xml(rows))
    return path


def general_passage_rows(
    year: int, through_month: int, istanbul: list[int], canakkale: list[int]
) -> list[list[object]]:
    """The real layout: label, title, two header rows, 12 months, total; twice."""
    rows: list[list[object]] = []
    for code, strait, counts in (("A-1", "İSTANBUL", istanbul), ("A-2", "ÇANAKKALE", canakkale)):
        english = "Istanbul" if strait == "İSTANBUL" else "Canakkale"
        rows.append([code])
        rows.append([(
            f"{year} YILI {strait} BOĞAZI GEMİ GEÇİŞ İSTATİSTİK ÖZETİ      "
            f"({year} 1 Ocak-{COVERAGE_END[through_month]})      "
            f"The Statistics Summary Of Vessels Passed {english} Strait \n"
        )])
        rows.append(list(HEADER))
        rows.append([None, None, None, None])
        for m, label in enumerate(MONTH_LABELS):
            if m < len(counts):
                rows.append([label, counts[m], counts[m] * 15000, counts[m] // 2])
            else:
                rows.append([label])
        rows.append(["Toplam / Total", sum(counts), sum(counts) * 15000, sum(c // 2 for c in counts)])
        rows.extend([[None]] * 3)
    return rows


def write_general_passage_xlsx(path: Path, **kwargs: object) -> Path:
    return write_xlsx(
        path,
        {
            "A-Genel Geçiş-General Passage": general_passage_rows(**kwargs),  # type: ignore[arg-type]
            "C-Kılavuz - Pilots": [["C-1"], ["unrelated sheet"]],
        },
    )


# --------------------------------------------------------------------------------------
# URL harvesting
# --------------------------------------------------------------------------------------


def test_file_urls_from_synthetic_listing():
    html = (FIXTURES / "listing.html").read_text(encoding="utf-8")
    urls = tf.turkish_straits_file_urls(html, base_url=BASE)
    assert urls == [
        "https://example.gov.tr/media/stats/aaaa1111/2025-yillik.xls",
        "https://example.gov.tr/media/stats/bbbb2222/2025-1-ceyrek.xls",
        "https://example.gov.tr/media/stats/cccc3333/2020-iii-ceyrek.xlsx",
        "https://example.gov.tr/istatistikler/turk-bogazlari/relative/2019.XLSX",
        "https://cdn.example.org/absolute/2018-iv-ceyrek.xls?v=2",
    ]


def test_file_urls_dedup_and_ignore_non_spreadsheets():
    html = (
        '<a href="/a/x.xls">1</a><a href="/a/x.xls#frag">dup</a><a href="/a/doc.pdf">pdf</a>'
        '<a href="mailto:info@example.gov.tr">mail</a><a href="/a/xls-page/">page</a>'
        '<a href="/b/y.xlsx">2</a><a>no href</a><a href="/a/x.xls">dup again</a>'
    )
    assert tf.turkish_straits_file_urls(html, base_url=BASE) == [
        "https://example.gov.tr/a/x.xls",
        "https://example.gov.tr/b/y.xlsx",
    ]


# --------------------------------------------------------------------------------------
# Workbook parsing
# --------------------------------------------------------------------------------------


def test_committed_fixture_keeps_bosporus_drops_canakkale():
    frame = tf.parse_turkish_straits_xls(FIXTURES / "general_passage_2020_q3.xlsx")
    assert list(frame.columns) == list(tf.VALIDATION_COLUMNS)
    assert set(frame["chokepoint"]) == {"chokepoint3"}
    assert set(frame["source"]) == {"turkish_straits"}
    # Istanbul numbers are 3001..3009; Çanakkale's are 5001..5009 and must not appear.
    assert frame["transits"].tolist() == [float(3000 + m) for m in range(1, 10)]
    assert frame["period_start"].iloc[0] == pd.Timestamp("2020-01-01")
    assert frame["period_end"].iloc[1] == pd.Timestamp("2020-02-29")  # leap year
    assert frame["period_end"].iloc[-1] == pd.Timestamp("2020-09-30")
    assert frame["period_start"].dtype == "datetime64[ns]"
    assert frame["transits"].dtype == "float64"
    assert frame["published_at"].isna().all()
    assert "Eylül / September" in frame["note"].iloc[-1]


def test_full_year_workbook_period_bounds(tmp_path):
    counts = [3500 + m for m in range(12)]
    path = write_general_passage_xlsx(
        tmp_path / "annual.xlsx", year=2023, through_month=12, istanbul=counts,
        canakkale=[4000] * 12,
    )
    frame = tf.parse_turkish_straits_xls(path)
    assert len(frame) == 12
    assert (frame["period_start"].dt.day == 1).all()
    assert frame["period_end"].tolist() == [
        pd.Timestamp(2023, m, 1) + pd.offsets.MonthEnd(0) for m in range(1, 13)
    ]
    assert frame["transits"].sum() == sum(counts)


def test_months_past_coverage_end_are_not_counted(tmp_path):
    # Some sheets write 0 for months not yet covered; the coverage in the title rules.
    rows = general_passage_rows(year=2024, through_month=3, istanbul=[10, 20, 30],
                                canakkale=[1, 2, 3])
    rows[7] = ["Nisan / April", 0, 0, 0]
    path = write_xlsx(tmp_path / "q1.xlsx", {"A-Genel Geçiş-General Passage": rows})
    frame = tf.parse_turkish_straits_xls(path)
    assert frame["period_start"].dt.month.tolist() == [1, 2, 3]


def test_unknown_layout_raises(tmp_path):
    path = write_xlsx(tmp_path / "other.xlsx", {"Sheet1": [["something else", 1]]})
    with pytest.raises(tf.ValidationError, match="General Passage"):
        tf.parse_turkish_straits_xls(path)


def test_missing_istanbul_block_raises(tmp_path):
    rows = general_passage_rows(year=2024, through_month=3, istanbul=[1, 2, 3],
                                canakkale=[1, 2, 3])
    rows = rows[rows.index(["A-2"]):]  # Çanakkale only
    path = write_xlsx(tmp_path / "c.xlsx", {"A-Genel Geçiş-General Passage": rows})
    with pytest.raises(tf.ValidationError, match="Istanbul"):
        tf.parse_turkish_straits_xls(path)


def test_total_mismatch_raises(tmp_path):
    rows = general_passage_rows(year=2024, through_month=3, istanbul=[1, 2, 3],
                                canakkale=[1, 2, 3])
    rows[16] = ["Toplam / Total", 999, 0, 0]
    path = write_xlsx(tmp_path / "bad.xlsx", {"A-Genel Geçiş-General Passage": rows})
    with pytest.raises(tf.ValidationError, match="sum to"):
        tf.parse_turkish_straits_xls(path)


def test_missing_vessel_column_raises(tmp_path):
    rows = general_passage_rows(year=2024, through_month=3, istanbul=[1, 2, 3],
                                canakkale=[1, 2, 3])
    rows[2] = ["AYLAR / Months", "Something / Else", "x", "y"]
    path = write_xlsx(tmp_path / "bad.xlsx", {"A-Genel Geçiş-General Passage": rows})
    with pytest.raises(tf.ValidationError, match="Number Of Vessels"):
        tf.parse_turkish_straits_xls(path)


def test_not_a_spreadsheet_raises(tmp_path):
    path = tmp_path / "page.xls"
    path.write_text("<html>not a workbook</html>", encoding="utf-8")
    with pytest.raises(tf.ValidationError):
        tf.parse_turkish_straits_xls(path)


# --------------------------------------------------------------------------------------
# ACP FYTD differencing
# --------------------------------------------------------------------------------------


def _fytd(pairs: list[tuple[str, float]]) -> pd.DataFrame:
    return pd.DataFrame({"as_of": pd.to_datetime([d for d, _ in pairs]),
                         "fytd_transits": [v for _, v in pairs]})


def test_fytd_differencing_within_fiscal_year():
    frame = tf.acp_monthly_from_fytd(_fytd([
        ("2023-10-31", 900), ("2023-11-30", 1700), ("2023-12-31", 2600),
    ]))
    assert list(frame.columns) == list(tf.VALIDATION_COLUMNS)
    assert frame["transits"].tolist() == [900.0, 800.0, 900.0]  # October is its own value
    assert set(frame["chokepoint"]) == {"chokepoint2"}
    assert set(frame["source"]) == {"acp_fytd"}
    assert frame["period_start"].tolist() == pd.to_datetime(
        ["2023-10-01", "2023-11-01", "2023-12-01"]).tolist()
    assert frame["period_end"].iloc[1] == pd.Timestamp("2023-11-30")


def test_fytd_never_differences_across_fiscal_year_boundary():
    frame = tf.acp_monthly_from_fytd(_fytd([
        ("2024-08-31", 9000), ("2024-09-30", 9800), ("2024-10-31", 750),
        ("2024-11-30", 1500),
    ]))
    by_month = dict(zip(frame["period_end"].dt.strftime("%Y-%m"), frame["transits"],
                        strict=True))
    # Aug has no predecessor here (dropped); Sep = 9800 - 9000; Oct = 750, not 750 - 9800.
    assert by_month == {"2024-09": 800.0, "2024-10": 750.0, "2024-11": 750.0}


def test_fytd_missing_month_drops_the_next_month():
    frame = tf.acp_monthly_from_fytd(_fytd([
        ("2023-10-31", 900), ("2023-11-30", 1700), ("2024-01-31", 3400),
        ("2024-02-29", 4200),
    ]))
    months = frame["period_end"].dt.strftime("%Y-%m").tolist()
    assert months == ["2023-10", "2023-11", "2024-02"]  # December missing -> January dropped
    assert frame["transits"].tolist() == [900.0, 800.0, 800.0]


def test_fytd_rejects_non_month_end():
    with pytest.raises(tf.ValidationError, match="month ends"):
        tf.acp_monthly_from_fytd(_fytd([("2023-10-15", 400)]))


# --------------------------------------------------------------------------------------
# Comparison and summary
# --------------------------------------------------------------------------------------


def _daily(port: str, start: str, values: list[float | None]) -> pd.DataFrame:
    dates = pd.date_range(start, periods=len(values), freq="D")
    return pd.DataFrame({
        "portid": pd.array([port] * len(values), dtype="string"),
        "date": dates,
        "n_total": pd.array(values, dtype="Int64"),
    })


def _validation(rows: list[tuple[str, str, str, float]]) -> pd.DataFrame:
    return pd.DataFrame([
        {"chokepoint": c, "period_start": pd.Timestamp(s), "period_end": pd.Timestamp(e),
         "source": "turkish_straits", "transits": t, "published_at": pd.NaT, "note": ""}
        for c, s, e, t in rows
    ], columns=list(tf.VALIDATION_COLUMNS))


def test_compare_sums_exact_days():
    daily = pd.concat([
        _daily("chokepoint3", "2024-01-01", [10] * 31 + [20] * 29),
        _daily("chokepoint2", "2024-01-01", [999] * 60),  # other chokepoint, ignored
    ])
    validation = _validation([
        ("chokepoint3", "2024-01-01", "2024-01-31", 300.0),
        ("chokepoint3", "2024-01-31", "2024-02-02", 50.0),  # 10 + 20 + 20
    ])
    out = tf.compare_to_portwatch(validation, daily)
    assert list(out.columns) == list(tf.COMPARISON_COLUMNS)
    jan = out.iloc[0]
    assert jan["days"] == 31 and jan["portwatch_transits"] == 310.0
    assert jan["ratio"] == pytest.approx(310 / 300)
    assert jan["pct_diff"] == pytest.approx(100 * (310 / 300 - 1))
    assert jan["portwatch_days_missing"] == 0
    straddle = out.iloc[1]
    assert straddle["days"] == 3 and straddle["portwatch_transits"] == 50.0
    assert straddle["ratio"] == pytest.approx(1.0)


def test_compare_flags_missing_days_with_nan_ratio():
    values: list[float | None] = [10] * 31
    values[4] = None  # an NA day: missing, not zero
    daily = pd.concat([
        _daily("chokepoint3", "2024-01-01", values),
        _daily("chokepoint3", "2024-02-01", [10] * 27),  # Feb 28 and 29 absent
    ])
    validation = _validation([
        ("chokepoint3", "2024-01-01", "2024-01-31", 300.0),
        ("chokepoint3", "2024-02-01", "2024-02-29", 290.0),
    ])
    out = tf.compare_to_portwatch(validation, daily)
    assert out["portwatch_days_missing"].tolist() == [1, 2]
    assert out["ratio"].isna().all() and out["pct_diff"].isna().all()
    assert len(out) == 2  # rows kept


def test_summarise_hand_computed():
    comparison = pd.DataFrame({
        "chokepoint": ["chokepoint3"] * 4,
        "source": ["turkish_straits"] * 4,
        "period_start": pd.to_datetime(["2024-01-01", "2024-02-01", "2024-03-01", "2024-04-01"]),
        "period_end": pd.to_datetime(["2024-01-31", "2024-02-29", "2024-03-31", "2024-04-30"]),
        "days": [31, 29, 31, 30],
        "portwatch_transits": [110.0, 180.0, 330.0, 50.0],
        "validation_transits": [100.0, 200.0, 300.0, 100.0],
        "ratio": [1.1, 0.9, 1.1, np.nan],
        "pct_diff": [10.0, -10.0, 10.0, np.nan],
        "portwatch_days_missing": [0, 0, 0, 3],
    })
    out = tf.summarise(comparison)
    assert len(out) == 1
    row = out.iloc[0]
    assert row["n_periods"] == 3  # the incomplete April is excluded
    assert row["first"] == pd.Timestamp("2024-01-01")
    assert row["last"] == pd.Timestamp("2024-03-31")
    assert row["median_ratio"] == pytest.approx(1.1)
    assert row["median_abs_pct_diff"] == pytest.approx(10.0)
    assert row["p90_abs_pct_diff"] == pytest.approx(10.0)
    assert row["bias_pct"] == pytest.approx(100 * (620 / 600 - 1))
    assert row["pearson_r"] == pytest.approx(np.corrcoef([110, 180, 330], [100, 200, 300])[0, 1])
    assert row["spearman_r"] == pytest.approx(1.0)


# --------------------------------------------------------------------------------------
# D-019 guard
# --------------------------------------------------------------------------------------


_IMPORT = re.compile(
    r"^\s*(from\s+chokepoint(\.\w+)*\s+import\s+[^\n]*\bvalidation\b"
    r"|from\s+chokepoint\.validation\b|import\s+chokepoint\.validation\b"
    r"|from\s+\.+validation\b|from\s+\.+\s+import\s+[^\n]*\bvalidation\b)",
    re.MULTILINE,
)


def test_d019_no_model_feature_or_source_imports_validation():
    targets = [*sorted((SRC / "models").rglob("*.py")), SRC / "features.py",
               *sorted((SRC / "sources").rglob("*.py"))]
    targets = [p for p in targets if not p.name.startswith("._")]
    assert SRC.joinpath("features.py") in targets and len(targets) > 3
    offenders = [
        str(p.relative_to(SRC)) for p in targets
        if _IMPORT.search(p.read_text(encoding="utf-8")) or "chokepoint.validation" in
        p.read_text(encoding="utf-8")
    ]
    assert offenders == [], f"D-019: validation series imported by {offenders}"


def test_d019_guard_pattern_catches_the_forms():
    for line in ("from chokepoint.validation import target_family",
                 "import chokepoint.validation.target_family as tf",
                 "from chokepoint import validation",
                 "from ..validation.target_family import summarise",
                 "from .. import validation"):
        assert _IMPORT.search(line), line


# ------------------------------------------------------- ACP Monthly Canal Operations Summary
# Synthetic text in the layout pypdf extracts from the real summaries, with made-up numbers
# (the ACP's reuse terms are unverified, so no real document is committed).

def _ops_text(month="March 2025", rows=(150, 500, 280), total=None, daily=None, days=31,
              advisory="A-09-2025", dash=" \u2013 "):
    total = sum(rows) if total is None else total
    daily = round(total / days, 2) if daily is None else daily
    return (
        f"Panama Canal Authority\nAdvisory To Shipping No. {advisory}\n"
        f"SUBJECT : All Shipping Agents Monthly\nCanal Operations Summary{dash}{month}\n"
        "2. Traffic Statistics:\nDaily Average High Low\nOceangoing Transits 30.0 35 25\n"
        "Oceangoing Transits: Total Daily Average Percentage\n"
        f"Vessels of less than 91\u2019 beam {rows[0]:,} 5.00 16.0\n"
        f"Vessels 91\u2019 beam to under 107\u2019 beam {rows[1]:,} 16.00 53.0\n"
        f"Neopanamax Vessels (107\u2019 beam and over) {rows[2]:,} 9.00 31.0\n"
        f"Total: {total:,} {daily} 100\n"
        "Booking Slots: Available Used Percentage\n"
        "Neopanamax (vessels of 107\u2019 beam and over) 186* 197*1 105.91\n"
    )


def test_acp_summary_parses_month_total_and_advisory():
    row = tf.parse_acp_operations_summary(_ops_text(), note="x.pdf").iloc[0]
    assert row["period_start"] == pd.Timestamp("2025-03-01")
    assert row["period_end"] == pd.Timestamp("2025-03-31")
    assert row["transits"] == 930.0 and row["source"] == "acp_operations_summary"
    assert row["chokepoint"] == tf.PANAMA and row["note"].startswith("A-09-2025")


def test_acp_summary_reads_thousands_one_decimal_averages_and_acp_misspellings():
    row = tf.parse_acp_operations_summary(
        _ops_text(month="Juny 2023", rows=(200, 600, 250), daily=35.0, days=30), note="j")
    assert row.iloc[0]["period_start"] == pd.Timestamp("2023-06-01")
    assert row.iloc[0]["transits"] == 1050.0


def test_acp_summary_refuses_a_wrong_month_length():
    # 930 transits at 30.0/day is a 31-day month; a subject saying June (30 days) is wrong.
    with pytest.raises(tf.ValidationError, match="wrong month"):
        tf.parse_acp_operations_summary(_ops_text(month="June 2025", daily=30.0), note="w")


def test_acp_summary_refuses_rows_that_do_not_sum_to_the_total():
    with pytest.raises(tf.ValidationError, match="do not sum"):
        tf.parse_acp_operations_summary(_ops_text(total=931), note="s")


def test_acp_summary_links_are_harvested_not_guessed():
    html = (
        '<a href="/wp-content/uploads/2023/01/ADV21-2023-Montly-Canal-Operations-Summary'
        '-April-2023.pdf">a</a>'
        '<a href="https://pancanal.com/wp-content/uploads/2026/12/ADV-46-26-Canal-Operations'
        '-Summary-November-2026.pdf">b</a>'
        '<a href="/wp-content/uploads/2025/01/ADV-02-2025-Additional-resources-during-mooring'
        '-operations.pdf">c</a>'
        '<a href="/en/monthly-canal-operations-summary/">not a pdf</a>'
    )
    urls = tf.acp_operations_summary_urls(html, base_url="https://pancanal.com/en/x/")
    assert urls == [
        ("https://pancanal.com/wp-content/uploads/2023/01/ADV21-2023-Montly-Canal-Operations"
         "-Summary-April-2023.pdf"),
        ("https://pancanal.com/wp-content/uploads/2026/12/ADV-46-26-Canal-Operations-Summary"
         "-November-2026.pdf"),
    ]
