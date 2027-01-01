"""Tests of ``sources.acp_advisories`` on synthetic advisories in the shapes the PDFs take.

The fixtures under ``tests/fixtures/payloads/acp/`` are paraphrased, synthetic documents.
Each one keeps the layout of a real advisory (header, footer, tables as pypdf extracts
them) and its facts: advisory numbers, dates, drafts, slot counts, lanes. It also keeps the
short phrases the parser keys on ("will remain in effect until", "scheduled to become
effective"). The wording is new, and only the sentences a rule needs are included. No ACP
document or ACP text is committed.
"""

from __future__ import annotations

from datetime import date

import httpx
import pandas as pd
import pytest

from chokepoint import announcements, features, fetch
from chokepoint.sources import acp_advisories as acp

NaT = pd.NaT


def _text(payload_dir, name: str) -> str:
    return (payload_dir / "acp" / name).read_text(encoding="utf-8")


def _rows(frame: pd.DataFrame) -> list[tuple]:
    """(measure, value, from, to) with dates as ISO strings, '' for an open end."""
    return [
        (
            row.measure,
            row.value,
            str(row.effective_from.date()),
            "" if pd.isna(row.effective_to) else str(row.effective_to.date()),
        )
        for row in frame.sort_values(["measure", "effective_from"]).itertuples()
    ]


def _doc(number: str, day: str, body: str) -> str:
    """A minimal advisory: header block, the body, a footer with a wrong year."""
    return (
        "ADVISORIES ARE AVAILABLE AT http://www.pancanal.com \n"
        "Panama Canal Authority \nVice Presidency for Operations \n"
        f"Advisory to Shipping No. {number} \n \n{day} \n"
        "TO:  All Shipping Agents, Owners, and Operators \n"
        "SUBJECT: Adjustment to the Maximum Allowable Draft in the Neopanamax Locks \n \n"
        f"{body}\n \nORIGINAL SIGNED \n3654-A (OP-I) \nV. 29/03/2023 \nOP, {day[:-4]}1999 \n"
    )


# --------------------------------------------------------------------------------------
# Index
# --------------------------------------------------------------------------------------


def test_index_rows_dedupe_on_url_and_resolve_relative_links(payload_dir):
    index = acp.parse_index(_text(payload_dir, "index.html"))
    assert list(index.columns) == list(acp.INDEX_COLUMNS)
    assert len(index) == 3  # four rows, one PDF listed under two categories
    dual = index.loc[index["index_no"] == "A-22-2024"].iloc[0]
    assert dual["categories"] == "Reservation Booking System;Maintenance"
    relative = index.loc[index["index_no"] == "A-42-2026", "url"].iloc[0]
    assert relative == "https://pancanal.com/wp-content/uploads/2026/11/ADV-42-2026-Increase.pdf"
    assert index["year"].tolist() == [2026, 2026, 2024]
    assert "\u2013" in index.loc[index["index_no"] == "A-42-2026", "title"].iloc[0]


def test_index_without_rows_is_an_error():
    with pytest.raises(fetch.FetchError):
        acp.parse_index("<html><table></table></html>")


# --------------------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------------------


def test_header_gives_number_and_date_not_the_footer(payload_dir):
    source_id, announced, _ = acp.parse_header(_text(payload_dir, "slots_maintenance.txt"))
    # The footer says "OP, April 9, 2023"; the header's year is the one that counts.
    assert (source_id, announced) == ("A-10-2024", pd.Timestamp("2024-04-09"))
    # "Advisory To Shipping" capitalisation and a single-digit number both parse.
    assert acp.parse_header("Advisory To Shipping No. A-8-2023\n\nFebruary 28, 2023")[:2] == (
        "A-08-2023", pd.Timestamp("2023-02-28"))
    assert acp.parse_header("Notice to Shipping N-1-2024, January 2, 2024") is None


def test_index_label_is_never_trusted(payload_dir):
    """The index row labelled A-22-2024 serves A-43-2024's PDF: the text decides."""
    index = acp.parse_index(_text(payload_dir, "index.html"))
    mislabelled = index.loc[index["index_no"] == "A-22-2024", "url"].iloc[0]
    text = _doc(
        "A-43-2024", "November 27, 2024",
        "The East Lane of Gatun Locks will be out of service due to concrete maintenance from 0001 "
        "hours on Thursday, December 12, 2024, until 2359 hours on Friday, December \n13, 2024 "
        "(48 hours).",
    )
    parsed = acp.parse_texts({mislabelled: text})
    assert set(parsed["source_id"]) == {"A-43-2024"}
    assert _rows(parsed) == [("lane_outage_gatun", 1.0, "2024-12-12", "2024-12-13")]


# --------------------------------------------------------------------------------------
# Dates and chaining
# --------------------------------------------------------------------------------------


def test_consecutive_steps_chain_and_the_table_adds_the_last(payload_dir):
    parsed = acp.parse_advisory(_text(payload_dir, "draft_steps.txt"))
    assert _rows(parsed) == [
        ("draft_neopanamax_ft", 47.5, "2023-04-19", "2023-04-26"),
        ("draft_neopanamax_ft", 47.0, "2023-04-27", "2023-05-04"),
        ("draft_neopanamax_ft", 46.5, "2023-05-05", "2023-05-11"),
        ("draft_neopanamax_ft", 46.0, "2023-05-12", ""),  # only in the table; open
    ]
    assert set(parsed["revises"]) == {"A-14-2023;A-16-2023"}
    assert (parsed["announced_on"] == pd.Timestamp("2023-04-13")).all()
    # "Vessels arriving with drafts over 14.02 m ..." is not an announcement.
    assert len(parsed) == 4


def test_remain_in_effect_until_and_a_restated_postponement(payload_dir):
    parsed = acp.parse_advisory(_text(payload_dir, "remain_in_effect.txt"))
    assert _rows(parsed) == [
        ("draft_neopanamax_ft", 44.5, "2023-05-29", "2023-06-12"),  # announcement date to X
        ("draft_neopanamax_ft", 44.0, "2023-06-13", "2023-06-24"),  # postponed-to date
        ("draft_neopanamax_ft", 43.5, "2023-06-25", ""),
        ("draft_panamax_ft", 39.0, "2023-07-09", ""),  # table row marked "Panamax locks Only"
    ]
    assert set(parsed["revises"]) == {"A-20-2023"}


def test_effective_immediately_is_the_announcement_date():
    text = _doc(
        "A-16-2024", "May 30, 2024",
        "Therefore, the maximum authorized draft for vessels transiting the Neopanamax locks will "
        "be 13.71 m (45.0 feet) TFW, effective immediately.",
    )
    assert _rows(acp.parse_advisory(text)) == [("draft_neopanamax_ft", 45.0, "2024-05-30", "")]


def test_from_to_ranges_booking_dates_and_until_further_notice(payload_dir):
    parsed = acp.parse_advisory(_text(payload_dir, "sentence_vs_table.txt"))
    # The sentence says Nov 3-6 / Nov 7-30; the tables say Nov 3-7 / Nov 8-14. The tables
    # disagree with the prose, so none of them is read — not even their per-lock rows.
    assert _rows(parsed) == [
        ("booking_slots_total", 25.0, "2023-11-03", "2023-11-06"),
        ("booking_slots_total", 24.0, "2023-11-07", "2023-11-30"),  # stated end kept
        ("booking_slots_total", 18.0, "2024-02-01", ""),
    ]
    # "approximately 32 vessels per day since July 30" and "below the current 13.41m" are
    # statements about the past and present, not announcements.
    assert "transit_capacity_daily" not in set(parsed["measure"])
    assert "draft_neopanamax_ft" not in set(parsed["measure"])


def test_maintenance_outages_slots_and_a_dated_table_total(payload_dir):
    parsed = acp.parse_advisory(_text(payload_dir, "slots_maintenance.txt"))
    assert _rows(parsed) == [
        ("booking_slots_panamax", 17.0, "2024-05-07", "2024-05-14"),
        ("booking_slots_panamax", 20.0, "2024-05-16", ""),  # "reinstated beginning May 16"
        # Total row adds up (6+6+2+7+3); the Regulars row is incomplete, so no per-lock
        # value is taken from the table. It is dated by the period stated just before it.
        ("booking_slots_total", 24.0, "2024-05-07", "2024-05-14"),
        ("lane_outage_gatun", 1.0, "2024-05-07", "2024-05-14"),
        ("lane_outage_miraflores", 1.0, "2024-05-11", "2024-05-12"),
    ]


def test_a_complete_table_gives_per_lock_slots_for_locks_the_prose_changes():
    body = (
        "The ACP announces an increase in booking slots in the Panamax locks beginning May 16, "
        "2024. \nThe following tables summarize the slot distribution: \n"
        "For booking dates from May 7, 2024, to May 15, 2024: \n"
        "Neopanamax 1 2 2 1 1 7 \nSupers  3 4 N/A 5 1 13 \nRegulars  2 - N/A 1 1 4 \n"
        "Total  6 6 2 7 3 24 \n"
        "For booking dates from May 16, 2024, until further notice: \n"
        "Neopanamax 1 2 2 1 1 7 \nSupers  3 4 N/A 9 2 18 \nRegulars  2 - N/A 3 1 6 \n"
        "Total  6 6 2 13 4 31 \n"
    )
    parsed = acp.parse_advisory(_doc("A-12-2024", "April 15, 2024", body))
    assert _rows(parsed) == [
        ("booking_slots_panamax", 17.0, "2024-05-07", "2024-05-15"),
        ("booking_slots_panamax", 24.0, "2024-05-16", ""),
        ("booking_slots_total", 24.0, "2024-05-07", "2024-05-15"),
        ("booking_slots_total", 31.0, "2024-05-16", ""),
    ]  # Neopanamax is restated unchanged (7, 7), so it is not announced


def test_a_no_measure_document_yields_zero_rows(payload_dir):
    parsed = acp.parse_advisory(_text(payload_dir, "no_measure.txt"))
    assert parsed.empty
    assert list(parsed.columns) == list(announcements.ANNOUNCEMENT_COLUMNS)


def test_a_text_without_a_header_is_refused_and_skipped():
    with pytest.raises(ValueError):
        acp.parse_advisory("effective May 3, 2023, 14.32 m (47.0 feet) TFW")
    with pytest.warns(UserWarning, match="no advisory header"):
        assert acp.parse_texts({"x": "no header here"}).empty


# --------------------------------------------------------------------------------------
# 2019-2020 shapes: suspensions, two lock sets in one sentence, "remain at"
# --------------------------------------------------------------------------------------


def test_suspended_values_are_dropped_and_each_value_takes_its_own_lock(payload_dir):
    parsed = acp.parse_advisory(_text(payload_dir, "suspension_2019.txt"))
    # Upper-case "ADVISORY TO SHIPPING No." header; "12.04m" without a space.
    assert set(parsed["source_id"]) == {"A-26-2019"}
    assert _rows(parsed) == [
        ("draft_neopanamax_ft", 44.0, "2019-07-11", ""),  # "will remain in effect until
        ("draft_panamax_ft", 39.5, "2019-07-11", ""),     #  further notice": from issue
    ]
    # The suspended 43.0/38.5 are never emitted; "12 inch (30.5 cm) decrements" is no value.
    assert set(parsed["revises"]) == {"A-24-2019"}


def test_remain_at_until_then_thereafter_effective_with_a_misprinted_date(payload_dir):
    parsed = acp.parse_advisory(_text(payload_dir, "remain_at_2020.txt"))
    assert _rows(parsed) == [
        ("draft_neopanamax_ft", 45.5, "2020-04-15", "2020-04-30"),  # "will remain at X until D"
        ("draft_neopanamax_ft", 45.0, "2020-05-01", ""),  # "effective May, 1, 2020"
    ]
    assert set(parsed["revises"]) == {"A-09-2020"}


def test_a_value_whose_lock_set_is_ambiguous_is_not_emitted():
    text = _doc(
        "A-05-2020", "March 2, 2020",
        "Effective June 1, 2020, the maximum authorized draft for the Neopanamax and Panamax locks "
        "will be 13.41 m (44.0 feet) TFW.",
    )
    assert acp.parse_advisory(text).empty


def test_two_values_two_locks_attribute_by_their_own_phrase():
    text = _doc(
        "A-06-2020", "March 9, 2020",
        "Effective April 1, 2020, the maximum authorized draft will be 13.56 m (44.5 feet) TFW for "
        "vessels transiting the Neopanamax locks and 11.89 m (39.0 feet) TFW for vessels transiting "
        "the Panamax locks.",
    )
    assert _rows(acp.parse_advisory(text)) == [
        ("draft_neopanamax_ft", 44.5, "2020-04-01", ""),
        ("draft_panamax_ft", 39.0, "2020-04-01", ""),
    ]


def test_a_condition_on_arriving_vessels_is_not_a_step():
    text = _doc(
        "A-07-2019", "February 12, 2019",
        "Effective March 13, 2019, vessels arriving with a maximum authorized draft of 13.72 m (45.0 "
        "feet) TFW may be allowed to transit, depending on the level of Gatun Lake.",
    )
    assert acp.parse_advisory(text).empty


# --------------------------------------------------------------------------------------
# Postponement against the archive so far
# --------------------------------------------------------------------------------------

EARLIER = _doc(
    "A-22-2026", "July 1, 2026",
    "Accordingly, the ACP announces that, effective August 15, 2026, the maximum authorized draft "
    "for vessels transiting the Neopanamax Locks will be 14.78 meters (48.5 feet) TFW.",
)
SCHEDULED = _doc(
    "A-25-2026", "August 5, 2026",
    "Effective August 26, 2026, the maximum authorized draft for vessels transiting the "
    "Neopanamax Locks will be 14.63 meters (48.0 feet) Tropical Fresh Water (TFW). Additionally, "
    "effective September 3, 2026, and until further notice, the maximum authorized draft for "
    "vessels transiting the Neopanamax Locks will be 14.48 meters (47.5 feet) TFW.",
)
POSTPONING = _doc(
    "A-29-2026", "August 20, 2026",
    "Additionally, the ACP will postpone until September 2, 2026, the maximum authorized draft of "
    "14.63 meters (48.0 feet) TFW in the Neopanamax Locks, scheduled to become effective on "
    "August 26, 2026.  Furthermore, the maximum authorized draft adjustment of 14.48 meters "
    "(47.5 feet) TFW, scheduled to become effective on September 3, 2026, will be postponed "
    "until October 1, 2026.",
)


def test_postponement_without_restatement_takes_the_value_in_force_from_prior():
    parsed = acp.parse_texts({"c": POSTPONING, "a": EARLIER, "b": SCHEDULED})
    latest = parsed.loc[parsed["source_id"] == "A-29-2026"]
    assert _rows(latest) == [
        # implied: 48.0 moves from Aug 26 to Sep 2, so the 48.5 then in force continues
        ("draft_neopanamax_ft", 48.5, "2026-08-26", "2026-09-01"),
        ("draft_neopanamax_ft", 48.0, "2026-09-02", "2026-09-30"),
        ("draft_neopanamax_ft", 47.5, "2026-10-01", ""),
    ]
    assert set(latest["revises"]) == {"A-25-2026"}
    # Realised schedule: 48.5 stays through Sep 1, as the postponement meant.
    realised = announcements.resolve(parsed, as_of=None, start="2026-08-25", end="2026-09-03")
    assert realised["value"].tolist() == [48.5] * 8 + [48.0, 48.0]


def test_postponement_without_prior_emits_only_what_it_states():
    alone = acp.parse_advisory(POSTPONING)
    assert [row[2] for row in _rows(alone)] == ["2026-09-02", "2026-10-01"]


def test_duplicate_documents_are_parsed_once():
    parsed = acp.parse_texts({"one.pdf": EARLIER, "two.pdf": EARLIER})
    assert len(parsed) == 1


# --------------------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------------------


@pytest.fixture
def raw(payload_dir) -> pd.DataFrame:
    names = ["draft_steps.txt", "remain_in_effect.txt", "sentence_vs_table.txt",
             "slots_maintenance.txt", "no_measure.txt"]
    texts = [_text(payload_dir, name) for name in names]
    return pd.DataFrame({"url": [f"https://example.invalid/{n}.pdf" for n in names], "text": texts})


def test_source_satisfies_the_interface(raw):
    assert isinstance(acp.SOURCE, features.CovariateSource)
    assert acp.SOURCE.meta.geographies == ("panama",)
    out = acp.SOURCE.to_features(raw)
    features.validate_features(out, source="acp_advisories")
    declared = {acp.SOURCE.meta.feature("panama", v) for v in acp.SOURCE.meta.variables}
    assert set(out["feature"]) <= declared
    assert "acp_advisories.panama.lane_outage_cocoli_lead2w" in set(out["feature"])  # default 0


def test_lead_rows_are_never_available_after_week_start_minus_lead(raw):
    out = acp.SOURCE.to_features(raw)
    for lead in acp.LEAD_WEEKS:
        part = out.loc[out["feature"].str.endswith(f"_lead{lead}w")]
        assert len(part)
        assert (part["available_at"] <= part["week_start"] - pd.Timedelta(weeks=lead)).all()


def test_lead_values_follow_the_announcement(raw):
    out = acp.SOURCE.to_features(raw)
    def by_week(feature: str) -> dict[str, tuple[float, str]]:
        rows = out.loc[out["feature"] == feature]
        return {str(r.week_start.date()): (r.value, str(r.available_at.date())) for r in rows.itertuples()}

    # Week of Sun 2024-05-05 holds days 7-11 of the Gatun outage (5 of 7 days). A-10-2024
    # was issued on April 9: known at lead 2 (as of April 21), not at lead 4 (April 7),
    # where the week reads as the 0-lanes default stamped with its as-of date.
    assert by_week("acp_advisories.panama.lane_outage_gatun_lead2w")["2024-05-05"] == (
        pytest.approx(5 / 7), "2024-04-09")
    assert by_week("acp_advisories.panama.lane_outage_gatun_lead4w")["2024-05-05"] == (
        0.0, "2024-04-07")
    slots = out.loc[out["feature"] == "acp_advisories.panama.booking_slots_total_lead2w"]
    # A-48-2023 (30 Oct 2023) announced 25 slots for Nov 3-6 and 24 from Nov 7; at lead 2
    # the week of Nov 12 is known on Oct 29 — one day too early — so it has no value yet.
    assert pd.Timestamp("2023-11-12") not in set(slots["week_start"])
    assert slots.loc[slots["week_start"] == "2023-11-19", "value"].iloc[0] == 24.0


def test_to_features_survives_the_harness(raw, harness_smoke):
    harness_smoke(acp.SOURCE.to_features(raw))


def test_empty_raw_gives_an_empty_valid_frame():
    out = acp.SOURCE.to_features(pd.DataFrame({"url": [], "text": []}))
    assert out.empty
    features.validate_features(out, source="acp_advisories")


# --------------------------------------------------------------------------------------
# Fetch, offline
# --------------------------------------------------------------------------------------


def _pdf(lines: list[str]) -> bytes:
    """A one-page PDF whose text layer is ``lines``: enough for pypdf, nothing more."""
    escaped = [line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)") for line in lines]
    stream = ("BT /F1 10 Tf 14 TL 40 760 Td " + " ".join(f"({e}) Tj T*" for e in escaped) + " ET").encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
         b"/Resources << /Font << /F1 5 0 R >> >> >>"),
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    for offset in offsets:
        out += b"%010d 00000 n \n" % offset
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref)
    return bytes(out)


def test_extract_text_reads_the_text_layer():
    text = acp.extract_text(_pdf(["Advisory to Shipping No. A-26-2024", "August 5, 2024"]))
    assert acp.parse_header(text)[:2] == ("A-26-2024", pd.Timestamp("2024-08-05"))


def test_fetch_filters_caches_and_snapshots(payload_dir, tmp_path, monkeypatch):
    monkeypatch.setenv("CHOKEPOINT_NO_SLEEP", "1")
    for attribute, path in {
        "PROJECT_ROOT": tmp_path,
        "SNAPSHOT_ROOT": tmp_path / "snapshots",
        "MANIFEST_PATH": tmp_path / "MANIFEST.json",
        "CACHE_DIR": tmp_path / "cache",
    }.items():
        monkeypatch.setattr(fetch, attribute, path)
    pauses: list[float] = []
    monkeypatch.setattr(fetch, "_sleep", pauses.append)

    pdf = _pdf([
        "Advisory To Shipping No. A-43-2024", "November 27, 2024",
        ("The East Lane of Gatun Locks will be out of service from December 12, 2024, "
         "until December 13, 2024."),
    ])
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        if str(request.url) == acp.INDEX_URL:
            return httpx.Response(200, text=_text(payload_dir, "index.html"))
        return httpx.Response(200, content=pdf)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        raw = acp.SOURCE.fetch(start=date(2024, 1, 1), end=date(2024, 12, 31), client=client)
        again = acp.SOURCE.fetch(start=date(2024, 1, 1), end=date(2024, 12, 31), client=client)

    # 2026 rows are outside the window; the monthly summary is outside the categories.
    assert raw["url"].tolist() == [
        "https://pancanal.com/wp-content/uploads/2024/01/ADV-43-2024-VC-Scheduled-Maintenance-at-Gatun-Locks.pdf"
    ]
    assert raw["source_id"].tolist() == ["A-43-2024"]  # from the text, not "A-22-2024"
    assert list(raw.columns) == list(acp.RAW_COLUMNS)
    pdf_requests = [url for url in seen if url.endswith(".pdf")]
    assert len(pdf_requests) == 1  # the second run read the cache
    assert pauses and min(pauses) >= 1.0
    assert again["text"].tolist() == raw["text"].tolist()
    assert any((tmp_path / "snapshots").glob("*/acp_advisories.parquet"))
    assert "acp_advisories" in (tmp_path / "MANIFEST.json").read_text(encoding="utf-8")
    parsed = acp.parse_texts(dict(zip(raw["url"], raw["text"], strict=True)))
    assert _rows(parsed) == [("lane_outage_gatun", 1.0, "2024-12-12", "2024-12-13")]


# --------------------------------------------------------------------------------------
# Ground truth: scored on documents a real fetch cached
# --------------------------------------------------------------------------------------


@pytest.mark.network
@pytest.mark.slow
def test_parser_against_the_hand_coded_ground_truth():
    """Row and field scores on the coded advisories, read from ``fetch.CACHE_DIR / "acp"``.

    Populate the cache with ``acp_advisories.SOURCE.fetch(start=date(2023, 1, 1),
    end=date(2026, 12, 31))``. The bar is the score measured when the parser was written
    (S04): 86 of 87 rows matched, none spurious; the miss is A-08-2024's derived 26 slots,
    which the document never prints.
    """
    cache = fetch.CACHE_DIR / "acp"
    # The FAT drive writes ._* AppleDouble sidecars next to every file; they are not data.
    paths = sorted(p for p in cache.glob("*.txt") if not p.name.startswith("._")) if cache.is_dir() else []
    if not paths:
        pytest.skip(f"no cached advisory texts in {cache}; run SOURCE.fetch first")
    parsed = acp.parse_texts({p.name: p.read_text(encoding="utf-8") for p in paths})
    truth = announcements.load_ground_truth("acp_advisories")
    coded = set(truth["source_id"])
    if not coded <= set(parsed["source_id"]) | set(truth.loc[truth["measure"] == "none", "source_id"]):
        pytest.skip("the cache does not hold every coded advisory")
    report = announcements.score_against_ground_truth(parsed, truth)
    assert report["row_precision"] >= 0.95, report["spurious"]
    assert report["row_recall"] >= 0.95, report["missed"]
    for name, scores in report["fields"].items():
        assert scores["precision"] >= 0.95, (name, report["field_errors"])
