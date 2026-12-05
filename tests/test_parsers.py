"""Unit tests for Track B engineering file parsers and workspace indexer.

All fixtures are generated synthetically in tmp_path (zero dev-task or grader files).
"""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

TOOLS_DIR = Path(__file__).resolve().parents[1] / "tools"
PARSERS_DIR = TOOLS_DIR / "parsers"
for p in (str(TOOLS_DIR), str(PARSERS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import bench_parsers
import doc_email_dump
import dxf_dump
import ifc_dump
import pdf_dump
import sec_dump
import workspace_index
import xlsx_dump


def test_dxf_dump_extracts_layers_blocks_attribs_and_revisions(tmp_path: Path):
    p = tmp_path / "hall_rev2.dxf"
    bench_parsers.make_dxf(p)
    data = dxf_dump.dump_dxf(p)
    compact = dxf_dump.format_compact(data)
    assert "E-POWR-DEVC" in compact
    assert "RECEPT_L6-30" in compact
    assert "120" in compact  # 120 receptacle inserts
    assert "ASI-004" in compact or "REV 2" in compact


def test_ifc_dump_extracts_spatial_hierarchy_and_elements(tmp_path: Path):
    p = tmp_path / "campus.ifc"
    bench_parsers.make_ifc(p)
    data = ifc_dump.dump_ifc(p)
    compact = ifc_dump.format_compact(data)
    assert data["schema"].upper().startswith("IFC4")
    assert data["total_elements"] == 87
    assert "IfcColumn" in data["class_counts"]
    assert "IfcCableCarrierSegment" in data["class_counts"]
    assert "Level 1" in compact and "Level 2" in compact


def test_pdf_dump_extracts_revisions_and_flags_visual_pages(tmp_path: Path):
    p = tmp_path / "spec_rev2.pdf"
    bench_parsers.make_pdf(p)
    data = pdf_dump.dump_pdf(p)
    compact = pdf_dump.format_compact(data)
    assert data["page_count"] == 7
    assert "26 05 19" in compact
    assert "ASI-004" in compact or "Addendum 2" in compact
    # At least one vector/raster page should be flagged for visual inspection
    flagged = [pg for pg in data.get("pages", []) if pg.get("needs_visual_inspection")]
    assert len(flagged) >= 1


def test_xlsx_dump_detects_hidden_sheets_rows_and_formulas(tmp_path: Path):
    p = tmp_path / "lv_schedule.xlsx"
    bench_parsers.make_xlsx(p)
    data = xlsx_dump.dump_xlsx(p)
    compact = xlsx_dump.format_compact(data)
    assert "LV_Schedule" in compact
    assert "Cost_Summary" in compact
    assert "Superseded_RevA_Rates" in compact
    assert "hidden" in compact.lower()
    assert "SUMIF" in compact or "SUM(" in compact


def test_docx_dump_captures_tracked_changes_header_and_table(tmp_path: Path):
    p = tmp_path / "eor_memo_rev1.docx"
    bench_parsers.make_docx(p)
    data = doc_email_dump.dump_document(p)
    compact = doc_email_dump.format_compact(data)
    assert "REV 1" in compact
    assert "139 C" in compact  # w:ins
    assert "181 C" in compact  # w:del


def test_mbox_dump_deduplicates_quotes_and_preserves_override(tmp_path: Path):
    p = tmp_path / "thread.mbox"
    bench_parsers.make_mbox(p)
    data = doc_email_dump.dump_document(p)
    compact = doc_email_dump.format_compact(data)
    assert "3.8 MW" in compact
    assert "supersedes" in compact.lower()


def test_workspace_index_routes_all_families(tmp_path: Path):
    bench_parsers.make_dxf(tmp_path / "plan_rev2.dxf")
    bench_parsers.make_ifc(tmp_path / "site.ifc")
    bench_parsers.make_pdf(tmp_path / "spec_addendum2.pdf")
    bench_parsers.make_xlsx(tmp_path / "schedule.xlsx")
    bench_parsers.make_docx(tmp_path / "memo_rev1.docx")
    bench_parsers.make_mbox(tmp_path / "emails.mbox")

    idx = workspace_index.index_workspace(tmp_path, parse_contents=True)
    assert idx["total_files"] == 6
    parsers_used = {f["parsed"]["parser"] for f in idx["files"]}
    assert parsers_used == {"dxf_dump", "ifc_dump", "pdf_dump", "xlsx_dump", "doc_email_dump"}
    assert "plan_rev2.dxf" in idx["files_with_revision_cues"]
    assert "spec_addendum2.pdf" in idx["files_with_revision_cues"]
    assert "memo_rev1.docx" in idx["files_with_revision_cues"]


def test_pdf_toc_index_search_and_page_slice(tmp_path: Path):
    p = tmp_path / "spec.pdf"
    bench_parsers.make_pdf(p)
    idx = pdf_dump.index_pdf(p)
    assert idx["mode"] == "toc_index"
    assert idx["page_count"] == 7

    hits = pdf_dump.search_pdf(p, "THHN/THWN-2")
    assert hits["total_matching_pages"] >= 1
    assert len(hits["hits"]) >= 1

    sliced = pdf_dump.dump_pdf(p, pages=[2])
    assert len(sliced["pages"]) == 1
    assert sliced["pages"][0]["page"] == 2


def test_ifc_query_filters_by_class_and_storey(tmp_path: Path):
    p = tmp_path / "campus.ifc"
    bench_parsers.make_ifc(p)
    res = ifc_dump.query_ifc(p, ifc_classes={"IfcColumn"}, storey="Level 1", max_elements=10)
    assert res["query_matched_elements"] == 30
    assert len(res["elements"]) == 10
    assert all(e["cls"] == "IfcColumn" for e in res["elements"])


def test_sec_dump_parses_ufgs_xml(tmp_path: Path):
    p = tmp_path / "26 05 19.SEC"
    p.write_text(
        '<?xml version="1.0" encoding="utf-8"?>'
        "<SEC><HDR>Superseding UFGS-26 05 19 (2022) <PRA>USACE</PRA></HDR>"
        "<SCN>SECTION 26 05 19</SCN><STL>INSULATED WIRE AND CABLE</STL><DTE>02/26</DTE>"
        "<PRT><TTL>PART 1 GENERAL</TTL><SPT><TTL>1.1 REFERENCES</TTL>"
        "<TXT>Comply with <RID>NFPA 70</RID> and submit <SUB>Conductor Test Reports</SUB>.</TXT>"
        "</SPT></PRT></SEC>",
        encoding="utf-8",
    )
    data = sec_dump.dump_sec(p)
    assert data["section"] == "SECTION 26 05 19"
    assert data["preparing_activity"] == "USACE"
    assert "NFPA 70" in data["references"]
    assert "Conductor Test Reports" in data["submittals"]
    assert len(data["supersedes"]) == 1
    compact = sec_dump.format_compact(data)
    assert "INSULATED WIRE AND CABLE" in compact

