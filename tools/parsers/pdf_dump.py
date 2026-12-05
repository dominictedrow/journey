#!/usr/bin/env python3
"""Compact engineering PDF & drawing sheet parser for the PLE Agent Harness.

Features:
- Fast primary pass via PyMuPDF (`pymupdf` / `fitz`) with `find_tables()` and
  lazy `pdfplumber` fallback on pages where rule-based table detection misses.
- Extracts document metadata, page count, TOC/bookmarks, deduplicated prose
  blocks (excluding text already captured inside structured Markdown tables),
  and spatial `[x%, y%]` callout tags on vector drawing sheets.
- Automatic Title Block & Revision Scanner per page (`Rev`, `Revision`,
  `Addendum`, `ASI`, `RFI`, `Date`, `Sheet`, `Superseded` / `Preliminary` / `IFC`).
- Automatic Scanned / Vector-Drawing Page Detector (`needs_visual_inspection: true`)
  that distinguishes true CAD drawings and raster scans from bordered tables.
- Optional `--render-dir DIR` renders ONLY flagged visual pages at bounded
  150 DPI PNG (capped at 3000 px max dimension for 4 GB RAM safety), avoiding
  vision token waste on plain specification or schedule pages.

CLI:
    python pdf_dump.py <file.pdf> [--json] [--render-dir DIR] [--dpi 150]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
from typing import Any

try:
    import pymupdf as fitz  # PyMuPDF >= 1.24 / 2.x (avoids fitz FutureWarning)
except ImportError:  # pragma: no cover
    import fitz  # type: ignore[no-redef]


# --- Regex patterns for engineering Title Block & Revision scanning ---

SHEET_ID_RE = re.compile(
    r"\b(?:SHEET|SHT|DWG(?:\s*NO\.?)?|DRAWING)\s*[:#-]?\s*"
    r"([A-Z]{1,3}[-.]?\d{1,4}(?:\.\d{1,2})?[A-Z]?)\b"
    r"|\b([ECMSALPGFD][-]\d{2,4}(?:\.\d{1,2})?[A-Z]?)\b",
    re.I,
)
SHEET_OF_RE = re.compile(r"\bSHEET\s+(\d{1,3}\s+OF\s+\d{1,3})\b", re.I)

REVISION_RE = re.compile(
    r"\b(?:REV(?:ISION)?\.?\s*(?:NO\.?\s*)?[:#-]?\s*([0-9]{1,2}|[A-Z])\b)",
    re.I,
)
ADDENDUM_ASI_RE = re.compile(
    r"\b("
    r"ADDENDUM\s*(?:NO\.?\s*)?[0-9A-Z]+"
    r"|ASI[-#\s]*0*[0-9]{1,3}"
    r"|RFI[-#\s]*0*[0-9]{1,4}"
    r"|BULLETIN\s*[0-9]{1,3}"
    r"|CCN[-#\s]*0*[0-9]{1,3}"
    r")\b",
    re.I,
)
DATE_RE = re.compile(
    r"\b("
    r"20\d{2}-\d{2}-\d{2}"
    r"|\d{1,2}/\d{1,2}/(?:20)?\d{2}"
    r"|\d{1,2}\s+(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|SEPT|OCT|NOV|DEC)[A-Z]*\.?,?\s+20\d{2}"
    r"|(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|SEPT|OCT|NOV|DEC)[A-Z]*\.?\s+\d{1,2},?\s+20\d{2}"
    r")\b",
    re.I,
)
STATUS_FLAG_RE = re.compile(
    r"\b("
    r"SUPERSEDED"
    r"|OBSOLETE"
    r"|VOID"
    r"|NOT\s+FOR\s+CONSTRUCTION"
    r"|PRELIMINARY"
    r"|ISSUED\s+FOR\s+CONSTRUCTION"
    r"|ISSUED\s+FOR\s+BID"
    r"|FOR\s+PERMIT"
    r"|DRAFT"
    r"|GOVERNING"
    r")\b",
    re.I,
)
REVISION_LINE_CUE_RE = re.compile(
    r"\b(rev(?:ision)?|addendum|asi|superseded|obsolete|issued\s+for|sheet|date|dwg)\b",
    re.I,
)


def _dedupe_preserve(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        norm = re.sub(r"\s+", " ", item.strip())
        if not norm:
            continue
        key = norm.upper()
        if key not in seen:
            seen.add(key)
            out.append(norm)
    return out


def _clean_cell(val: Any) -> str:
    if val is None:
        return ""
    text = str(val).replace("\r\n", "\n").replace("\r", "\n")
    parts = [line.strip() for line in text.split("\n") if line.strip()]
    cleaned = " / ".join(parts)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned.replace("|", "\\|")


def _rows_to_markdown(raw_rows: list[list[Any]]) -> tuple[str, int, int] | None:
    if not raw_rows:
        return None
    cleaned_rows = [[_clean_cell(c) for c in row] for row in raw_rows]
    # Drop completely empty rows
    cleaned_rows = [r for r in cleaned_rows if any(c for c in r)]
    if len(cleaned_rows) < 2:
        return None
    max_cols = max(len(r) for r in cleaned_rows)
    if max_cols < 2:
        return None
    padded = [r + [""] * (max_cols - len(r)) for r in cleaned_rows]
    # Drop completely empty columns
    keep_cols = [c for c in range(max_cols) if any(row[c] for row in padded)]
    if len(keep_cols) < 2:
        return None
    matrix = [[row[c] for c in keep_cols] for row in padded]
    # Require at least 3 non-empty cells overall to avoid bogus 2x2 border artifacts
    non_empty_cells = sum(1 for r in matrix for c in r if c)
    if non_empty_cells < 3:
        return None

    header = matrix[0]
    sep = ["---"] * len(keep_cols)
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    for row in matrix[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines), len(matrix), len(keep_cols)


def _point_in_any_rect(x: float, y: float, rects: list[fitz.Rect], pad: float = 6.0) -> bool:
    for r in rects:
        if (r.x0 - pad) <= x <= (r.x1 + pad) and (r.y0 - pad) <= y <= (r.y1 + pad):
            return True
    return False


def _rect_overlap_fraction(block_rect: fitz.Rect, container_rects: list[fitz.Rect]) -> float:
    b_area = max(block_rect.width * block_rect.height, 1e-6)
    best = 0.0
    for r in container_rects:
        expanded = fitz.Rect(r.x0 - 3.0, r.y0 - 3.0, r.x1 + 3.0, r.y1 + 3.0)
        inter = block_rect & expanded
        if not inter.is_empty:
            frac = (inter.width * inter.height) / b_area
            if frac > best:
                best = frac
    return best


def _count_vector_primitives(
    drawings: list[dict[str, Any]],
    table_rects: list[fitz.Rect],
    page_rect: fitz.Rect,
) -> tuple[int, int]:
    """Return (total_primitives, non_table_primitives)."""
    total = 0
    non_table = 0
    border_margin = 28.0
    for d in drawings:
        d_rect = fitz.Rect(d.get("rect", page_rect))
        # Ignore a single full-page outer frame rectangle
        is_page_frame = (
            abs(d_rect.width - page_rect.width) < 72.0
            and abs(d_rect.height - page_rect.height) < 72.0
            and len(d.get("items", [])) <= 4
        )
        items = d.get("items", [])
        if not items:
            total += 1
            cx, cy = (d_rect.x0 + d_rect.x1) * 0.5, (d_rect.y0 + d_rect.y1) * 0.5
            if not is_page_frame and not _point_in_any_rect(cx, cy, table_rects, pad=10.0):
                non_table += 1
            continue

        for item in items:
            total += 1
            if is_page_frame:
                continue
            op = item[0]
            cx, cy = (d_rect.x0 + d_rect.x1) * 0.5, (d_rect.y0 + d_rect.y1) * 0.5
            if op == "l" and len(item) >= 3:
                p1, p2 = item[1], item[2]
                cx, cy = (p1.x + p2.x) * 0.5, (p1.y + p2.y) * 0.5
            elif op == "re" and len(item) >= 2:
                r = item[1]
                cx, cy = (r.x0 + r.x1) * 0.5, (r.y0 + r.y1) * 0.5
            elif op == "c" and len(item) >= 5:
                p1, p4 = item[1], item[4]
                cx, cy = (p1.x + p4.x) * 0.5, (p1.y + p4.y) * 0.5

            # Skip header/footer rule lines right on page margins
            near_top_bottom_rule = (
                cy < border_margin or cy > (page_rect.height - border_margin)
            )
            if near_top_bottom_rule:
                continue
            if not _point_in_any_rect(cx, cy, table_rects, pad=10.0):
                non_table += 1
    return total, non_table


def _scan_title_block(
    page_rect: fitz.Rect,
    raw_blocks: list[tuple[Any, ...]],
    full_text: str,
) -> dict[str, Any]:
    """Scan page text + spatial title-block zones for sheet, rev, addendum, ASI, dates, status."""
    # Title block zone: right 38% or bottom 24% of page (covers ANSI/ARCH sheets + portrait specs)
    tb_x = page_rect.x0 + 0.62 * page_rect.width
    tb_y = page_rect.y0 + 0.76 * page_rect.height
    tb_texts: list[str] = []
    standalone_superseded = False

    for b in raw_blocks:
        if len(b) < 7 or b[6] != 0:
            continue
        x0, y0, x1, y1, btxt = float(b[0]), float(b[1]), float(b[2]), float(b[3]), str(b[4])
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        if cx >= tb_x or cy >= tb_y or cy <= (page_rect.y0 + 0.10 * page_rect.height):
            tb_texts.append(btxt)
        # Check if a short stamp/callout or title-block status explicitly stamps the sheet superseded/void
        compact_b = re.sub(r"\s+", " ", btxt).strip()
        if len(compact_b) <= 90 and re.search(r"\b(SUPERSEDED|VOID|OBSOLETE)\b", compact_b, re.I):
            # Ignore prose sentences like "Prior Rev 0 was superseded by Rev 1" unless it's a stamp/label
            if not re.search(r"\b(was|is|were|prior|previous|replaces|replaced)\b", compact_b, re.I):
                standalone_superseded = True

    tb_joined = "\n".join(tb_texts)
    # Prefer sheet IDs in title block zone first, then full page
    sheets: list[str] = []
    for target in (tb_joined, full_text):
        for m in SHEET_ID_RE.finditer(target):
            hit = m.group(1) or m.group(2)
            if hit:
                # Filter common false-positive code refs like E-84 (ASTM E-84) or C-900
                up = hit.upper()
                if up in {"E-84", "E-119", "C-900", "A-36", "F-1554"}:
                    continue
                sheets.append(up)
        for m in SHEET_OF_RE.finditer(target):
            sheets.append(f"SHEET {m.group(1).upper()}")

    revs = [f"Rev {m.group(1).upper()}" for m in REVISION_RE.finditer(full_text)]
    addenda = [m.group(1) for m in ADDENDUM_ASI_RE.finditer(full_text)]
    dates = [m.group(1) for m in DATE_RE.finditer(full_text)]
    statuses = [m.group(1).upper() for m in STATUS_FLAG_RE.finditer(full_text)]

    cue_lines: list[str] = []
    for line in full_text.splitlines():
        s = re.sub(r"\s+", " ", line).strip()
        if 4 <= len(s) <= 140 and REVISION_LINE_CUE_RE.search(s):
            if any(
                rx.search(s)
                for rx in (REVISION_RE, ADDENDUM_ASI_RE, STATUS_FLAG_RE, SHEET_ID_RE)
            ):
                cue_lines.append(s)

    sheets = _dedupe_preserve(sheets)[:4]
    revs = _dedupe_preserve(revs)[:8]
    addenda = _dedupe_preserve(addenda)[:8]
    dates = _dedupe_preserve(dates)[:8]
    statuses = _dedupe_preserve(statuses)[:6]
    cue_lines = _dedupe_preserve(cue_lines)[:6]

    has_any = bool(sheets or revs or addenda or statuses)
    return {
        "has_cues": has_any,
        "sheet_ids": sheets,
        "revisions": revs,
        "addenda_asi": addenda,
        "dates": dates,
        "status_flags": statuses,
        "sheet_marked_superseded": standalone_superseded,
        "mentions_superseded": any(s in {"SUPERSEDED", "OBSOLETE", "VOID"} for s in statuses),
        "cue_snippets": cue_lines,
    }


def _classify_visual_page(
    page_rect: fitz.Rect,
    image_infos: list[dict[str, Any]],
    vector_paths: int,
    vector_primitives: int,
    non_table_vector_primitives: int,
    table_count: int,
    alpha_num_chars: int,
    non_table_words: int,
) -> tuple[bool, list[str], dict[str, Any]]:
    """Determine if a page requires VLM/OCR visual inspection vs text/table extraction."""
    page_area = max(page_rect.width * page_rect.height, 1.0)
    is_oversize_sheet = max(page_rect.width, page_rect.height) > 900.0  # > Letter/Legal (e.g. 11x17, ARCH D)

    max_img_ratio = 0.0
    sum_img_ratio = 0.0
    for info in image_infos:
        bbox = info.get("bbox")
        if bbox:
            ir = fitz.Rect(bbox) & page_rect
            if not ir.is_empty:
                ratio = (ir.width * ir.height) / page_area
                max_img_ratio = max(max_img_ratio, ratio)
                sum_img_ratio += ratio
    sum_img_ratio = min(sum_img_ratio, 1.0)

    reasons: list[str] = []
    # 1. Scanned / full-page or large raster image with sparse selectable text
    if (sum_img_ratio >= 0.35 and alpha_num_chars < 300) or (
        max_img_ratio >= 0.55 and alpha_num_chars < 700
    ):
        reasons.append("scanned_or_raster_page")
    elif len(image_infos) >= 1 and sum_img_ratio >= 0.20 and non_table_words < 100 and table_count == 0:
        reasons.append("raster_figure_sparse_text")

    # 2. Vector CAD drawing / floor plan / one-line diagram (excluding table borders)
    if non_table_vector_primitives >= 180:
        reasons.append("dense_vector_drawing")
    elif non_table_vector_primitives >= 55 and non_table_words < 450:
        reasons.append("vector_drawing_sparse_prose")
    elif is_oversize_sheet and non_table_vector_primitives >= 25:
        reasons.append("oversize_engineering_sheet")

    metrics = {
        "size_pt": [round(page_rect.width, 1), round(page_rect.height, 1)],
        "is_oversize_sheet": is_oversize_sheet,
        "alpha_num_chars": alpha_num_chars,
        "non_table_words": non_table_words,
        "image_count": len(image_infos),
        "image_area_ratio": round(sum_img_ratio, 3),
        "vector_paths": vector_paths,
        "vector_primitives": vector_primitives,
        "non_table_vector_primitives": non_table_vector_primitives,
    }
    return bool(reasons), reasons, metrics


def dump_pdf(
    path: str | Path,
    render_dir: str | Path | None = None,
    *,
    dpi: int = 150,
    max_render_dim_px: int = 3000,
    use_pdfplumber_fallback: bool = True,
    pages: list[int] | None = None,
) -> dict[str, Any]:
    """Parse an engineering PDF into compact structured text, Markdown tables,
    revision/title-block cues, and selective 150 DPI renders of visual pages.
    """
    pdf_path = Path(path)
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    out_render_dir = Path(render_dir) if render_dir is not None else None
    if out_render_dir is not None:
        out_render_dir.mkdir(parents=True, exist_ok=True)

    plumber_doc = None
    doc = fitz.open(pdf_path)
    try:
        raw_meta = doc.metadata or {}
        clean_meta = {
            k: v.strip()
            for k, v in raw_meta.items()
            if isinstance(v, str) and v.strip()
        }
        toc = [
            {"level": int(item[0]), "title": str(item[1]).strip(), "page": int(item[2])}
            for item in (doc.get_toc(simple=True) or [])
        ]

        pages_data: list[dict[str, Any]] = []
        visual_pages: list[int] = []
        rendered_files: list[str] = []
        all_revisions: list[str] = []
        all_addenda: list[str] = []
        all_sheets: list[str] = []
        pages_with_rev_cues: list[int] = []
        superseded_pages: list[int] = []

        selected_pages = (
            [p - 1 for p in pages if 1 <= p <= len(doc)]
            if pages is not None
            else list(range(len(doc)))
        )
        for page_idx in selected_pages:
            page_num = page_idx + 1
            page = doc[page_idx]
            p_rect = page.rect

            # 1. Table extraction (PyMuPDF primary pass + lazy pdfplumber fallback)
            tables_out: list[dict[str, Any]] = []
            table_rects: list[fitz.Rect] = []
            table_source = "none"

            try:
                found = page.find_tables()
                for t in found.tables:
                    md_res = _rows_to_markdown(t.extract())
                    if md_res is not None:
                        md_str, n_rows, n_cols = md_res
                        tb_rect = fitz.Rect(t.bbox)
                        table_rects.append(tb_rect)
                        tables_out.append(
                            {
                                "rows": n_rows,
                                "cols": n_cols,
                                "bbox": [round(x, 1) for x in tb_rect],
                                "source": "pymupdf",
                                "markdown": md_str,
                            }
                        )
                if tables_out:
                    table_source = "pymupdf"
            except Exception:
                pass

            drawings = page.get_drawings()
            raw_blocks = page.get_text("blocks", sort=True)
            full_text = page.get_text("text", sort=True) or ""

            # Trigger lazy pdfplumber fallback only if PyMuPDF found 0 tables
            # on a page with multiple vector strokes and multi-space/columnar text cues
            if (
                not tables_out
                and use_pdfplumber_fallback
                and len(drawings) >= 4
                and len(full_text) >= 60
            ):
                try:
                    import pdfplumber  # lazy import

                    if plumber_doc is None:
                        plumber_doc = pdfplumber.open(pdf_path)
                    p_page = plumber_doc.pages[page_idx]
                    for p_tab in p_page.find_tables():
                        md_res = _rows_to_markdown(p_tab.extract())
                        if md_res is not None:
                            md_str, n_rows, n_cols = md_res
                            tb_rect = fitz.Rect(p_tab.bbox)
                            table_rects.append(tb_rect)
                            tables_out.append(
                                {
                                    "rows": n_rows,
                                    "cols": n_cols,
                                    "bbox": [round(x, 1) for x in tb_rect],
                                    "source": "pdfplumber",
                                    "markdown": md_str,
                                }
                            )
                    if tables_out:
                        table_source = "pdfplumber"
                except Exception:
                    pass

            # 2. Vector & raster density analysis
            image_infos = page.get_image_info(xrefs=True)
            vec_prims, non_table_vec_prims = _count_vector_primitives(
                drawings, table_rects, p_rect
            )

            # 3. Extract non-table text blocks (deduplicating cells already inside tables)
            prose_blocks: list[str] = []
            spatial_callouts: list[dict[str, Any]] = []
            for b in raw_blocks:
                if len(b) < 7 or b[6] != 0:
                    continue
                b_rect = fitz.Rect(b[0], b[1], b[2], b[3])
                if table_rects and _rect_overlap_fraction(b_rect, table_rects) >= 0.60:
                    continue
                txt = str(b[4]).strip()
                if not txt:
                    continue
                norm_txt = "\n".join(
                    re.sub(r"[ \t]+", " ", ln).strip()
                    for ln in txt.splitlines()
                    if ln.strip()
                )
                if not norm_txt:
                    continue
                prose_blocks.append(norm_txt)
                cx_pct = round(100.0 * (0.5 * (b_rect.x0 + b_rect.x1) - p_rect.x0) / max(p_rect.width, 1.0), 1)
                cy_pct = round(100.0 * (0.5 * (b_rect.y0 + b_rect.y1) - p_rect.y0) / max(p_rect.height, 1.0), 1)
                spatial_callouts.append(
                    {"pos_pct": [cx_pct, cy_pct], "text": norm_txt.replace("\n", " / ")}
                )

            non_table_text = "\n\n".join(prose_blocks)
            alpha_num_chars = sum(1 for ch in full_text if ch.isalnum())
            non_table_words = len(non_table_text.split())

            # 4. Classify Scanned / Vector-Drawing visual inspection need
            needs_visual, visual_reasons, density_metrics = _classify_visual_page(
                page_rect=p_rect,
                image_infos=image_infos,
                vector_paths=len(drawings),
                vector_primitives=vec_prims,
                non_table_vector_primitives=non_table_vec_prims,
                table_count=len(tables_out),
                alpha_num_chars=alpha_num_chars,
                non_table_words=non_table_words,
            )

            # 5. Title Block & Revision Scanner
            tb_scan = _scan_title_block(p_rect, raw_blocks, full_text)
            if tb_scan["has_cues"]:
                pages_with_rev_cues.append(page_num)
            if tb_scan["sheet_marked_superseded"] or tb_scan["mentions_superseded"]:
                superseded_pages.append(page_num)
            all_revisions.extend(tb_scan["revisions"])
            all_addenda.extend(tb_scan["addenda_asi"])
            all_sheets.extend(tb_scan["sheet_ids"])

            # 6. Selective bounded 150 DPI rendering ONLY for visual pages
            render_info: dict[str, Any] | None = None
            if needs_visual:
                visual_pages.append(page_num)
                if out_render_dir is not None:
                    max_pt = max(p_rect.width, p_rect.height, 1.0)
                    capped_dpi = min(dpi, int(max_render_dim_px * 72.0 / max_pt))
                    effective_dpi = max(72, capped_dpi)
                    pix = page.get_pixmap(dpi=effective_dpi, alpha=False)
                    png_name = f"{pdf_path.stem}_p{page_num:03d}.png"
                    png_path = out_render_dir / png_name
                    pix.save(str(png_path))
                    rendered_files.append(str(png_path))
                    render_info = {
                        "path": str(png_path),
                        "dpi": effective_dpi,
                        "size_px": [pix.width, pix.height],
                        "size_bytes": png_path.stat().st_size,
                    }

            page_entry: dict[str, Any] = {
                "page": page_num,
                "needs_visual_inspection": needs_visual,
                "visual_reasons": visual_reasons,
                "metrics": density_metrics,
                "title_block": tb_scan,
                "table_source": table_source,
                "tables": tables_out,
                "text_blocks": prose_blocks,
            }
            if any("vector_drawing" in r or "oversize" in r for r in visual_reasons):
                page_entry["spatial_callouts"] = spatial_callouts
            if render_info is not None:
                page_entry["rendered_png"] = render_info

            pages_data.append(page_entry)

        return {
            "file": pdf_path.name,
            "path": str(pdf_path),
            "size_bytes": pdf_path.stat().st_size,
            "page_count": len(doc),
            "metadata": clean_meta,
            "toc": toc,
            "visual_inspection_summary": {
                "flagged_page_count": len(visual_pages),
                "flagged_pages": visual_pages,
                "plain_text_or_table_pages": [
                    p["page"] for p in pages_data if not p["needs_visual_inspection"]
                ],
                "rendered_pngs": rendered_files,
            },
            "revision_summary": {
                "pages_with_cues": pages_with_rev_cues,
                "pages_mentioning_superseded": superseded_pages,
                "sheet_ids": _dedupe_preserve(all_sheets),
                "revisions": _dedupe_preserve(all_revisions),
                "addenda_asi": _dedupe_preserve(all_addenda),
            },
            "pages": pages_data,
        }
    finally:
        doc.close()
        if plumber_doc is not None:
            plumber_doc.close()


def format_compact(data: dict[str, Any]) -> str:
    """Format `dump_pdf()` output into a token-lean Markdown digest for LLM context."""
    lines: list[str] = []
    lines.append(
        f"# PDF: {data['file']} ({data['page_count']} pages, {data['size_bytes']:,} bytes)"
    )

    meta = data.get("metadata") or {}
    meta_bits = [
        f"{k}={meta[k]}"
        for k in ("title", "author", "subject", "modDate")
        if meta.get(k)
    ]
    if meta_bits:
        lines.append("Metadata: " + " | ".join(meta_bits))

    toc = data.get("toc") or []
    if toc:
        toc_str = "; ".join(f"{t['title']} (p.{t['page']})" for t in toc[:15])
        lines.append(f"TOC: {toc_str}")

    rev_sum = data.get("revision_summary") or {}
    rev_parts: list[str] = []
    if rev_sum.get("sheet_ids"):
        rev_parts.append("Sheets=" + ", ".join(rev_sum["sheet_ids"]))
    if rev_sum.get("revisions"):
        rev_parts.append("Revs=" + ", ".join(rev_sum["revisions"]))
    if rev_sum.get("addenda_asi"):
        rev_parts.append("Addenda/ASI=" + ", ".join(rev_sum["addenda_asi"]))
    if rev_sum.get("pages_mentioning_superseded"):
        rev_parts.append(
            f"SUPERSEDED_CUES_ON_PAGES={rev_sum['pages_mentioning_superseded']}"
        )
    if rev_parts:
        lines.append("Revision Index: " + " | ".join(rev_parts))

    vis_sum = data.get("visual_inspection_summary") or {}
    flagged = vis_sum.get("flagged_pages") or []
    lines.append(
        f"Visual Triage: {len(flagged)}/{data['page_count']} pages flagged `needs_visual_inspection=true` -> {flagged}"
    )
    if vis_sum.get("rendered_pngs"):
        lines.append("Rendered PNGs (150 DPI): " + ", ".join(vis_sum["rendered_pngs"]))

    for p in data.get("pages", []):
        pno = p["page"]
        m = p["metrics"]
        vis_tag = (
            f" [VISUAL_INSPECT: {','.join(p['visual_reasons'])}]"
            if p["needs_visual_inspection"]
            else ""
        )
        tb = p["title_block"]
        sheet_tag = f" [Sheet: {','.join(tb['sheet_ids'])}]" if tb["sheet_ids"] else ""
        sup_tag = " [SUPERSEDED_STAMP]" if tb.get("sheet_marked_superseded") else ""
        lines.append(
            f"\n## Page {pno}/{data['page_count']} ({m['size_pt'][0]:.0f}x{m['size_pt'][1]:.0f}pt){sheet_tag}{sup_tag}{vis_tag}"
        )

        if p.get("rendered_png"):
            r = p["rendered_png"]
            lines.append(
                f"Rendered: `{r['path']}` ({r['size_px'][0]}x{r['size_px'][1]} px @ {r['dpi']} DPI)"
            )

        tb_bits: list[str] = []
        if tb["revisions"]:
            tb_bits.append("Revs: " + ", ".join(tb["revisions"]))
        if tb["addenda_asi"]:
            tb_bits.append("Addenda/ASI: " + ", ".join(tb["addenda_asi"]))
        if tb["dates"]:
            tb_bits.append("Dates: " + ", ".join(tb["dates"]))
        if tb["status_flags"]:
            tb_bits.append("Status: " + ", ".join(tb["status_flags"]))
        if tb_bits:
            lines.append("Title/Rev Cues: " + " | ".join(tb_bits))

        for t_idx, tab in enumerate(p.get("tables", []), start=1):
            lines.append(
                f"\n### Table {pno}.{t_idx} ({tab['rows']}x{tab['cols']}, via {tab['source']})"
            )
            lines.append(tab["markdown"])

        if p.get("spatial_callouts"):
            lines.append("\n### Drawing Callouts `[x%, y%]`")
            for c in p["spatial_callouts"]:
                lines.append(f"- [{c['pos_pct'][0]:.0f}%, {c['pos_pct'][1]:.0f}%] {c['text']}")
        elif p.get("text_blocks"):
            lines.append("")
            lines.extend(p["text_blocks"])
        elif not p.get("tables"):
            lines.append("_(No selectable text; inspect rendered PNG or run OCR.)_")

    return "\n".join(lines).strip() + "\n"


def parse_page_spec(spec: str, total_pages: int) -> list[int]:
    """Parse 1-indexed page spec like '1-3,12,45-48' into sorted unique page numbers."""
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            lo, hi = max(1, int(a)), min(total_pages, int(b))
            out.update(range(lo, hi + 1))
        else:
            p = int(part)
            if 1 <= p <= total_pages:
                out.add(p)
    return sorted(out)


def index_pdf(path: str | Path, *, sample_pages: int = 3) -> dict[str, Any]:
    """Fast TOC-first index for large reference PDFs (>15 pages, e.g. UFC standards).

    Avoids dumping 100k+ tokens into context; returns metadata, bookmarks/TOC
    (or inferred heading lines if no embedded TOC), and cover/first-pages rev cues.
    """
    pdf_path = Path(path)
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    doc = fitz.open(pdf_path)
    try:
        raw_meta = doc.metadata or {}
        clean_meta = {
            k: v.strip()
            for k, v in raw_meta.items()
            if isinstance(v, str) and v.strip()
        }
        toc = [
            {"level": int(item[0]), "title": str(item[1]).strip(), "page": int(item[2])}
            for item in (doc.get_toc(simple=True) or [])
        ]
        front_snippets: list[dict[str, Any]] = []
        for idx in range(min(sample_pages, len(doc))):
            txt = doc[idx].get_text("text") or ""
            lines = [ln.strip() for ln in txt.splitlines() if ln.strip()][:12]
            front_snippets.append({"page": idx + 1, "head_lines": lines})
        return {
            "file": pdf_path.name,
            "mode": "toc_index",
            "page_count": len(doc),
            "size_bytes": pdf_path.stat().st_size,
            "metadata": clean_meta,
            "toc_count": len(toc),
            "toc": toc[:120],
            "front_pages": front_snippets,
            "hint": "Large PDF indexed in TOC-only mode. Use pdf_dump.py --search <query> or --pages <range> to read specific clauses.",
        }
    finally:
        doc.close()


def search_pdf(
    path: str | Path,
    query: str,
    *,
    max_hits: int = 15,
    context_chars: int = 240,
) -> dict[str, Any]:
    """Case-insensitive regex/keyword search across all pages of a PDF."""
    pdf_path = Path(path)
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    try:
        rx = re.compile(query, re.I)
    except re.error:
        rx = re.compile(re.escape(query), re.I)

    doc = fitz.open(pdf_path)
    hits: list[dict[str, Any]] = []
    matched_pages: list[int] = []
    try:
        for idx in range(len(doc)):
            text = re.sub(r"\s+", " ", doc[idx].get_text("text") or "")
            m = rx.search(text)
            if not m:
                continue
            pno = idx + 1
            matched_pages.append(pno)
            if len(hits) < max_hits:
                start = max(0, m.start() - context_chars // 2)
                end = min(len(text), m.end() + context_chars // 2)
                hits.append({"page": pno, "match": m.group(0), "snippet": text[start:end].strip()})
        return {
            "file": pdf_path.name,
            "query": query,
            "page_count": len(doc),
            "total_matching_pages": len(matched_pages),
            "matching_pages": matched_pages[:50],
            "hits": hits,
        }
    finally:
        doc.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Extract compact text, Markdown tables, revision cues, TOC index, search hits, and selective 150 DPI visual renders from engineering PDFs."
    )
    parser.add_argument("pdf", type=Path, help="Path to input PDF file")
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON instead of compact Markdown",
    )
    parser.add_argument(
        "--toc-only",
        action="store_true",
        help="Fast TOC + front-pages index (recommended for large standards/codebooks)",
    )
    parser.add_argument(
        "--search",
        type=str,
        default=None,
        help="Case-insensitive regex/keyword search returning matched page numbers and snippets",
    )
    parser.add_argument(
        "--pages",
        type=str,
        default=None,
        help="1-indexed page ranges to extract (e.g. '1-3,12,45-48')",
    )
    parser.add_argument(
        "--render-dir",
        type=Path,
        default=None,
        help="Directory to render ONLY pages flagged needs_visual_inspection=true at bounded 150 DPI PNG",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=150,
        help="Target DPI for flagged visual pages (default: 150, max-dim capped at 3000 px)",
    )
    parser.add_argument(
        "--no-pdfplumber-fallback",
        action="store_true",
        help="Disable lazy pdfplumber table fallback",
    )
    args = parser.parse_args(argv)

    if args.search:
        res = search_pdf(args.pdf, args.search)
        sys.stdout.write(json.dumps(res, indent=2, ensure_ascii=False) + "\n")
        return 0

    if args.toc_only:
        res = index_pdf(args.pdf)
        sys.stdout.write(json.dumps(res, indent=2, ensure_ascii=False) + "\n")
        return 0

    page_list = None
    if args.pages:
        doc = fitz.open(args.pdf)
        try:
            page_list = parse_page_spec(args.pages, len(doc))
        finally:
            doc.close()

    data = dump_pdf(
        args.pdf,
        render_dir=args.render_dir,
        dpi=args.dpi,
        use_pdfplumber_fallback=not args.no_pdfplumber_fallback,
        pages=page_list,
    )
    if args.json:
        sys.stdout.write(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    else:
        sys.stdout.write(format_compact(data))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
