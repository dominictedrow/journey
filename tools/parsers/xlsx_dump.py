#!/usr/bin/env python3
"""Compact engineering spreadsheet (.xlsx / .xlsm) parser for the PLE Harness.

Opens workbooks twice with ``openpyxl``:
  1. ``data_only=False`` — live Excel formulas (including shared-formula
     expansions and ``ArrayFormula`` ranges), defined names, merged cells,
     hidden sheets/rows/columns, comments, and number formats.
  2. ``data_only=True``  — cached evaluated values last saved by Excel/Calc.

Deduplicates row- and column-dragged formulas into canonical R1C1 relative
patterns (e.g. ``=R[0]C[-2]*R[0]C[-1]``) with one concrete A1 example per run,
flags common engineering spreadsheet traps, and emits compact pipe-delimited
Markdown tables stripped of trailing blank rows/columns.

CLI usage:
    python xlsx_dump.py <workbook.xlsx> [--json] [--max-rows 500]
"""

from __future__ import annotations

import argparse
from collections import Counter
import datetime as dt
import json
from pathlib import Path
import re
import sys
from typing import Any

import openpyxl
from openpyxl.utils import column_index_from_string, get_column_letter
from openpyxl.worksheet.formula import ArrayFormula, DataTableFormula


EXCEL_ERRORS = frozenset(
    {
        "#REF!",
        "#DIV/0!",
        "#VALUE!",
        "#NAME?",
        "#N/A",
        "#NUM!",
        "#NULL!",
        "#SPILL!",
        "#CALC!",
        "#GETTING_DATA",
    }
)

BUILTIN_DEFINED_NAMES = frozenset(
    {
        "_xlnm.Print_Area",
        "_xlnm.Print_Titles",
        "_xlnm._FilterDatabase",
    }
)

# Matches either a double-quoted Excel string literal OR an optional-sheet A1 cell ref.
# Group 1: string literal (keep verbatim)
# Group 2: optional sheet prefix including trailing '!' (e.g. "'Rev A'!" or "BOM!")
# Group 3: '$' before column (or '')
# Group 4: column letters (1..3 ASCII letters)
# Group 5: '$' before row (or '')
# Group 6: row digits
_FORMULA_TOKEN_RE = re.compile(
    r'("(?:[^"]|"")*")'
    r"|"
    r"((?:'(?:[^']|'')+'|[A-Za-z0-9_.\[\]]+)!)?"
    r"(?<![A-Za-z0-9_.$])(\$?)([A-Za-z]{1,3})(\$?)(\d+)(?![A-Za-z0-9_(])"
)

_SUM_CALL_RE = re.compile(r"\bSUM\s*\(", re.IGNORECASE)


def _extract_formula_str(val: Any, data_type: str) -> tuple[str | None, str | None]:
    """Return ``(formula_str, array_ref)`` if cell holds a formula, else ``(None, None)``."""
    if isinstance(val, ArrayFormula):
        txt = val.text or ""
        if txt and not txt.startswith("="):
            txt = "=" + txt
        return (txt or "="), getattr(val, "ref", None)
    if isinstance(val, DataTableFormula):
        return f"=<DataTable ref={getattr(val, 'ref', '')}>", getattr(val, "ref", None)
    if data_type == "f" and isinstance(val, str):
        return (val if val.startswith("=") else "=" + val), None
    return None, None


def normalize_formula_r1c1(
    formula: str,
    row: int,
    col: int,
    known_names: set[str] | None = None,
) -> str:
    """Convert an A1-notation Excel formula at ``(row, col)`` into canonical R1C1 pattern.

    Relative references become ``R[dr]C[dc]`` (e.g. ``R[0]C[-2]*R[0]C[-1]``);
    absolute ``$``-anchored coordinates stay fixed as ``R{r}`` or ``C{c}``.
    String literals, function names, sheet prefixes, and workbook defined names
    are preserved intact.
    """
    names_upper = {n.upper() for n in (known_names or set())}
    prefix = "=" if formula.startswith("=") else ""
    body = formula[1:] if prefix else formula

    def _repl(match: re.Match[str]) -> str:
        str_lit = match.group(1)
        if str_lit is not None:
            return str_lit

        sheet_prefix = match.group(2) or ""
        col_abs = match.group(3)
        col_letters = match.group(4)
        row_abs = match.group(5)
        row_digits = match.group(6)

        raw_token = f"{col_abs}{col_letters}{row_abs}{row_digits}"
        if not sheet_prefix and not col_abs and not row_abs:
            if raw_token.upper() in names_upper:
                return raw_token

        try:
            c_idx = column_index_from_string(col_letters)
            r_idx = int(row_digits)
        except ValueError:
            return match.group(0)

        if not (1 <= c_idx <= 16384 and 1 <= r_idx <= 1048576):
            return match.group(0)

        r_part = f"R{r_idx}" if row_abs == "$" else f"R[{r_idx - row}]"
        c_part = f"C{c_idx}" if col_abs == "$" else f"C[{c_idx - col}]"
        return f"{sheet_prefix}{r_part}{c_part}"

    return prefix + _FORMULA_TOKEN_RE.sub(_repl, body)


def _compress_int_ranges(nums: list[int]) -> list[str]:
    """Compress sorted unique integers into ``['5:12', '18', '21:24']``."""
    if not nums:
        return []
    ordered = sorted(set(nums))
    out: list[str] = []
    start = prev = ordered[0]
    for n in ordered[1:]:
        if n == prev + 1:
            prev = n
        else:
            out.append(f"{start}:{prev}" if start != prev else f"{start}")
            start = prev = n
    out.append(f"{start}:{prev}" if start != prev else f"{start}")
    return out


def _deduplicate_sheet_formulas(formula_cells: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group contiguous column-dragged and row-dragged formulas sharing an R1C1 pattern."""
    if not formula_cells:
        return []

    # 1. Group contiguous vertical runs down each column.
    by_col: dict[int, list[dict[str, Any]]] = {}
    for fc in formula_cells:
        by_col.setdefault(fc["col"], []).append(fc)

    vertical_groups: list[list[dict[str, Any]]] = []
    singletons: list[dict[str, Any]] = []

    for col_idx in sorted(by_col):
        col_items = sorted(by_col[col_idx], key=lambda x: x["row"])
        run: list[dict[str, Any]] = [col_items[0]]
        for item in col_items[1:]:
            prev = run[-1]
            if item["row"] == prev["row"] + 1 and item["r1c1"] == prev["r1c1"]:
                run.append(item)
            else:
                if len(run) > 1:
                    vertical_groups.append(run)
                else:
                    singletons.append(run[0])
                run = [item]
        if len(run) > 1:
            vertical_groups.append(run)
        else:
            singletons.append(run[0])

    # 2. Group remaining singletons horizontally across contiguous columns on the same row.
    by_row: dict[int, list[dict[str, Any]]] = {}
    for fc in singletons:
        by_row.setdefault(fc["row"], []).append(fc)

    horizontal_groups: list[list[dict[str, Any]]] = []
    for row_idx in sorted(by_row):
        row_items = sorted(by_row[row_idx], key=lambda x: x["col"])
        run = [row_items[0]]
        for item in row_items[1:]:
            prev = run[-1]
            if item["col"] == prev["col"] + 1 and item["r1c1"] == prev["r1c1"]:
                run.append(item)
            else:
                horizontal_groups.append(run)
                run = [item]
        horizontal_groups.append(run)

    all_runs = vertical_groups + horizontal_groups
    all_runs.sort(key=lambda g: (g[0]["row"], g[0]["col"]))

    patterns: list[dict[str, Any]] = []
    for run in all_runs:
        first, last = run[0], run[-1]
        coord_range = first["coord"] if len(run) == 1 else f"{first['coord']}:{last['coord']}"
        uncached_cnt = sum(1 for x in run if x["is_uncached"])
        err_coords = [x["coord"] for x in run if x["is_error"]]
        entry: dict[str, Any] = {
            "range": coord_range,
            "count": len(run),
            "r1c1_pattern": first["r1c1"],
            "example_cell": first["coord"],
            "example_formula": first["formula"],
        }
        if first.get("array_ref"):
            entry["array_ref"] = first["array_ref"]
        if uncached_cnt:
            entry["uncached_count"] = uncached_cnt
        if err_coords:
            entry["error_cells"] = err_coords
        patterns.append(entry)
    return patterns


def _format_scalar(val: Any) -> str:
    """Render a cell value concisely without float representation noise."""
    if val is None:
        return ""
    if isinstance(val, bool):
        return "TRUE" if val else "FALSE"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        if val.is_integer() and abs(val) < 1e15:
            return str(int(val))
        # Clean IEEE-754 representation artifacts while retaining engineering precision
        cleaned = round(val, 8)
        if cleaned == 0:
            return "0"
        return f"{cleaned:.8g}"
    if isinstance(val, dt.datetime):
        if val.hour == 0 and val.minute == 0 and val.second == 0 and val.microsecond == 0:
            return val.date().isoformat()
        return val.isoformat(sep=" ", timespec="seconds")
    if isinstance(val, dt.date):
        return val.isoformat()
    if isinstance(val, dt.time):
        return val.isoformat(timespec="seconds")
    text = str(val).replace("\r\n", " ").replace("\n", " ").replace("\r", " ").strip()
    return text.replace("|", "\\|")


def _classify_number_format(fmt: str | None) -> str | None:
    """Return notable engineering/percent format tag if non-trivial, else None."""
    if not fmt or fmt in ("General", "@", "0", "0.00", "#,##0", "#,##0.00"):
        return None
    if "%" in fmt:
        return f"{fmt} (percent: stored as fraction, 0.03 = 3%)"
    if "$" in fmt or "USD" in fmt:
        return f"{fmt} (currency)"
    # Detect custom quoted unit strings like 0.0" kVA" or 0.00" ft"
    quoted = re.findall(r'"([^"]+)"', fmt)
    unit_strs = [q.strip() for q in quoted if q.strip() and any(ch.isalpha() for ch in q)]
    if unit_strs:
        return f"{fmt} (display unit: {'/'.join(unit_strs)})"
    return None


def _collect_defined_names(wb_f: openpyxl.Workbook) -> tuple[list[dict[str, Any]], set[str]]:
    """Extract workbook-global and worksheet-local defined names."""
    records: list[dict[str, Any]] = []
    known_names: set[str] = set()

    def _visit(dn_dict: Any, scope: str) -> None:
        for _, dn in dn_dict.items():
            name = getattr(dn, "name", "")
            attr_text = getattr(dn, "attr_text", "") or ""
            is_builtin = name in BUILTIN_DEFINED_NAMES or name.startswith("_xlnm.")
            if not is_builtin and name:
                known_names.add(name)
            has_err = any(err in attr_text for err in EXCEL_ERRORS)
            records.append(
                {
                    "name": name,
                    "attr_text": attr_text,
                    "scope": scope,
                    "hidden": bool(getattr(dn, "hidden", False)),
                    "builtin": is_builtin,
                    "has_error": has_err,
                }
            )

    _visit(wb_f.defined_names, "workbook")
    for ws in wb_f.worksheets:
        if getattr(ws, "defined_names", None):
            _visit(ws.defined_names, f"sheet:{ws.title}")

    return records, known_names


def dump_xlsx(path: str | Path, *, max_rows_per_sheet: int = 500) -> dict[str, Any]:
    """Parse an Excel workbook with dual ``openpyxl`` passes into a structured dict.

    Opens ``path`` with both ``data_only=False`` (live formulas + structure) and
    ``data_only=True`` (cached evaluated results), deduplicates repeated formulas
    into R1C1 patterns, and flags engineering spreadsheet traps.
    """
    fpath = Path(path)
    if not fpath.exists():
        raise FileNotFoundError(f"Workbook not found: {fpath}")

    wb_f = openpyxl.load_workbook(fpath, data_only=False, read_only=False)
    wb_v = openpyxl.load_workbook(fpath, data_only=True, read_only=False)

    try:
        defined_names, known_name_set = _collect_defined_names(wb_f)
        user_defined_names = [d for d in defined_names if not d["builtin"]]

        sheets_out: list[dict[str, Any]] = []
        all_hidden_sheets: list[dict[str, Any]] = []
        all_formula_errors: list[dict[str, Any]] = []
        all_uncached_summary: list[dict[str, Any]] = []
        all_comments: list[dict[str, Any]] = []
        hidden_row_warnings: list[dict[str, Any]] = []

        total_formula_cells = 0
        total_formula_patterns = 0
        total_uncached_cells = 0

        for ws_f in wb_f.worksheets:
            title = ws_f.title
            ws_v = wb_v[title]
            sheet_state = ws_f.sheet_state  # 'visible', 'hidden', or 'veryHidden'
            is_hidden_sheet = sheet_state != "visible"

            # Sparse cell scan: avoids iterating 1,048,576 empty formatted rows.
            sparse_f: dict[tuple[int, int], Any] = getattr(ws_f, "_cells", None)
            sparse_v: dict[tuple[int, int], Any] = getattr(ws_v, "_cells", None)

            if sparse_f is None:
                sparse_f = {
                    (cell.row, cell.column): cell
                    for row in ws_f.iter_rows()
                    for cell in row
                }
            if sparse_v is None:
                sparse_v = {
                    (cell.row, cell.column): cell
                    for row in ws_v.iter_rows()
                    for cell in row
                }

            all_coords = set(sparse_f.keys()) | set(sparse_v.keys())
            populated_rows: list[int] = []
            populated_cols: list[int] = []
            non_empty_by_row: Counter[int] = Counter()
            non_empty_by_col: Counter[int] = Counter()

            formula_cells: list[dict[str, Any]] = []
            sheet_errors: list[dict[str, Any]] = []
            uncached_rows_cols: list[str] = []
            sheet_comments: list[dict[str, Any]] = []
            col_format_counts: dict[int, Counter[str]] = {}
            has_sum_formula = False

            cell_display: dict[tuple[int, int], str] = {}

            for r_idx, c_idx in sorted(all_coords):
                cf = sparse_f.get((r_idx, c_idx))
                cv = sparse_v.get((r_idx, c_idx))

                f_val = cf.value if cf is not None else None
                f_dtype = cf.data_type if cf is not None else "n"
                v_val = cv.value if cv is not None else None
                v_dtype = cv.data_type if cv is not None else "n"

                comment_obj = getattr(cf, "comment", None) if cf is not None else None
                if comment_obj is not None and comment_obj.text:
                    coord_str = f"{get_column_letter(c_idx)}{r_idx}"
                    c_entry = {
                        "sheet": title,
                        "cell": coord_str,
                        "author": getattr(comment_obj, "author", None),
                        "text": comment_obj.text.strip().replace("\n", " "),
                    }
                    sheet_comments.append(c_entry)
                    all_comments.append(c_entry)

                formula_str, array_ref = _extract_formula_str(f_val, f_dtype)

                # Determine whether this cell actually carries content.
                is_empty = (
                    formula_str is None
                    and f_val is None
                    and v_val is None
                    and comment_obj is None
                )
                if is_empty:
                    continue
                if formula_str is None and isinstance(f_val, str) and f_val == "" and v_val in (None, ""):
                    if comment_obj is None:
                        continue

                populated_rows.append(r_idx)
                populated_cols.append(c_idx)
                non_empty_by_row[r_idx] += 1
                non_empty_by_col[c_idx] += 1

                if cf is not None:
                    fmt_tag = _classify_number_format(getattr(cf, "number_format", None))
                    if fmt_tag:
                        col_format_counts.setdefault(c_idx, Counter())[fmt_tag] += 1

                coord = f"{get_column_letter(c_idx)}{r_idx}"

                if formula_str is not None:
                    if _SUM_CALL_RE.search(formula_str):
                        has_sum_formula = True
                    r1c1 = normalize_formula_r1c1(formula_str, r_idx, c_idx, known_name_set)
                    is_uncached = v_val is None
                    is_err = (v_dtype == "e") or (
                        isinstance(v_val, str) and v_val.strip().upper() in EXCEL_ERRORS
                    )
                    if is_err:
                        err_tok = str(v_val).strip()
                        err_rec = {
                            "sheet": title,
                            "cell": coord,
                            "error": err_tok,
                            "formula": formula_str,
                        }
                        sheet_errors.append(err_rec)
                        all_formula_errors.append(err_rec)
                        cell_display[(r_idx, c_idx)] = err_tok
                    elif is_uncached:
                        uncached_rows_cols.append(coord)
                        cell_display[(r_idx, c_idx)] = "<UNCACHED>"
                    else:
                        cell_display[(r_idx, c_idx)] = _format_scalar(v_val)

                    formula_cells.append(
                        {
                            "row": r_idx,
                            "col": c_idx,
                            "coord": coord,
                            "formula": formula_str,
                            "r1c1": r1c1,
                            "cached_value": v_val,
                            "is_uncached": is_uncached,
                            "is_error": is_err,
                            "array_ref": array_ref,
                        }
                    )
                else:
                    eff_val = v_val if v_val is not None else f_val
                    is_err = (
                        f_dtype == "e"
                        or v_dtype == "e"
                        or (isinstance(eff_val, str) and eff_val.strip().upper() in EXCEL_ERRORS)
                    )
                    if is_err:
                        err_tok = str(eff_val).strip()
                        err_rec = {
                            "sheet": title,
                            "cell": coord,
                            "error": err_tok,
                            "formula": None,
                        }
                        sheet_errors.append(err_rec)
                        all_formula_errors.append(err_rec)
                        cell_display[(r_idx, c_idx)] = err_tok
                    else:
                        cell_display[(r_idx, c_idx)] = _format_scalar(eff_val)

            min_row = min(populated_rows) if populated_rows else 0
            max_row = max(populated_rows) if populated_rows else 0
            min_col = min(populated_cols) if populated_cols else 0
            max_col = max(populated_cols) if populated_cols else 0
            non_empty_total = len(cell_display)

            # Hidden rows & columns inspection.
            raw_hidden_rows = sorted(
                r for r, dim in ws_f.row_dimensions.items() if getattr(dim, "hidden", False)
            )
            non_empty_hidden_rows = [r for r in raw_hidden_rows if non_empty_by_row[r] > 0]

            hidden_cols_letters: list[str] = []
            non_empty_hidden_cols: list[str] = []
            for col_key, dim in ws_f.column_dimensions.items():
                if getattr(dim, "hidden", False):
                    c_min = getattr(dim, "min", None)
                    c_max = getattr(dim, "max", None)
                    if c_min is not None and c_max is not None and c_max - c_min <= 64:
                        letters = [get_column_letter(ci) for ci in range(c_min, c_max + 1)]
                    else:
                        letters = [str(col_key)]
                    for ltr in letters:
                        if ltr not in hidden_cols_letters:
                            hidden_cols_letters.append(ltr)
                        try:
                            ci = column_index_from_string(ltr)
                            if non_empty_by_col[ci] > 0 and ltr not in non_empty_hidden_cols:
                                non_empty_hidden_cols.append(ltr)
                        except ValueError:
                            pass

            sum_over_hidden_risk = bool(non_empty_hidden_rows and has_sum_formula)
            if non_empty_hidden_rows:
                hidden_row_warnings.append(
                    {
                        "sheet": title,
                        "hidden_rows_with_data": _compress_int_ranges(non_empty_hidden_rows),
                        "sum_formula_present": has_sum_formula,
                        "warning": (
                            "Excel SUM() includes hidden rows (unlike SUBTOTAL(109,...)); "
                            "verify whether hidden rows are superseded or double-counted."
                            if sum_over_hidden_risk
                            else "Non-empty hidden rows present; inspect before ignoring or aggregating."
                        ),
                    }
                )

            # Merged cell ranges (especially multi-column/multi-row header banners).
            merged_list: list[dict[str, Any]] = []
            for m_rng in sorted(
                ws_f.merged_cells.ranges, key=lambda rng: (rng.min_row, rng.min_col)
            ):
                tl_val = cell_display.get((m_rng.min_row, m_rng.min_col), "")
                rows_span = m_rng.max_row - m_rng.min_row + 1
                cols_span = m_rng.max_col - m_rng.min_col + 1
                is_hdr = m_rng.min_row <= min(min_row + 5, 10) and (cols_span > 1 or rows_span > 1)
                merged_list.append(
                    {
                        "range": str(m_rng),
                        "label": tl_val,
                        "rows_spanned": rows_span,
                        "cols_spanned": cols_span,
                        "is_header": is_hdr,
                    }
                )

            # Deduplicate formulas into canonical R1C1 patterns.
            dedup_patterns = _deduplicate_sheet_formulas(formula_cells)
            uncached_count = sum(1 for fc in formula_cells if fc["is_uncached"])

            total_formula_cells += len(formula_cells)
            total_formula_patterns += len(dedup_patterns)
            total_uncached_cells += uncached_count

            if uncached_count:
                uncached_ranges = [
                    p["range"] for p in dedup_patterns if p.get("uncached_count", 0) > 0
                ]
                all_uncached_summary.append(
                    {
                        "sheet": title,
                        "uncached_cells": uncached_count,
                        "ranges": uncached_ranges,
                    }
                )

            if is_hidden_sheet:
                all_hidden_sheets.append(
                    {
                        "sheet": title,
                        "sheet_state": sheet_state,
                        "active_rows": max_row,
                        "active_cols": max_col,
                        "non_empty_cells": non_empty_total,
                    }
                )

            # Column format notes (only notable % / currency / custom unit formats).
            col_formats_summary: dict[str, str] = {}
            for ci in sorted(col_format_counts):
                top_fmt, _ = col_format_counts[ci].most_common(1)[0]
                col_formats_summary[get_column_letter(ci)] = top_fmt

            # Build compact non-empty row records up to max_rows_per_sheet.
            hidden_row_set = set(raw_hidden_rows)
            rows_out: list[dict[str, Any]] = []
            truncated_rows = 0
            if non_empty_total > 0:
                col_span = list(range(min_col, max_col + 1))
                col_headers = [get_column_letter(ci) for ci in col_span]
                emitted = 0
                for r_idx in range(min_row, max_row + 1):
                    if non_empty_by_row[r_idx] == 0:
                        continue
                    if emitted >= max_rows_per_sheet:
                        truncated_rows += 1
                        continue
                    vals = [cell_display.get((r_idx, ci), "") for ci in col_span]
                    # Trim trailing empty cells on this row? Keep aligned to sheet's active col_span
                    # for clean tabular alignment while already having trimmed sheet-wide trailing empty cols.
                    row_rec: dict[str, Any] = {
                        "row": r_idx,
                        "cells": vals,
                    }
                    if r_idx in hidden_row_set:
                        row_rec["hidden"] = True
                    rows_out.append(row_rec)
                    emitted += 1
            else:
                col_headers = []

            sheets_out.append(
                {
                    "title": title,
                    "sheet_state": sheet_state,
                    "is_hidden": is_hidden_sheet,
                    "bounds": {
                        "min_row": min_row,
                        "max_row": max_row,
                        "min_col": get_column_letter(min_col) if min_col else None,
                        "max_col": get_column_letter(max_col) if max_col else None,
                        "non_empty_cells": non_empty_total,
                    },
                    "columns": col_headers,
                    "column_formats": col_formats_summary,
                    "traps": {
                        "hidden_rows": _compress_int_ranges(raw_hidden_rows),
                        "non_empty_hidden_rows": _compress_int_ranges(non_empty_hidden_rows),
                        "sum_over_hidden_rows_risk": sum_over_hidden_risk,
                        "hidden_columns": hidden_cols_letters,
                        "non_empty_hidden_columns": non_empty_hidden_cols,
                        "merged_ranges": merged_list,
                        "formula_errors": sheet_errors,
                        "uncached_formula_cells": uncached_count,
                    },
                    "formula_stats": {
                        "total_formula_cells": len(formula_cells),
                        "unique_r1c1_runs": len(dedup_patterns),
                        "dedup_ratio": (
                            round(len(formula_cells) / len(dedup_patterns), 2)
                            if dedup_patterns
                            else 1.0
                        ),
                    },
                    "formula_patterns": dedup_patterns,
                    "comments": sheet_comments,
                    "rows": rows_out,
                    "truncated_non_empty_rows": truncated_rows,
                }
            )

        defined_name_errors = [d for d in defined_names if d["has_error"]]

        return {
            "file": fpath.name,
            "path": str(fpath),
            "size_bytes": fpath.stat().st_size,
            "sheet_count": len(sheets_out),
            "visible_sheets": [s["title"] for s in sheets_out if not s["is_hidden"]],
            "traps": {
                "has_traps": bool(
                    all_hidden_sheets
                    or hidden_row_warnings
                    or any(s["traps"]["hidden_columns"] for s in sheets_out)
                    or all_formula_errors
                    or defined_name_errors
                    or total_uncached_cells
                    or user_defined_names
                ),
                "hidden_sheets": all_hidden_sheets,
                "hidden_row_warnings": hidden_row_warnings,
                "defined_names": user_defined_names,
                "defined_name_errors": defined_name_errors,
                "formula_errors": all_formula_errors,
                "uncached_formulas": all_uncached_summary,
                "total_uncached_formula_cells": total_uncached_cells,
                "comments_count": len(all_comments),
            },
            "formula_summary": {
                "total_formula_cells": total_formula_cells,
                "deduplicated_runs": total_formula_patterns,
                "compression_factor": (
                    round(total_formula_cells / total_formula_patterns, 2)
                    if total_formula_patterns
                    else 1.0
                ),
            },
            "sheets": sheets_out,
        }
    finally:
        wb_f.close()
        wb_v.close()


def format_compact(data: dict[str, Any]) -> str:
    """Render ``dump_xlsx()`` output into a token-lean Markdown + pipe-table summary."""
    lines: list[str] = []
    fsum = data.get("formula_summary", {})
    lines.append(
        f"# Workbook: `{data['file']}` ({data['size_bytes']:,} B, {data['sheet_count']} sheets)"
    )
    lines.append(
        f"- Formula compression: {fsum.get('total_formula_cells', 0)} formula cells -> "
        f"{fsum.get('deduplicated_runs', 0)} R1C1 runs ({fsum.get('compression_factor', 1.0)}x)"
    )

    # Top-level Engineering Traps Alert Block
    traps = data.get("traps", {})
    trap_bullets: list[str] = []
    for hs in traps.get("hidden_sheets", []):
        trap_bullets.append(
            f"HIDDEN SHEET `{hs['sheet']}` (state=`{hs['sheet_state']}`, "
            f"{hs['non_empty_cells']} non-empty cells) — check if superseded rev or lookup table!"
        )
    for hrw in traps.get("hidden_row_warnings", []):
        trap_bullets.append(
            f"HIDDEN ROWS WITH DATA in `{hrw['sheet']}` rows {hrw['hidden_rows_with_data']}: "
            f"{hrw['warning']}"
        )
    for s in data.get("sheets", []):
        hcols = s["traps"].get("hidden_columns", [])
        if hcols:
            neh = s["traps"].get("non_empty_hidden_columns", [])
            trap_bullets.append(
                f"HIDDEN COLUMNS in `{s['title']}`: {hcols} (non-empty: {neh or 'none'})"
            )
    for fe in traps.get("formula_errors", []):
        trap_bullets.append(
            f"CELL ERROR `{fe['sheet']}!{fe['cell']}` = `{fe['error']}` "
            f"(formula: `{fe['formula'] or 'literal'}`)"
        )
    for uf in traps.get("uncached_formulas", []):
        trap_bullets.append(
            f"UNCACHED FORMULAS in `{uf['sheet']}`: {uf['uncached_cells']} cells "
            f"({', '.join(uf['ranges'][:6])}) returned `None` under `data_only=True` — "
            f"evaluate formulas in Python!"
        )
    for dn in traps.get("defined_names", []):
        flag = " [HIDDEN]" if dn.get("hidden") else ""
        err = " [ERROR!]" if dn.get("has_error") else ""
        trap_bullets.append(
            f"DEFINED NAME `{dn['name']}` ({dn['scope']}){flag}{err} -> `{dn['attr_text']}`"
        )

    if trap_bullets:
        lines.append("\n## Engineering Workbook Traps Detected")
        for b in trap_bullets:
            lines.append(f"- [TRAP] {b}")

    # Per-sheet sections
    for s in data.get("sheets", []):
        state_badge = (
            f" [TRAP: {s['sheet_state'].upper()} SHEET]" if s["is_hidden"] else ""
        )
        b = s["bounds"]
        if b["non_empty_cells"] == 0:
            lines.append(f"\n## Sheet: `{s['title']}`{state_badge} (empty)")
            continue

        lines.append(
            f"\n## Sheet: `{s['title']}`{state_badge} "
            f"({b['min_col']}{b['min_row']}:{b['max_col']}{b['max_row']}, "
            f"{b['non_empty_cells']} cells)"
        )

        # Merged ranges summary
        merges = s["traps"].get("merged_ranges", [])
        if merges:
            m_strs = [
                f"`{m['range']}`=\"{m['label']}\"" if m["label"] else f"`{m['range']}`"
                for m in merges[:16]
            ]
            extra = f" (+{len(merges) - 16} more)" if len(merges) > 16 else ""
            lines.append(f"- Merged ranges: {', '.join(m_strs)}{extra}")

        # Notable column formats (% / currency / custom units)
        cformats = s.get("column_formats", {})
        if cformats:
            cf_strs = [f"`{col}`: {desc}" for col, desc in cformats.items()]
            lines.append(f"- Column formats: {'; '.join(cf_strs)}")

        # Comments / notes
        if s.get("comments"):
            for cm in s["comments"]:
                lines.append(f"- Comment `{cm['cell']}`: {cm['text']}")

        # Deduplicated Formula Legend
        fpatterns = s.get("formula_patterns", [])
        if fpatterns:
            lines.append(
                f"- Formulas ({s['formula_stats']['total_formula_cells']} cells -> "
                f"{len(fpatterns)} patterns):"
            )
            for fp in fpatterns:
                tags: list[str] = []
                if fp.get("uncached_count"):
                    tags.append(f"uncached={fp['uncached_count']}")
                if fp.get("error_cells"):
                    tags.append(f"errors={','.join(fp['error_cells'])}")
                tag_str = f" [{'; '.join(tags)}]" if tags else ""
                if fp["count"] > 1:
                    lines.append(
                        f"  - `{fp['range']}` ({fp['count']}x): `{fp['r1c1_pattern']}` "
                        f"(e.g. `{fp['example_cell']}`=`{fp['example_formula']}`){tag_str}"
                    )
                else:
                    lines.append(f"  - `{fp['range']}`: `{fp['example_formula']}`{tag_str}")

        # Compact pipe table (Row | A | B | ...)
        cols = s["columns"]
        lines.append("")
        lines.append("Row | " + " | ".join(cols))
        lines.append("--- | " + " | ".join("---" for _ in cols))

        prev_r: int | None = None
        for row_rec in s["rows"]:
            r_num = row_rec["row"]
            if prev_r is not None and r_num > prev_r + 1:
                gap = r_num - prev_r - 1
                if gap >= 2:
                    lines.append(f"... | [{gap} blank rows {prev_r + 1}..{r_num - 1} skipped]")
            r_label = f"{r_num}[H]" if row_rec.get("hidden") else str(r_num)
            lines.append(f"{r_label} | " + " | ".join(row_rec["cells"]))
            prev_r = r_num

        if s.get("truncated_non_empty_rows"):
            lines.append(
                f"... | [{s['truncated_non_empty_rows']} additional rows truncated; "
                f"pass --max-rows to expand]"
            )

    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("workbook", type=Path, help="Path to .xlsx or .xlsm workbook")
    ap.add_argument(
        "--json",
        action="store_true",
        help="Emit full structured JSON dictionary instead of compact Markdown",
    )
    ap.add_argument(
        "--max-rows",
        type=int,
        default=500,
        help="Maximum non-empty rows emitted per sheet (default: 500)",
    )
    args = ap.parse_args(argv)

    data = dump_xlsx(args.workbook, max_rows_per_sheet=args.max_rows)
    if args.json:
        sys.stdout.write(json.dumps(data, indent=2, default=str) + "\n")
    else:
        sys.stdout.write(format_compact(data))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
