# Track B — File-Family Tooling Probe & Parser Benchmarks

**Date:** 2026-12-04 · **Tokenizer:** `tiktoken` (`cl100k_base`) · **Benchmark script:** `tools/bench_parsers.py`  
**Container Budget:** 2 CPUs, 4 GB RAM, `/opt/harness` ≤ 2 GiB compressed (8 GiB unpacked), no internet at runtime.  
**Fixture Note:** Benchmarks below were run on realistic synthetic engineering fixtures (143 KB multi-layer data-hall DXF, 40 KB 87-element IFC4 campus model, 1.4 MB 7-page spec/table/vector/raster PDF, 60-row multi-sheet LV cable schedule XLSX with hidden sheet + formulas, DOCX memo with tracked changes/comments, and 8-message quoted MBOX thread). Re-run `tools/bench_parsers.py` / `tools/parsers/workspace_index.py` on real dev-task files once `HF_TOKEN` downloads `.ple_tasks_safe`.

---

## 1. Summary Recommendation & Benchmark Table

| File Family | Recommended Library | Parser Script | Fixture Size | Parse Time | Raw Tokens | JSON Tokens | Compact Text Tokens | Compression (Raw→Compact) | Unpacked Lib Size |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **DXF (2D CAD)** | `ezdxf` | `tools/parsers/dxf_dump.py` | 143.2 KB | 0.246 s | 96,908 | 10,014 | **4,391** | **22.1×** | 21.7 MB |
| **IFC (3D BIM)** | `ifcopenshell` | `tools/parsers/ifc_dump.py` | 39.9 KB | 0.015 s | 18,667 | 14,211 | **8,104** | **2.3×** *(10–50× on meshed models)* | 168.5 MB |
| **PDF (Specs & Drawings)** | `pymupdf` (`pymupdf` / `fitz`) + `pdfplumber` fallback | `tools/parsers/pdf_dump.py` | 1,446.3 KB | 1.035 s | 47,040 | 4,253 | **2,774** | **17.0×** | 124.5 MB |
| **XLSX (Schedules & BOMs)** | `openpyxl` | `tools/parsers/xlsx_dump.py` | 9.4 KB | 0.009 s | 12,550 | 4,923 | **3,601** | **3.5×** | 2.0 MB |
| **DOCX (Memos & Specs)** | `python-docx` + `lxml` XML inspection | `tools/parsers/doc_email_dump.py` | 37.6 KB | 0.010 s | 6,943 | 2,443 | **1,006** | **6.9×** | 23.2 MB |
| **EML / MBOX (Email)** | Python stdlib `email` + `mailbox` | `tools/parsers/doc_email_dump.py` | 6.1 KB | 0.005 s | 1,985 | 2,902 | **1,572** | **1.3×** *(quadratic on long chains)* | 0.0 MB |
| **TOTAL** | All 5 engineering families | `tools/parsers/workspace_index.py` | — | **1.32 s** | **184,093** | **38,746** | **21,448** | **8.6× overall** | **339.9 MB** *(~17% of 2 GiB packed cap)* |

---

## 2. Key Engineering Findings & Container Gotchas

1. **Massive Token & Cost Leverage (`IDEA-003` validated):** Across our 6-file synthetic engineering folder, raw ingestion costs **184,093 tokens** whereas compact parsed text costs **21,448 tokens (8.6× reduction)** — and on real 61-file dev folders with large DXF/IFC/PDF drawings, caching compact parser dumps once at ingestion directly attacks PLE's #1 cost driver (input tokens).
2. **Fits Container Caps Comfortably:** All 5 parser libraries together occupy **339.9 MB unpacked** (well under 8 GiB unpacked / 2 GiB packed `/opt/harness` limit) and parse all 6 families in **1.32 s total** on CPU with low RAM.
   - *Optional trim:* If we ever need to shrink `/opt/harness`, `pymupdf` alone (~65 MB) covers text, tables (`find_tables()`), and selective 150 DPI PNG rendering without `pdfplumber` (~60 MB).
3. **DXF (`dxf_dump.py`):**
   - Extracts `$INSUNITS`, layer counts/colors, `BLOCK`/`INSERT` counts + `ATTRIB` tags (essential for `data-hall-device-takeoff`), `TEXT`/`MTEXT` callouts grouped by layer, `DIMENSION` measurements, and revision-note flags (`REV`, `ASI`, `RFI`, `SUPERSEDED`).
   - *Gotcha:* Raw DXF files are extraordinarily verbose (97k tokens for a 143 KB drawing); never pass raw DXF text to an LLM.
4. **IFC (`ifc_dump.py`):**
   - Extracts IFC schema, project units, spatial hierarchy (`IfcSite → IfcBuilding → IfcBuildingStorey` elevations), class counts, placement coordinates, extrusion dimensions, and `IfcPropertySet` / `IfcElementQuantity` values **without** requiring heavy OpenCascade C++ meshing.
   - *Gotcha fixed during benchmark:* `ifcopenshell.file` does not implement `__len__()` in recent releases; count STEP entities with `sum(1 for _ in model)`.
5. **PDF (`pdf_dump.py`):**
   - Combines fast text + table extraction with a **Title Block / Revision Scanner** and an automatic **Scanned / Vector-Drawing Detector** (`needs_visual_inspection: true`). Only flagged drawing/scanned pages are rendered to bounded-DPI PNGs, avoiding wasted vision tokens on text specs.
   - *Note:* Use `import pymupdf` instead of deprecated `import fitz` in future cleanup.
6. **XLSX (`xlsx_dump.py`):**
   - Opens workbooks twice (`data_only=True` for cached values + `data_only=False` for formulas) and deduplicates dragged-row formula patterns.
   - Explicitly flags **hidden worksheets** (e.g. `Superseded_RevA_Rates`), **hidden rows/columns**, merged headers, Excel error cells (`#DIV/0!`, `#REF!`), and uncached formulas (`value=None` when openpyxl writes formulas without Excel recalculation — critical trap when our harness reads or verifies its own generated `.xlsx` files!).
7. **DOCX & Email (`doc_email_dump.py`):**
   - Inspects `word/document.xml` & `word/comments.xml` directly so **Word Tracked Changes (`w:ins`, `w:del`)**, **Review Comments (`w:comment`)**, and **Headers/Footers** (where revision tags hide) are never silently dropped by `python-docx`'s `paragraph.text`.
   - Sorts `.eml`/`.mbox` threads chronologically, strips duplicated `>` quoted reply chains, and flags late-breaking override language (`supersedes`, `correction`, `revised`).

---

## 3. Unified Workspace Router (`tools/parsers/workspace_index.py`)

At the start of Phase 1 (`ingest`) inside our harness, `workspace_index.py` walks the task directory once, hashes every file, flags revision/addendum filename cues, routes each file to its family parser, and writes a cached `workspace_index.json` with `ledger_coverage: "pending"` per file — feeding directly into the Constraint Ledger coverage check (`IDEA-001` & `IDEA-002`).

---

## 4. Real PLE Dev-File Validation Benchmark (9/9 Passing)

Run directly on real workspace input files from `.ple_tasks_safe/tasks/` (zero grader files):

| Family | Real Dev File (Task) | Size | Parse Time | Raw Tokens | Compact Tokens | Ratio | Status |
|---|---|---:|---:|---:|---:|---:|---|
| **DXF** | `E-601_one_line_diagram.dxf` (`lv-cable-sizing`) | 47.5 KB | 0.17 s | 30,577 | **1,127** | **27.1×** | ok |
| **DXF** | `diaphragm_plan_template.dxf` (`wind-diaphragm-shear`) | 35.8 KB | 0.01 s | 22,648 | **331** | **68.4×** | ok |
| **IFC** | `example.ifc` (`data-center-site-model`) | 3.9 KB | 0.02 s | 1,843 | **348** | **5.3×** | ok |
| **IFC** | `L1_HW_IFC.ifc` (`frame-extension-method`) | **25,362.0 KB** | **1.36 s** | **10,684,634** | **99,882** | **107.0×** | ok |
| **PDF** | `UFC_3-301-01_Structural_Engineering_2023...pdf` (`wind-diaphragm-shear`) | 2,627.0 KB | 25.64 s | 122,556 | 136,550 | 0.9× | ok *(needs TOC-first mode!)* |
| **PDF** | `UFC_3-520-01_Interior_Electrical_Systems...pdf` (`lv-cable-sizing`) | 485.5 KB | 5.53 s | 24,404 | 26,319 | 0.9× | ok *(needs TOC-first mode!)* |
| **XLSX** | `RFI_Log_FA4610-26-R-0031.xlsx` (`mv-conveyance-study`) | 5.6 KB | 0.02 s | 439 | 517 | 0.8× | ok |
| **DOCX** | `RFI-031_Response_Weather_Basis_and_Setpoints...docx` (`heat-rejection-lcc`) | 37.0 KB | 0.01 s | 1,476 | **771** | **1.9×** | ok |
| **EML** | `DSR_Ph3_internal_design_coordination.eml` (`engineers-estimate-check`) | 8.6 KB | 0.00 s | 2,809 | 2,847 | 1.0× | ok |

### Parser Upgrades Implemented & Verified on Real Dev Files (2026-12-05, `10/10` pytest passing)
1. **TOC-First PDF Indexing & Search (`pdf_dump.py` `--toc-only`, `--search`, `--pages`):** `UFC_3-301-01` (2.6 MB) dropped from **`25.64 s` / `136,550` tokens → `0.045 s` / `4,445` tokens** (**570× faster, 30.7× fewer tokens**), with `search_pdf("diaphragm")` returning 22 matched pages in `0.532 s` (`1,593` tokens). `workspace_index.py` auto-switches to TOC mode for any PDF > 15 pages.
2. **Bounded IFC Summary & On-Demand Query (`ifc_dump.py` `--max-elements 150`, `--storey`, `--name`):** 25.3 MB `L1_HW_IFC.ifc` dropped from `10.68M` raw / `99,882` full-compact → **`33,975` tokens in `0.772 s`** (**314× compression**), with `query_ifc()` filtering by class, storey, and name substring.
3. **UFGS SpecsIntact `.SEC` Parser (`tools/parsers/sec_dump.py`, 0 MB stdlib XML):** Real `26 05 19.00 10.SEC` parsed in **`0.004 s`**, compressing **`18,017 → 2,518` tokens (7.2×)** while extracting section metadata, superseding cues, 13 referenced standards (`<RID>`), and 14 submittals (`<SUB>`). Wired into `workspace_index.py`.
