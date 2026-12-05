#!/usr/bin/env python3
"""Track B benchmark: build synthetic engineering fixtures for each file family,
run the matching parser, and report raw-vs-compact token counts, parse time,
and installed library footprint.

Fixtures are SYNTHETIC (no dev-task data, no grader files). Real dev-file
numbers must be re-measured once the HF dataset is downloaded.

Usage:
    python tools/bench_parsers.py [--fixtures /tmp/ple_bench] [--json out.json]
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import mailbox
import sys
import time
import zipfile
from email.message import EmailMessage
from pathlib import Path

PARSERS = Path(__file__).resolve().parent / "parsers"
sys.path.insert(0, str(PARSERS))


# --------------------------------------------------------------------------- tokens
def _make_counter():
    try:
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
        return (lambda s: len(enc.encode(s, disallowed_special=()))), "tiktoken cl100k_base"
    except Exception:  # offline: no BPE file cached
        return (lambda s: max(1, len(s) // 4)), "approx chars/4 (tiktoken unavailable offline)"


count_tokens, TOKENIZER = _make_counter()


# --------------------------------------------------------------------------- fixtures
def make_dxf(path: Path) -> None:
    import ezdxf

    doc = ezdxf.new("R2018", setup=True)
    doc.header["$INSUNITS"] = 2  # feet
    msp = doc.modelspace()
    for name, color in [("S-GRID", 8), ("A-WALL", 7), ("E-POWR-DEVC", 1), ("M-PIPE-CHWS", 5), ("G-ANNO-REVS", 2)]:
        doc.layers.add(name, color=color)
    for i in range(12):  # structural grid
        msp.add_line((i * 30, 0), (i * 30, 300), dxfattribs={"layer": "S-GRID"})
        msp.add_line((0, i * 25), (330, i * 25), dxfattribs={"layer": "S-GRID"})
        msp.add_text(f"Grid {chr(65 + i)}", dxfattribs={"layer": "S-GRID", "height": 2}).set_placement((i * 30, 305))
    msp.add_lwpolyline([(0, 0), (330, 0), (330, 300), (0, 300)], close=True, dxfattribs={"layer": "A-WALL"})
    blk = doc.blocks.new("RECEPT_L6-30")
    blk.add_circle((0, 0), 0.5)
    blk.add_attdef("CKT", (0.7, 0), dxfattribs={"height": 0.3})
    blk.add_attdef("PANEL", (0.7, -0.4), dxfattribs={"height": 0.3})
    for i in range(120):
        ref = msp.add_blockref("RECEPT_L6-30", (5 + (i % 30) * 10, 10 + (i // 30) * 60), dxfattribs={"layer": "E-POWR-DEVC"})
        ref.add_auto_attribs({"CKT": f"{i % 42 + 1}", "PANEL": f"PDU-{i // 30 + 1}"})
    for i in range(40):
        msp.add_line((0, 12 + i * 7), (330, 12 + i * 7), dxfattribs={"layer": "M-PIPE-CHWS"})
    msp.add_mtext("REV 2 (ASI-004): RELOCATE PDU-3 TO GRID D/4. SUPERSEDES REV 1.", dxfattribs={"layer": "G-ANNO-REVS"}).set_location((200, 280))
    msp.add_text("NOTE: ALL CHWS PIPING 6\" SCH 40 UNO", dxfattribs={"layer": "M-PIPE-CHWS", "height": 2}).set_placement((10, 290))
    for i in range(6):
        msp.add_linear_dim(base=(i * 30, -10), p1=(i * 30, 0), p2=(i * 30 + 30, 0), dxfattribs={"layer": "S-GRID"}).render()
    doc.saveas(path)


def make_ifc(path: Path) -> None:
    import ifcopenshell
    import ifcopenshell.guid as guid

    f = ifcopenshell.file(schema="IFC4")
    g = guid.new

    def pt(x, y, z=0.0):
        return f.create_entity("IfcCartesianPoint", Coordinates=(float(x), float(y), float(z)))

    def placement(x, y, z=0.0, rel=None):
        ax = f.create_entity("IfcAxis2Placement3D", Location=pt(x, y, z))
        return f.create_entity("IfcLocalPlacement", PlacementRelTo=rel, RelativePlacement=ax)

    units = f.create_entity("IfcUnitAssignment", Units=[
        f.create_entity("IfcSIUnit", UnitType="LENGTHUNIT", Name="METRE"),
        f.create_entity("IfcSIUnit", UnitType="AREAUNIT", Name="SQUARE_METRE"),
    ])
    ctx = f.create_entity("IfcGeometricRepresentationContext", ContextType="Model", CoordinateSpaceDimension=3,
                          Precision=1e-5, WorldCoordinateSystem=f.create_entity("IfcAxis2Placement3D", Location=pt(0, 0)))
    proj = f.create_entity("IfcProject", GlobalId=g(), Name="Bench Campus", UnitsInContext=units, RepresentationContexts=[ctx])
    site_pl = placement(0, 0)
    site = f.create_entity("IfcSite", GlobalId=g(), Name="Campus Site", ObjectPlacement=site_pl)
    bldg_pl = placement(10, 10, rel=site_pl)
    bldg = f.create_entity("IfcBuilding", GlobalId=g(), Name="Data Hall 1", ObjectPlacement=bldg_pl)
    storeys = []
    for i, elev in enumerate((0.0, 6.0)):
        st = f.create_entity("IfcBuildingStorey", GlobalId=g(), Name=f"Level {i + 1}", Elevation=elev,
                             ObjectPlacement=placement(0, 0, elev, rel=bldg_pl))
        storeys.append(st)
    f.create_entity("IfcRelAggregates", GlobalId=g(), RelatingObject=proj, RelatedObjects=[site])
    f.create_entity("IfcRelAggregates", GlobalId=g(), RelatingObject=site, RelatedObjects=[bldg])
    f.create_entity("IfcRelAggregates", GlobalId=g(), RelatingObject=bldg, RelatedObjects=storeys)

    def extrusion(w, d, h):
        prof = f.create_entity("IfcRectangleProfileDef", ProfileType="AREA", XDim=float(w), YDim=float(d))
        solid = f.create_entity("IfcExtrudedAreaSolid", SweptArea=prof,
                                Position=f.create_entity("IfcAxis2Placement3D", Location=pt(0, 0)),
                                ExtrudedDirection=f.create_entity("IfcDirection", DirectionRatios=(0.0, 0.0, 1.0)), Depth=float(h))
        rep = f.create_entity("IfcShapeRepresentation", ContextOfItems=ctx, RepresentationIdentifier="Body",
                              RepresentationType="SweptSolid", Items=[solid])
        return f.create_entity("IfcProductDefinitionShape", Representations=[rep])

    contained = {0: [], 1: []}
    for i in range(30):
        s = i % 2
        col = f.create_entity("IfcColumn", GlobalId=g(), Name=f"C-{i:02d}", Tag=f"C{i}",
                              ObjectPlacement=placement((i // 2) * 9.0, s * 9.0, rel=storeys[0].ObjectPlacement),
                              Representation=extrusion(0.4, 0.4, 6.0))
        contained[0].append(col)
    for i in range(20):
        tray = f.create_entity("IfcCableCarrierSegment", GlobalId=g(), Name=f"CT-{i:02d}", PredefinedType="CABLETRAYSEGMENT",
                               ObjectPlacement=placement(i * 3.0, 4.5, 3.2, rel=storeys[0].ObjectPlacement),
                               Representation=extrusion(3.0, 0.6, 0.15))
        contained[0].append(tray)
        pipe = f.create_entity("IfcPipeSegment", GlobalId=g(), Name=f"CHWS-{i:02d}", PredefinedType="RIGIDSEGMENT",
                               ObjectPlacement=placement(i * 3.0, 6.0, 3.8, rel=storeys[0].ObjectPlacement),
                               Representation=extrusion(3.0, 0.17, 0.17))
        contained[0].append(pipe)
    for i in range(16):
        spr = f.create_entity("IfcFireSuppressionTerminal", GlobalId=g(), Name=f"SPK-{i:02d}", PredefinedType="SPRINKLER",
                              ObjectPlacement=placement((i % 8) * 4.0, (i // 8) * 4.0, 4.4, rel=storeys[0].ObjectPlacement))
        contained[0].append(spr)
    slab = f.create_entity("IfcSlab", GlobalId=g(), Name="Roof Slab", PredefinedType="ROOF",
                           ObjectPlacement=placement(0, 0, 0, rel=storeys[1].ObjectPlacement), Representation=extrusion(60, 20, 0.2))
    contained[1].append(slab)
    for s, elems in contained.items():
        f.create_entity("IfcRelContainedInSpatialStructure", GlobalId=g(), RelatingStructure=storeys[s], RelatedElements=elems)
    props = [
        f.create_entity("IfcPropertySingleValue", Name="LoadBearing", NominalValue=f.create_entity("IfcBoolean", True)),
        f.create_entity("IfcPropertySingleValue", Name="FireRating", NominalValue=f.create_entity("IfcLabel", "2HR")),
    ]
    pset = f.create_entity("IfcPropertySet", GlobalId=g(), Name="Pset_ColumnCommon", HasProperties=props)
    f.create_entity("IfcRelDefinesByProperties", GlobalId=g(), RelatedObjects=[e for e in contained[0] if e.is_a("IfcColumn")],
                    RelatingPropertyDefinition=pset)
    f.write(str(path))


def make_pdf(path: Path) -> None:
    import fitz

    doc = fitz.open()
    p = doc.new_page()
    p.insert_text((72, 100), "DATA HALL 1 - ELECTRICAL SPECIFICATIONS\nProject 24-118   Sheet E-001", fontsize=16)
    p = doc.new_page()
    y = 80
    p.insert_text((72, y), "REVISION HISTORY", fontsize=13)
    for row in [("Rev", "Date", "Description"), ("0", "2026-03-01", "Issued for Bid"), ("1", "2026-05-14", "Issued for Construction"),
                ("2", "2026-08-02", "Addendum 2 - ASI-004 feeder changes; supersedes Rev 1")]:
        y += 22
        for x, cell in zip((72, 140, 260), row):
            p.insert_text((x, y), cell, fontsize=10)
        p.draw_line((70, y + 6), (540, y + 6))
    para = ("Conductors shall be copper, THHN/THWN-2, 600 V rated. Voltage drop shall not exceed 3 percent on feeders "
            "and 5 percent total to the farthest outlet. Provide equipment grounding conductor in all raceways. ")
    for _ in range(2):
        p = doc.new_page()
        p.insert_textbox(fitz.Rect(72, 72, 540, 760), "SECTION 26 05 19 - LOW-VOLTAGE CONDUCTORS\n\n" + para * 14, fontsize=10)
    p = doc.new_page()
    p.insert_text((72, 70), "FEEDER SCHEDULE", fontsize=13)
    y = 90
    for i in range(25):
        row = (f"F-{i + 1:02d}", "PDU-%d" % (i % 4 + 1), f"{100 + 25 * (i % 8)} A", "4#4/0 + 1#4G", f"{80 + i * 7} ft")
        for x, cell in zip((72, 140, 230, 310, 450), row):
            p.insert_text((x, y), cell, fontsize=9)
        y += 18
    p = doc.new_page()  # vector drawing sheet with sparse text
    for i in range(40):
        p.draw_line((50 + i * 12, 100), (50 + i * 12, 700))
        p.draw_line((50, 100 + i * 15), (530, 100 + i * 15))
    for i in range(30):
        p.draw_circle((60 + (i % 10) * 45, 150 + (i // 10) * 120), 4)
    p.insert_text((60, 740), "E-201 POWER PLAN  REV 2", fontsize=9)
    p = doc.new_page()  # raster 'scanned' page
    pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 600, 800), False)
    pix.set_rect(pix.irect, (235, 235, 230))
    p.insert_image(p.rect, pixmap=pix)
    doc.save(path)


def make_xlsx(path: Path) -> None:
    from openpyxl import Workbook

    wb = Workbook()
    ws = wb.active
    ws.title = "LV_Schedule"
    ws.append(["Cable ID", "From", "To", "Load (A)", "Length (ft)", "Size", "R (ohm/kft)", "VD (V)", "VD (%)"])
    ws.append(["", "", "", "A", "ft", "AWG/kcmil", "ohm/kft", "V", "%"])
    sizes = [("4/0", 0.0608), ("250", 0.0515), ("350", 0.0367), ("500", 0.0258)]
    for i in range(60):
        r = i + 3
        sz, ohm = sizes[i % 4]
        ws.append([f"C-{i + 1:03d}", f"SWBD-{i % 3 + 1}", f"PNL-{i + 1}", 80 + (i * 13) % 300, 60 + i * 9, sz, ohm,
                   f"=2*D{r}*E{r}*G{r}/1000", f"=H{r}/480*100"])
    ws.merge_cells("K1:M1")
    ws["K1"] = "Design Limits"
    ws.row_dimensions[30].hidden = True
    ws2 = wb.create_sheet("Cost_Summary")
    ws2.append(["Size", "Unit $/ft", "Total ft", "Extended $"])
    for j, (sz, _) in enumerate(sizes):
        r = j + 2
        ws2.append([sz, 12 + j * 6, f'=SUMIF(LV_Schedule!F:F,A{r},LV_Schedule!E:E)', f"=B{r}*C{r}"])
    ws2.append(["TOTAL", "", "", "=SUM(D2:D5)"])
    ws2["E2"] = "=1/0"
    ws3 = wb.create_sheet("Superseded_RevA_Rates")
    ws3.sheet_state = "hidden"
    ws3.append(["Size", "Old $/ft"])
    for sz, _ in sizes:
        ws3.append([sz, 9.5])
    wb.save(path)


def make_docx(path: Path) -> None:
    import docx
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    d = docx.Document()
    d.sections[0].header.paragraphs[0].text = "EOR MEMO 24-118-M-07   REV 1"
    d.add_heading("Fire Test Validation Memo", 0)
    d.add_heading("1. Scope", 1)
    d.add_paragraph("This memo compares the FDS model against the ASTM E119 furnace test of assembly W-3. " * 4)
    d.add_heading("2. Results", 1)
    t = d.add_table(rows=1, cols=4)
    for c, h in zip(t.rows[0].cells, ["Time (min)", "Test T (C)", "Model T (C)", "Error (%)"]):
        c.text = h
    for m in range(0, 125, 5):
        row = t.add_row().cells
        row[0].text, row[1].text, row[2].text, row[3].text = str(m), str(20 + m * 7), str(22 + m * 7), "1.4"
    p = d.add_paragraph("Acceptance criterion: peak unexposed-face rise shall not exceed ")
    ins = OxmlElement("w:ins")
    ins.set(qn("w:id"), "1"); ins.set(qn("w:author"), "EOR"); ins.set(qn("w:date"), "2026-08-02T00:00:00Z")
    r = OxmlElement("w:r"); tx = OxmlElement("w:t"); tx.text = "139 C (revised)"; r.append(tx); ins.append(r)
    p._p.append(ins)
    dele = OxmlElement("w:del")
    dele.set(qn("w:id"), "2"); dele.set(qn("w:author"), "EOR"); dele.set(qn("w:date"), "2026-08-02T00:00:00Z")
    r2 = OxmlElement("w:r"); dt = OxmlElement("w:delText"); dt.text = "181 C"; r2.append(dt); dele.append(r2)
    p._p.append(dele)
    try:
        d.add_comment(p.runs[0], text="Confirm against Rev 1 test report Table 4.", author="Reviewer")
    except Exception:
        pass
    d.save(path)


def make_mbox(path: Path) -> None:
    if path.exists():
        path.unlink()
    box = mailbox.mbox(str(path))
    history = ""
    body_core = [
        "Please review the supplemental interconnection request for the 4.9 MW PV site on Feeder 12-04.",
        "Hosting capacity on 12-04 is 5.2 MW per the Q2 map.",
        "Load-flow shows 0.4% voltage rise at POI; within limits.",
        "Protection: recloser R-118 settings need review for reverse power.",
        "Witness test tentatively Sept 18.",
        "CORRECTION: updated hosting capacity is 3.8 MW after the Feeder 12-04 reconfiguration; supersedes the Q2 map value.",
        "Ack. We will re-run screens with 3.8 MW.",
        "Please issue the supplemental review memo by Friday.",
    ]
    for i, core in enumerate(body_core):
        m = EmailMessage()
        m["From"] = ["dev@solarco.example", "eng@utility.example"][i % 2]
        m["To"] = ["eng@utility.example", "dev@solarco.example"][i % 2]
        m["Subject"] = "RE: Supplemental Review - PV-2291" if i else "Supplemental Review - PV-2291"
        m["Date"] = f"Mon, {3 + i:02d} Aug 2026 10:{i:02d}:00 -0700"
        m["Message-ID"] = f"<m{i}@example>"
        if i:
            m["In-Reply-To"] = f"<m{i - 1}@example>"
        quoted = "\n".join("> " + ln for ln in history.splitlines())
        text = core + ("\n\nOn previous message wrote:\n" + quoted if history else "")
        m.set_content(text)
        box.add(m)
        history = text
    box.flush(); box.close()


# --------------------------------------------------------------------------- raw baselines
def raw_text(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in (".dxf", ".ifc", ".mbox", ".eml"):
        return path.read_text(encoding="utf-8", errors="replace")
    if ext == ".pdf":  # naive "dump every page" baseline
        import fitz
        return "\n".join(pg.get_text("dict").__repr__() for pg in fitz.open(path))
    if ext == ".xlsx":  # naive cell-by-cell JSON baseline
        from openpyxl import load_workbook
        wb = load_workbook(path)
        return json.dumps({ws.title: [{"cell": c.coordinate, "value": c.value} for row in ws.iter_rows() for c in row]
                           for ws in wb.worksheets}, default=str)
    if ext == ".docx":  # raw WordprocessingML
        with zipfile.ZipFile(path) as z:
            return z.read("word/document.xml").decode("utf-8", "replace")
    return ""


# --------------------------------------------------------------------------- install size
def pkg_size_mb(*mods: str) -> float:
    total = 0
    seen = set()
    for m in mods:
        spec = importlib.util.find_spec(m)
        if not spec or not spec.origin:
            continue
        root = Path(spec.origin).parent if spec.submodule_search_locations else Path(spec.origin)
        if root in seen:
            continue
        seen.add(root)
        files = root.rglob("*") if root.is_dir() else [root]
        total += sum(p.stat().st_size for p in files if p.is_file())
    return round(total / 1e6, 1)


FAMILIES = [
    # name, fixture filename, builder, parser module, dump fn, libs for size
    ("DXF", "bench_data_hall.dxf", make_dxf, "dxf_dump", "dump_dxf", ("ezdxf",)),
    ("IFC", "bench_campus.ifc", make_ifc, "ifc_dump", "dump_ifc", ("ifcopenshell",)),
    ("PDF", "bench_spec_and_sheet.pdf", make_pdf, "pdf_dump", "dump_pdf", ("fitz", "pymupdf", "pdfplumber", "pdfminer")),
    ("XLSX", "bench_lv_schedule.xlsx", make_xlsx, "xlsx_dump", "dump_xlsx", ("openpyxl", "et_xmlfile")),
    ("DOCX", "bench_eor_memo.docx", make_docx, "doc_email_dump", "dump_document", ("docx", "lxml")),
    ("MBOX", "bench_thread.mbox", make_mbox, "doc_email_dump", "dump_document", ()),
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fixtures", type=Path, default=Path("/tmp/ple_bench"))
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()
    args.fixtures.mkdir(parents=True, exist_ok=True)

    results = []
    for fam, fname, build, modname, fn, libs in FAMILIES:
        path = args.fixtures / fname
        row: dict = {"family": fam, "fixture": str(path)}
        try:
            build(path)
            row["fixture_kb"] = round(path.stat().st_size / 1024, 1)
            mod = __import__(modname)
            t0 = time.perf_counter()
            data = getattr(mod, fn)(path)
            row["parse_s"] = round(time.perf_counter() - t0, 3)
            compact = mod.format_compact(data)
            raw = raw_text(path)
            row["raw_tokens"] = count_tokens(raw)
            row["json_tokens"] = count_tokens(json.dumps(data, default=str))
            row["compact_tokens"] = count_tokens(compact)
            row["ratio_raw_to_compact"] = round(row["raw_tokens"] / max(1, row["compact_tokens"]), 1)
            row["install_mb"] = pkg_size_mb(*libs) if libs else 0.0
            row["compact_head"] = compact[:1200]
            row["status"] = "ok"
        except Exception as exc:  # report, keep going
            import traceback
            row["status"] = f"FAIL: {type(exc).__name__}: {exc}"
            row["trace"] = traceback.format_exc()[-1500:]
        results.append(row)

    print(f"Tokenizer: {TOKENIZER}\n")
    print(f"{'Family':6} {'KB':>7} {'parse s':>8} {'raw tok':>9} {'json tok':>9} {'compact':>8} {'ratio':>6} {'lib MB':>7}  status")
    for r in results:
        if r["status"] == "ok":
            print(f"{r['family']:6} {r['fixture_kb']:>7} {r['parse_s']:>8} {r['raw_tokens']:>9} {r['json_tokens']:>9} "
                  f"{r['compact_tokens']:>8} {r['ratio_raw_to_compact']:>6} {r['install_mb']:>7}  ok")
        else:
            print(f"{r['family']:6} {r['status']}\n{r.get('trace', '')}")
    if args.json:
        args.json.write_text(json.dumps({"tokenizer": TOKENIZER, "results": results}, indent=2), encoding="utf-8")
    return 0 if all(r["status"] == "ok" for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
