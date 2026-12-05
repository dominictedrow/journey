# Track A — 29 Dev Task Census (Real Workspace Inventory Complete)

**Source:** `ple/eval/dev_set.yaml` (`b3857a3fea`) + `ple/eval/README.md` + fair-play-safe workspace scan of all 29 tasks (`1,764` downloaded workspace/prompt files, `434 MB`; `tests/`, `verifier/`, `*grader*`, and `environment/tools/` strictly excluded).  
**Fair-Play Status:** Clean — zero grader, `tests/`, or reference files downloaded or accessed.

---

## 0. Real Input-File Inventory Across All 29 Dev Tasks

| Extension | Count | Share | Notable Tasks / Usage |
|---|---:|---:|---|
| `.pdf` | **794** | 51.3% | Dominant format: 200+ page UFC/codebooks (`UFC_3-301-01`, `UFC_3-520-01`), geotech reports, drawing sets, specs |
| `.xlsx` | **284** | 18.4% | RFI logs, cost estimates, cable/feeder schedules, compaction/settlement test tables |
| `.docx` | **103** | 6.7% | RFI responses, memos, design bases, spec drafts |
| `.csv` | **75** | 4.8% | Simulation/sensor tables, schedules, takeoff data |
| `.eml` | **56** | 3.6% | Coordination threads, late-breaking design changes & RFI overrides |
| `.dxf` | **48** | 3.1% | `cooling-water-flush-plan` (11), `lv-cable-sizing` (10), `wind-diaphragm-shear` (7), `seismic-diaphragm-shear` (6), `roof-deck-design` (5) |
| `.sec` | **45** | 2.9% | UFGS SpecsIntact SGML/XML files in `division-26-specifications` (**new format discovered in Track A!**) |
| `.md` / `.txt` | **71** | 4.6% | Notes, logs, READMEs, solver logs |
| `.png` | **34** | 2.2% | **Vision-critical:** `data-hall-device-takeoff` (17 PNG sheets), `data-hall-mep-routing` (7 PNG sheets), `data-hall-mep-routing-offset` (7 PNG sheets) |
| `.xml` / `.json` | **34** | 2.2% | Structured engineering/spec metadata |
| `.ifc` | **7** | 0.5% | `data-center-site-model`, `frame-extension-method` (including 25.3 MB `L1_HW_IFC.ifc`) |
| Rare domain | **19** | 1.2% | `.ies` (7 lighting), `.fcstd` (6 FreeCAD), `.cc` (4), `.py` (3), `.idf` (2 EnergyPlus), `.ply` (2 mesh) |

### Five Major Real-Workspace Discoveries
1. **Two Distinct Prompt Regimes:** The 12 MCP world-app `rubric` tasks have **short prompts (88–299 words)** because constraints live inside workspace emails, PDFs, spreadsheets, and MCP apps; the 15 `checks` & `checks-judge` tasks have **dense, long prompts (550–3,272 words)** packed with explicit formulas and deliverable schemas.
2. **Shared Project Worlds:** Several tasks share identical project folders (e.g., 3 fire tasks share 50 files / 1.1 MiB; 3 geotech/civil tasks share 55 files / 1.4 MiB; 3 utility solar tasks share 95 files / 5.2 MiB; 2 solar tasks share 53 files / 5.0 MiB; 2 civil tasks share 56 files / 1.0 MiB).
3. **Massive Reference Codebooks Inside Workspaces:** Tasks bundle multi-megabyte standards like `UFC_3-301-01` (2.6 MB, 122k tokens) and `foundation-strategy` (102.9 MiB total), `heat-rejection-life-cycle-cost` (75.1 MiB), `frame-extension-method` (60.5 MiB). Full-dump ingestion would blow up context & cost; **TOC + targeted search** is mandatory for large PDFs.
4. **Vision-Required Drawing Tasks:** Three `checks` tasks (`data-hall-mep-routing`, `data-hall-mep-routing-offset`, `data-hall-device-takeoff`) supply **7–17 `.png` drawing sheets** rather than DXFs—our harness needs clean image inspection support for PNG drawing sheets.
5. **SpecsIntact `.sec` Format:** `division-26-specifications` contains 45 `.sec` (UFGS SGML/XML) spec files; adding a lightweight `.sec` stripper in Phase 2 is cheap and high-leverage.

---

## 1. Aggregate Splits Across the 29 Dev Tasks

| Dimension | Breakdown | Notes |
|---|---|---|
| **Total Dev Tasks** | **29** (all `time_limit_min: 360` = 6 hours) | Stage 2 test set has **56** tasks (6 SE, 9 CE, 18 EE, 23 ME) |
| **By Discipline** | Civil: **9** (31%) · Electrical: **9** (31%) · Mechanical: **7** (24%) · Structural: **4** (14%) | Note: Stage 2 shifts heavier toward Mechanical (41%) & Electrical (32%)! |
| **By Grading Type** | `rubric`: **14** (48%) · `checks`: **12** (41%) · `checks-judge`: **3** (10%) | All 14 `rubric` tasks read `final_message`; the other 15 do **not** |
| **By Environment Type** | **12** MCP World-App tasks (`/app/tools/.apps_data/`, ~17 GB Docker images) · **17** File-Workspace tasks | `minimal` and `plan-verify` lack MCP tools and cannot operate app state on those 12 tasks! |
| **By Deliverable Container Shape** | `submission.zip`: **12** · MCP world + `/filesystem/` + `/app/output/`: **12** · `/app/files/` dir: **2** · `solution.py`: **2** · `model.ifc`: **1** | Missing or mis-nested `submission.zip` is an immediate 0.0 failure risk |

---

## 2. Complete 29-Task Matrix

| # | Task ID | Discipline | Grading | `final_msg` | MCP World? | Deliverable Path(s) | Engineering Goal & Key Challenge |
|---:|---|---|---|---:|---:|---|---|
| 1 | `data-hall-mep-routing` | Mechanical | `checks` | No | No | `.../output/solution.py` | Reconstruct data hall from 7 drawing sheets; write `solution.py` generating clash-free IFC4 routing for cable tray, busway & CHW piping |
| 2 | `fire-test-validation-memo` | Mechanical | `rubric` | Yes | No | `/app/files/` | Evaluate fire-resistance simulation vs furnace test data; deliver Word (`.docx`) validation memo |
| 3 | `data-hall-mep-routing-offset` | Mechanical | `checks` | No | No | `.../output/solution.py` | Clash-free MEP routing in data hall with offset structural grid vs floor tiles, cross-aisle & 104 sprinkler heads |
| 4 | `eor-review-corrections` | Structural | `checks-judge` | No | No | `.../output/submission.zip` *(+ dup `/filesystem/filesystem/...`)* | Convert EOR review markups into issued drawing revision across 2 bid packages + comment dispositions, sheet index & change docs |
| 5 | `foundation-strategy` | Civil | `checks-judge` | No | No | `.../output/submission.zip` *(+ dup)* | Select spread footings vs aggregate piers across 6 data-campus pads from geotech records; deliver design basis, schedule & constraint register |
| 6 | `landscape-sheet-revision` | Civil | `rubric` | Yes | No | `/app/files/` | Incorporate street-tree comment into landscape drawing set & verify package for agency resubmittal |
| 7 | `data-center-site-model` | Civil | `checks` | No | No | `.../submission/model.ifc` | Lay out 2-phase data-center campus meeting every binding approval-document requirement as an IFC model |
| 8 | `engineers-estimate-check` | Civil | `rubric` | Yes | **Yes** | `/filesystem/`, `/app/output/`, `/app/tools/.apps_data/` | Audit engineer's estimate section against project plans before surety broker discussion |
| 9 | `footing-settlement-verification` | Civil | `rubric` | Yes | **Yes** | `/filesystem/`, `/app/output/`, `/app/tools/.apps_data/` | Verify long-term clay consolidation/settlement of spread footings and issue verification memo |
| 10 | `solar-supplemental-review` | Electrical | `rubric` | Yes | **Yes** | `/filesystem/`, `/app/output/`, `/app/tools/.apps_data/` | Write utility supplemental interconnection review memo for solar application on a distribution feeder |
| 11 | `solar-witness-test-package` | Electrical | `rubric` | Yes | **Yes** | `/filesystem/`, `/app/output/`, `/app/tools/.apps_data/` | Prepare witness-test scope & schedule for municipal solar arrays requiring testing and list exempt ones |
| 12 | `frame-extension-method` | Civil | `checks` | No | No | `.../output/submission.zip` *(+ dup)* | Prepare 4D/constructability method package for steel frame extension over an occupied floor under safety regs |
| 13 | `fire-solve-convergence` | Mechanical | `rubric` | Yes | **Yes** | `/filesystem/`, `/app/output/`, `/app/tools/.apps_data/` | Issue signed engineering disposition on non-converging steady-state fire CFD solve before a 4th run |
| 14 | `les-mesh-resolution` | Mechanical | `rubric` | Yes | **Yes** | `/filesystem/`, `/app/output/`, `/app/tools/.apps_data/` | Document LES fire mesh-resolution basis to close a peer-review comment |
| 15 | `mv-conveyance-study` | Electrical | `checks` | No | No | `.../output/submission.zip` | Produce conveyance study & cost workbook for seven 13.8 kV medium-voltage circuits |
| 16 | `data-hall-device-takeoff` | Electrical | `checks` | No | No | `.../output/submission.zip` | Complete electrical device takeoff from data-hall drawing set & price bill of materials |
| 17 | `division-26-specifications` | Electrical | `checks` | No | No | `.../output/submission.zip` | Write CSI Division 26 electrical specs for an Army facility from coordinated design package |
| 18 | `heat-rejection-life-cycle-cost` | Mechanical | `checks` | No | No | `.../output/submission.zip` | Design condenser-water heat rejection replacement for federal campus + life-cycle cost analysis (LCCA) |
| 19 | `cooling-water-flush-plan` | Mechanical | `checks` | No | No | `.../output/submission.zip` | Author cleaning, flushing & passivation MOP/plan for data-hall process cooling water (PCW) |
| 20 | `wind-diaphragm-shear` | Structural | `checks` | No | No | `.../output/submission.zip` | Calculate wind roof-diaphragm shears and shear-wall loads for single-story data hall |
| 21 | `seismic-diaphragm-shear` | Structural | `checks` | No | No | `.../output/submission.zip` | Calculate seismic diaphragm shears and shear-wall loads along data-center lateral load path |
| 22 | `roof-deck-design` | Structural | `checks` | No | No | `.../output/submission.zip` | Design data-center steel roof deck for gravity + lateral loads (gage, fastener pattern, diaphragm capacity) |
| 23 | `fill-compaction-acceptance` | Civil | `rubric` | Yes | **Yes** | `/filesystem/`, `/app/output/`, `/app/tools/.apps_data/` | Evaluate slab-on-grade fill compaction test records against earthwork spec as materials acceptance record |
| 24 | `shoring-design-verification` | Civil | `rubric` | Yes | **Yes** | `/filesystem/`, `/app/output/`, `/app/tools/.apps_data/` | Verify revised excavation shoring design against groundwater & subsurface logs ahead of excavation |
| 25 | `emergency-spillway-check` | Civil | `rubric` | Yes | **Yes** | `/filesystem/`, `/app/output/`, `/app/tools/.apps_data/` | Check stormwater basin emergency spillway against plan-check comment & detail revisions in memo |
| 26 | `pre-application-capacity-response` | Electrical | `rubric` | Yes | **Yes** | `/filesystem/`, `/app/output/`, `/app/tools/.apps_data/` | Write utility response on feeder available capacity & **close the case in tracking app** |
| 27 | `permission-to-operate-memo` | Electrical | `rubric` | Yes | **Yes** | `/filesystem/`, `/app/output/`, `/app/tools/.apps_data/` | Advise whether PV site PTO can issue on requested date & **open work package** for blockers |
| 28 | `backfeed-energization-reply` | Electrical | `rubric` | Yes | **Yes** | `/filesystem/`, `/app/output/`, `/app/tools/.apps_data/` | Reply to community solar developer on backfeed energization date & **open work package** |
| 29 | `lv-cable-sizing` | Electrical | `checks-judge` | No | No | `.../output/submission.zip` *(+ dup)* | Size building LV wire schedule for voltage drop, duct-bank ampacity & cost + constraint register & design basis |

---

## 3. Top 10 Recurring Structural Patterns (Already Visible Before File Download)

1. **`submission.zip` Packaging Gate (12/29 tasks):** Twelve tasks (`checks` + `checks-judge`) grade a single `output/submission.zip`. Writing valid loose files into `output/` without zipping them (or zipping with the wrong internal folder prefix) yields a **0.0** score. Our delivery module must include a deterministic `submission.zip` packager + archive manifest verifier.
2. **MCP World-App State Mutation (12/29 tasks):** Twelve `rubric` tasks grade `/app/tools/.apps_data/` alongside files and explicitly require actions inside local apps ("close the case in its tracking", "open a work package", "reply to developer"). Any harness without MCP `tools/list` + `tools/call` support (`minimal`, `plan-verify`) automatically forfeits app-state rubric points.
3. **Stage 2 Distribution Shift (ME + EE = 73% of Test Set):** While Civil is 31% of the dev set (9/29), Stage 2 hidden test has **23 Mechanical (41%) and 18 Electrical (32%)** out of 56 tasks! We must weight Mechanical (spatial routing, thermofluids/LCCA, CFD/test verification) and Electrical (cable/conveyance sizing, takeoffs, interconnection screening) heavily in our parser and verifier tooling.
4. **3D Spatial / IFC4 Generation via Python (`ifcopenshell`):** Three `checks` tasks (`data-hall-mep-routing`, `data-hall-mep-routing-offset`, `data-center-site-model`) require generating clash-free / constraint-compliant IFC4 geometry (two directly grade `solution.py`!). We need deterministic 3D AABB/clash-checking & IFC validation helpers available to the worker and evaluator.
5. **Data-Center Engineering Archetype (10/29 tasks):** Over a third of the dev set revolves around data halls and campuses (MEP routing, EOR structural markups, 6-pad foundations, site BIM, electrical takeoff, PCW flushing, wind/seismic diaphragms, steel roof deck).
6. **Explicit Constraint Registers in Prompts (`foundation-strategy`, `lv-cable-sizing`):** Multiple `checks-judge` tasks explicitly ask the engineer to deliver a **constraint register and design basis** alongside optimized schedules — a 1-to-1 match with our `ledger.json` thesis.
7. **Utility Interconnection & Workflow Triage Cluster (5/9 EE tasks):** Five Electrical tasks test utility distribution interconnection screening (feeder capacity, supplemental review, witness testing, backfeed, PTO) combining technical thresholds with administrative workflow actions via MCP.
8. **Drawing Takeoff, Markup & Revision Control (`eor-review-corrections`, `landscape-sheet-revision`, `data-hall-device-takeoff`, `engineers-estimate-check`):** Multi-sheet plan reading, revision cloud/markup disposition, symbol counting, and cross-sheet consistency checks are first-class tasks, not edge cases.
9. **Path Prefix Confusion (`/filesystem/filesystem/...`):** Four tasks in `dev_set.yaml` explicitly watch both `/filesystem/<slug>/...` and `/filesystem/filesystem/<slug>/...`, proving agents routinely double-prepend `workdir`. Our harness should resolve relative vs absolute paths cleanly in code.
10. **Strict Grader Format Whitelist (`docs/protocol.md`):** Graders natively extract `.txt`, `.md`, `.csv`, `.json`, `.yaml`, `.py`, `.html`, `.xml`, `.docx`, `.xlsx`, `.pptx`, `.pdf`. Our delivery verifier must reject opaque formats (like `.odt`/`.ods`) and verify non-empty `final_message` on all `rubric` tasks.
