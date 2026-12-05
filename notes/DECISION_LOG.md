# Decision Log

All non-trivial choices are recorded here with options, recommendation, final decision, and rationale. Per `PLE_BASELINE_SPEC.md`, the agent proposes and **Dom decides**.

---

### DEC-001: Conda Environment & Python Runtime
- **Date:** 2026-12-04
- **Status:** Approved & Implemented (Requested by Dom)
- **Context:** Need an isolated local Python environment for recon scripts, file parsers, unit tests, and harness development.
- **Choice:** Created conda environment `ple-harness` with Python 3.12.16 (`pip`, `websockets`, `pyyaml`, `tiktoken`, `pint`, `pytest`). Also installed `harbor==0.20.0 --with websockets` via `uv tool`.
- **Rationale:** Python 3.12 matches the `debian:bookworm` container build (`uv venv --python 3.12 /opt/harness/venv`) and supports modern CAD/engineering parsers (`ezdxf`, `ifcopenshell`, `scipy`, `sympy`, `pdfplumber`, `pymupdf`, `openpyxl`, `python-docx`).

---

### DEC-002: Compute Machine & `dominictedrow/journey` Git Branch Strategy
- **Date:** 2026-12-04
- **Status:** Approved & Implemented (Decided by Dom)
- **Context:** Currently working on an Apple M3 MacBook (8 CPUs, **8 GB RAM**, 23 GB free on `/`, 138 GB free on `/Volumes/DOMS_DRIVE`), whereas `ple/eval/README.md` requires **≥ 6 CPUs & 16.25 GB RAM** per task slot, ~17 GB Docker world images, and native `linux/amd64` (timed verifiers lose points under Apple Silicon emulation). Dom also has a Windows + WSL2 machine with RTX 5070 (12 GB) + RTX 5060 (8 GB) and 16 GB RAM.
- **Decision:**
  1. Follow `dominictedrow/journey`'s exact `vibe/<name>` portfolio structure: initialize `ple-harness/` as an **orphan root branch `vibe/ple`** on `https://github.com/dominictedrow/journey.git` with the standard `journey` README header, `.gitattributes` (`* text=auto eol=lf`), `CLAUDE.md` + `GEMINI.md`, and `WINDOWS_MIGRATION.md`.
  2. Because `ple-harness/` is the root of branch `vibe/ple`, it satisfies **both** `journey`'s branch layout and `python -m kit check`'s requirement that `submission.yaml` and `serve.py` sit at the repository root.
  3. Run zero-Docker setup, parser benchmarks (Track B), and task census (Track A, once `HF_TOKEN` is set) here on Mac, and run full Docker `kit check` / `eval/run.py` / local GPU tests inside native WSL2 (`~/ple-workspace`, never `/mnt/c`) on the Windows box.

---

### DEC-003: Competition Eligibility Verification
- **Date:** 2026-12-04
- **Status:** Approved by Dom (with sponsor-rule reminder)
- **Decision:** Dom confirmed parental consent is available ("we are all good to go").
- **Note:** Before submitting or incurring large cloud bills, double-check the exact wording on the Kaggle competition rules tab (`PLE_FINDINGS.md` §1 notes *"unless the sponsor agrees and gets parental/guardian consent"*) so any sponsor sign-off step is completed early.

---

### DEC-004: Starter Scaffold Choice (`custom-openai` over `minimal` for `ple-harness/`)
- **Date:** 2026-12-04
- **Status:** Proposed (Implemented as initial baseline scaffold; reversible)
- **Context:** `ple/sample_submissions/` provides `minimal` (<250 LOC, no MCP tools, no streaming) and `custom-openai` (`serve.py` + `taskbridge.py`, adds `edit_file`, MCP `mcp_find`/`mcp_call` support for the 12 world-app rubric tasks, streaming to avoid 30-min egress idle drops, Claude `cache_control` breakpoints, and Gemini thought-signature preservation).
- **Recommendation:** Use `custom-openai` (`model_api: google-cloud/gemini-3.8-flash` default) as the root starter inside `ple-harness/`, while still benchmarking untouched `ple/sample_submissions/minimal` and `ple/sample_submissions/plan-verify` in Track C as specified in `PLE_BASELINE_SPEC.md`.
- **Decision & Rationale:** *Awaiting Dom's confirmation (zero cost; trivial to swap).*

---

### DEC-005: Track C Dev Subset (6 Tasks) & Model/Judge Budget Gate
- **Date:** 2026-12-04
- **Status:** Proposed (Awaiting Dom before ANY paid API call)
- **Context:** From `ple/eval/dev_set.yaml`, the 29 dev tasks split into 4 Structural, 9 Civil, 9 Electrical, 7 Mechanical; and 12 `checks`, 14 `rubric` (12 with heavy ~17 GB MCP world apps, 2 file-only), and 3 `checks-judge`.
- **Proposed 6-Task Track C Subset (spans all 4 disciplines, all 3 grading types, and major deliverable formats):**
  1. `wind-diaphragm-shear` — **Structural** · `checks` · `submission.zip` calculation package
  2. `data-center-site-model` — **Civil** · `checks` · `model.ifc` BIM layout
  3. `foundation-strategy` — **Civil** · `checks-judge` · `submission.zip` (geotech + schedule + constraint register)
  4. `lv-cable-sizing` — **Electrical** · `checks-judge` · `submission.zip` (wire schedule + ampacity + cost optimization + constraint register)
  5. `fire-test-validation-memo` — **Mechanical** · `rubric` (lightweight `/app/files/`, no 17 GB world image needed for fast iteration!) · `.docx` memo + `final_message`
  6. `pre-application-capacity-response` — **Electrical** · `rubric` (exercises MCP `/app/tools/.apps_data/` world apps!)
- **Model Options for Track C:**
  1. **Local `gemma-4-26b` (`Gemma 4 26B A4B` MoE!) on Windows RTX 5070 (12 GB) + RTX 5060 (8 GB):** 26B total / 4B active fits in ~15 GB at 4-bit quantization across 20 GB VRAM — **\$0 API cost** for harness + local judge!
  2. **`google-cloud/gemini-3.8-flash` (or `gemini/gemini-3.8-flash` locally):** Cheapest cloud model with 1M context and native tool calling; fast baseline + 3× noise floor check for a few dollars total.
- **Recommendation:** Test Option 1 (`Gemma 4 26B A4B` locally on Windows) first for \$0 iteration; if tool-calling or context limits bottleneck diagnosis, run Option 2 (`gemini-3.8-flash`) with a strict **\$15 hard cap** on the 6-task subset.
- **Decision & Rationale:** *Pending Dom's approval.*
