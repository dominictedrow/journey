# PLE Learning & Agent Harness — Building Plan

**Owner:** Dom · **Created:** Dec 4, 2026 · **Competition Deadline:** Jan 5, 2027, 3:59 PM PST  
**Conda Environment:** `ple-harness` (Python 3.12) · **Repo:** `ple-harness/`

---

## 0. Strategic Framing

Everything in this plan follows two core constraints from `PLE_FINDINGS.md` and `PLE_BASELINE_SPEC.md`:
1. **Learn the terrain before locking v1:** Do not build speculative complexity until Tracks A–E show *exactly* what is inside the 29 dev tasks and where baseline agents lose points.
2. **Optimize for the real scoring bottleneck:** Under $s = 0.4 \cdot p + 0.6 \cdot G \cdot O'$, passing every hard gate ($G = 1$) and never ending empty are the largest sources of score; input token compaction + prompt caching are the largest levers on cost.

```mermaid
flowchart LR
    P0["Phase 0: Setup & Upstream Repo\n(Day 1, $0)"] --> P1A["Track A: 29-Task Census\n(Parallel Subagents, $0)"]
    P0 --> P1B["Track B: File-Family Parsers\n(Parallel Subagents, $0)"]
    P1A --> Gate1{"Dom Gate #1\nApprove Subset & Budget"}
    P1B --> Gate1
    Gate1 --> P1C["Track C: Baselines + 3x Noise\n(Subset, Cheapest Model)"]
    P1C --> P1D["Track D: Failure Breakdown\n(Writeup Fig 3)"]
    P1D --> P1E["Track E: GAP_REPORT.md\n& v1 Design Proposal"]
    P1E --> Gate2{"Dom Gate #2\nLock v1 Architecture"}
    Gate2 --> P2["Phase 2: Harness v1 Build\n(State Machine + Ledger + Verifier)"]
    P2 --> P3["Phase 3: Ablations, Seeded Faults\n& Cost Optimization"]
    P3 --> Gate3{"Dom Gate #3\nApprove Full 29-Task Runs"}
    Gate3 --> P4["Phase 4: 2-Model 29-Task Evals,\nArtifacts & Stage 1 Writeup"]
```

---

## Phase 0: Environment & Upstream Repo Setup (Day 1 — Zero API Cost)

**Objective:** Stand up the clean upstream reference, verify all local container/eval tooling, and answer open infrastructure questions before spending a cent.

1. **Clone upstream `ple` repo (untouched):**
   - Clone `https://github.com/google-research/ple` into `/Volumes/DOMS_DRIVE/projects/vibe/Kaggle/google/ple/`.
   - **Fair-play firewall:** Only read `README.md`, `docs/rules.md`, `eval/README.md`, `eval/dev_set.yaml`, and `sample_submissions/`. Never open or inspect any `tests/`, verifier scripts, or reference deliverables.
   - Summarize each doc in ≤ 10 lines into `ple-harness/notes/repo_summary.md`.
2. **Audit prerequisites & resolve open infra questions:**
   - Verify Docker daemon health, free disk space (≥ 10 GB), `uv` (0.11.26 installed), Harbor 0.20.0 + `websockets`, and Hugging Face read access.
   - Extract exact harness container CPU/RAM limits (`Q-005`), fixed competition model pricing (`Q-003`), and cheapest valid local `JUDGE_*` setup (`Q-006`) into `notes/QUESTIONS.md`.
   - Confirm whether local Gemma 4 26B testing will run on this Mac or Dom's Windows+WSL2 RTX 5070 (12 GB) + RTX 5060 (8 GB) machine (`DEC-002`, `Q-004`).
3. **Initialize `ple-harness/` as a Git repo:**
   - Copy a clean starter (`minimal`) as the initial working scaffold (`submission.yaml`, `serve.py`, `harness.py`, MIT/Apache-2.0 `LICENSE`), keeping upstream `ple/` untouched.
   - Run a local container build + 120 s WebSocket bind smoke test + `kit check` dry run.

**Exit Criteria:** `notes/repo_summary.md` populated, `Q-005`/`Q-006` answered, `ple-harness/` initialized with a passing smoke test.

---

## Phase 1: Parallel Recon & Learning Sprint (Days 1–4)

**Objective:** Execute `PLE_BASELINE_SPEC.md` Tracks A–E to build a quantitative map of the 29 dev tasks, parser economics, baseline scores, statistical noise floor, and failure modes.

### 1.1 Track A — 29-Task Census (Zero API Cost, Immediate)
- Fan out **5–6 parallel read-only subagents** across the 29 dev tasks (explicitly forbidden from touching `tests/` or graders).
- Each subagent writes `ple-harness/recon/tasks/<task-id>.md` (discipline, goal, file counts/types/sizes, superseded revisions, constraint locations/formats, unit systems, deliverable specs & grading type from `dev_set.yaml`, MCP servers, time limit, hardest challenge) and returns a ≤ 15-line summary.
- Aggregator subagent compiles `ple-harness/recon/task_census.md` with the 29-task table, splits, and **Top 10 Recurring Patterns**.

### 1.2 Track B — File-Family Tooling Probe (Zero API Cost, Parallel with Track A)
- Fan out **5 parallel subagents**, one per file family:
  - **DXF** (`ezdxf`)
  - **IFC** (`ifcopenshell`)
  - **PDF (text + scanned)** (`pymupdf` / `pdfplumber` + lightweight OCR check)
  - **XLSX** (`openpyxl`)
  - **Email / Docs** (`email`, `python-docx`, markdown/text)
- Each subagent writes a compact CLI dumper under `ple-harness/tools/parsers/`, benchmarks raw vs compact token counts (`tiktoken`), and records compressed wheel/install footprint toward the **2 GiB `/opt/harness` cap**.
- Aggregate into `ple-harness/recon/tooling.md`.

### 1.3 Decision Gate #1 — Approve Track C Subset & Spend
- Using `task_census.md`, propose a representative **~6-task dev subset** spanning all 4 disciplines (structural, civil, electrical, mechanical) and all 3 grading types (`checks`, `rubric`, `checks-judge`).
- Log exact model, judge setup, and worst-case dollar cap in `notes/DECISION_LOG.md` (`DEC-004`). **Wait for Dom's approval (and eligibility confirmation `DEC-003`) before any paid API call.**

### 1.4 Track C — Baseline Runs & 3× Noise Floor
- Run `minimal` and `plan-verify` starters on the approved subset with the cheapest approved model.
- Run **3× repeats** on the better starter to compute the empirical run-to-run standard error; set our ablation significance bar to ~2× SE of the mean.
- Log every run in `ple-harness/notes/EXPERIMENTS.md` and write `ple-harness/recon/baseline_results.md`.

### 1.5 Track D — Failure Taxonomy (Writeup Figure 3)
- Parallel subagents inspect trajectories of failed / low-scoring runs and tag every failure into the 11 standard categories (misread doc, superseded revision, wrong code clause, unit error, calc error, missed constraint, failed hard gate `G = 0`, missing/malformed deliverable, timeout/context, harness bug, other).
- Save counts, score-loss weights, and 2–3 concrete examples per category in `ple-harness/recon/failure_breakdown.md`.

### 1.6 Track E — Synthesis & `GAP_REPORT.md`
- Deliver `ple-harness/recon/GAP_REPORT.md`:
  1. Ranked score-loss breakdown (where the points actually are).
  2. Evidence scorecard for every major idea in `PLE_FINDINGS.md` (supported vs undercut).
  3. Ranked list of domain/engineering topics for Dom to study.
  4. 1-page proposed **Harness v1 architecture** + ablation order.
  5. Full cost model for 29-task runs and the 2-model cross-generalizability matrix.

**Decision Gate #2:** Dom reviews `GAP_REPORT.md` and approves the v1 design and build priorities (target: no later than ~Dec 12).

---

## Phase 2: Harness v1 Build — Verifiable Engineering Loop (Target: Dec 9–17)

**Objective:** Implement the core harness as clean, testable Python modules under `ple-harness/harness/`, enforcing engineering rigor in **code** rather than prompt prose. Every module below is subject to adjustment from `GAP_REPORT.md`.

| Module | File(s) | Core Responsibility | Key Design Rule |
|---|---|---|---|
| **Protocol & Server** | `serve.py`, `harness.py` | WebSocket server, shell/file/MCP tool bridge, graceful timeout watchdog | Binds `0.0.0.0:$PORT` < 120 s; guarantees early deliverable flush before timeout |
| **Phase State Machine** | `harness/state_machine.py` | Enforces `ingest → ledger → checks → plan → model_solve → early_deliver → verify_refine → final_deliver` | Short cached phase prompts; hard checklist gates between transitions |
| **File Ingestion & Revision Map** | `harness/ingestion.py`, `tools/parsers/` | One-time parse of workspace into cached compact JSON/text + revision timeline | Flags superseded vs governing documents; avoids re-reading raw files |
| **Constraint Ledger** | `harness/ledger.py` | Builds `ledger.json` (`id`, `source`, `revision`, `kind`, `value`, `units`) + file-coverage audit | Mandatory 2nd pass for missed constraints; every file mapped or marked "none" |
| **Deterministic Verifier & Skeptical Evaluator** | `harness/verifier.py` | Compiles numeric/unit (`pint`)/conservation checks to Python; runs separate skeptical LLM critic for rubric items | Never lets the generator self-grade; validated offline with **seeded faults** |
| **Parametric Model & Solver** | `harness/solver.py` | Agent authors `design_vars → checks → cost`; Python optimizes feasibility (`G = 1`) first, then `O'` | Zero LLM mental arithmetic; bracket/log → bisect/linear & `scipy` sensitivity sweep |
| **Delivery & Learning-Rate Controller** | `harness/delivery.py` | Writes valid rough deliverable early; scales edit scope by eval score | High score → parameter tweaks only; low score / stall → code-triggered redesign |

**Offline Verification Gate (Zero API Cost):**
- Build a generalized `pytest` suite (`tests/test_harness_*.py`) covering:
  - Parser accuracy on synthetic/hand-checked files
  - Superseded-revision resolution
  - `pint` unit conversion & dimensional mismatch traps
  - **Seeded-fault suite:** deliberately violate hard constraints on known-good toy engineering designs and verify the verifier catches 100% of faults
  - Free-reasoning-then-JSON action parsing
  - Container constraints: offline (`--network none`), 2 CPU / 4 GB RAM, read-only `/opt/harness` ≤ 2 GiB compressed, 120 s startup bind.

---

## Phase 3: Controlled Ablations & Cost-Pareto Optimization (Target: Dec 18–26)

**Objective:** Prove each component earns its keep above the 3× noise floor and push onto the Stage 2 score-vs-cost Pareto frontier.

1. **One-component-at-a-time ablations on the dev subset:**
   - Baseline (`minimal` / `plan-verify`) → `+ Ingestion & Revision Map` → `+ Constraint Ledger & Coverage Pass` → `+ Deterministic Verifier + Feasibility-First Solver` → `+ Separate Skeptical Evaluator` → `+ Early Deliverable & Learning-Rate Loop`.
   - Keep only changes that clear ~2× SE (or dramatically reduce cost at equal score). Log negative results in `notes/IDEA_LOG.md` (valuable for the 25-pt Insight rubric!).
2. **Input-token & caching optimization:**
   - Stabilize system/tool prefix for maximum cache hit rate (~1/20 input price).
   - Track component usage stats and prune dead prompts/tools.
   - Measure score vs compute scaling curve (tool calls / iterations / tokens) to find the optimal stopping plateau (feeds the 20-pt Efficiency rubric).
3. **Domain-generalized fixes:**
   - Every failure discovered on the dev set must produce a **generalized** check or skill improvement (never a task-specific branch).

---

## Phase 4: Full 29-Task Validation, Figures & Stage 1 Writeup (Target: Dec 27–Jan 4)

**Objective:** Produce reproducible, rule-compliant submission artifacts and a top-100-caliber 2,000-word Kaggle Writeup before **Jan 5, 2027, 3:59 PM PST**.

1. **Decision Gate #3 — Final Model Pair & Full Run Approval:**
   - Lock **Model A** (primary Stage 2 submission model in `submission.yaml`) and **Model B** (secondary model for cross-model generalizability) based on fixed competition pricing and subset efficiency.
2. **Full 29-task dev runs:**
   - Run finalized harness via `uv run python eval/run.py` on all 29 dev tasks for Model A and Model B.
   - Verify unpacked `artifacts/` meets all limits (≤ 512 MiB, ≤ 10k files, no LFS, no symlinks).
   - Run `kit check` and `kit artifacts`; confirm zero warnings and healthy repro margin (< 0.25 live variance risk).
3. **Generate required figures (`writeup/figures/`):**
   - **Figure 1:** Clean harness architecture & phase state machine diagram.
   - **Figure 2:** Score-vs-cost Pareto & compute-scaling curve across configs and models.
   - **Figure 3:** 29-task failure breakdown (baseline vs final harness).
   - Plus cover image.
4. **Write & audit the 2,000-word Kaggle Writeup (`writeup/OUTLINE.md`):**
   - Map directly to the 100-pt rubric: Insight & failure analysis (25), Engineering reasoning walkthrough vs licensed engineer (25), Cross-model generalizability (15), Efficiency & scaling (20), Clarity & visuals (15).
   - Verify header includes cover image, repo URL, 40-char commit SHA, headline result, and dev judge disclosure.
5. **Final freeze & submission:** Clean git tag, verify `LICENSE` + `submission.yaml`, submit to Kaggle before deadline.

---

## Immediate Next Actions (Once Approved)

If you say **Proceed**, I will immediately start **Phase 0 + Phase 1 (Tracks A & B)** — all **zero API cost**:
1. Clone `https://github.com/google-research/ple` into `ple/` (untouched, strict fair-play boundary) and generate `ple-harness/notes/repo_summary.md`.
2. Check Docker, Harbor, container limits, fixed model pricing, and local judge configuration.
3. Launch parallel subagents for **Track A (29-task census)** and **Track B (DXF/IFC/PDF/XLSX/email parser probe)**.
4. Stop at **Decision Gate #1** before spending any API budget.
