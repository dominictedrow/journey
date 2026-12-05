# Idea Log

Tracks hypotheses from `PLE_FINDINGS.md` and new ideas generated during recon and iteration. Every promoted idea must be tested against our measured 3× baseline noise floor.

Status key: `keep` · `test` · `reduced` · `cut` · `unknown`

| ID | Category | Idea / Hypothesis | Status | Evidence / Experiment IDs | Decision & Why |
|---|---|---|---|---|---|
| IDEA-001 | Extraction | Parse every input file into a traceable `ledger.json` (ID, source, revision, hard/goal/given/assumption, value, units) + coverage check | `keep` | Pending Track A/D | Core thesis: hard gates (`G = 1`) are the main bottleneck |
| IDEA-002 | Extraction | Explicit revision tracking (identify governing document over superseded revisions) | `keep` | Pending Track A | Task folders avg 61 files and include superseded revisions |
| IDEA-003 | Extraction | Pre-parse DXF/IFC/XLSX/PDF/DOCX/Email into compact cached JSON/text once | `keep` | Track B synthetic benchmark (`recon/tooling.md`): 184,093 → 21,448 tokens (8.6× reduction, 22.1× on DXF, 17.0× on PDF), 1.32 s total, 339.9 MB unpacked | Validated on synthetic fixtures; re-verify on real dev files once `HF_TOKEN` downloads `.ple_tasks_safe` |
| IDEA-004 | Verification | Compile numeric/unit constraints from ledger into deterministic Python checks (`pint`/`scipy`/`sympy`) | `keep` | Pending v1 ablation | Deterministic checks avoid LLM arithmetic & self-eval blind spots |
| IDEA-005 | Verification | Separate skeptical LLM evaluator for non-computable rubric items; validate with seeded faults | `keep` | Pending v1 ablation | External skeptical critic outperforms self-critique |
| IDEA-006 | Planning | Brainstorm 2–3 approaches → cheap evaluator grades plan before building | `keep` | Pending v1 ablation | Avoids committing to infeasible architecture early |
| IDEA-007 | Modeling | Parametric Python model (`design_vars → checks → cost`) + feasibility-first (`G = 1`), then cost optimization (`O'`) | `keep` | Pending v1 ablation | Directly matches `s = 0.4·p + 0.6·G·O'` scoring structure |
| IDEA-008 | Delivery | Write rough valid deliverable early; refine with score-scaled "learning rate" | `keep` | Pending Track D | 25.3% of zero-score runs never produce a gradable deliverable |
| IDEA-009 | Control | Deterministic phase state machine enforced in code (short phase prompts + checklist gates) | `keep` | Pending v1 ablation | Code enforces process reliably; short prompts save input tokens |
| IDEA-010 | Control | Free reasoning before structured JSON action output | `keep` | Literature (`PLE_FINDINGS.md` §2.7) | Forcing structure before reasoning degrades accuracy |
| IDEA-011 | Extraction | Infer hidden constraints from dev-folder trends (tagged `assumption` in ledger) | `test` | Pending Track A/D | Risk of hallucinating false constraints; needs ablation |
| IDEA-012 | Prompting | Short cached core prompt + on-demand discipline skill files vs long engineering prompt | `test` | Pending v1 ablation | Input tokens dominate cost; caching favors stable prefix |
| IDEA-013 | Agents | Specialist discipline prompts (ME/CE/SE/EE) vs single generalist engineer | `test` | Pending Track A/D | Most tasks are single-discipline; keep topology minimal |
| IDEA-014 | Agents | Communicator relay agent / senior watching junior live / diffusion denoising / paying agents | `cut` | `PLE_FINDINGS.md` §4 | Extra token cost, lossy context, no evidence of gain |
| IDEA-015 | Tools | Heavy FEM/CFD reverse-engineering or web scraping inside harness | `cut` | `PLE_FINDINGS.md` §4 | Violates 2 CPU / 4 GB / no-internet container constraints |
