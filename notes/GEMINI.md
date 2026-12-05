# Notes & Experiment Logging Guide (`notes/GEMINI.md`)

Everything in `notes/` is the source of truth for engineering decisions, ablations, cost tracking, and the Stage 1 100-point Kaggle writeup.

> **Rule:** If it is not written down here, it didn't happen. Every entry must explain **why**.

---

## 1. Files & Update Cadence

| File | When to Update | Purpose |
|---|---|---|
| `DECISION_LOG.md` | Before or upon any non-trivial choice | Records date, context, options considered, recommendation, final choice, rationale, and who decided (Dom vs agent-proposed). |
| `IDEA_LOG.md` | Whenever an idea is proposed, promoted, tested, or cut | Tracks hypothesis, status (`keep`, `test`, `reduced`, `cut`, `unknown`), evidence/ablation result, and link to experiment IDs. |
| `EXPERIMENTS.md` | Immediately after **every single eval run** (no exceptions) | Append-only run table: becomes our ablation table and score-vs-cost Pareto figure. |
| `QUESTIONS.md` | Whenever a blocker or unknown surfaces or is resolved | Open questions, verification commands/owners, and verified answers. |
| `repo_summary.md` | During Setup (Phase 0) and on upstream updates | ≤ 10-line summaries of upstream `ple` docs (`README.md`, `docs/rules.md`, `eval/README.md`, `eval/dev_set.yaml`, `sample_submissions/`). |

---

## 2. Standard Schemas

### `EXPERIMENTS.md` Columns
```markdown
| Run ID | Date | Git SHA | Harness Config | Model | Judge | Tasks | Mean Score | Hard-Gate Pass % | Tokens In (Cached / Uncached) | Tokens Out | Cost ($) | Wall Time | Notes / Why |
```

### `DECISION_LOG.md` Entry Format
```markdown
### DEC-XXX: <Short Title>
- **Date:** YYYY-MM-DD
- **Status:** Proposed (Awaiting Dom) | Approved | Superseded
- **Options:**
  1. Option A — pros / cons
  2. Option B — pros / cons
- **Recommendation:** <Option + why>
- **Decision & Rationale:** <Filled once Dom decides>
```

---

## 3. Mapping Notes to the Stage 1 Writeup Rubric

Whenever a note reveals a clean finding, immediately add a bullet in `../writeup/OUTLINE.md` under the matching rubric section:
- **Insight & failure analysis (25 pts):** real dev failures, controlled ablations (`added X, A → B`), failed ideas
- **Engineering reasoning (25 pts):** walkthrough of one dev task vs licensed engineer workflow
- **Cross-model generalizability (15 pts):** ≥ 2 models on all 29 dev tasks (accuracy + token cost)
- **Efficiency & scaling (20 pts):** dev score vs compute (calls/tokens/runtime) and plateau analysis
- **Clarity & visuals (15 pts):** headline results, architecture diagram, score-vs-cost plot, failure breakdown (Figure 3)
