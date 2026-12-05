# PLE Harness — Baseline Recon Spec (for Claude Code)

**Owner:** Dom · **Written:** Dec 4, 2026 · **Competition deadline:** Jan 5, 2027
**Companion doc:** `PLE_FINDINGS.md` (competition facts, scoring, evidence, full idea log). Read it first.

---

## 0. Purpose

This is a **recon sprint, not the real build.** The goal is to learn, as fast as possible, what the terrain looks like and where my knowledge gaps are, so I can lock a design within ~1 week.

By the end I want to know:
1. What the 29 dev task folders actually contain (file types, sizes, revisions, how constraints are written, deliverable formats, grading type).
2. What a primitive harness scores, and **why it fails**, task by task.
3. Where tokens, time and money go.
4. What I don't know yet (a ranked list of gaps to study).

Speed beats polish. Throwaway code is fine. Documentation is not optional.

---

## 1. Hard rules (do not break)

- **Fair play:** never open or read grader code (`tests/`, verifier scripts, reference deliverables). Use only scores/results from `eval/run.py` output (`results.json`, `export.json`). Never hard-code answers or branch on specific task IDs. No web access from inside the harness.
- **Money:** ask me before any run that calls a paid API. Default to the cheapest option (local model or a cheap model) and to task **subsets**. Log the cost of every run.
- **Decisions are mine:** propose, don't decide. Put every choice in the decision log with options + your recommendation, and wait for me on anything non-trivial.
- **Document everything** (section 5). If it's not written down, it didn't happen.

---

## 2. Setup (do this first, fast)

1. Clone `https://github.com/google-research/ple`. Read `README.md`, `docs/rules.md`, `eval/README.md`, `eval/dev_set.yaml`, and the `sample_submissions/` READMEs. Summarize each in ≤10 lines into `notes/repo_summary.md`.
2. Check prerequisites: Docker (~10 GB free), `uv`, Harbor 0.20.0 + `websockets`, Hugging Face read access. I'm on Windows + WSL2 with an RTX 5070 (12 GB) + RTX 5060 (8 GB), 16 GB RAM. Report anything missing with the exact fix.
3. Make my own repo `ple-harness/` with the layout in section 5. Use a copy of a starter entry; leave the cloned repo untouched.
4. **Local model check:** can Gemma 4 26B (a sponsored model) run locally across both GPUs, quantized, via llama.cpp or vLLM with an OpenAI-compatible endpoint? Report tokens/sec and whether it's usable. If not, list the cheapest paid alternative and what a 29-task run would cost.
5. **Judge:** figure out the cheapest valid local judge setup (`JUDGE_*` env vars) for rubric tasks. Remember the writeup must state which judge we used.

---

## 3. Recon work, run with parallel subagents

Use subagents aggressively. Each one writes its output to a file in `recon/` and returns a ≤15-line summary. Run independent tracks in parallel.

### Track A: Task census (no model calls, run immediately)
Split the 29 dev tasks across ~4–6 subagents. For each task, write `recon/tasks/<task-id>.md` containing:
- Discipline and a one-line goal (from the prompt)
- File inventory: count by type (pdf, xlsx, dxf, ifc, email, docx, images…), total size, superseded revisions present?
- Where constraints live (prompt vs which files) and how they're expressed (tables, prose, code clauses, drawing callouts)
- Units systems seen
- Deliverable(s): path and format (from `dev_set.yaml`)
- Grading type: `checks` / `rubric` / `checks-judge` (from `dev_set.yaml` only — not from grader code)
- MCP servers provided, if any
- Time limit
- **Hardest part for an agent**, in your judgment (one line)

Then one subagent aggregates everything into `recon/task_census.md`: a table of all 29 tasks plus totals (file types, deliverable formats, grading-type split, discipline split) and the **top 10 recurring patterns** (e.g. "constraints hidden in email threads", "DXF layer names carry meaning").

### Track B: Tooling probe (no model calls, parallel with A)
One subagent per file family (DXF, IFC, PDF incl. scanned, XLSX, email). For each:
- Which Python library parses it best in a 2 CPU / 4 GB container (ezdxf, ifcopenshell, pdfplumber/pymupdf, openpyxl, etc.)
- A tiny script that dumps a real dev file to compact text/JSON
- Token count of raw vs compact dump (tiktoken estimate is fine)
- Install size (must fit `/opt/harness` ≤2 GiB compressed)

Output: `recon/tooling.md` with a recommendation table + `tools/parsers/` scripts.

### Track C: Baseline runs (needs model access — ask me first)
1. Run the `minimal` and `plan-verify` starters on a **subset of ~6 tasks** (mix of disciplines and grading types; propose the subset from Track A) with the cheapest model.
2. If cheap enough, run the better one on all 29 tasks.
3. Repeat one config **3×** on the subset to measure run-to-run noise.
4. Log per task: score, tokens in/out (cached vs not), wall time, cost, number of tool calls, whether a deliverable was produced, how it ended (done / error / timeout).

Output: `recon/baseline_results.md` + raw `results.json` copies in `runs/`.

### Track D: Failure analysis (after C)
Subagents read the trajectories (reasoning + tool calls) of failed or low-scoring tasks. Classify each failure into:
- Misread a document / drawing callout
- Used a superseded revision or wrong governing doc
- Wrong code clause / standard
- Unit error
- Calculation error
- Missed a constraint entirely
- Passed most constraints but failed a hard gate
- Deliverable missing / wrong format / wrong path
- Stopped early / ran out of time or context
- Harness-caused (bad tool, protocol error, loop too long/short)
- Other (describe)

Output: `recon/failure_breakdown.md` with counts + 2–3 concrete examples per category. **This becomes writeup Figure 3**, so keep it clean.

### Track E: Gap report (last)
Synthesize A–D into `recon/GAP_REPORT.md`:
1. **Where the points are:** which failure categories cost the most score.
2. **Ideas from `PLE_FINDINGS.md` that the data supports or undercuts.** Call it either way, with evidence.
3. **What I need to learn**, ranked by impact (e.g. "IFC geometry basics", "how NEC tables are structured", "MCP tool design", "pint/units in checks").
4. **Proposed v1 design**, 1 page: phases, tools, evaluator approach, what to ablate first. Proposal only; I decide.
5. **Cost model:** projected cost of a full dev run and of the full ablation plan for 2 models.

---

## 4. Suggested order (target: 3–4 days)

| Day | Work |
|---|---|
| 1 | Setup (section 2) + launch Tracks A and B in parallel |
| 2 | Finish A/B; local model + judge working; propose Track C subset → I approve |
| 3 | Track C runs (+3× noise runs); start Track D as results land |
| 4 | Track D + E; walk me through the gap report |

---

## 5. Documentation (required from minute one)

```
ple-harness/
  CLAUDE.md                # points to these docs; rules from section 1
  PLE_FINDINGS.md          # companion doc (copy it in)
  PLE_BASELINE_SPEC.md     # this file
  notes/
    DECISION_LOG.md        # every decision: date, options, choice, why, who decided
    IDEA_LOG.md            # ideas tried or proposed: hypothesis, result, keep/cut
    EXPERIMENTS.md         # one row per run: id, date, config, model, tasks, score, tokens, cost, time, git SHA
    QUESTIONS.md           # open questions + answers when found
    repo_summary.md
  recon/                   # all Track A–E outputs
  tools/parsers/
  runs/                    # raw outputs (gitignored if large)
  writeup/
    OUTLINE.md             # map findings to the 5 rubric criteria as we go
    figures/
```

- Append to `EXPERIMENTS.md` after **every** run, with no exceptions. This becomes the ablation table and the score-vs-cost plot.
- Every entry says *why*. The writeup must justify every component.
- `writeup/OUTLINE.md`: as findings come in, file them under the 5 rubric headings (insight/failures 25, engineering reasoning 25, cross-model 15, efficiency 20, clarity 15).

---

## 6. Where this is heading (context, don't build yet)

Current best direction (see `PLE_FINDINGS.md` section 3): a constraint ledger extracted from the task folder → deterministic checks + a skeptical LLM evaluator → brainstorm and plan-eval → a parametric Python model of the design → a solver that gets feasible first and then optimizes cost → write a deliverable early, refine with a score-scaled "learning rate" → all enforced by a phase state machine in code. Recon should test whether the data supports this.

---

## 7. Definition of done

- [ ] All 29 task notes + census table
- [ ] Parser recommendations + working dump scripts
- [ ] Local model + judge status known
- [ ] Baseline scores on a subset (and ideally all 29), with 3× noise estimate
- [ ] Failure breakdown with examples
- [ ] Gap report with ranked learning list and v1 proposal
- [ ] Logs complete: decisions, ideas, experiments, questions
