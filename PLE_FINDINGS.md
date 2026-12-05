# PLE Harness — Findings & Idea Log

*Compiled Dec 4, 2026. Reference doc for the Google "Agent Harness on Physical-Engineering's Last Exam" (PLE) Kaggle competition. Covers competition facts, evidence, every idea discussed (good, bad, and untested), and open questions.*

---

## 1. Competition facts (verified Dec 4)

| Item | Detail |
|---|---|
| Deadline | **Jan 5, 2027, 3:59 PM PST** (Kaggle Writeup + GitHub commit) |
| Prize | $400K: $250K / $100K / $50K |
| Eligibility | 18+ or age of majority in your jurisdiction, **unless** the sponsor agrees and gets parental/guardian consent. **Confirm before spending money.** |
| Stage 1 | 2,000-word Kaggle Writeup, 100-pt rubric, must pass `kit check` + `kit artifacts`. Top 100 → Stage 2. Pure qualification gate. |
| Stage 2 | Harness runs 3× on 56 hidden tasks (6 structural, 9 civil, 18 electrical, 23 mechanical). |
| Winning | Top 3 by **mean Stage 2 score** among systems on the **score-vs-cost Pareto frontier**. Minimum mean score 0.138. Highest scorer is always on the frontier, so cost mainly matters for 2nd/3rd. |
| Model | Commit ONE `google-cloud/<id>` model in `submission.yaml` (11 sponsored: Gemini 4 Carbon/Neon/Hydrogen/Argon, Gemini 3.8 Flash, Gemini 3.1 Pro, Gemma 4 26B, Claude Opus 5.5, gpt-oss 120B, GLM 5.2, Llama 4 Maverick). Free on the eval server only. |
| Pricing | Fixed for the competition (see "Model Pricing Clarification" discussion post). Cached input ≈ 1/20 the price of normal input. |
| Container | 2 CPU, 4 GB RAM, read-only `/opt/harness` (≤2 GiB compressed), writable 1 GB `/tmp` + `$HOME`, **6 h/task**, **no internet**. Build: debian:bookworm, 30 min timeout. Smoke test: serve binds `0.0.0.0:$PORT` within 120 s. |
| Protocol | Harness = WebSocket server in its own container. Evaluator sends prompt; harness uses a small JSON protocol to run shell, read/write files, call MCP tools; writes deliverables; ends with `done`. Some tasks provide local MCP servers (docs, spreadsheets, email, CAD). |
| Submissions | 3 scored submissions total (ple-bench rules). Eval takes ~1–3 days + queue. |
| Repo must contain | `submission.yaml`, `serve.py`, `harness.py`, MIT/Apache-2.0 LICENSE, unpacked `artifacts/` (≤512 MiB, ≤10k files, no LFS/symlinks) from `uv run python eval/run.py`. |
| Repro check | Organizers rerun a random dev sample live; flagged if live avg is >0.25 below your artifacts. |

**Banned:** hard-coding answers; detecting specific tasks and branching on them; reading your own `artifacts/` at run time; hand-made artifacts or artifacts from another harness/model; web search / external APIs; bypassing the egress proxy; inspecting graders; logging/sharing test-task content.

### Scoring formula (design/constraint tasks)
Per item: **s = 0.4·p + 0.6·G·O′**
- p = fraction of constraints met
- G = 1 only if **every** hard safety/feasibility constraint passes (else item capped at 0.4)
- O′ = normalized cost/performance improvement over a naive baseline

Other tasks: programmatic `checks`, an LLM `rubric` judge (Stage 2 judge = Claude Opus 5.5), or `checks-judge` (both).

### Stage 1 writeup rubric (100 pts)
| Criterion | Pts | What it wants |
|---|---|---|
| Insight & failure analysis | 25 | Real dev-set failures, controlled ablations ("added X, A→B"), failed ideas |
| Engineering reasoning | 25 | Walk one dev task; compare agent's path to a licensed engineer's workflow |
| Cross-model generalizability | 15 | ≥2 models on the 29 dev tasks; what helps all vs one; accuracy and token cost |
| Efficiency & scaling | 20 | Dev score vs compute (calls/tokens/runtime); where it plateaus |
| Clarity & visuals | 15 | Readable by a non-engineer ML researcher; headline near the top |

**Required figures:** (1) architecture diagram, (2) score-vs-cost plot, (3) failure breakdown on the 29 dev tasks. Plus a cover image, repo URL, 40-char commit SHA at the top.

---

## 2. Evidence that shapes the design

1. **Hard gates are the bottleneck.** The best agent (Opus 5.5 in Claude Code) meets 91% of constraints on average, but only 41.3% of items pass *every* hard gate. → Evaluator + constraint ledger is the main lever.
2. **Model ≫ harness for generic harnesses.** ~50-pt spread across models vs a median ~3-pt spread across harnesses (same model). Those were general-purpose coding harnesses; domain-specific verification is the untested headroom. → Pick the strongest model; win with verification.
3. **A verifier is worth a fortune.** A community study gave a cheap model (DeepSeek V4.1 Flash) access to the verifier code; an independent re-grade put it at ~0.81 on dev. Another competitor estimates its official score at ~17/100. Reading the real graders is banned → **rebuild the graders yourself from the dev folder.**
4. **Zero-score runs.** 23.2% of runs score 0%. Of those: 25.3% never produce a gradable deliverable, 4.3% hit time/context/crash, 70.4% produce files graded 0. → Write a rough deliverable early; never end empty.
5. **Cost is mostly input tokens.** Top config averaged 27M tokens and 63 min per task, $17.18/task. Higher cost ≠ higher score. → Savings come from prompt caching and small context, not from limiting output.
6. **Run-to-run noise is large per task** (avg three-run range 15.4 pts per task-harness pair). → Always measure over repeated runs.
7. **Structured output research:** forcing structure *before* reasoning hurts; performance recovers when free reasoning comes first and the structured action comes after.
8. **Multi-agent research:** Cognition: splitting work across agents scatters implicit decisions and loses context. Anthropic: planner → generator → evaluator works, and a *separate* evaluator is much easier to make skeptical than a self-critiquing generator.
9. **Industry practice:** firms like Thornton Tomasetti (CORE studio, Asterisk) and Arup do "optioneering": generate many options, evaluate them computationally, optimize.
10. **Task folders:** avg 61 files (PDFs, spreadsheets, emails, 2D CAD/DXF, 3D BIM/IFC, superseded revisions). DXF and IFC are text formats and parse directly with `ezdxf` / `ifcopenshell`.

---

## 3. Core thesis (current best direction)

> The dev folder holds the truth; the evaluator decides what "good" means. Extract every constraint into a traceable ledger, compile it into deterministic checks, get feasible first (G = 1), then optimize cost — with the process enforced in code, not in prompt wording.

### Proposed architecture (v0 sketch, untested)
1. **Extract:** parse every file → **constraint ledger** (ID, source file + revision, type: hard / goal / given / assumption, value + units). Coverage check: every file is mapped or marked "no constraints." Track which revision governs.
2. **Compile:** ledger → Python checks (pint units, closed-form calcs). LLM judge (rubric-based, skeptical) only for what can't be computed.
3. **Plan:** brainstorm 2–3 approaches → evaluator grades the *plan* (cheap) → commit.
4. **Model:** agent writes a **parametric Python model**: design variables → all checks → cost.
5. **Optimize:** solver searches variables (bracket/log then bisect/linear, or scipy). Feasibility first, then cost.
6. **Deliver early, refine:** write a rough deliverable ASAP, then improve it.
7. **Iterate with a "learning rate":** high score → parameter tweaks only; low score or stalled → allowed to change the approach.
8. **State machine in code:** understand → brainstorm → plan-eval → build → verify → deliver, with a short prompt per phase and a checklist gate between phases.

Agent count: one main engineer agent + one skeptical evaluator + optional read-only helpers for extraction. One agent owns the final design.

---

## 4. Idea log (every idea, with status)

Status key: ✅ keep · 🧪 test with an ablation · ⚠️ keep a reduced version · ❌ cut (reason given) · ❓ unknown

### Extraction & knowledge
| Idea | Status | Notes |
|---|---|---|
| Dev folder → constraint ledger with IDs, sources, units | ✅ | Core. Also provides traceability for the writeup. |
| Coverage check / second "missed constraints" pass | ✅ | Leader-only extraction is a single point of failure. |
| Revision tracking (which doc governs) | ✅ | Folders contain superseded revisions. |
| Diagrams/CAD → JSON/text; cache once | ✅ | DXF/IFC are already text; netlists/graphs/parametric scripts. |
| Convert files to images / images to descriptions | ⚠️ | Images only for scanned PDFs + occasional render to spot-check geometry. |
| Transform dev-folder data to infer hidden constraints (e.g. max component size from design trends) | 🧪 | Interesting; risk of inventing constraints. Mark as "assumption" in the ledger. |
| Dev folder → code that reproduces it, then a coding agent extends it | 🧪 | Overlaps with the parametric-model idea; leverages coding-tuned models. |
| Long "engineering ball-knowledge" system prompt | 🧪 | Your notes conflict (long vs lightest). Ablate: short cached core + discipline skill files loaded on demand. |
| Over-the-top detailed task description | 🧪 | Be specific about outputs, less so about reasoning. |
| Knowledge graph of engineering concepts; project tokens/activations onto it | ❌ | APIs don't expose activations; huge build cost. |

### Agent structure
| Idea | Status | Notes |
|---|---|---|
| Project leader: extract → constraints to eval → decompose → agent graph | ⚠️ | Keep the order; make it mostly harness code + one LLM step. |
| Skeptical evaluator, separate from worker | ✅ | Most important agent. |
| Brainstorm first, evaluate the plan before building | ✅ | Cheap, saves iterations. |
| 9-part reasoning process (problem statement → solution selection) | ⚠️ | Compress into the state-machine phases. |
| Specialist engineers (ME, CE, SE, EE, SWE) | 🧪 | Cheap (prompt + skill subset). Most tasks are single-discipline; spawn as few as possible. |
| Architect + Analyzer agents | 🧪 | Analyzer ≈ evaluator; architect ≈ planner. Merge unless ablation says otherwise. |
| Communicator agent relaying between engineers | ❌ | Bottleneck + lossy. Replaced by a shared structured state file. |
| JSON files for agent communication | ✅ | Fixed schemas. |
| Parallel agents writing to a shared folder | ⚠️ | Conflicting hidden decisions. One owner of the design. |
| Senior watches junior's reasoning live | ❌ | ~2× tokens. Use checkpoint reviews instead. |
| Creative agent + realist agent | ⚠️ | Fold into the brainstorm → plan-eval phase. |
| 1–2 agent minimal setup (worker + eval) | ✅ | Likely the cost-efficient baseline. Your notes already lean here. |
| Diffusion-style agent layers denoising "engineering noise" | ❌ | Pays tokens to remove junk you added. Draft → critique → revise is the working version. |
| Quantum-circuit encoding of the task | ❌ | No mechanism for it to help. |
| Paying agents / raises based on output | ❌ | Gimmick; no evidence. |

### Harness configuration
| Idea | Status | Notes |
|---|---|---|
| State machine in code for deterministic behavior | ✅ | Words can't force determinism; code can. |
| "Learning rate" scaled by eval score | ✅ | Matches the feasibility-then-optimize structure. |
| Self-configuring harness from ~300 components | ❌ / ⚠️ | Unmeasurable, hard to justify. Reduced: 3–4 templates chosen by discipline. **Never branch on specific tasks** (banned). |
| Watcher agent that rewrites the harness mid-run | ⚠️ | Replace with pre-written escalation rules (stall N iterations → redesign mode). |
| Component usage stats → prune low-impact components | ✅ | Log usage + score delta per component. |
| 8 configs, one per model | ❌ | Stage 2 uses one model. Writeup needs ≥2 for comparison. |
| Model-dependent workflows by cost | ❌ | Only one model is scored. |
| Auto prompt-optimizer reading agent outputs | ⚠️ | Offline on the dev set only; watch overfitting to 29 tasks. |
| Embed extra ML models in the harness | ❓ | Check rules; low expected value. |

### Output control
| Idea | Status | Notes |
|---|---|---|
| Restrict output to a fixed token vocabulary mapped to actions | ⚠️ | Achieved by fixed JSON action schemas. Let the model reason freely first. Saves little cost (cost is input). |
| Funnel outputs into an "embedding-space direction" via prompting | ❌ | Prompts can't constrain embedding regions; restricting tokens hurts reasoning. Kept here as a curiosity. |
| Translator agent for restricted tokens | ❌ | Unnecessary with JSON schemas. |

### Tools & skills
| Idea | Status | Notes |
|---|---|---|
| Strong data-reading skills (CAD, drawings, spreadsheets) first | ✅ | Score against hand-made ground truth (10–20 files). |
| Model writes Python for all math; never mental arithmetic | ✅ | sympy, scipy, pint. |
| CAD/diagram generation through code | ✅ | ezdxf, ifcopenshell, openpyxl, python-docx. |
| Evaluator sanity tool (units, conservation, physical ranges) | ✅ | |
| Sensitivity study (dad's process) + log-then-linear search | ✅ | Implement as a solver tool, not LLM steps. |
| Trade-off table (3 options, weighted) | ✅ | Part of the brainstorm phase. |
| Use task-provided MCP servers | ✅ | Some tasks ship docs/spreadsheet/email/CAD MCPs. |
| Reverse-engineer Ansys / CFD / FEM simulators | ❌ | Won't fit 2 CPU / 4 GB / 6 h. Use closed-form + light libs. |
| FreeCAD MCP | ❓ | Likely too heavy for the 2 GiB harness cap. |
| requests / httpx / cURL / Playwright | ❌ | No internet in the container. |
| Grok continuously scraping other harnesses | ❌ | Dev-set failures teach more. |
| Terminal UI for the harness | ❌ | Harness is a WebSocket server; no UI needed. |

### Simulator / evaluator validation
| Idea | Status | Notes |
|---|---|---|
| Use the simulator to test design tools and vice versa | ✅ | Needs an outside anchor or both can be wrong together. |
| Validate sim on known-answer problems first | ✅ | |
| Seeded faults (break good designs on purpose; sim must catch all) | ✅ | Most important evaluator test. |
| Tie-break disagreements with hand calcs | ✅ | |

---

## 5. Process plan (from your notes, corrected)

1. Primitive harness on the 29 dev tasks → baseline + failure log. *(Starter spec covers this.)*
2. Classify failures; fix the weakest area first.
3. Write generalized tests from first-run failures (not task-specific).
4. Build v2 (ledger → checks → feasibility-first loop).
5. Iterate. **Noise threshold:** NOT 0.15 (bigger than the whole harness effect). Run baseline 3×, use ~2× the std of the mean.
6. Test remaining ideas as ablations.
7. Claude synthesizes results, figures, stats; you write; Claude critiques the draft against the decision log.

**Budget warning:** a full 29-task run on Opus-class models can cost ~$500 (at $17/task), plus judge calls for rubric tasks. Iterate on a cheap model or locally (Gemma 4 26B on your 2 GPUs, ~20 GB VRAM, quantized), and use task subsets.

**Timeline:** cap pure thinking at ~1 week. Build starts no later than ~Dec 12. Leave the final week for runs, figures, and writing.

---

## 6. Open questions
- Are you eligible (age rule / sponsor consent)?
- Which target model? Leading candidates: Claude Opus 5.5 or Gemini 4 Argon (check fixed pricing for cost).
- Can Gemma 4 26B run locally at usable speed on 12 GB + 8 GB?
- Harness container's own CPU/RAM limits (separate from the task container)?
- Exact local judge setup and cost for rubric tasks?
- What do the dev task folders actually look like? (Answered by the baseline spec.)
- How does your dad's sensitivity-study doc map onto the phases?

## 7. Sources
- Kaggle overview & rules: https://www.kaggle.com/competitions/physical-engineerings-last-exam
- Repo (kit, eval, starters, rules): https://github.com/google-research/ple
- Paper: https://arxiv.org/abs/2610.30537
- Google announcement: https://cloud.google.com/blog/products/ai-machine-learning/introducing-physical-engineerings-last-exam-for-agents/
- Community dev-task study (verifier-visible): https://github.com/oxunjonuz/aiodam-ple-29-task-study
- Anthropic, harness design: https://anthropic.com/engineering/harness-design-long-running-apps
- Anthropic, long-running agents: https://anthropic.com/engineering/effective-harnesses-for-long-running-agents
- Cognition, Don't Build Multi-Agents: https://cognition.ai/blog/dont-build-multi-agents
- Structured output & reasoning: https://arxiv.org/abs/2408.02442 ; https://arxiv.org/abs/2606.09410
