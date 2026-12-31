# Plan: equation_discovery

Upload a table of measurements and get back readable candidate equations, a complexity vs accuracy plot, and a report on how far to trust each one.

**Why it's different:** "upload CSV, run PySR, plot Pareto" already exists, and so does seeding PySR from a neural model (Flash-ANSR). Ours stands on per-equation trust reports (extrapolation, bootstrap intervals, seed stability), a units-first workflow, and an honest comparison of PySR, our own neural model, and the two combined.

## Decisions already made
- Engines: PySR, plus our own transformer that proposes equations. gplearn is the fallback when Julia is missing.
- Streamlit on port 8502, env `ceo_stim`, everything local.
- **Three separate processes:** UI, PySR worker, neural inference. torch and Julia never share a process, because that can crash it.
- **Strings passed to PySR are Julia code.** Guesses, losses, templates and operators come only from our own token trees or developer presets. No free-text box for them, ever.
- User-typed equations go through our own whitelist parser. Never `eval`, `sympify` or `parse_expr`.
- The neural model probably won't beat PySR. We publish whatever the comparison shows.

## Layout
```
src/eqdisc/
  schemas.py        Dataset, SearchConfig, Candidate, RunResult
  expr.py           expression tree: prefix tokens, infix, NumPy eval, SymPy, LaTeX, Python export
  parser.py         whitelist parser for user-typed equations
  data.py           CSV/npy validation, train / held-out / extrapolation split
  demos.py          physics generators with known answers
  engines/          base.py  pysr_worker.py  pysr_client.py  gplearn_engine.py  neural_engine.py
  trust.py          extrapolation, residuals, bootstrap, seed stability, units badge
  recovery.py       numeric and symbolic recovery (SymPy in a child process with a timeout)
  neural/           tokenizer.py  generator.py  model.py  refine.py  decode.py
  bundle.py         reproducible run export
  ui.py  cli.py
training/           make_pool.py, train.py (--smoke, --benchmark), evaluate.py
benchmarks/         demo suite, SRSD-easy, engine comparison
tests/
```

## Core interface (S01 writes this before any subagent starts)
```python
class Engine(Protocol):
    def start(self, data: Dataset, cfg: SearchConfig) -> RunHandle: ...
class RunHandle(Protocol):
    def poll(self) -> RunStatus          # state, progress, current front
    def cancel(self) -> None
    def result(self) -> RunResult        # list[Candidate], versions, seed, timing
class Candidate(BaseModel):
    expr: Expr; complexity: int; loss: float; source: Literal["pysr","neural","hybrid","gplearn"]
```

## Sessions
Each session is one Claude context: start fresh, finish with a handoff, leave the app working.

### S01 Foundation and the PySR worker
- Lead: `schemas`, `expr` (round-trip tests between every format), then `engines/base` and the PySR worker. It is a long-lived subprocess with JSON jobs, a hard timeout and kill, and a poller that survives half-written `hall_of_fame.csv` files. `juliacall` stays below 0.9.37.
- **Subagent A:** `data.py`, `demos.py` + tests. Column names become `x0..xN` internally.
- **Subagent B:** `parser.py` + hostile-input tests (attribute access, calls, `9**9**9`, huge strings).
- Exit gate: the CLI recovers kinetic energy and the pendulum. Cancel works. A killed worker restarts.

### S02 App (this is the MVP)
- Lead: `ui.py` flow: data, variables and units, search preset, live run, results.
- **Subagent A:** interactive Pareto plot, fit and residual plots, equation cards.
- **Subagent B:** `gplearn_engine.py`, LaTeX and Python export, precomputed demo bundles so the app opens instantly without Julia.
- Exit gate: three demos work from click to exported equation. README quickstart works from a clean clone. **Shippable from here on.**

### S03 Trust report and units
- **Subagent A:** `trust.py`: extrapolation slab, bootstrap constant intervals, seed stability.
- **Subagent B:** `recovery.py` and the benchmark runner for the 7 demos at 0, 1 and 5% noise.
- Lead: units in the form, dimensional badge, trust panel in the UI.
- Exit gate: one command regenerates the recovery table. SymPy timeouts are recorded as "unknown", not "false".

### S04 Audit round 1
- **Subagent A (`code-reviewer`):** numerical correctness, splits, recovery scoring, unit handling.
- **Subagent B (`code-reviewer`):** code-execution paths, worker lifecycle, resource limits, CSV handling.
- Lead: verify findings, fix, add a regression test for each.

### S05 Neural model: data and architecture
- Lead: `tokenizer.py` and the batch format, then review.
- **Subagent A:** `generator.py` and `make_pool.py`: random trees, filtering, SimpliPy canonical form, dedupe by value hash, removal of every demo/Feynman/SRSD skeleton.
- **Subagent B:** `model.py`: 32-bit IEEE inputs, 3 induced-attention encoder blocks, 32 seeds, 6 decoder layers, d=256, about 10M parameters. Shape, masking and permutation-invariance tests.
- Exit gate: the tiny config overfits one batch.

### S06 Neural model: training and decoding
- **Subagent A:** `train.py`: bf16, batch 256, warmup + cosine, checkpoint every 15 minutes, resume, `--benchmark` (1000 steps), Windows `spawn`-safe data loading.
- **Subagent B:** `decode.py`, `refine.py`: grammar-constrained sampling, BFGS constant fitting, ranking on held-out error.
- Lead: `TRAINING.md`. RTX 5070 trains; RTX 5060 runs evaluation or one ablation. No multi-card training.
- Exit gate: `--smoke` trains, checkpoints, resumes and decodes on the Mac.

### S07 Hybrid and engine comparison
- **Subagent A:** token tree to PySR `guesses`, using only the job's operators, with a real round-trip test for every token.
- **Subagent B:** equal-time comparison of PySR, neural and hybrid over several seeds, with recovery-vs-time curves.
- Lead: overlay the fronts in the UI, marked by source.
- Until the real checkpoint exists, results are labelled "untrained / smoke model".

### S08+ Expand and audit loop
Alternate until usage runs out or the box frees up: one expansion session (two items, one per subagent), then one audit session. In order:
1. "Test my equation": type a formula and compare it with the discovered front
2. Reproducible run bundle (data hash, config, seed, versions, front)
3. SRSD-easy benchmark
4. "Which experiment next?": where the top candidates disagree most
5. Known-structure presets using PySR templates
6. ODE discovery tab with PySINDy
7. Optional LLM commentary, off by default, never changes a score
8. PyOperon baseline (Mac only)

### Final session: polish
README with a demo GIF, benchmark tables, ship checklist, GitHub topics, a row in the `vibe-projects` index (Dom's OK needed, it's another branch).

## If time runs short, cut in this order
LLM commentary, next experiment, ODE tab, PyOperon, second-card ablation, SRSD, templates, neural engine in the UI (keep its code, tests and training script).
**Never cut:** worker isolation, Pareto plot, safe parsing, three demos, tests, README.

## Main risks
| Risk | Response |
|---|---|
| Julia is slow to start or crashes | Worker isolation, gplearn fallback, precomputed demos |
| 8 GB of RAM | One search at a time, 4 Julia threads, never train during a search |
| Neural model ends up weak | Benchmark throughput first; publish the honest comparison |
| Data generation starves the GPU | Pre-generated skeleton pool, measured by `--benchmark` |
| Code execution through equation strings | Rules above, hostile-input tests, audited in S04 |

## Ship checklist
- [ ] Quickstart works from a clean clone, with and without Julia
- [ ] Fast and slow tests pass, ruff clean
- [ ] Recovery table generated by script, failures included
- [ ] Demo GIF shows a real run
- [ ] No GPL code, unlicensed datasets, weights or `julia_env` in git
- [ ] Topics: `symbolic-regression`, `pysr`, `equation-discovery`, `scientific-machine-learning`, `transformers`, `streamlit`
