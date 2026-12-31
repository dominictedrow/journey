# Plan: paper_agent

Drop in a scientific PDF or arXiv link. Get an X thread (6-10 posts), a LinkedIn post and a short summary, where every factual sentence links to the exact place in the paper that supports it.

**Why it's different:** general chatbots write threads you can't check. Here, code (not a model) verifies every quote and number, unsupported sentences are removed and shown with the reason, and the repo publishes its own faithfulness results.

## Decisions already made
- Plain Python pipeline with thin Streamlit (port 8503) and CLI layers over one `run()` function. No LangGraph.
- Swappable backends. `claude -p` is for Dom's own local use. **Public users default to their own API key.** Never host the CLI backend and never accept someone else's login.
- PDF is the one main path, also for arXiv links. Extraction uses `pypdfium2`. **No PyMuPDF**: its AGPL licence would bind the whole repo.
- Grounding is a sentence ID plus a word-for-word quote, checked in our code. Never trust a page number or offset from the model.
- One repair round at most, then the sentence is dropped. The app never posts anything.

## Pipeline
```
ingest -> extract text + char map -> sentences with IDs (p3.s12)
 -> LLM 1: claims {text, sentence_ids, quote, type}
 -> code: verify quotes
 -> LLM 2: write from verified claims only, each sentence lists claim IDs
 -> code: IDs, numbers, hedges, lengths  (+ optional local verifier)
 -> LLM 3: repair flagged sentences once -> check again -> drop
 -> UI with highlighted evidence, export
```

## Layout
```
src/paper_agent/
  schemas.py        Document, Sentence, Claim, Post, Draft, GateResult, RunResult
  ingest.py         arXiv id/URL or file, cache, rate limit, licence lookup
  extract.py        pypdfium2 text, char map, reference removal, hidden-text flags
  normalize.py      ligatures, hyphens, quotes, index map back to raw text
  ground.py         exact then fuzzy quote matching, boxes for highlights
  backends/         base.py  claude_cli.py  anthropic_api.py  fake.py
  prompts/          claims.md  write.md  repair.md
  gates.py          citation IDs, numbers and units, hedge/causal/direction checks
  platforms.py      X weighted counter, LinkedIn limits
  verifier.py       optional local model, lazy-loaded
  pipeline.py       run()
  export.py         Markdown, text, JSON, evidence sheet
  ui.py  cli.py
eval/               corpus manifest, gold claims, perturbations, metrics, ablation
training/           optional small verifier
tests/              recorded LLM outputs; no login or key needed
```

## Core interface (S01 writes this before any subagent starts)
```python
class Backend(Protocol):
    def generate(self, system: str, prompt: str, schema: type[T]) -> tuple[T, Usage]: ...
def extract(path: Path) -> Document
def verify_claim(doc: Document, claim: Claim) -> GroundedClaim | Rejection
def check(draft: Draft, claims: list[GroundedClaim]) -> list[GateResult]
def run(source: str, backend: Backend, opts: Options) -> RunResult
```

## Sessions
Each session is one Claude context: start fresh, finish with a handoff, leave the app working.

### S01 Extraction and grounding (the riskiest part, so it goes first)
- Lead: `schemas`, `extract`, `normalize`, `ground`. Test on the five CC BY demo papers in RESEARCH.md. Prove one quote maps back to boxes on the page image.
- **Subagent A:** `ingest.py` + tests: arXiv IDs and URLs, one request per 3 s, cache, licence through OAI-PMH, clear message for scanned PDFs.
- **Subagent B:** `backends/` (`claude_cli`, `anthropic_api`, `fake`) + tests with a stub executable, covering timeout, bad JSON, missing output and usage limit.
- Exit gate: on at least 4 of the 5 papers, 95% of sampled body sentences are found again by the quote matcher. Record the real number.

### S02 Pipeline, app and CLI (this is the MVP)
- Lead: prompts and `pipeline.py`.
- **Subagent A:** `gates.py`, `platforms.py` + tests: numbers, percent vs points, lost hedges, X weighted counting.
- **Subagent B:** `ui.py`, `cli.py`, `export.py`: a post, its evidence and the highlighted page side by side, plus a "removed and why" panel.
- Exit gate: one real arXiv paper goes from link to thread with zero unverified citations. README shows that real output. **Shippable from here on.**

### S03 Benchmark
- **Subagent A:** corpus manifest (IDs and hashes, papers fetched at run time) and about 200 deterministic perturbations: changed numbers, negation, swapped direction, removed hedges.
- **Subagent B:** metrics and ablation runner with cached outputs: single prompt, + grounding, + number check, + repair.
- Lead: gold claims with sentence IDs, results table including failures.
- Label gold claims as AI-drafted until Dom has checked them. Precision that a human should judge isn't reported as human-judged.
- Exit gate: one command regenerates the table from cache without any LLM calls.

### S04 Audit round 1
- **Subagent A (`code-reviewer`):** grounding, number logic, ways an unsupported claim could slip through.
- **Subagent B (`code-reviewer`):** prompt injection, subprocess handling, URL fetching, leaks of local config or keys.
- Lead: three attack PDFs (white, tiny and off-page text), fix findings, add a regression test for each.

### S05 Local verifier and controls
- **Subagent A:** `verifier.py` with `lytang/MiniCheck-Flan-T5-Large`, threshold tuned on the benchmark, lighter fallback. Never `pip install minicheck` (unrelated package).
- **Subagent B:** tone and audience controls, regenerate one post, manual edits that are checked again.
- Exit gate: the ablation table gains a verifier row, and the feature stays off by default if it doesn't help.

### S06 Training pipeline, ready for the Windows box
- **Subagent A:** data: perturbations of CC BY paper sentences plus a licensed claim dataset, split by paper. No SciFact (non-commercial).
- **Subagent B:** `train_verifier.py`: ModernBERT-base, bf16, resume, `--smoke`. Main run on the RTX 5070, sweep on the RTX 5060.
- Lead: `TRAINING.md`, export into `verifier.py`.
- Exit gate: `--smoke` trains, checkpoints, resumes and exports on the Mac.

### S07+ Expand and audit loop
Alternate until usage runs out or the box frees up: one expansion session (two items, one per subagent), then one audit session. In order:
1. Evidence sheet export (claim, quote, page) for co-authors
2. Figure awareness: captions, and figure reuse only for CC BY/CC0 papers
3. arXiv HTML parser for better equations
4. Batch mode for several papers
5. Newsletter and lay-summary formats
6. Typefully drafts (never auto-publish)
7. House-style profiles
8. Second API provider

### Final session: polish
README with a real before/after, demo recording, ship checklist, GitHub topics, a row in the `vibe-projects` index (Dom's OK needed, it's another branch).

## Already tested on this Mac (2026-12-31)
- `claude -p --safe-mode --tools "" --system-prompt ... --output-format json --json-schema ...` returns a valid `structured_output`. It used 2 turns, so don't set `--max-turns 1`.
- pypdfium2 reads two-column text in the right order on arXiv 2501.17887. It also **drops hyphens at line ends** ("visionlanguage") and mixes figure labels into the text. `normalize.py` must compare without hyphens and spaces, and `extract.py` should filter figure text.

## If time runs short, cut in this order
Training, Typefully, HTML parser, figures, tone controls, second provider, repair round, local verifier.
**Never cut:** quote verification, number check, highlighted evidence, one real README example.

## Main risks
| Risk | Response |
|---|---|
| Messy extraction breaks quote matching | S01 measures it before anything is built on top |
| A real quote attached to an overstated claim | Hedge, direction and causal checks, then the verifier |
| CLI flags change (`--bare` may become the default) | Backend tests, API backend as the public default |
| Copyright | Only CC BY/CC0 papers in the repo, short quotes, always attributed |
| Prompt injection | No tools, schema output, hidden-text flags, human review |

## Ship checklist
- [ ] Quickstart works from a clean clone with only an API key
- [ ] Fast and slow tests pass, ruff clean
- [ ] Ablation table generated by script, failures included
- [ ] README example is real output with CC BY attribution
- [ ] No keys, non-CC papers, AGPL packages or weights in git
- [ ] Topics: `llm`, `arxiv`, `science-communication`, `citation-grounding`, `faithfulness`, `streamlit`
