# CLAUDE.md: chokepoint

Exogenous-only forecasting of maritime chokepoint throughput, scored against IMF PortWatch.
It lives on branch `vibe/chokepoint` of the public `journey` repo.

## Start of every session
1. Read `START_HERE.md`: current checkpoint and next exact task.
2. Read the newest file in `docs/handoffs/`.
3. Read this session's section in `docs/PLAN.md`. Open `docs/RESEARCH.md` only for the part
   you need — it holds verified endpoints, field names, event dates, the evaluation machinery
   (§8), the showcase requirements (§9) and the covariate sources (§11).
4. Merge `docs/ideas/inbox/` into `docs/IDEAS.md` and clear the inbox.
5. Tell Dom in two or three lines where we are, how many ideas are waiting, and what you are
   about to do, then start. Don't wait for approval.

## End of every session (also when context or usage is running low)
1. Fast tests and `ruff check` pass, or the failure is written down.
2. Write `docs/handoffs/YYYY-MM-DD_sNN_<topic>.md` from the template.
3. Update `START_HERE.md`: new checkpoint on top, tick the session, set the next exact task.
4. Record design changes in `DECISIONS.md` (append-only).
5. Secret-scan the diff, commit files by name, push this branch.

Commit after each working piece, not only at the end.

## The rules that make the result mean anything
- **No shipping telemetry as a predictor.** That is the whole premise. PortWatch is the
  target and the baseline, never a feature. An exogenous-plus-lags variant is run alongside
  for contrast (D-001), and it must be labelled as the variant that breaks the constraint.
- **Publication date, not reference period** (D-006). A monthly index covering September is
  not known in September. Every covariate carries its own availability date and the harness
  enforces it.
- **Rolling origin, never a random split.** Refit at each origin. A random split on time
  series is leakage.
- **Beat the right baseline.** The bar is the **strongest naive baseline for that series and
  horizon, on the window being scored** (D-040), never a last-value naive. For every headline
  series, Panama included, that is the **trailing 4-week mean**. D-023 once made the 52-week
  mean Panama's bar on the pre-drought §6 window. On the scored window, which contains the
  drought, it runs 8.98 / 9.35 WAPE against the 4-week mean's 5.24 / 5.67, so Dom ruled that
  the rule binds. Before reading results on a new series or window, check which baseline is
  strongest on that window. Report the full baseline suite every time, and state which
  baseline was the benchmark.
- **Score per regime** (RESEARCH §5). A model that looks good only because it learned the
  Red Sea step change has learned nothing useful.
- **Hormuz after 2026-03-01 is out of headline scoring** (D-007). GPS jamming corrupts the
  truth there and the residual error is unquantified.
- A negative result is the expected result and gets reported plainly (D-009). Do not tune
  until something looks good.
- **Report power, not only p-values** (D-016). Every headline table carries the number of
  forecast origins and the minimum detectable effect at 80% power. With ~250 origins and
  overlapping 4-week forecasts the effective sample is nearer 75, so "p = 0.31, therefore no
  skill" is not a finding. `PREREGISTRATION.md` fixes the equivalence margin and is committed
  before the backtest runs.
- **Never use a ship-traffic count as a predictor, whatever its source** (D-019). Not just
  AIS: canal authority transit tables, port vessel-arrival statistics and the Kiel Trade
  Indicator are all the target wearing a different hat. They are validation series.
- **Run the oracle before believing a null.** Give the model the realised future covariate
  values. If it still cannot beat the trailing mean, the covariates carry no signal and no
  model will find one. That exhibit is worth more than any test.

## Data
- All fetched at run time; **nothing third-party is committed** (D-008). `data/` is
  gitignored.
- PortWatch snapshots go to `data/snapshots/YYYY-MM-DD/` (D-004). History is restated in
  batches and there is no official vintage archive.
- Every fetch goes through `pooch` and is recorded in a committed `data/MANIFEST.json`: URL,
  UTC fetch time, row count, date range, schema version, and the SHA-256 of the
  **canonicalised** frame — sorted, fixed dtypes, fixed float formatting. Hashing raw bytes
  does not work; server-side serialisation varies between calls.
- **FRED is not used**, at all. Its terms ban storing, caching and archiving. Pull from EIA,
  BTS, BLS or Census instead. Baltic Dry and Freightos have no legitimate free feed; do not
  scrape them.
- **ACLED is not used** (D-018): 12-month delay on the research tier, and its terms bar ML
  training that substitutes for the data. GDELT and UCDP Candidate GED replace it; both
  permit redistribution.
- Don't build on IRI. `iri.columbia.edu` serves an expired certificate and the IRI Data
  Library now requires login. Seasonal forecasts come from Copernicus CDS, ENSO status from
  the CPC Diagnostic Discussion archive.
- Harvest list pages for real URLs; don't guess them. SCA circular slugs are not a function of
  the circular number, and most guessed slugs 404.
- Required attribution, in the README and the app:
  **"Sources: Kpler; UN Global Platform; IMF PortWatch (portwatch.imf.org)."**
- IMF terms allow redistribution with attribution but require permission for commercial reuse
  and prohibit automated bulk download without permission. Keep pulls modest and incremental;
  if a session needs a heavy pull, ask Dom to email `copyright@imf.org` first.
- Be a polite client: cache aggressively, back off on errors, and never hammer an endpoint in
  a loop.

## Environment
- Conda env `ceo_stim` (Python 3.12), shared with the sibling projects. Never use `ai`,
  never create a venv.
- Run things as `conda run --no-capture-output -n ceo_stim <command>`.
- Installing: add to `pyproject.toml`, then `python scripts/heavy.py pip install ...`, then
  `pip check`. Never change the installed version of torch, numpy, pandas, transformers or
  streamlit; the siblings depend on them. If a package demands that, pick another package.
- This project is tabular — no torch. If a session wants a neural model, that is a new
  decision row first.
- Ports: Streamlit 8501.
- The drive is FAT: no symlinks, 4 GB file limit, and stray `._*` files.

## Tests
- `pytest -m "not slow and not network"` is the fast suite. Keep it under a minute.
- Mark anything online `network` and anything over a few seconds `slow`. Network tests must
  not run in the fast suite — the endpoints are someone else's service.
- The baseline table in `docs/RESEARCH.md` §6 is reproduced by a test against a pinned
  snapshot. If it drifts, PortWatch restated history; investigate before touching the
  expected numbers.
- Network tests use `pytest-recording` cassettes and `respx` — the project fetches with
  `httpx`, so `respx`, never `responses`. A missing cassette must fail, not fall through to
  the live endpoint.
- `tests/fixtures/` holds a small synthetic panel with the real schema, so the whole modelling
  path runs with no network and no licensed data.
- `tests/test_published_results.py` asserts every number in the README against
  `results/headline_metrics.json`, with tolerances read from a pin file and each tolerance
  justified. If a README number has no test, it is a claim, not a result.
- Never weaken a test to make it pass. Report real numbers, including bad ones.

## Results and the repo as a showcase
The repo is public and the point is that a stranger can check the numbers, not take them on
trust. Three things carry that, and they are not optional.

1. **One command reproduces the headline.** `make check` regenerates and verifies; the README
   states the command and the expected runtime next to the table.
2. **The numbers exist as artifacts.** `results/headline_metrics.json` and
   `results/backtest_scores.csv` are committed, each with a provenance block — manifest hash,
   git SHA, package versions, UTC timestamp. Per-fold parquet stays gitignored.
3. **A test asserts them** (see Tests).

`make verify-manifest` re-fetches and **reports** row-count and hash drift to
`data/manifest_drift.md` rather than failing. PortWatch restating history is data, not a bug.

Figures write a sidecar JSON of their plotted values next to the PNG, and the JSON is what
gets regression-tested. Pixel comparison breaks on a matplotlib upgrade and tells you nothing.

Four badges, maximum: CI, DOI, licence, Python version. A coverage badge on a research repo
invites the reader to notice you are testing glue code and not the science.

## Subagents (D-013)
Delegate by default. A session that could have run four builders and ran none wasted the
window.

- **2-6 builders per session**, as `docs/PLAN.md` names them. Route through `master` at four
  or more; below that, spawn them yourself. Launch them in one message so they run in
  parallel, not one after another.
- **Write and freeze every shared interface yourself first.** A builder that has to invent an
  interface will invent a different one from its sibling. This is the rule the whole fleet
  rests on.
- **Nothing parallel touches the backtest harness.** `backtest.py` and `metrics.py` are the
  coupling point; the lead owns them.
- Builders are `general-purpose`. A builder's prompt contains its files, the interface, the
  tests it must pass, and "don't touch git or other files, don't spawn agents".
- Audits use `code-reviewer`, three at a time with separate briefs. Check each finding
  against the code before fixing it — reviewers report plausible bugs that are not there.
- Subagents never commit or push. You do.
- **Parallelism is for authoring code, not running it.** The Mac has 8 GB of RAM shared with
  two sibling projects and `scripts/heavy.py` serialises heavy commands. Six builders each
  running pytest at once will thrash. Tell builders to run the fast suite only.

## The idea scout
`scripts/run_scout.sh` runs headless every few hours and drops at most five ideas per run into
`docs/ideas/inbox/`. The inbox is machine-written and gitignored; `docs/IDEAS.md` is curated
and committed, so Dom's selections are part of the project's history.

- At the **start** of each session, merge the inbox into `docs/IDEAS.md` as one row per idea
  with status `new`, then clear the inbox. Mention in your opening lines how many are waiting.
- Dom sets each status to `accepted`, `parked` or `rejected`. **Nothing is built straight from
  the inbox.** An accepted idea becomes a row in `DECISIONS.md` or a session in `docs/PLAN.md`
  first.
- An idea that breaks a rule in this file is not an idea. Drop it and say why.

## Git
- Remote `origin` is `github.com/dominictedrow/journey`. Dom gave standing permission to push
  `vibe/chokepoint` at the end of each session.
- Never push any other branch, never force-push, never touch `main`.
- The repo is public. Stage by name (never `git add -A` or `.`), and check for keys, `.env`
  content, API tokens and third-party data files first.
