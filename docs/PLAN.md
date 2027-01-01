# Plan

One section per session. Each session ends shippable: fast tests green, handoff written,
branch pushed.

Ten sessions. S01 and S02 are the coupling points and are written by the lead; S03, S04 and
S08 are the genuinely parallel sessions; S10 is gated and may never run. Decision IDs in
parentheses refer to `DECISIONS.md`; D-013 to D-019 were appended in S00b and the rules in
`CLAUDE.md` already reflect them.

---

## S01 — PortWatch loader, snapshots and manifest

**Files**
- `src/chokepoint/portwatch.py` — page `Daily_Chokepoints_Data/FeatureServer/0`. Loop on
  `exceededTransferLimit` and never assume a page size: it returned 10,000 rows per page
  despite the FAQ saying 1,000, so a hardcoded 1,000-row stride silently truncates nothing
  today and everything the day the server changes. Write a dated snapshot to
  `data/snapshots/YYYY-MM-DD/` (D-004) and return a tidy daily frame.
- `src/chokepoint/fetch.py` — `pooch`-backed fetching for every source in the project: download
  on demand, verify SHA-256 against a registry, cache locally. The hash is taken over the
  **canonicalised** frame — sorted rows, fixed dtypes, fixed float formatting — not over raw
  bytes, which vary with server-side serialisation and would make every verification fail for
  no reason. Also carries the `--as-of` vintage concept: trim the tail by N days before
  anything is scored.
- `data/MANIFEST.json` — committed. Per snapshot: URL or endpoint, UTC fetch timestamp, row
  count, min and max date, schema version, canonical-frame SHA-256. This is our own derived
  metadata about third-party data, not the data, so it does not breach D-008. `.gitignore`
  currently swallows all of `data/*` — the manifest needs an explicit un-ignore or it will be
  written and never committed.
- `src/chokepoint/calendar.py` — daily to weekly aggregation. The blackout days 2022-05-12,
  2023-02-14 and 2024-01-09 are handled explicitly, each as a named constant with the week it
  falls in flagged, rather than silently averaged over as if they were low-traffic days.
- `tests/test_portwatch.py` — network-marked fetch test, plus offline tests on a small pinned
  fixture. The offline tests must cover a two-page response so the paging loop is exercised
  without the network.

Drop Bering (63% zero days), Magellan (~4 ships/day) and Kerch (very noisy) from the target set
and record why in the module docstring and the handoff — RESEARCH §1. Be a polite client:
cache, back off, keep pulls incremental (CLAUDE.md, Data).

**Subagents:** none. This is the shared interface every later session imports.

The point of the session is that nothing downstream can be trusted until the loader is
deterministic and the snapshot is addressable by hash. Every later number cites a
`manifest_hash`; this is where that hash comes from.

---

## S02 — Baseline suite, rolling-origin harness and the results schema

**Files**
- `tests/test_backtest.py` — **written first**, before any harness code. The leakage guard: the
  harness fails loudly if any feature's availability date is later than the forecast origin
  (D-006). A harness that cannot fail this test is not a harness.
- `src/chokepoint/backtest.py` — expanding window, **156-week minimum train**. 104 weeks is the
  floor below which annual seasonal terms are unidentified, so 156 clears SARIMAX
  identification with margin, and it puts the first origin in early 2022 — after COVID.
  ~250 origins per series, horizons 2 and 4 weeks, **refit at every origin** (7 series × 250
  origins × 8 models is nothing on CPU; reusing a fitted model across origins is the silent
  failure to hunt for). A `gap` parameter for overlapping horizons. A 156-week sliding-window
  run as a one-line robustness variant. **The origin count is stated in every results table** —
  it is the denominator for every test in S05.
- `src/chokepoint/results.py` — the results-row schema, **frozen by the lead before any builder
  starts**. One row per `(run_id, model, chokepoint, fold, cutoff, horizon)` carrying
  `train_start, train_end, test_start, test_end, gap, window_type, horizon, step, seed,
  metric_name, metric_value, fit_seconds, config_hash, manifest_hash, git_sha, pkg_versions`.
  Rows land in `results/runs/<run_id>.parquet`, gitignored. No experiment tracker: MLflow's
  file backend is labelled for deprecation and a SQLite backend does not diff (D-017).
- `src/chokepoint/baselines.py` — last value, 4-week mean, 52-week mean, seasonal naive, ETS,
  SARIMA. The 4-week mean is the benchmark everything is scored against (CLAUDE.md), not the
  last-value naive.
- `src/chokepoint/metrics.py` — WAPE, MASE, RelMAE. WAPE because the 3.9-7.3% bar is quoted in
  it; it is scale-free but **not unit-free across series**, so it is valid within a chokepoint
  and dubious averaged across chokepoints of very different volume, and the module says so.
  MASE with `seasonality=1`, because M4's own `M4-info.csv` sets weekly frequency to 1 and the
  benchmark code uses a lag-1 naive denominator — `seasonality=52` ships as a clearly labelled
  second column, not as the headline. RelMAE against the named benchmark; a table of RelMAE
  values clustered on 1.00 with HAC intervals straddling it is the most legible artifact a null
  result has. Scored overall **and per regime** (RESEARCH §5).

Reproduce the §6 baseline table against a pinned snapshot. Expect small differences from
restatement; investigate rather than overwrite the expected numbers (CLAUDE.md, Tests).

**Subagents:** 2, and only after the schema is frozen. **Builder A:** `baselines.py`.
**Builder B:** `metrics.py`. The lead owns `backtest.py`, `results.py` and the leakage test.
Nothing parallel touches the harness.

This is the session that decides whether the project's numbers mean anything. It is
deliberately the least parallel one.

---

## S03 — Covariate fetchers

**Files**, all under `src/chokepoint/sources/`, one module per builder
- `gatun.py` — daily level history 1965 → present, plus the projection CSV, which has **two
  preamble lines** before the header and serves **only the current vintage**, so each fetch
  archives its vintage under the snapshot directory or the point-in-time series is lost.
- `enso.py` — observed ONI and weekly SST from CPC, **plus** the CPC ENSO Diagnostic Discussion
  archive 2001-2026 (`enso_disc_<mon><yyyy>`). The archive is the point-in-time feature: regex
  the `ENSO Alert System Status` string and the Synopsis headline probability out of each
  monthly discussion. Observed ONI is hindsight-contaminated as a feature — it is revised and
  it is what a forecaster in that month did not have.
- `openmeteo.py` — precipitation, wind and gusts from the archive API; waves from the marine
  API with `models=era5_ocean`, because the default marine model returns nulls before ~Oct 2021
  and a silent null column reads as "no waves" (D-005).
- `cds_seasonal.py` — ECMWF SEAS5 and the other centres via
  `seasonal-monthly-single-levels`, `leadtime_month` 1-6, reforecasts back to 1981. **The only
  covariate family with genuine multi-month lead** on the Panama drought chain, and the only
  one whose training set can be point-in-time-correct that far back. Needs a free CDS account
  and token; non-European centres carry an additional licence to accept, so default to `ecmwf`
  and record any other centre used.
- `economic.py` — EIA petroleum spot prices and **STEO**, which is itself a published ~24-month
  forecast and therefore a covariate with real lead; NY Fed GSCPI; Caldara-Iacoviello GPR;
  TPU; OECD CLI. GSCPI, CLI and STEO are all revised, so each row is keyed by publication
  date, not reference period. **No FRED, at all** (D-008).
- `calendar_features.py` — China State Council holidays from the `holiday-cn` JSON (2007 →
  2027, already published for 2027). The `isOffDay: false` entries are the **make-up working
  weekends** that drive pre-holiday front-loading and are the reason Nager.Date's single-day
  CNY is too coarse to use. Hijri conversion via `api.aladhan.com/v1/gToH` for Ramadan. USDA
  FAS `lookups/Commodities` carries `marketingYearTypeId`, `myStartDate` and `myEndDate` per
  commodity — take harvest-window boundaries from there instead of hand-coding them.

Every row carries its own availability date (D-006), and each covariate's publication lag is
documented per covariate, because the first objection to a null is "maybe you used the
covariates wrong". The lag is applied **once at feature-construction time**, so every column
reaching the backtester is already as-known-at-*t* and no library-level embargo is needed — no
library handles per-feature availability dates. Where a covariate is known 2 weeks ahead but
not 4, the mechanism is `mlforecast`'s `horizon_feature_templates`: build `x_h2` and `x_h4`
with different vintage lags and let it route them per horizon.

**Subagents:** 5-6 builders under `master`, one module each, no shared files. The lead freezes
the source-module interface — fetch signature, returned frame schema, availability-date column
— before any builder starts. The old two-at-once cap was lifted by D-013; the guardrail that
replaces it is the frozen interface, not a head count.

The genuinely parallel session: six independent fetchers with independent traps.

---

## S04 — Announcement parsers: ACP advisories and SCA circulars

**Files**
- `src/chokepoint/sources/acp_advisories.py` — parse the **1,006-PDF** advisory archive,
  2002-2026, every year present, enumerable from one page, into a dated capacity series: daily
  booking-slot counts by lock, maximum allowable draft, lane outages, maintenance windows.
  **Announcement date and effective date are separate fields** — training on the effective date
  leaks the future, which is conservative for a null claim but still wrong and still must be
  documented. This supersedes the 25-row hand-coded CSV as the feature source (D-014).
- `src/chokepoint/sources/sca_circulars.py` — harvest `ServerUrl` from the SharePoint
  `<dsQueryResponse>` index rows. **Never brute-force the slug**: it is not a function of the
  circular number (`PC_49_2026`…`PC_54_2026` exist; `PC_1_2019`, `PC_1_2021`, `PC_1_2023`,
  `PC_2_*`, `PC_3_*` all 404). The index renders **6 rows per page** and paging is ASP.NET
  `__doPostBack`, not a query string, so page by posting the date-range filter year by year on
  an `httpx` session carrying `__VIEWSTATE` and `__EVENTVALIDATION`. 322 items. The REST API is
  closed (403). No robots.txt and no published terms: scrape politely, cache locally, do not
  rehost the HTML. Item pages carry an explicit amendment graph, so the toll and surcharge
  schedule reconstructs as a dated state machine.
- `src/chokepoint/data/acp_ground_truth.csv` and `.../sca_ground_truth.csv` — the hand-coded
  samples, as **package data**, not under `data/`, which is gitignored wholesale and would lose
  them. Hand-coded by the lead, not a builder.
- `tests/test_parsers.py` — each parser scored against its ground-truth sample, with field-level
  precision and recall reported, not a pass/fail.

The hard case, and the one that decides whether the parsers are usable: the 2023-10-30
announcement of 22 slots for December, 20 for January and 18 for February 2024 was **later
eased**. Announcement, effective and realised are three different things, and a parser that
collapses them produces a feature that knows the future and is wrong about it.

**Subagents:** 2 builders. **Builder A:** `acp_advisories.py`. **Builder B:**
`sca_circulars.py`. Separate sites, separate parsers, no shared code beyond the source-module
interface frozen in S03. The ground-truth CSVs are written by the lead before the builders
start — they are the specification.

This is the session that makes announced policy a feature rather than an anecdote, for both
Panama and Suez. It is its own session because 1,006 PDFs and a SharePoint form POST are each
a day's work on their own.

---

## S05 — Panama models, oracle and placebos

**Files**
- `src/chokepoint/models/sarimax.py` — SARIMAX with exogenous regressors.
- `src/chokepoint/models/gbm.py` — pooled LightGBM. No torch; a neural model is a new decision
  row first (CLAUDE.md, Environment).
- `src/chokepoint/experiments/oracle.py` — the **perfect-foresight covariate oracle**. Feed
  LightGBM the *realised future* covariate values. If it still cannot beat the strongest
  naive baseline (the 52-week mean at Panama, D-036), the covariates carry no signal and no modelling fixes it. This is a constructive
  upper bound and the strongest single exhibit the project has.
- `src/chokepoint/experiments/ablation.py` — leave-one-covariate-out. Refit dropping each
  covariate family in turn, inside the existing backtest loop. The table every reviewer looks
  for.
- `src/chokepoint/experiments/placebo.py` — the **circular-shift** covariate placebo: shift a
  covariate by a random number of weeks, wrapping around. Not an i.i.d. permutation — permuting
  a column destroys its autocorrelation and pushes the model off its training manifold, which
  inflates apparent importance (Hooker, Mentch & Zhou 2021). The circular shift preserves the
  marginal distribution *and* the autocorrelation and destroys only alignment with the target.
  Also the random-date placebo for draft restrictions: redraw the restriction dates 1000 times,
  season-matched, and show where the true-date effect sits in that distribution.
- `src/chokepoint/stats/tests.py` —
  `diebold_mariano_test(..., harvey_adj=True, horizon=h)` from statsmodels 0.15. Always pass
  `horizon`: the default of 1 sets the Newey-West lag count too low and under-corrects the HAC
  variance for overlapping multi-step forecasts. Do not write code against `clark_west_test`,
  which exists only in the 0.16 dev docs. Hansen SPA and the Model Confidence Set from `arch`
  9.0.0, with `block_size` set from `optimal_block_length` rather than guessed, and the **MCS
  size reported alongside its membership** — a 90% set containing all eight models means the
  data cannot distinguish anything, which is itself the finding. Benjamini-Hochberg via
  `multipletests(..., method='fdr_bh')` across the series × horizon family. TOST hand-rolled
  against a HAC covariance: no forecasting-specific equivalence procedure or package exists, and
  `ttost_paired` assumes i.i.d. and understates the variance.
- `PREREGISTRATION.md` — committed and dated **before the backtest runs**; git history is the
  timestamp. States the equivalence margin Δ and its operational justification, and the
  minimum-detectable-effect calculation `mde = (1.96 + 0.84) * se_dhat / mean_baseline_loss`,
  per series × horizon.

Exogenous-only and exogenous-plus-lags run side by side, and the plus-lags variant is labelled
as the one that breaks the project's constraint (D-001). The headline number: does
exogenous-only beat the **52-week mean** at Panama's 4.8% / 4.9% WAPE (D-023, D-036; this
sentence originally said the 4-week mean)? Report it whichever way it
falls (D-009).

~250 origins sounds like plenty, but h=4 loss differentials overlap and the effective n is
nearer 75, so a Diebold-Mariano non-rejection on its own proves nothing. The sentence the
session has to be able to write is *"we can rule out improvements larger than X%; we cannot
rule out improvements smaller than X%."*

**Subagents:** 2 builders. **Builder A:** `oracle.py` and `ablation.py`. **Builder B:**
`placebo.py`. The lead owns `stats/tests.py`, `PREREGISTRATION.md` and both model modules —
the statistical machinery is a shared interface and the pre-registration is a commitment, not
a task. Heavy runs queue through `scripts/heavy.py` regardless of how many builders are live.

---

## S06 — Audit round 1

**Files**
- `docs/audits/YYYY-MM-DD_s06_<brief>.md` — one report per brief, findings checked against the
  code before anything is changed.

**Three parallel `code-reviewer` passes, with separate briefs:**

- **(a) Leakage.** Any path where a PortWatch value reaches a feature column — that is the
  whole premise (CLAUDE.md). Availability dates off by the publication lag. Rolling-origin
  refitting that silently reuses a fitted model. Effective dates used where announcement dates
  were meant. Horizon-specific covariate columns routed to the wrong horizon.
- **(b) Metric consistency.** WAPE denominators differing between tables. Regime boundaries off
  by a week. Origin counts in the tables not matching what the harness actually ran. MASE
  seasonality silently differing between columns.
- **(c) Licence and attribution.** The required citation —
  **"Sources: Kpler; UN Global Platform; IMF PortWatch (portwatch.imf.org)."** — present in
  both README and app. No third-party data committed anywhere in the tree (D-008). No FRED,
  anywhere. No AIS-derived source used as a feature: Kiel Trade Indicator, Leth Agencies' Suez
  tables, CEIC port-call series. No target-family source used as a feature either (D-019).

**Subagents:** 3 `code-reviewer` agents, read-only, one brief each. They report; the lead
fixes. Auditors never edit and never commit.

Three narrow briefs find more than one broad one, and the three briefs touch disjoint evidence,
so they genuinely parallelise.

---

## S07 — Generalise, and the Panama-vs-Suez comparison

**Files**
- `src/chokepoint/panel.py` — pooled and per-chokepoint runs across Suez, Bab el-Mandeb,
  Malacca, Cape, Gibraltar and Bosporus. Hormuz runs but is reported separately and is out of
  headline scoring (D-007): GPS jamming corrupts the AIS-derived truth there and the residual
  error is unquantified.
- `src/chokepoint/validation/target_family.py` — validate PortWatch's counts against the
  target-family sources: Turkish Straits quarterly XLS for Bosporus, ACP figures for Panama
  (fiscal-year-to-date, FY starts 1 October, so a monthly series means differencing
  consecutive cumulative values). These are **validation series only, never features** (D-019) — they are not AIS, but they are still a ship-traffic count, i.e. the target in
  another costume.
- `docs/img/panama_vs_suez.*` plus its sidecar JSON of plotted values.

The comparison that carries the write-up is **Panama vs Suez**: both have an announced-policy
channel with real lead time — ACP draft restrictions and slot counts, SCA toll and surcharge
circulars — and the other chokepoints do not. That turns D-003's assumption that Panama is the
only place exogenous data can work into a testable comparison, and "announced policy has lead
time, weather does not" is a sharper headline than Panama alone (D-015).

The PortWatch validation is the other deliverable: RESEARCH §1 records that **no
chokepoint-level validation against canal authorities was found**. Two series, two hours, and
it is a genuinely novel contribution rather than a borrowed one.

**Subagents:** 2 builders. **Builder A:** `panel.py` and the per-chokepoint runs. **Builder
B:** `validation/target_family.py`. Figures and the comparison narrative are the lead's.

---

## S08 — Showcase hardening

**Files**
- `Makefile` — `data`, `backtest`, `figures`, `check`, `all`, `verify-manifest`. The last one
  re-fetches and **reports** row-count and hash drift rather than failing, because PortWatch
  restating history is data, not a bug, and writes `data/manifest_drift.md` so the drift is
  visibly tracked in the repo.
- `results/headline_metrics.json`, `results/backtest_scores.csv` — committed, each with a
  `provenance` block: manifest hash, git SHA, package versions, UTC timestamp. Per-fold parquet
  under `results/runs/` stays gitignored. These are our own derived metrics, not third-party
  data, so D-008 holds. `.gitignore` ignores `*.parquet` and all of `data/*`, so `results/`
  must be CSV and JSON and must not be swept up — check this before the first commit, not
  after.
- `scripts/aggregate.py` — per-fold parquet → the two committed artifacts. One code path, so
  the committed numbers cannot drift from the rows that produced them.
- `tests/test_published_results.py` — asserts **every** number in the README against those
  files, with tolerances read from a pin file rather than hardcoded, and each tolerance's
  justification documented. Roughly three significant figures by default, looser for p-values.
- `tests/fixtures/` — a committed synthetic panel, ~50 rows of fake chokepoint traffic with the
  real schema. This is what lets the whole modelling path unit-test with no network and no
  licensed data, and it is the piece most repos skip.
- `tests/cassettes/` — `pytest-recording` (VCR.py-backed) cassettes, with `respx` for mocks.
  The project fetches with `httpx`, so **respx, not `responses`**; do not install both.
- `.github/workflows/ci.yml` — lint, offline tests over two Python versions, a cassette job run
  with `--record-mode=none --block-network` so a missing cassette fails, and `make check`.
  **This workflow owns the CI badge.** `timeout-minutes` on every job, `concurrency` with
  `cancel-in-progress`, and pinned library versions, because sklearn and scipy numerics shift
  between releases and will trip the tolerance tests.
- `.github/workflows/network.yml` — weekly schedule plus `workflow_dispatch`: live endpoints and
  `make verify-manifest`, opening or updating an issue on failure. Badges are per-workflow, so
  this one **cannot break the first**.
- `README.md` — rewritten. One line of what it is, ≤4 badges, then **the headline finding in the
  first screen as a small markdown table generated from the committed CSV**, one committed
  figure with its sidecar JSON, conda install, a 60-second quickstart, "reproduce these numbers"
  with the exact command and its expected runtime, **Limitations**, **What would change this
  conclusion**, and data provenance with why nothing is committed. Under ~250 lines. Tables, not
  images — the cautionary tale is a well-known repo whose results are screenshots, so the
  numbers are not greppable.
- `docs/DATA.md` — datasheet-lite: provenance, endpoint, licence, why nothing is committed,
  revision behaviour, coverage gaps, units, manifest schema. `docs/METHODS.md`,
  `docs/LIMITATIONS.md`, `CITATION.cff` (GitHub renders a citation sidebar from it),
  `CONTRIBUTING.md` (short: run `make check`, here is how to regenerate baselines).
- Four badges maximum: CI (pointing at the offline suite), DOI, licence, Python versions, plus
  optionally the upstream-API badge from `network.yml`. No coverage badge — on a research repo
  it invites the reader to notice the tests cover glue code, not science.

**Subagents:** 4 builders, after the lead has frozen the `results/` schema and written
`aggregate.py`. **Builder A:** Makefile and `verify-manifest`. **Builder B:** fixtures,
cassettes and `respx` wiring. **Builder C:** both CI workflows. **Builder D:** the docs set —
`DATA.md`, `METHODS.md`, `LIMITATIONS.md`, `CITATION.cff`, `CONTRIBUTING.md`. README and
`test_published_results.py` are the lead's: they are the claim and its enforcement.

Three things carry almost all the credibility here — one command reproduces the README's
numbers, the numbers exist as committed machine-readable artifacts, and a test asserts them.
Everything else in this session is secondary to those three.

---

## S09 — Streamlit app and write-up

**Files**
- `app/app.py` — pick a chokepoint and a horizon; forecast vs actual vs baselines, regime bands
  shaded, disruption windows marked. The required attribution is in the app, not only the
  README (CLAUDE.md, Data). Port 8501.
- `app/snapshot/` — a **small pre-computed snapshot of our own derived aggregates and
  forecasts**, committed, so the app renders instantly on a cold start. The live API is hit only
  when the user clicks refresh, and every network call is wrapped so it degrades to the snapshot
  with a **visible banner** rather than an opaque error. Community Cloud force-overrides
  `showErrorDetails = false`, so an unhandled exception shows the visitor nothing useful.
  `@st.cache_data(ttl=...)` with a 6-24h TTL on every fetch, given the multi-day publication
  lag; `@st.cache_resource` for fitted models.
- `docs/img/app.png` — a static screenshot, placed **above** the demo link in the README.
  Community Cloud apps sleep after 12 hours of no traffic, so the repo has to communicate while
  the app is asleep. Non-negotiable.
- `docs/WRITEUP.md` — leads with the baseline bar, then the exogenous-only result as a
  measurement with an interval, then the per-regime breakdown, then the Panama-vs-Suez
  comparison, then limitations: AIS spoofing, modelled tonnage, restated history, and the
  effective-n problem at h=4.

**Subagents:** 2 builders. **Builder A:** `app/app.py` and the snapshot loader. **Builder B:**
figures and their sidecar JSONs. The write-up is the lead's.

The app exists to make a stranger clicking from the README see a result in two seconds. If it
needs a live fetch to render anything at all, it has failed.

---

## S10 — GPU arm (gated, optional)

**Gated. Runs only after S08 is done, and only with a new decision row.** Not before.

**Files**
- `src/chokepoint/models/deep/` — TFT and PatchTST arms, trained on the Windows box.
- `docs/handoffs/` — the git-pull handoff to the Windows box, as `TRAINING.md` describes.

The justification is a real gap, not a craving for a GPU: RESEARCH §7 records that **no solid
TFT / PatchTST / graph-temporal benchmark on chokepoint throughput exists**, and that is a
search result rather than proof of absence. SARIMAX and LightGBM on 410 weekly points run in
minutes on the Mac, so the Windows box earns its place here only as a published benchmark for
a gap nobody has filled.

State plainly, in the decision row and in the write-up: **if the exogenous signal is absent, a
bigger model will not find it.** The deep arm cannot rescue a null and is not being run in the
hope that it will. "GBM beats a fancy spatiotemporal model" is also the expected result from
the general forecasting literature and is a weak headline on its own (RESEARCH §0).

**Subagents:** 1-2 builders, scoped to the deep models only. Nothing in this session touches
the harness, the metrics or the committed results.

---

## Parallelism rules

- **The lead writes and freezes every shared interface before any builder starts.** S02's
  results-row schema, S03's source-module signature, S08's `results/` schema. A builder that
  has to invent an interface will invent a different one from its sibling.
- **A builder's prompt names its files, its interface, the tests it must pass, and "don't touch
  git, don't spawn agents".** Builders are `general-purpose` agents. Auditors are
  `code-reviewer` and are read-only. Subagents never commit or push; the lead does.
- **Nothing parallel touches the backtest harness.** `backtest.py`, `results.py` and the
  leakage test are the lead's in every session, including the ones with six builders.
- **Heavy runs still serialise through `scripts/heavy.py`.** The Mac has 8 GB of RAM shared
  with two sibling projects. Six agents each running pytest at once will thrash. Parallelism
  here is for **authoring** code, not for running it — every long backtest queues.

D-013 replaced the "never more than 2 at once" cap with this fleet model, and the CLAUDE.md
Subagents section was rewritten to match in S00b. A session that could have run four builders
and ran none wasted the window.
