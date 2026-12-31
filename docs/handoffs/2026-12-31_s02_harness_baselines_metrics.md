# Handoff S02: the leakage guard, the rolling-origin harness, baselines and metrics

**Date:** 2026-12-31 | **Session:** S02 | **Commits:** `484df15`, `1cd09ff`, `3f180bd`, `a22f5b8` | **Pushed:** pending

## Done

**The session's question was whether the stack that scores the models produces the same bar
the models are judged against. It does**, and that is the one result worth carrying forward.
All 48 cells of the `docs/RESEARCH.md` §6 table reproduce through the production path —
`backtest.run_backtest` → `baselines.NAIVE_BASELINES` → `results.score_forecasts` →
`metrics.wape` — at **0.0537pp mean absolute error and 0.200pp worst case**, with **136
origins at h=2 and 134 at h=4**. Those are the same figures S01's hand-walked reproduction
got, to four decimal places on the aggregate.

The bar is now reproduced three independent ways and they agree:

1. S01's hand-rolled origin walk in `tests/test_research_baselines.py`.
2. `tests/test_baselines.py`, forecast-by-forecast rather than only in aggregate.
3. `tests/test_harness_reproduces_the_bar.py`, through the harness, schema and metrics.

Paths 1 and 3 are asserted to agree **at 1e-6pp, not at the published table's 0.3pp
tolerance**. That tolerance absorbs a table quoted to one decimal and small PortWatch
restatements; two paths computing the same arithmetic on the same origins have no reason to
differ at all, and every claim this project will make is a difference between numbers the
production path produces.

**Lead-owned, written and frozen before any builder started:**
- `tests/test_backtest.py` (43 tests) — written **first**, per `docs/PLAN.md`.
- `src/chokepoint/backtest.py` — `rolling_origins`, `run_backtest`, the `Forecaster`
  protocol, `LeakageError`, `assert_no_leakage`, `features_as_known`,
  `assert_features_usable`, `train_tails`.
- `src/chokepoint/results.py` — the two frozen schemas, the provenance block,
  `benchmark_for`, `headline_rows`, `score_forecasts`, parquet IO.
- `src/chokepoint/regimes.py` + `tests/test_regimes.py` (11 tests) — the §5 event windows as
  code. Not in the plan's S02 file list; added because per-regime scoring needs them (D-028).

**Builder A — `src/chokepoint/baselines.py` + `tests/test_baselines.py` (42 tests):** six
stateless frozen dataclasses named `last`, `mean4`, `mean52`, `snaive`, `ets`, `sarima`.

**Builder B — `src/chokepoint/metrics.py` + `tests/test_metrics.py` (25 tests):** `mae`,
`wape`, `mase`, `rel_mae` as pure array functions.

**`DECISIONS.md` D-024 … D-028.**

## Verified

```
conda run -n ceo_stim python -m pytest -m "not slow and not network" -q
                                             -> 213 passed, 65 deselected in 4.81s
conda run -n ceo_stim python -m pytest -m "slow and not network" -q
                                             ->  63 passed, 215 deselected in 20.97s
conda run -n ceo_stim ruff check .           -> All checks passed!
conda run -n ceo_stim python -m pip check    -> No broken requirements found.
```

Checked by hand rather than taken from the builders' reports:

- `metrics.wape([10,20,30],[11,18,33]) == 100*6/60` **exactly**, and agrees with S01's
  independent WAPE to float equality across 500 random origins. The MASE lag-1 and lag-52
  denominators were re-derived by hand.
- `snaive` is **target-anchored**, verified on a 60-week ramp at h ∈ {1,2,3,4,8}: it returns
  109/111 at h=2/h=4 where the origin-anchored answer is 108 at *every* horizon — which is
  exactly why that error is invisible on real data. h=53 raises rather than reaching for the
  nearest week.
- `baselines.py` imports only `warnings`, `dataclasses`, `numpy`, `pandas` and (lazily)
  `statsmodels`. **It does not import `portwatch`**, so "PortWatch is the target and the
  baseline, never a feature" stays enforceable by inspection.
- The full 48-cell reproduction was run and printed cell by cell before being committed as a
  test; no cell exceeds 0.3pp and the worst is Suez `snaive` at h=2, +0.20pp, the same cell
  S01 found worst.
- Panama's 52-week mean beats its 4-week mean through the production path too — 4.82 vs 4.97
  at h=2, 4.80 vs 5.70 at h=4 — so D-023 is measured here, not quoted.

### The regime split, wired and run — and what it shows

`backtest.train_tails`, `regimes.regime_frame` and `results.score_forecasts` now run against
each other on the real snapshot over its full span, at the project's own 156-week minimum
train (257 origins at h=2, 259 at h=4), not just in the §6 reproduction. The regimes partition
the origins exactly, MASE is populated, and the D-007 Hormuz exclusion removes 344 of 2,064
Hormuz rows.

**The finding worth carrying into S05: the bar is not one bar, it degrades sharply inside the
events.** Trailing 4-week mean WAPE at h=4, pooled against per regime:

| Series | all | baseline | inside the event |
|---|---|---|---|
| Suez | 6.03 | 4.25 | 7.99 (Red Sea diversion, n=158) |
| Panama | 5.67 | 5.00 | 11.15 (drought acute, n=40) · 5.98 (2026 draft, n=25) · 3.79 (onset, n=35) |
| Bab el-Mandeb | 6.81 | 4.09 | 10.49 (diversion, n=136) · 10.53 (blockade 2026, n=22) |
| Malacca | 3.13 | 3.13 | — no labelled window |
| Cape | 7.63 | 7.94 | 16.16 (2026 decline, n=8) |

This matters for how the project frames its own question. The pooled 3.9-7.9% bar is partly an
average over periods where persistence is easy, and the weeks where exogenous data could
plausibly help are exactly the weeks where the naive baseline is at 10-16% rather than 4%. It
cuts both ways and neither way is assumed here: the headroom inside an event is much larger
than the pooled bar suggests, and the origin counts inside those windows are small enough
(n=8 at Cape, n=22 at the 2026 blockade) that nothing there will be significant on its own.
**Both halves of that go in the write-up**; the per-regime table is where a reader can see it.

**NOT verified**
- `ETS` and `SARIMA` have never run on the real snapshot, only on the synthetic fixture and
  on short hand-built series. The ~31 ms SARIMA fit measured on the fixture implies roughly
  40 s for 1,270 origins, but that is an extrapolation, not a measurement.
- No `Makefile`, so `make check` still does not exist (S08). No `results/` artifacts are
  committed yet, and `tests/test_published_results.py` does not exist because there are no
  published results to assert.
- The oracle mode is tested on the synthetic fixture only, and no real covariate exists until
  S03, so `X`/`X_future` have never carried anything a model would actually use.
- The idea scout is **still not activated** and has still never ticked. The inbox was empty at
  the start of this session.

## Broken or unfinished

- Nothing is broken. The `metrics` import failure that `tests/test_backtest.py` carried
  mid-session is resolved.
- `score_forecasts` has a rough edge worth cleaning in S05: with `regimes` supplied it builds
  the `all` rows and the per-regime rows by concatenating two copies of the frame, which is
  correct but doubles memory for a frame that will be ~100k rows at full scale.
- `NAIVE_BASELINES` is a module-level tuple of instances rather than a factory. Safe as it
  stands — every baseline is a frozen dataclass holding configuration and no fit, so there is
  no state for one run to leave for the next — and `default_pool()` returns fresh instances
  for callers who would rather not rely on that. Flagged because the two halves of the brief
  pulled against each other here and the builder resolved it toward the literal interface.

## Learned the hard way

- **`CLAUDE.md` and `docs/PLAN.md` disagreed about who owns `metrics.py`** — the first says
  the lead owns the harness/metrics coupling point, the second assigns `metrics.py` to Builder
  B. Resolved by splitting along the real seam rather than picking a winner: `metrics.py` is
  pure array functions with no knowledge of result rows, and the frame-shaped aggregation is
  `results.score_forecasts` on the lead's side (D-024). **Check the two documents against each
  other before handing out scope**, because the contradiction only surfaces when a builder is
  about to touch the file.
- **The obvious leakage guard is vacuous, and that took a rewrite to see.** Filtering
  covariates on publication date is correct, but it is *silent*: a column accidentally keyed
  on its reference period yields an empty frame at every origin, the run reports
  exogenous-only results produced with no exogenous data, and the results table is identical
  either way. The non-vacuous half is `assert_features_usable`, a pre-flight check that
  refuses any feature out of reach at every origin in the run. Two of this session's own tests
  initially encoded the muddled version and had to be rewritten before the harness was built.
- **The oracle cannot be detected from data at all.** A realised future value and a genuinely
  announced one are indistinguishable once both carry a past availability date. So it is a
  mode that must be asked for, and it renames the model to `<name>:oracle` in every row,
  because the risk in that exhibit is not running it but reading its numbers as real.
- **The plan's single results table does not survive WAPE.** Pooled WAPE is `Σ|e|/Σ|a|`, not
  the mean of per-origin WAPEs, and a per-fold WAPE on one observation is the absolute
  percentage error this project refuses to headline because transit counts reach zero during
  closures. Forecast rows are the primitive; metrics derive from them (D-024).
- **`RESEARCH` §8.4 names `utilsforecast` as the driver and it is not installed.** Nothing was
  added (D-027), but if a later session wires it in, **confirm its `wape` returns a percentage
  and not a fraction** before pointing it at the §6 bar. Getting that wrong is a factor-of-100
  error in every comparison the project makes, and it would look like spectacular skill.
- A one-week publication lag and a three-year one are both "unavailable at the origin", but
  only the second is a bug. The distinction the guard turns on is whether the feature is
  reachable at *any* origin in the run, not whether it is reachable at a given one.
- Pinning `first_origin` is needed to reproduce §6 because the published protocol starts
  origins in February 2021, earlier than a 156-week minimum train allows on series beginning
  in 2019. `min_train=52` is used there — the longest window any of the four naive baselines
  needs — and that is a property of the table being reproduced, not a relaxation of this
  project's own evaluation, which uses 156.

**Builder deviations, recorded rather than smoothed over.** Builder A added a `slow` full-pool
test beyond its brief and ran it once (11 s) rather than leave an unverified test in the file,
and ran `git status --short` once before remembering git was out of bounds — read-only, no repo
state touched. Builder B's first lint run flagged an import-order nit, fixed before hand-back.
Neither builder committed, pushed or touched a file outside its scope; `git status` confirmed
only the expected untracked files.

## Next exact step

Start **S03**, the covariate fetchers, per `docs/PLAN.md`. The harness is ready for them: write
`tests/test_features.py` first — the builder-facing contract that a feature frame is
`(week_start, feature, value, available_at)` and that **every covariate's `available_at` is its
publication date, shifted at construction time** (D-006) — then freeze a `features.py` assembly
interface before spawning the 5-6 fetcher builders `docs/PLAN.md` names. The guard they must
satisfy already exists and already fails correctly: `backtest.assert_features_usable` refuses a
source keyed on its reference period, so wire each fetcher through a one-origin
`run_backtest` smoke test rather than trusting its own unit tests.

Read `docs/RESEARCH.md` §11 for the verified sources before re-researching anything, and §11.4
for the contamination list — D-019 means a canal authority's own transit table is the target
wearing a different hat, not a feature.
