# Pre-registration

Written 2026-12-31, **before any model was fitted and before any backtest was run**. The repo
holds no model code at this date; `git log` is the timestamp. Changing anything in this file
after results exist requires a new row in `DECISIONS.md` that names D-016 and says what changed
and why.

This exists because the expected result is a null, and a null that was specified after seeing
the data is not a result.

## The question

Do exogenous economic and environmental covariates add forecasting skill over persistence for
weekly maritime chokepoint transit counts at 2 and 4 weeks ahead, when no shipping telemetry is
used as a predictor and every covariate is keyed by its publication date?

## Primary target

Weekly `n_total` from IMF PortWatch (D-002). `capacity` is secondary and reported separately.

## Benchmark

**The strongest naive baseline for that series and horizon.** Not last-value naive, and not
the trailing 4-week mean everywhere. Measured WAPE across the headline chokepoints is
3.9-7.9%, and whichever baseline wins, it uses the telemetry this project forbids itself.

For five of the six headline series that strongest baseline *is* the trailing 4-week mean.
**Panama is the exception** and it is named here rather than discovered later: the trailing
52-week mean beats the 4-week mean there at both horizons — 4.8 against 4.9 at h=2 and 4.9
against 5.6 at h=4 — in the published table and in this repo's reproduction of it alike.
RESEARCH §6 gives the reason in its own note: Panama weekly counts have almost no
autocorrelation at 4 weeks, so with nothing to extrapolate the better estimator of the
level is the one averaged over more weeks, and a 4-week window is largely averaging noise.

This is not a cosmetic correction. Panama is co-primary (D-003, D-015), and clearing the
4-week mean's 5.6% at h=4 by the equivalence margin below lands at 5.04%, which is still
worse than the 4.9% a 52-week mean already achieves. Benchmarking Panama on the 4-week mean
would let a model pass this pre-registration while losing to an average.

The trailing 4-week mean is still computed and reported for every series and horizon, and
remains the benchmark for Hansen's SPA test over the pool, so the amendment adds a stricter
bar at Panama without removing any number that was previously promised.

> **Amendment note (D-023), 2026-12-31.** This section was rewritten on the day S01 landed
> the loader, **before any model was fitted and before any backtest was run** — the repo
> still contains no model code, and `git log` is the timestamp. It is the amendment this
> file's own preamble contemplates, made at the only point where it is free: the figures it
> responds to were published in RESEARCH §6 by the S00 research pass and were not produced
> by any model of ours. The original wording, "the trailing 4-week mean, not last-value
> naive", is preserved in this note so the change is legible.
>
> **Signed off by Dom on 2026-12-31**, after the amendment was put to him with the
> alternative — leave the single 4-week-mean bar and report the Panama discrepancy as a
> caveat instead. He chose the amendment. D-023 carries his name.

## Headline comparison

Exogenous-only against the trailing 4-week mean, at horizons 2 and 4 weeks, on
`n_total`, per chokepoint, scored per regime (RESEARCH §5). The exogenous-plus-lags variant
runs alongside so the cost of the constraint is visible (D-001), labelled as the variant that
breaks the premise.

## Equivalence margin

**Δ = 10% relative WAPE.**

Pre-set and justified operationally, not chosen to fit an outcome: a 10% relative improvement on
a 5% WAPE series is half a percentage point of absolute error on a weekly transit count of
roughly 30 ships, i.e. under one ship a week. No routing, chartering or inventory decision
changes on that, so an improvement smaller than Δ is not an improvement anyone would act on.

The claim this supports: if the HAC 90% confidence interval on the relative loss differential
lies entirely inside ±Δ, exogenous data and persistence are **equivalent within a margin that
matters operationally**. That is a positive statement. A bare failure to reject is not.

## Power

Every headline table reports, per series and horizon:

- the number of forecast origins,
- the minimum detectable effect at 80% power, computed from the observed HAC standard error of
  the loss differential,
- and the sentence it licenses: *we can rule out improvements larger than X%; we cannot rule
  out improvements smaller than X%.*

With ~250 origins and overlapping 4-week forecasts the effective sample is nearer 75. That is
stated, not hidden.

## Tests, fixed in advance

- Diebold-Mariano with the Harvey-Leybourne-Newbold adjustment, horizon passed explicitly so
  the Newey-West lag count is right for overlapping forecasts.
- Hansen's Superior Predictive Ability test over the whole model pool, benchmark = trailing
  4-week mean, stationary bootstrap with a Politis-White optimal block length.
- The Model Confidence Set, reporting its **size** as well as its membership. A 90% set
  containing every model means the data cannot distinguish anything, which is itself the
  finding.
- Benjamini-Hochberg across the series × horizon family.
- Two-one-sided tests against Δ, on HAC standard errors.

Borrowed from biostatistics: there is no established equivalence-testing procedure in the
forecasting literature. The README says so.

## Model pool, fixed in advance

Last value, 4-week mean, 52-week mean, seasonal naive, ETS, SARIMA, SARIMAX with exogenous
regressors, pooled LightGBM. Adding a model to the pool after seeing results is a new decision
row.

## Falsification exhibits

Run whatever the outcome:

- **Perfect-foresight covariate oracle.** Realised future covariate values fed to the model. If
  it still loses to the trailing mean, the covariates carry no signal and no model will find
  one.
- **Leave-one-covariate-out**, by family.
- **Circular-shift placebo** — covariates shifted by a random number of weeks, wrapping around,
  not i.i.d. permutation, which would break autocorrelation and push the model off its training
  manifold.
- **Random-date placebo** for the announced draft restrictions, season-matched, 1000 draws.
- **Forecastability first:** spectral entropy and permutation entropy reported *before* the
  results, with the stated caveat that neither yields a bound on achievable skill.

## Scoring rules, fixed in advance

WAPE as the operational metric; MASE with `seasonality=1`, the M4 weekly convention; RelMAE
against the named benchmark. Rolling origin, expanding window, 156-week minimum train, refit at
every origin. No random split, ever. Hormuz after 2026-03-01 is out of headline scoring (D-007).

## What would make this project report skill

A relative loss differential whose HAC 90% interval lies **below** −Δ on at least one chokepoint
and horizon, surviving the SPA test over the pool and Benjamini-Hochberg across the family, with
the effect not reproduced by the circular-shift or random-date placebos.

Anything less is reported as a null.

## S05 specification, fixed before the first covariate backtest

Written 2026-12-31 and committed **before** any covariate model was scored on real data. The
only real-data forecasts made before this commit were a four-model smoke test at one origin
(7 Jan 2024), run to check that the design matrix assembles; no WAPE was computed from it.
Nothing below changes the sections above. It pins the choices they left open.

- **Series and horizons.** Panama (`chokepoint2`), `n_total`, h = 2 and 4, PortWatch snapshot
  2026-12-31, rolling origin, expanding window, 156-week minimum train, every origin (step 1).
- **Benchmark.** The trailing 52-week mean at both horizons (D-023, D-036). The trailing 4-week
  mean is reported beside it and is the SPA benchmark, as above.
- **Covariates.** Feature snapshot 2027-01-01, the `acp_advisories` and `gatun` families. The
  gatun projection features are refused by the pre-flight (D-032) and are dropped explicitly,
  with the drop printed. SCA features describe Suez and are not given to the Panama models.
- **Exogenous-only** means `sarimax_exog` (OLS on covariates) and `gbm_exog` (LightGBM),
  defined in D-037. Both are headline models. The model count is stated beside every p-value,
  and BH runs per model across the series x horizon family. `sarimax_lags` and `gbm_lags` are
  the plus-lags variants that break the premise (D-001), reported beside them and labelled so.
- **No tuning.** LightGBM hyperparameters are the constants in `models/gbm.py`, and the SARIMAX
  order is (1,0,1) as in the baseline pool. Neither changes after results exist without a new
  decision row.
- **Sign convention.** Code reports `rel_improvement = 1 - WAPE_model / WAPE_bench`, positive
  when the model is better, so "the interval lies below -Δ" in the skill criterion above reads
  `ci90_low > +Δ` in `stats/tests.py`.
- **Exhibits run on the same protocol.** The oracle uses the same four models. The ablation and
  the circular-shift placebo use the two exogenous-only models; the placebo uses `sarimax_exog`
  at 200 shifts and `gbm_exog` at 20, because LightGBM refits at every origin. The random-date
  placebo uses 1000 season-matched draws of the Neopanamax draft-restriction episodes
  (announced draft below the locks' 50 ft design draft).

> **Amendment note (D-040), 2026-12-31, made after the S05 results were seen, and decided
> by Dom.** The Benchmark section's rule ("the strongest naive baseline for that series and
> horizon") and its named Panama instance (the 52-week mean, D-023) disagreed on the S05
> scored window. Dom ruled that **the rule binds, evaluated on the scored window**, so
> Panama's bar is the trailing 4-week mean. This amendment is stricter, not looser: under
> the named instance, `gbm_exog` at h=2 met the skill criterion on paper, and under the rule
> nothing does. The 52-week mean comparison stays published in `results/s05_panama.json`
> (`vs_mean52_superseded_bar` and `spa_vs_mean52_superseded_bar`), so the change is legible.

## S07 specification, fixed before the first Suez covariate backtest

Written 2027-01-01 and committed **before** any covariate model was run on Suez. The only
real-data forecasts on the S07 series before this commit are the **baseline-only** run in
`scripts/run_s07_bar.py` (`results/s07_bar.json`), made to fix each series' benchmark as
D-040 requires. No covariate model was fitted on any S07 series before this commit. Nothing
below changes the sections above.

- **Series and horizons.** Suez (`chokepoint1`), `n_total`, h = 2 and 4, PortWatch snapshot
  2026-12-31, the S05 protocol unchanged: rolling origin, expanding window, 156-week minimum
  train, every origin.
- **Benchmark.** The strongest naive baseline on this window per horizon, read from
  `results/s07_bar.json` (D-040): the **trailing 4-week mean at both horizons**, 4.97 / 6.03
  WAPE over 259 / 257 origins. "Naive" means the four of `baselines.NAIVE_BASELINES` (`last`,
  `mean4`, `mean52`, `snaive`); ETS and SARIMA are run beside them but are not the bar. ETS
  comes within noise of the bar at h=4 (6.01 against 6.03), so it is quoted beside every
  Suez h=4 result, and SPA over the whole pool, ETS included, is the check on it. The full
  baseline suite is reported beside the bar.
- **Covariates.** Feature snapshot 2027-01-01, the `sca_circulars` family only: dues changes,
  rebates and route exemptions, and surcharges, each at 2 and 4 weeks of lead. ACP and Gatun
  features describe Panama and are not given to the Suez models. **No security or
  geopolitical covariate is in this set**, so the Red Sea diversion, the largest move in the
  window, is not something these covariates can see; that is stated beside every Suez result.
- **Models.** The S05 four: `sarimax_exog` and `gbm_exog` (headline), `sarimax_lags` and
  `gbm_lags` (the D-001 variants that break the premise, labelled so). Same constants, same
  (1,0,1) order, no tuning.
- **Regimes.** Reported per regime: `baseline` and `red_sea_diversion` (from 2023-12-16).
- **Exhibits on the same protocol.** The nested oracle (D-042) with the same four models.
  Leave-one-family-out over `sca.dues`, `sca.rebates` and `sca.surcharges`. The circular-shift
  placebo, `sarimax_exog` at 200 shifts and `gbm_exog` at 20, with the **distinct** shift count
  reported (audit c3). **No random-date placebo for Suez:** it needs a discrete episode class
  fixed in advance, as Panama's draft restrictions were, and SCA toll changes have none.
- **The comparison.** Panama vs Suez is read as the D-015 test: announced policy with lead
  time at both canals. The skill criterion is the one above, per series. A null at both is
  reported as a null at both; a difference between them is reported only if one series meets
  the criterion and the other does not.

## S07b specification: five more series on the shared covariates, fixed before any of them is run

Written 2027-01-01 and committed **before** any covariate model was fitted on Bosporus,
Bab el-Mandeb, Malacca, Cape, Gibraltar or Hormuz. The only real-data forecasts on these
series before this commit are the **baseline-only** run in `results/s07_bar.json`, which
fixed each bar under D-040. Nothing below changes the sections above.

- **Series.** Bosporus (`chokepoint3`), Bab el-Mandeb (`chokepoint4`), Malacca
  (`chokepoint5`), Cape of Good Hope (`chokepoint7`) and Gibraltar (`chokepoint8`) are the
  headline five. Hormuz (`chokepoint6`) runs on the same protocol and is reported
  separately, with the D-007 exclusion from 2026-03-01 applied by `results.headline_rows`.
  `n_total`, h = 2 and 4, PortWatch snapshot 2026-12-31. The S05 protocol is unchanged:
  rolling origin, expanding window, 156-week minimum train, every origin.
- **Benchmark.** The strongest of the four naive baselines on the scored window, per series
  and horizon, from `results/s07_bar.json`. That is the **trailing 4-week mean for every
  series at both horizons.** ETS beats it at Gibraltar (3.71 / 3.87 against 3.75 / 4.07) and
  at Hormuz (9.05 / 10.57 against 9.37 / 10.85), and comes within 0.01pp of it at Malacca
  h=2, so for those series it is quoted beside every result. SPA over the whole pool, ETS
  included, is the check on it. The full baseline suite is reported.
- **Covariates: one rule for every series, chosen without looking at any of them.** Feature
  snapshot 2027-01-01, `features_shared.parquet`. A series gets (a) its **own** Open-Meteo
  point (`openmeteo.<place>.`: wave height max and weekly mean, wind gust max, mean daily max
  wind speed), and (b) every feature that describes no single place: `economic.` (GPR index,
  acts and threats; trade policy uncertainty; GSCPI; OECD CLI for global, US, China, Europe
  and Asia), `enso.` (CPC alert status and probabilities, ONI, weekly Niño-3.4 SST and
  anomaly), and `calendar_features.` (China holidays and make-up workdays, Ramadan days, US
  grain marketing years). About 28 features, fewer after D-032's unreachable-feature drop.
  No series gets another place's weather, and no per-series selection is made, because a
  per-series choice made now would still be a choice among features I know something about.
  EIA (no key) and CDS seasonal (no account) are absent. **Nothing here is announced policy
  with lead time**: every feature is a state observed by the origin, or a calendar known
  in advance. So this run tests D-015's other half, whether weather and macro data
  carry skill where no canal authority announces anything.
- **What the covariates cannot see.** No covariate describes the Red Sea attacks directly.
  The GPR indices are the only global-risk series, and they are not specific to any
  chokepoint. This is stated beside every Bab el-Mandeb and Cape result.
- **Bosporus truth drifts.** S07's validation found PortWatch's Bosporus count falling from
  about -7% against the ministry's count through 2022 to -22 to -31% in 2026. A model that
  tracked that drift would be learning measurement error. It is stated beside every
  Bosporus result, and no correction is applied.
- **Models.** The S05 four, per series (D-045): `sarimax_exog` and `gbm_exog` (headline),
  `sarimax_lags` and `gbm_lags` (D-001, labelled as breaking the premise). Same constants,
  same (1,0,1) order, no tuning. Pooled LightGBM is **not** run here (D-049).
- **Regimes.** Per `regimes.REGIME_WINDOWS`: `red_sea_diversion` at Bab el-Mandeb and Cape,
  `red_sea_blockade_2026` at Bab el-Mandeb, `cape_decline_2026` at Cape, `hormuz_war` at
  Hormuz, and `baseline` everywhere.
- **Exhibits on the same protocol.** The nested oracle (D-042). Leave-one-family-out over
  the four source families `openmeteo`, `economic`, `enso` and `calendar_features`. The
  circular-shift placebo, `sarimax_exog` at 200 shifts and `gbm_exog` at 20, with distinct
  shifts reported. No random-date placebo: none of these series has an episode class fixed
  in advance.
- **Reading across series.** Benjamini-Hochberg across the headline family: the five series
  × two horizons × the two exogenous-only models, 20 cells (Hormuz is not in it). A series
  shows skill only if a cell meets the skill criterion above after that correction. A null
  at all five is reported as a null at all five, and it does not become "weather has no
  signal" unless the oracle also loses at every series. A difference between series is
  reported only if one meets the criterion and another does not.
