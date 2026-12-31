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
