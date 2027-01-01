# Handoff S05: Panama models, the oracle and the placebos

**Date:** 2026-12-31 | **Session:** S05 | **Commits:** `620063a`, `43d88a4`, and this one | **Pushed:** yes

## Done

**The question was whether announced ACP policy and Gatun lake level forecast Panama
transits 2-4 weeks ahead better than persistence. Against the strongest baseline on the
scored window, they do not. Even with perfect foresight they do not. The covariates do
carry real signal relative to no information, and the placebos show it.** One
pre-registration conflict decides how the headline reads (D-039). It is Dom's call.

**Lead-owned, frozen before the builders and before any real-data score (`620063a`):**
- `models/design.py` (D-037): every design row holds what was known h weeks before the week
  it describes. Lead features are usable only if their lead is at least h. State features
  are joined as-of on `available_at`. "Nothing announced" stays missing: trees read the
  NaN, and linear models get a `__present` indicator. No "normal capacity" is imputed.
- `models/sarimax.py` (`sarimax_exog` = OLS, `sarimax_lags` = SARIMAX(1,0,1)+X) and
  `models/gbm.py` (`gbm_exog`, `gbm_lags`, with fixed untuned params), plus `covariate_pool`.
- `stats/tests.py`: HAC interval on the relative WAPE differential, MDE80, DM (HLN,
  `horizon` passed, lags `max(h-1, ceil(n^(1/3)))`), TOST, BH, Hansen SPA and the MCS via
  `arch`, with the block length from `optimal_block_length`.
- `PREREGISTRATION.md` gained its S05 specification in the same commit, ahead of the results.
- D-036 (PLAN text now names the 52-week mean), D-037, D-038 (`arch` 9.0.0, plus
  `llvm-openmp`, because LightGBM could not import: `libomp` was missing).

**Two builders, in parallel (`43d88a4`):** A wrote `experiments/oracle.py` and
`experiments/ablation.py`, and B wrote `experiments/placebo.py`. I re-ran all their tests and
spot-checked the p-value, effect and filter logic. `scripts/run_s05.py` runs it all in
stages.

## The numbers (`results/s05_panama.json`, Panama `n_total`, 259 / 257 origins at h=2 / 4)

Forecastability, reported first: spectral entropy 0.80, permutation entropy (order 3)
0.99. Both are near the noise ceiling, and neither bounds skill.

| WAPE % | h=2 | h=4 |
|---|---|---|
| mean52 (the **named** bar, D-023) | 8.98 | 9.35 |
| **mean4** (the **strongest** baseline on this window) | **5.24** | **5.67** |
| last / ETS / SARIMA | 5.41 / 5.26 / 5.65 | 6.32 / 5.84 / 6.40 |
| `sarimax_exog` | 7.05 | 6.57 |
| `gbm_exog` | 6.13 | 6.86 |
| `sarimax_lags` / `gbm_lags` (break the premise) | 6.59 / 6.65 | 6.71 / 8.31 |

- **Against mean4:** every covariate model is worse. `gbm_exog` at h=2 sits at -17.1%, with a
  90% CI of [-32.4%, -1.8%] and an MDE80 of 26%, so **an improvement of any size is ruled
  out**. At h=4 it is -21.0%, CI [-37.0%, -5.1%]. SPA with the benchmark mean4 gives
  p_consistent 0.91 / 0.96. The MCS at 90% holds {ets, last, mean4, sarima} at h=2, with
  no covariate model in it. At h=4 it holds 7 of 10 models, so the data cannot separate
  much there.
- **Against mean52:** `sarimax_exog` +21.5% / +29.8% and `gbm_exog` +31.7% / +26.6%. At h=2,
  `gbm_exog` has a CI of [12.8%, 50.6%], a BH-adjusted p of 0.013 and SPA p 0.009. **The persistence
  baselines beat mean52 by more (32-42%)**, so this is "anything adaptive beats a 52-week
  average after a level shift", not covariate skill.
- **Per period:** before 2023-10, mean52 really is the best naive baseline (3.78 / 3.87), and
  `sarimax_exog` at h=4 is about 10% under it (3.50). From 2023-10, mean52 is 12.1 / 12.6. In
  the acute drought, where announced policy should pay most, the exogenous-only models
  score 11.8-16.1 against last value's 6.6 / 8.8.
- n_eff runs 49-71 against about 258 origins, close to the ~75 the plan predicted.

**Falsification exhibits**
- **Oracle.** `gbm_exog` with realised covariates scores 5.93 / 6.52, a gain of only 0.2 / 0.3
  points, and **still loses to mean4**. By the project's own rule, these covariates carry no
  signal beyond persistence for this model. **Caveat:** the SARIMAX oracle gets *worse*
  (9.2 / 9.9). Under the oracle every lead becomes usable, and the OLS then fits
  near-collinear lead2w and lead4w columns plus a concurrent lake level, so for a linear
  model the oracle is not a clean upper bound. This is stated, not fixed.
- **Ablation.** Slots carry the most (+0.5 / +0.1 points for gbm, +0.6 / +0.8 for sarimax
  when dropped). For `sarimax_exog`, dropping gatun or draft **improves** WAPE, by
  -0.8 / -0.25 and -0.9 / -0.1 points. With no covariates at all (the training mean) the
  models score 8.67 / 8.76.
- **Circular-shift placebo.** `gbm_exog`'s true alignment beats all 20 shifts at both
  horizons: p = 0.048, the floor for 20 draws. `sarimax_exog` does not (p 0.95 / 0.24 at 200
  shifts).
- **Random-date placebo.** Neopanamax draft restrictions (announced < 50 ft) coincide with
  transits 3.04 / day below their trailing 52-week mean, against a season-matched placebo
  90% band of [-2.35, +2.11]: **p = 0.013, but from only 5 episodes.**

**Reading:** the announced-policy channel is real, because the placebos and the ablation
find it. It is not worth more than persistence at 2-4 weeks, because the target already
shows a restriction within a week or two of its announcement, and a 4-week mean follows it.

## Verified

```
conda run -n ceo_stim python -m pytest -m "not slow and not network" -q -p no:xdist
                                  -> 487 passed, 75 deselected in 44s (before the report stage)
conda run -n ceo_stim ruff check . -> All checks passed!
python scripts/heavy.py python scripts/run_s05.py main       -> 5,160 forecasts, ~5 min
python scripts/heavy.py python scripts/run_s05.py oracle ablation placebo report
```

**Not verified:**
- There is **no test pinning the numbers** in `results/s05_panama.json`, because they need the
  real snapshot. A slow test belongs in S06 or S08, and none of these numbers is in the README yet.
- MASE and RelMAE were computed in the report's regime scoring but not read.
- `gbm_lags` at h=4 (8.31) is worse than `gbm_exog`. I did not investigate it, because
  investigating would be tuning.

## Broken or unfinished

- **D-039 is open, and it decides the headline.** Dom: is Panama's bar the *rule* ("strongest
  naive baseline", which on this window is mean4) or the *named instance* (mean52)? The
  recommendation is the rule, which gives a null. Until then, neither comparison is the headline.
- The circular placebo for `gbm_exog` used 20 shifts, so p cannot go below 0.048. 100 shifts
  would take about 25 minutes under `heavy.py`.
- The SARIMAX oracle problem above. A cleaner linear oracle would pick the shortest lead per
  measure instead of all of them. That is a design change and needs a row.
- "Pooled" LightGBM is fitted per series. The harness hands over one series, and pooling is
  an S07 harness change for the lead.
- The Forecaster does not know which chokepoint it is forecasting, so the run script filters
  features by family. S07 needs a geography-aware route.
- All S03/S04 open questions for Dom remain: the SCA fixture, the CDS/EIA keys, `truststore`,
  the idea scout never ticking, and `connect-chrome`.

## Learned the hard way

- **A benchmark chosen on one window can invert on another.** D-023's 52-week mean was right
  for the §6 window and wrong for the scored one, because the scored one contains the event.
  Any benchmark named in advance should be re-checked on the scoring window *before*
  results are read. S07 should do that for Suez first.
- **Under the oracle, more columns is not more information for OLS.** An oracle exhibit has to
  hold the feature set fixed, or it measures overfitting.
- zsh does not word-split `$F`. Use an array, `F=(a b); git add "${F[@]}"`.
- Under `heavy.py`, run Python with `-u`, or the log stays empty until exit.

## Next exact step

Get Dom's decision on **D-039**. Then start **S06** (audit round 1, three reviewers), with
these briefs: (1) the design matrix and harness for leakage, especially the as-of join and
the oracle path; (2) `stats/tests.py` against the PREREGISTRATION wording; (3) the
experiments modules. Add a slow test that pins `results/s05_panama.json`.

## Addendum, same session: Dom resolved D-039

Dom ruled that **the rule binds, and mean4 is Panama's bar** (D-040, which supersedes D-023's
exception). The change:
- `results.BENCHMARK` is now empty, so every series falls through to `mean4`.
- `tests/test_backtest.py` now pins the new bar. It also pins that the pre-drought published
  table departs from it at Panama and nowhere else.
- `test_research_baselines.py` still pins the §6 fact that mean52 wins before 2023-10, unchanged.
- PREREGISTRATION carries an amendment note saying this came after the results were seen,
  and that it is the stricter reading.
- The project CLAUDE.md rule and the PLAN S05 text now name mean4.

`results/s05_panama.json` was regenerated. Its headline is now against mean4. The mean52
comparison stays under `vs_mean52_superseded_bar` and `spa_vs_mean52_superseded_bar`.

**Headline, as it now stands: a null.** Every covariate model loses to mean4. The oracle's
90% upper bound on improvement is +2.7% (h=2) and +2.9% (h=4), well inside the 10% margin, so
even perfect foresight of these covariates cannot deliver an improvement anyone would act on.

Verified: 487 fast tests pass, `ruff` is clean, and the report was regenerated.
