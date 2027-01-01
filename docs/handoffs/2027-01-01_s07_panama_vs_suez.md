# Handoff S07: Panama vs Suez, the Bosporus validation, and the shared covariates

**Date:** 2027-01-01 | **Session:** S07 | **Commit:** see `git log` (this handoff's commit) | **Pushed:** yes

## Done
- **Audit stragglers closed before S07 used them** (`c701252`): a1 monthly `_leadNm` routing
  (D-043), b4 Hormuz exclusion in every comparison, b5 the three-case power sentence (D-044).
- **Suez bar fixed before any Suez result** (`da16e63`, D-040): `run_s07_bar.py` ran the
  baseline suite on all eight series (`results/s07_bar.md`). mean4 is strongest at Suez at both
  horizons (4.97 / 6.03); ETS edges it at h=4 by 0.02pp and is quoted beside it. S07 spec
  appended to `PREREGISTRATION.md`, with SCA ablation families (D-046) and `panel.py`.
  D-045: LightGBM stays per series.
- **Suez scored on the S05 protocol: a null, like Panama** (`0029b84`, `results/s07_suez.json`).
  `gbm_exog` 6.19 / 7.54 against mean4 4.97 / 6.03; 90% CI upper bounds -14% / -9%. SPA
  p_consistent 0.95 / 0.75. Per regime it loses in both `baseline` (4.62 vs 3.68 at h=2) and
  `red_sea_diversion` (7.96 vs 6.42). The nested oracle adds nothing at h=2, because every SCA
  feature is already a usable lead there. The circular-shift placebo still puts the true
  alignment ahead (`gbm_exog` p = 0.048, at the floor for 18 distinct shifts), so the SCA
  covariates carry some information, just less than persistence.
- **PortWatch validated at Bosporus** (`3814381`, D-047, `results/s07_validation.json`):
  93 months against the Istanbul Strait vessel counts. Median ratio 0.93, median |diff| 7.0%,
  Pearson 0.80, bias -10.4%. The gap drifts: about -6 to -7% through 2022, then -14% (2024),
  -16% (2025), -22 to -31% (2026). **The target's measurement error is not stationary.**
  Per-month counts stay gitignored (all rights reserved).
- **Shared covariate families pulled** (`6ebd385`): Open-Meteo 34, economic 10 (EIA skipped,
  no key), ENSO 9, calendar 5, in `features_shared.parquet` so the pinned `features.parquet`
  hash is unchanged. Two parser fixes (ENSO view-source dump, holiday-cn future year).
- **Figure** (`4cab667`, D-048): `docs/img/panama_vs_suez.png` + sidecar JSON, built by
  `scripts/make_figures.py` from the committed results. matplotlib 3.11.2 added.

## Verified
- `conda run -n ceo_stim python scripts/heavy.py pytest -q -m "not slow and not network"`
  → **527 passed, 82 deselected in 30.6s**. `ruff check .` → all checks passed.
- `tests/test_figures.py`: 4 pass. The sidecar equals the values rebuilt from the results
  JSON, and the title claim is tested.
- Slow suite NOT re-run this session after the figure commit (the figure touches no model code).

## Broken or unfinished
- **ACP (Panama) validation not run.** `validation.target_family.acp_monthly_from_fytd`
  and its tests exist, but no real ACP FY-to-date series was fetched, so
  `s07_validation.json` covers Bosporus only. PLAN named two series.
- **The five-series generalisation is not done.** The shared features now exist, which was
  D-045's blocker, but no covariate model has run on Bab el-Mandeb, Malacca, Cape, Gibraltar
  or Bosporus. That needs its own PREREGISTRATION section first (bars are already in
  `s07_bar.json`; Gibraltar's strongest baseline is ETS, not mean4, at both horizons, and
  Hormuz's is ETS too).
- No write-up paragraph for the comparison yet (S09 owns prose; the figure title carries it).

## Learned the hard way
- The figure test caught an overclaim: Panama `sarimax_exog` at h=4 has CI [-35%, +3.6%],
  so "every interval excludes an improvement" is false at Panama. The defensible sentence
  is "every exogenous-only point estimate is below zero and no interval lies wholly above
  it". `test_figures.py` pins that one open interval by name.
- The Suez covariates cannot see the Red Sea diversion, the largest move in the window
  (no security covariate in the set). Say so beside every Suez number.
- Don't run `build_features.py` on a new date: it would replace the pinned
  `features.parquet` with a frame lacking ACP, Gatun and SCA. Shared families go through
  `build_shared_features.py`.

## Next exact step
Write the PREREGISTRATION section for the five-series run (series, bars from
`results/s07_bar.json` with Gibraltar on ETS checked under D-040's naive-only rule, the shared
feature families, and whether pooled LightGBM now becomes meaningful under D-045), commit it,
then extend `panel.SERIES_FAMILIES` and run `scripts/run_s07.py` per series.
