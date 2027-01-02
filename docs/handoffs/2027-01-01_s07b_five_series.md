# Handoff S07b: five more series, the ACP validation, and S07 closed

**Date:** 2027-01-01 | **Session:** S07 (second half) | **Commit:** see `git log` (this handoff's commit) | **Pushed:** yes

## Done
- **S07b pre-registered before any run** (`83ec71b`, PREREGISTRATION "S07b specification"):
  headline five = Bosporus, Bab el-Mandeb, Malacca, Cape, Gibraltar; Hormuz run but reported
  apart (D-007). The bar is mean4 everywhere (D-040, naive-only), with ETS quoted beside it where
  it is better. Covariates: own `openmeteo.<place>.` plus `economic.`, `enso.`,
  `calendar_features.` (28 each). BH across the 20 headline cells. LightGBM per series (D-049).
- **Cross-series reading written before the results** (`abed8f2`): `crossseries.py`,
  `scripts/summarise_s07b.py` → `results/s07b_summary.{json,md}`.
- **All-series figure** (`0fdca64`): `docs/img/all_series.{png,json}`, eight series.
- **Panama validated against the ACP** (`b1fc033`, D-050): 54 months of the ACP's monthly
  operations summaries, self-checked (beam classes sum to the total; total matches the daily
  average within 1%). Median ratio 0.93, r = 0.95, bias -7.4%; -5 to -6% a year through 2025,
  -9.7% in 2026. Aggregates only are committed.
- **S07b run and read** (this commit): six series × main, oracle, ablation, placebo, report,
  about 80 minutes a series under `heavy.py`.
- **D-051**: `survives_bh` now also requires the model to be ahead (DM is two-sided).

## The result: a null at all five, and the oracle fails at all five
| WAPE % (h=2 / h=4) | **mean4 (the bar)** | ETS | `sarimax_exog` | `gbm_exog` | `gbm_exog` nested oracle |
|---|---|---|---|---|---|
| Bosporus | **7.43 / 7.94** | 7.44 / 8.14 | 8.50 / 10.69 | 8.34 / 8.71 | 7.30 / 8.17 |
| Bab el-Mandeb | **5.46 / 6.81** | 5.64 / 6.83 | 11.06 / 21.20 | 11.08 / 14.62 | 11.51 / 15.01 |
| Malacca | **2.93 / 3.13** | 2.94 / 3.17 | 4.05 / 7.77 | 3.71 / 4.49 | 3.51 / 4.49 |
| Cape | **6.43 / 7.63** | 7.21 / 8.19 | 11.52 / 15.97 | 10.23 / 11.25 | 9.72 / 10.70 |
| Gibraltar | **3.75 / 4.07** | 3.71 / 3.87 | 4.27 / 7.06 | 4.12 / 4.62 | 3.86 / 4.35 |
| Hormuz (not headline, 216/214 origins) | **9.37 / 10.85** | 9.05 / 10.57 | 10.45 / 18.13 | 11.22 / 13.33 | 9.55 / 11.72 |

259 / 257 origins for the five headline series.

- Verdict under the pre-registered reading: **a null at every series, and the oracle does not
  clear the margin at any of them.** No cell has `ci90_low > 0`, let alone > 0.10.
- Closest to the bar: Bosporus `gbm_exog` h=4, -9.6% [-18.8, -0.5], and Gibraltar `gbm_exog`
  h=2, -9.9% [-17.3, -2.4]. The Bosporus oracle is the only oracle point estimate above zero
  (h=2, +1.7% [-9.2, +12.6]).
- **Bab el-Mandeb is twice the bar's error.** The shared covariates cannot see the Red Sea
  crisis, as the pre-registration warned. Cape, the diversion's other end, is the next worst.
- Gibraltar h=4 SPA p = 0.046 comes from **ETS**, a baseline, not from any of our models. The 90%
  model confidence set keeps ETS alone. Quote ETS beside the bar at Gibraltar, as registered.
- Circular-shift placebo: the true alignment beats the shifts at p < 0.10 in 5 of 20 headline
  cells (Bosporus 3, Gibraltar 1, Malacca 1). There is some alignment signal, but far less than
  persistence carries.
- Together with Panama and Suez: **no exogenous-only model beats the trailing 4-week mean at
  any of seven chokepoints.**

## Verified
- `pytest -q -m "not slow and not network"` → **540 passed, 82 deselected in 28.1s**.
- `heavy.py pytest -q -m "slow and not network"` → **75 passed in 21.8s**.
- `ruff check .` → all checks passed.
- `tests/test_figures.py`: the all-series sidecar test now runs (no longer skipped).

## Broken or unfinished
- Pooled LightGBM across series was not run (D-049 defers it to its own pre-registration).
  Given that the oracle fails everywhere, it is low priority.
- No write-up prose for the seven-series result. S09 owns the prose.
- Bosporus truth drifts (-22 to -31% in 2026, D-047), and Panama's gap widens in 2026 too.
  Note the target's non-stationary error beside every number.

## Learned the hard way
- A two-sided test in a "survives" column will flag significantly-worse models. Put the
  direction in the rule, not in the reader's head (D-051).
- Budget about 80 minutes a series for the full S05 protocol on this Mac. The 200-shift SARIMAX
  placebo is most of it.

## Next exact step
S08, showcase hardening: `Makefile`, `scripts/aggregate.py` → `results/headline_metrics.json`
and `results/backtest_scores.csv` with provenance, and `tests/test_published_results.py`.
See PLAN S08.
