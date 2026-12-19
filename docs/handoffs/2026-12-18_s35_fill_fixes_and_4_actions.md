# Session 35 Handoff — Fill-Rate Fixes & All 4 Portfolio Deployment Actions (D-099 / EXP-029)

- **Date:** 2026-12-18
- **Branch:** `vibe/quant_trader`
- **Active slots (10 / 10 trained, 0 stubs):** `svm_relevance@1`, `llm_news@2`, `delta_mlp@1`, `vote_mlp@4`, `vote_cnn1@6`, `vote_cnn2@7`, `vote_transformer@4`, `vote_polymarket@4`, **`meta_learner@10`**, `market_transformer@3`.

## What Was Done
1. **Fill-rate fixes (`configs/execution.yaml`, `src/qt/execution/{pricing,stops,cycle}.py`, `src/qt/models/market_transformer/job.py`):**
   - Added `anchor_ref_price()` so `market_transformer@3` and ATR fallback limits anchor to live `mid_last` on crypto and overnight gap-up buys / gap-down sells while preserving `decision_price = prior_close`.
   - `arm_stops()` no longer cancels buys on protected core tiers (`crypto_core`, `anchors`, `defensive`) after `entry_max_open_min`.
   - Raised `entry_max_open_min: 15 -> 60` and added `held_add_target_quantile: 0.85` for buys adding to stop-bearing held positions.
2. **Action 1 — Instant-fill reconcile race (`src/qt/execution/{reconcile,cycle}.py`):**
   - `reconcile()` inherits `proposed_orders.tier` from non-dead buy orders submitted within the last 24h when `/v2/positions` reflects a fill before `/v2/account/activities/FILL` publishes it.
   - `apply_fills()` upgrades any existing `unknown` position's tier to `proposed_orders.tier` on buy fill.
   - Repaired live Postgres `positions` for `SHY` (`6.0`) and `VTI` (`0.183097461`) from `unknown` -> `supports` (`stop_price = NULL`).
3. **Action 2 — `meta_learner@10` conviction calibration (`src/qt/models/meta/{calibrate,job}.py`, `configs/models.yaml`, `configs/rules.yaml`):**
   - Replaced pooled single-slice step isotonic (`0.4667` plateau) with per-market (`equity` vs `crypto`) monotone L2-regularized `Platt1D` fitted on all pre-holdout OOF folds (`EXP-029`).
   - OOF results (19 folds, 790,621 tokens): `spearman_ic` **`+0.01352`** (+33% vs `@7` `+0.01019`), fold LL `0.70469` (`0.69304` full-OOF), Brier `0.25498` (`0.24993` full-OOF), full-OOF ECE **`0.00699`** (7.2× lower), D10−D1 `+5.25 pp`.
   - Activated `meta_learner@10` off `meta_learner@7` and recalibrated `configs/rules.yaml` `min_c` / `signal_exit_c` / `hysteresis_exit_c` to honest directional probability scales (`leaders: 0.51`, `standards: 0.50`, `satellites: 0.495`, `crypto_risk: 0.465`, `opportunity/asymmetric: 0.515`, `hysteresis_exit_c: 0.47`).
4. **Action 3 — `anchors` eligibility tuning (`configs/rules.yaml`):**
   - Relaxed `eligibility.anchors` (`min_market_cap_usd: 75e9`, `max_vol_252d: 0.35`, `beta_range: [-0.5, 1.2]`, `min_fcf_margin: 0.08`, `max_net_debt_ebitda: 2.5`, `min_quality_rank: 0.6`, keeping `fcf_positive_quarters: 4`).
   - Qualifying blue-chips jumped from `0 / 503` -> `14 / 503` on `2026-12-18` (top-2: `CL`, `CTAS`).
5. **Action 4 — `hmm_p_stress` v2 (`configs/features.yaml`, `configs/rules.yaml`, `src/qt/features/{build.py,regime/}`):**
   - Diagnosed `v1` full-covariance heteroscedastic variance trap on raw 21d `spy_rvol` (missed Nov 20 crash at `0.026`, stuck at `0.992` on calm Dec 18).
   - Bumped `regime.version: 1 -> 2` (`covariance: diag`, `vol_window: 10`, `log_vol: true`; pre-holdout panic recall `46.7% -> 93.3%`, calm FP `3.1% -> 1.2%`), dual-registered `hmm_p_*` v1+v2 so pinned models remain valid, wired `hmm_p_stress: 2` in `configs/rules.yaml`.
   - Refit 155 monthly v2 models (0 stability alerts) and backfilled `hmm_p_*` v2 for `2020-01-01..2026-12-18` (5,253 rows, 0.0% NaN; `2026-12-18` = `0.0480` vs v1 `0.9923`, 6 consecutive calm sessions >= `exit_days: 5`).

## Verification
- `python -m ruff check .`: All checks passed.
- Targeted `pytest` suites (execution, rules, regime, features, meta calibration/learner): all green.
- Scheduler `\quant_trader\scheduler` restarted with all fixes live.

## Next
- Observe Monday `2026-12-21` paper cycle (`rules_daily` exiting `risk_off -> normal`, deploying `anchors` + active equities + `crypto_risk`, and measuring fill-rate improvement under gap-anchored `market_transformer@3`).
