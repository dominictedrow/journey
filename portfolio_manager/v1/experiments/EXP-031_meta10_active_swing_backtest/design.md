# EXP-031: `meta_learner@10` Out-of-Fold Historical Portfolio Backtest (`2021–2025`, $1,000 Active Swing Rules)

## Design (pre-registered)
- **Date / phase / session:** 2026-12-27 / Phase 10–11 evaluation / S39.
- **Hypothesis:** Feeding `meta_learner@10`'s strictly Out-of-Fold (`OOF`) 2021–2025 walk-forward predictions (`EXP-029`, 19 quarterly folds, `790,621` asset-day tokens) + `hmm_p_stress` v2 into the deterministic rules engine (`D-099` / `D-100` / `D-103` Active Swing `$1,000` configuration) outperforms the `EXP-001b` momentum bar (`Sharpe 0.69`, `Max DD 26.6%`) after 1× transaction costs across `2021-01-04` → `2025-11-28` while protecting capital during the `2022` bear market.
- **Why it matters:** Gives an honest, leak-free multi-year simulation of `portfolio_manager/v1` across bull (`2021`, `2023–2025`) and bear (`2022`) regimes at the `$1,000` fractional paper scale without touching the sealed `2025-12-01+` holdout or live scheduler state.
- **Data:**
  - Universe: PIT `universe_weekly` / `index_membership` + Supports ETFs + crypto pool (`VotePanel` & `InputBuilder`).
  - Date range: `2021-01-04` → `2025-11-28` (`1,233` XNYS sessions). Sealed holdout (`>= 2025-12-01`) is never read (`check_scoring` + SQL `< holdout_start` guards).
  - Features: `feature_version = 1` with `comp_value: 4` and `hmm_p_stress: 2` (`D-099`).
  - OOF Scores: `data/meta_ckpt/meta_learner_6e78888ac1fa` (`meta_learner@10` / `EXP-029`, verified bit-exact against `MetaDayDataset` `test_y` and `test_t` per fold). Evaluates both:
    1. `meta10_expanding_oof_cal`: strictly causal expanding-prior-OOF + fold-`inner.cal` per-market `Platt1D` `c` (matching `meta_learner@10`'s `calibration_final_source: "oof"` calibration regime without any future fold leakage).
    2. `meta10_fold_cal`: raw single-fold `inner.cal` `test_c` stored directly inside each fold checkpoint.
    3. `momentum_current_rules`: `MomentumBaseline` run through the identical current `$1,000` `D-100`/`D-103` rules engine for apples-to-apples rules attribution vs `EXP-001b`.
- **Splits:**
  - Walk-forward expanding quarterly test blocks (`first_train_end: 2020-12-31`, `test_block_months: 3`, purged by label `known_at`).
- **Baseline to beat:** `EXP-001b` bar (`Sharpe 0.693` after 1× VWAP costs, `Max DD 26.6%`), plus context benchmarks `SPY` buy-and-hold and `BTC/USD` buy-and-hold (`$1,000` starting NAV).
- **Model / config:**
  - `models/meta_learner/10/artifact_meta.json`, `configs/rules.yaml` (`nav: 1000`, fractional backtest fills), `configs/validation.yaml`.
  - Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`) and read-only against Postgres (`QT_PROFILE=backtest`, no `runs` table writes, no push alerts).
- **Costs:** equities `10 bps`/side, ETFs `10 bps`/side, crypto `40 bps`/side; evaluated at `1×`, `2×`, `3×` VWAP cost stress and `1×` Open fills.
- **Metrics:**
  - Primary: Annualized Sharpe after 1× VWAP costs (`252`/yr), Max Drawdown, and year-by-year (`2021`, `2022`, `2023`, `2024`, `2025-11`) ending `$1,000` NAV, % return, and intra-year max drawdown.
  - Secondary: Sortino, CAGR, annual turnover, `2×`/`3×` cost Sharpe, Open-fill Sharpe, days in `normal` / `risk_off` / `opportunity`, tier entry/exit reason counts, Rank IC, and OOF ECE.
- **Decision rule:** Informational historical benchmark of the frozen `v1` live system (`RETAIN` benchmark record if replay bit-identical, holdout untouched, no cash-floor breaches, and `test_y`/`test_t` fold alignment matches 100.0%).
- **Leak checks:**
  - Bit-exact verification of `fold_XX.npz` `test_y` & `test_t` against `MetaDayDataset` per fold (`0` mismatches across all `790,621` tokens).
  - Expanding OOF Platt calibrator for fold `k` uses ONLY folds `< k` whose `known_date < fold_k_test_start` plus fold `k`'s pre-test `inner.cal` slice.
  - `check_scoring` enforces `sessions[-1] < 2025-12-01` (sealed holdout untouched).
