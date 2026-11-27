# Questioning: Phase 4 · Labels + validation harness

> Ask Dom **one question at a time**. Record each answer under the question as `**A:**`. When every question is answered, write `docs/components/04_labels_validation.md`, covering interfaces, config keys, tests and acceptance criteria.
> Spec reference: Labels, Validation

1. **Triple barrier:** keep 1.5σ√h symmetric barriers, or let them differ per asset class?
   **A:** Same symmetric 1.5 for every class (Dom, S09). σ already scales each barrier to the asset. The
   multiplier is a per-class config value (all 1.5) so a later EXP can test alternatives.
2. **Crypto altcoin benchmark:** compare altcoins against BTC (spec). Confirm BTC, ETH and SOL are benchmarked against cash.
   **A:** Confirmed as in the spec (Dom, S09): BTC, ETH and SOL vs cash; every other coin vs BTC.
3. **Walk-forward start:** when does the first training window end (e.g. 3 years minimum)? Should test blocks be quarterly?
   **A:** 5-year first window, quarterly test blocks (Dom, S09). Expanding window: train 2016-01-01 →
   2020-12-31, first test block 2021-Q1, roll quarterly. That gives 20 folds (the last cut at the holdout) before a 12-month
   holdout. 2020 is in-sample only. Purge + embargo as in the spec (5 days).
4. **Final holdout:** seal the last 12 months and never touch them until the go-live decision (the vibe/trader pattern)?
   **A:** Yes, seal the last 12 months (Dom, S09). The boundary is fixed in config on the day Phase 4 is
   built (about 2025-12 → 2026-11). Code refuses to score holdout rows unless an explicit go-live flag is
   set: one look, at go-live. Paper trading adds fresh out-of-sample data on top.
5. **Costs:** 10 bps per side for equities and 30 bps per side for crypto (Alpaca taker is 25 bps). Also run 2× and 3× cost stress tests?
   **A:** Higher crypto base (Dom, S09): equities 10 bps per side, crypto **40 bps** per side (25 bps taker
   fee plus spread/slippage), and every backtest also runs at 2× and 3× costs. All values in config,
   replaced by measured slippage once paper fills exist. (Overrides the spec's 30 bps; goes to DECISIONS.)
6. **IC significance:** use a Newey-West t-stat, because overlapping 5-day labels are autocorrelated?
   **A:** Newey-West (Dom, S09). HAC t-stat on the daily rank-IC series with lag = horizon − 1 (4 for
   stocks/ETFs, 6 for crypto; lag in config). The keep bar is unchanged: mean IC > 0.03 and NW t > 2.
7. **Metric report:** what goes in each fold's report, and in what format (Markdown plus CSV in `reports/`)?
   **A:** Markdown + CSV per run (Dom, S09), in `reports/validation/<run_id>/`:
   - `summary.md`: per-fold and overall log loss, Brier, rank IC + NW t, and Sharpe/Sortino/MDD/turnover
     at 1×/2×/3× costs, plus a calibration table.
   - `folds.csv` and `daily_ic.csv` for analysis.
   No charts (no new dependency).
8. **"All models should use k-fold training" (Dom, `docs/spec/model_descriptions_v1.md`):** CLAUDE.md bans random splits. Which reading do you mean? (A) K sequential walk-forward folds with purge + embargo; these build the out-of-fold set for the meta learner and the final evaluation. (B) (A) plus combinatorial purged CV (CPCV) for model selection and overfitting checks only. CPCV folds are contiguous and purged, but some train on later data. (C) Shuffled k-fold, which would break the hard rule. Research recommends (B). See `docs/plan/MODEL_PLAN.md` §6.1.
   **A:** (B), walk-forward plus CPCV (Dom, S09: "k-fold but not random"; "do that alongside the walk
   forward"). Sequential walk-forward folds with purge + embargo do all training, the meta learner's
   out-of-fold set and the final evaluation. CPCV (contiguous purged blocks, N=6, k=2 → 15 splits,
   5 paths) is used only for model selection and overfitting diagnostics (PBO, deflated Sharpe), and its
   predictions never feed the meta learner or any reported verdict. Shuffled k-fold stays banned.
