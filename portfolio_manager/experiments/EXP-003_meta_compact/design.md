# EXP-003: Phase 10a Meta Learner v2 (compact inputs: votes + regime only, stronger reg)

## Design (pre-registered)
- **Date / phase / session:** 2026-12-06 / Phase 10a / S25
- **Hypothesis:** Training the 12-layer cross-asset Meta Learner on **compact inputs** (`--compact`: OOF vote slots + filtered HMM regime probs + quadrant + portfolio weight, dropping ~340 noisy raw features) with stronger regularization (`dropout: 0.25, weight_decay: 5e-2`, D-090) beats EXP-021 (`full` inputs: Spearman IC `-0.0153`, binary log loss `0.7048`) and beats the EXP-001b momentum baseline (`equity IC +0.001, crypto IC -0.005`).
- **Why it matters:** Directly tests the pre-registered EXP-003 hypothesis from `EXPERIMENTS.md` and determines whether compact inputs fix the v1 overfitting seen in EXP-021.
- **Data:** `data/vote_panel` (`< 2025-12-01`), `universe_weekly` + ETFs + crypto, strictly OOF `model_votes` (`vote_mlp v1`, `vote_polymarket v1`, `vote_cnn1 v1`).
- **Splits:** Expanding quarterly walk-forward (20 folds, purge + 5-day embargo, `val_frac=0.15, cal_frac=0.10`).
- **Baseline to beat:** EXP-021 (`IC -0.0153, LL 0.7048`) and EXP-001b (`equity IC +0.001, crypto IC -0.005`).
- **Model / config:** `configs/models.yaml` (`meta` + `slots.meta`: `dropout: 0.25, weight_decay: 5e-2`, `--compact`, `gpu: 0`).
- **Decision rule:** RETAIN (eligible for `meta` slot activation) if OOS Spearman IC beats EXP-001b and calibrated binary log loss beats `0.6931`; REJECT otherwise.
