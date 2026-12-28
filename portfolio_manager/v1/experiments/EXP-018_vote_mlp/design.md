# EXP-018: Phase 9a MLP vote model (5-day flat numeric + news-adjusted features)

## Design (pre-registered)
- **Date / phase / session:** 2026-12-04 / Phase 9a / S25
- **Hypothesis:** A 6-layer 256-wide tanh MLP trained on a 5-day flat window of raw + LLM-adjusted asset/market features + news metadata (`news_shock`, `news_catalyst`, `news_available`) beats the constant market-cash prior on walk-forward OOS log loss and beats the EXP-001b rank IC bar (`equity +0.001`, `crypto -0.005`) across `SPY` and `BTC/USD`.
- **Why it matters:** Determines whether `vote_mlp v1` replaces `stub_mlp@1` in the `mlp` vote slot and supplies out-of-fold votes to the Phase 10a Meta Learner.
- **Data:**
  - Universe: full tracked S&P 500 + ETFs + crypto pool from `data/vote_panel` (`2016-01-01` .. `2025-11-30`, strictly `< holdout.start = 2025-12-01`).
  - Feature version: current catalog raw + LLM-adjusted (`+1000`, defaulting to raw with `Δ = 0`, `news_available = 0` pre-news).
  - Targets: `market_cash` 3-class labels (`-1, 0, +1`) for `equity` (`SPY`) and `crypto` (`BTC/USD`).
- **Splits:**
  - Expanding walk-forward (`validation.splits.walk_forward`, quarterly 3-month test blocks), purge = label horizon, embargo = 5 days; inner split `val_frac = 0.15`, `cal_frac = 0.10`.
- **Baseline to beat:** Constant class-frequency prior log loss + EXP-001b rank IC (`equity +0.001`, `crypto -0.005`).
- **Model / config:** `configs/models.yaml` (`slots.mlp` + `votes.mlp`: `window_days: 5`, `hidden: 256`, `layers: 6`, `activation: tanh`, `init: xavier_normal`, `skip_connections: false`, `seeds: 3`, `calibration: temperature`, `gpu: 1`).
- **Metrics:**
  - Primary: OOS 3-class log loss vs prior, OOS Spearman rank IC (equity + crypto).
  - Secondary: Brier score, ECE, 3-class accuracy.
- **Decision rule:** RETAIN (eligible for `mlp` slot activation) if OOS log loss < prior log loss and combined OOS rank IC > EXP-001b bar; REJECT otherwise (keep `stub_mlp@1`).
- **Leak checks:**
  - Fold-local `StreamingScaler` fit strictly on `inner.fit`.
  - No holdout rows (`decision < 2025-12-01` and `known < 2025-12-01`).
  - OOF rows written strictly from walk-forward test blocks into `model_votes (kind='oof')`.
