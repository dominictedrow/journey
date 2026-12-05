# EXP-019: Phase 9a CNN #1 vote model (64-day 2D conv + SPP)

## Design (pre-registered)
- **Date / phase / session:** 2026-12-04 / Phase 9a / S25
- **Hypothesis:** A 4-block 2D CNN with spatial LayerNorm, GELU, and Spatial Pyramid Pooling (`1×1, 2×2, 4×4`) over 64-day LLM-adjusted numeric feature tables ordered by feature family beats the constant market-cash prior on walk-forward OOS log loss and beats the EXP-001b rank IC bar (`equity +0.001`, `crypto -0.005`).
- **Why it matters:** Determines whether `vote_cnn1 v1` replaces `stub_cnn1@1` in the `cnn1` vote slot and serves as the baseline for EXP-005 (1D/clustered) and EXP-013 (global pooling).
- **Data:**
  - Shared `data/vote_panel` (`2016-01-01` .. `2025-11-30`, strictly `< 2025-12-01`), channel-0-only fold-local scaling + validity mask + market-flag channel.
  - Targets: `market_cash` 3-class labels (`equity`, `crypto`).
- **Splits:**
  - Expanding walk-forward (quarterly test blocks, purge + 5-day embargo), `val_frac = 0.15`, `cal_frac = 0.10`.
- **Baseline to beat:** Constant class-frequency prior log loss + EXP-001b rank IC.
- **Model / config:** `configs/models.yaml` (`slots.cnn1` + `votes.cnn1`: `window_days: 64`, `channels: [32, 64, 128, 256]`, `kernel: 3`, `pool: 2`, `activation: gelu`, `init: xavier_normal`, `spp_levels: [1, 2, 4]`, `use_spp: true`, `row_order: family`, `conv_dim: 2`, `seeds: 3`, `calibration: temperature`, `gpu: 1`).
- **Metrics:**
  - Primary: OOS log loss vs prior, OOS Spearman rank IC (equity + crypto).
  - Secondary: Brier score, ECE, accuracy.
- **Decision rule:** RETAIN if OOS log loss < prior log loss and combined OOS rank IC > EXP-001b bar; REJECT otherwise.
- **Leak checks:**
  - Channel-0 `StreamingScaler` fit strictly on `inner.fit`; binary mask & market channels unscaled.
  - Strict `< 2025-12-01` holdout isolation; OOF rows written strictly from walk-forward test blocks.
