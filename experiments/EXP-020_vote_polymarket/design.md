# EXP-020: Phase 9d Polymarket vote model (5-day macro buckets + numeric MLP clone)

## Design (pre-registered)
- **Date / phase / session:** 2026-12-04 / Phase 9d / S25
- **Hypothesis:** Concatenating 5-day point-in-time Polymarket macro-policy bucket features (`elections`, `fed_policy`, `tariffs_trade`, `fiscal_shutdown`: `prob`, roll-continuous `dp_1d/5d/20d`, `log_vol`, `available`) with the 9a numeric feature vector in a 6-layer tanh MLP clone beats the constant market-cash prior on OOS log loss and beats the EXP-001b rank IC bar.
- **Why it matters:** Determines whether `vote_polymarket v1` replaces `stub_polymarket@1` in the `polymarket` vote slot.
- **Data:**
  - Shared `data/vote_panel` + `polymarket_markets` / `raw_polymarket_ticks` (`449` markets, `96,186` ticks; pre-holdout PIT coverage: `elections` 700d, `fed_policy` 632d, `fiscal_shutdown` 194d, `tariffs_trade` 12d — clears the 6-month pre-holdout gate).
  - Strict `created_at <= T < resolved_at` contract selection, same-contract continuous `Δp` across expiry rolls, zero interpolation (`available = 0` when missing).
- **Splits:**
  - Expanding walk-forward (quarterly test blocks, purge + 5-day embargo), strictly `< 2025-12-01`, `val_frac = 0.15`, `cal_frac = 0.10`.
- **Baseline to beat:** Constant class-frequency prior log loss + EXP-001b rank IC (and comparison vs EXP-018 `mlp`).
- **Model / config:** `configs/models.yaml` (`slots.polymarket` + `votes.polymarket`: `window_days: 5`, `hidden: 256`, `layers: 6`, `activation: tanh`, `init: xavier_normal`, `skip_connections: false`, `min_months: 6`, `seeds: 3`, `calibration: temperature`, `gpu: 1`).
- **Metrics:**
  - Primary: OOS log loss vs prior, OOS Spearman rank IC (equity + crypto).
  - Secondary: Brier score, ECE, accuracy.
- **Decision rule:** RETAIN if OOS log loss < prior log loss and combined OOS rank IC > EXP-001b bar; REJECT otherwise.
- **Leak checks:**
  - Strict `created_at <= T < resolved_at` & `released_at <= T` PIT filter; roll-continuity zero-jump unit test passed.
  - Fold-local `StreamingScaler` fit strictly on `inner.fit`; strict `< 2025-12-01` holdout isolation.
