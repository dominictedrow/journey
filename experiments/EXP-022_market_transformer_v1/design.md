# EXP-022: Phase 10b Market Transformer v1 (Stage 1 historical bars, 6L × 16H × 512d quantile limit pricer)

## Design (pre-registered)
- **Date / phase / session:** 2026-12-06 / Phase 10b / S25
- **Hypothesis:** A 6-layer, 16-head, `d=512` SDPA transformer trained with pinball loss (`q10..q90`) + monotonic non-crossing penalty + auxiliary `buy/sell` CE head on 20-bar historical OHLCV sequences + volatility/microstructure context predicts next-session favorable extreme `% move` with strictly lower bar-touch slippage (bps) than the static `q70` ATR rule while keeping fill rate within `±5%` (`EXP-009` Stage 1 check).
- **Why it matters:** Establishes the Stage 1 historical-bar Market Transformer v1 (`models/market_transformer/1/`); live promotion over `q70` remains gated on accumulating `>= 300` paper fills (`EXP-009`).
- **Data:**
  - `raw_prices` daily bars (`2016-01-01..2025-11-30`, strictly `< holdout.start = 2025-12-01`) across equities, ETFs, and crypto.
- **Splits:**
  - Expanding quarterly walk-forward (`validation.splits.walk_forward`), purge + 5-day embargo, `val_frac = 0.15`.
- **Baseline to beat:** Executor's static `q70` ATR limit-price rule (fill rate within `±5%` and strictly lower measured slippage bps).
- **Model / config:** `configs/models.yaml` (`slots.market_transformer` + `market_transformer:`: `layers: 6, heads: 16, d: 512, activation: relu, quantiles: [0.1..0.9], target_quantile: 0.7, aux_side_weight: 0.1, lookback_bars: 20, gpu: 0`).
- **Metrics:** Pinball loss, `q70` bar-touch fill rate vs `q70` rule, bar-touch slippage bps vs `q70` rule, auxiliary side accuracy.
- **Decision rule:** Register Stage 1 v1 and evaluate EXP-009 Stage 1 bar-touch slippage; keep `stub_market_transformer@1` active until `>= 300` paper fills confirm lower live slippage.
- **Leak checks:** Strict `released_at < 2025-12-01`, fold-local `BarContextScaler` fit on `inner.fit` only, positive/sane limit-price bounds.
