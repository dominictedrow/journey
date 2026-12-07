# EXP-023: Phase 10b Market Transformer v2 (split-filtered + target_clip=0.25)

## Design (pre-registered)
- **Date / phase / session:** 2026-12-06 / Phase 10b / S25
- **Hypothesis:** Filtering unadjusted equity/ETF split jumps (`|next_close / ref - 1| > 0.45`) and clipping `y_pct_move` to `[-0.25, +0.25]` (D-090) eliminates the 50–100× fold val-loss spikes seen in EXP-022 (`fold 10 / 19`), brings Stage 1 bar-touch fill rate within `70% ± 5%`, and lowers measured bar-touch slippage (bps) relative to `EXP-022` and `q70`.
- **Why it matters:** Tests whether clean target hygiene makes Market Transformer v2 competitive with the executor's `q70` rule (EXP-009 Stage 1).
- **Data:** `raw_prices` (`2016-01-01..2025-11-30`, strictly `< 2025-12-01`) with split-jump filter and `target_clip: 0.25`.
- **Splits:** Expanding quarterly walk-forward (20 folds, purge + 5-day embargo).
- **Baseline to beat:** EXP-022 (`pinball 0.0271, fill 87.1%, slip +270 bps`) and `q70` rule (`fill 63.9%, slip -122 bps`).
- **Model / config:** `configs/models.yaml` (`market_transformer`, `version = 2`, `target_clip: 0.25`, `micro_batch: 512`, `max_epochs: 12`, `patience: 3`, `gpu: 0`).
- **Decision rule:** RETAIN as Stage 1 candidate if `|fill_rate - 0.70| <= 0.05` and slippage strictly beats `q70`; live activation remains gated on `>= 300` paper fills.
