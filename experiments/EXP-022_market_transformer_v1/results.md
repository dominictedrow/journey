# EXP-022: Phase 10b Market Transformer v1 (Stage 1 historical bars) — Results

## Run
- **Date:** 2026-12-06 UTC (`task-1745`)
- **Hardware:** NVIDIA GeForce RTX 5070 (`cuda:0`, 12 GB VRAM, `~2.9 GB` VRAM, `~61°C`, `~7 h` wall time across 20 expanding quarterly walk-forward folds + final pre-holdout fit on `3,320,464` bar samples)
- **Model registered:** `market_transformer v1` (`models/market_transformer/1/`, **NOT activated** — `stub_market_transformer@1` / `q70` rule remains active)
- **Config:** `configs/models.yaml` (`slots.market_transformer.gpu: 0`, `layers: 6, heads: 16, d: 512, activation: relu, quantiles: [0.1..0.9], target_quantile: 0.7, aux_side_weight: 0.1, lookback_bars: 20, micro_batch: 512, max_epochs: 12, patience: 3`)

## Numbers (Walk-Forward OOF, 20 quarterly folds, strictly `< 2025-12-01`)

| Metric | `market_transformer v1` | `q70` Baseline / Target |
|---|---:|---:|
| `n_rows` (total / OOF) | `3,320,464` / `1,649,508` | 20 quarterly folds |
| OOS Pinball Loss | `0.02707` | mean fold val loss `0.0798` |
| OOS Aux `buy/sell` Acc | **`94.48%`** | sanity check |
| Bar-Touch Fill Rate | `87.12%` | Target `70.0% ± 5%` (`q70`: `63.86%`) |
| Bar-Touch Slippage (bps) | `+270.20 bps` | `q70`: **`-121.77 bps`** |
| Observed Paper Fills | `0` | Gate: `>= 300` |

## Verdict
- **REJECT** (EXP-009 Stage 1 & promotion gate not met: fill rate `87.12%` outside `70% ± 5%`, slippage `+270.20 bps` worse than `q70`'s `-121.77 bps`, and `0 < 300` paper fills).
- `stub_market_transformer@1` (`q70` ATR rule) stays active in `execution/cycle.py`.

## Diagnostic & v2 Optimization Candidates
- Notice `fold 10` (`val_loss = 0.3567`) and `fold 19` (`val_loss = 0.6546`) spiked ~50–100× above normal folds (`0.005–0.008`), pulling quantile predictions overly wide/aggressive (`87.1%` fill rate, `+270 bps` slippage).
- Root cause: `raw_prices` contains unadjusted split jumps / extreme crypto outliers in `y_pct_move`.
- Clear v2 fixes: (1) use corporate-action-adjusted bars + clip/winsorize `y_pct_move` (e.g., `±0.25`), and (2) verify buy/sell quantile sign convention on the favorable extreme so `q70` targets an exact 70% fill rate.
