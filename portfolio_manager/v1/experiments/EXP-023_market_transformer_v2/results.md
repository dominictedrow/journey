# EXP-023: Phase 10b Market Transformer v2 (split-filtered + target_clip=0.25) — Results

## Run
- **Date:** 2026-12-07 UTC (`task-1825`)
- **Hardware:** NVIDIA GeForce RTX 5070 (`cuda:0`, 12 GB VRAM, `~3.0 GB` VRAM, `~61°C`, `~7 h` wall time across 20 expanding quarterly walk-forward folds + final pre-holdout fit on `3,319,954` bar samples)
- **Model registered:** `market_transformer v2` (`models/market_transformer/2/`, **NOT activated** — `stub_market_transformer@1` / `q70` rule remains active)
- **Config:** `configs/models.yaml` (`target_clip: 0.25`, split-jump filter `|next_close/ref - 1| > 0.45`, `micro_batch: 512`, `max_epochs: 12`, `patience: 3`, `gpu: 0`)

## Numbers (Walk-Forward OOF, 20 quarterly folds, `n_oof = 1,649,296`)

| Metric | `EXP-023` (v2, split-clipped) | `EXP-022` (v1, raw) | `q70` Baseline / Target |
|---|---:|---:|---:|
| OOS Pinball Loss | **`0.01306`** (**-52%**) | `0.02707` | lower better |
| Mean Fold Val Loss | **`0.0411`** (**-48%**) | `0.0798` | lower better |
| Final Val Loss | **`0.0474`** (**-84%**) | `0.3055` | lower better |
| OOS Aux `buy/sell` Acc | `89.59%` | `94.48%` | sanity check |
| Bar-Touch Fill Rate | `85.81%` | `87.12%` | Target `70.0% ± 5%` (`q70`: `63.86%`) |
| Bar-Touch Slippage (bps) | `+264.98 bps` | `+270.20 bps` | `q70`: **`-121.76 bps`** |
| Observed Paper Fills | `0` | `0` | Gate: `>= 300` |

## Verdict
- **REJECT** (EXP-009 gate not met: fill rate `85.81%` outside `70% ± 5%`, slippage `+265 bps` worse than `q70`'s `-122 bps`, `0 < 300` paper fills).
- `stub_market_transformer@1` (`q70` ATR rule) stays active.

## Diagnostic & v3 Fix
- Split-filtering + `target_clip=0.25` **cut OOS pinball loss in half (`0.0271 → 0.0131`)** and **cut final val loss 6.4× (`0.305 → 0.047`)**.
- Remaining cause of `+265 bps` slippage / `85.8%` fill rate: buys (`target <= 0`) and sells (`target >= 0`) currently share one 9-quantile head with opposite-sign targets, so any partial marginalization across `side` shifts buy `q70` positive (above `ref_close`, paying `+265 bps` spread) instead of below `ref_close`.
- Clean v3 fix: predict **unified favorable excursion** `y_fav >= 0` (`(ref - next_low) / ref` for buys, `(next_high - ref) / ref` for sells) or split buy/sell quantile heads so both sides share identical sign semantics.
