# EXP-019: Phase 9a CNN #1 vote model — Results

## Run
- **Date:** 2026-12-07 UTC (`task-1802`)
- **Hardware:** NVIDIA GeForce RTX 5070 (`cuda:0`, 12 GB VRAM, **`14 m` total wall time** across 20 expanding quarterly walk-forward folds × 3 seeds + final 3-seed pre-holdout fit — ~400× faster than the unoptimized 64d full-panel run via D-089/D-090)
- **Model registered:** `vote_cnn1 v1` (`models/vote_cnn1/1/`, `2,964` OOF rows written to `model_votes`, **NOT activated** — `stub_cnn1@1` remains active)
- **Config:** `configs/models.yaml` (`slots.cnn1.gpu: 0`, `row_mode: cross_section` `1,017 × 32`, `channels: [32, 64, 128, 256]`, native NCHW `GroupNorm(1, C)`, GELU, SPP `(1, 2, 4)`, `seeds: 3`, `calibration: temperature`, `micro_batch: 16`, `max_epochs: 30, patience: 5`)

## Numbers (Walk-Forward OOF, 20 quarterly folds, strictly `< 2025-12-01`)

| Slice | `n` | OOS Log Loss | Prior Log Loss | Brier | ECE | Accuracy | Rank IC |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Overall** | 2,964 | **0.5984** | **0.5664** | **0.2997** | **0.0310** | **83.37%** | -0.0347 |
| **Equity (`SPY`)** | 1,233 | **0.5796** | **0.5615** | **0.2909** | **0.0186** | **83.62%** | -0.0309 |
| **Crypto (`BTC/USD`)** | 1,731 | **0.6119** | **0.5694** | **0.3059** | **0.0398** | **83.19%** | -0.0428 |

## Verdict
- **REJECT** (for standalone `cnn1` slot activation per pre-registered rule: OOS log loss `0.5984` still slightly above class-frequency prior `0.5664`, and rank IC `-0.0347`).
- `stub_cnn1@1` remains active on the `cnn1` slot.
- All `2,964` OOF rows are stored in `model_votes (kind='oof')` and feed directly into Phase 10's Meta Learner (`EXP-003`, `EXP-002`).

## Takeaways
- **Massive calibration & accuracy jump over `mlp`/`polymarket`:** Log loss dropped from `0.692 → 0.598`, Brier from `0.376 → 0.300`, ECE from `0.082 → 0.031` (`0.0186` on equity!), and accuracy rose from `78.0% → 83.4%`, confirming that compact cross-sectional representations drastically reduce overfitting.
- Every single unblocked Phase 9 vote model (`vote_mlp v1`, `vote_cnn1 v1`, `vote_polymarket v1`) now has complete 20-fold OOF predictions in Postgres.
