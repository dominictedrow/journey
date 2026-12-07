# EXP-003: Phase 10a Meta Learner v2 (compact inputs) — Results

## Run
- **Date:** 2026-12-07 UTC (`task-1811`)
- **Hardware:** NVIDIA GeForce RTX 5070 (`cuda:0`, 12 GB VRAM, `2 h 34 m` wall time across 20 expanding quarterly walk-forward folds × 3 seeds + final 3-seed pre-holdout fit + isotonic calibration)
- **Model registered:** `meta_learner v2` (`models/meta_learner/2/`, **NOT activated** — `stub_meta@1` remains active)
- **Config:** `configs/models.yaml` (`--compact`, `dropout: 0.25, weight_decay: 5e-2`, consuming `vote_mlp v1`, `vote_cnn1 v1`, `vote_polymarket v1` OOF votes + HMM regime/quadrant)

## Numbers (Walk-Forward OOF, 20 quarterly folds, `n_tokens = 816,490`)

| Metric | `EXP-003` (`--compact`, v2) | `EXP-021` (`full`, v1) | Reference |
|---|---:|---:|---|
| OOS Masked Huber Loss | **`0.2808`** | `0.2810` | lower better |
| OOS Spearman Rank IC | **`-0.0093`** | `-0.0153` | EXP-001b: `+0.001` eq / `-0.005` crypto |
| Calibrated Binary Log Loss | `0.7155` | **`0.7048`** | Coin-flip: `0.6931` |
| Calibrated Brier | `0.2556` | **`0.2518`** | Coin-flip: `0.2500` |

## Verdict
- **REJECT** (for standalone `meta` slot activation: Spearman IC improved from `-0.0153 → -0.0093` and Huber edged lower, but IC remains negative and binary log loss `0.7155` did not beat coin-flip `0.6931`).
- `stub_meta@1` stays active on the `meta` slot.

## Diagnostic Takeaway
- Dropping all per-asset features (`--compact`) reduced overfitting vs `EXP-021`, **but** left every equity token on a given day with nearly identical broadcast day-level features (votes + regime), depriving the cross-asset transformer of cross-sectional stock differentiation.
- Clear next lever (`meta v3`): feed a **lean curated per-asset feature subset** (e.g., Phase 9c `QuantileRankGauss`-transformed momentum, vol, quality, and LLM shock) alongside the OOF votes + regime, with a smaller 4-layer trunk.
