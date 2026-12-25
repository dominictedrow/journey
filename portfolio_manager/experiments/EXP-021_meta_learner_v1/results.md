# EXP-021: Phase 10a Meta Learner v1 — Results

## Run
- **Date:** 2026-12-06 UTC (`task-1708`)
- **Hardware:** NVIDIA GeForce RTX 5070 (`cuda:0`, 12 GB VRAM, `~3.4 GB` VRAM, `~63°C`, `2 h 47 m` wall time across 20 expanding quarterly walk-forward folds × 3 seeds + final 3-seed pre-holdout fit + isotonic calibration)
- **Model registered:** `meta_learner v1` (`models/meta_learner/1/`, **NOT activated** — `stub_meta@1` remains active)
- **Config:** `configs/models.yaml` (`slots.meta.gpu: 0`, `layers: 12, heads: 8, d: 256, activation: relu, huber_delta: 0.5, seeds: 3, calibration: isotonic`)
- **Inputs:** Screened equities + ETFs + crypto pool (`816,490` OOF asset-day tokens) with `vote_mlp v1` + `vote_polymarket v1` OOF votes (`cnn1`/`transformer`/`cnn2` marked `available=0`), LLM features, raw features, filtered HMM regime probs + quadrant, `w_i = 0.0`.

## Numbers (Walk-Forward OOF, 20 quarterly folds, strictly `< 2025-12-01`)

| Metric | Value | Reference |
|---|---:|---|
| `n_tokens` | 816,490 | 20 quarterly folds |
| OOS Masked Huber Loss | `0.2810` | `huber_delta = 0.5` |
| OOS Spearman Rank IC | **`-0.0153`** | EXP-001b: `+0.001` (eq), `-0.005` (crypto) |
| Calibrated Binary Log Loss (`label != 0`) | `0.7048` | Coin-flip baseline: `0.6931` |
| Calibrated Brier (`label != 0`) | `0.2518` | Coin-flip baseline: `0.2500` |

## Verdict
- **REJECT** (for standalone `meta` slot activation per pre-registered rule: OOS Spearman IC `-0.0153` below EXP-001b bar and calibrated binary log loss `0.7048` above coin-flip `0.6931`).
- `stub_meta@1` stays active on the `meta` slot.

## Caveats & Next Steps
- Consistent with `EXP-018` and `EXP-020`: a 12-layer cross-asset transformer over full raw+adjusted features (~340+ input dims per token) with default `dropout=0.1, weight_decay=1e-2` overfits on ~2k trading days.
- High-leverage v2 candidates once all v1s finish: **EXP-003** (`--compact` votes + regime only), **Phase 9c** `QuantileRankGauss` / `SoftRegimeNorm` transforms, stronger weight decay/dropout, and adding `cnn1` OOF votes.
