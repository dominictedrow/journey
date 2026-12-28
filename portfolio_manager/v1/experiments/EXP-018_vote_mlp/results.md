# EXP-018: Phase 9a MLP vote model — Results

## Run
- **Date:** 2026-12-04 / 2026-12-05 UTC (`task-1421`)
- **Hardware:** NVIDIA GeForce RTX 5070 (`cuda:0`, 12 GB VRAM; ~9.0 GB peak VRAM, ~3.1 h wall time across 20 expanding quarterly walk-forward folds × 3 seeds + final 3-seed pre-holdout fit)
- **Model registered:** `vote_mlp v1` (`models/vote_mlp/1/`, `2,964` OOF rows written to `model_votes`, **NOT activated** — `stub_mlp@1` remains active)
- **Config:** `configs/models.yaml` (`slots.mlp.gpu: 0` updated from `1` because `in_dim = 1,348,641` → 345M input-layer params needed ~6 GB peak AdamW+bf16 VRAM; `window_days: 5`, `hidden: 256`, `layers: 6`, `tanh`, `xavier_normal`, `skip_connections: false`, `seeds: 3`, `calibration: temperature`)

## Numbers (Walk-Forward OOF, 20 quarterly folds, strictly `< 2025-12-01`)

| Slice | `n` | OOS Log Loss | Prior Log Loss | Brier | ECE | Accuracy | Rank IC |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Overall** | 2,964 | 0.6921 | **0.5664** | 0.3762 | 0.0819 | 78.00% | **+0.0514** |
| **Equity (`SPY`)** | 1,233 | 0.6835 | **0.5615** | 0.3682 | 0.0863 | 78.18% | -0.0393 |
| **Crypto (`BTC/USD`)** | 1,731 | 0.6982 | **0.5694** | 0.3819 | 0.0788 | 77.87% | **+0.1145** |

## Verdict
- **REJECT** (for standalone `mlp` slot activation per pre-registered rule: OOS log loss `0.6921` did not beat the class-frequency prior `0.5664`, and equity rank IC was `-0.0393`).
- `stub_mlp@1` remains active on the `mlp` slot.
- All `2,964` OOF rows remain stored in `model_votes (kind='oof')` so Phase 10's Meta Learner ablation (`EXP-002`) can still test whether the strong **crypto rank IC (`+0.1145`)** adds incremental value.

## Caveats & Next Steps
- The raw 5-day flat input vector (`1.35M` floats → `345M` parameters in `Linear(in_dim, 256)`) severely over-parameterizes a ~2k-day sample, producing miscalibrated probabilities (`ECE = 0.082`, log loss `0.692` vs prior `0.566`) despite genuine crypto ranking signal (`+0.1145`).
- Next: run **EXP-019 (`cnn1`)** — structured 2D convolutions with orders of magnitude fewer parameters — and **EXP-020 (`polymarket`)** to compare directly on the same 20 walk-forward folds.
