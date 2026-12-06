# EXP-020: Phase 9d Polymarket vote model — Results

## Run
- **Date:** 2026-12-06 UTC (`task-1692`)
- **Hardware:** NVIDIA GeForce RTX 5070 (`cuda:0`, 12 GB VRAM, `~51°C`, `2 h 34 m` wall time across 20 expanding quarterly walk-forward folds × 3 seeds + final 3-seed pre-holdout fit)
- **Model registered:** `vote_polymarket v1` (`models/vote_polymarket/1/`, `2,964` OOF rows written to `model_votes`, **NOT activated** — `stub_polymarket@1` remains active)
- **Config:** `configs/models.yaml` (`slots.polymarket.gpu: 0`, `window_days: 5`, `hidden: 256`, `layers: 6`, `tanh`, `xavier_normal`, `skip_connections: false`, `min_months: 6`, `seeds: 3`, `calibration: temperature`)

## Numbers (Walk-Forward OOF, 20 quarterly folds, strictly `< 2025-12-01`)

| Slice | `n` | OOS Log Loss | Prior Log Loss | Brier | ECE | Accuracy | Rank IC |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Overall** | 2,964 | 0.6906 | **0.5664** | 0.3744 | 0.0780 | 78.51% | -0.0121 |
| **Equity (`SPY`)** | 1,233 | 0.6784 | **0.5615** | 0.3644 | 0.0848 | 79.72% | -0.0238 |
| **Crypto (`BTC/USD`)** | 1,731 | 0.6993 | **0.5694** | 0.3815 | 0.0731 | 77.64% | -0.0038 |

## Verdict
- **REJECT** (for standalone `polymarket` slot activation per pre-registered rule: OOS log loss `0.6906` > prior `0.5664`, overall rank IC `-0.0121`).
- `stub_polymarket@1` remains active on the `polymarket` slot.
- All `2,964` OOF rows remain stored in `model_votes (kind='oof')` for Phase 10's Meta Learner ablation (`EXP-002`).

## Caveats & Next Steps
- Same 345M-parameter flat input-layer over-parameterization as `EXP-018`, compounded by Polymarket macro bucket ticks only covering `2024-01..2025-11` (the final ~7 of 20 folds; earlier folds have `poly_available = 0`).
- Future v2 optimization candidate: compact Polymarket-only or market-summary input vector + stronger regularization once all v1s are evaluated end-to-end.
