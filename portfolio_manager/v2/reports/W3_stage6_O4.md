# Wave 3 Stage 6 — O4 Combined Verdict Multi-Head MLP

- **Sealed Holdout Cutoff:** `2026-06-28T00:00:00Z` (`allow_sealed=False`)
- **Pre-Sealed Usable End:** `2026-06-11T20:00:00+00:00`
- **Device:** `cuda:0` | **Elapsed:** `19095.916s`

## Keep / Fallback Decision

| Model | Baseline | OOF Rows | Eval Rows | Primary Metric | Years Won / Total | Leak Alarm | Decision | Checkpoint |
| --- | --- | ---: | ---: | --- | :---: | :---: | --- | --- |
| `O4` | `o4_fixed_vol_levels` | `160464` | `—` | `mean_trade_pnl` | `3/3` | `False` | **KEEP** | `C:\Users\blazi\AI_projects\Vibe_models\quant_pipeline\portfolio_manager\v2\models\wave3\O4` |

- **Verdict Reason (`O4`):** Model beat baseline on 'mean_trade_pnl' in 3/3 years (ties=0, losses=0).

## Upstream OOF Sources (`O4`, `--use-kept-or-baseline`)

| Upstream Model | Resolved OOF Source |
| --- | --- |
| `O1` | `baseline:O1_baseline_oof.parquet` |
| `O2` | `baseline:O2_baseline_oof.parquet` |
| `O3` | `oof:O3_oof.parquet` |

## Year-by-Year Comparison (`O4` vs `o4_fixed_vol_levels`, `mean_trade_pnl`)

| Year | Model `mean_trade_pnl` | Baseline `mean_trade_pnl` | Delta | Winner | Leak Alarm |
| ---: | ---: | ---: | ---: | :---: | :---: |
| 2024 | `0.0001` | `-0.0074` | `0.0076` | `model` | `False` |
| 2025 | `-0.0010` | `-0.0075` | `0.0065` | `model` | `False` |
| 2026 | `-0.0013` | `-0.0091` | `0.0078` | `model` | `False` |

## Full 21-Model Checkpoint Load Verification

- **`load_pipeline_models_from_dir(..., device='cpu')`:** `True` (`18/18` checkpoint folders present)
