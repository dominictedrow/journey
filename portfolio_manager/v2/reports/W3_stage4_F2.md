# Wave 3 Stage 4 — F2 SAC Investment Sizing RL

- **Sealed Holdout Cutoff:** `2026-06-28T00:00:00Z` (`allow_sealed=False`)
- **Pre-Sealed Usable End:** `2026-06-11T20:00:00+00:00`
- **Device:** `cuda:0` | **Elapsed:** `4960.359s`

## Keep / Fallback Decision

| Model | Baseline | OOF Rows | Eval Rows | Primary Metric | Years Won / Total | Leak Alarm | Decision | Checkpoint |
| --- | --- | ---: | ---: | --- | :---: | :---: | --- | --- |
| `F2` | `f2_equal_size` | `131613` | `—` | `sharpe` | `2/5` | `False` | **FALLBACK_TO_BASELINE** | `C:\Users\blazi\AI_projects\Vibe_models\quant_pipeline\portfolio_manager\v2\models\wave3\F2` |

- **Verdict Reason (`F2`):** Model beat baseline on 'sharpe' in only 2/5 years (ties=0, losses=3); falling back to baseline.

## Upstream OOF Sources (`F2`, `--use-kept-or-baseline`)

| Upstream Model | Resolved OOF Source |
| --- | --- |
| `N1` | `oof:N1_oof.parquet` |
| `N2` | `oof:N2_oof.parquet` |
| `N3` | `oof:N3_oof.parquet` |
| `N4` | `baseline:N4_baseline_oof.parquet` |
| `N5` | `baseline:N5_baseline_oof.parquet` |
| `N6` | `baseline:N6_baseline_oof.parquet` |
| `P1` | `baseline:P1_baseline_oof.parquet` |
| `P2` | `baseline:P2_baseline_oof.parquet` |
| `P3` | `baseline:P3_baseline_oof.parquet` |
| `P4` | `baseline:P4_baseline_oof.parquet` |
| `P5` | `baseline:P5_baseline_oof.parquet` |
| `X1` | `baseline:X1_baseline_oof.parquet` |
| `X2` | `oof:X2_oof.parquet` |
| `X3` | `oof:X3_oof.parquet` |
| `X4` | `baseline:X4_baseline_oof.parquet` |
| `F1` | `oof:F1_oof.parquet` |

## Causal Pre-Indexed Extractor Self-Test (`F2`)

- **Passed:** `True` | **Timestamps Verified:** `4` | **Max Abs Diff:** `0.0` | **Extraction Time:** `110.282s`

## Year-by-Year Comparison (`F2` vs `f2_equal_size`, `sharpe`)

| Year | Model `sharpe` | Baseline `sharpe` | Delta | Winner | Leak Alarm |
| ---: | ---: | ---: | ---: | :---: | :---: |
| 2022 | `-1.0038` | `-0.4340` | `-0.5698` | `baseline` | `False` |
| 2023 | `0.4122` | `0.4636` | `-0.0514` | `baseline` | `False` |
| 2024 | `0.1568` | `-0.6278` | `0.7846` | `model` | `False` |
| 2025 | `0.1687` | `1.0569` | `-0.8882` | `baseline` | `False` |
| 2026 | `2.5056` | `-0.0599` | `2.5655` | `model` | `False` |

## Year-by-Year Net Sharpe & Net Return After Costs (`F2` vs `f2_equal_size`)

| Year | Steps | `F2` Net Sharpe | `f2_equal_size` Net Sharpe | Sharpe Delta | `F2` Net Return After Costs | `f2_equal_size` Net Return After Costs | Return Delta | Winner |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 2022 | 251 | `-1.0038` | `-0.4340` | `-0.5698` | `-26.45%` | `-13.08%` | `-13.37%` | `baseline` |
| 2023 | 250 | `+0.4122` | `+0.4636` | `-0.0514` | `+2.98%` | `+5.64%` | `-2.66%` | `baseline` |
| 2024 | 252 | `+0.1568` | `-0.6278` | `+0.7846` | `+1.24%` | `-8.78%` | `+10.01%` | `model` |
| 2025 | 250 | `+0.1687` | `+1.0569` | `-0.8882` | `+1.39%` | `+16.50%` | `-15.10%` | `baseline` |
| 2026 | 110 | `+2.5056` | `-0.0599` | `+2.5655` | `+14.39%` | `-0.53%` | `+14.92%` | `model` |

## Walk-Forward Fold Validation End-NAV Summary (`$100,000` Initial Equity per Fold)

| Fold | Train Steps | Val Steps | `train_end` | `val_start` .. `val_end` | `F2` Trades | `f2_equal_size` Trades | `F2` End NAV | `f2_equal_size` End NAV |
| :--- | ---: | ---: | :--- | :--- | ---: | ---: | ---: | ---: |
| `F2_y2022` | 746 | 251 | `2021-12-15T21:00:01+00:00` | `2022-01-03T21:00:01+00:00` .. `2022-12-30T21:00:01+00:00` | 856 | 909 | `$73,552.36` | `$86,918.61` |
| `F2_y2023` | 240 | 250 | `2022-12-14T21:00:01+00:00` | `2023-01-03T21:00:01+00:00` .. `2023-12-29T21:00:01+00:00` | 828 | 792 | `$102,979.46` | `$105,638.24` |
| `F2_y2024` | 490 | 252 | `2023-12-13T21:00:01+00:00` | `2024-01-02T21:00:01+00:00` .. `2024-12-31T21:00:01+00:00` | 665 | 703 | `$101,235.30` | `$91,220.82` |
| `F2_y2025` | 742 | 250 | `2024-12-13T21:00:01+00:00` | `2025-01-02T21:00:01+00:00` .. `2025-12-31T21:00:01+00:00` | 635 | 629 | `$101,392.93` | `$116,495.24` |
| `F2_y2026` | 992 | 110 | `2025-12-15T21:00:01+00:00` | `2026-01-02T21:00:01+00:00` .. `2026-06-10T20:00:01+00:00` | 331 | 346 | `$114,392.56` | `$99,468.21` |
