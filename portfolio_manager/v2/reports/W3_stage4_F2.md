# Wave 3 Stage 4 — F2 SAC Investment Sizing RL

- **Sealed Holdout Cutoff:** `2026-06-28T00:00:00Z` (`allow_sealed=False`)
- **Pre-Sealed Usable End:** `2026-06-11T20:00:00+00:00`
- **Device:** `cuda:0` | **Elapsed:** `9007.438s`

## Keep / Fallback Decision

| Model | Baseline | OOF Rows | Eval Rows | Primary Metric | Years Won / Total | Leak Alarm | Decision | Checkpoint |
| --- | --- | ---: | ---: | --- | :---: | :---: | --- | --- |
| `F2` | `f2_equal_size` | `717474` | `—` | `sharpe` | `1/5` | `False` | **FALLBACK_TO_BASELINE** | `C:\Users\blazi\AI_projects\Vibe_models\quant_pipeline\portfolio_manager\v2\models\wave3\F2` |

- **Verdict Reason (`F2`):** Model beat baseline on 'sharpe' in only 1/5 years (ties=0, losses=4); falling back to baseline.

## Upstream OOF Sources (`F2`, `--use-kept-or-baseline`)

| Upstream Model | Resolved OOF Source |
| --- | --- |
| `N1` | `oof:N1_oof.parquet` |
| `N2` | `oof:N2_oof.parquet` |
| `N3` | `oof:N3_oof.parquet` |
| `N4` | `oof:N4_oof.parquet` |
| `N5` | `oof:N5_oof.parquet` |
| `N6` | `baseline:N6_baseline_oof.parquet` |
| `P1` | `oof:P1_oof.parquet` |
| `P2` | `baseline:P2_baseline_oof.parquet` |
| `P3` | `oof:P3_oof.parquet` |
| `P4` | `baseline:P4_baseline_oof.parquet` |
| `P5` | `oof:P5_oof.parquet` |
| `X1` | `baseline:X1_baseline_oof.parquet` |
| `X2` | `oof:X2_oof.parquet` |
| `X3` | `oof:X3_oof.parquet` |
| `X4` | `baseline:X4_baseline_oof.parquet` |
| `F1` | `oof:F1_oof.parquet` |

## Causal Pre-Indexed Extractor Self-Test (`F2`)

- **Passed:** `True` | **Timestamps Verified:** `4` | **Max Abs Diff:** `0.0` | **Extraction Time:** `406.226s`

## Year-by-Year Comparison (`F2` vs `f2_equal_size`, `sharpe`)

| Year | Model `sharpe` | Baseline `sharpe` | Delta | Winner | Leak Alarm |
| ---: | ---: | ---: | ---: | :---: | :---: |
| 2022 | `0.0051` | `0.1361` | `-0.1310` | `baseline` | `False` |
| 2023 | `0.1840` | `0.3989` | `-0.2149` | `baseline` | `False` |
| 2024 | `-0.8250` | `-0.9062` | `0.0812` | `model` | `False` |
| 2025 | `0.1098` | `0.2853` | `-0.1755` | `baseline` | `False` |
| 2026 | `-0.0683` | `0.2444` | `-0.3127` | `baseline` | `False` |

## Year-by-Year Net Sharpe & Net Return After Costs (`F2` vs `f2_equal_size`)

| Year | Steps | `F2` Net Sharpe | `f2_equal_size` Net Sharpe | Sharpe Delta | `F2` Net Return After Costs | `f2_equal_size` Net Return After Costs | Return Delta | Winner |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 2022 | 1368 | `+0.0051` | `+0.1361` | `-0.1310` | `-1.41%` | `+5.03%` | `-6.44%` | `baseline` |
| 2023 | 1366 | `+0.1840` | `+0.3989` | `-0.2149` | `+4.96%` | `+16.41%` | `-11.45%` | `baseline` |
| 2024 | 1371 | `-0.8250` | `-0.9062` | `+0.0812` | `-20.39%` | `-26.48%` | `+6.09%` | `model` |
| 2025 | 1368 | `+0.1098` | `+0.2853` | `-0.1755` | `+3.30%` | `+10.67%` | `-7.37%` | `baseline` |
| 2026 | 604 | `-0.0683` | `+0.2444` | `-0.3127` | `-1.07%` | `+3.29%` | `-4.36%` | `baseline` |

## Walk-Forward Fold Validation End-NAV Summary (`$100,000` Initial Equity per Fold)

| Fold | Train Steps | Val Steps | `train_end` | `val_start` .. `val_end` | `F2` Trades | `f2_equal_size` Trades | `F2` End NAV | `f2_equal_size` End NAV |
| :--- | ---: | ---: | :--- | :--- | ---: | ---: | ---: | ---: |
| `F2_y2022` | 1310 | 1368 | `2021-12-15T18:30:01+00:00` | `2022-01-01T00:00:01+00:00` .. `2022-12-31T00:00:01+00:00` | 1332 | 1326 | `$98,589.70` | `$105,033.13` |
| `F2_y2023` | 2682 | 1366 | `2022-12-15T18:30:01+00:00` | `2023-01-01T00:00:01+00:00` .. `2023-12-31T00:00:01+00:00` | 1010 | 971 | `$104,959.78` | `$116,410.48` |
| `F2_y2024` | 4047 | 1371 | `2023-12-14T18:30:01+00:00` | `2024-01-01T00:00:01+00:00` .. `2024-12-31T22:00:01+00:00` | 1030 | 1027 | `$79,607.70` | `$73,515.90` |
| `F2_y2025` | 5414 | 1368 | `2024-12-13T18:30:01+00:00` | `2025-01-01T00:00:01+00:00` .. `2025-12-31T22:00:01+00:00` | 845 | 855 | `$103,300.72` | `$110,669.49` |
| `F2_y2026` | 6784 | 604 | `2025-12-15T18:30:01+00:00` | `2026-01-01T00:00:01+00:00` .. `2026-06-11T17:30:01+00:00` | 509 | 483 | `$98,928.65` | `$103,289.23` |
