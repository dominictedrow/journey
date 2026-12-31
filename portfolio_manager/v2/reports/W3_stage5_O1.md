# Wave 3 Stage 5 — O1 Kronos-Small Chart History

- **Sealed Holdout Cutoff:** `2026-06-28T00:00:00Z` (`allow_sealed=False`)
- **Pre-Sealed Usable End:** `2026-06-11T20:00:00+00:00`
- **Device:** `cuda:0` | **Elapsed:** `3495.72s`

## Keep / Fallback Decision

| Model | Baseline | OOF Rows | Eval Rows | Primary Metric | Years Won / Total | Leak Alarm | Decision | Checkpoint |
| --- | --- | ---: | ---: | --- | :---: | :---: | --- | --- |
| `O1` | `o1_causal_barrier_class_prior` | `656316` | `126717` | `brier_score` | `1/5` | `False` | **FALLBACK_TO_BASELINE** | `C:\Users\blazi\AI_projects\Vibe_models\quant_pipeline\portfolio_manager\v2\models\wave3\O1` |

- **Verdict Reason (`O1`):** Model beat baseline on 'brier_score' in only 1/5 years (ties=0, losses=4); falling back to baseline.

## Upstream OOF Sources (`O1`, `--use-kept-or-baseline`)

| Upstream Model | Resolved OOF Source |
| --- | --- |
| `F1` | `oof:F1_oof.parquet` |
| `N3` | `oof:N3_oof.parquet` |
| `N4` | `oof:N4_oof.parquet` |
| `P1` | `oof:P1_oof.parquet` |
| `P2` | `baseline:P2_baseline_oof.parquet` |
| `P3` | `oof:P3_oof.parquet` |
| `P4` | `baseline:P4_baseline_oof.parquet` |
| `P5` | `oof:P5_oof.parquet` |
| `X1` | `baseline:X1_baseline_oof.parquet` |
| `X2` | `oof:X2_oof.parquet` |
| `X3` | `oof:X3_oof.parquet` |

## Causal Pre-Indexed Extractor Self-Test (`O1`)

- **Passed:** `True` | **Timestamps Verified:** `3` | **Max Abs Diff:** `0.0` | **Extraction Time:** `Nones`

## Overall Validation Metrics (`O1` vs `o1_causal_barrier_class_prior`)

- **`O1` Overall:** `mean_ndcg_at_k=0.6814`, `mean_run_ic=0.3850`, `spearman_ic=0.3587`, `icir=1.2214`, `direction_accuracy=—`
- **`o1_causal_barrier_class_prior` Overall:** `mean_ndcg_at_k=0.6911`, `mean_run_ic=0.4300`, `spearman_ic=0.3577`, `icir=1.2075`, `direction_accuracy=—`

## Year-by-Year Comparison (`O1` vs `o1_causal_barrier_class_prior`)

| Year | Samples | Model `mean_ndcg_at_k` | Base `mean_ndcg_at_k` | Delta NDCG@10 | Model `mean_run_ic` | Base `mean_run_ic` | Delta Run IC | Winner | Leak Alarm |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| 2022 | 28818 | `0.6864` | `0.7440` | `-0.0576` | `0.4106` | `0.4592` | `-0.0486` | `baseline` | `False` |
| 2023 | 28725 | `0.6797` | `0.6496` | `0.0301` | `0.3447` | `0.3947` | `-0.0500` | `model` | `False` |
| 2024 | 28869 | `0.6911` | `0.6736` | `0.0175` | `0.4051` | `0.4314` | `-0.0263` | `baseline` | `False` |
| 2025 | 27975 | `0.6727` | `0.6836` | `-0.0110` | `0.3601` | `0.4143` | `-0.0542` | `baseline` | `False` |
| 2026 | 12330 | `0.6712` | `0.7216` | `-0.0504` | `0.4288` | `0.4764` | `-0.0476` | `baseline` | `False` |

## Year-by-Year Brier Score & Log-Loss (`O1` vs `o1_causal_barrier_class_prior`)

| Year | Joined Eval Rows | `O1` Brier | Baseline Brier | Brier Delta (`O1 - Base`) | `O1` Log-Loss | Baseline Log-Loss | Log-Loss Delta | Winner |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 2022 | 28,818 | `0.192077` | `0.187714` | `+0.004362` | `0.565973` | `0.558127` | `+0.007846` | `baseline` |
| 2023 | 28,725 | `0.194703` | `0.194997` | `-0.000294` | `0.569962` | `0.572552` | `-0.002589` | `model` |
| 2024 | 28,869 | `0.194924` | `0.191579` | `+0.003345` | `0.572314` | `0.564744` | `+0.007570` | `baseline` |
| 2025 | 27,975 | `0.198392` | `0.191331` | `+0.007061` | `0.578143` | `0.564930` | `+0.013213` | `baseline` |
| 2026 | 12,330 | `0.193878` | `0.179843` | `+0.014035` | `0.579665` | `0.535958` | `+0.043707` | `baseline` |

## Walk-Forward Folds & Leak-Free Inner-Training-Tail Calibrated Temperatures

| Fold | Total Train Pairs | Fit Pairs | Cal Tail Pairs | Val Runs | `train_end` | `val_start` .. `val_end` | Calibrated `T` |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- | ---: |
| `O1_y2022` | 26,717 | 12,288 | 4,008 | 1368 | `2021-12-15T18:30:01+00:00` | `2022-01-01T00:00:01+00:00` .. `2022-12-31T00:00:01+00:00` | `1.2987` |
| `O1_y2023` | 36,295 | 12,288 | 5,444 | 1366 | `2022-12-15T18:30:01+00:00` | `2023-01-01T00:00:01+00:00` .. `2023-12-31T00:00:01+00:00` | `1.5085` |
| `O1_y2024` | 45,947 | 12,288 | 6,892 | 1371 | `2023-12-14T18:30:01+00:00` | `2024-01-01T00:00:01+00:00` .. `2024-12-31T22:00:01+00:00` | `1.7523` |
| `O1_y2025` | 55,510 | 12,288 | 8,326 | 1368 | `2024-12-13T18:30:01+00:00` | `2025-01-01T00:00:01+00:00` .. `2025-12-31T22:00:01+00:00` | `1.6259` |
| `O1_y2026` | 64,814 | 12,288 | 9,722 | 604 | `2025-12-15T18:30:01+00:00` | `2026-01-01T00:00:01+00:00` .. `2026-06-11T17:30:01+00:00` | `1.1180` |

- **Final Pre-Sealed Live Checkpoint (`models/wave3/O1`):** `24,706,346` params, `calibrated_temperature = 1.1180`, `trained_through = 2026-06-10T20:00:01+00:00` (`< 2026-06-28T00:00:00Z`).
