# Wave 3 Stage 5 — O1 Kronos-Small Chart History

- **Sealed Holdout Cutoff:** `2026-06-28T00:00:00Z` (`allow_sealed=False`)
- **Pre-Sealed Usable End:** `2026-06-11T20:00:00+00:00`
- **Device:** `cuda:0` | **Elapsed:** `3024.525s`

## Keep / Fallback Decision

| Model | Baseline | OOF Rows | Eval Rows | Primary Metric | Years Won / Total | Leak Alarm | Decision | Checkpoint |
| --- | --- | ---: | ---: | --- | :---: | :---: | --- | --- |
| `O1` | `o1_causal_barrier_class_prior` | `120204` | `103332` | `brier_score` | `3/5` | `False` | **KEEP** | `C:\Users\blazi\AI_projects\Vibe_models\quant_pipeline\portfolio_manager\v2\models\wave3\O1` |

- **Verdict Reason (`O1`):** Model beat baseline on 'brier_score' in 3/5 years (ties=0, losses=2).

## Upstream OOF Sources (`O1`, `--use-kept-or-baseline`)

| Upstream Model | Resolved OOF Source |
| --- | --- |
| `F1` | `oof:F1_oof.parquet` |
| `N3` | `oof:N3_oof.parquet` |
| `N4` | `baseline:N4_baseline_oof.parquet` |
| `P1` | `baseline:P1_baseline_oof.parquet` |
| `P2` | `baseline:P2_baseline_oof.parquet` |
| `P3` | `baseline:P3_baseline_oof.parquet` |
| `P4` | `baseline:P4_baseline_oof.parquet` |
| `P5` | `baseline:P5_baseline_oof.parquet` |
| `X1` | `baseline:X1_baseline_oof.parquet` |
| `X2` | `oof:X2_oof.parquet` |
| `X3` | `oof:X3_oof.parquet` |

## Causal Pre-Indexed Extractor Self-Test (`O1`)

- **Passed:** `True` | **Timestamps Verified:** `3` (+ `1` full `score_o1` validation timestamp `2022-01-03T21:00:01+00:00`) | **Max Abs Diff:** `0.0` | **Extraction Time:** `16.62s`

## Overall Validation Metrics (`O1` vs `o1_causal_barrier_class_prior`)

- **`O1` Overall:** `mean_ndcg_at_k=0.5672`, `mean_run_ic=0.3305`, `spearman_ic=0.3517`, `icir=1.4615`, `direction_accuracy=—`
- **`o1_causal_barrier_class_prior` Overall:** `mean_ndcg_at_k=0.5616`, `mean_run_ic=0.3620`, `spearman_ic=0.3326`, `icir=1.5395`, `direction_accuracy=—`

## Year-by-Year Comparison (`O1` vs `o1_causal_barrier_class_prior`)

| Year | Samples | Model `mean_ndcg_at_k` | Base `mean_ndcg_at_k` | Delta NDCG@10 | Model `mean_run_ic` | Base `mean_run_ic` | Delta Run IC | Winner | Leak Alarm |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| 2022 | 24363 | `0.6644` | `0.6724` | `-0.0080` | `0.3970` | `0.3987` | `-0.0017` | `model` | `False` |
| 2023 | 23811 | `0.5800` | `0.4973` | `0.0828` | `0.3187` | `0.3289` | `-0.0102` | `baseline` | `False` |
| 2024 | 23379 | `0.5712` | `0.5080` | `0.0631` | `0.3430` | `0.3469` | `-0.0039` | `model` | `False` |
| 2025 | 22209 | `0.4181` | `0.5482` | `-0.1301` | `0.2264` | `0.3432` | `-0.1169` | `baseline` | `False` |
| 2026 | 9570 | `0.6460` | `0.6082` | `0.0378` | `0.4134` | `0.4303` | `-0.0169` | `model` | `False` |

## Year-by-Year Brier Score & Log-Loss (`O1` vs `o1_causal_barrier_class_prior`)

| Year | Joined Eval Rows | `O1` Brier | Baseline Brier | Brier Delta (`O1 - Base`) | `O1` Log-Loss | Baseline Log-Loss | Log-Loss Delta | Winner |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 2022 | 24,363 | `0.182986` | `0.189157` | `-0.006171` | `0.551433` | `0.561901` | `-0.010468` | `model` |
| 2023 | 23,811 | `0.200177` | `0.197952` | `+0.002225` | `0.585447` | `0.580948` | `+0.004499` | `baseline` |
| 2024 | 23,379 | `0.196016` | `0.196792` | `-0.000776` | `0.574497` | `0.577368` | `-0.002870` | `model` |
| 2025 | 22,209 | `0.207287` | `0.195388` | `+0.011899` | `0.599708` | `0.575149` | `+0.024559` | `baseline` |
| 2026 | 9,570 | `0.182707` | `0.183279` | `-0.000573` | `0.542087` | `0.544377` | `-0.002290` | `model` |

## Walk-Forward Folds & Leak-Free Inner-Training-Tail Calibrated Temperatures

| Fold | Total Train Pairs | Fit Pairs | Cal Tail Pairs | Val Runs | `train_end` | `val_start` .. `val_end` | Calibrated `T` |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- | ---: |
| `O1_y2022` | 23,715 | 12,288 | 3,557 | 251 | `2021-12-15T21:00:01+00:00` | `2022-01-03T21:00:01+00:00` .. `2022-12-30T21:00:01+00:00` | `0.8286` |
| `O1_y2023` | 31,814 | 12,288 | 4,772 | 250 | `2022-12-14T21:00:01+00:00` | `2023-01-03T21:00:01+00:00` .. `2023-12-29T21:00:01+00:00` | `2.0355` |
| `O1_y2024` | 39,829 | 12,288 | 5,974 | 252 | `2023-12-13T21:00:01+00:00` | `2024-01-02T21:00:01+00:00` .. `2024-12-31T21:00:01+00:00` | `1.6259` |
| `O1_y2025` | 47,622 | 12,288 | 7,143 | 250 | `2024-12-13T21:00:01+00:00` | `2025-01-02T21:00:01+00:00` .. `2025-12-31T21:00:01+00:00` | `1.6259` |
| `O1_y2026` | 55,015 | 12,288 | 8,252 | 110 | `2025-12-15T21:00:01+00:00` | `2026-01-02T21:00:01+00:00` .. `2026-06-10T20:00:01+00:00` | `1.0374` |

- **Final Pre-Sealed Live Checkpoint (`models/wave3/O1`):** `24,706,346` params, `calibrated_temperature = 1.1180`, `trained_through = 2026-06-10T20:00:01+00:00` (`< 2026-06-28T00:00:00Z`).
