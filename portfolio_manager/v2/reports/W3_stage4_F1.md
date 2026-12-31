# Wave 3 Stage 4 — F1 LightGBM Asset Ranker

- **Sealed Holdout Cutoff:** `2026-06-28T00:00:00Z` (`allow_sealed=False`)
- **Pre-Sealed Usable End:** `2026-06-11T20:00:00+00:00`
- **Device:** `cpu` | **Elapsed:** `306.197s`

## Keep / Fallback Decision

| Model | Baseline | OOF Rows | Eval Rows | Primary Metric | Years Won / Total | Leak Alarm | Decision | Checkpoint |
| --- | --- | ---: | ---: | --- | :---: | :---: | --- | --- |
| `F1` | `f1_momentum_ranker` | `3847504` | `692662` | `mean_ndcg_at_k` | `5/6` | `False` | **KEEP** | `C:\Users\blazi\AI_projects\Vibe_models\quant_pipeline\portfolio_manager\v2\models\wave3\F1` |

- **Verdict Reason (`F1`):** Model beat baseline on 'mean_ndcg_at_k' in 5/6 years (ties=0, losses=1).

## Upstream OOF Sources (`F1`, `--use-kept-or-baseline`)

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

## Causal Pre-Indexed Extractor Self-Test (`F1`)

- **Passed:** `True` | **Timestamps Verified:** `3` | **Max Abs Diff:** `9.094947017729282e-13` | **Extraction Time:** `57.765s`

## Overall Validation Metrics (`F1` vs `f1_momentum_ranker`)

- **`F1` Overall:** `mean_ndcg_at_k=0.7435`, `mean_run_ic=0.0253`, `spearman_ic=-0.0025`, `icir=0.0452`, `direction_accuracy=0.4722`
- **`f1_momentum_ranker` Overall:** `mean_ndcg_at_k=0.7402`, `mean_run_ic=0.0230`, `spearman_ic=-0.0075`, `icir=0.0401`, `direction_accuracy=0.5027`

## Year-by-Year Comparison (`F1` vs `f1_momentum_ranker`)

| Year | Samples | Model `mean_ndcg_at_k` | Base `mean_ndcg_at_k` | Delta NDCG@10 | Model `mean_run_ic` | Base `mean_run_ic` | Delta Run IC | Winner | Leak Alarm |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| 2021 | 128271 | `0.7204` | `0.7175` | `0.0029` | `0.0286` | `0.0538` | `-0.0252` | `model` | `False` |
| 2022 | 127404 | `0.7453` | `0.7609` | `-0.0157` | `0.0457` | `0.1037` | `-0.0580` | `baseline` | `False` |
| 2023 | 126781 | `0.7446` | `0.7443` | `0.0003` | `-0.0060` | `-0.0336` | `0.0276` | `model` | `False` |
| 2024 | 127735 | `0.7393` | `0.7231` | `0.0162` | `0.0005` | `-0.0472` | `0.0476` | `model` | `False` |
| 2025 | 126748 | `0.7640` | `0.7599` | `0.0041` | `0.0184` | `0.0537` | `-0.0353` | `model` | `False` |
| 2026 | 55723 | `0.7523` | `0.7297` | `0.0226` | `0.1137` | `-0.0114` | `0.1251` | `model` | `False` |
