# Wave 3 Stage 4 — F1 LightGBM Asset Ranker

- **Sealed Holdout Cutoff:** `2026-06-28T00:00:00Z` (`allow_sealed=False`)
- **Pre-Sealed Usable End:** `2026-06-11T20:00:00+00:00`
- **Device:** `cpu` | **Elapsed:** `254.667s`

## Keep / Fallback Decision

| Model | Baseline | OOF Rows | Eval Rows | Primary Metric | Years Won / Total | Leak Alarm | Decision | Checkpoint |
| --- | --- | ---: | ---: | --- | :---: | :---: | --- | --- |
| `F1` | `f1_momentum_ranker` | `3136803` | `564391` | `mean_ndcg_at_k` | `3/5` | `False` | **KEEP** | `C:\Users\blazi\AI_projects\Vibe_models\quant_pipeline\portfolio_manager\v2\models\wave3\F1` |

- **Verdict Reason (`F1`):** Model beat baseline on 'mean_ndcg_at_k' in 3/5 years (ties=0, losses=2).

## Upstream OOF Sources (`F1`, `--use-kept-or-baseline`)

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

## Causal Pre-Indexed Extractor Self-Test (`F1`)

- **Passed:** `True` | **Timestamps Verified:** `3` | **Max Abs Diff:** `9.094947017729282e-13` | **Extraction Time:** `50.421s`

## Overall Validation Metrics (`F1` vs `f1_momentum_ranker`)

- **`F1` Overall:** `mean_ndcg_at_k=0.7452`, `mean_run_ic=0.0127`, `spearman_ic=0.0046`, `icir=0.0224`, `direction_accuracy=0.4779`
- **`f1_momentum_ranker` Overall:** `mean_ndcg_at_k=0.7453`, `mean_run_ic=0.0161`, `spearman_ic=-0.0079`, `icir=0.0282`, `direction_accuracy=0.5007`

## Year-by-Year Comparison (`F1` vs `f1_momentum_ranker`)

| Year | Samples | Model `mean_ndcg_at_k` | Base `mean_ndcg_at_k` | Delta NDCG@10 | Model `mean_run_ic` | Base `mean_run_ic` | Delta Run IC | Winner | Leak Alarm |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| 2022 | 127404 | `0.7525` | `0.7609` | `-0.0084` | `0.0779` | `0.1037` | `-0.0258` | `baseline` | `False` |
| 2023 | 126781 | `0.7490` | `0.7443` | `0.0047` | `-0.0032` | `-0.0336` | `0.0304` | `model` | `False` |
| 2024 | 127735 | `0.7362` | `0.7231` | `0.0131` | `-0.0212` | `-0.0472` | `0.0260` | `model` | `False` |
| 2025 | 126748 | `0.7437` | `0.7599` | `-0.0162` | `-0.0349` | `0.0537` | `-0.0886` | `baseline` | `False` |
| 2026 | 55723 | `0.7441` | `0.7297` | `0.0145` | `0.0853` | `-0.0114` | `0.0967` | `model` | `False` |
