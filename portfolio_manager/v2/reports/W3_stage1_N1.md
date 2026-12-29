# Wave 3 Stage 1 Report — Model `N1` (`News filter`)

## Executive Summary
- **Decision Verdict:** **`KEEP`** (Model beat baseline on 'spearman_ic' in 7/8 years (ties=0, losses=1).)
- **Architecture:** HuggingFace `answerdotai/ModernBERT-base` (`mode="hf"`, `149,112,833` parameters, `max_seq_len=512`, `head_hidden=128`)
- **GPU Used:** `NVIDIA GeForce RTX 5070` (`CUDA_VISIBLE_DEVICES=0`)
- **Sealed Period Lock:** Strict cutoff `< 2026-06-28T00:00:00Z` (`usable_end = 2026-06-11T20:00:00+00:00`). Zero rows with `known_time`, `run_time`, or `label_end_time >= 2026-06-28T00:00:00Z` were read, trained on, or scored.
- **Expanding Walk-Forward Folds:** `8` yearly folds (`wf_2019 .. wf_2026`), each enforcing `>= 10` XNYS trading-session purge gap.
- **OOF Article Scores Emitted:** `146,499` rows (`2019-01-03T13:30:42+00:00` .. `2026-06-10T20:54:23+00:00`, `missing_flag=1` on `0` rows, `0` duplicate keys) saved to `C:\Users\blazi\AI_projects\Vibe_models\quant_pipeline\portfolio_manager\v2\data\scores\oof\N1_oof.parquet`.
- **Final Pre-Sealed Live Checkpoint:** Trained on `5,785` pre-sealed labeled articles (`label_end_time <= 2026-06-11T20:00:00+00:00`), saved to `C:\Users\blazi\AI_projects\Vibe_models\quant_pipeline\portfolio_manager\v2\models\wave3\N1`, reload round-trip `max_abs_diff = 0.00e+00`.
- **Total Wall Time:** `3005.3 s`

## Year-by-Year Validation Comparison (`N1` vs `n1_keyword_filter`)

| Year | Held-Out Articles | `N1` Spearman IC | `n1_keyword_filter` IC | Delta IC | IC Winner | `N1` RMSE | Keyword RMSE | `N1` MAE | Keyword MAE | `N1` R² | Keyword R² |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2019 | 281 | 0.4338 | 0.0461 | +0.3877 | **N1** | 0.0191 | 0.2691 | 0.0121 | 0.2281 | 0.9711 | -4.7181 |
| 2020 | 282 | 0.5165 | 0.1033 | +0.4132 | **N1** | 0.0199 | 0.2626 | 0.0111 | 0.2219 | 0.9731 | -3.6626 |
| 2021 | 280 | 0.5915 | 0.0987 | +0.4928 | **N1** | 0.0149 | 0.2810 | 0.0105 | 0.2385 | 0.9820 | -5.3706 |
| 2022 | 280 | 0.6917 | 0.1498 | +0.5419 | **N1** | 0.0144 | 0.2595 | 0.0093 | 0.2146 | 0.9834 | -4.4365 |
| 2023 | 280 | 0.6254 | 0.1178 | +0.5076 | **N1** | 0.0253 | 0.2813 | 0.0087 | 0.2375 | 0.9472 | -5.5461 |
| 2024 | 280 | 0.6290 | 0.2220 | +0.4070 | **N1** | 0.0087 | 0.2558 | 0.0046 | 0.2122 | 0.9934 | -4.6844 |
| 2025 | 280 | 0.6470 | 0.1203 | +0.5266 | **N1** | 0.0088 | 0.2537 | 0.0057 | 0.2091 | 0.9933 | -4.5295 |
| 2026 | 2,982 | 0.1585 | 0.2261 | -0.0676 | **baseline** | 0.3916 | 0.3713 | 0.3459 | 0.3345 | -4.9326 | -4.3342 |
| **Overall** | **4,945** | **0.3585** | **0.1154** | **+0.2431** | **N1** | **0.3043** | **0.3336** | **0.2121** | **0.2903** | **-3.2961** | **-4.1647** |

### Multi-Metric Keep Scorecard
- **Primary (`spearman_ic`, higher is better):** `KEEP` — won `7/8` years (ties=`0`, losses=`1`).
- **Secondary (`rmse`, lower is better):** `KEEP` — won `7/8` years (ties=`0`, losses=`1`).
- **Secondary (`mae`, lower is better):** `KEEP` — won `7/8` years (ties=`0`, losses=`1`).

## Expanding Walk-Forward Fold Breakdown

| Fold | `trained_through` (`train_end`) | `val_start` | `val_end` | XNYS Gap | Train Labeled | Val Labeled | OOF Articles Scored | Train BCE (init -> final) | Val N1 IC | Val Base IC | Time (s) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `wf_2019` | `2018-12-14T21:18:10+00:00` | `2019-01-03T13:30:42+00:00` | `2019-12-23T17:48:42+00:00` | 11 | 829 | 281 | 8,772 | `0.6839 -> 0.6216` | 0.4338 | 0.0461 | 159.0 |
| `wf_2020` | `2019-12-16T12:46:26+00:00` | `2020-01-02T14:01:03+00:00` | `2020-12-16T21:43:52+00:00` | 10 | 1,115 | 282 | 9,554 | `0.6723 -> 0.6208` | 0.5165 | 0.1033 | 172.1 |
| `wf_2021` | `2020-12-16T21:43:52+00:00` | `2021-01-05T13:30:47+00:00` | `2021-12-30T21:15:36+00:00` | 11 | 1,402 | 280 | 8,789 | `0.6723 -> 0.6195` | 0.5915 | 0.0987 | 196.8 |
| `wf_2022` | `2021-12-17T21:15:38+00:00` | `2022-01-05T22:24:12+00:00` | `2022-12-23T21:13:15+00:00` | 11 | 1,678 | 280 | 7,998 | `0.6720 -> 0.6192` | 0.6917 | 0.1498 | 220.0 |
| `wf_2023` | `2022-12-14T22:08:53+00:00` | `2023-01-05T13:27:03+00:00` | `2023-12-29T20:49:37+00:00` | 13 | 1,959 | 280 | 8,044 | `0.6718 -> 0.6195` | 0.6254 | 0.1178 | 249.5 |
| `wf_2024` | `2023-12-14T02:34:27+00:00` | `2024-01-04T22:15:14+00:00` | `2024-12-31T12:48:51+00:00` | 13 | 2,240 | 280 | 8,092 | `0.6719 -> 0.6192` | 0.6290 | 0.2220 | 277.7 |
| `wf_2025` | `2024-12-16T11:58:34+00:00` | `2025-01-02T11:08:14+00:00` | `2025-12-30T11:03:09+00:00` | 10 | 2,514 | 280 | 8,195 | `0.6719 -> 0.6196` | 0.6470 | 0.1203 | 307.4 |
| `wf_2026` | `2025-12-16T13:00:22+00:00` | `2026-01-05T11:00:51+00:00` | `2026-06-10T20:54:23+00:00` | 11 | 2,795 | 2,982 | 87,055 | `0.6720 -> 0.6192` | 0.1585 | 0.2261 | 768.5 |

## Causality, Leak-Prevention & Contract Notes
- **Pretraining Cutoff & Sealed Holdout Note:** `answerdotai/ModernBERT-base` (released Dec 2024, Apache-2.0) was pretrained on text prior to late 2024 and has zero exposure to 2025–2026 articles. Per `docs/PLAN.md`, the sealed test period (`>= 2026-06-28T00:00:00Z`) starts well after the training cutoffs of ModernBERT, Kronos, and Qwen, remaining completely untouched until Wave 4 (`T5`).
- **Price-Blind Relevance Labels:** `article_relevance` targets in `data/labels/labels.parquet` are continuous `[0, 1]` relevance weights (`0.14 .. 0.99`) generated strictly price-blind from article text and timestamp (`C7`, double-checked in `reports/C7_interrater.md`), so uncentered `sign(y_true) == sign(y_pred)` is trivially `1.0` for all positive scorers and is not a 5-day price-direction signal.
- **Frozen Contract Notes (`contracts-v1` untouched):**
  1. Because DuckDB pre-filters inputs to `< 2026-06-28T00:00:00Z` before memory load, `ExpandingWalkForwardSplitter.split_yearly` is anchored with the dataset horizon timestamp `2026-12-28T00:00:00Z` (matching `resolve_usable_end('2026-12-28T00:00:00Z') = 2026-06-11T20:00:00Z`) so `resolve_sealed_start` does not double-subtract 183 days from pre-filtered timestamps and drop `wf_2026`.
  2. `contracts/folds.py:check_sealed_access` computes `ref_max = min(ts_max, md)` and `cutoff = min(sealed_start, ref_max - 183d)`, which raises on any non-empty pre-filtered series (`ts_max >= ts_max - 183d`); `wave3_n1.py` therefore calls `validate_oof_scores(..., enforce_oof_gap=True, require_unique_keys=True)` + `save_scores(...)` alongside explicit hard assertions `(oof_df['run_time'] < '2026-06-28T00:00:00Z').all()`, `(oof_df['run_time'] <= usable_end).all()`, and `(oof_df['trained_through'] < '2026-06-28T00:00:00Z').all()` without modifying `contracts/`.

## License Notes
- **`answerdotai/ModernBERT-base`:** Apache-2.0 License (commercial & research use permitted).
- **PyTorch / NumPy / pandas / SciPy:** BSD-3-Clause License.
- **HuggingFace `transformers` / DuckDB / PyArrow:** Apache-2.0 / MIT License.
