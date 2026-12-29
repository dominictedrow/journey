# Wave 3 Stage 1 Independent Leak Audit — Model `N1` (`News filter`)

- **Audit Verdict:** **`PASS`** (0 causal, sealed-period, fold-overlap, or target leaks detected)
- **Model Keep Decision (`N1` vs `N1_baseline_oof.parquet`):** **`KEEP`** (`7/8` years won on `spearman_ic`, `7/8` years won on `rmse`, `7/8` years won on `mae`; `leak_alarm = False`)
- **Auditor Execution Mode:** Strictly read-only & CPU-only (`CUDA_VISIBLE_DEVICES=""`); zero sealed rows (`>= 2026-06-28T00:00:00Z`) opened or queried.

---

## 1. Code & Causality Audit (`src/training/wave3_n1.py`)

### 1.1 Hard Training Lock (`require_data_gate()`)
- **Verified (`PASS`):** AST inspection confirms `gate = require_data_gate(gate_path=gate_path)` is the very first executable statement in both `run_vram_gate_cuda0` (`src/training/wave3_n1.py:666`) and `run_stage1_n1` (`src/training/wave3_n1.py:1095`), followed immediately by `enforce_cpu_when_locked("cuda:0", gate_path=gate_path)`.

### 1.2 Hard Sealed Test Period Lock (`< 2026-06-28T00:00:00Z`)
- **Verified (`PASS`):** `_load_presealed_articles_and_labels` (`src/training/wave3_n1.py:800-837`) pushes `< TIMESTAMPTZ '2026-06-28T00:00:00Z'` directly into both DuckDB Parquet scan predicates before loading any rows into memory:
  - `articles.parquet` (`line 808`): `WHERE known_time < TIMESTAMPTZ '2026-06-28T00:00:00Z'` (`196,113` pre-sealed articles).
  - `labels.parquet` (`lines 816-818`): `WHERE label_name = ? AND label_end_time < TIMESTAMPTZ '2026-06-28T00:00:00Z' AND run_time < TIMESTAMPTZ '2026-06-28T00:00:00Z'` (`5,806` pre-sealed `article_relevance` rows).
  - Post-load assertions (`lines 832-835`) raise `SealedPeriodError` if any timestamp is `>= 2026-06-28T00:00:00Z`.
  - `_fast_format_articles` (`lines 840-895`) performs strictly row-local text formatting (`normalize_article_text` on `(published_time, symbols, headline, body)`) with zero cross-row statistics or fitted scalers/vocabularies.

### 1.3 Walk-Forward Fold Boundaries, XNYS Purge Gap & Train/Val Disjointness (`wf_2019 .. wf_2026`)
- **Verified (`PASS`):** Reconstructed all 8 expanding folds from pre-sealed timestamps (`usable_end = 2026-06-11T20:00:00+00:00`, 10 XNYS trading sessions prior to `2026-06-28T00:00:00Z`):
  - Every fold trains strictly on labeled articles satisfying `label_end_time <= fold.train_end` AND `article.known_time <= label.run_time` (`lines 1144-1152`).
  - Every fold scores strictly validation articles satisfying `fold.val_start <= article.known_time <= fold.val_end` (`line 1158`), with `count_xnys_sessions_between(fold.train_end, article.known_time) >= 10` on every single scored article (`min = 10` XNYS sessions).

| Fold | `train_end` (`trained_through`) | `val_start` | `val_end` | Min XNYS Gap | Train Labeled | Val Labeled | Val OOF All | `article_id` Overlap | Exact/Norm `body` Overlap | `(headline, body)` Pair Overlap | Body 4-Gram Jaccard `>=0.90` | Max Body 4-Gram Jaccard |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wf_2019` | `2018-12-14T21:18:10+00:00` | `2019-01-03T13:30:42+00:00` | `2019-12-23T17:48:42+00:00` | 11 | 829 | 281 | 8,772 | **0** | **0** | **0** | **0** | 0.6512 |
| `wf_2020` | `2019-12-16T12:46:26+00:00` | `2020-01-02T14:01:03+00:00` | `2020-12-16T21:43:52+00:00` | 10 | 1,115 | 282 | 9,554 | **0** | **0** | **0** | **0** | 0.8320* |
| `wf_2021` | `2020-12-16T21:43:52+00:00` | `2021-01-05T13:30:47+00:00` | `2021-12-30T21:15:36+00:00` | 11 | 1,402 | 280 | 8,789 | **0** | **0** | **0** | **0** | 0.6552 |
| `wf_2022` | `2021-12-17T21:15:38+00:00` | `2022-01-05T22:24:12+00:00` | `2022-12-23T21:13:15+00:00` | 11 | 1,678 | 280 | 7,998 | **0** | **0** | **0** | **0** | 0.6104 |
| `wf_2023` | `2022-12-14T22:08:53+00:00` | `2023-01-05T13:27:03+00:00` | `2023-12-29T20:49:37+00:00` | 13 | 1,959 | 280 | 8,044 | **0** | **0** | **0** | **0** | 0.6386 |
| `wf_2024` | `2023-12-14T02:34:27+00:00` | `2024-01-04T22:15:14+00:00` | `2024-12-31T12:48:51+00:00` | 13 | 2,240 | 280 | 8,092 | **0** | **0** | **0** | **0** | 0.6386 |
| `wf_2025` | `2024-12-16T11:58:34+00:00` | `2025-01-02T11:08:14+00:00` | `2025-12-30T11:03:09+00:00` | 10 | 2,514 | 280 | 8,195 | **0** | **0** | **0** | **0** | 0.6250 |
| `wf_2026` | `2025-12-16T13:00:22+00:00` | `2026-01-05T11:00:51+00:00` | `2026-06-10T20:54:23+00:00` | 11 | 2,795 | 2,982 | 87,055 | **0** | **0** | **0** | **0** | 0.6596 |

*\*Note on `wf_2020` max 4-gram Jaccard (`0.8320`):* The single pair across all 8 folds with 4-gram Jaccard `>= 0.80` is two genuinely distinct consecutive Federal Reserve FOMC releases (`fed_fomc:monetary20191211a` on `2019-12-11` vs `fed_fomc:monetary20200129a` on `2020-01-29`), which naturally reuse standard FOMC policy statement phrasing. All SEC Form 8-K validation filings have `0` exact or normalized body matches (`max 4-gram Jaccard = 0.6104 .. 0.6596`) because each filing carries its own SEC accession number, filing date, UTC acceptance timestamp, and event text.

### 1.4 Forensic Explanation of `2019–2025` Low RMSE (`0.0087..0.0253`) & High IC (`0.43..0.69`) vs `2026` (`RMSE 0.3916`, `IC 0.1585`)
- **Finding (`NO LEAK` — Source Composition & Deterministic Price-Blind Rubric Shift):**
  1. `article_relevance` targets in `data/labels/labels.parquet` are 100% price-blind (`src/labels/relevance_labeler.py::score_article`, audited in `reports/C7.md` and `reports/C7_interrater.md` with zero price/return/bar inputs).
  2. Under the signed `free_data` gate (`reports/data_gate.json`, `src/labels/build.py:80-137`), pre-`2026-04-29` labeled articles (`2016–2025`, `280–282` rows/year) come strictly from two structured sources: `sec_edgar_8k` (`272`/year) and `fed_fomc` (`8–10`/year). On `sec_edgar_8k`, `score_article` assigns `0.3720` (`0.30 + 0.45 * 0.16`) when `symbols` intersects `MAJOR_SP500_TICKERS` and `0.3225` (`0.30 + 0.45 * 0.05`) for other US S&P 500 tickers, while `fed_fomc` scores `0.92..0.99` (`3–7` discrete target values per year). Recurring quarterly Form 8-Ks by the same issuer also carry standardized SEC Item headlines (e.g., `"ADI (ANALOG DEVICES INC) Form 8-K: Item 2.02 ...; Item 9.01 ..."`, `46..97` recurring item-header strings per validation year across distinct filings with `0` body overlap). Fine-tuned ModernBERT (`include_symbols=True`) accurately learns this deterministic price-blind mapping out-of-fold (`RMSE = 0.0087..0.0253`, `IC = 0.4338..0.6917`).
  3. In **`wf_2026`** (`trained_through = 2025-12-16`), `2,851` of the `2,982` validation labels are free-form **`alpaca_news`** media wire articles (starting `2026-04-29`, spanning `44` distinct rubric values across `[0.14, 0.99]`). Because `wf_2026` had zero `alpaca_news` articles in its pre-`2025-12-16` training window, zero-shot generalization onto free-form media headlines drops to `Spearman IC = 0.1585` (`RMSE = 0.3916`) vs `KeywordFilterBaseline` `IC = 0.2261` (`RMSE = 0.3713`). Meanwhile, the final pre-sealed live checkpoint (`models/wave3/N1`, `trained_through = 2026-06-11T20:00:00+00:00`) trains on `5,785` pre-sealed labeled articles covering all sources (`sec_edgar_8k`, `fed_fomc`, `alpaca_news`, `gdelt`).

---

## 2. Parquet, Checkpoint & Shuffled-Label Null Audit

### 2.1 OOF Parquet Validation (`data/scores/oof/N1_oof.parquet` & `data/scores/baselines/N1_baseline_oof.parquet`)
- `validate_oof_scores(oof_df, enforce_oof_gap=True, allow_live=False, require_unique_keys=True)`: **`PASS`** on both `N1_oof.parquet` (`146,499` rows) and `N1_baseline_oof.parquet` (`4,945` rows).
- `max(run_time)` in `N1_oof.parquet`: `2026-06-10T20:54:23+00:00` (`<= usable_end 2026-06-11T20:00:00+00:00 < 2026-06-28T00:00:00Z`; **`0` sealed rows**).
- `max(trained_through)` in `N1_oof.parquet`: `2025-12-16T13:00:22+00:00` (`< 2026-06-28T00:00:00Z`; **`0` sealed rows**).
- Value bounds & finiteness: `min = 0.299105`, `max = 0.979036` (100% within `[0.0, 1.0]`), **`0` NaN**, **`0` Inf**.
- Key uniqueness: **`0` duplicate `SCORE_KEY_COLUMNS`**, **`0` duplicate `asset_id`s** (`146,499` unique `article_id`s).
- XNYS session purge gap: **`min_xnys_sessions(trained_through, run_time) = 10`** (`>= 10` across all `(trained_through, run_time)` pairs).

### 2.2 Checkpoint Audit (`models/wave3/N1/` & `models/wave3_folds/N1/`)
- All `8` fold checkpoints (`wf_2019 .. wf_2026`) have `metadata.json` `trained_through == fold.train_end < SEALED_START` (`149,112,833` parameters).
- Final live checkpoint `models/wave3/N1` has `trained_through = 2026-06-11T20:00:00+00:00 == usable_end < 2026-06-28T00:00:00Z`, reloads cleanly on CPU under `CUDA_VISIBLE_DEVICES=""`, produces finite `[0, 1]` scores on pre-sealed articles (`known_time >= trained_through`), and raises `ContractViolationError` if invoked at any retroactive `run_time < trained_through`.

### 2.3 5-Seed Shuffled-Label Null Check (`N = 4,945` Held-Out OOF Labeled Articles)
Permuting `article_relevance` targets across 5 independent RNG seeds collapses `N1_oof` Spearman IC from **`+0.358523`** to **`-0.002801`** mean (`max |IC| = 0.020692`):

| Seed | Overall Shuffled Spearman IC |
| ---: | ---: |
| `42` | `-0.020692` |
| `101` | `-0.011711` |
| `202` | `+0.005264` |
| `303` | `+0.013632` |
| `404` | `-0.000496` |
| **5-Seed Mean** | **`-0.002801`** |

---

## 3. Authoritative Year-by-Year Baseline Comparison (`N1_oof.parquet` vs `N1_baseline_oof.parquet`)

Independently computed from `data/scores/oof/N1_oof.parquet` joined against `data/scores/baselines/N1_baseline_oof.parquet` and pre-sealed `data/labels/labels.parquet` (`label_name = 'article_relevance'`, `N = 4,945`):

| Year | Held-Out Articles | `N1` Spearman IC | Baseline (`KeywordFilter`) IC | Delta IC | IC Winner | `N1` RMSE | Baseline RMSE | Delta RMSE | RMSE Winner | `N1` MAE | Baseline MAE |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- | ---: | ---: |
| 2019 | 281 | 0.4338 | 0.0461 | +0.3877 | **N1** | 0.0191 | 0.2691 | -0.2499 | **N1** | 0.0121 | 0.2281 |
| 2020 | 282 | 0.5165 | 0.1033 | +0.4132 | **N1** | 0.0199 | 0.2626 | -0.2427 | **N1** | 0.0111 | 0.2219 |
| 2021 | 280 | 0.5915 | 0.0987 | +0.4928 | **N1** | 0.0149 | 0.2810 | -0.2660 | **N1** | 0.0105 | 0.2385 |
| 2022 | 280 | 0.6917 | 0.1498 | +0.5419 | **N1** | 0.0144 | 0.2595 | -0.2452 | **N1** | 0.0093 | 0.2146 |
| 2023 | 280 | 0.6254 | 0.1178 | +0.5076 | **N1** | 0.0253 | 0.2813 | -0.2560 | **N1** | 0.0087 | 0.2375 |
| 2024 | 280 | 0.6290 | 0.2220 | +0.4070 | **N1** | 0.0087 | 0.2558 | -0.2471 | **N1** | 0.0046 | 0.2122 |
| 2025 | 280 | 0.6470 | 0.1203 | +0.5266 | **N1** | 0.0088 | 0.2537 | -0.2449 | **N1** | 0.0057 | 0.2091 |
| 2026 | 2,982 | 0.1585 | 0.2261 | -0.0676 | **baseline** | 0.3916 | 0.3713 | +0.0203 | **baseline** | 0.3459 | 0.3345 |
| **Overall** | **4,945** | **0.3585** | **0.1154** | **+0.2431** | **N1** | **0.3043** | **0.3336** | **-0.0293** | **N1** | **0.2121** | **0.2903** |

### `evaluate_keep_decision` Verdicts
- **Primary (`spearman_ic`, higher is better):** **`KEEP`** — won `7/8` years (`ties=0`, `losses=1`, `leak_alarm=False`).
- **Secondary (`rmse`, lower is better):** **`KEEP`** — won `7/8` years (`ties=0`, `losses=1`, `leak_alarm=False`).
- **Secondary (`mae`, lower is better):** **`KEEP`** — won `7/8` years (`ties=0`, `losses=1`, `leak_alarm=False`).
