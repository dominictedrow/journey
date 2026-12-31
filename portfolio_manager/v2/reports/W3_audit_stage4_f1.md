# Wave 3 Stage 4 Independent Leak Audit — `F1` (`LightGBM` Cross-Sectional Asset Ranker, `EXP-034` 6-Year Retrain)

- **Audit Verdict:** **`PASS`** (0 survivorship, data, PIT vintage, forward-label boundary, XNYS purge-gap, upstream OOF routing, or sealed-period leaks detected)
- **Authoritative Model Decision:** **`KEEP`** (`F1` beat `MomentumRankerBaseline` on `mean_ndcg_at_k` in **`5 / 6`** OOF years — `2021, 2023, 2024, 2025, 2026` — improving overall `mean_ndcg_at_10` to **`0.7435`** vs `0.7402` and `mean_run_ic` to **`+0.0253`** vs `+0.0230` with `leak_alarm = False`; `F2`, `O1`, and `O3` are cleared to consume `data/scores/oof/F1_oof.parquet` and `models/wave3/F1`)
- **Auditor Execution Mode:** Strictly read-only & CPU-only (`os.environ['CUDA_VISIBLE_DEVICES'] = '-1'`, `torch.cuda.is_available() == False`); zero sealed rows (`>= 2026-06-28T00:00:00Z`) opened or queried.
- **Sealed Holdout Cutoff:** `2026-06-28T00:00:00Z` | **Pre-Sealed Usable End:** `2026-06-11T20:00:00+00:00` (10 XNYS sessions prior)

---

## Official Keep / Fallback Summary (`EXP-034` 6-Year `2021..2026` OOF)

| Model | Role | Target Labels | Baseline Comparator | Primary Metric | Model Overall (`IC`) | Baseline Overall (`IC`) | Years Won / Compared | Leak Alarm | Authoritative Decision |
| --- | --- | --- | --- | --- | ---: | ---: | :---: | :---: | --- |
| `F1` | LightGBM Cross-Sectional Asset Ranker (`lambdarank`, CPU) | `scaled_5d_return` (equities), `scaled_7d_return` (crypto) | `f1_momentum_ranker` (`MomentumRankerBaseline`) | `mean_ndcg_at_k` (`k=10`) | **`0.7435`** (`+0.0253`) | `0.7402` (`+0.0230`) | **`5/6`** (`2021, 2023, 2024, 2025, 2026`) | `False` | **`KEEP`** |

### Year-by-Year Scorecard (`F1_oof.parquet` vs `F1_baseline_oof.parquet`, `692,662` Matched Pairs)

| Year | Paired Samples | `F1` `mean_ndcg_at_10` | Baseline `mean_ndcg_at_10` | Delta NDCG@10 | `F1` `mean_run_ic` | Baseline `mean_run_ic` | `F1` `direction_accuracy` | Winner | Leak Alarm |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| 2021 | 128,271 | **`0.7204`** | `0.7175` | **`+0.0029`** | `+0.0286` | `+0.0538` | `0.4429` | **`model`** | `False` |
| 2022 | 127,404 | `0.7453` | `0.7609` | `-0.0157` | `+0.0457` | `+0.1037` | `0.5003` | `baseline` | `False` |
| 2023 | 126,781 | **`0.7446`** | `0.7443` | **`+0.0003`** | **`-0.0060`** | `-0.0336` | `0.4696` | **`model`** | `False` |
| 2024 | 127,735 | **`0.7393`** | `0.7231` | **`+0.0162`** | **`+0.0005`** | `-0.0472` | `0.4747` | **`model`** | `False` |
| 2025 | 126,748 | **`0.7640`** | `0.7599` | **`+0.0041`** | `+0.0184` | `+0.0537` | `0.4624` | **`model`** | `False` |
| 2026 | 55,723 | **`0.7523`** | `0.7297` | **`+0.0226`** | **`+0.1137`** | `-0.0114` | `0.4977` | **`model`** | `False` |

---

## 1. Code, Survivorship & Fold Causality Audit (`src/training/wave3_stage4_6.py`)

### 1.1 Hard Training Gate (`require_data_gate()`) & CPU Determinism
- **Verified (`PASS`):** `require_data_gate(gate_path=...)` is enforced prior to any real-data training at `main()` (`src/training/wave3_stage4_6.py:6076`), `run_stage_4_f1()` (`src/training/wave3_stage4_6.py:1205`), and `BaseV2Model.fit()` (`contracts/model_base.py:49`). `F1` also enforces `enforce_cpu_when_locked("cpu")` (`device_type="cpu"`, `deterministic=True`, `force_col_wise=True`).
- **Pre-Indexed Causal Extractor Equivalence (`PASS`):** `_build_f1_cross_sections_fast` verified floating-point equivalence (`max_abs_diff = 9.095e-13 <= 1e-10`, identical asset lists and `all_missing` flags) against the reference `extract_f1_inputs_at_time` + `assemble_feature_matrix` pipeline across 3 stratified timestamps (`2019-01-01T00:00:01+00:00`, `2022-09-20T17:00:01+00:00`, `2026-06-11T17:30:01+00:00`).

### 1.2 Strict `< 2026-06-28T00:00:00Z` DuckDB SQL Pushdowns & Updated `EXP-034` Upstream Routing
- **Verified (`PASS`):** Every Parquet table loader pushes `< 2026-06-28T00:00:00Z` directly into DuckDB SQL `WHERE` predicates and immediately checks `assert_strictly_presealed(...)`:
  - `series_daily.parquet` (`load_presealed_series`): `WHERE known_time < ? AND event_time < ? AND field IN (...)` (`3,758,201` pre-sealed rows; `max(known_time) = 2026-06-27T00:00:01+00:00`, `max(event_time) = 2026-06-27T00:00:00+00:00`).
  - `d12_sp500_membership/membership_intervals.parquet` (`load_presealed_membership`): `WHERE known_time < ?` (`767` pre-sealed intervals across `759` symbols; `max(known_time) = 2026-06-24T04:00:01+00:00`). Masking the `15` intervals whose removal `end_date_utc` occurred `>= 2026-06-28T00:00:00Z` to `NULL` produces **`0` constituent differences** across all `7,449` OOF cross-sections (`OBS-F1-01`).
  - `labels.parquet` (`load_presealed_labels`): `WHERE run_time < ? AND label_end_time < ? AND label_name IN ('scaled_5d_return', 'scaled_7d_return')` (`1,841,490` rows; `max(run_time) = 2026-06-20T00:00:01+00:00`, `max(label_end_time) = 2026-06-27T00:00:00+00:00`).
  - **All 15 Upstream OOF Tables (`--use-kept-or-baseline` with `EXP-034` Routing):** Loaded via `WHERE run_time < ? AND trained_through < ?` followed by `validate_oof_scores(..., enforce_oof_gap=True, allow_live=False)`. All `10` kept OOF tables (`oof/{N1,N2,N3,N4,N5,P1,P3,P5,X2,X3}_oof.parquet`, reflecting `N3, N4, N5, P1, P3, P5, X2, X3` routed from `oof`) and `5` fallback baseline tables (`baselines/{N6,P2,P4,X1,X4}_baseline_oof.parquet`) have **`0` sealed rows** (`footer_total_rows == presealed_rows`) and `min_xnys_purge_sessions` in `[10, 21]`.

### 1.3 Global & Historical Spot-Check Survivorship-Bias Audit (`2021..2026`)
- **Global Invariant (`7,449` cross-sections, `3,847,504` rows — `PASS`):** Every cross-section in `F1_oof.parquet` satisfies `known_time <= run_time AND start_date_utc <= run_time AND (end_date_utc IS NULL OR run_time <= end_date_utc)` for equities (`503..506` PIT S&P 500 constituents) plus the `13` configured crypto candidates (`516..519` total assets/run):
  - **Premature additions:** **`0`**
  - **Lingering post-removal constituents:** **`0`**
  - **Missing active PIT constituents:** **`0`**
  - **Crypto universe mismatches:** **`0`**
- **6 Concrete Historical S&P 500 Additions & Removals Verified in `F1_oof.parquet` (`2021..2026`):**

| Event | Symbol | Effective `start_date_utc` / `end_date_utc` | `known_time` | Runs Before / Active / After | Appearances Before / Active / After | Transition Boundary in `F1_oof.parquet` | Status |
| --- | --- | --- | --- | --- | --- | --- | :---: |
| **Addition** | `UBER` | Start `2023-12-18T05:00:00Z` | `2023-12-18T05:00:01Z` | `4,057` pre / `3,392` active | **`0`** pre / **`3,392`** active | Absent `2023-12-18T00:00:01Z` -> First ranked `2023-12-18T18:00:01Z` | **PASS** |
| **Addition** | `ABNB` | Start `2023-09-18T04:00:00Z` | `2023-09-18T04:00:01Z` | `3,708` pre / `3,741` active | **`0`** pre / **`3,741`** active | Absent `2023-09-18T00:00:01Z` -> First ranked `2023-09-18T17:00:01Z` | **PASS** |
| **Addition** | `PLTR` | Start `2024-09-23T04:00:00Z` | `2024-09-23T04:00:01Z` | `5,100` pre / `2,349` active | **`0`** pre / **`2,349`** active | Absent `2024-09-23T00:00:01Z` -> First ranked `2024-09-23T17:00:01Z` | **PASS** |
| **Removal** | `ATVI` | End `2023-10-18T04:00:00Z` | `2015-08-31T04:00:01Z` | `3,826` active / `3,623` post | **`3,826`** active / **`0`** post | Last ranked `2023-10-18T00:00:01Z` -> Dropped `2023-10-18T17:00:01Z` | **PASS** |
| **Removal** | `SIVB` | End `2023-03-15T04:00:00Z` | `2018-03-19T04:00:01Z` | `3,010` active / `4,439` post | **`3,010`** active / **`0`** post | Last ranked `2023-03-15T00:00:01Z` -> Dropped `2023-03-15T17:00:01Z` | **PASS** |
| **Removal** | `TWTR` | End `2022-11-01T04:00:00Z` | `2018-06-07T04:00:01Z` | `2,513` active / `4,936` post | **`2,513`** active / **`0`** post | Last ranked `2022-11-01T00:00:01Z` -> Dropped `2022-11-01T17:00:01Z` | **PASS** |

### 1.4 Forward-Label Boundary Purging & Train-Only `x1_unlock_threshold` (`6` Folds `F1_y2021..F1_y2026`)
- **Verified (`PASS`):** Every training fold (`F1_y2021 .. F1_y2026`) enforces `fold.train_start <= cs["run_time"] <= fold.train_end` **AND** `cs["max_label_end"] <= fold.train_end`, purging `12` trailing 5d/7d forward-return cross-sections per fold (`11` at `usable_end` for the live checkpoint) so zero forward return labels bleed past `fold.train_end`:

| Fold | `train_end` | `max(train label_end_time)` | Purged Bleed Runs | Kept Train Groups | `val_start` (`val_runs`) | XNYS Purge Gap | Train-Only `x1_unlock_threshold` |
| --- | --- | --- | ---: | ---: | --- | ---: | ---: |
| `F1_y2021` | `2020-12-15T18:30:01+00:00` | `2020-12-15T00:00:00+00:00` | `12` | `1,196` | `2021-01-01T00:00:01+00:00` (`1,372`) | **10** | `1.5187` |
| `F1_y2022` | `2021-12-15T18:30:01+00:00` | `2021-12-15T00:00:00+00:00` | `12` | `1,813` | `2022-01-01T00:00:01+00:00` (`1,368`) | **10** | `1.1052` |
| `F1_y2023` | `2022-12-15T18:30:01+00:00` | `2022-12-15T00:00:00+00:00` | `12` | `2,430` | `2023-01-01T00:00:01+00:00` (`1,366`) | **10** | `0.8491` |
| `F1_y2024` | `2023-12-14T18:30:01+00:00` | `2023-12-14T00:00:00+00:00` | `12` | `3,044` | `2024-01-01T00:00:01+00:00` (`1,371`) | **10** | `0.6599` |
| `F1_y2025` | `2024-12-13T18:30:01+00:00` | `2024-12-13T00:00:00+00:00` | `12` | `3,660` | `2025-01-01T00:00:01+00:00` (`1,368`) | **10** | `0.7234` |
| `F1_y2026` | `2025-12-15T18:30:01+00:00` | `2025-12-15T00:00:00+00:00` | `12` | `4,277` | `2026-01-01T00:00:01+00:00` (`604`) | **10** | `0.6693` |
| `live_ckpt` | `2026-06-11T20:00:00+00:00` | `2026-06-11T20:00:00+00:00` | `11` | `4,578` | — | — | **`0.6043335564796544`** |

---

## 2. OOF & Baseline Parquet + XNYS Purge-Gap Audit

Both `F1_oof.parquet` and `F1_baseline_oof.parquet` passed `validate_oof_scores(..., enforce_oof_gap=True, allow_live=False, require_unique_keys=True)` and Parquet footer metadata verification (`footer_total_rows == presealed_rows` -> **`0` sealed rows**):

| File | Total Rows | Sealed Rows | `min(run_time)` .. `max(run_time)` | `max(trained_through)` | NaN / Inf (`mf=0`) | Value Range | Dup Keys (`4k` / `5k`) | Min XNYS Gap | `missing_flag=0` / `1` |
| --- | ---: | ---: | --- | --- | :---: | --- | :---: | ---: | ---: |
| `oof/F1_oof.parquet` | `3,847,504` | **0** | `2021-01-01T00:00:01Z` .. `2026-06-11T17:30:01Z` | `2025-12-15T18:30:01+00:00` | `0 / 0` (`0 / 0`) | `[-2.0492, +1.7919]` | `0 / 0` | **10** | `3,847,486 / 18` |
| `baselines/F1_baseline_oof.parquet` | `956,093` | **0** | `2019-01-01T00:00:01Z` .. `2026-06-11T00:00:01Z` | `2025-12-15T00:00:01+00:00` | `0 / 0` (`0 / 0`) | `[-0.9055, +39.0476]` | `0 / 0` | **11** | `954,781 / 1,312` |

---

## 3. 5-Seed Cross-Sectional Shuffled-Label Null Check (`seeds = [42, 101, 202, 303, 404]`)

Permuting pre-sealed `scaled_5d_return` (equities) and `scaled_7d_return` (crypto) **strictly within each `run_time` cross-section** across 5 independent RNG seeds collapses `mean_run_ic` to statistical zero (`|mean_shuffled_ic| < 0.005`, all 5 seeds inside `±2σ`):

| Evaluation Set | Rows (`Cross-Sections`) | Real `mean_run_ic` (`ICIR`) | Shuffled `mean_run_ic` per Seed (`42, 101, 202, 303, 404`) | 5-Seed Mean (`z_avg`) | Theoretical `1σ` (`2σ`) Null SE | Null Collapse |
| --- | ---: | ---: | --- | ---: | ---: | :---: |
| **Paired vs Baseline** | `692,662` (`3,353`) | `+0.025257` (`+0.0452`) | `[-0.007982, +0.012021, +0.004270, +0.002901, +0.003560]` (all `5/5` within `±2σ`, `max |z| = 1.28σ`) | **`+0.002954`** (`+0.70σ`) | `±0.009416` (`±0.018831`) | **PASS** (`< 0.005`) |
| **Full `F1` Labeled** | `712,542` (`3,353`) | `+0.020432` (`+0.0787`) | `[+0.001954, +0.002404, +0.001308, -0.003456, -0.003512]` (all `5/5` within `±2σ`, `max |z| = 0.91σ`) | **`-0.000260`** (`-0.15σ`) | `±0.003870` (`±0.007740`) | **PASS** (`< 0.005`) |

---

## 4. CPU Checkpoint Reload Verification (`models/wave3/F1`)

- **Zero Pickle Serialization (`PASS`):** `models/wave3/F1` contains only native text `ranker.txt` and `metadata.json`.
- **CPU Reload & Metadata (`PASS`):** `F1AssetDecisionModel.load("models/wave3/F1")` reloaded cleanly onto CPU (`CUDA_VISIBLE_DEVICES='-1'`, `torch.cuda.is_available() == False`) with `trained_through = 2026-06-11T20:00:00+00:00 < 2026-06-28T00:00:00Z` (exact match to `usable_end`), `300` trees, `18,300` decision nodes, `74` features, finite `x1_unlock_threshold = 0.6043335564796544` (exact match to recomputed pre-sealed `60th` percentile across `4,578` training groups), and 100% finite feature importances (top 10 features by gain: `realized_vol_20d` `7011.51`, `sector_code` `5940.81`, `log_dollar_volume_20d` `5468.14`, `score_N5_sector_projected_return` `4226.19`, `score_N1_relevance` `4040.73`, `ret_60d` `3946.19`, `days_since_earnings` `3579.75`, `score_X2_consumer_wellbeing` `3517.15`, `score_X1_crypto_macro_risk` `3268.07`, `realized_vol_60d` `3184.65`).
- **Live Inference & Retroactive Guard (`PASS`):** `predict(..., fold_id="live")` succeeded on CPU at `run_time == trained_through` (`516` finite asset scores) and raised `ContractViolationError` when probed with `run_time < trained_through`.
