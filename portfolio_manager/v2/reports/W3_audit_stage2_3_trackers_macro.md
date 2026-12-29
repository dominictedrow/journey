# Wave 3 Stage 2–3 Independent Leak Audit — Trackers & Macro Lane (`P2, P3, P4, P5, X3, X4`)

- **Audit Verdict:** **`PASS`** (0 data, macro-vintage, forward-label boundary, XNYS purge-gap, scaler, upstream OOF routing, or sealed-period leaks detected)
- **Auditor Execution Mode:** Strictly read-only & CPU-only (`$env:CUDA_VISIBLE_DEVICES = '-1'`, `torch.cuda.is_available() == False`); zero sealed rows (`>= 2026-06-28T00:00:00Z`) opened or scanned.
- **Sealed Holdout Cutoff:** `2026-06-28T00:00:00Z` | **Pre-Sealed Usable End:** `2026-06-11T20:00:00+00:00` (10 XNYS sessions prior)

## Official Keep / Fallback Summary

| Model | Role | Target Label | Baseline Comparator | Primary Metric | Model Overall | Baseline Overall | Years Won / Compared | Leak Alarm | Authoritative Decision |
| --- | --- | --- | --- | --- | ---: | ---: | :---: | :---: | --- |
| `P2` | International Tracker (GRU + GATv2) | `scaled_5d_return` (`5d`, 9 ETFs) | `p2_catboost_tracker` | `rmse` | `1.3632` | `1.2187` | `1/8` | `False` | **`FALLBACK_TO_BASELINE`** |
| `P3` | Crypto Tracker | `scaled_7d_return` (`7d`, BTC/ETH/SOL) | `p3_catboost_tracker` | `rmse` | `1.4611` | `1.3076` | `2/7` | `False` | **`FALLBACK_TO_BASELINE`** |
| `P4` | Commodity Tracker (6-Expert TCN MoE) | `scaled_5d_return` (`5d`, 6 comms) | `p4_catboost_tracker` | `rmse` | `24.4241` | `22.7283` | `2/7` | `False` | **`FALLBACK_TO_BASELINE`** |
| `P5` | Fat Cap Tracker | `scaled_5d_excess_return` (`5d`, 10 stocks) | `p5_catboost_tracker` | `rmse` | `1.2525` | `1.0883` | `1/8` | `False` | **`FALLBACK_TO_BASELINE`** |
| `X3` | Global Health Score (Tabular MAE + PCA) | Unsupervised (`world_industrial_production` sign anchor) | `unsupervised_mae_indpro_anchored` | `final_masked_mse` | `94.3%–95.0%` MSE drop | — | `8/8` | `False` | **`KEEP`** |
| `X4` | GDP Projection (Hierarchical Panel MIDAS) | `gdp_first_pub` (`90d`, 10 economies) | `x4_trailing_4q_gdp_mean` / Stage 0 Ridge AR | `rmse` | `8.4310` | `3.7888` | `0/7` | `False` | **`FALLBACK_TO_BASELINE`** |

> **Downstream Stage 4 (`F1`) Routing (`--use-kept-or-baseline`):** Stage 4+ consumes `P2_baseline_oof.parquet`, `P3_baseline_oof.parquet`, `P4_baseline_oof.parquet`, `P5_baseline_oof.parquet`, **`X3_oof.parquet`**, and `X4_baseline_oof.parquet`.

---

## 1. Code, Vintage & Fold Causality Audit (`src/training/wave3_stage2_3.py`)

### 1.1 Hard Training Gate (`require_data_gate()`)
- **Verified (`PASS`):** AST inspection confirms `require_data_gate(gate_path=...)` is enforced prior to any real-data fit at:
  - `main()` (`src/training/wave3_stage2_3.py:5130`)
  - `run_trackers_macro_lane()` (`src/training/wave3_stage2_3.py:3869`)
  - `BaseV2Model.fit()` (`contracts/model_base.py:49`, inherited by `P2Model`, `P3Model`, `P4Model`, `P5Model`, `X3GlobalHealthModel`, `X4GDPProjectionModel`, and `CatBoostTrackerBaseline`).

### 1.2 Hard Sealed Holdout Pushdown (`< 2026-06-28T00:00:00Z`) & First-Published Macro Vintages
- **Verified (`PASS`):** Every Parquet table loader pushes `< 2026-06-28T00:00:00Z` directly into DuckDB SQL `WHERE` predicates and immediately checks `assert_strictly_presealed(...)`:
  - `_load_trackers_macro_presealed_series` (`lines 3156-3189`): `WHERE known_time < ? AND event_time < ? AND field IN (...)` (`3,477,433` rows loaded; `max(known_time) = 2026-06-27T23:30:01+00:00`, `max(event_time) = 2026-06-27T23:30:00+00:00`). All macro, `policy_rate`, `eps_actual`, and `gdp_first_pub` series collapse strictly to first-published vintage (`drop_duplicates(..., keep="first")` on earliest `known_time <= run_time`) so later macro revisions never leak.
  - `load_presealed_labels` (`lines 224-256`): `WHERE run_time < ? AND label_end_time < ?` (`1,867,590` rows including causally derived `P5` `scaled_5d_excess_return`; `max(run_time) = 2026-06-20T00:00:01+00:00`, `max(label_end_time) = 2026-06-27T00:00:00+00:00`).
  - `load_presealed_oof_scores` (`lines 259-290`): `WHERE run_time < ? AND trained_through < ?` followed by `validate_oof_scores(..., enforce_oof_gap=True, allow_live=False)`.

### 1.3 Walk-Forward Fold Causality, Forward-Label Purging, `X3` Anchor Isolation & Upstream Routing
- **Zero Forward-Label Overlap Across `fold.train_end` (`PASS`):**
  - **`P2` (`8` folds `y2019..y2026`) & `P5` (`8` folds `y2019..y2026`):** `tr_idx` requires `(run_time <= fold.train_end) & (batch_max_end <= fold.train_end)`. In every fold, `5` trailing 5-trading-day forward return dates crossing `fold.train_end` are purged (`4` purged at `usable_end` for final checkpoint).
  - **`P3` (`7` folds `y2020..y2026`):** `tr_idx` purges `7` trailing 7-calendar-day crypto forward return timestamps at every `fold.train_end` (`7` purged at `usable_end`).
  - **`P4` (`7` folds `y2020..y2026`):** `tr_idx` purges `15` trailing multi-session (`18:00` / `18:30` / `22:00` UTC) 5-day forward return timestamps at every `fold.train_end` (`15` purged at `usable_end`).
  - **`X4` (`7` folds `y2019..y2025`):** `_slice_x4_dataset_for_fold` requires `(run_time <= fold.train_end) & (label_end_time <= fold.train_end)`, purging **`928 .. 1,240`** trailing quarterly `gdp_first_pub` panel rows whose first-publication `known_time` crosses `fold.train_end` in every fold (`384` purged at `usable_end`). Furthermore, because Q2-2026 GDP is first published in July 2026 (`>= 2026-06-28T00:00:00Z`), `label_end_time < SEALED_START_TS` excluded all H1-2026 `X4` target rows (`OBS-TM-03`), preventing any sealed Q2-2026 GDP print from leaking backward.
- **`X3` Unsupervised Cutoff & `world_industrial_production` Exclusion (`PASS`):**
  - Verified `world_industrial_production` is **`False` (absent)** in `WIRING_TABLE["X3"].raw_inputs` (`16` macro keys) and **`False` (absent)** across all `51` feature columns of `x3_feature_names(load_x3_config())`.
  - In every `X3` fold (`y2019..y2026`), `_slice_x3_dataset_for_cutoff(full_x3_ds, fold.train_end)` restricts `keep_idx` strictly to `run_time <= fold.train_end`. `X3ScalerState.fit`, `GlobalHealthMAENet`, SVD PCA components, and `sign_vector[0]` sign-pinning to first-published `world_industrial_production` are fitted exclusively on `keep_idx` (never touching validation data).
- **Per-Fold Scaler & Weight Reset + Upstream OOF Routing (`PASS`):**
  - Every fold instantiates a fresh model and fits a fresh train-only feature scaler (`P2FeatureScaler`, `P3FeatureScaler`, `P4FeatureScaler`, `P5FeatureScaler`, `X3ScalerState`, `X4ScalerState`).
  - `--use-kept-or-baseline` accurately routed `P1_baseline_oof.parquet` -> `{P2, P3, P4, P5}`, `P2_baseline_oof.parquet` -> `{P3, P5, X3}`, `P3_baseline_oof.parquet` -> `P4`, `P4_baseline_oof.parquet` -> `P5`, and `X3_oof.parquet` -> `X4`. Across all 5 routed upstream tables (`67,881` rows total), `0` rows have `trained_through >= run_time` (`min_xnys_purge_sessions >= 10`), guaranteeing `score.trained_through < score.run_time <= query_rt` on 100% of PIT lookups.

---

## 2. OOF & Baseline Parquet + XNYS Purge-Gap Audit

All 6 candidate OOF Parquets and 5 baseline OOF Parquets (plus upstream `P1_baseline_oof.parquet`) passed `validate_oof_scores(..., enforce_oof_gap=True, allow_live=False, require_unique_keys=True)` and Parquet footer row-count verification (`footer_total_rows == presealed_rows`, confirming **`0` sealed rows** exist in any file):

| File | Total Rows | Sealed Rows | `max(run_time)` | `max(trained_through)` | NaN / Inf | Value Range | Dup Keys (`4k` / `5k`) | Min XNYS Gap | `missing_flag=0` / `1` |
| --- | ---: | ---: | --- | --- | :---: | --- | :---: | ---: | ---: |
| `oof/P2_oof.parquet` | 16,830 | **0** | `2026-06-10T20:00:01+00:00` | `2025-12-15T21:00:01+00:00` | `0 / 0` | `[-3.4519, +3.0790]` | `0 / 0` | **11** | `16,830 / 0` |
| `oof/P3_oof.parquet` | 2,354 | **0** | `2026-06-11T00:00:01+00:00` | `2025-12-15T00:00:01+00:00` | `0 / 0` | `[-3.0054, +2.3486]` | `0 / 0` | **11** | `2,354 / 0` |
| `oof/P4_oof.parquet` | 34,055 | **0** | `2026-06-11T17:30:01+00:00` | `2025-12-16T18:30:01+00:00` | `0 / 0` | `[-3.3031, +3.4521]` | `0 / 0` | **10** | `34,055 / 0` |
| `oof/P5_oof.parquet` | 18,700 | **0** | `2026-06-10T20:00:01+00:00` | `2025-12-15T21:00:01+00:00` | `0 / 0` | `[-5.1175, +6.0596]` | `0 / 0` | **11** | `18,700 / 0` |
| `oof/X3_oof.parquet` | 7,480 | **0** | `2026-06-10T20:00:01+00:00` | `2025-12-15T21:00:01+00:00` | `0 / 0` | `[-4.3516, +4.2591]` | `0 / 0` | **11** | `7,480 / 0` |
| `oof/X4_oof.parquet` | 17,600 | **0** | `2025-12-31T21:00:01+00:00` | `2024-12-13T21:00:01+00:00` | `0 / 0` | `[-27.6335, +41.7238]` | `0 / 0` | **11** | `17,600 / 0` |
| `baselines/P2_baseline_oof.parquet` | 16,830 | **0** | `2026-06-10T20:00:01+00:00` | `2025-12-15T21:00:01+00:00` | `0 / 0` | `[-2.3398, +1.8215]` | `0 / 0` | **11** | `16,830 / 0` |
| `baselines/P3_baseline_oof.parquet` | 2,354 | **0** | `2026-06-11T00:00:01+00:00` | `2025-12-15T00:00:01+00:00` | `0 / 0` | `[-2.1874, +1.9948]` | `0 / 0` | **11** | `2,354 / 0` |
| `baselines/P4_baseline_oof.parquet` | 39,347 | **0** | `2026-06-11T17:30:01+00:00` | `2025-12-16T18:30:01+00:00` | `0 / 0` | `[-2.9673, +39.0774]` | `0 / 0` | **10** | `39,347 / 0` |
| `baselines/P5_baseline_oof.parquet` | 18,700 | **0** | `2026-06-10T20:00:01+00:00` | `2025-12-15T21:00:01+00:00` | `0 / 0` | `[-1.7130, +2.0376]` | `0 / 0` | **11** | `18,700 / 0` |
| `baselines/X4_baseline_oof.parquet` | 18,700 | **0** | `2026-06-10T20:00:01+00:00` | `2025-12-15T21:00:01+00:00` | `0 / 0` | `[-0.5106, +1.7400]` | `0 / 0` | **11** | `14,960 / 3,740` |

---

## 3. 5-Seed Shuffled-Label Null Check & Architecture / Market Forensics

### 3.1 5-Seed Shuffled-Label Null Check (`seeds = [42, 101, 202, 303, 404]`)
Permuting pre-sealed realized targets across 5 independent RNG seeds collapses Spearman rank IC to statistical zero (`|z_mean| <= 0.64σ`, well inside `±2σ`) across all 5 supervised models (`P2, P3, P4, P5, X4`):

| Model | Eval Rows (`N`) | Real Spearman IC | 5-Seed Shuffled Mean IC (`z`) | 5-Seed Mean Run IC | Theoretical `1σ` Null SE | Real RMSE | 5-Seed Shuffled Mean RMSE | Null Collapse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `P2` | 16,830 (`1,870d × 9`) | `+0.034813` | **`+0.003884`** (`+0.50σ` i.i.d. / `+0.17σ` date) | `+0.001084` | `±0.007709` (`±0.0231` date) | `1.3632` | `1.3919` | **PASS** |
| `P3` | 2,354 | `-0.088373` | **`+0.006089`** (`+0.30σ`) | n/a (scalar) | `±0.020615` | `1.4611` | `1.3855` | **PASS** |
| `P4` | 9,726 | `-0.001678` | **`-0.006476`** (`-0.64σ`) | `-0.001653` | `±0.010140` | `24.4241` | `24.4372` | **PASS** |
| `P5` | 18,700 (`1,870d × 10`) | `-0.002779` | **`-0.000814`** (`-0.11σ`) | `+0.002519` | `±0.007313` | `1.2525` | `1.2422` | **PASS** |
| `X4` | 14,080 (`1,760d × 8..10`) | `+0.127940` | **`+0.005013`** (`+0.59σ`) | `+0.002793` | `±0.008428` | `8.4310` | `8.5172` | **PASS** |

### 3.2 `X3` Out-of-Sample `world_industrial_production` Direction-Anchoring Audit
- Across all `8` expanding walk-forward folds (`X3_y2019 .. X3_y2026`), `X3` reduced tabular reconstruction MSE by **`94.34% .. 95.04%`** (`PC1` explained variance `16.59% .. 28.89%`) with positive train-split reference correlations (`train_ref_corr = +0.3007 .. +0.6974`; final live checkpoint `+0.5271`).
- **Out-of-Sample OOF Verification (`1,870` runs, `2019-01-02 .. 2026-06-10`):** Joining `X3_oof.parquet` (`global_health_1`) against strictly first-published pre-sealed `world_industrial_production` (`known_time <= run_time`) confirms positive overall out-of-sample alignment: **Pearson `r = +0.174354` (`p < 1e-13`) and Spearman `rho = +0.182861` (`p < 1e-14`)**, with strong out-of-sample tracking across macro industrial cycles (`X3_y2020`: Pearson `+0.4633` / Spearman `+0.6457`; `X3_y2021`: `+0.4558` / `+0.3240`; `X3_y2022`: `+0.7548` / `+0.5347`).

### 3.3 `P4` MoE Expert Utilization Balance & April 2020 WTI Crude Oil (`USOIL`) Shock Forensics
- **Zero MoE Collapse (`is_collapsed == False` across all 7 folds + final checkpoint):**
  - Across `P4_y2020 .. P4_y2026`, all `6` causal dilated TCN experts remain tightly balanced (`normalized_entropy = 0.9985 .. 0.9993`, `effective_experts = 5.9838 .. 5.9923 / 6.0`, `max_expert_share = 0.1738 .. 0.1862 << 0.75`).
  - Final pre-sealed checkpoint (`1,872,480` commodity tokens): `normalized_entropy = 0.9928`, `effective_experts = 5.9233`, `max_expert_share = 0.1937` (`mean_gate_prob = [0.1866, 0.1937, 0.1857, 0.1434, 0.1694, 0.1212]`, `top1_fraction = [0.1750, 0.1816, 0.1740, 0.1666, 0.1523, 0.1505]`, `is_collapsed = False`).
- **Why `P4` 2020 RMSE was `61.7472` (Model) and `61.7549` (CatBoost Baseline) (`OBS-TM-01`, Zero Leak):**
  - In pre-sealed `series_core.parquet` (`yahoo_finance_futures`), `USOIL` `close_1d` fell from `$18.27` (`2020-04-17`) to **`$0.01`** on **`2020-04-20T21:00:00+00:00`** (historic May 2020 WTI front-month contract expiry collapse, floored at `$0.01` by Yahoo Finance) before rebounding to **`$12.78`** five sessions later (`2020-04-27`).
  - That single `1,277x` rebound off `$0.01` produced `y_true = +2,406.4949` in `USOIL` `scaled_5d_return` at `run_time = 2020-04-20T21:00:01+00:00` (`USOIL` 2020 RMSE `= 151.2162`), whereas all 5 other commodities had normal 2020 RMSE (`SUGAR = 1.2575`, `XAUUSD = 1.3065`, `XAGUSD = 1.4326`, `COFFEE = 1.4975`, `COPPER = 1.5442`).
  - Excluding `USOIL` during `2020-04-14 .. 2020-04-30` drops `P4` 2020 RMSE from **`61.7472` to `1.4637`**, confirming genuine historical WTI market volatility rather than any data or leak defect.

---

## 4. CPU Checkpoint Reload & Finite-Parameter Verification (`models/wave3/{P2..P5, X3, X4}`)

All 6 live pre-sealed checkpoints reloaded cleanly onto CPU (`CUDA_VISIBLE_DEVICES='-1'`), passed 100% parameter/buffer/scaler finiteness checks, emitted valid live predictions at `trained_through`, and raised `ContractViolationError` when probed with a retroactive `run_time < trained_through`:

| Model | Checkpoint Dir | `trained_through` (`< 2026-06-28T00:00:00Z`) | State Tensors | Total Elements | Params & Scalers Finite | CPU Live `predict()` | Retroactive Guard |
| --- | --- | --- | ---: | ---: | :---: | :---: | :---: |
| `P2` | `models/wave3/P2` | `2026-06-04T20:00:01+00:00` | `115` | `283,763` | **100% (`0` NaN/Inf)** | **PASS (`9` rows)** | **PASS** |
| `P3` | `models/wave3/P3` | `2026-06-04T00:00:01+00:00` | `64` | `221,067` | **100% (`0` NaN/Inf)** | **PASS (`1` row)** | **PASS** |
| `P4` | `models/wave3/P4` | `2026-06-04T17:30:01+00:00` | `386` | `268,762` | **100% (`0` NaN/Inf)** | **PASS (`7` rows)** | **PASS** |
| `P5` | `models/wave3/P5` | `2026-06-04T20:00:01+00:00` | `82` | `348,196` | **100% (`0` NaN/Inf)** | **PASS (`10` rows)** | **PASS** |
| `X3` | `models/wave3/X3` | `2026-06-11T20:00:00+00:00` | `16` | `43,609` | **100% (`0` NaN/Inf)** | **PASS (`4` rows)** | **PASS** |
| `X4` | `models/wave3/X4` | `2026-06-11T20:00:00+00:00` | `13` | `897` | **100% (`0` NaN/Inf)** | **PASS (`10` rows)** | **PASS** |
