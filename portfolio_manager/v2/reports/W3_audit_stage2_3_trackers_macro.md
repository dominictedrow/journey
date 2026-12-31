# Wave 3 Stage 2–3 (`EXP-034` Retrain) Independent CPU Leak Audit — Trackers & Macro Lane (`P1, P2, P3, P4, P5, X3, X4`)

- **Audit Verdict:** **`PASS`** (0 data, macro-vintage, forward-label boundary, inner-validation shrinkage, XNYS purge-gap, scaler, upstream OOF routing, or sealed-period leaks detected)
- **Auditor Execution Mode:** Strictly read-only & CPU-only (`os.environ['CUDA_VISIBLE_DEVICES'] = '-1'`, `torch.cuda.is_available() == False`); zero sealed rows (`>= 2026-06-28T00:00:00Z`) opened or scanned.
- **Sealed Holdout Cutoff:** `2026-06-28T00:00:00Z` | **Pre-Sealed Usable End:** `2026-06-11T20:00:00+00:00` (10 XNYS sessions prior)

## Official `EXP-034` Keep / Fallback Summary

| Model | Role | Upstream OOF Routing | Target Label | Baseline Comparator | Primary Metric | Model Overall | Baseline Overall | Years Won / Compared | Leak Audit | Authoritative Decision |
| --- | --- | --- | --- | --- | --- | ---: | ---: | :---: | :---: | --- |
| `P1` *(Stage 1 upstream)* | S&P 500 Tracker (TimeXer) | — | `scaled_5d_return` (`5d`, `SPY`) | `p1_catboost_tracker` | `rmse` | `1.0735` | `1.1691` | `7/8` | `PASS_NO_LEAK` | **`KEEP`** |
| `P2` | International Tracker (GRU + GATv2) | `P1_oof` | `scaled_5d_return` (`5d`, 9 ETFs) | `p2_catboost_tracker` | `rmse` | `1.1097` | `1.2187` | `7/8` *(2020 alarm)* | `PASS_NO_LEAK` *(bull drift)* | **`FALLBACK_TO_BASELINE`** *(preserved)* |
| `P3` | Crypto Tracker | `P1_oof`, `P2_baseline_oof` | `scaled_7d_return` (`7d`, BTC/ETH/SOL) | `p3_catboost_tracker` | `rmse` | `1.1961` | `1.3076` | `7/7` | `PASS_NO_LEAK` | **`KEEP`** |
| `P4` | Commodity Tracker (6-Expert TCN MoE) | `P1_oof`, `P3_oof` | `scaled_5d_return` (`5d`, 6 comms) | `p4_catboost_tracker` | `rmse` | `24.4292` | `22.7283` | `3/7` | `PASS_NO_LEAK` | **`FALLBACK_TO_BASELINE`** |
| `P5` | Fat Cap Tracker | `P1_oof`, `P2_baseline_oof`, `P4_baseline_oof` | `scaled_5d_excess_return` (`5d`, 10 stocks) | `p5_catboost_tracker` | `rmse` | `1.0230` | `1.0883` | `8/8` | `PASS_NO_LEAK` | **`KEEP`** |
| `X3` | Global Health Score (Tabular MAE + PCA) | `P2_baseline_oof` | Unsupervised (`world_industrial_production` sign anchor) | `unsupervised_mae_indpro_anchored` | `final_masked_mse` | `94.3%–95.0%` MSE drop | — | `8/8` | `PASS_NO_LEAK` | **`KEEP`** |
| `X4` | GDP Projection (Anchored Panel MIDAS) | `X3_oof` | `gdp_first_pub` (`90d`, 10 economies) | `x4_trailing_4q_gdp_mean` / Stage 0 Ridge AR | `rmse` | `4.1074` | `3.7888` | `2/7` | `PASS_NO_LEAK` | **`FALLBACK_TO_BASELINE`** |

> **Downstream Stage 4+ (`F1`) Routing (`collect_keep_decisions(REPORTS_DIR)`):** Stage 4+ consumes **`P1_oof.parquet`**, `P2_baseline_oof.parquet`, **`P3_oof.parquet`**, `P4_baseline_oof.parquet`, **`P5_oof.parquet`**, **`X3_oof.parquet`**, and `X4_baseline_oof.parquet`.

---

## 1. Sealed Holdout, Parquet Footer & Walk-Forward Purge-Gap Audit

All 7 retrained OOF Parquets (`P1, P2, P3, P4, P5, X3, X4`) and all 6 baseline OOF Parquets passed `validate_oof_scores(..., enforce_oof_gap=True, allow_live=False, require_unique_keys=True)` and PyArrow Parquet footer row-count verification (`footer_rows == presealed_rows`, confirming **`0` sealed rows** exist in any file):

| File | Footer / Pre-Sealed Rows | Sealed Rows | `max(run_time)` (`< 2026-06-28Z`) | `max(trained_through)` (`< 2026-06-28Z`) | NaN / Inf (`mf=0`) | Value Range | Dup Keys (`4k` / `5k`) | Min XNYS Gap | `missing_flag=0` / `1` |
| --- | ---: | ---: | --- | --- | :---: | --- | :---: | ---: | ---: |
| `oof/P1_oof.parquet` | `10,195 / 10,195` | **0** | `2026-06-11T17:30:01+00:00` | `2025-12-15T18:30:01+00:00` | `0 / 0` | `[-0.1145, +0.1286]` | `0 / 0` | **10** | `10,195 / 0` |
| `oof/P2_oof.parquet` | `16,830 / 16,830` | **0** | `2026-06-10T20:00:01+00:00` | `2025-12-15T21:00:01+00:00` | `0 / 0` | `[-0.2644, +0.3547]` | `0 / 0` | **11** | `16,830 / 0` |
| `oof/P3_oof.parquet` | `2,354 / 2,354` | **0** | `2026-06-11T00:00:01+00:00` | `2025-12-15T00:00:01+00:00` | `0 / 0` | `[-0.2707, +0.2887]` | `0 / 0` | **11** | `2,354 / 0` |
| `oof/P4_oof.parquet` | `34,055 / 34,055` | **0** | `2026-06-11T17:30:01+00:00` | `2025-12-16T18:30:01+00:00` | `0 / 0` | `[-0.0136, +0.0091]` | `0 / 0` | **10** | `34,055 / 0` |
| `oof/P5_oof.parquet` | `18,700 / 18,700` | **0** | `2026-06-10T20:00:01+00:00` | `2025-12-15T21:00:01+00:00` | `0 / 0` | `[-0.0535, +0.0434]` | `0 / 0` | **11** | `18,700 / 0` |
| `oof/X3_oof.parquet` | `7,480 / 7,480` | **0** | `2026-06-10T20:00:01+00:00` | `2025-12-15T21:00:01+00:00` | `0 / 0` | `[-4.3516, +4.2591]` | `0 / 0` | **11** | `7,480 / 0` |
| `oof/X4_oof.parquet` | `17,600 / 17,600` | **0** | `2025-12-31T21:00:01+00:00` | `2024-12-13T21:00:01+00:00` | `0 / 0` | `[-12.1315, +7.1353]` | `0 / 0` | **11** | `17,600 / 0` |
| `baselines/P1_baseline_oof.parquet` | `1,870 / 1,870` | **0** | `2026-06-10T20:00:01+00:00` | `2025-12-15T21:00:01+00:00` | `0 / 0` | `[-2.0393, +1.8219]` | `0 / 0` | **11** | `1,870 / 0` |
| `baselines/P2_baseline_oof.parquet` | `16,830 / 16,830` | **0** | `2026-06-10T20:00:01+00:00` | `2025-12-15T21:00:01+00:00` | `0 / 0` | `[-2.3398, +1.8215]` | `0 / 0` | **11** | `16,830 / 0` |
| `baselines/P3_baseline_oof.parquet` | `2,354 / 2,354` | **0** | `2026-06-11T00:00:01+00:00` | `2025-12-15T00:00:01+00:00` | `0 / 0` | `[-2.1874, +1.9948]` | `0 / 0` | **11** | `2,354 / 0` |
| `baselines/P4_baseline_oof.parquet` | `39,347 / 39,347` | **0** | `2026-06-11T17:30:01+00:00` | `2025-12-16T18:30:01+00:00` | `0 / 0` | `[-2.9673, +39.0774]` | `0 / 0` | **10** | `39,347 / 0` |
| `baselines/P5_baseline_oof.parquet` | `18,700 / 18,700` | **0** | `2026-06-10T20:00:01+00:00` | `2025-12-15T21:00:01+00:00` | `0 / 0` | `[-1.7130, +2.0376]` | `0 / 0` | **11** | `18,700 / 0` |
| `baselines/X4_baseline_oof.parquet` | `18,700 / 18,700` | **0** | `2026-06-10T20:00:01+00:00` | `2025-12-15T21:00:01+00:00` | `0 / 0` | `[-0.5106, +1.7400]` | `0 / 0` | **11** | `14,960 / 3,740` |

### `EXP-034` Inner-Validation Regularization & Forward-Label Purging Verification
- Every fold first restricts training samples to `(run_time <= fold.train_end) & (label_end_time <= fold.train_end)` before performing the inner chronological split (`[0 : n_tr]` -> `10`-session purge -> `[n_tr + 10 : n_total]`).
- Feature scalers and `5σ` target winsorization bounds fit strictly on `[0 : n_tr]`; Huber loss early stopping (`patience = 12`) and zero-centered linear shrinkage (`output_alpha in [0.03, 1.0]` for `P1..P5`, `output_alpha in [0.0, 1.0]` residual shrinkage around causal trailing-4Q GDP anchor for `X4`) are selected strictly on the purged inner-validation tail `<= fold.train_end`, never touching outer OOF validation data.

---

## 2. 5-Seed Shuffled-Label Null Check & `P2` 2020 Bull-Drift Forensics

### 2.1 5-Seed Shuffled-Label Null Check (`seeds = [0, 1, 2, 3, 4]`)
Permuting pre-sealed (`< 2026-06-28T00:00:00Z`) realized targets across 5 independent RNG seeds collapses Spearman rank IC to `~0.00` (`|mean_shuffled_ic| <= 0.0146 < 0.02`, `|z| <= 0.71σ`) and collapses centered directional accuracy to `~0.50` across all 6 supervised models (`P1, P2, P3, P4, P5, X4`):

| Model | Eval Rows (`N`) | Real Spearman IC | 5-Seed Shuffled Mean IC (`z`) | 5-Seed Mean Run IC | Shuffled Centered DirAcc | Theoretical `1σ` SE | Real RMSE | Shuffled Mean RMSE | Null Collapse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `P1` | 1,870 | `-0.036525` | **`+0.001387`** (`+0.06σ`) | n/a (scalar) | **`0.5082`** | `±0.023131` | `1.0735` | `1.0736` | **PASS** |
| `P2` | 16,830 (`1,870d × 9`) | `+0.061787` | **`+0.000298`** (`+0.04σ`) | `+0.001609` | **`0.4862`** | `±0.007709` | `1.1097` | `1.1124` | **PASS** |
| `P3` | 2,354 | `-0.002196` | **`+0.014572`** (`+0.71σ`) | n/a (scalar) | **`0.4895`** | `±0.020615` | `1.1961` | `1.1963` | **PASS** |
| `P4` | 9,726 | `-0.009633` | **`+0.003133`** (`+0.31σ`) | `+0.000937` | **`0.4879`** | `±0.010140` | `24.4292` | `24.4292` | **PASS** |
| `P5` | 18,700 (`1,870d × 10`) | `+0.025789` | **`+0.000473`** (`+0.06σ`) | `+0.001920` | **`0.4912`** | `±0.007313` | `1.0230` | `1.0233` | **PASS** |
| `X4` | 14,080 (`1,760d × 8..10`) | `+0.095647` | **`-0.001035`** (`-0.12σ`) | `-0.000904` | **`0.4995`** | `±0.008428` | `4.1074` | `4.0854` | **PASS** |

### 2.2 `P2` 2020 Uncentered `dir_acc = 0.6029` Forensics (`PASS_NO_LEAK`) & Preserved Routing
- **Why `P2`'s 2020 uncentered `direction_accuracy = 0.602915` exceeded `0.60` (`OBS-TM-01`):**
  - Across `2,277` rows (`2,264` non-zero pairs) in `2020`, realized `scaled_5d_return > 0` occurred on **`60.91%`** of country-ETF observations during the post-COVID global equity recovery, while `P2_y2020` (`trained_through = 2019-12-13T21:00:01+00:00`, pre-COVID bull regime) predicted `y_pred > 0` on **`88.16%`** of rows — yielding an unconditional zero-skill marginal sign-match expectation of **`0.5833`**.
  - Demeaning/centering 2020 predictions and targets collapses 2020 directional accuracy from `0.6029` to **`0.5103`** (`mean_run_ic = -0.0507`, `R² = +0.0022`).
  - Shuffling 2020 labels across 5 seeds reproduces uncentered `dir_acc = 0.5846` while collapsing centered `dir_acc` to **`0.5003`** and Spearman IC to **`+0.0027`**, confirming **`PASS_NO_LEAK`**.
- **Governance Decision (`FALLBACK_TO_BASELINE` Preserved):** Although `P2` beat `p2_catboost_tracker` on RMSE in `7/8` years (`1.1097` vs `1.2187` overall) with zero data leakage, `P2`'s inline **`FALLBACK_TO_BASELINE`** verdict is strictly preserved so upstream routing for `P3`, `P5`, and `X3` (trained inline on `P2_baseline_oof.parquet`) and downstream Stage 4+ (`F1`) stay 100% distributionally consistent.

---

## 3. Architecture Diagnostics (`P4` MoE Balance & `X3` Anchor Correlation)

- **`P4` 6-Expert Dilated TCN MoE Balance (`is_collapsed == False` across all 7 folds + final checkpoint):**
  - Across `P4_y2020 .. P4_y2026`, all `6` experts remain near-uniformly utilized (`normalized_entropy = 0.9991 .. 0.9997`, `effective_experts = 5.9900 .. 5.9971 / 6.0`, `max_expert_share = 0.1728 .. 0.1849 << 0.75`).
  - Final live pre-sealed checkpoint (`614,112` commodity tokens): `normalized_entropy = 0.999828`, `effective_experts = 5.9982`, `max_expert_share = 0.1724`, `is_collapsed = False` (and `is_collapsed = False` on fresh CPU reload forward probe).
  - Excluding April 14–30, 2020 WTI (`USOIL` `$0.01` contract-expiry shock, `y_true = +2,406.4949`), `P4` 2020 RMSE drops from `61.7795` to **`1.2956`**.
- **`X3` `world_industrial_production` Positive Anchor Correlation (`> 0`):**
  - `world_industrial_production` is confirmed absent (`False`) from `WIRING_TABLE["X3"].raw_inputs` and all `51` `X3` input feature columns.
  - Across all `8/8` folds (`X3_y2019 .. X3_y2026`), tabular MAE reconstruction MSE dropped by **`94.34% .. 95.04%`** with positive train-only anchor correlations (`train_ref_corr = +0.3007 .. +0.6974`; final live checkpoint **`+0.527126 > 0`**).
  - Out-of-sample OOF `global_health_1` (`1,870` runs) vs strictly PIT first-published `world_industrial_production`: **Pearson `r = +0.174354 > 0`**, **Spearman `rho = +0.182861 > 0`**.

---

## 4. CPU Live Checkpoint Reload & Single-vs-Batch Determinism (`models/wave3/{P1..P5, X3, X4}`)

All 7 live pre-sealed checkpoints reloaded cleanly onto CPU (`CUDA_VISIBLE_DEVICES='-1'`), passed 100% parameter/buffer/scaler finiteness checks, matched batch vs single-timestamp inference within fp32 tolerance (`max_abs_diff <= 4.84e-07`), and rejected retroactive `run_time < trained_through` probes with `ContractViolationError`:

| Model | Checkpoint Dir | `trained_through` (`< 2026-06-28T00:00:00Z`) | State Tensors | Total Elements | Params & Scalers Finite | CPU Single-vs-Batch `max_abs_diff` | Live `predict()` & Retroactive Guard |
| --- | --- | --- | ---: | ---: | :---: | ---: | :---: |
| `P1` | `models/wave3/P1` | `2026-06-11T20:00:00+00:00` | `61` | `86,705` | **100% (`0` NaN/Inf)** | **`2.235e-09`** | **PASS (`1` row)** |
| `P2` | `models/wave3/P2` | `2026-06-04T20:00:01+00:00` | `115` | `98,699` | **100% (`0` NaN/Inf)** | **`2.678e-09`** | **PASS (`9` rows)** |
| `P3` | `models/wave3/P3` | `2026-06-04T00:00:01+00:00` | `64` | `115,547` | **100% (`0` NaN/Inf)** | **`3.143e-09`** | **PASS (`1` row)** |
| `P4` | `models/wave3/P4` | `2026-06-04T17:30:01+00:00` | `380` | `86,575` | **100% (`0` NaN/Inf)** | **`1.863e-09`** | **PASS (`7` rows)** |
| `P5` | `models/wave3/P5` | `2026-06-04T20:00:01+00:00` | `82` | `84,948` | **100% (`0` NaN/Inf)** | **`2.037e-09`** | **PASS (`10` rows)** |
| `X3` | `models/wave3/X3` | `2026-06-11T20:00:00+00:00` | `16` | `43,609` | **100% (`0` NaN/Inf)** | **`4.842e-07`** | **PASS (`4` rows)** |
| `X4` | `models/wave3/X4` | `2026-06-11T20:00:00+00:00` | `16` | `909` | **100% (`0` NaN/Inf)** | **`0.000e+00`** | **PASS (`10` rows)** |
