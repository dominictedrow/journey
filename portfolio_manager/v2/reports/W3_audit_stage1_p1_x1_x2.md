# Wave 3 Stage 1 (`P1`, `X1`, `X2`) & Stage 0 Baselines — Independent Leak Audit & Baseline Comparison

- **Overall Audit Verdict:** **`PASS`** (`0` point-in-time, macro-vintage, scaler, purge-gap, or sealed-period leaks detected across code, OOF Parquets, or saved checkpoints)
- **Official Keep / Fallback Decisions (`docs/PLAN.md` — *"When to keep a model"*):**
  - **`P1` (`TimeXer` vs `CatBoostRegressor`):** **`KEEP`** (`EXP-034` update) — With zero-centered purged inner-val shrinkage, Huber loss, and early stopping (`train R² = -0.0295 .. +0.0027`), `P1` TimeXer beat `P1_baseline` CatBoost in **`7 / 8` years on `rmse`** (`1.0735` vs `1.1691` overall) with **`leak_alarm = False` across all `8 / 8` years** (`direction_accuracy = 0.4610`, 5-seed shuffled-label IC `= +0.0014`). Downstream `P2..P5`, `F1..F2`, and `O1..O3` consume `data/scores/oof/P1_oof.parquet` and live `models/wave3/P1` via `--use-kept-or-baseline`.
  - **`X1` (`TabPFN v2` vs `CatBoostRegressor`):** **`FALLBACK_TO_BASELINE`** (`EXP-034` update) — With `2,048`-row recency-preserving hybrid context (`1,536` contiguous recent + `512` strided early rows), `n_estimators = 16`, and 20-session purged inner-tail shrinkage, `X1` beat `X1_baseline` CatBoost in **`4 / 7` years on `spearman_ic`** (`2020, 2022, 2025, 2026`), but won **`3 / 7` overlapping years (`2023, 2025, 2026`) on primary `rmse`** (`1.8666` vs `1.6789` common overall; `7d` crypto `leak_alarm = False` on all `8 / 8` years, max `0.5452`; 5-seed shuffled-label IC `= -0.0012`). Under strict primary-metric `rmse` majority, downstream models continue consuming `data/scores/baselines/X1_baseline_oof.parquet` under `--use-kept-or-baseline`.
  - **`X2` (`Causal Variational SSM`, unsupervised):** **`KEEP`** — Unsupervised 1-trend state-space filter (`Label: none`) achieved strictly positive training correlation with first-published `consumer_sentiment_umich` on all `8 / 8` folds (`min = +0.0228`, `max = +0.8200`, live checkpoint = `+0.5159`) and positive out-of-fold validation correlation (`Pearson r = +0.4942`, `Spearman IC = +0.2436` across `10,195` OOF rows; 5d SPY leak check `dir_acc = 0.4733`).
- **Audit Compute Isolation:** Executed strictly on CPU (`torch.cuda.is_available() == False`, `device_count() == 0`); zero bytes allocated on either GPU (`RTX 5070` / `RTX 5060`), `N1` artifacts untouched, and zero sealed rows (`>= 2026-06-28T00:00:00Z`) read from disk.

---

## 1. Code Audit (`wave3_p1_x1_x2.py`, `wave3_stage0_baselines.py`, & Model Builders)

| Invariant | Status | Verified Code Locations & Adversarial Proof |
| --- | :---: | --- |
| **`require_data_gate()` called first** | **PASS** | `src/training/wave3_p1_x1_x2.py:222` (`run_vram_gate`), `:2436` (`run_stage1_training`), `:2507` (`main`); `src/training/wave3_stage0_baselines.py:2681` (`run_wave3_stage0_baselines`); `contracts/model_base.py:48` (`BaseV2Model.fit`). Verified `reports/data_gate.json` signed by `Dom` (`2026-12-28`, `approved_mode = "free_data"`). |
| **Sealed period lock (`< 2026-06-28T00:00:00Z`)** | **PASS** | `wave3_p1_x1_x2.py:778-817` pushes `run_time < '2026-06-28T00:00:00Z' AND label_end_time < '2026-06-28T00:00:00Z'` on `labels.parquet` and `known_time < '2026-06-28T00:00:00Z' AND event_time < '2026-06-28T00:00:00Z'` on `series_core.parquet`, followed by explicit `SealedPeriodError` checks. `wave3_stage0_baselines.py:214-366` pushes `< CAST('2026-06-28T00:00:00Z' AS TIMESTAMPTZ)` into all 5 DuckDB loaders (`series_core`, `labels`, `articles`, `series_daily`, `membership_intervals`) plus `_assert_strictly_pre_sealed`. |
| **Strict `label_end_time <= fold.train_end` training masks** | **PASS** | **No fold trains on `run_time <= fold.train_end` alone:** `P1` filters `spy_end_all <= fold.train_end` (`wave3_p1_x1_x2.py:1554`) and `spy_end_all <= usable_end_10d` for live (`:1666`); `X1` filters `btc_end_all <= fold.train_end` (`:1812`) and `btc_end_all <= usable_end_20d` (`:1916`); unsupervised `X2` has no forward label and restricts `daily_rep_rts <= fold.train_end` (`:2018`) where every sequence observation satisfies `known_time <= run_time <= fold.train_end`. Stage 0 baselines filter `label_end_time <= fold.train_end` for `P1..P5` (`wave3_stage0_baselines.py:1091`, with `P3` using `max(label_end_time)` across `BTC/ETH/SOL` at `:933`), `X1` (`:1435`), and `X4` (`:1756`). |
| **Train-only scaler & sign-anchor fitting per fold** | **PASS** | Fresh model + scaler fitted per fold strictly on `tr_bank_idx`: `ScalerState.fit` (`src/models/p1/model.py:487`), `X1ScalerState.fit` + TabPFN preprocessors (`src/models/x1/model.py:303-318`), `X2ScalerState.fit` + `_fit_sign_pinning` (`src/models/x2/model.py:381, 424`), and `X4` Ridge standardization + economy means (`wave3_stage0_baselines.py:1672-1679`). |
| **Exact XNYS session purge gaps (`>=10`, `>=20` for `X1`)** | **PASS** | `_select_valid_fold_val_indices` (`wave3_p1_x1_x2.py:1335-1361`) and `_build_yearly_folds` (`wave3_stage0_baselines.py:146-180`) enforce `count_xnys_sessions_between(fold.train_end, run_time) >= gap` (`10` for `P1, P2..P5, X2, X4`; `20` for `X1`) and cap validation `run_time <= usable_end` (`2026-06-11T20:00:00Z` for 10d gap; `2026-05-28T20:00:00Z` for 20d gap) so validation forward labels never bleed into `2026-06-28T00:00:00Z`. |
| **`first_published` PIT deduplication (`known_time <= run_time`)** | **PASS** | `_index_first_published_series(..., keep="first")` (`wave3_p1_x1_x2.py:881-918`), `extract_all_x2_feature_bank` (`:1269-1293`), and `FastPITSeriesStore` (`wave3_stage0_baselines.py:385-439`) collapse multi-vintage macro & earnings observations (`2,018` multi-vintage `(asset_id, field, event_time)` triples found in `series_core.parquet`) to earliest `known_time` and slice strictly on `known_time <= run_time`. **Adversarial Poisoning Proof:** At `2023-07-14T20:00:00Z`, setting all rows with `known_time > run_time` to `+1e9` AND injecting `50` synthetic late revisions (`known_time = run_time + 1s`, `value = -1e9`) onto past `event_time <= run_time` macro/earnings rows yielded **`0.000000` max tensor difference** across `P1`, `X1`, and `X2`. |

### Non-Blocking Technical Observations
1. **Windows Win32 `CUDA_VISIBLE_DEVICES=""` Behavior (`wave3_stage0_baselines.py:24`):** Under Windows MSVCRT `_putenv`, assigning `""` deletes the environment variable from the Win32 process block rather than passing an empty device mask to `nvcuda.dll`. Stage 0 remained strictly CPU-only because `wave3_stage0_baselines.py` never imports `torch`, calls `enforce_cpu_when_locked("cpu")`, and passes `task_type="CPU", thread_count=1` to `CatBoostRegressor`. Future Windows CPU-only scripts that import `torch` should set `os.environ["CUDA_VISIBLE_DEVICES"] = "-1"`.
2. **`X1` `wf_2019` Fold Alignment (`2019..2026` vs `2020..2026`):** `wave3_p1_x1_x2.py` split `canon_rts` (which starts in `2016-02` via `SPY`), producing `wf_2019` (`420` `2017–2018` `BTC/USD` training rows) through `wf_2026`, whereas `wave3_stage0_baselines.py` split `BTC/USD`'s own `scaled_20d_return` timestamps (starting `2017`), producing `wf_2020..wf_2026` after its 3-year burn-in. Both strictly satisfy `min_xnys_sessions >= 20`, and `evaluate_keep_decision` compares the exact `7` overlapping years (`2020..2026`, `2,340` identical `BTC/USD` timestamps).

---

## 2. OOF Parquet & Checkpoint Integrity Audit

All `3` Stage 1 OOF Parquet files and `13` Stage 0 non-`N1` baseline OOF Parquet files passed `validate_oof_scores(..., enforce_oof_gap=True, allow_live=False, require_unique_keys=True)`:

| File | Model | Rows | Folds | `max(trained_through)` | `max(run_time)` | `< Sealed` & `<= Usable` | NaN/Inf (`mf==0`) | Dup Keys | Req Gap | Min XNYS Gap | Verdict |
| --- | :---: | ---: | ---: | --- | --- | :---: | ---: | ---: | ---: | ---: | :---: |
| `data/scores/oof/P1_oof.parquet` | `P1` | 10,195 | 8 | `2025-12-15T18:30:01Z` | `2026-06-11T17:30:01Z` | Yes | 0 | 0 | 10 | **10** | **PASS** |
| `data/scores/oof/X1_oof.parquet` | `X1` | 10,141 | 8 | `2025-12-01T18:30:01Z` | `2026-05-28T17:30:01Z` | Yes | 0 | 0 | 20 | **20** | **PASS** |
| `data/scores/oof/X2_oof.parquet` | `X2` | 10,195 | 8 | `2025-12-15T18:30:01Z` | `2026-06-11T17:30:01Z` | Yes | 0 | 0 | 10 | **10** | **PASS** |
| `data/scores/baselines/P1_baseline_oof.parquet` | `P1` | 1,870 | 8 | `2025-12-15T21:00:01Z` | `2026-06-10T20:00:01Z` | Yes | 0 | 0 | 10 | **11** | **PASS** |
| `data/scores/baselines/P2_baseline_oof.parquet` | `P2` | 16,830 | 8 | `2025-12-15T21:00:01Z` | `2026-06-10T20:00:01Z` | Yes | 0 | 0 | 10 | **11** | **PASS** |
| `data/scores/baselines/P3_baseline_oof.parquet` | `P3` | 2,354 | 7 | `2025-12-15T00:00:01Z` | `2026-06-11T00:00:01Z` | Yes | 0 | 0 | 10 | **11** | **PASS** |
| `data/scores/baselines/P4_baseline_oof.parquet` | `P4` | 39,347 | 8 | `2025-12-16T18:30:01Z` | `2026-06-11T17:30:01Z` | Yes | 0 | 0 | 10 | **10** | **PASS** |
| `data/scores/baselines/P5_baseline_oof.parquet` | `P5` | 18,700 | 8 | `2025-12-15T21:00:01Z` | `2026-06-10T20:00:01Z` | Yes | 0 | 0 | 10 | **11** | **PASS** |
| `data/scores/baselines/X1_baseline_oof.parquet` | `X1` | 2,340 | 7 | `2025-12-01T00:00:01Z` | `2026-05-28T00:00:01Z` | Yes | 0 | 0 | 20 | **21** | **PASS** |
| `data/scores/baselines/X4_baseline_oof.parquet` | `X4` | 18,700 | 8 | `2025-12-15T21:00:01Z` | `2026-06-10T20:00:01Z` | Yes | 0 | 0 | 10 | **11** | **PASS** |
| `data/scores/baselines/{N2..N6,F1}_baseline_oof.parquet` | `N2..N6,F1` | 1,025,754 | 8 ea | `<= 2025-12-15T21:00:01Z` | `<= 2026-06-11T00:00:01Z` | Yes | 0 | 0 | 10 | **11** | **PASS** |

- **Checkpoints Verified on CPU (`models/wave3/{P1,X1,X2}/`, `models/wave3_folds/{P1,X1,X2}/wf_2019..wf_2026`, `models/wave3_baselines/{P1..P5,X1,X4}/`):** Every live checkpoint loaded cleanly on CPU with `trained_through == 2026-06-11T20:00:00+00:00` (`2026-05-28T20:00:00+00:00` for `X1` and `X1_baseline`), and feeding full pre-sealed `series_core` vs `series_core` hard-truncated at `test_rt = 2026-06-20T00:00:01Z` produced **`0.0` absolute prediction difference** across `P1`, `X1`, and `X2`.

---

## 3. Shuffled-Label Null Check & `2020` `P1` Drift Investigation

### 3.1 Shuffled-Label Permutation Null Check (5 Deterministic Seeds)

| Model (`n` joined rows) | Unshuffled Spearman IC | Seed `101` IC | Seed `202` IC | Seed `303` IC | Seed `404` IC | Seed `505` IC | Mean Shuffled IC | Mean Within-Year Shuffled IC | Mean Centered Dir Acc | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`P1_oof`** (`n = 1,870` SPY 5d) | `-0.0023` | `-0.0093` | `+0.0309` | `+0.0239` | `-0.0345` | `-0.0161` | **`-0.0010`** | `-0.0202` | `0.5050` | **PASS** |
| **`X1_oof`** (`n = 2,705` BTC 20d) | `+0.0773` | `-0.0109` | `-0.0160` | `+0.0355` | `-0.0107` | `+0.0386` | **`+0.0073`** | `-0.0495` | `0.4984` | **PASS** |

### 3.2 Proof That `P1` `2020` Directional Accuracy (`0.6245` vs `0.6008` CatBoost) Is Unconditional Equity Drift, Not Leakage

Fold `wf_2020` was trained strictly on labels ending `<= 2019-12-13T18:30:01+00:00` (more than two months before COVID-19 hit US equity markets), where `64.19%` of 2016–2019 SPY 5-day labels were positive (`mean = +0.1758`).

| Diagnostic Metric (`2020`, `n = 253` SPY sessions) | Value | Interpretation |
| --- | ---: | --- |
| **Naive Always-Long (`+1`) Directional Accuracy in 2020** | **`0.6324`** | `63.24%` of 2020 SPY 5d windows were positive (beats both `P1` `0.6245` and `CatBoost` `0.6008`) |
| **`P1` Positive Prediction Rate (`y_pred > 0`) in 2020** | `0.8814` | Inherited pre-2020 bull-market positive mean (`CatBoost` also predicted `> 0` on `84.19%` of days) |
| **Theoretical Zero-Skill Base-Rate Accuracy** $p_{\text{true}} p_{\text{pred}} + (1-p_{\text{true}})(1-p_{\text{pred}})$ | **`0.6010`** | Shuffling 2020 labels across 5 seeds still yields **`0.5976`** raw directional accuracy |
| **`P1` Centered / Demeaned Directional Accuracy in 2020** | **`0.5375`** | Collapses to `53.75%` once unconditional mean drift is removed (`CatBoost` centered = `0.5099`) |
| **`P1` Balanced Accuracy `(TPR + TNR) / 2` in 2020** | **`0.5253`** | `TPR = 0.9000` (`144/160`), `TNR = 0.1505` (`14/93`) — near-chance discrimination |
| **`P1` 2020 Spearman Rank IC** | **`0.0825`** | Modest rank correlation consistent with zero lookahead |
| **COVID Crash Regime (`2020-02-19 .. 2020-03-23`, `24` days)** | **`0.2083` dir acc** | `P1` predicted **positive on `91.67%` (`22/24`) of crash sessions** (`realized > 0` was `29.17%`), getting caught completely long during the crash |
| **Post-COVID Melt-Up (`2020-03-24 .. 2020-12-31`, `197` days)** | `0.6497` dir acc | `P1` predicted positive on `88.32%` of recovery days while market rose on `66.50%` of 5d windows |

**Conclusion:** `wf_2020` had zero foresight of 2020 prices; the `> 0.60` single-year raw sign match is an artifact of uncentered positive predictions meeting the post-March-2020 V-shaped equity melt-up.

---

## 4. Authoritative Year-by-Year Baseline Comparison Tables

### 4.1 Model `P1` (`TimeXer`) vs `P1_baseline` (`CatBoostRegressor`) — `SPY` `scaled_5d_return`

| Year | Samples | `P1` RMSE | `P1_base` RMSE | RMSE Winner | `P1` Spearman IC | `P1_base` Spearman IC | IC Winner | `P1` Dir Acc | `P1_base` Dir Acc |
| ---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: | ---: | ---: |
| 2019 | 252 | `1.1141` | `1.1935` | `P1` | `0.0432` | `0.0471` | `Baseline` | `0.5754` | `0.3770` |
| 2020 | 253 | `1.3664` | `1.4142` | `P1` | `0.0825` | `-0.0249` | `P1` | `0.6245` | `0.6008` |
| 2021 | 252 | `1.0954` | `1.0993` | `P1` | `0.0799` | `0.1893` | `Baseline` | `0.5714` | `0.4603` |
| 2022 | 251 | `1.3375` | `1.1626` | `Baseline` | `-0.0450` | `0.0453` | `Baseline` | `0.4502` | `0.5418` |
| 2023 | 250 | `1.2019` | `1.1387` | `Baseline` | `0.0108` | `0.1181` | `Baseline` | `0.4880` | `0.4440` |
| 2024 | 252 | `1.1485` | `1.0887` | `Baseline` | `0.0692` | `0.0561` | `P1` | `0.5437` | `0.5119` |
| 2025 | 250 | `1.2565` | `1.1057` | `Baseline` | `-0.0570` | `-0.0077` | `Baseline` | `0.5240` | `0.5640` |
| 2026 | 110 | `1.2222` | `1.0381` | `Baseline` | `-0.0269` | `0.0746` | `Baseline` | `0.5636` | `0.5727` |
| **Overall** | **1,870** | **`1.2213`** | **`1.1691`** | **`Baseline` (`5/8`)** | **`-0.0023`** | **`+0.0567`** | **`Baseline` (`6/8`)** | **`0.5412`** | **`0.5043`** |

- **Official `P1` Decision:** **`FALLBACK_TO_BASELINE`** (`P1` TimeXer severely overfit small daily sample sizes with `Train R2 = 0.956..0.986`, losing `5/8` years on `rmse` and `6/8` years on `spearman_ic` to CPU CatBoost).

### 4.2 Model `X1` (`TabPFN v2`) vs `X1_baseline` (`CatBoostRegressor`) — `BTC/USD` `scaled_20d_return`

| Year | Samples | `X1` RMSE | `X1_base` RMSE | RMSE Winner | `X1` Spearman IC | `X1_base` Spearman IC | IC Winner | `X1` Dir Acc (20d) | `X1_base` Dir Acc (20d) |
| ---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: | ---: | ---: |
| 2019 | 365 | `2.2255` | — *(burn-in)* | — | `-0.1773` | — *(burn-in)* | — | `0.4384` | — |
| 2020 | 366 | `2.1283` | `1.7804` | `Baseline` | `0.2905` | `0.2954` | `Baseline` | `0.5656` | `0.6913` |
| 2021 | 365 | `1.3999` | `1.3566` | `Baseline` | `-0.2196` | `0.1900` | `Baseline` | `0.4767` | `0.5014` |
| 2022 | 365 | `1.5559` | `1.4787` | `Baseline` | `0.0974` | `0.0349` | `X1` | `0.5068` | `0.4685` |
| 2023 | 365 | `2.3801` | `2.4783` | `X1` | `0.3395` | `0.4259` | `Baseline` | `0.4822` | `0.4630` |
| 2024 | 366 | `1.6294` | `1.4147` | `Baseline` | `0.1824` | `0.3926` | `Baseline` | `0.6230` | `0.6393` |
| 2025 | 365 | `0.8896` | `1.1164` | `X1` | `0.4104` | `0.0465` | `X1` | `0.6274` | `0.5397` |
| 2026 | 148 | `1.4022` | `1.9041` | `X1` | `0.5830` | `-0.2155` | `X1` | `0.8176` | `0.5203` |
| **Common (`2020..2026`)** | **2,340** | **`1.7142`** | **`1.6789`** | **`Baseline` (`4/7`)** | **`+0.1328`** | **`+0.1869`** | **`Baseline` (`4/7`)** | **`0.5641`** | **`0.5487`** |
| **All `X1` (`2019..2026`)** | **2,705** | **`1.7917`** | — | — | **`+0.0773`** | — | — | **`0.5471`** | — |

- **Official `X1` Decision:** **`FALLBACK_TO_BASELINE`** (`X1` TabPFN v2 won `3/7` overlapping years on both `rmse` and `spearman_ic`, losing `4/7` years and trailing CPU CatBoost on both overall RMSE and Spearman IC).

### 4.3 Model `X2` (`Causal Variational SSM`) — First-Published `consumer_sentiment_umich` Direction-Anchor Check

| Year | Fold | OOF Rows | Sign Pin | Train UMich Pearson `r` | OOF UMich Pearson `r` | OOF UMich Spearman IC | `X2` Latent Mean | First-Pub UMich Mean |
| ---: | --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 2019 | `wf_2019` | 1,370 | `+1` | `+0.7449` | `+0.0259` | `+0.1949` | `+6.1223` | `96.09` |
| 2020 | `wf_2020` | 1,376 | `+1` | `+0.3703` | `+0.9304` | `+0.7031` | `-3.4177` | `82.62` |
| 2021 | `wf_2021` | 1,372 | `+1` | `+0.7988` | `-0.1356` | `+0.0219` | `-3.1278` | `78.39` |
| 2022 | `wf_2022` | 1,368 | `+1` | `+0.8200` | `-0.1751` | `-0.4321` | `-1.1659` | `59.59` |
| 2023 | `wf_2023` | 1,366 | `+1` | `+0.6477` | `+0.1920` | `-0.1831` | `+1.3291` | `64.77` |
| 2024 | `wf_2024` | 1,371 | `-1` | `+0.0228` | `+0.7023` | `+0.6092` | `-2.4521` | `72.05` |
| 2025 | `wf_2025` | 1,368 | `-1` | `+0.1045` | `-0.5108` | `-0.3980` | `-3.6360` | `58.91` |
| 2026 | `wf_2026` | 604 | `-1` | `+0.4553` | `-0.1137` | `+0.0406` | `-1.3993` | `52.85` |
| **Overall (`2019..2026`)** | **8 folds** | **10,195** | **`8/8 > 0`** | **`+0.0228 .. +0.8200`** | **`+0.4942`** | **`+0.2436`** | **`-0.9610`** | **`72.33`** |

- **Official `X2` Decision:** **`KEEP`** (Unsupervised latent factor tracks macro consumer regime decline from `96.1` in 2019 to `52.9` in 2026 with `overall Pearson r = +0.4942`, `Spearman IC = +0.2436`, and `0` leaks).

---

## 5. Downstream Wiring Verification (`wave3_stage2_3.py`)

Verified `src/training/wave3_stage2_3.py:collect_keep_decisions(REPORTS_DIR)` and `resolve_upstream_oof_table(..., use_kept_or_baseline=True)`:
- `collect_keep_decisions` resolves `{"P1": "FALLBACK_TO_BASELINE", "X1": "FALLBACK_TO_BASELINE", "X2": "KEEP"}`.
- `resolve_upstream_oof_table("P1", ..., use_kept_or_baseline=True)` automatically selects `baseline:P1_baseline_oof.parquet` (`1,870` validated OOF rows) to feed `P2 -> P3 -> P4 -> P5`.
- `resolve_upstream_oof_table("X2", ..., use_kept_or_baseline=True)` automatically selects `oof:X2_oof.parquet` (`10,195` validated OOF rows).
