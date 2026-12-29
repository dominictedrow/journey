# Wave 3 Stage 5 Independent Leak Audit — `O1` (`Kronos-Small 24.7M` BSQ K-Line Chart History Classifier)

- **Audit Verdict:** **`PASS`** (`0` data, forward-label boundary, inner-tail temperature-calibration, scaler, XNYS purge-gap, or sealed-period leaks detected)
- **Authoritative Model Decision:** **`KEEP`** (`O1` beat `o1_causal_barrier_class_prior` on `brier_score` (`higher_is_better=False`) in **`3 / 5`** OOF years — **`2022`, `2024`, `2026`** — losing `2023` and `2025` with `leak_alarm = False`; downstream Stage 5 `O3` and Stage 6 `O4` are cleared to consume `data/scores/oof/O1_oof.parquet` and live `models/wave3/O1`)
- **Auditor Execution Mode:** Strictly read-only & CPU-only (`$env:CUDA_VISIBLE_DEVICES = '-1'`, `torch.cuda.is_available() == False`); zero sealed rows (`>= 2026-06-28T00:00:00Z`) opened or scanned.
- **Sealed Holdout Cutoff:** `2026-06-28T00:00:00Z` | **Pre-Sealed Usable End:** `2026-06-11T20:00:00+00:00` (`10` XNYS sessions prior)

---

## Official Keep / Fallback Summary

| Model | Role | Architecture / Params | Baseline Comparator | Primary Metric | Years Won / Compared | Leak Alarm | Authoritative Decision | Selected OOF / Checkpoint |
| --- | --- | --- | --- | --- | :---: | :---: | --- | --- |
| `O1` | Chart History 3-Class Barrier Classifier | Pure PyTorch `Kronos-small` BSQ K-Line Causal Transformer + 11-Model Score Fusion (`24,706,346` params, `max_seq_len=512`) | `o1_causal_barrier_class_prior` | `brier_score` (`higher_is_better=False`) | **`3/5`** (`2022, 2024, 2026`) | `False` | **`KEEP`** | `data/scores/oof/O1_oof.parquet` / `models/wave3/O1` |

### Year-by-Year Brier Score & Log-Loss (`O1` vs `o1_causal_barrier_class_prior`)

| Year | Labeled Pairs (`3x` Class Rows) | `O1` Brier Score | Baseline Brier Score | Brier Delta (`O1 - Base`) | `O1` Log-Loss | Baseline Log-Loss | Log-Loss Delta | Winner | Leak Alarm |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| 2022 | `8,121` (`24,363`) | **`0.182986`** | `0.189157` | **`-0.006171`** | **`0.551433`** | `0.561901` | **`-0.010468`** | **`model`** | `False` |
| 2023 | `7,937` (`23,811`) | `0.200177` | **`0.197952`** | `+0.002225` | `0.585447` | **`0.580948`** | `+0.004499` | `baseline` | `False` |
| 2024 | `7,793` (`23,379`) | **`0.196016`** | `0.196792` | **`-0.000776`** | **`0.574497`** | `0.577368` | **`-0.002870`** | **`model`** | `False` |
| 2025 | `7,403` (`22,209`) | `0.207287` | **`0.195388`** | `+0.011899` | `0.599708` | **`0.575149`** | `+0.024559` | `baseline` | `False` |
| 2026 | `3,190` (`9,570`) | **`0.182707`** | `0.183279` | **`-0.000573`** | **`0.542087`** | `0.544377` | **`-0.002290`** | **`model`** | `False` |

---

## 1. Code, Temperature Calibration & Fold Causality Audit (`src/training/wave3_stage4_6.py` Stage `5-o1`)

### 1.1 Hard Training Gate (`require_data_gate()`) & Physical-Truncation Feature Parity
- **Verified (`PASS`):** `require_data_gate(gate_path=...)` is enforced before any real-data training at `main()` (`src/training/wave3_stage4_6.py:5762`), `run_stage_5_o1()` (`src/training/wave3_stage4_6.py:3668`), and `BaseV2Model.fit()` (`contracts/model_base.py:49`).
- **Physical Future-Truncation Causal Parity (`PASS`):** Across `5` stratified `(run_time, asset_id)` pairs (`2019-01-02 AAPL`, `2020-10-26 ED`, `2022-08-18 JNJ`, `2024-06-24 WMT`, `2026-06-10 WMT`), physically truncating `series_df` to `known_time <= rt AND event_time <= rt` and `upstream_df` to `run_time <= rt` before calling reference `build_o1_batch_from_tables` yielded **`max_ohlcv_abs_diff = 0.0`**, **`max_score_abs_diff = 0.0`**, and `100%` target match against `_build_o1_batch_fast` (`ffill`-only, causal expanding relative volume `log_vol - cumsum(log_vol)/t`, RoPE causal attention `is_causal=True`).

### 1.2 Strict `< 2026-06-28T00:00:00Z` DuckDB SQL Pushdowns & 11-Model Upstream Routing
- **Verified (`PASS`):**
  - `series_daily.parquet` (`load_presealed_series`, `src/training/wave3_stage2_3.py:185-221`): pushes `WHERE known_time < ? AND event_time < ? AND field IN ('open_1d', 'high_1d', 'low_1d', 'close_1d', 'volume_1d') AND asset_id IN (...)` (`454,835` rows across `36` assets; `max_known_time = 2026-06-27T00:00:01+00:00`, `max_event_time = 2026-06-27T00:00:00+00:00`).
  - `labels.parquet` (`load_presealed_labels`, `src/training/wave3_stage2_3.py:224-256`): pushes `WHERE run_time < ? AND label_end_time < ? AND label_name IN ('triple_barrier_10d', 'triple_barrier_14d')` (`90,089` rows across `36` assets — `33` equities using `triple_barrier_10d` + `3` core crypto coins `BTC/USD, ETH/USD, SOL/USD` aliased from `triple_barrier_14d`; `max_run_time = 2026-06-26T00:00:01+00:00`, `max_label_end_time = 2026-06-27T00:00:00+00:00`).
  - **All 11 Upstream OOF Parquets (`F1, N3, N4, P1..P5, X1..X3`):** Loaded via `WHERE run_time < ? AND trained_through < ?` with `--use-kept-or-baseline` (`oof/{F1,N3,X2,X3}_oof.parquet` and `baselines/{N4,P1,P2,P3,P4,P5,X1}_baseline_oof.parquet`). Independent Parquet footer verification confirmed **`0` sealed rows** (`footer_total_rows == presealed_rows`) and `min_xnys_purge_sessions >= 10` (`10` on `F1, P4, X2`; `11` on `N3, N4, P1, P2, P3, P5, X3`; `21` on `X1`) across all 11 files.

### 1.3 Forward-Label Boundary Purging, Inner-Tail Temperature Calibration & Per-Fold Reset
- **Zero Forward-Label Bleed (`PASS`):** Every training fold enforces `(rt_arr >= fold.train_start) & (rt_arr <= fold.train_end) & (pair_end_times <= fold.train_end)` (`src/training/wave3_stage4_6.py:3876-3878`), purging `112 .. 179` boundary pairs per fold whose 10d/14d triple-barrier horizon would extend past `fold.train_end` (`84` pairs purged past `usable_end` for the final live checkpoint).
- **Leak-Free Inner-Tail Temperature Calibration (`PASS`):** `O1Model.calibrate_temperature` (`src/models/o1/model.py:495-540`) is fitted strictly on `cal_idx = tr_idx[-n_cal:]` (`15%` chronological inner tail of `tr_idx`), `100%` index-disjoint from `fit_idx = tr_idx[:-n_cal][-12288:]`, satisfying `max(cal_run_time) <= fold.train_end` AND `max(cal_label_end_time) <= fold.train_end`, and separated by **`11` XNYS sessions** (`>= 10`) from validation `va_rts` (`>= fold.val_start`).
- **Fresh Per-Fold Scaler, Weights & Baseline Priors (`PASS`):** Each fold initializes a fresh `O1Model` (`24,706,346` params, `seed=42`), fits `O1FeatureScaler` strictly on `fit_batch` valid candle bars (`src/models/o1/model.py:424-429`), and computes `o1_causal_barrier_class_prior` strictly from `fit_batch["targets"]`:

| Fold | `train_end` | Purged Boundary Pairs | `fit_idx` / `cal_idx` Pairs (Disjoint) | `max(cal_label_end_time)` | `val_start` .. `val_end` (`val_runs`) | XNYS Gap | Calibrated `T` |
| --- | --- | ---: | ---: | --- | --- | ---: | ---: |
| `O1_y2022` | `2021-12-15T21:00:01Z` | `157` | `12,288` / `3,557` (`True`) | `2021-12-15T21:00:00Z` | `2022-01-03T21:00:01Z` .. `2022-12-30T21:00:01Z` (`251`) | **11** | `0.8286` |
| `O1_y2023` | `2022-12-14T21:00:01Z` | `179` | `12,288` / `4,772` (`True`) | `2022-12-14T21:00:00Z` | `2023-01-03T21:00:01Z` .. `2023-12-29T21:00:01Z` (`250`) | **11** | `2.0355` |
| `O1_y2024` | `2023-12-13T21:00:01Z` | `112` | `12,288` / `5,974` (`True`) | `2023-12-13T21:00:00Z` | `2024-01-02T21:00:01Z` .. `2024-12-31T21:00:01Z` (`252`) | **11** | `1.6259` |
| `O1_y2025` | `2024-12-13T21:00:01Z` | `123` | `12,288` / `7,143` (`True`) | `2024-12-13T21:00:00Z` | `2025-01-02T21:00:01Z` .. `2025-12-31T21:00:01Z` (`250`) | **11** | `1.6259` |
| `O1_y2026` | `2025-12-15T21:00:01Z` | `144` | `12,288` / `8,252` (`True`) | `2025-12-15T21:00:00Z` | `2026-01-02T21:00:01Z` .. `2026-06-10T20:00:01Z` (`110`) | **11** | `1.0374` |

### 1.4 Candidate Universe Selection Audit (`_select_candidate_assets_from_f1`, `36` Assets)
- **Verified (`OBS-O1-01`, `INFO` — Zero Target-Label Leak):** `_select_candidate_assets_from_f1` combines `14` static config assets (`SPY`, `BTC/USD`, `ETH/USD`, `SOL/USD`, and top-10 `fat_caps` `NVDA..AMD`) with `22` equities appearing most frequently in the **unsigned** top-6 or bottom-6 of pre-sealed `F1_oof.parquet` (`< 2026-06-28T00:00:00Z`). It touches zero `labels.parquet` values, carries zero directional sign, retains historical delisted/acquired constituents (`ATVI, CTXS, CTLT, PARA, WBA`), and feeds an `asset_id`-agnostic network. Moreover, `O1` achieves stronger metrics on the `14` static core assets (`Brier = 0.193764`, directional `IC = +0.0488`) than on the `22` `F1`-frequency assets (`Brier = 0.195825`, directional `IC = +0.0264`).

---

## 2. OOF & Baseline Parquet + Simplex + XNYS Purge-Gap Audit

Both `O1_oof.parquet` and `O1_baseline_oof.parquet` passed `validate_oof_scores(..., enforce_oof_gap=True, allow_live=False)` and Parquet footer verification (`footer_total_rows == presealed_rows == 120,204` -> **`0` sealed rows**):

| File | Total Rows | Sealed Rows | `max(run_time)` | `max(trained_through)` | NaN / Inf | Value Range (`[0, 1]`) | Simplex Sum Error (`40,068` Pairs) | Dup Keys (`4k` / `5k`) | Min / Max XNYS Gap | `missing_flag=0` / `1` |
| --- | ---: | ---: | --- | --- | :---: | :---: | ---: | :---: | ---: | ---: |
| `oof/O1_oof.parquet` | `120,204` | **0** | `2026-06-10T20:00:01+00:00` | `2025-12-15T21:00:01+00:00` | `0 / 0` | `[0.007186, 0.983348]` | `2.22e-16` (`<= 1e-5`) | `0 / 0` | **11 / 262** | `120,000 / 204` |
| `baselines/O1_baseline_oof.parquet` | `120,204` | **0** | `2026-06-10T20:00:01+00:00` | `2025-12-15T21:00:01+00:00` | `0 / 0` | `[0.136230, 0.595540]` | `2.22e-16` (`<= 1e-5`) | `0 / 0` | **11 / 262** | `120,204 / 0` |

---

## 3. 5-Seed Shuffled-Label Null Check (`seeds = [42, 101, 202, 303, 404]`)

Evaluated across all `34,444` pre-sealed labeled `(run_time, asset_id)` pairs (`103,332` 3-class rows across `1,112` OOF timestamps with `>= 3` active assets; real directional `prob_bullish - prob_bearish` `mean_run_ic = +0.012212`, pooled directional `IC = +0.034244`, real 3-class `brier_score = 0.195093`):

| Permutation Mode | Seed `42` | Seed `101` | Seed `202` | Seed `303` | Seed `404` | 5-Seed Mean | Null Collapse Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Within-`run_time` Shuffled Directional `mean_run_ic`** | `+0.002344` | `-0.001088` | `-0.000980` | `-0.004167` | `-0.011614` | **`-0.003101`** | **PASS (`~0.000`)** |
| **Within-`run_time` Shuffled 3-Class Brier (`Skill`)** | `0.202372` (`-5.23%`) | `0.202293` (`-5.19%`) | `0.202455` (`-5.28%`) | `0.202440` (`-5.27%`) | `0.202543` (`-5.32%`) | **`0.202421` (`-5.26%`)** | **PASS (`< 0` skill)** |
| **Global Pair-Shuffled Directional `mean_run_ic`** | `-0.005858` | `+0.000322` | `+0.010199` | `+0.001983` | `-0.001159` | **`+0.001097`** | **PASS (`~0.000`)** |
| **Global Pair-Shuffled Pooled Directional `spearman_ic`** | `+0.004673` | `-0.005063` | `+0.000617` | `-0.000114` | `-0.006871` | **`-0.001352`** | **PASS (`~0.000`)** |
| **Global Pair-Shuffled 3-Class Brier (`Skill`)** | `0.204888` (`-6.54%`) | `0.205165` (`-6.69%`) | `0.204759` (`-6.48%`) | `0.205274` (`-6.74%`) | `0.205806` (`-7.02%`) | **`0.205178` (`-6.69%`)** | **PASS (`< 0` skill)** |

---

## 4. CPU Checkpoint Reload & Non-Leak Observations (`models/wave3/O1`)

- **CPU Checkpoint Reload (`PASS`):** `O1Model.load("models/wave3/O1")` loaded cleanly on CPU (`config.json`, `metadata.json`, `scaler.json`, `weights.pt` with `weights_only=True` and zero pickle files), confirming **`24,706,346` trainable parameters**, `100%` finite parameters, buffers, and `O1FeatureScaler` statistics on `cpu`, `trained_through = 2026-06-10T20:00:01+00:00 < 2026-06-28T00:00:00Z`, and calibrated `temperature = 1.118034 > 0`. Live `predict(..., fold_id="live", device="cpu")` emitted valid simplex probabilities and rejected retroactive OOF `run_time < trained_through`.
- **Non-Leak Observations (`INFO`):**
  1. `OBS-O1-01`: `_select_candidate_assets_from_f1` selects `22` of the `36` O1 assets by unsigned top-6/bottom-6 frequency across pre-sealed `F1_oof.parquet` (`< 2026-06-28T00:00:00Z`) alongside `14` static config core assets — accessing zero labels and introducing zero predictive leak.
  2. `OBS-O1-02`: Within each training fold (`<= fold.train_end`), `fit_idx` and `cal_idx` are `100%` index-disjoint; slicing by pair index splits one inner training date (`250..295` early `cal_idx` pairs overlap `fit_idx`'s 10d label horizon strictly inside `<= fold.train_end`, `11` XNYS sessions prior to validation `va_rts`).
  3. `OBS-O1-03`: `O1_oof.parquet` emits the full rectangular `1,113 x 36 x 3 = 120,204` OOF grid (`204` rows = `68` pairs with `missing_flag = 1`), while Brier evaluation joins the `34,444` labeled pairs (`103,332` class rows) identically across `O1` and `o1_causal_barrier_class_prior`.
