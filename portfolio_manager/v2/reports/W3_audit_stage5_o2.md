# Wave 3 Stage 5 Independent Leak Audit — `O2` (`Dual-Mode L1/L2 Order Book Fill-Probability Survival Model`)

- **Audit Verdict:** **`PASS`** (`0` sealed-period, data, L2-into-L1 mode-bleed, XNYS purge-gap, or survival-monotonicity leaks detected)
- **Authoritative Model Decision:** **`FALLBACK_TO_BASELINE`** (`data/clean/order_book.parquet` has **`0` pre-sealed rows** `< 2026-06-28T00:00:00Z` because Wave 1 `D2` stock quotes `2026-10-01..2026-12-24` and `D4` crypto L2 depth `2026-11-22..2026-12-28` lie `100%` inside the sealed holdout window `>= 2026-06-28T00:00:00Z`; `0` sealed rows were opened, `O2_oof.parquet` honestly emits `missing_flag = 1` on `100%` of rows, and Stage 6 `O4` automatically resolves `baseline:O2_baseline_oof.parquet`)
- **Auditor Execution Mode:** Strictly read-only & CPU-only (`$env:CUDA_VISIBLE_DEVICES = '-1'`, `torch.cuda.is_available() == False`); zero sealed rows (`>= 2026-06-28T00:00:00Z`) opened or scanned.
- **Sealed Holdout Cutoff:** `2026-06-28T00:00:00Z` | **Pre-Sealed Usable End:** `2026-06-11T20:00:00+00:00` (`10` XNYS sessions prior)

---

## Official Keep / Fallback Summary

| Model | Role | Architecture / Params | Baseline Comparator | Pre-Sealed OB / Label Rows | Years Won / Compared | Leak Alarm | Authoritative Decision | Downstream O4 OOF Source / Live Checkpoint |
| --- | --- | --- | --- | :---: | :---: | :---: | --- | --- |
| `O2` | Order Book Fill-Probability Survival Tracker | Dual-Mode `L2` (`41-d`) + `L1` (`10-d`) Encoder + `13`-Slot Score Fusion + Softplus-Decrement Monotone Hazard Head (`51,757` params) | `o2_top_of_book_touch_baseline` | `0 / 0` (`100%` `missing_flag=1`) | `0/0` (Honest Data Gap) | `False` | **`FALLBACK_TO_BASELINE`** | `data/scores/baselines/O2_baseline_oof.parquet` / `models/wave3/O2` |

---

## 1. Code & Sealed-Period Integrity Audit (`src/training/wave3_stage4_6.py` Stage `5-o2`)

### 1.1 Hard Training Gate (`require_data_gate()`)
- **Verified (`PASS`):** `require_data_gate(gate_path=...)` is enforced before any real-data training at `main()` (`src/training/wave3_stage4_6.py:5835`), `run_stage_5_o2()` (`src/training/wave3_stage4_6.py:4219`), `train_o2()` (`src/models/o2/train.py:97`), and `BaseV2Model.fit()` (`contracts/model_base.py:49`).

### 1.2 Strict `< 2026-06-28T00:00:00Z` DuckDB SQL Pushdowns & Zero Sealed-Row Access
- **Verified (`PASS`):**
  - `order_book.parquet` (`load_presealed_order_book`, `src/training/wave3_stage4_6.py:318-346`): pushes `SELECT asset_id, time, side, level, price, size, source FROM read_parquet(?) WHERE time < '2026-06-28T00:00:00Z'` into DuckDB. Independent DuckDB verification (`SELECT COUNT(*) FROM read_parquet('data/clean/order_book.parquet') WHERE time < '2026-06-28T00:00:00Z'`) confirmed **`0` pre-sealed rows** returned and **`0` sealed rows** (`>= 2026-06-28T00:00:00Z`) opened or inspected.
  - `labels.parquet` (`load_presealed_labels`, `src/training/wave3_stage2_3.py:224-256`): pushes `WHERE run_time < '2026-06-28T00:00:00Z' AND label_end_time < '2026-06-28T00:00:00Z'`, returning **`0` pre-sealed `order_fill_*` rows**.
  - `series_daily.parquet` (`load_presealed_series`, `src/training/wave3_stage2_3.py:185-221`): pushes `WHERE known_time < '2026-06-28T00:00:00Z' AND event_time < '2026-06-28T00:00:00Z' AND field IN ('high_1d', 'low_1d', 'close_1d') AND asset_id IN (...)` plus `assert_strictly_presealed(...)`.

### 1.3 Exact 10-Model `WIRING_TABLE["O2"]` Upstream Routing (`--use-kept-or-baseline`)
- **Verified (`PASS`):** `O2_UPSTREAM_MODELS == WIRING_TABLE["O2"].upstream_scores == ("F1", "O1", "N3", "N4", "P1", "P2", "P3", "P4", "P5", "X1")` (`10` upstream models, `13` score slots). All `10` tables were resolved strictly via `resolve_upstream_oof_table(..., use_kept_or_baseline=True)` reading prior `W3_*` verdicts, with **`0` sealed rows** and **`min_xnys_purge_sessions >= 10`** across every upstream Parquet:

| Upstream Model | Prior Audit Verdict | Resolved Source | Total Rows | Sealed Rows | `max(run_time)` | `max(trained_through)` | Min XNYS Purge Gap |
| --- | :---: | --- | ---: | ---: | --- | --- | ---: |
| `F1` | `KEEP` | `oof:F1_oof.parquet` | `3,136,803` | **0** | `2026-06-11T17:30:01+00:00` | `2025-12-15T18:30:01+00:00` | **10** |
| `O1` | `KEEP` | `oof:O1_oof.parquet` | `120,204` | **0** | `2026-06-10T20:00:01+00:00` | `2025-12-15T21:00:01+00:00` | **11** |
| `N3` | `KEEP` | `oof:N3_oof.parquet` | `1,870` | **0** | `2026-06-10T20:00:01+00:00` | `2025-12-15T21:00:01+00:00` | **11** |
| `N4` | `FALLBACK_TO_BASELINE` | `baseline:N4_baseline_oof.parquet` | `2,719` | **0** | `2026-06-11T00:00:01+00:00` | `2025-12-15T00:00:01+00:00` | **11** |
| `P1` | `FALLBACK_TO_BASELINE` | `baseline:P1_baseline_oof.parquet` | `1,870` | **0** | `2026-06-10T20:00:01+00:00` | `2025-12-15T21:00:01+00:00` | **11** |
| `P2` | `FALLBACK_TO_BASELINE` | `baseline:P2_baseline_oof.parquet` | `16,830` | **0** | `2026-06-10T20:00:01+00:00` | `2025-12-15T21:00:01+00:00` | **11** |
| `P3` | `FALLBACK_TO_BASELINE` | `baseline:P3_baseline_oof.parquet` | `2,354` | **0** | `2026-06-11T00:00:01+00:00` | `2025-12-15T00:00:01+00:00` | **11** |
| `P4` | `FALLBACK_TO_BASELINE` | `baseline:P4_baseline_oof.parquet` | `39,347` | **0** | `2026-06-11T17:30:01+00:00` | `2025-12-16T18:30:01+00:00` | **10** |
| `P5` | `FALLBACK_TO_BASELINE` | `baseline:P5_baseline_oof.parquet` | `18,700` | **0** | `2026-06-10T20:00:01+00:00` | `2025-12-15T21:00:01+00:00` | **11** |
| `X1` | `FALLBACK_TO_BASELINE` | `baseline:X1_baseline_oof.parquet` | `2,340` | **0** | `2026-05-28T00:00:01+00:00` | `2025-12-01T00:00:01+00:00` | **21** |

### 1.4 Order-Book PIT Truncation & Dual-Mode `L2 -> L1` Isolation Checks
- **PIT Future-Row Invariance (`PASS`):** `extract_o2_order_book_features_for_asset` (`src/models/o2/dataset.py:92-279`) filters `filter_pit(order_book, rt, time_col="time", reject_future=False)`. Appending future order-book snapshots (`time = run_time + 30s` with `1.5x` prices and `10x` sizes) produced **`max_abs_diff = 0.0`** on both `l2_features` and `l1_features`.
- **Zero `L2 -> L1` Bleed in `top_of_book` Mode (`PASS`):** Forcing `mode="top_of_book"` explicitly filters `sub.loc[sub["level"] == 0]` before mode detection and feature extraction (`src/models/o2/dataset.py:130-133`); scaling `level >= 1` depths by `999x` produced **`max_abs_diff = 0.0`** and `is_full_depth = 0.0`.

---

## 2. Parquet, Schema, Value-Range & XNYS Purge-Gap Audit

Both `O2_oof.parquet` and `O2_baseline_oof.parquet` (`1,113` OOF `run_times` x `36` assets x `2` outputs = `80,136` rows across `5` expanding walk-forward folds `O2_y2022..O2_y2026`) passed `validate_oof_scores(..., enforce_oof_gap=True, allow_live=False)`:

| File | Total Rows | Sealed Rows | `max(run_time)` | `max(trained_through)` | NaN / Inf | `fill_prob_best` Range (`[0, 1]`) | `optimal_limit_price` Range (`> 0`) | Dup Keys (`4k` / `5k`) | Min / Max XNYS Gap | `missing_flag=1` Rows (`Frac`) |
| --- | ---: | ---: | --- | --- | :---: | --- | --- | :---: | ---: | ---: |
| `oof/O2_oof.parquet` | `80,136` | **0** | `2026-06-10T20:00:01+00:00` | `2025-12-15T21:00:01+00:00` | `0 / 0` | `[0.134829, 0.993102]` | `[0.997500, 0.999800]` | `0 / 0` | **11 / 262** | `80,136` (**`100.0%`**) |
| `baselines/O2_baseline_oof.parquet` | `80,136` | **0** | `2026-06-10T20:00:01+00:00` | `2025-12-15T21:00:01+00:00` | `0 / 0` | `[0.500000, 0.500000]` | `[0.997500, 0.999800]` | `0 / 0` | **11 / 262** | `80,136` (**`100.0%`**) |

### Walk-Forward Fold Breakdown (`O2_oof.parquet` & `O2_baseline_oof.parquet`)

| Fold | Rows (`Runs x 36 x 2`) | `trained_through` | `val_start` .. `val_end` | Min / Max XNYS Gap | `missing_flag == 1` |
| --- | ---: | --- | --- | ---: | ---: |
| `O2_y2022` | `18,072` (`251`) | `2021-12-15T21:00:01+00:00` | `2022-01-03T21:00:01+00:00` .. `2022-12-30T21:00:01+00:00` | **11 / 261** | `100.0%` |
| `O2_y2023` | `18,000` (`250`) | `2022-12-14T21:00:01+00:00` | `2023-01-03T21:00:01+00:00` .. `2023-12-29T21:00:01+00:00` | **11 / 260** | `100.0%` |
| `O2_y2024` | `18,144` (`252`) | `2023-12-13T21:00:01+00:00` | `2024-01-02T21:00:01+00:00` .. `2024-12-31T21:00:01+00:00` | **11 / 262** | `100.0%` |
| `O2_y2025` | `18,000` (`250`) | `2024-12-13T21:00:01+00:00` | `2025-01-02T21:00:01+00:00` .. `2025-12-31T21:00:01+00:00` | **11 / 260** | `100.0%` |
| `O2_y2026` | `7,920` (`110`) | `2025-12-15T21:00:01+00:00` | `2026-01-02T21:00:01+00:00` .. `2026-06-10T20:00:01+00:00` | **11 / 120** | `100.0%` |

---

## 3. CPU Checkpoint Reload & Monotone Survival Curve Check (`models/wave3/O2`)

- **Safe CPU Reload (`PASS`):** `O2Model.load("models/wave3/O2")` loaded cleanly on `cpu` (`config.json`, `metadata.json`, `scaler.json`, `weights.pt` via `torch.load(..., map_location="cpu", weights_only=True)` with **`0` pickle files**), confirming **`51,757` trainable parameters**, `100%` finite parameters, buffers, and `O2FeatureScaler` arrays (`mean=0, std=1` identity under missing OB), and `trained_through = 2026-05-27T20:00:01+00:00 < 2026-06-28T00:00:00Z`.
- **3-Regime Live Inference & Survival Monotonicity (`PASS`):** Running `predict_curve` and `predict(..., fold_id="live", device="cpu")` on synthetic `L2` (`BTC/USD`, levels `0..4`, `buy`), `L1` (`AAPL`, level `0`, `sell`), and `missing-OB` (`MSFT`, `buy`) inputs, plus a `256`-sample heavy-tailed Cauchy / `NaN` / `Inf` adversarial stress batch, verified structural survival monotonicity (`logit(lambda_{m,k}) = base_logit_k - sum_{j=1..m} softplus(delta_{j,k})`):
  - **Passive-offset monotonicity (`diff(fill_probs, axis=1) <= 1e-7`):** `max_offset_diff = 0.0` (`3`-regime) and `0.0` (`256`-sample stress).
  - **Time-horizon monotonicity (`diff(fill_probs, axis=2) >= -1e-7`):** `min_time_diff = 0.0` (`3`-regime) and `0.0` (`256`-sample stress).
  - **3-Regime Outputs:** `is_full_depth = [1, 0, 0]`, `ob_missing_flag = [0, 0, 1]`, `missing_flag = [0, 0, 1]`, `fill_prob_best = [0.904458, 0.573911, 0.605526]`, `optimal_limit_price = [63987.99, 210.515297, 0.9985]`; OOF mode (`fold_id != "live"`) rejected `< 10` XNYS session purge gaps.

---

## 4. Non-Leak Observations (`INFO`)

1. **`OBS-O2-01` (`_build_presealed_o2_missing_ob_calibration_batch` & Unconditional `FALLBACK_TO_BASELINE`):** When `ob_df` has `0` pre-sealed rows (`< 2026-06-28T00:00:00Z`), `_build_presealed_o2_missing_ob_calibration_batch` (`src/training/wave3_stage4_6.py:4109-4198`) feeds an empty `order_book` (`ob_missing_flag = 1.0`) and synthesizes monotone fill targets from pre-sealed `series_daily.parquet` (`< 2026-06-28T00:00:00Z`) `close_1d` trailing 21-bar median volatility (`closes[-21:]` computed once per asset over the pre-sealed table rather than sliced per `run_time`). Because `has_presealed_ob` is `False`, `O2` emits `missing_flag = 1` across `100%` of `O2_oof.parquet`, runs zero baseline contest (`years_compared = 0`), and records `FALLBACK_TO_BASELINE` unconditionally — so Stage 6 `O4` loads `baseline:O2_baseline_oof.parquet`.
2. **`OBS-O2-02` (`O2_baseline_oof.parquet` `missing_flag=1` Semantics for Stage 6 `O4`):** `O2_baseline_oof.parquet` sets `fill_prob_best = 0.50` across all `40,068` pairs and retains `optimal_limit_price` (`0.9975..0.9998` around `fallback_mid_price = 1.0`) while marking `100%` of rows `missing_flag = 1`, which downstream `O4` explicitly flags (`o2_all_missing = 1`) and masks rather than treating `1.0` as an asset price.
3. **`OBS-O2-03` (`CUDA_VISIBLE_DEVICES=1` Logical `cuda:0` Device Label & 36-Asset Grid):** `W3_stage5_O2.json` records `"device": "cuda:0"` because `CUDA_VISIBLE_DEVICES=1` mapped Physical GPU 1 (`RTX 5060`) to logical `cuda:0`, and scores the exact `36`-asset x `1,113`-run grid inherited from kept Stage 5 `O1`.
