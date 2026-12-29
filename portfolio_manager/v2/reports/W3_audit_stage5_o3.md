# Wave 3 Stage 5 Independent Leak Audit — `O3` (`CoFinDiff 100-Path Conditional Diffusion Trajectory Generator` vs `GARCHJumpBaseline`)

- **Audit Verdict:** **`PASS`** (`0` sealed-period, forward-trajectory boundary, scaler, GARCH baseline, cross-asset batch, XNYS purge-gap, or quantile-ordering leaks detected)
- **Authoritative Model Decision:** **`FALLBACK_TO_BASELINE`** (`O3` lost `0/5` pre-sealed validation years `2022–2026` on `crps_terminal` and `wasserstein_terminal` against `o3_garch11_jump_baseline` with `leak_alarm = False`; `resolve_upstream_oof_table("O3", ..., use_kept_or_baseline=True)` resolves **`baseline:O3_baseline_oof.parquet`** for Stage 6 `O4`)
- **Auditor Execution Mode:** Strictly read-only & CPU-only (`$env:CUDA_VISIBLE_DEVICES = '-1'`, `torch.cuda.is_available() == False`); zero sealed rows (`>= 2026-06-28T00:00:00Z`) opened or scanned.
- **Sealed Holdout Cutoff:** `2026-06-28T00:00:00Z` | **Pre-Sealed Usable End:** `2026-06-11T20:00:00+00:00` (`10` XNYS sessions prior)

---

## Official Keep / Fallback Summary

| Model | Role | Architecture / Params | Baseline Comparator | OOF Rows (`Pairs x 4`) | Primary Metric | Years Won / Compared | Leak Alarm | Authoritative Decision | Downstream O4 OOF Source / Live Checkpoint |
| --- | --- | --- | --- | ---: | --- | :---: | :---: | --- | --- |
| `O3` | 100-Path Forward Trajectory Generator (`130x30m` Equities + Overnight Jumps, `168x2h` Crypto) | CoFinDiff 1D FiLM-Conditioned Dilated WaveNet Denoiser (`1,793,103` params) | `o3_garch11_jump_baseline` (`GARCH(1,1)` Student-t + Empirical Overnight Jumps) | `62,328` (`15,582 x 4`) | `crps_terminal` (lower is better) | `0 / 5` | `False` | **`FALLBACK_TO_BASELINE`** | `data/scores/baselines/O3_baseline_oof.parquet` (`baseline:O3_baseline_oof.parquet`) / `models/wave3/O3` |

### Year-by-Year Pre-Sealed Comparison (`O3` Diffusion vs `o3_garch11_jump_baseline`)

| Year | Diffusion `crps_terminal` | GARCH `crps_terminal` | Delta (`Diff - GARCH`) | Diffusion `wasserstein_terminal` | GARCH `wasserstein_terminal` | Diffusion `p10..p90` Coverage | GARCH `p10..p90` Coverage (`0.80` nom.) | Winner | Leak Alarm |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `2022` | `1.606286` | **`0.063245`** | `+1.543041` | `4.732840` | `0.020397` | `0.6645` | `0.7638` | `baseline` | `False` |
| `2023` | `0.224093` | **`0.049237`** | `+0.174856` | `0.267469` | `0.014320` | `0.3917` | `0.8023` | `baseline` | `False` |
| `2024` | `0.367220` | **`0.052762`** | `+0.314458` | `0.517602` | `0.010790` | `0.2234` | `0.7545` | `baseline` | `False` |
| `2025` | `0.600562` | **`0.053234`** | `+0.547328` | `1.752807` | `0.019147` | `0.3414` | `0.8114` | `baseline` | `False` |
| `2026` | `0.085044` | **`0.056782`** | `+0.028263` | `0.023177` | `0.015254` | `0.3805` | `0.7552` | `baseline` | `False` |

---

## 1. Code, Pre-Sealed DuckDB Pushdown & Forward-Trajectory Boundary Audit

### 1.1 Hard Training Gate (`require_data_gate()`)
- **Verified (`PASS`):** `require_data_gate(gate_path=...)` is enforced prior to any real-data fit at `main()` (`src/training/wave3_stage4_6.py:5835`), `run_stage_5_o3()` (`src/training/wave3_stage4_6.py:4562`), `train_real()` (`src/models/o3/train.py:40`), and `BaseV2Model.fit()` (`contracts/model_base.py:49`).

### 1.2 Strict `< 2026-06-28T00:00:00Z` DuckDB SQL Pushdowns & Zero Sealed-Row Access
- **Verified (`PASS`):**
  - `series_core.parquet` (`load_presealed_series`, `src/training/wave3_stage2_3.py:185-221`): pushes `WHERE known_time < '2026-06-28T00:00:00Z' AND event_time < '2026-06-28T00:00:00Z' AND field IN ('open_1d', 'high_1d', 'low_1d', 'close_1d', 'volume_1d', 'close_30m', 'volume_30m', 'close_2h', 'volume_2h') AND asset_id IN (...)` directly into DuckDB, followed by `assert_strictly_presealed(...)`. Independent DuckDB verification confirmed `1,971,861` pre-sealed rows loaded (`max(known_time) = 2026-06-27T23:30:01+00:00`, `max(event_time) = 2026-06-27T23:30:00+00:00`, `0` duplicate intraday `(asset_id, field, event_time)` rows, uniform `known_time - event_time == 1.0s`, **`0` sealed rows opened**).
  - `order_book.parquet` (`load_presealed_order_book`, `src/training/wave3_stage4_6.py:318-346`): pushes `WHERE time < '2026-06-28T00:00:00Z'` into DuckDB, returning **`0` pre-sealed rows** without opening any sealed `D2`/`D4` row (`>= 2026-06-28T00:00:00Z`).
  - **14-Asset Core Intraday Universe:** `o3_assets` (`AAPL, AMD, AMZN, AVGO, BTC/USD, ETH/USD, GOOGL, META, MSFT, MU, NVDA, SOL/USD, SPY, TSLA`) equals the exact `14` static core assets from `configs/assets.yaml` (`SPY` + `10` `fat_caps` + `3` `crypto_core`) carrying `close_30m` / `close_2h` series in `series_core.parquet`.

### 1.3 Exact 10-Model `WIRING_TABLE["O3"]` Upstream Routing (`--use-kept-or-baseline`)
- **Verified (`PASS`):** `O3_UPSTREAM_MODELS == WIRING_TABLE["O3"].upstream_scores == ("F1", "O1", "N3", "N4", "P1", "P2", "P3", "P4", "P5", "X1")` (`10` upstream models -> `13` conditioning channels) and `WIRING_TABLE["O3"].raw_inputs == ("asset_candles", "recent_order_book")`. All `10` upstream tables were resolved strictly via `resolve_upstream_oof_table(..., use_kept_or_baseline=True)` with **`0` sealed rows** and **`min_xnys_purge_sessions >= 10`**:

| Upstream Model | Prior Audit Verdict | Resolved Source | Footer == Pre-Sealed Rows | Sealed Rows | `max(run_time)` | `max(trained_through)` | Min XNYS Purge Gap |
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

### 1.4 Forward-Trajectory Boundary, `O3ScalerState.fit` & `GARCHJumpBaseline` Causality Audit
- **Zero Forward Trajectory Bleed (`PASS`):** `build_o3_dataset_from_real_tables(..., max_label_end_time=fold.train_end)` (`src/models/o3/dataset.py:1132-1285`) enforces `(bar_times > rt) & (bar_times <= max_end)` and requires at least `130` equity (`30m`) or `168` crypto (`2h`) future steps strictly `<= max_end`. Across all `5` folds and the final checkpoint (`usable_end = 2026-06-11T20:00:00+00:00`), **`0` forward trajectory steps bled past `fold.train_end` or `usable_end`**, and all `15,582` validation realized evaluation paths (`_extract_realized_future_price_path`) ended at `<= 2026-06-25T20:00:00+00:00 < 2026-06-28T00:00:00Z`:

| Split / Checkpoint | `max_label_end_time` | Strided `tr_rts` (`Stride`) | Unpurged Pairs | Purged Boundary Pairs | Kept (`Pre-Cap -> Cap`) | `max(kept_rt)` | `max(kept_bar_event_time)` | Bleed Steps | XNYS Gap to `val_start` |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- | :---: | ---: |
| `O3_y2022` | `2021-12-15T21:00:01+00:00` | `373` (`2`) | `5,019` | `70` | `4,949 -> 2,048` | `2021-11-30T21:00:01+00:00` | `2021-12-14T21:00:00+00:00` | **0** | **11** |
| `O3_y2023` | `2022-12-14T21:00:01+00:00` | `333` (`3`) | `4,527` | `56` | `4,471 -> 2,048` | `2022-11-28T21:00:01+00:00` | `2022-12-12T21:00:00+00:00` | **0** | **11** |
| `O3_y2024` | `2023-12-13T21:00:01+00:00` | `312` (`4`) | `4,266` | `28` | `4,238 -> 2,048` | `2023-11-29T21:00:01+00:00` | `2023-12-13T21:00:00+00:00` | **0** | **11** |
| `O3_y2025` | `2024-12-13T21:00:01+00:00` | `300` (`5`) | `4,119` | `28` | `4,091 -> 2,048` | `2024-11-25T21:00:01+00:00` | `2024-12-11T17:30:00+00:00` | **0** | **11** |
| `O3_y2026` | `2025-12-15T21:00:01+00:00` | `350` (`5`) | `4,819` | `28` | `4,791 -> 2,048` | `2025-11-25T21:00:01+00:00` | `2025-12-11T17:30:00+00:00` | **0** | **11** |
| `Final Checkpoint` | `2026-06-11T20:00:00+00:00` | `312` (`6`) | `4,300` | `14` | `4,286 -> 2,048` | `2026-05-28T20:00:01+00:00` | `2026-06-11T20:00:00+00:00` | **0** | `10` to `SEALED_START` |

- **Fold-Isolated `O3ScalerState.fit` & Causal `GARCHJumpBaseline` (`PASS`):** Each walk-forward fold instantiates a fresh `O3DiffusionModel` (`wave3_stage4_6.py:4697`) and fits `O3ScalerState.fit` (`src/models/o3/model.py:424-433`) strictly on that fold's training trajectories and conditioning tensors. `GARCHJumpBaseline.sample_from_raw_inputs` (`src/models/o3/garch.py:293-339`) fits `GARCH(1,1)` Student-t parameters (`arch` `9.0.0`) and resamples equity session-boundary overnight jumps strictly on `causal_step_returns` and `causal_overnight_gaps` extracted from `known_time <= run_time` series.

### 1.5 Physical Future-Truncation & Batch-vs-Single DDIM Parity Audit
- **Physical Future-Row Truncation Parity (`PASS`):** Across `6` stratified `(run_time, asset_id)` pairs (`2022–2026`, `AAPL, BTC/USD, NVDA, ETH/USD, SPY, SOL/USD`, including injected future `order_book` snapshots at `run_time + 30s`), physically deleting all rows with `series.known_time > run_time`, `order_book.time > run_time`, and `scores.run_time > run_time` yielded **`max_abs_diff == 0.0`** across every `extract_o3_inputs_at_time` / `inputs_to_arrays` tensor AND **`max_abs_diff == 0.0`** on `GARCHJumpBaseline.sample_from_raw_inputs` trajectories.
- **CPU Batch-vs-Single DDIM Parity & Cross-Asset Batch Isolation (`PASS`):** Comparing `predict_paths_and_scores_batch` vs single-asset `predict_paths_and_scores` on CPU (`seed=42`, `n_paths=100`, `ddim_steps=20`, `run_time = 2025-03-13T20:00:01+00:00`):
  - **3-Asset Equity Batch (`AAPL, NVDA, SPY`):** **`max_score_abs_diff = 6.796e-6` (`< 1e-5`)**, **`max_step_log_ret_abs_diff = 4.093e-6` (`< 1e-5`)**, `max_path_rel_diff = 1.290e-5`, and corrupting assets `1..2` inside the batch produced **`cross_asset_batch_path_bleed == 0.0`** and **`cross_asset_batch_score_bleed == 0.0`** on asset `0`.
  - **3-Asset Crypto Batch (`BTC/USD, ETH/USD, SOL/USD`):** **`cross_asset_batch_path_bleed == 0.0`** and **`cross_asset_batch_score_bleed == 0.0`**, with `max_step_log_ret_abs_diff = 1.501e-5` and `max_path_rel_diff = 6.055e-5` (see `OBS-O3-01` regarding `exp(10.0)` simple-return std scaling on `SOL/USD`).

---

## 2. Parquet, Schema, Quantile Ordering & XNYS Purge-Gap Audit

Both `data/scores/oof/O3_oof.parquet` and `data/scores/baselines/O3_baseline_oof.parquet` (`1,113` OOF `run_times` x `14` assets x `4` outputs = `62,328` rows across `5` folds `O3_y2022..O3_y2026`) passed `validate_oof_scores(..., enforce_oof_gap=True, allow_live=False)`:

| File | Footer == Pre-Sealed Rows | Sealed Rows (`rt` / `tt`) | `max(run_time)` | `max(trained_through)` | NaN / Inf | Dup Keys (`4k` / `5k`) | Min / Max XNYS Gap | Quantile Violations (`p10<=p50<=p90`) | Neg `path_vol` Violations | `missing_flag=1` Rows |
| --- | ---: | :---: | --- | --- | :---: | :---: | :---: | :---: | :---: | ---: |
| `oof/O3_oof.parquet` | `62,328` | **`0 / 0`** | `2026-06-10T20:00:01+00:00` | `2025-12-15T21:00:01+00:00` | `0 / 0` | `0 / 0` | **11 / 262** | **0** (`min gap 0.0061`) | **0** (`min 0.0082`) | `0` (`0.0%`) |
| `baselines/O3_baseline_oof.parquet` | `62,328` | **`0 / 0`** | `2026-06-10T20:00:01+00:00` | `2025-12-15T21:00:01+00:00` | `0 / 0` | `0 / 0` | **11 / 262** | **0** (`min gap 0.0206`) | **0** (`min 0.0223`) | `0` (`0.0%`) |

### Walk-Forward Fold Breakdown (`O3_oof.parquet` & `O3_baseline_oof.parquet`)

| Fold | Rows (`Runs x 14 x 4`) | `trained_through` | `val_start` .. `val_end` | Min / Max XNYS Gap | Quantile / Vol Violations |
| --- | ---: | --- | --- | ---: | :---: |
| `O3_y2022` | `14,056` (`251`) | `2021-12-15T21:00:01+00:00` | `2022-01-03T21:00:01+00:00` .. `2022-12-30T21:00:01+00:00` | **11 / 261** | `0 / 0` |
| `O3_y2023` | `14,000` (`250`) | `2022-12-14T21:00:01+00:00` | `2023-01-03T21:00:01+00:00` .. `2023-12-29T21:00:01+00:00` | **11 / 260** | `0 / 0` |
| `O3_y2024` | `14,112` (`252`) | `2023-12-13T21:00:01+00:00` | `2024-01-02T21:00:01+00:00` .. `2024-12-31T21:00:01+00:00` | **11 / 262** | `0 / 0` |
| `O3_y2025` | `14,000` (`250`) | `2024-12-13T21:00:01+00:00` | `2025-01-02T21:00:01+00:00` .. `2025-12-31T21:00:01+00:00` | **11 / 260** | `0 / 0` |
| `O3_y2026` | `6,160` (`110`) | `2025-12-15T21:00:01+00:00` | `2026-01-02T21:00:01+00:00` .. `2026-06-10T20:00:01+00:00` | **11 / 120** | `0 / 0` |

---

## 3. CPU Checkpoint Reload, Live Sampling & Downstream Routing Check (`models/wave3/O3`)

- **Safe CPU Reload (`PASS`):** `O3DiffusionModel.load("models/wave3/O3")` loaded cleanly on `cpu` (`metadata.json`, `weights.pt` via `torch.load(..., map_location="cpu", weights_only=True)` with **`0` pickle files**), confirming **`1,793,103` trainable parameters**, `100%` finite parameters, buffers, and `O3ScalerState`, and `trained_through = 2026-06-11T20:00:00+00:00 < 2026-06-28T00:00:00Z`.
- **Live Trajectory Sampling & Schema Check (`PASS`):**
  - Equity `sample_paths` (`SPY`): shape **`[100, 130]`**, `100%` finite & strictly positive (`[615.24, 897.13]`).
  - Crypto `sample_paths` (`BTC/USD`): shape **`[100, 168]`**, `100%` finite & strictly positive (`[25,547.56, 309,560.81]`).
  - `predict(..., fold_id="live")` passed `validate_scores(..., allow_live=True)` and strictly rejected retroactive `run_time < trained_through` as well as OOF `< 10` XNYS session purge-gap violations.
- **Stage 6 `O4` Upstream Resolution (`PASS`):** `resolve_upstream_oof_table("O3", ..., use_kept_or_baseline=True)` resolves **`"baseline:O3_baseline_oof.parquet"`**.

---

## 4. Non-Leak Observations (`INFO`)

1. **`OBS-O3-01` (`exp(cum_log_ret)` Right-Tail Amplification & Honest `0/5` Loss to `GARCHJumpBaseline`):** `O3` exponentiates 130–168 cumulative step log-returns up to `clip(cumsum(step_rets), -10.0, 10.0)` (`exp(10) = 22,026.47x`), so multi-step DDIM right-tail trajectories inflate simple-return dispersion (`vol_ratio = 16.7..1071.5` in `2022–2025`, `path_p90` up to `5,104.19`) compared to `GARCHJumpBaseline` (`vol_ratio = 1.16..1.86`, `coverage_p10_p90 = 0.755..0.811`, `crps_terminal = 0.0492..0.0632`). `evaluate_keep_decision` cleanly selects `FALLBACK_TO_BASELINE`.
2. **`OBS-O3-02` (Static 14-Asset Intraday Core Universe & 20-Step OOF DDIM Setting):** Filtering `o1_cand_assets` to assets with `close_30m` / `close_2h` in `series_core.parquet` yields the exact `14` static core assets from `configs/assets.yaml` (`SPY` + `10` `fat_caps` + `3` `crypto_core`). During OOF scoring, `run_stage_5_o3` evaluates `ddim_steps = 20` (`o3_cfg["diffusion"].get("ddim_steps", 20)` vs `default_ddim_steps: 25` in `o3.yaml`).
3. **`OBS-O3-03` (`+1s` Intraday Bar `known_time` Offset at `usable_end`):** In `series_core.parquet`, intraday bars uniformly have `known_time == event_time + 1s`. Across all `5` folds (`fold.train_end` at `:01s`), `0` training target bars exceed `fold.train_end` on either `event_time` or `known_time`; on the final checkpoint (`usable_end = 2026-06-11T20:00:00+00:00` at `:00s`), `14` trajectories ending at `event_time == 2026-06-11T20:00:00+00:00` carry `known_time == 2026-06-11T20:00:01+00:00` (`+1s`), still `10` full XNYS sessions (`16+` calendar days) prior to `2026-06-28T00:00:00Z`.
