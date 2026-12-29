# Wave 3 Stage 2–6 Walk-Forward OOF Driver Preparation Report

## 1. Deliverables Created
- [src/training/wave3_stage2_3.py](file:///c:/Users/blazi/AI_projects/Vibe_models/quant_pipeline/portfolio_manager/v2/src/training/wave3_stage2_3.py) — Parallel GPU/CPU expanding walk-forward OOF training, baseline comparison, LLM memorization audit, and final pre-sealed live checkpoint driver for **Stages 2 & 3** (`N2`, `N3..N6`, `P2..P5`, `X3`, `X4`).
- [src/training/wave3_stage4_6.py](file:///c:/Users/blazi/AI_projects/Vibe_models/quant_pipeline/portfolio_manager/v2/src/training/wave3_stage4_6.py) — Staged expanding walk-forward OOF training, baseline comparison, sealed-period order-book guard, and full 21-model live pipeline verification driver for **Stages 4, 5, & 6** (`F1`, `F2`, `O1`, `O2`, `O3`, `O4`).

Both drivers enforce `require_data_gate()` as their first real-data line, push `WHERE <time_col> < TIMESTAMPTZ '2026-06-28T00:00:00Z'` into DuckDB on every real Parquet read (`allow_sealed=False` everywhere), enforce `10` XNYS trading-session purge gaps (`validate_oof_scores(..., enforce_oof_gap=True)`), and support `--use-kept-or-baseline` (enabled by default) so any upstream model receiving `FALLBACK_TO_BASELINE` automatically feeds its winning baseline OOF table downstream per `docs/PLAN.md`.

---

## 2. Exact GPU / CPU CLI Execution Plan (Post-Stage 1)

Run all commands from `c:\Users\blazi\AI_projects\Vibe_models\quant_pipeline\portfolio_manager\v2` using `C:\Users\blazi\miniconda3\envs\ai\python.exe`.

### Phase A — Stages 2 & 3 (Run Both Lanes in Parallel Immediately After Stage 1 Audit)
- **GPU 0 (`cuda:0` RTX 5070 12GB — News Lane: `N2 -> N3, N4, N5, N6` + Redacted LLM Memorization Audit):**
  ```powershell
  $env:CUDA_VISIBLE_DEVICES = '0'
  C:\Users\blazi\miniconda3\envs\ai\python.exe -m src.training.wave3_stage2_3 --lane news --device cuda:0 --use-kept-or-baseline
  ```
  *Outputs:* `data/scores/oof/{N2,N3,N4,N5,N6}_oof.parquet`, `data/scores/baselines/{N2..N6}_baseline_oof.parquet` (if not pre-materialized), `models/wave3/N2/`, `models/wave3/n3_n6/`, `reports/W3_stage2_news.{md,json}`.

- **GPU 1 (`cuda:1` RTX 5060 8GB + CPU — Trackers & Macro Lane: `P2 -> P3 -> P4 -> P5 -> X3 -> X4`):**
  ```powershell
  $env:CUDA_VISIBLE_DEVICES = '1'
  C:\Users\blazi\miniconda3\envs\ai\python.exe -m src.training.wave3_stage2_3 --lane trackers-macro --device cuda:0 --use-kept-or-baseline
  ```
  *(Note: when `$env:CUDA_VISIBLE_DEVICES = '1'` isolates physical card 1, PyTorch sees it as `cuda:0`; if both cards remain visible, pass `--device cuda:1`. `X4` always runs strictly on `cpu`.)*
  *Outputs:* `data/scores/oof/{P2,P3,P4,P5,X3,X4}_oof.parquet`, `data/scores/baselines/{P2..P5,X4}_baseline_oof.parquet`, `models/wave3/{P2,P3,P4,P5,X3,X4}/`, `reports/W3_stage2_3_trackers_macro.{md,json}`.

### Phase B — Stage 4 (`F1` then `F2`)
1. **`F1` LightGBM Asset Ranker (CPU):**
   ```powershell
   $env:CUDA_VISIBLE_DEVICES = ''
   C:\Users\blazi\miniconda3\envs\ai\python.exe -m src.training.wave3_stage4_6 --stage 4-f1 --use-kept-or-baseline
   ```
   *Outputs:* `data/scores/oof/F1_oof.parquet`, `data/scores/baselines/F1_baseline_oof.parquet`, `models/wave3/F1/`, `reports/W3_stage4_F1.{md,json}`.

2. **`F2` SAC Investment Sizing RL (`cuda:0` RTX 5070) — *can run in parallel with `5-o1` on `cuda:1` once `4-f1` finishes!***
   ```powershell
   $env:CUDA_VISIBLE_DEVICES = '0'
   C:\Users\blazi\miniconda3\envs\ai\python.exe -m src.training.wave3_stage4_6 --stage 4-f2 --device cuda:0 --use-kept-or-baseline
   ```
   *Outputs:* `data/scores/oof/F2_oof.parquet`, `data/scores/baselines/F2_baseline_oof.parquet`, `models/wave3/F2/`, `reports/W3_stage4_F2.{md,json}`.

### Phase C — Stage 5 (`O1`, then `O2` & `O3` in Parallel)
1. **`O1` Kronos-Small Chart History (`cuda:1` in parallel with `4-f2`, or `cuda:0`):**
   ```powershell
   $env:CUDA_VISIBLE_DEVICES = '1'
   C:\Users\blazi\miniconda3\envs\ai\python.exe -m src.training.wave3_stage4_6 --stage 5-o1 --device cuda:0 --use-kept-or-baseline
   ```
   *Outputs:* `data/scores/oof/O1_oof.parquet`, `data/scores/baselines/O1_baseline_oof.parquet`, `models/wave3/O1/`, `reports/W3_stage5_O1.{md,json}`.

2. **`O2` Order Book Survival (`cuda:1` RTX 5060) & `O3` CoFinDiff 100-Path Diffusion (`cuda:0` RTX 5070 + CPU GARCH) — *run in parallel once `5-o1` finishes!***
   ```powershell
   # Lane cuda:1 — O2
   $env:CUDA_VISIBLE_DEVICES = '1'
   C:\Users\blazi\miniconda3\envs\ai\python.exe -m src.training.wave3_stage4_6 --stage 5-o2 --device cuda:0 --use-kept-or-baseline

   # Lane cuda:0 — O3
   $env:CUDA_VISIBLE_DEVICES = '0'
   C:\Users\blazi\miniconda3\envs\ai\python.exe -m src.training.wave3_stage4_6 --stage 5-o3 --device cuda:0 --use-kept-or-baseline
   ```
   *Outputs:* `data/scores/oof/{O2,O3}_oof.parquet`, `data/scores/baselines/{O2,O3}_baseline_oof.parquet`, `models/wave3/{O2,O3}/`, `reports/W3_stage5_{O2,O3}.{md,json}`.

### Phase D — Stage 6 (`O4` + Full 21-Model Pipeline Load Check)
- **`O4` Combined Verdict Multi-Head MLP (`cuda:1` RTX 5060):**
  ```powershell
  $env:CUDA_VISIBLE_DEVICES = '1'
  C:\Users\blazi\miniconda3\envs\ai\python.exe -m src.training.wave3_stage4_6 --stage 6-o4 --device cuda:0 --use-kept-or-baseline
  ```
  *Outputs:* `data/scores/oof/O4_oof.parquet`, `data/scores/baselines/O4_baseline_oof.parquet`, `models/wave3/O4/`, `reports/W3_stage6_O4.{md,json}` (including `all_21_models_loaded_cleanly` verification via `load_pipeline_models_from_dir("models/wave3", device="cpu")`).

---

## 3. Checkpoint Naming Alignment (`src/live/run.py:load_pipeline_models_from_dir`)

Verified against [src/live/run.py](file:///c:/Users/blazi/AI_projects/Vibe_models/quant_pipeline/portfolio_manager/v2/src/live/run.py#L525-L558) and tested end-to-end via `PortfolioPipelineRunner.run` in `--smoke-fake`:
- Uppercase directories: `models/wave3/{N1,N2,P1,P2,P3,P4,P5,X1,X2,X3,X4,F1,F2,O1,O2,O3,O4}/`
- Lowercase shared LLM directory: `models/wave3/n3_n6/` (written via `save_shared_n3_n6` and loaded via `load_shared_n3_n6`).

---

## 4. Subtle Data, Memory, and Leak-Prevention Details Handled

1. **Bug Found in `src/models/n3_n6/model.py` (`_BaseNewsLoRAModel._fit_impl`, lines 328–339 & 361) — Reported & Bypassed Safely Without Editing `src/models/*`:**
   - `_BaseNewsLoRAModel._fit_impl` moves all `N` training samples (`[N, 2048]`) onto `torch_dev` at once and calls `self._forward_batch(batch)` unbatched over the entire dataset to compute `initial_loss` and `final_loss`. On `Llama-3.1-8B-Instruct` (`hf_4bit`) on a 12 GB RTX 5070, an unbatched `[N, 2048]` forward pass for `N >= 32` will immediately CUDA OOM.
   - **Driver Solution:** `wave3_stage2_3.py:_fit_n3_n6_minibatched` keeps packed token arrays in CPU RAM and streams mini-batches of `batch_size` (`4`) with `grad_accum_steps` (`4`) onto the GPU for both streamed loss evaluation and AdamW updates. Furthermore, `build_shared_n3_n6_models` is invoked **once** with `device_map={"": 0}` (preventing multi-GPU spill), and `_reset_n3_n6_adapter_and_head` resets only the small LoRA adapter parameters + `NewsTaskAdapterHead` weights between folds in `<1 ms` without reloading 8B weights from disk.

2. **Pre-Filtered Timestamp Edge Case in `contracts/folds.py` (`ExpandingWalkForwardSplitter.resolve_sealed_start`):**
   - `resolve_sealed_start(max_time)` computes `min(self.sealed_start, max_time - 183 days)`. When DuckDB pre-filters tables `< 2026-06-28T00:00:00Z` (`max_time ~ 2026-06-27`), calling `split_yearly(..., allow_sealed=False)` directly on the pre-filtered series would subtract another 183 days (`~2025-12-26`), discarding all of Jan–Jun 2026.
   - **Driver Solution:** `build_presealed_walkforward_folds` calls `splitter.check_sealed_access(..., max_dataset_time=2026-12-28T00:00:00Z, allow_sealed=False)` and caps `usable_end = subtract_xnys_sessions(2026-06-28T00:00:00Z, 10)` (`~2026-06-12`), preserving Jan–Jun 2026 validation runs while enforcing `label_end_time <= fold.train_end` on every supervised training fold and `count_xnys_sessions_between(fold.train_end, fold.val_start) >= 10`.

3. **Preventing Multi-Stage Burn-In Starvation Across 6 Sequential Stages:**
   - Naive 3-year burn-in repeated across 6 sequential stages (`6 * 3 = 18` years) would exhaust the 10.5-year (`2016..2026-06`) pre-sealed history by Stage 4.
   - **Driver Solution:** Models with learned upstream missing-score embeddings (`P2..P5`, `N3..N6`, `F1`, `F2`, `O1..O3`) include pre-upstream dates in their expanding training windows (with causal `missing_flag=1`) while restricting validation OOF emission to folds covering their upstream OOF window; `build_presealed_walkforward_folds` also adapts `min_train_years` when needed so `>= 3` validation calendar years remain through Stage 6 (`O4`).

4. **CRITICAL Sealed-Period Integrity for `O2` (`order_book.parquet` Lies 100% Inside Sealed Holdout):**
   - Real `data/clean/order_book.parquet` (`D2` stock quotes: `2026-10-01..2026-12-24`; `D4` crypto L2: `2026-11-22..2026-12-28`) has **zero** rows `< 2026-06-28T00:00:00Z`.
   - `load_presealed_order_book` pushes `WHERE time < TIMESTAMPTZ '2026-06-28T00:00:00Z'` into DuckDB so zero sealed rows are ever opened. When pre-sealed `order_book` is empty, `run_stage_5_o2` calibrates `O2Model` strictly on pre-sealed `ob_missing_flag=1` + pre-sealed upstream OOF scores + pre-sealed daily candle high-low spread volatility (`< 2026-06-28T00:00:00Z`), emits `O2_oof.parquet` honestly reflecting `missing_flag=1`, records `FALLBACK_TO_BASELINE` with a plain written disclosure in `reports/W3_stage5_O2.{md,json}`, and saves a valid pre-sealed `models/wave3/O2/` checkpoint (`trained_through <= usable_end`).

5. **Label & Speed Details Across `P5`, `X3`, `X4`, `F1`, `O1`, and `O4`:**
   - **`P5`:** Uses materialized `scaled_5d_excess_return` in real `labels.parquet` and automatically synthesizes `stock - SPY` `scaled_5d_return` when running on `tests/fake_data/`.
   - **`X3` & `X4`:** `_filter_series_for_macro` strips unused intraday (`30m`, `2h`) and non-close OHLCV rows before lag extraction (~185x smaller table on real data), and `X4` constructs causal `gdp_first_pub` target labels from `series_core.parquet` via `build_gdp_target_labels` (`label_end_time <= fold.train_end`).
   - **`F1`:** Splits `series_daily.parquet` into dense 150-day trailing OHLCV windows + sparse PIT earnings/sector rows via `O(log N)` `np.searchsorted` on `known_time`, scoring all tradable PIT S&P 500 (`membership_intervals.parquet`) + approved crypto candidates (`gate_alts=False` during OOF table emission).
   - **`O1`:** Aliases crypto `triple_barrier_14d` alongside equity `triple_barrier_10d` so both equities and crypto train on realized barrier outcomes, and calibrates `temperature` strictly on the inner chronological tail of each training fold (never on the validation fold).
   - **`O4`:** Enforces `raw_inputs={}` at inference (`WIRING_TABLE['O4'].raw_inputs == ()`), trains via `O4Model`'s built-in differentiable `compute_pnl_surrogate_loss` on pre-sealed realized `future_log_high/low/close` excursions (`<= fold.train_end`), and compares scale-invariant realized discrete triple-barrier trade PnL year-by-year against `FixedVolExitBaseline` (`2.8x` TP / `1.4x` SL).
