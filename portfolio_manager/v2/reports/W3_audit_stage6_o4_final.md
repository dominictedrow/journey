# Wave 3 Stage 6 `O4` & Full 21-Model End-to-End Pre-Sealed Final Leak Audit

- **Audit Verdict:** **`PASS`** (`0` sealed-period violations, `0` raw-input wiring leaks, `0` forward 10-day excursion target bleeds, `0` scaler leaks, `0` XNYS purge-gap violations, `0` NaN/Inf or duplicate-key violations, `0` bracket-geometry ordering violations, and `0` structural target leaks under 5-seed null-shuffle permutation tests)
- **Stage 6 `O4` Authoritative Decision:** **`KEEP`** (`O4` beat `o4_fixed_vol_levels` on `mean_trade_pnl` in **`3 / 3`** pre-sealed validation years `2024–2026`: `+32.09 bps`, `+49.92 bps`, `+68.07 bps`; overall `+45.84 bps` across `8,568` trades, `leak_alarm = False`)
- **Wave 3 Full 21-Model Tally (`EXECUTION_ORDER`):** **`21 / 21`** candidate OOF parquets valid, **`19 / 19`** baseline OOF parquets valid, **`18 / 18`** checkpoint directories (`21` models, `0` pickle files) strictly pre-sealed (`trained_through < 2026-06-28T00:00:00Z`), and `wave3_presealed_dryrun/scores.parquet` (`21` models, `4,131` rows at `run_time = 2026-06-25T20:00:01+00:00`) valid (**`8` `KEEP`** / **`13` `FALLBACK_TO_BASELINE`**)
- **Auditor Execution Mode:** Strictly read-only & CPU-only (`$env:CUDA_VISIBLE_DEVICES = '-1'`, `torch.cuda.is_available() == False`); **zero** raw/clean rows `>= 2026-06-28T00:00:00Z` opened, queried, or touched.
- **Sealed Holdout Cutoff:** `2026-06-28T00:00:00Z` | **Pre-Sealed Usable End:** `2026-06-11T20:00:00+00:00` (`10` XNYS sessions prior)

---

## 1. Stage 6 `O4` Zero-Raw-Input, PIT Excursion Target & Scaler Isolation Audit

### 1.1 Exact `WIRING_TABLE["O4"]` Zero-Raw-Input Enforcement
- **Contract Verification (`PASS`):**
  - `WIRING_TABLE["O4"].upstream_scores == ("O1", "O2", "O3")` (`9` upstream score channels -> `25`-feature scale-invariant MLP input vector).
  - `WIRING_TABLE["O4"].raw_inputs == ()` (**zero raw inputs**).
  - `WIRING_TABLE["O4"].output_names == ("entry_price", "take_profit_price", "stop_loss_price")`, `purge_gap_trading_days == 10`.
- **Signature & Runtime Guard Verification (`PASS`):**
  - `inspect.signature` inspection across `O4Model.predict`, `O4Model.predict_levels`, `score_o4`, `extract_o4_inputs_at_time`, `build_o4_dataset_from_real_tables`, and `FixedVolExitBaseline.predict` confirmed **none** accept `series`, `series_df`, `articles`, or `order_book`, and `run_stage_6_o4` (`src/training/wave3_stage4_6.py:5146-5335`) never passes `series_df` into `score_o4`, `O4Model.predict`, or `FixedVolExitBaseline.predict`.
  - Passing any non-empty `raw_inputs` (`{"series_df": ...}`, `{"asset_candles": ...}`, `{"recent_order_book": ...}`, `{"ref_price": ...}`) into `O4Model.predict`, `O4Model.predict_levels`, `O4Model.validate_inputs`, `parse_score_inputs_to_arrays`, `extract_o4_inputs_at_time`, or `FixedVolExitBaseline.predict` deterministically raises `ValueError("Wiring violation for O4: raw_inputs MUST be empty ...")` (see `OBS-O4-01`), while passing future upstream score rows (`run_time_up > run_time`), retroactive live `run_time < trained_through`, or `< 10` XNYS session OOF gaps deterministically raises `ContractViolationError`.
  - **Physical Future-Row Truncation Parity (`PASS`):** Across `6` stratified equity & crypto `(run_time, asset_id)` pairs (`2024–2026`, `AAPL, BTC/USD, NVDA, ETH/USD, SPY, SOL/USD`), physically deleting all upstream score rows with `run_time > rt` yielded **`max_abs_diff == 0.0`** on `extract_o4_inputs_at_time`, `score_o4`, and `FixedVolExitBaseline.predict`.

### 1.2 Pre-Sealed DuckDB Pushdown & Supervised 10-Day Excursion Target Boundary Audit
- **DuckDB Pre-Sealed Pushdown (`PASS`):** `run_stage_6_o4` loads `series_daily.parquet` strictly through `load_presealed_series` (`WHERE known_time < '2026-06-28T00:00:00Z' AND event_time < '2026-06-28T00:00:00Z' AND field IN ('high_1d', 'low_1d', 'close_1d') AND asset_id IN (...)`), returning `112,809` pre-sealed rows across the `14` core assets (`max(event_time) = 2026-06-27T00:00:00+00:00`, `max(known_time) = 2026-06-27T00:00:01+00:00`, uniform `known_time - event_time == 1.0s`, **`0` sealed rows opened**).
- **Upstream OOF Routing (`--use-kept-or-baseline`, `PASS`):** `O1 -> oof:O1_oof.parquet` (`KEEP`), `O2 -> baseline:O2_baseline_oof.parquet` (`FALLBACK_TO_BASELINE`), `O3 -> baseline:O3_baseline_oof.parquet` (`FALLBACK_TO_BASELINE`).
- **Walk-Forward Fold & Final Checkpoint Excursion Boundaries (`PASS`):** `_build_realized_daily_log_excursions(..., horizon_bars=10, max_event_time=...)` (`src/training/wave3_stage4_6.py:4976-5036`) requires `past = (ts_idx <= rt)` and at least `10` future daily bars satisfying `(ts_idx > rt) & (ts_idx <= max_event_time)`. Independent bar-by-bar inspection confirmed **`0` `p0` anchor lookaheads (`known_time > rt`)**, **`0` forward `event_time` bars exceeding `fold.train_end` or `usable_end`**, and **`>= 10` XNYS sessions** before every validation / sealed boundary:

| Split / Checkpoint | `max_event_time` (`trained_through`) | Candidate Pairs | Purged Boundary Pairs | Kept Pairs | `p0` `kt > rt` | `fut` `et > max_et` | `max(kept_rt)` | `max(kept_bar_event_time)` | `max(kept_bar_known_time)` | XNYS Gap to `val_start` / `SEALED_START` |
| --- | --- | ---: | ---: | ---: | :---: | :---: | --- | --- | --- | ---: |
| `O4_y2024` | `2023-12-13T21:00:01+00:00` | `6,860` | `134` | **`6,726`** | **0** | **0** | `2023-12-01T21:00:01+00:00` | `2023-12-13T21:00:00+00:00` | `2023-12-13T21:00:01+00:00` | **11** (`val_start = 2024-01-02`) |
| `O4_y2025` | `2024-12-13T21:00:01+00:00` | `10,388` | `134` | **`10,254`** | **0** | **0** | `2024-12-03T21:00:01+00:00` | `2024-12-13T21:00:00+00:00` | `2024-12-13T21:00:01+00:00` | **11** (`val_start = 2025-01-02`) |
| `O4_y2026` | `2025-12-15T21:00:01+00:00` | `13,888` | `128` | **`13,760`** | **0** | **0** | `2025-12-05T21:00:01+00:00` | `2025-12-15T21:00:00+00:00` | `2025-12-15T21:00:01+00:00` | **11** (`val_start = 2026-01-02`) |
| `Final Checkpoint` | `2026-06-11T20:00:00+00:00` | `15,582` | `120` | **`15,462`** | **0** | **0** | `2026-06-01T20:00:01+00:00` | `2026-06-11T20:00:00+00:00` | `2026-06-11T20:00:01+00:00` | **10** (`SEALED_START = 2026-06-28`) |
| `Val Eval (2024–2026)` | `2026-06-27T23:59:59+00:00` | `8,568` | `0` | **`8,568`** | **0** | **0** | `2026-06-10T20:00:01+00:00` | `2026-06-25T20:00:00+00:00` | `2026-06-25T20:00:01+00:00` | **1** (`< 2026-06-28T00:00:00Z`) |

### 1.3 Train-Only `O4ScalerState.fit` Isolation
- **Verified (`PASS`):** Each walk-forward fold instantiates a fresh `O4Model(config=o4_cfg)` (`src/training/wave3_stage4_6.py:5200`) and calls `O4ScalerState.fit(...)` inside `O4Model._fit_impl` (`src/models/o4/model.py:391-398`) strictly on `base_o4_ds["raw_values"][abs_idx]` (that fold's purged training pairs only). Re-fitting `O4ScalerState.fit` on the `15,462` final pre-sealed training pairs matched `models/wave3/O4/metadata.json["scaler_state"]` with **`max_abs_diff == 0.0`** on both `mean` and `std`.

---

## 2. `O4_oof.parquet` & `O4_baseline_oof.parquet` Schema, Bracket Geometry & 5-Seed Null-Shuffle Audit

### 2.1 Schema, XNYS Purge Gap & 100% Bracket Geometry Verification
Both `data/scores/oof/O4_oof.parquet` and `data/scores/baselines/O4_baseline_oof.parquet` (`612` OOF `run_times` x `14` assets x `3` outputs = `25,704` rows = `8,568` order brackets across `O4_y2024`, `O4_y2025`, `O4_y2026`) passed `validate_oof_scores(..., enforce_oof_gap=True, allow_live=False)`:

| File | Rows (`Triplets`) | Sealed Rows (`rt` / `tt`) | `max(run_time)` | `max(trained_through)` | NaN / Inf | Dup Keys (`4k` / `5k`) | Min / Max XNYS Gap | Strictly `> 0` Prices | Long / Short Brackets | Valid Geometry (`0<SL<E<TP` or `0<TP<E<SL`) | `O1` Direction Match |
| --- | ---: | :---: | --- | --- | :---: | :---: | :---: | :---: | ---: | :---: | :---: |
| `oof/O4_oof.parquet` | `25,704` (`8,568`) | **`0 / 0`** | `2026-06-10T20:00:01+00:00` | `2025-12-15T21:00:01+00:00` | `0 / 0` | `0 / 0` | **11 / 262** | **`100%`** (`[46.42, 215.27]`) | `1,947 / 6,621` | **`8,568 / 8,568` (`100.0%`)** | `8,568 / 8,568` |
| `baselines/O4_baseline_oof.parquet` | `25,704` (`8,568`) | **`0 / 0`** | `2026-06-10T20:00:01+00:00` | `2025-12-15T21:00:01+00:00` | `0 / 0` | `0 / 0` | **11 / 262** | **`100%`** (`[33.51, 153.07]`) | `3,388 / 5,180` | **`8,568 / 8,568` (`100.0%`)** | `8,568 / 8,568` |

### 2.2 Year-by-Year Realized Trade PnL Reproduction (`< 1e-12` Exact Match)

| Year | Trades | `O4` Mean PnL (`bps`) | `o4_fixed_vol_levels` Mean PnL (`bps`) | Real Delta (`O4 - Base`, `bps`) | Winner | Leak Alarm |
| ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `2024` | `3,528` | `-42.47 bps` (`-0.004247`) | `-74.57 bps` (`-0.007457`) | **`+32.09 bps`** (`+0.003209`) | `model` | `False` |
| `2025` | `3,500` | **`+4.76 bps`** (`+0.000476`) | `-45.16 bps` (`-0.004516`) | **`+49.92 bps`** (`+0.004992`) | `model` | `False` |
| `2026` (`< Jun 28`) | `1,540` | `-25.62 bps` (`-0.002562`) | `-93.69 bps` (`-0.009369`) | **`+68.07 bps`** (`+0.006807`) | `model` | `False` |
| **Overall** | **`8,568`** | **`-20.15 bps`** (`-0.002015`) | **`-65.99 bps`** (`-0.006599`) | **`+45.84 bps`** (`+0.004584`) | **`KEEP` (`3/3`)** | **`False`** |

### 2.3 5-Seed Shuffled-Realized-Excursion Null Check (`seeds 0..4`)
Pairing `(run_time, asset_id)` predictions with randomly permuted realized 10-day excursions across `seeds 0..4` confirmed **zero structural target leak**:
1. **Global Excursion Permutation (`seeds 0..4`):** Immediately eliminates **`> 52%` (`-23.99 bps`)** of `O4`'s `+45.84 bps` real spread (dropping to `+21.85 ± 4.83 bps`; `2024–2025` per-year deltas drop as low as `+5.54..+8.32 bps`). The remaining `+21.85 bps` unconditional intercept arises solely because `FixedVolExitBaseline` enters at market (`d_entry = 0 bps`, `95.53%` fill rate, paying `5.0 bps` transaction cost + conservative SL-first bar check on `8,185` trades), whereas `O4` learned on training folds to place a passive limit entry offset (`mean d_entry = 600.40 bps`, `49.19%` fill rate, earning `0.00 bps` on `4,353` unfilled orders).
2. **Passive-Offset-Matched Excursion Permutation (`seeds 0..4`):** Matching `O4`'s unconditional `600.40 bps` passive entry offset under 5-seed within-asset excursion permutation collapses the outperformance squarely to **`-0.81 ± 2.48 bps`** (`~0.0 bps`), with per-trade real-vs-shuffled delta correlation **`r = +0.0170`**.
3. **Conditional `O4`-Geometry Permutation (`seeds 0..4`):** Permuting `O4`'s predicted `(d_entry, d_tp, d_sl)` across `(run_time, asset_id)` trades while holding realized 10-day excursions fixed yields **`-3.66 ± 3.33 bps`** conditional alignment edge (`~0.0 bps`).

| Seed | Global Permuted Raw Delta (`bps`) | Offset-Matched Permuted Delta (`bps`) | Conditional `O4`-Geometry Permuted Edge (`bps`) | Per-Trade `corr(real_delta, shuffled_delta)` |
| :---: | ---: | ---: | ---: | ---: |
| `0` | `+24.54 bps` | **`-1.12 bps`** | **`-1.40 bps`** | `+0.0214` |
| `1` | `+20.04 bps` | **`-1.80 bps`** | **`-5.12 bps`** | `+0.0395` |
| `2` | `+25.56 bps` | **`-3.87 bps`** | **`+0.36 bps`** | `+0.0030` |
| `3` | `+25.96 bps` | **`-0.93 bps`** | **`-9.30 bps`** | `+0.0149` |
| `4` | `+13.17 bps` | **`+3.67 bps`** | **`-2.83 bps`** | `+0.0064` |
| **5-Seed Mean ± SD** | `+21.85 ± 4.83 bps` *(vs `+45.84` real)* | **`-0.81 ± 2.48 bps`** *(collapses to `0`)* | **`-3.66 ± 3.33 bps`** *(collapses to `0`)* | **`+0.0170`** *(zero correlation)* |

---

## 3. Full 21-Model End-to-End Wave 3 Pre-Sealed Audit (`EXECUTION_ORDER`)

### 3.1 All 21 Candidate OOF Parquets (`data/scores/oof/{model_id}_oof.parquet`)
Every file exists, is non-empty, has **`0` rows `>= 2026-06-28T00:00:00Z`** on both `run_time` and `trained_through`, **`0` NaN/Inf**, **`0` duplicate keys**, and passed `validate_oof_scores(..., enforce_oof_gap=True, allow_live=False)`:

| `#` | Model | Stage | Rows | Sealed (`rt`/`tt`) | `max(run_time)` | `max(trained_through)` | NaN / Inf | Req / Actual Min XNYS Gap | Authoritative Wave 3 Decision |
| ---: | :---: | :---: | ---: | :---: | --- | --- | :---: | :---: | --- |
| 1 | `N1` | 1 | `146,499` | `0 / 0` | `2026-06-10T20:54:23+00:00` | `2025-12-16T13:00:22+00:00` | `0 / 0` | `10 / 10` | **`KEEP`** |
| 2 | `N2` | 2 | `9,178` | `0 / 0` | `2026-06-11T00:00:01+00:00` | `2025-12-15T00:00:01+00:00` | `0 / 0` | `10 / 11` | **`KEEP`** |
| 3 | `N3` | 2 | `1,870` | `0 / 0` | `2026-06-10T20:00:01+00:00` | `2025-12-15T21:00:01+00:00` | `0 / 0` | `10 / 11` | **`KEEP`** |
| 4 | `N4` | 2 | `2,719` | `0 / 0` | `2026-06-11T00:00:01+00:00` | `2025-12-15T00:00:01+00:00` | `0 / 0` | `10 / 11` | `FALLBACK_TO_BASELINE` |
| 5 | `N5` | 2 | `20,570` | `0 / 0` | `2026-06-10T20:00:01+00:00` | `2025-12-15T21:00:01+00:00` | `0 / 0` | `10 / 11` | `FALLBACK_TO_BASELINE` |
| 6 | `N6` | 2 | `35,347` | `0 / 0` | `2026-06-11T00:00:01+00:00` | `2025-12-15T00:00:01+00:00` | `0 / 0` | `10 / 11` | `FALLBACK_TO_BASELINE` |
| 7 | `P1` | 1 | `10,195` | `0 / 0` | `2026-06-11T17:30:01+00:00` | `2025-12-15T18:30:01+00:00` | `0 / 0` | `10 / 10` | `FALLBACK_TO_BASELINE` |
| 8 | `P2` | 2 | `16,830` | `0 / 0` | `2026-06-10T20:00:01+00:00` | `2025-12-15T21:00:01+00:00` | `0 / 0` | `10 / 11` | `FALLBACK_TO_BASELINE` |
| 9 | `P3` | 2 | `2,354` | `0 / 0` | `2026-06-11T00:00:01+00:00` | `2025-12-15T00:00:01+00:00` | `0 / 0` | `10 / 11` | `FALLBACK_TO_BASELINE` |
| 10 | `P4` | 2 | `34,055` | `0 / 0` | `2026-06-11T17:30:01+00:00` | `2025-12-16T18:30:01+00:00` | `0 / 0` | `10 / 10` | `FALLBACK_TO_BASELINE` |
| 11 | `P5` | 2 | `18,700` | `0 / 0` | `2026-06-10T20:00:01+00:00` | `2025-12-15T21:00:01+00:00` | `0 / 0` | `10 / 11` | `FALLBACK_TO_BASELINE` |
| 12 | `X1` | 1 | `10,141` | `0 / 0` | `2026-05-28T17:30:01+00:00` | `2025-12-01T18:30:01+00:00` | `0 / 0` | **`20 / 20`** | `FALLBACK_TO_BASELINE` |
| 13 | `X2` | 1 | `10,195` | `0 / 0` | `2026-06-11T17:30:01+00:00` | `2025-12-15T18:30:01+00:00` | `0 / 0` | `10 / 10` | **`KEEP`** |
| 14 | `X3` | 3 | `7,480` | `0 / 0` | `2026-06-10T20:00:01+00:00` | `2025-12-15T21:00:01+00:00` | `0 / 0` | `10 / 11` | **`KEEP`** |
| 15 | `X4` | 3 | `17,600` | `0 / 0` | `2025-12-31T21:00:01+00:00` | `2024-12-13T21:00:01+00:00` | `0 / 0` | `10 / 11` | `FALLBACK_TO_BASELINE` |
| 16 | `F1` | 4 | `3,136,803` | `0 / 0` | `2026-06-11T17:30:01+00:00` | `2025-12-15T18:30:01+00:00` | `0 / 0` | `10 / 10` | **`KEEP`** |
| 17 | `F2` | 4 | `131,613` | `0 / 0` | `2026-06-10T20:00:01+00:00` | `2025-12-15T21:00:01+00:00` | `0 / 0` | `10 / 11` | `FALLBACK_TO_BASELINE` |
| 18 | `O1` | 5 | `120,204` | `0 / 0` | `2026-06-10T20:00:01+00:00` | `2025-12-15T21:00:01+00:00` | `0 / 0` | `10 / 11` | **`KEEP`** |
| 19 | `O2` | 5 | `80,136` | `0 / 0` | `2026-06-10T20:00:01+00:00` | `2025-12-15T21:00:01+00:00` | `0 / 0` | `10 / 11` | `FALLBACK_TO_BASELINE` |
| 20 | `O3` | 5 | `62,328` | `0 / 0` | `2026-06-10T20:00:01+00:00` | `2025-12-15T21:00:01+00:00` | `0 / 0` | `10 / 11` | `FALLBACK_TO_BASELINE` |
| 21 | `O4` | 6 | `25,704` | `0 / 0` | `2026-06-10T20:00:01+00:00` | `2025-12-15T21:00:01+00:00` | `0 / 0` | `10 / 11` | **`KEEP`** |

### 3.2 All 19 Baseline OOF Parquets (`data/scores/baselines/*_baseline_oof.parquet`)
All **`19`** baseline OOF files on disk (`N1..N6, P1..P5, X1, X4, F1, F2, O1..O4`; note `X2` and `X3` are unsupervised latent-factor models without separate baseline score parquets) exist, are non-empty, have **`0` sealed rows**, **`0` NaN/Inf**, **`0` duplicate keys**, and passed `validate_oof_scores(..., enforce_oof_gap=True, allow_live=False)`:

| Baseline File | Rows | Sealed (`rt`/`tt`) | `max(run_time)` | `max(trained_through)` | NaN / Inf | Req / Actual Min XNYS Gap | Validator |
| --- | ---: | :---: | --- | --- | :---: | :---: | :---: |
| `N1_baseline_oof.parquet` | `4,945` | `0 / 0` | `2026-06-10T20:54:23+00:00` | `2025-12-16T13:00:22+00:00` | `0 / 0` | `10 / 10` | `PASS` |
| `N2_baseline_oof.parquet` | `9,178` | `0 / 0` | `2026-06-11T00:00:01+00:00` | `2025-12-15T00:00:01+00:00` | `0 / 0` | `10 / 11` | `PASS` |
| `N3_baseline_oof.parquet` | `1,870` | `0 / 0` | `2026-06-10T20:00:01+00:00` | `2025-12-15T21:00:01+00:00` | `0 / 0` | `10 / 11` | `PASS` |
| `N4_baseline_oof.parquet` | `2,719` | `0 / 0` | `2026-06-11T00:00:01+00:00` | `2025-12-15T00:00:01+00:00` | `0 / 0` | `10 / 11` | `PASS` |
| `N5_baseline_oof.parquet` | `20,570` | `0 / 0` | `2026-06-10T20:00:01+00:00` | `2025-12-15T21:00:01+00:00` | `0 / 0` | `10 / 11` | `PASS` |
| `N6_baseline_oof.parquet` | `35,347` | `0 / 0` | `2026-06-11T00:00:01+00:00` | `2025-12-15T00:00:01+00:00` | `0 / 0` | `10 / 11` | `PASS` |
| `P1_baseline_oof.parquet` | `1,870` | `0 / 0` | `2026-06-10T20:00:01+00:00` | `2025-12-15T21:00:01+00:00` | `0 / 0` | `10 / 11` | `PASS` |
| `P2_baseline_oof.parquet` | `16,830` | `0 / 0` | `2026-06-10T20:00:01+00:00` | `2025-12-15T21:00:01+00:00` | `0 / 0` | `10 / 11` | `PASS` |
| `P3_baseline_oof.parquet` | `2,354` | `0 / 0` | `2026-06-11T00:00:01+00:00` | `2025-12-15T00:00:01+00:00` | `0 / 0` | `10 / 11` | `PASS` |
| `P4_baseline_oof.parquet` | `39,347` | `0 / 0` | `2026-06-11T17:30:01+00:00` | `2025-12-16T18:30:01+00:00` | `0 / 0` | `10 / 10` | `PASS` |
| `P5_baseline_oof.parquet` | `18,700` | `0 / 0` | `2026-06-10T20:00:01+00:00` | `2025-12-15T21:00:01+00:00` | `0 / 0` | `10 / 11` | `PASS` |
| `X1_baseline_oof.parquet` | `2,340` | `0 / 0` | `2026-05-28T00:00:01+00:00` | `2025-12-01T00:00:01+00:00` | `0 / 0` | **`20 / 21`** | `PASS` |
| `X4_baseline_oof.parquet` | `18,700` | `0 / 0` | `2026-06-10T20:00:01+00:00` | `2025-12-15T21:00:01+00:00` | `0 / 0` | `10 / 11` | `PASS` |
| `F1_baseline_oof.parquet` | `956,093` | `0 / 0` | `2026-06-11T00:00:01+00:00` | `2025-12-15T00:00:01+00:00` | `0 / 0` | `10 / 11` | `PASS` |
| `F2_baseline_oof.parquet` | `130,500` | `0 / 0` | `2026-06-10T20:00:01+00:00` | `2025-12-15T21:00:01+00:00` | `0 / 0` | `10 / 11` | `PASS` |
| `O1_baseline_oof.parquet` | `120,204` | `0 / 0` | `2026-06-10T20:00:01+00:00` | `2025-12-15T21:00:01+00:00` | `0 / 0` | `10 / 11` | `PASS` |
| `O2_baseline_oof.parquet` | `80,136` | `0 / 0` | `2026-06-10T20:00:01+00:00` | `2025-12-15T21:00:01+00:00` | `0 / 0` | `10 / 11` | `PASS` |
| `O3_baseline_oof.parquet` | `62,328` | `0 / 0` | `2026-06-10T20:00:01+00:00` | `2025-12-15T21:00:01+00:00` | `0 / 0` | `10 / 11` | `PASS` |
| `O4_baseline_oof.parquet` | `25,704` | `0 / 0` | `2026-06-10T20:00:01+00:00` | `2025-12-15T21:00:01+00:00` | `0 / 0` | `10 / 11` | `PASS` |

### 3.3 All 18 Checkpoint Directories (`models/wave3/`) & Pre-Sealed Live Dry-Run (`wave3_presealed_dryrun`)
- **All 18 Checkpoint Directories (`PASS`):** Every directory in `models/wave3/` (`N1, N2, n3_n6, P1..P5, X1..X4, F1, F2, O1..O4`) contains **`0` pickle files** (`.pkl`/`.pickle`/`.joblib`), records **`trained_through < 2026-06-28T00:00:00Z`** in `metadata.json`, and loaded cleanly on CPU with `100%` finite parameters:
  - `N1` (`149,112,833` params, `trained_through = 2026-06-11T20:00:00+00:00`)
  - `N2` (`149,399,043` params, `trained_through = 2026-06-11T20:00:00+00:00`)
  - `n3_n6` (`N3, N4, N5, N6`: `44,786,193..44,789,289` LoRA+head params each via `weights_only=True`, `trained_through = 2026-06-11T20:00:00+00:00`)
  - `P1` (`459,521` params, `2026-06-11T20:00:00+00:00`), `P2` (`283,763` params, `2026-06-04T20:00:01+00:00`), `P3` (`221,067` params, `2026-06-04T00:00:01+00:00`), `P4` (`268,671` params, `2026-06-04T17:30:01+00:00`), `P5` (`348,196` params, `2026-06-04T20:00:01+00:00`)
  - `X1` (`TabPFN v2`, `2026-05-28T20:00:00+00:00`, `20`-session purge gap), `X2` (`14,272` params, `2026-06-11T20:00:00+00:00`), `X3` (`43,609` params, `2026-06-11T20:00:00+00:00`), `X4` (`867` params, `2026-06-11T20:00:00+00:00`)
  - `F1` (`LightGBM 300 trees / 18,292 nodes`, `2026-06-11T20:00:00+00:00`), `F2` (`SAC 345,623 params`, `2026-06-11T20:00:00+00:00`)
  - `O1` (`24,706,346` params, `2026-06-10T20:00:01+00:00`), `O2` (`51,757` params, `2026-05-27T20:00:01+00:00`), `O3` (`1,793,103` params, `2026-06-11T20:00:00+00:00`), `O4` (`62,092` params, `2026-06-11T20:00:00+00:00`)
- **Pre-Sealed Live Dry-Run (`reports/live_runs/wave3_presealed_dryrun/{scores.parquet,run_summary.json}`, `PASS`):**
  - `scores.parquet` (`4,131` rows, `fold_id = "live"`) contains **all `21` models in `EXECUTION_ORDER`**, with `run_time = 2026-06-25T20:00:01+00:00 < 2026-06-28T00:00:00Z`, `max(trained_through) = 2026-06-11T20:00:00+00:00 < run_time`, `0` sealed rows, `0` NaN/Inf, `0` duplicate keys, **`24 / 24` (`100.0%`) strictly ordered `O4` order brackets**, exact `wiring_verified["O4"] == {"scores": ["O1", "O2", "O3"], "raw": []}`, and passes `validate_scores(..., enforce_oof_gap=True, allow_live=True)`.

---

## 4. Non-Leak Observations (`INFO`)

1. **`OBS-O4-01` (Wiring Violation Exception Class Hierarchy):** Non-empty `raw_inputs` passed to any `O4` or `FixedVolExitBaseline` entry point raises `ValueError` per frozen Wave 0 `contracts/wiring.py:validate_wiring_inputs` (`tests/test_contracts.py:39`, `tests/models/test_o4.py:121-131`), whereas temporal/OOF PIT violations (`_check_no_future_score_rows`, retroactive live `run_time < trained_through`, `< 10` XNYS session OOF gaps) raise `ContractViolationError` (a subclass of `ValueError`).
2. **`OBS-O4-02` (`missing_flag=1` Propagation from Pre-Sealed `O2` Data Gap):** Because `data/clean/order_book.parquet` (`D2`/`D4`) lies 100% inside the sealed period (`>= 2026-06-28T00:00:00Z`), pre-sealed `O2` emits `missing_flag=1` on `optimal_limit_price`; `O4` anchors at `fallback_ref_price = 100.0` (which cancels out in scale-invariant log-excursion PnL) and sets `missing_flag=1` while preserving `100%` valid bracket geometry.
3. **`OBS-O4-03` (Economic Decomposition of `O4` vs `o4_fixed_vol_levels` Under 5-Seed Permutation):** `O4`'s `+45.84 bps` real outperformance combines learned passive-limit abstention (`mean d_entry = 600.40 bps`, `49.19%` fill rate vs baseline `d_entry = 0 bps`, `95.53%` fill rate) with `O1+O3`-conditioned barrier sizing; controlling for that unconditional passive entry offset under 5-seed excursion permutation collapses the spread to `-0.81 ± 2.48 bps` (`r = +0.0170`).
4. **`OBS-W3-04` (`19` Baseline OOF Files & `n3_n6` 4-Bit NF4 Backbone CPU Guard):** `data/scores/baselines/` holds `19` validated `*_baseline_oof.parquet` files (all 21 models except latent-factor `X2` and `X3`). Under `CUDA_VISIBLE_DEVICES='-1'`, `models/wave3/n3_n6` (`mode="hf_4bit"`, `Qwen/Qwen3-8B` NF4) has its 4 saved `adapters/{N3,N4,N5,N6}.pt` verified directly on CPU via `weights_only=True`, complementing the end-of-Stage-6 full 21-model `load_pipeline_models_from_dir` pass (`all_21_models_loaded_cleanly: true`).
5. **`OBS-O4-05` (`+1s` Daily Bar `known_time` Offset at `usable_end`):** Daily bars in `series_daily.parquet` have `known_time == event_time + 1.0s`; `11` final-checkpoint equity trajectories ending at `event_time = 2026-06-11T20:00:00+00:00` have `known_time = 2026-06-11T20:00:01+00:00`, still `10` full XNYS sessions (`16+` calendar days) strictly before `2026-06-28T00:00:00Z`.
