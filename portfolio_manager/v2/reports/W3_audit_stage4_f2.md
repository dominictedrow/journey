# Wave 3 Stage 4 Independent Leak Audit — `F2` (`SAC` Continuous Investment Sizing RL)

- **Audit Verdict:** **`PASS`** (0 lookahead, next-bar-open, episode-end `close_open_at_end`, fold-bleed, XNYS purge-gap, simulator-divergence, or sealed-period leaks detected)
- **Authoritative Model Decision:** **`FALLBACK_TO_BASELINE`** (`F2` beat `EqualSizeBaseline` / `f2_equal_size` on net `sharpe` after costs in only **`2 / 5`** OOF years — `2024`, `2026` — losing `2022`, `2023`, and `2025` with `leak_alarm = False`; downstream sizing routes to `EqualSizeBaseline` / `data/scores/baselines/F2_baseline_oof.parquet`, while `models/wave3/F2` is retained as a verified pre-sealed CPU-loadable checkpoint)
- **Auditor Execution Mode:** Strictly read-only & CPU-only (`$env:CUDA_VISIBLE_DEVICES = '-1'`, `torch.cuda.is_available() == False`); zero sealed rows (`>= 2026-06-28T00:00:00Z`) opened or scanned.
- **Sealed Holdout Cutoff:** `2026-06-28T00:00:00Z` | **Pre-Sealed Usable End:** `2026-06-11T20:00:00+00:00` (10 XNYS sessions prior)

---

## Official Keep / Fallback Summary

| Model | Role | Algorithm / Params | Baseline Comparator | Primary Metric | Years Won / Compared | Leak Alarm | Authoritative Decision | Selected OOF / Policy |
| --- | --- | --- | --- | --- | :---: | :---: | --- | --- |
| `F2` | Continuous Investment Sizing RL | Pure PyTorch `SAC` (`345,623` trainable params; `obs_dim=174`, `act_dim=10`) | `f2_equal_size` (`EqualSizeBaseline`) | Annualized Net `sharpe` (after spread, slippage, commission & borrow costs) | **`2/5`** (`2024, 2026`) | `False` | **`FALLBACK_TO_BASELINE`** | `data/scores/baselines/F2_baseline_oof.parquet` (`EqualSizeBaseline`) |

### Year-by-Year Net Sharpe & Net Return After Costs (`F2` vs `f2_equal_size`, `$100,000` Reset per Fold)

| Year | Val Steps | `F2` Trades | Baseline Trades | `F2` Net Sharpe | Baseline Net Sharpe | Sharpe Delta | `F2` Net Return | Baseline Net Return | Return Delta | Winner | Leak Alarm |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| 2022 | 251 | 856 | 909 | `-1.0038` | **`-0.4340`** | `-0.5698` | `-26.45%` | **`-13.08%`** | `-13.37%` | `baseline` | `False` |
| 2023 | 250 | 828 | 792 | `+0.4122` | **`+0.4636`** | `-0.0514` | `+2.98%` | **`+5.64%`** | `-2.66%` | `baseline` | `False` |
| 2024 | 252 | 665 | 703 | **`+0.1568`** | `-0.6278` | **`+0.7846`** | **`+1.24%`** | `-8.78%` | **`+10.01%`** | **`model`** | `False` |
| 2025 | 250 | 635 | 629 | `+0.1687` | **`+1.0569`** | `-0.8882` | `+1.39%` | **`+16.50%`** | `-15.10%` | `baseline` | `False` |
| 2026 | 110 | 331 | 346 | **`+2.5056`** | `-0.0599` | **`+2.5655`** | **`+14.39%`** | `-0.53%` | **`+14.92%`** | **`model`** | `False` |

---

## 1. Code, RL Environment & Fold Causality Audit (`src/training/wave3_stage4_6.py` & `src/models/f2/env.py`)

### 1.1 Hard Training Gate (`require_data_gate()`) & Pre-Indexed Extractor Parity
- **Verified (`PASS`):** `require_data_gate(gate_path=...)` is enforced before any real-data training at `main()` (`src/training/wave3_stage4_6.py:5170`), `run_stage_4_f2()` (`src/training/wave3_stage4_6.py:2925`), and `BaseV2Model.fit()` (`contracts/model_base.py:49`).
- **Pre-Indexed Causal Extractor Self-Test (`PASS`):** Re-executed `_build_f2_episodes_fast` on CPU against `extract_f2_inputs_at_time` + `encode_f2_observation` + `EqualSizeBaseline.predict` across 4 stratified timestamps (`2019-01-02T21:00:01+00:00`, `2022-01-03T21:00:01+00:00`, `2024-03-21T20:00:01+00:00`, `2026-06-10T20:00:01+00:00`), achieving **`max_abs_diff = 0.0`** on both environment observations (`use_daily_vols=True`) and scoring observations (`use_daily_vols=False`), plus exact `SlotMeta`, `PortfolioMeta`, and baseline DataFrame equality.

### 1.2 Strict `< 2026-06-28T00:00:00Z` DuckDB SQL Pushdowns & 16-Model Upstream Routing
- **Verified (`PASS`):**
  - `series_daily.parquet` (`load_presealed_series`, `src/training/wave3_stage2_3.py:185-221`): pushes `WHERE known_time < ? AND event_time < ? AND field IN ('open_1d', 'high_1d', 'low_1d', 'close_1d', 'volume_1d') AND asset_id IN (...)` into DuckDB and immediately verifies `assert_strictly_presealed(df, ("event_time", "known_time"))`.
  - **All 16 Upstream OOF Parquets (`N1..N6, P1..P5, X1..X4, F1`):** Loaded via `WHERE run_time < ? AND trained_through < ?` with `--use-kept-or-baseline` (`oof/{N1,N2,N3,X2,X3,F1}_oof.parquet` and `baselines/{N4,N5,N6,P1,P2,P3,P4,P5,X1,X4}_baseline_oof.parquet`). Independent Parquet footer inspection confirmed **`0` sealed rows** (`footer_total_rows == presealed_rows`) and `min_xnys_purge_sessions >= 10` (`21` on `X1`) across all 16 files.

### 1.3 RL Episode, Observation PIT & Next-Bar Open Causality
- **Observation `obs` Strictly Causal (`PASS`):** Across all `1,870` pre-sealed snapshots (`1,113` with `F1` OOF scores), `daily_vols` (20-day trailing realized vol) and `sp500_change` (`1d/5d/20d` trailing `SPY` returns) use `np.searchsorted(k_ns, rt_ns, side="right")` (`known_time <= rt`); upstream scores advance via a monotone pointer `up_rt_ns[ptr] <= rt_ns` (`score.run_time <= rt`); and `x1_threshold` computes the causal `60th` percentile strictly over `x1_rt_ns <= rt_ns`. Zero future prices or future returns enter state `obs`.
- **Next-Bar Open Execution & Strict Fold Caps (`PASS`):**
  - Across all `10,531` candidate `(run_time, asset_id)` next-open lookups (`10,505` equity, `26` inactive crypto), `100%` satisfy `aid_entry_ts > rt` (for all traded equities, `aid_entry_ts - rt` spans `21.0h .. 99.0h`, executing at the next XNYS session's 9:30 AM ET `open_1d`).
  - `_bind_snapshots_explicit_opens` strictly bounds `aid_entry_ts <= fold.train_end` in `tr_env`, `aid_entry_ts <= usable_end` (`2026-06-11T20:00:00+00:00`) in `fin_env`, and `aid_entry_ts < 2026-06-28T00:00:00Z` in `va_env`.
  - Both `tr_bars` and `_subset_preindexed_bars` cap bar timestamps at `timestamp <= fold.train_end` (`<= usable_end` in `fin_env`). Adversarial random-action rollouts on `tr_env` across all 5 folds (`7,855` closed trades) verified **`max(trade.exit_time) <= fold.train_end`** on every fold — episode-end `close_open_at_end` exits **never** peek past `fold.train_end`:

| Fold | `train_end` | `max(tr_bars.timestamp)` | Random-Policy `tr_env` Trades (`max exit_time`) | `val_start` .. `val_end` | XNYS Purge Gap | `F2` End NAV | Baseline End NAV |
| --- | --- | --- | --- | --- | ---: | ---: | ---: |
| `F2_y2022` | `2021-12-15T21:00:01Z` | `2021-12-15T21:00:00Z` | `0` (`None`; pre-`F1_oof`, see `OBS-F2-01`) | `2022-01-03T21:00:01Z` .. `2022-12-30T21:00:01Z` | **11** | `$73,552.36` | `$86,918.61` |
| `F2_y2023` | `2022-12-14T21:00:01Z` | `2022-12-14T21:00:00Z` | `862` (`2022-12-14T21:00:00Z`) | `2023-01-03T21:00:01Z` .. `2023-12-29T21:00:01Z` | **11** | `$102,979.46` | `$105,638.24` |
| `F2_y2024` | `2023-12-13T21:00:01Z` | `2023-12-13T21:00:00Z` | `1,661` (`2023-12-13T21:00:00Z`) | `2024-01-02T21:00:01Z` .. `2024-12-31T21:00:01Z` | **11** | `$101,235.30` | `$91,220.82` |
| `F2_y2025` | `2024-12-13T21:00:01Z` | `2024-12-13T21:00:00Z` | `2,338` (`2024-12-13T21:00:00Z`) | `2025-01-02T21:00:01Z` .. `2025-12-31T21:00:01Z` | **11** | `$101,392.93` | `$116,495.24` |
| `F2_y2026` | `2025-12-15T21:00:01Z` | `2025-12-15T21:00:00Z` | `2,994` (`2025-12-15T21:00:00Z`) | `2026-01-02T21:00:01Z` .. `2026-06-10T20:00:01Z` | **11** | `$114,392.56` | `$99,468.21` |

### 1.4 Identical `rules.yaml` Constraint & Simulator Parity Verification
- **Verified (`PASS`):** Both `F2` (`va_env_m`) and `EqualSizeBaseline` (`va_env_b`) execute inside identical `_FastCachedF2PortfolioEnv` instances enforcing `2.8x` daily vol TP / `1.4x` daily vol SL (`compute_starting_exit_levels`), Day-14 calendar exits with XNYS holiday/weekend rollback and prior leftover bracket cancellation (`CANCEL_LEFTOVER_EXITS`), `3%` single-short NAV cap (`max_single_short_nav_frac = 0.03`), `20%` single-long NAV cap, `$2,000` minimum equity for shorts, easy-to-borrow check, long-only crypto (`bearish_crypto_skip` + negative crypto actions clamped to `0.0`), `X1` top-40% altcoin unlock, `N2` `0.5` market-decider switch, conservative SL-first intrabar ordering, overnight gap fills, and `CostModel` spread + slippage + commission + overnight borrow drag. Replaying `env.submitted_orders` through `PortfolioSimulator.run(...)` produced **`$0.000000` absolute final equity difference** (`42/42` matched trades).

---

## 2. OOF & Baseline Parquet + XNYS Purge-Gap Audit

Both `F2_oof.parquet` and `F2_baseline_oof.parquet` passed `validate_oof_scores(..., enforce_oof_gap=True, allow_live=False)` and Parquet footer metadata verification (`footer_total_rows == presealed_rows` -> **`0` sealed rows**):

| File | Total Rows | Sealed Rows | `max(run_time)` | `max(trained_through)` | NaN / Inf | Signed `target_dollars` Bounds (`Crypto` / `CASH` Min) | Dup Keys (`4k` / `5k`) | Min / Max XNYS Gap | `missing_flag=0` / `1` |
| --- | ---: | ---: | --- | --- | :---: | --- | :---: | ---: | ---: |
| `oof/F2_oof.parquet` | `131,613` | **0** | `2026-06-10T20:00:01+00:00` | `2025-12-15T21:00:01+00:00` | `0 / 0` | `[-$3,547.51, +$144,075.87]` (`$0.00` / `+$1,254.56`) | `0 / 0` | **11 / 262** | `131,587 / 26` |
| `baselines/F2_baseline_oof.parquet` | `130,500` | **0** | `2026-06-10T20:00:01+00:00` | `2025-12-15T21:00:01+00:00` | `0 / 0` | `[-$3,997.74, +$10,000.00]` (`$0.00` / `—`) | `0 / 0` | **11 / 262** | `10,944 / 119,556` |

> **Signed `target_dollars` Contract Note:** Per `src/models/f2/env.py:818-827` and `src/baselines/benchmarks.py:617`, `target_dollars` is signed for equities (`> 0` long capped at `<= 20%` NAV, `< 0` short capped at `>= -3%` NAV) and strictly non-negative (`>= 0.0`) for all crypto assets (long-only) and all `1,113` `CASH` rows (`min = $1,254.56`, `max = $144,075.87`).

---

## 3. CPU Checkpoint Reload & Non-Leak Observations (`models/wave3/F2`)

- **CPU Checkpoint Reload (`PASS`):** `F2InvestmentAmountModel.load("models/wave3/F2", device="cpu")` reloaded cleanly with `weights_only=True` (`metadata.json` + `weights.pt`, zero pickle files), `trained_through = 2026-06-11T20:00:00+00:00 < 2026-06-28T00:00:00Z` (exact match to `usable_end`), `345,623` trainable parameters (`574,489` total saved tensor elements including `target_critic`, `alpha = 0.137672`), and **`100%` finite CPU tensors**. Live `predict(..., fold_id="live")` passed on CPU, clamped bearish `BTC/USD` to `$0.00`, blocked equity shorts when `cash = $1,000 < $2,000`, and raised `ContractViolationError` on retroactive `run_time < trained_through`.
- **Non-Leak Observations (`INFO`):**
  1. `OBS-F2-01`: `F2_y2022`'s training window (`2019-01-02..2021-12-15`) precedes `F1_oof.parquet`'s start (`2022-01-01T00:00:01Z`), so `F2_y2022` trains on `746` cold-start steps with `f1_missing=1` rather than leaking in-sample `F1` predictions; `F2_y2023..F2_y2026` and `fin_env` train on `240..1,113` `F1`-populated OOF steps.
  2. `OBS-F2-02`: `_simulate_f2_policy_on_env` rolls out `va_env_b` using a deterministic equal-weight slot vector `act = [0.25, ..., 0.25, -0.85]` through the identical `F2PortfolioEnv` simulator as `F2` (matching `W3_stage4_F2.json` bitwise), whereas `F2_baseline_oof.parquet` records `EqualSizeBaseline.compute_equal_sizes` across all `119` assets. Both are 100% causal and `F2` receives **`FALLBACK_TO_BASELINE`**.
  3. `OBS-F2-03`: Across all `1,870` pre-sealed snapshots, crypto entered top-10 `|F1|` slots `26` times with `active = 0` (`0` crypto trades executed), and `100%` of traded equities executed at next-session `open_1d` (`21.0h .. 99.0h` after `run_time`).
