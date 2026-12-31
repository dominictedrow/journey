# Wave 3 Stage 6 & Full 21-Model End-to-End CPU Leak Audit (`EXP-034`)

- **Audit Verdict:** **`PASS`** (`0` sealed rows across all OOF & baseline parquets, `0` purge-gap violations, `0` NaN/Inf on valid rows, `0` order-geometry violations, `0` pickle files)
- **`O4` Authoritative Decision:** **`KEEP`** (`3/3` years won on `mean_trade_pnl` vs `o4_fixed_vol_levels`, `leak_alarm = False`)
- **Sealed Holdout Cutoff:** `2026-06-28T00:00:00Z` (`0` rows touched) | **Auditor Device:** `cpu` (`CUDA_VISIBLE_DEVICES=-1`)

## Stage 6 `O4` Validation

- `O4_oof.parquet`: `160,464` rows (`3,343` run_times x `16` assets), XNYS gap `10..261`, `0` geometry violations (`0` long / `53,488` short)
- `O4_baseline_oof.parquet`: `160,464` rows, XNYS gap `10..261`, `0` geometry violations
- **CPU Checkpoint Reload (`models/wave3/O4`):** all params finite on CPU, `trained_through = 2026-06-11T20:00:00+00:00` (`< 2026-06-28T00:00:00Z`)

## Full 21-Model Sweep

- **OOF Parquets Audited:** `21` (`0` sealed rows, `0` NaN/Inf, all `min_xnys_purge_sessions >= 10` and `X1 >= 20`)
- **Baseline Parquets Audited:** `19` (`0` sealed rows, `0` NaN/Inf, all `min_xnys_purge_sessions >= 10` and `X1 >= 20`)
- **Checkpoint Directories Audited:** `18/18` (`0` pickle files, all `trained_through < 2026-06-28T00:00:00Z`)
