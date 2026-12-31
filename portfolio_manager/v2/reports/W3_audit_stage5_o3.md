# Wave 3 Stage 5 Independent Leak Audit (`EXP-034`) — `O3` (`CoFinDiff` 100-Path Diffusion)

- **Audit Verdict:** **`PASS`** (`0` sealed rows, `min_xnys_purge_sessions >= 10`, `0` quantile-ordering or negative-vol violations, 5-seed shuffled-label null collapse)
- **Authoritative Model Decision:** **`KEEP`** (`O3` won `5/5` years on `crps_terminal` vs `o3_garch11_jump_baseline` with `leak_alarm = False`; downstream `O4` consumes `data/scores/oof/O3_oof.parquet`)
- **Sealed Holdout Cutoff:** `2026-06-28T00:00:00Z` (`0` rows touched) | **Auditor Device:** `cpu` (`CUDA_VISIBLE_DEVICES=-1`)

## OOF & Baseline Parquet Validation

- `O3_oof.parquet`: `388,928` rows (`6,077` run_times x `16` assets), `0` sealed rows, XNYS gap `10..261`, `path_vol` range `[0.010762730812877076, 2.112675170141716]`
- `O3_baseline_oof.parquet`: `388,928` rows, `0` sealed rows, XNYS gap `10..261`, `path_vol` range `[1.1102230246251565e-16, 7911.724213237783]`
- **5-Seed Shuffled-Label Null Check (`0` joined pairs):** real pooled IC `+0.000000` -> shuffled 5-seed mean IC `+0.000000` (`PASS`)
- **CPU Checkpoint Reload (`models/wave3/O3`):** `1,793,103` finite params on CPU, `trained_through = 2026-06-11T20:00:00+00:00` (`< 2026-06-28T00:00:00Z`)
