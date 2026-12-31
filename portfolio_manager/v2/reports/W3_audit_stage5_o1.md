# Wave 3 Stage 5 Independent Leak Audit (`EXP-034`) — `O1` (`Kronos-Small 24.7M`)

- **Audit Verdict:** **`PASS`** (`0` sealed rows, `min_xnys_purge_sessions >= 10`, simplex `<= 2.22e-16`, 5-seed shuffled-label null collapse)
- **Authoritative Model Decision:** **`FALLBACK_TO_BASELINE`** (`O1` won `1/5` years on `brier_score` vs `o1_causal_barrier_class_prior` across the full `6,077`-timestamp multi-session pre-sealed grid with `leak_alarm = False`; downstream `O3` and `O4` consume `data/scores/baselines/O1_baseline_oof.parquet`)
- **Sealed Holdout Cutoff:** `2026-06-28T00:00:00Z` (`0` rows touched) | **Auditor Device:** `cpu` (`CUDA_VISIBLE_DEVICES=-1`)

## OOF & Baseline Parquet Validation

- `O1_oof.parquet`: `656,316` rows (`6,077` run_times x `36` assets), `0` sealed rows, XNYS gap `10..261`, max simplex error `2.22e-16`
- `O1_baseline_oof.parquet`: `656,316` rows, `0` sealed rows, XNYS gap `10..261`, max simplex error `0.00e+00`
- **5-Seed Shuffled-Label Null Check (`42,239` labeled pairs):** real pooled directional IC `+0.005729` (`Brier = 0.194890`) -> shuffled 5-seed mean IC `+0.000603` (`Brier = 0.198775`) (`PASS`)
- **CPU Checkpoint Reload (`models/wave3/O1`):** `24,706,346` finite params on CPU, `trained_through = 2026-06-10T20:00:01+00:00` (`< 2026-06-28T00:00:00Z`), `T = 1.1180`
