# Session 45 Handoff — `portfolio_manager/v2.1` (`1B+2B+3A`) Remediation & `T6` Fresh Forward Paper Deployment (`D-110` / `EXP-036`)

- **Date:** 2027-01-01
- **Branch:** `vibe/quant_trader`
- **Decisions:** `D-110`
- **Experiments:** `EXP-036`

## What We Did
1. **Diagnosed `T5` Root Causes in Code & OOF Parquets:**
   - `F1` LightGBM `lambdarank` raw scores sat at median `-0.5696` (shift-invariant), starving `select_picks(..., min_long_score=0.0)` and `EqualSizeBaseline` (`21/52` zero-pick runs in `T5`).
   - `O4_oof.parquet` had `0` long rows and `53,488` short rows because `O1` fallback priors were bearish (`0.556` vs `0.316`) and `run_stage_6_o4` passed `direction_map=None`, making long-only `T5` 100% OOD for `O4`.
   - `f2_equal_size` (`top_k_long=5`, `20%` single-name cap, `0%` cash buffer) concentrated single-name stop-outs.
2. **Implemented `v2.1` (`1B + 2B + 3A`, zero `contracts-v1` edits):**
   - **3A (`F1`):** Added `calibrate_rank_scores()` (`per_asset_class_zscore`, robust median/MAD, `±5.0` clip) in `src/models/f1/model.py` + `configs/models/f1.yaml`, and recalibrated `F1_oof.parquet` (`median = 0.0`, `0.0%` zero-pick runs).
   - **1B (`F2`):** Updated `EqualSizeBaseline` (`src/baselines/benchmarks.py`), `_LiveEqualSizeBaselineAdapter` (`src/live/run.py`), `baselines.yaml`, `f1.yaml`, and `f2.yaml` to a `10`-slot inverse-volatility diversified basket (`8%` single-name cap, `10%` cash buffer, causal 20d realized vol).
   - **2B (`O4`):** Updated `o4.yaml` (`3.2× TP / 1.8× SL` prior, `1.5×` hard SL/TP daily-vol floor, `batch_size: 512`, `max_epochs: 80`), `src/models/o4/{model,dataset,score}.py` (hard vol floor + pandas 3.x `ns` lookup fix), and `src/training/wave3_stage4_6.py` (balanced long+short equity + long-only crypto training, calibrated `F1` direction map for apples-to-apples OOF evaluation).
3. **Retrained Stage 6 `O4` & Verified Pre-Sealed `T1`–`T4`:**
   - Stage 6 `O4` finished in `28m58s` on `cuda:0` and swept `3/3` `KEEP` (`2024 +13.1 bps`, `2025 +12.5 bps`, `2026-H1 +68.3 bps` vs `FixedVolExitBaseline`), emitting `52,464` long + `1,024` short OOF rows with median long SL `4.93%` / TP `9.15%`.
   - Pre-sealed `T1`–`T4` (`2022–2026-H1`, `\$1,000` paper) improved from `-22.38%` (`56.86%` MDD) to **`+0.72%` (`31.63%` MDD, `+23.10 pp` return, `-25.23 pp` MDD, `42.2%` win rate)**.
   - Full `pytest` **`353/353` PASS**, `ruff check portfolio_manager/v2` **`0` errors**, `contracts-v1` diff empty, `0` sealed rows leaked.
4. **Built & Deployed `T6` Fresh Forward Paper Runner (`PA3BRJ...`):**
   - Built `portfolio_manager/v2/src/live/t6_paper_runner.py` with hard `PK*`/`PA*` paper lock + cross-account guard rejecting `PA3BKC*` (`v1`) and `PA3A19*` (`day_trader`).
   - Verified live `PA3BRJ...` account connectivity (`\$1,000.00` equity/cash) and 21-model `v2.1` dry-run.
   - Registered isolated Windows Scheduled Tasks (`\quant_trader\pm_v2_t6_rebalance` Mon/Thu `16:05 ET` + `\quant_trader\pm_v2_t6_reconcile` every 15m) without touching `\quant_trader\scheduler` or Docker `qt_db`.

## Live Services State
- `qt_db` (`:54320`) & `qt_db_backup` (`:54321`): Up (healthy), untouched.
- `\quant_trader\scheduler`: Running (`v1` `PA3BKC...` `\$1,000` + `day_trader` RTH `PA3A19AIG` `\$1,000`), untouched.
- `\quant_trader\pm_v2_t6_rebalance` & `\quant_trader\pm_v2_t6_reconcile`: Ready for `v2.1` `T6` forward paper validation on `PA3BRJ...` (`\$1,000`).
