# Handoff: S42 · 2026-12-29 · Portfolio Manager v2 Wave 3 Full 21-Model Walk-Forward Training & Leak Audits

**Phase:** `portfolio_manager/v2` Wave 3 (21-model real-data walk-forward training, Stage 0–6 baseline comparisons, and independent stage-gate leak audits)
**Session goal:** Unlock `portfolio_manager/v2` Wave 3 (`free_data` mode), pass per-GPU VRAM gates on `RTX 5070` (`cuda:0`) and `RTX 5060` (`cuda:1`), train all 21 models (`N1..N6`, `P1..P5`, `X1..X4`, `F1..F2`, `O1..O4`) + Stage 0 baselines strictly before `SEALED_START = 2026-06-28T00:00:00Z` with at most 1 GPU job per physical card and an independent leak-auditor verification after every stage, and verify all 21 trained live checkpoints end-to-end.
**Outcome:** ✅ done (`21/21` models trained, OOF-scored, baseline-compared, and independently leak-audited `PASS`; `21/21` checkpoints verified via `load_pipeline_models_from_dir` & `PortfolioPipelineRunner`; `350/350` `pytest` PASS; `ruff` `0` errors; `contracts-v1` untouched; `0` sealed rows `>= 2026-06-28T00:00:00Z` opened)

## What was done
- **Signed Data Gate & Passed Dual-GPU VRAM Gates:**
  - Signed `portfolio_manager/v2/reports/data_gate.json` (`signed_by="Dom"`, `signed_date="2026-12-28"`, `approved_mode="free_data"`), materialized clean DuckDB-ready Parquets (`series`, `series_core`, `series_daily`, `order_book`) via `src/features/materialize_wave3_tables.py`, and passed per-card VRAM gates (`W3_vram_cuda0.md` on `RTX 5070` 12 GB, `W3_vram_cuda1.md` on `RTX 5060` 8 GB).
- **Trained & Independently Audited Stages 0..6 (`21/21` Models, `< 2026-06-28T00:00:00Z`):**
  - **Stage 0 Baselines (`CPU`):** Built `wave3_stage0_baselines.py` emitting `CatBoost`, keyword, lexicon, always-both, momentum-ranker, and trailing-4Q GDP baseline OOF Parquets (`19` total baseline OOF Parquets across Stages 0–6 in `data/scores/baselines/`, plus `7` live `CatBoost` checkpoints in `models/wave3_baselines/`).
  - **Stage 1 (`N1, P1, X1, X2`):** `N1` (`ModernBERT-base`) **`KEEP`** (`7/8` yrs won, `146,499` OOF articles, IC `+0.3585` vs `+0.1154`); `X2` (Consumer SSM) **`KEEP`** (UMich OOF `r = +0.4942`); `P1` (`3/8` yrs) & `X1` (`TabPFN v2`, `20`-session XNYS purge, `3/7` yrs) `FALLBACK_TO_BASELINE`. Audited `PASS` (`W3_audit_stage1_n1`, `W3_audit_stage1_p1_x1_x2`).
  - **Stage 2 News (`N2..N6`):** `N2` (Hierarchical `ModernBERT`) **`KEEP`** (`8/8` yrs won, Brier `0.2124` vs `0.4291`); `N3` (`Qwen/Qwen3-8B` 4-bit NF4 LoRA Equity Risk) **`KEEP`** (`5/8` yrs won + `<= 2024-12-31` entity/date redaction memorization audit `PASS`, redacted vs unredacted DirAcc `0.6911` vs `0.6911`); `N4, N5, N6` `FALLBACK_TO_BASELINE`. Audited `PASS` (`W3_audit_stage2_news`).
  - **Stage 2–3 Trackers & Macro (`P2..P5, X3, X4`):** `X3` (Global Health MAE) **`KEEP`** (`8/8` folds `~94.5%` masked-MSE drop, `INDPRO` train anchor `r = +0.5271`); `P2..P5` (`P4` 6-expert MoE `effective_experts = 5.92/6.0`, zero collapse) & `X4` `FALLBACK_TO_BASELINE`. Audited `PASS` (`W3_audit_stage2_3_trackers_macro`).
  - **Stage 4 (`F1, F2`):** `F1` (`LightGBM` cross-sectional ranker across `6,077` PIT S&P 500 + crypto cross-sections, `3,136,803` OOF rows) **`KEEP`** (`3/5` yrs won, `2026-H1` Run IC `+0.0853` vs `-0.0114`); `F2` (`SAC` sizing RL, `3,315` costed trades, `+14.39%` / `Sharpe +2.51` in `2026-H1`, `2/5` yrs overall) `FALLBACK_TO_BASELINE`. Audited `PASS` (`W3_audit_stage4_f1`, `W3_audit_stage4_f2`).
  - **Stage 5 (`O1, O2, O3`):** `O1` (`Kronos-small` `24.7M` BSQ K-line chart history with inner-training-tail temperature calibration) **`KEEP`** (`3/5` yrs won on both Brier & log-loss); `O2` (`0` pre-sealed `order_book.parquet` rows `< 2026-06-28T00:00:00Z` -> `missing_flag=1`) & `O3` (`CoFinDiff` 100-path DDIM vs `GARCH(1,1)`+jump, `0/5` yrs) `FALLBACK_TO_BASELINE`. Audited `PASS` (`W3_audit_stage5_o1`, `W3_audit_stage5_o2`, `W3_audit_stage5_o3`).
  - **Stage 6 (`O4`) + Pre-Sealed 21-Model Live Dry-Run + Final Audit:** `O4` (Combined Verdict Multi-Head MLP, `raw_inputs == ()`, `100%` valid bracket geometry across `8,568` triplets) **`KEEP`** (`3/3` yrs won vs `o4_fixed_vol_levels`: `+32.1`, `+49.9`, `+68.1 bps`/trade). Verified `load_pipeline_models_from_dir("models/wave3")` (`21/21` models loaded, `0` pickle files) and `PortfolioPipelineRunner` dry-run at `2026-06-25T20:00:01Z` (`21/21` models emitted `4,131` validated score rows). Final end-to-end CPU leak audit across all 21 OOF tables, 19 baseline OOF tables, and 18 checkpoint folders: **`PASS`** (`W3_audit_stage6_o4_final.{md,json}`).

## Files touched
| File | Change |
|---|---|
| `portfolio_manager/v2/reports/data_gate.json` | Signed (`signed_by="Dom"`, `signed_date="2026-12-28"`, `approved_mode="free_data"`) |
| `portfolio_manager/v2/src/features/materialize_wave3_tables.py` | Clean pre-indexed Parquet materializer for Wave 3 |
| `portfolio_manager/v2/src/training/{wave3_vram_gate,wave3_stage0_baselines,wave3_n1,wave3_p1_x1_x2,wave3_stage2_3,wave3_stage4_6}.py` | Full Wave 3 VRAM gate + Stage 0..6 expanding walk-forward OOF training/scoring drivers |
| `portfolio_manager/v2/src/models/{n1,n3_n6,p2,p3,p4,p5,x1,o1,o2,o3,o4}/*.py`, `src/live/run.py` | Batched GPU inference, `O(log U)` `searchsorted` PIT score lookups, batched `O3` DDIM, and `cuda:0` live loader alignment |
| `portfolio_manager/v2/tests/{conftest.py,test_lock.py,features/test_features.py,ingest/test_d4_crypto_orderbook.py,ingest/test_d10_sentiment_flows.py}` | Isolated default unsigned gate fixture for `pytest`, 36-equity `C8` pre-sealed cache, and `tmp_path` disk-budget mocks |
| `portfolio_manager/v2/reports/{status.md,W3_*,live_runs/wave3_presealed_dryrun/*}` | All Wave 3 stage scorecards, independent leak-audit reports, and pre-sealed 21-model dry-run summary |
| `experiments/EXP-033_pm_v2_wave3_21_model_training/{design,results}.md`, `START_HERE.md`, `DECISIONS.md`, `EXPERIMENTS.md` | Governance & `EXP-033` / `D-107` registration |

## Tests
- Command: `$env:CUDA_VISIBLE_DEVICES = '-1'; python -m ruff check portfolio_manager/v2 ; python -m pytest -q portfolio_manager/v2`
- Result: **`350 passed`** (`0` failed), `ruff` **`0` errors**, `git diff contracts-v1 -- portfolio_manager/v2/contracts` = **empty (`0` bytes)**

## Decisions made (also in DECISIONS.md)
- **D-107:** Wave 3 21-model walk-forward training complete (`8 KEEP` + `13 FALLBACK_TO_BASELINE` routed via `--use-kept-or-baseline`; `21/21` pre-sealed checkpoints saved in `models/wave3/`; sealed holdout `>= 2026-06-28T00:00:00Z` 100% unopened).

## Experiments (also in EXPERIMENTS.md)
- **EXP-033:** `portfolio_manager/v2` Wave 3 21-model walk-forward OOF training & baseline routing (`RETAIN`).

## State of the system
- DB: `qt_db` (`:54320`, `public` mig `18`, `dt` mig `001`) and `qt_db_backup` (`:54321`) **Up (healthy)** — untouched during Wave 3
- Scheduler running? **yes** (`\quant_trader\scheduler` supervising `portfolio_manager/v1` on `PA3BKC...` `$1,000` + `day_trader` RTH on `PA3A19AIG` `$1,000`)
- Git: branch `vibe/quant_trader`, last pushed commit `1157834` (S41 `D-106`); Wave 3 (`D-107`, `EXP-033`) verified locally awaiting Dom's commit/push OK (note `portfolio_manager/v2/{data,models}` junctions on `D:\` remain gitignored)

## Blockers / surprises
- Pre-sealed `order_book.parquet` (`< 2026-06-28T00:00:00Z`) has `0` rows because Wave 1 `D2` stock quotes (`2026-10-01..2026-12-24`) and `D4` crypto L2 (`2026-11-22..2026-12-28`) lie 100% inside the 6-month sealed window (`>= 2026-06-28T00:00:00Z`). `O2` properly emitted `missing_flag=1` and fell back to `o2_top_of_book_touch_baseline` without touching a single sealed row, while `D2`/`D4` remain ready for Wave 4 `T5`/`T6` where real order-book snapshots exist.

## Next exact task
1. **Commit & push Wave 3 (`D-107` / `EXP-033`) on Dom's OK** (explicitly staging code, tests, reports, and governance docs while keeping `data/` & `models/` gitignored).
2. **Wave 4 `T5` One-Shot Sealed Evaluation (`2026-06-28 .. 2026-12-28`) on Dom's explicit authorization:** Run the frozen Wave 3 ensemble once (and only once, zero retuning) across the 6-month sealed holdout (`T5`), followed by the 2-week Alpaca paper gate on `PA3BRJ...` (`T6`) and `reports/final_validation.md` (`T7`).

## Questions to ask Dom next session
- Ready to commit (and push) Wave 3 (`D-107`, `EXP-033`) on `vibe/quant_trader`?
- Do you want to run Wave 4 `T5` (the one-shot 6-month sealed evaluation `2026-06-28 .. 2026-12-28`, zero retuning allowed once opened) next?
