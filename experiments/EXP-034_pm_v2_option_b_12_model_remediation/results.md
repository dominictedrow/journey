# EXP-034 Results: Portfolio Manager v2 — Option B Pre-Sealed 12-Model Remediation & Downstream Re-Chaining

- **Run Date:** 2026-12-29 .. 2026-12-31 (Session 43, `D-108`)
- **Verdict:** **`RETAIN` (`13 / 21` `KEEP` models — net `+5` `KEEP` vs `EXP-033`'s `8 / 21`, with `6` previously-fallback models flipped to `KEEP`: `P1, P3, P5, N4, N5, O3`; `8 / 21` `FALLBACK_TO_BASELINE` slots cleanly routed to live baselines via `load_kept_or_baseline_models`; `0` sealed rows `>= 2026-06-28T00:00:00Z` touched anywhere)**
- **Parent Experiment:** `EXP-033` (`D-107`, Wave 3 21-Model Walk-Forward OOF Training — `8 KEEP`, `13 FALLBACK_TO_BASELINE`)
- **Sealed Holdout Lock:** `SEALED_START = 2026-06-28T00:00:00Z` (**100% UNOPENED** — reserved exclusively for Wave 4 `T5`)
- **Frozen Contracts:** `git diff contracts-v1 -- portfolio_manager/v2/contracts` = **0 bytes**

---

## 1. Complete 21-Model Before / After Scorecard (`EXP-033` vs `EXP-034`, Strictly `< 2026-06-28T00:00:00Z`)

| Stage | Model | Architecture | Comparator Baseline | `EXP-033` Decision (`Yrs`) | `EXP-034` Decision (`Yrs`) | `EXP-034` OOF Rows | Key `EXP-034` Metric / Change | Leak Audit |
| :---: | :---: | --- | --- | :---: | :---: | ---: | --- | :---: |
| 1 | `N1` | `ModernBERT-base` (`149.1M`) | `n1_keyword_filter` | **`KEEP`** (`7/8`) | **`KEEP`** (`7/8`, unchanged) | `146,499` | `spearman_ic +0.3585` vs `+0.1154` | **PASS** |
| 1 | `P1` | `TimeXer` S&P 500 Tracker | `p1_catboost_tracker` | `FALLBACK` (`3/8`) | **`KEEP`** (`7/8`) **FLIP** | `10,195` | `rmse 1.0735` vs `1.1691` (`0` leak alarms) | **PASS** |
| 1 | `X1` | `TabPFN v2` (`20`-session purge) | `x1_catboost_tabular` | `FALLBACK` (`3/7`) | `FALLBACK` (`3/7` RMSE) | `10,141` | `2048`-row hybrid context (`4/7` IC, `3/7` RMSE) | **PASS** |
| 1 | `X2` | Consumer Well-Being Variational SSM | UMich sentiment anchor | **`KEEP`** (`8/8`) | **`KEEP`** (`8/8`, unchanged) | `10,195` | UMich OOF `r = +0.4942`, `IC = +0.2436` | **PASS** |
| 2 | `N2` | Hierarchical `ModernBERT` Decider | `n2_always_both` | **`KEEP`** (`8/8`) | **`KEEP`** (`8/8`, unchanged) | `9,178` | `brier_score 0.2124` vs `0.4291` | **PASS** |
| 2 | `N3` | `Qwen3-8B` 4-bit LoRA (Eq Risk) | `n3_n6_lexicon_sentiment` | **`KEEP`** (`5/8`) | **`KEEP`** (`7/8`) **+2 yrs** | `1,870` | `rmse 1.1058` vs `1.1639` (redaction `PASS`) | **PASS** |
| 2 | `N4` | `Qwen3-8B` 4-bit LoRA (Cr Risk) | `n3_n6_lexicon_sentiment` | `FALLBACK` (`0/0`) | **`KEEP`** (`7/8`) **FLIP** | `2,719` | `rmse 0.1442` vs `0.2357` (`-38.8%`) | **PASS** |
| 2 | `N5` | `Qwen3-8B` 4-bit LoRA (Eq Ret) | `n3_n6_lexicon_sentiment` | `FALLBACK` (`0/8`) | **`KEEP`** (`8/8`) **FLIP** | `20,570` | `rmse 0.0309` vs `0.0311` (all `8/8` yrs) | **PASS** |
| 2 | `N6` | `Qwen3-8B` 4-bit LoRA (Cr Ret) | `n3_n6_lexicon_sentiment` | `FALLBACK` (`0/0`) | `FALLBACK` (`4/8` tie) | `35,347` | Exact `4/8` split -> strict majority keeps baseline | **PASS** |
| 2–3 | `P2` | International Tracker (`GAT + GRU`) | `p2_catboost_tracker` | `FALLBACK` (`1/8`) | `FALLBACK` (`7/8`, `alarm`) | `16,830` | Won `7/8` RMSE, tripped `2020 dir_acc 0.6029 > 0.60` | **PASS** |
| 2–3 | `P3` | Crypto Tracker (`Mamba`-style SSM) | `p3_catboost_tracker` | `FALLBACK` (`2/7`) | **`KEEP`** (`7/7`) **FLIP** | `2,354` | `rmse 1.1961` vs `1.3076` (all `7/7` yrs) | **PASS** |
| 2–3 | `P4` | Commodity Tracker (`6`-Expert MoE TCN) | `p4_catboost_tracker` | `FALLBACK` (`2/7`) | `FALLBACK` (`3/7`) | `34,055` | Improved `2/7 -> 3/7` (missed 4th yr by `0.0021`) | **PASS** |
| 2–3 | `P5` | Fat-Cap Tracker (`MASTER`-style) | `p5_catboost_tracker` | `FALLBACK` (`1/8`) | **`KEEP`** (`8/8`) **FLIP** | `18,700` | `rmse 1.0230` vs `1.0883` (all `8/8` yrs) | **PASS** |
| 2–3 | `X3` | Global Health Masked Autoencoder | `INDPRO` anchor + MSE | **`KEEP`** (`8/8`) | **`KEEP`** (`8/8`) | `7,480` | `~94.5%` masked-MSE drop | **PASS** |
| 2–3 | `X4` | Multi-Frequency Almon `MIDAS` GDP | `x4_trailing_4q_gdp_mean` | `FALLBACK` (`0/7`) | `FALLBACK` (`2/7`) | `17,600` | RMSE cut `-51.3%` (`0/7 -> 2/7` wins) | **PASS** |
| 4 | `F1` | `LightGBM` Cross-Sectional Ranker | `f1_momentum_ranker` | **`KEEP`** (`3/5`) | **`KEEP`** (`5/6`) **+2 yrs** | `3,847,504` | `2026-H1` Run IC `+0.1137` vs `-0.0114` (`7,449` rts) | **PASS** |
| 4 | `F2` | `SAC` Continuous Investment Sizing RL | `f2_equal_size` | `FALLBACK` (`2/5`) | `FALLBACK` (`1/5`) | `717,474` | `f2_equal_size` positive net return in `4/5` yrs | **PASS** |
| 5 | `O1` | `Kronos-small` (`24.7M`) Chart History | `o1_causal_barrier_class_prior` | **`KEEP`** (`3/5`) | `FALLBACK` (`1/5`) | `656,316` | Full `6,077`-rt multi-session grid (`5.5x` `EXP-033`) | **PASS** |
| 5 | `O2` | Order Book Survival (`0` pre-sealed OB) | `o2_top_of_book_touch_baseline` | `FALLBACK` (`0/0`) | `FALLBACK` (`0/0`) | `80,136` | Live candle-touch baseline wired in `src/live/run.py` | **PASS** |
| 5 | `O3` | `CoFinDiff` 100-Path Trajectory Diffusion | `o3_garch11_jump_baseline` | `FALLBACK` (`0/5`) | **`KEEP`** (`5/5`) **FLIP** | `388,928` | `crps_terminal 0.057..0.091` vs GARCH `54.3..83.6` | **PASS** |
| 6 | `O4` | Combined Verdict Multi-Head Bracket MLP | `o4_fixed_vol_levels` | **`KEEP`** (`3/3`) | **`KEEP`** (`3/3`) | `160,464` | `+65.3..+77.9 bps`/trade beat across `53,488` pairs | **PASS** |

---

## 2. Key Architectural Findings

1. **Multi-Session Grid Expansion (`5.46×` Downstream Coverage):** Flipping `P1` (`TimeXer`) from `FALLBACK` (`1,870` daily equity-close timestamps) to `KEEP` (`10,195` scheduled multi-session timestamps including `00:00:01` crypto and intraday checkpoints) expanded downstream `F1` (`7,449` rts, `3.85M` rows), `F2` (`6,077` rts), `O1` (`6,077` rts, `656k` rows), `O3` (`6,077` rts, `389k` rows), and `O4` (`160k` rows) across 5.46× more timestamps than `EXP-033`.
2. **Six Clean Flips to `KEEP` (`P1, P3, P5, N4, N5, O3`):**
   - Huber loss + train-only `±5σ` winsorization + purged inner-tail shrinkage flipped `P1` (`3/8 -> 7/8`), `P3` (`2/7 -> 7/7`), and `P5` (`1/8 -> 8/8`), and also lifted `N3` (`5/8 -> 7/8`), `N4` (`0/0 -> 7/8`), and `N5` (`0/8 -> 8/8`).
   - Causal horizon-vol clipping + purged inner-tail dispersion/drift calibration flipped `O3` (`CoFinDiff` 100-path diffusion) from `0/5` (`path_vol` up to `3,892.63` in `EXP-033`) to a clean **`5/5` sweep** (`path_vol` bounded in `[0.0108, 2.1127]`, terminal CRPS `0.0570..0.0912` vs `GARCH` `54.32..83.60`), which in turn boosted `O4` from `+32..+68 bps/trade` to **`+65.3..+77.9 bps/trade`** across all `3/3` years!
3. **Honest Discipline on Remaining 8 `FALLBACK_TO_BASELINE` Slots:**
   - `P2` (won `7/8` RMSE but tripped the `> 0.60` directional-accuracy alarm in `2020` at `0.6029`), `N6` (`4/8` tie), `P4` (`3/7`), `X1` (`3/7` RMSE), `X4` (`2/7`), `F2` (`1/5`), `O1` (`1/5` on the 5.5× larger multi-session grid), and `O2` (`0` pre-sealed order-book rows) all remain honestly routed to their winning baselines both in OOF chaining and in live inference via `load_kept_or_baseline_models(...)`.

---

## 3. Independent CPU Leak Audits, Live Dry-Run & Verification

- **Stage-Gate + Final 21-Model CPU Leak Audits (`CUDA_VISIBLE_DEVICES=-1`):**
  - `W3_audit_stage1_p1_x1_x2`, `W3_audit_stage2_news`, `W3_audit_stage2_3_trackers_macro`, `W3_audit_stage4_f1`, `W3_audit_stage4_f2`, `W3_audit_stage5_o1`, `W3_audit_stage5_o3`, and `W3_audit_stage6_o4_final` — **ALL `PASS`**.
  - Full 21-model sweep (`W3_audit_stage6_o4_final.json`): **`21` OOF parquets**, **`19` baseline parquets**, and **`18/18` checkpoint directories** verified with **`0` sealed rows `>= 2026-06-28T00:00:00Z`**, **`0` purge-gap violations** (`>= 10` XNYS sessions; `>= 20` on `X1`), **`0` NaN/Inf on valid rows**, **`0` order-geometry violations**, and **`0` pickle files**.
- **Code & Test Verification:**
  - `ruff check portfolio_manager/v2`: **`0` errors** (`All checks passed!`)
  - `git diff contracts-v1 -- portfolio_manager/v2/contracts`: **`0` bytes**
  - `pytest -q portfolio_manager/v2`: **`350 / 350` passed (`100%`)**
  - Pre-sealed `2026-06-25T20:00:01Z` 21-model `load_kept_or_baseline_models` dry-run (`cuda:0`, `274.1s`): **`PASS`** — emitted **`21 / 21` models** (`13` `KEEP` checkpoints + `8` live baseline adapters), `O2` `TopOfBookTouchBaseline` emitted `82 / 82` valid (`missing_flag = 0`) rows, `0` `o4_missing` skips, `0` `invalid_order_geometry` skips, and emitted a valid broker-ready bracket (`DOT/USD` long `\$200.00`, `entry=0.8731`, `tp=0.9479`, `sl=0.8360`, `2.02:1` R:R). Also caught and fixed a pre-`T5` live-wiring bug in `src/live/run.py` where `_LiveO1ClassPriorBaselineAdapter`'s unconditional bearish prior (`0.556`) was vetoing longs on `chart_disagreement`.
