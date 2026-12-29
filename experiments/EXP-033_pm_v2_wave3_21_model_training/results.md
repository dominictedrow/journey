# EXP-033 Results: Portfolio Manager v2 Wave 3 — Full 21-Model Expanding Walk-Forward OOF Training & Baseline Routing

- **Run Date:** 2026-12-29 (Session 42, `D-107`)
- **Verdict:** **`RETAIN` (`8` `KEEP` models + `13` `FALLBACK_TO_BASELINE` slots; `21/21` pre-sealed live checkpoints verified; Wave 4 `T5` sealed holdout `>= 2026-06-28T00:00:00Z` 100% untouched)**
- **Data Gate:** `portfolio_manager/v2/reports/data_gate.json` (`13/13 PASS`, `signed_by: "Dom"`, `signed_date: "2026-12-28"`, `approved_mode: "free_data"`)
- **VRAM Gates:** `W3_vram_cuda0.md` (`NVIDIA GeForce RTX 5070`, 12 GB) & `W3_vram_cuda1.md` (`NVIDIA GeForce RTX 5060`, 8 GB) — **ALL PASS** (at most 1 GPU job per physical graphics card at any time).

---

## 1. Full 21-Model Wave 3 Walk-Forward OOF Scorecard (`< 2026-06-28T00:00:00Z`)

| Stage | Model | Architecture | Comparator Baseline | OOF Rows | Primary Metric | Years Won | Leak Alarm | Decision |
| :---: | :---: | --- | --- | ---: | --- | :---: | :---: | --- |
| 1 | `N1` | `ModernBERT-base` (`149.1M`) | `n1_keyword_filter` | `146,499` | `spearman_ic` (`+0.3585` vs `+0.1154`) | **`7/8`** | `False` | **`KEEP`** |
| 1 | `P1` | `TimeXer` S&P 500 tracker | `p1_catboost_tracker` | `10,195` | `rmse` | `3/8` | `False` | `FALLBACK_TO_BASELINE` |
| 1 | `X1` | `TabPFN v2` (`20`-session purge) | `x1_catboost_tabular` | `10,141` | `rmse` (`20d` IC `+0.0773`) | `3/7` | `False` | `FALLBACK_TO_BASELINE` |
| 1 | `X2` | Consumer Well-Being Variational SSM | UMich sentiment OOF anchor | `10,195` | UMich OOF `r = +0.4942` (`IC +0.2436`) | `8/8` (`train r > 0`) | `False` | **`KEEP`** |
| 2 | `N2` | Hierarchical `ModernBERT` Market Decider | `n2_always_both` | `9,178` | `brier_score` (`0.2124` vs `0.4291`) | **`8/8`** | `False` | **`KEEP`** |
| 2 | `N3` | `Qwen/Qwen3-8B` 4-bit NF4 LoRA (Eq Risk) | `n3_n6_lexicon_sentiment` | `1,870` | `rmse` (`equity_risk_10d_sharpe`) | **`5/8`** | `False` | **`KEEP`** |
| 2 | `N4` | `Qwen/Qwen3-8B` 4-bit NF4 LoRA (Cr Risk) | `n3_n6_lexicon_sentiment` | `2,719` | `rmse` (`crypto_alt_rel_14d`, skipped by `N2`) | `0/0` | `False` | `FALLBACK_TO_BASELINE` |
| 2 | `N5` | `Qwen/Qwen3-8B` 4-bit NF4 LoRA (Eq Ret) | `n3_n6_lexicon_sentiment` | `20,570` | `rmse` (`raw_5d_return`) | `0/8` | `False` | `FALLBACK_TO_BASELINE` |
| 2 | `N6` | `Qwen/Qwen3-8B` 4-bit NF4 LoRA (Cr Ret) | `n3_n6_lexicon_sentiment` | `35,347` | `rmse` (`raw_7d_return`, skipped by `N2`) | `0/0` | `False` | `FALLBACK_TO_BASELINE` |
| 2–3 | `P2` | International Tracker (`GAT + GRU`) | `p2_catboost_tracker` | `10,195` | `rmse` | `1/8` | `False` | `FALLBACK_TO_BASELINE` |
| 2–3 | `P3` | Crypto Tracker (`Mamba`-style SSM) | `p3_catboost_tracker` | `10,195` | `rmse` | `2/7` | `False` | `FALLBACK_TO_BASELINE` |
| 2–3 | `P4` | Commodity Tracker (`6`-Expert MoE TCN) | `p4_catboost_tracker` | `61,170` | `rmse` (`eff_experts = 5.92/6.0`, no collapse) | `2/7` | `False` | `FALLBACK_TO_BASELINE` |
| 2–3 | `P5` | Fat-Cap Tracker (`MASTER`-style) | `p5_catboost_tracker` | `10,195` | `rmse` | `1/8` | `False` | `FALLBACK_TO_BASELINE` |
| 2–3 | `X3` | Global Health Masked Autoencoder | `INDPRO` anchor + masked MSE | `40,780` | `~94.5%` masked-MSE drop, `train r = +0.527` | **`8/8`** | `False` | **`KEEP`** |
| 2–3 | `X4` | Multi-Frequency Almon `MIDAS` GDP | `x4_trailing_4q_gdp_mean` | `81,560` | `rmse` | `0/7` | `False` | `FALLBACK_TO_BASELINE` |
| 4 | `F1` | `LightGBM` Cross-Sectional Asset Ranker | `f1_momentum_ranker` | `3,136,803` | `mean_ndcg_at_k` (`2026-H1` Run IC `+0.0853`) | **`3/5`** | `False` | **`KEEP`** |
| 4 | `F2` | `SAC` Continuous Investment Sizing RL | `f2_equal_size` | `131,613` | `sharpe` (`+2.51` / `+14.39%` in `2026-H1`) | `2/5` | `False` | `FALLBACK_TO_BASELINE` |
| 5 | `O1` | `Kronos-small` (`24.7M`) BSQ Chart History | `o1_causal_barrier_class_prior` | `120,204` | `brier_score` & `log_loss` (inner-tail `T`-cal) | **`3/5`** | `False` | **`KEEP`** |
| 5 | `O2` | Discrete-Time Order Book Survival | `o2_top_of_book_touch_baseline` | `80,136` | `brier_score` (`0` pre-sealed OB rows; `mf=1`) | `0/0` | `False` | `FALLBACK_TO_BASELINE` |
| 5 | `O3` | `CoFinDiff` 100-Path Trajectory Diffusion | `o3_garch11_jump_baseline` | `62,328` | `crps_terminal` (`0.0850` vs `0.0568` in `2026`) | `0/5` | `False` | `FALLBACK_TO_BASELINE` |
| 6 | `O4` | Combined Verdict Multi-Head Bracket MLP | `o4_fixed_vol_levels` | `25,704` | `mean_trade_pnl` (`+32..+68 bps`/trade delta) | **`3/3`** | `False` | **`KEEP`** |

---

## 2. Independent Leak Audits & Pre-Sealed 21-Model Live Dry-Run

1. **Stage-Gate Independent CPU Leak Audits (`0` Leaks Across All 21 Models):**
   - `W3_audit_stage1_n1.{md,json}`, `W3_audit_stage1_p1_x1_x2.{md,json}`, `W3_audit_stage2_news.{md,json}`, `W3_audit_stage2_3_trackers_macro.{md,json}`, `W3_audit_stage4_f1.{md,json}`, `W3_audit_stage4_f2.{md,json}`, `W3_audit_stage5_o1.{md,json}`, `W3_audit_stage5_o2.{md,json}`, `W3_audit_stage5_o3.{md,json}`, and `W3_audit_stage6_o4_final.{md,json}` — **ALL `PASS`**.
   - **Pretrained LLM Memorization Audit (`N3..N6`, `<= 2024-12-31`):** Entity/ticker/date redaction on `N3_y2024` produced `0.6911` redacted vs `0.6911` unredacted directional accuracy (`memorization_suspect = False`).
   - **Sealed Test Period Integrity (`>= 2026-06-28T00:00:00Z`):** `0` rows `>= 2026-06-28T00:00:00Z` opened, trained on, or scored across all 21 OOF Parquets, 16 baseline OOF Parquets, and 18 checkpoint directories (`models/wave3/`).
2. **End-to-End Pre-Sealed 21-Model `PortfolioPipelineRunner` Verification (`2026-06-25T20:00:01Z`):**
   - `load_pipeline_models_from_dir("models/wave3", device="cuda:0")` loaded **`21/21` models** (`18/18` checkpoint directories, `trained_through <= 2026-06-11T20:00:00Z`).
   - `PortfolioPipelineRunner.run(run_time="2026-06-25T20:00:01Z", out_dir="reports/live_runs/wave3_presealed_dryrun")` emitted **`21/21` models** (`4,131` score rows passing `validate_scores(..., enforce_oof_gap=True, allow_live=True)`), correctly toggled `equities=True` (`0.7923`) / `crypto=False` (`0.3056`) via `N2`, and safely defaulted to `0` order intents when pre-sealed `order_book.parquet` (`< 2026-06-28T00:00:00Z`) had `0` rows (`o4_missing` feed-safety skip).
