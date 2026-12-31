# EXP-034 Design: Portfolio Manager v2 — Option B Pre-Sealed 12-Model Remediation & Downstream Re-Chaining

- **Date:** 2026-12-29 / 2026-12-30 (Session 43)
- **Parent Experiment:** `EXP-033` (`D-107`, Wave 3 21-Model Walk-Forward OOF Training — `8 KEEP`, `13 FALLBACK_TO_BASELINE`, `0` sealed rows touched)
- **Sealed Holdout Lock:** `SEALED_START = 2026-06-28T00:00:00Z` (**100% UNOPENED**; every query, fold, checkpoint, and audit in `EXP-034` remains strictly `< 2026-06-28T00:00:00Z`).
- **Frozen Contracts:** `portfolio_manager/v2/contracts/` (`contracts-v1`) untouched (`0` diff bytes).

---

## 1. Objective & Hypothesis

In `EXP-033`, 8 models earned `KEEP` (`N1, N2, N3, X2, X3, F1, O1, O4`) and 13 fell back to their comparator baselines (`P1..P5, X1, N4..N6, X4, F2, O2, O3`). Because the 6-month sealed holdout (`2026-06-28 .. 2026-12-28`) has never been opened, we can remediate pre-sealed root-cause defects across all 12 trainable `FALLBACK_TO_BASELINE` models (`O2` remains on its candle-touch baseline `o2_top_of_book_touch_baseline` because `order_book.parquet` has `0` rows `< 2026-06-28T00:00:00Z` under `free_data`), re-chain downstream `F1 -> F2 -> O1 -> O3 -> O4`, and require every remediated model to beat its comparator baseline in a strict majority of OOF years (`leak_alarm == False`) to flip to `KEEP`.

---

## 2. Targeted Architectural & Training Fixes (12 Models + Live Baseline Routing)

1. **`P1, P2, P3, P4, P5` (Sequence Trackers vs `CatBoost`):**
   - Switch from unclipped `MSE` (`Train R² = 0.956..0.986`, plus April 2020 `USOIL` `+2,406.5` roll outlier in `P4`) to **`HuberLoss(delta=1.0)` + train-only `±5σ` target winsorization** (OOF evaluated on raw unclipped labels).
   - Halve hidden widths (`d_model: 48`, `head_hidden: 48`), increase `dropout: 0.30` and `weight_decay: 0.01`, and add **purged chronological inner-validation early stopping (`10`-session inner purge) + causal linear output shrinkage (`alpha in [0, 1]`, `bias`)**.
2. **`X1` (`TabPFN v2` Crypto Macro Risk, `3/7` yrs in `EXP-033`):**
   - Move from 8 GB `RTX 5060` (`640` uniformly strided context rows) to **12 GB `RTX 5070` (`cuda:0`)** with **`2,048` recency-preserving hybrid context rows** (`75%` most-recent contiguous rows + `25%` strided early-cycle history), `n_estimators: 16`, and purged inner-tail shrinkage calibration.
3. **`N4, N5, N6` (`Qwen/Qwen3-8B` 4-bit NF4 LoRA News Adapters):**
   - **`N4/N6` plumbing fix:** Add `fed_fomc` to `macro_article_sources`, expand `filter_market_articles(..., market="crypto")` to match `dat_stocks` (`COIN, MSTR, MARA, RIOT, CLSK`), crypto ETFs (`IBIT, FBTC, BITO, ETHA, GBTC`), bare coin tickers (`BTC, ETH, SOL, ...`), and word-boundary crypto keywords, and introduce market-specific `N2` decider thresholds (`equities: 0.50` two-sided vs `crypto: 0.35` one-sided base rate `~0.38`), re-scoring `N4/N6` `LexiconSentimentBaseline` under the identical `N2_oof` switch for an apples-to-apples comparison.
   - **Target normalization & shrinkage (`N3..N6`):** Train in train-standardized target space with masked **Huber loss (`delta=1.0`)**, purged inner-train-tail early stopping, and per-output causal linear shrinkage (`alpha in [0, 1]`, `bias`) so multi-output `N5` (11 sectors) and `N6` (13 coins) cannot emit `30×` excess variance. Re-run `<= 2024-12-31` entity/date redaction memorization audit.
4. **`X4` (Hierarchical Panel `MIDAS` GDP, `Spearman IC +0.128` in `EXP-033`):**
   - Anchor causally around each economy's **trailing-4Q first-published GDP mean** (`y_hat = y_anchor + alpha * delta_midas + bias`), replace unregularized `720` per-economy slopes (`mean()` L2 bug) with shared global MIDAS slopes + sum-L2 penalty, train on winsorized residuals with **Huber loss (`delta=2.0`)**, and tune `alpha in [0, 1]` on a `95`-day-purged inner-training tail.
5. **`O3` (`CoFinDiff` 100-Path Trajectory Diffusion vs `GARCHJumpBaseline`):**
   - Raise training trajectory cap (`2,048 -> 6,144`), replace fixed `±10.0` (`exp(10) = 22,026×`) cumulative log-return clipping with causal horizon-volatility bounds (`±max(0.35, 4.5 * sqrt(H) * step_vol)`, capped at `±2.2`), and fit **purged inner-training-tail dispersion & drift calibration (`vol_temp`, `drift_scale`)** per asset class (`equity`, `crypto`) minimizing terminal `CRPS`.
6. **`F2` (`SAC` Continuous Sizing RL, `2/5` yrs in `EXP-033`) + Downstream Re-Chain & Live Baseline Loader:**
   - Extend `F1` (`LightGBM`) walk-forward OOF to start in `2021` (`min_train_years=2`) and restrict `F2` training strictly to `F1`-populated episodes (`f1_missing == 0`) so `F2_y2022` never trains on `0`-trade blind episodes.
   - Anchor `F2` actor around equal-size deployment (`blend_alpha`), scale `total_env_steps` to `min(50_000, max(6_000, 28 * n_train_steps))`, and select `(actor_checkpoint, blend_alpha)` on a `14`-XNYS-session-purged inner-training tail.
   - Add `load_kept_or_baseline_models(...)` in `src/live/run.py` so any remaining `FALLBACK_TO_BASELINE` slot (including `O2` -> `o2_top_of_book_touch_baseline` candle-spread fallback when `order_book.parquet` is empty) emits live baseline scores cleanly without `o4_missing` skips.

---

## 3. Execution & Hardware Protocol

- **Phase 1 (CPU-Only Code & Unit Tests):** Parallel file-isolated edits across Trackers/Macro, News, and Final/Options/Live modules; full `ruff` (`0` errors) + `350+` CPU `pytest` verification.
- **Phase 2 (Dual-GPU Stage 1–3 Retraining + CPU Leak Audits):**
  - Physical GPU 0 (`RTX 5070`, 12 GB, `CUDA_VISIBLE_DEVICES=0`): `X1` (`2,048` context), then Stage 2 News `N3..N6` (`Qwen3-8B` 4-bit LoRA, reusing `KEEP` `N2`).
  - Physical GPU 1 (`RTX 5060`, 8 GB, `CUDA_VISIBLE_DEVICES=1`): `P1`, then Stage 2–3 Trackers & Macro `P2 -> P3 -> P4 -> P5 -> X3 -> X4`.
  - Independent CPU stage-gate leak audits after Stage 1 and Stage 2–3.
- **Phase 3 (Dual-GPU Stage 4–6 Re-Chaining + Final Leak Audit & Pre-Sealed Live Dry-Run):**
  - `F1` (`CPU`), then `F2` (`cuda:0`) || `O1` (`cuda:1`), then `O3` (`cuda:0`), then `O4` (`cuda:1`), followed by independent CPU final leak audit and `2026-06-25T20:00:01Z` 21-model `load_kept_or_baseline_models` dry-run.
