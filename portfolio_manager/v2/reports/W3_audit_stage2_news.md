# Wave 3 Stage 2 Independent Leak Audit — News Lane (`N2, N3, N4, N5, N6`)

- **Audit Verdict:** **`PASS`** (0 data, vintage, forward-label boundary, XNYS purge-gap, sealed-period, or LLM pretraining memorization leaks detected)
- **Auditor Execution Mode:** Strictly read-only & CPU-only (`$env:CUDA_VISIBLE_DEVICES = '-1'`, `torch.cuda.is_available() == False`); zero sealed rows (`>= 2026-06-28T00:00:00Z`) opened or scanned.
- **Sealed Holdout Cutoff:** `2026-06-28T00:00:00Z` | **Pre-Sealed Usable End:** `2026-06-11T20:00:00+00:00` (10 XNYS sessions prior)

## Official Keep / Fallback Summary

| Model | Role | Target Label | Baseline Comparator | Primary Metric | Model Overall | Baseline Overall | Years Won / Compared | Leak Alarm | Authoritative Decision |
| --- | --- | --- | --- | --- | ---: | ---: | :---: | :---: | --- |
| `N2` | Market Decider | `n2_equities_switch+n2_crypto_switch` | `n2_always_both` | `brier_score` | `0.2124` | `0.4291` | `8/8` | `False` | **`KEEP`** |
| `N3` | Equity Risk LLM | `equity_risk_10d_sharpe` (`10d`) | `n3_n6_lexicon_sentiment` | `rmse` | `1.1937` | `1.1644` | `5/8` | `False` | **`KEEP`** |
| `N4` | Crypto Risk LLM | `crypto_alt_rel_14d` (`14d`) | `n3_n6_lexicon_sentiment` | `rmse` | `—` (`0` active) | `0.2886` | `0/0` | `False` | **`FALLBACK_TO_BASELINE`** |
| `N5` | Sector Increase LLM | `raw_5d_return` (`5d`) | `n3_n6_lexicon_sentiment` | `rmse` | `0.0342` | `0.0309` | `0/8` | `False` | **`FALLBACK_TO_BASELINE`** |
| `N6` | Coin Increase LLM | `raw_7d_return` (`7d`) | `n3_n6_lexicon_sentiment` | `rmse` | `—` (`0` active) | `0.1851` | `0/0` | `False` | **`FALLBACK_TO_BASELINE`** |

---

## 1. Code & Causality Audit (`src/training/wave3_stage2_3.py`)

### 1.1 Hard Training Gate (`require_data_gate()`)
- **Verified (`PASS`):** AST inspection confirms `require_data_gate(gate_path=...)` is enforced before any real-data training or 4-bit LLM load at:
  - `main()` (`src/training/wave3_stage2_3.py:4992`)
  - `run_news_lane()` (`src/training/wave3_stage2_3.py:2053`)
  - `_fit_n2_minibatched()` (`src/training/wave3_stage2_3.py:1071`)
  - `_fit_n3_n6_minibatched()` (`src/training/wave3_stage2_3.py:1373`)
  - `HF4BitLoRABackbone.__init__()` (`src/models/n3_n6/backbone.py:400`)

### 1.2 Hard Sealed Holdout Pushdown (`< 2026-06-28T00:00:00Z`) & PIT Joins
- **Verified (`PASS`):** Every table loader pushes `< 2026-06-28T00:00:00Z` directly into DuckDB SQL `WHERE` predicates and follows up with `assert_strictly_presealed(...)`:
  - `load_presealed_articles` (`lines 158-179`): `WHERE known_time < ? AND published_time < ?` (`196,113` rows; `max(known_time) = 2026-06-27T23:01:21+00:00`).
  - `load_presealed_series` (`lines 182-221`): `WHERE known_time < ? AND event_time < ?` (`4,367` macro rows; `max(known_time) = 2026-06-27T00:05:00+00:00`), joined via `asof_join_series(..., first_published_only=True)` (`known_time <= run_time`, initial release vintage only — never later macro revisions).
  - `load_presealed_labels` (`lines 224-256`): `WHERE run_time < ? AND label_end_time < ?` (`3,708,619` rows; `max(label_end_time) = 2026-06-27T00:00:00+00:00`).
  - `load_presealed_oof_scores` (`lines 259-290`): `WHERE run_time < ? AND trained_through < ?`, with PIT score lookups requiring BOTH `score.run_time <= query_rt` AND `score.trained_through <= query_rt` (`_lookup_n1_fast` at `line 585`, `_lookup_n2_fast` at `line 1698`).

### 1.3 Walk-Forward Fold Causality, Forward-Label Boundary Purging & Per-Fold Weight Reset
- **Verified (`PASS`):** Reconstructed all `8` expanding walk-forward folds (`y2019 .. y2026`) across `N2, N3, N4, N5, N6`:
  - **Zero Forward-Label Overlap Across `fold.train_end`:**
    - In **`N2`** (`lines 2230-2236`), `eq_ok` requires `(run_time <= fold.train_end) & (eq_end <= fold.train_end)` and `cr_ok` requires `(run_time <= fold.train_end) & (cr_end <= fold.train_end)`, passing per-head `tr_tmask = [eq_ok, cr_ok]` into masked BCE loss. In every fold (`N2_y2019 .. N2_y2026`), `5` trailing equity 5-trading-day labels and `7` trailing crypto 7-calendar-day labels spanning `fold.train_end` are masked out (`0` unmasked `label_end_time > fold.train_end` leaks).
    - In **`N3..N6`** (`lines 2513-2519`), `tr_df` requires `(run_time <= fold.train_end) & (max_label_end <= fold.train_end)`. In every fold, `10` (`N3`), `14` (`N4`), `5` (`N5`), and `7` (`N6`) trailing multi-day forward return rows spanning `fold.train_end` are excluded (`0` `label_end_time > fold.train_end` leaks).
  - **Per-Fold Weight & Scaler Reset:**
    - `N2` instantiates a fresh `N2MarketDeciderModel(config=n2_cfg)` inside each fold loop (`line 2241`) and deletes it immediately after scoring (`line 2266`).
    - `N3..N6` snapshot initial untrained LoRA weights once before any training (`_snapshot_initial_adapter_states`, `line 2394`), restore those exact initial LoRA tensors and instantiate a brand-new `NewsTaskAdapterHead` (resetting head weights and `macro_mean`/`macro_std` buffers) prior to every fold via `_reset_n3_n6_adapter_and_head` (`line 2524`), and fit `model._fit_macro_scaler` (`line 1409`) strictly on that fold's training macro observations while keeping the shared 4-bit NF4 `Qwen/Qwen3-8B` base frozen.

---

## 2. OOF & Baseline Parquet + XNYS Purge-Gap Audit

Every candidate OOF Parquet (`data/scores/oof/{N2..N6}_oof.parquet`) and baseline OOF Parquet (`data/scores/baselines/{N2..N6}_baseline_oof.parquet`) passed `validate_oof_scores(..., enforce_oof_gap=True, allow_live=False, require_unique_keys=True)` and exact Parquet footer row-count verification (`footer_total_rows == presealed_rows`, confirming **`0` sealed rows** exist in any file):

| File | Total Rows | Sealed Rows | `max(run_time)` | `max(trained_through)` | NaN / Inf | Value Range | `[0, 1]` | Dup Keys (`4k` / `5k`) | Min XNYS Gap | `missing_flag=0` / `1` |
| --- | ---: | ---: | --- | --- | :---: | --- | :---: | :---: | ---: | ---: |
| `oof/N2_oof.parquet` | 9,178 | **0** | `2026-06-11T00:00:01+00:00` | `2025-12-15T00:00:01+00:00` | `0 / 0` | `[0.2846, 0.8470]` | **Yes** | `0 / 0` | **11** | `8,292 / 886` |
| `oof/N3_oof.parquet` | 1,870 | **0** | `2026-06-10T20:00:01+00:00` | `2025-12-15T21:00:01+00:00` | `0 / 0` | `[-1.2031, +1.1250]` | n/a | `0 / 0` | **11** | `1,831 / 39` |
| `oof/N4_oof.parquet` | 2,719 | **0** | `2026-06-11T00:00:01+00:00` | `2025-12-15T00:00:01+00:00` | `0 / 0` | `[-0.2930, +0.2812]` | n/a | `0 / 0` | **11** | `0 / 2,719` |
| `oof/N5_oof.parquet` | 20,570 | **0** | `2026-06-10T20:00:01+00:00` | `2025-12-15T21:00:01+00:00` | `0 / 0` | `[-0.1494, +0.1001]` | n/a | `0 / 0` | **11** | `20,141 / 429` |
| `oof/N6_oof.parquet` | 35,347 | **0** | `2026-06-11T00:00:01+00:00` | `2025-12-15T00:00:01+00:00` | `0 / 0` | `[-0.1973, +0.3066]` | n/a | `0 / 0` | **11** | `0 / 35,347` |
| `baselines/N2_baseline_oof.parquet` | 9,178 | **0** | `2026-06-11T00:00:01+00:00` | `2025-12-15T00:00:01+00:00` | `0 / 0` | `[1.0000, 1.0000]` | **Yes** | `0 / 0` | **11** | `9,178 / 0` |
| `baselines/N3_baseline_oof.parquet` | 1,870 | **0** | `2026-06-10T20:00:01+00:00` | `2025-12-15T21:00:01+00:00` | `0 / 0` | `[-0.1714, +0.2667]` | n/a | `0 / 0` | **11** | `1,848 / 22` |
| `baselines/N4_baseline_oof.parquet` | 2,719 | **0** | `2026-06-11T00:00:01+00:00` | `2025-12-15T00:00:01+00:00` | `0 / 0` | `[-0.9231, +0.5000]` | n/a | `0 / 0` | **11** | `625 / 2,094` |
| `baselines/N5_baseline_oof.parquet` | 20,570 | **0** | `2026-06-10T20:00:01+00:00` | `2025-12-15T21:00:01+00:00` | `0 / 0` | `[-0.0034, +0.0053]` | n/a | `0 / 0` | **11** | `20,320 / 250` |
| `baselines/N6_baseline_oof.parquet` | 35,347 | **0** | `2026-06-11T00:00:01+00:00` | `2025-12-15T00:00:01+00:00` | `0 / 0` | `[-0.0369, +0.0333]` | n/a | `0 / 0` | **11** | `8,085 / 27,262` |

---

## 3. 5-Seed Shuffled-Label Null Check & Pretrained-Cutoff Redaction Memorization Audit

### 3.1 5-Seed Shuffled-Label Null Check (`seeds = [42, 101, 202, 303, 404]`)
Permuting pre-sealed realized targets across 5 independent RNG seeds collapses predictive rank correlation and Brier skill to statistical white noise (`|z| < 0.9` vs `0`) across `N2`, `N3`, and `N5`:

| Model | Eval Rows (`N`) | Real Spearman IC (`z`) | 5-Seed Shuffled Mean IC (`z`) | Theoretical `1σ` Null SE | Real Primary Skill | 5-Seed Shuffled Primary Skill | Null Collapse |
| --- | ---: | ---: | ---: | ---: | --- | --- | :---: |
| `N2` | 4,589 | **`+0.329222`** (`+22.29σ`) | **`+0.004248`** (`+0.29σ`) | `±0.014767` | `Brier = 0.2124` (`BSS = +0.1329`) | `Brier = 0.2744` (`BSS = -0.1200`) | **PASS** |
| `N3` | 1,831 | **`+0.074245`** (`+3.17σ`) | **`+0.020595`** (`+0.88σ`) | `±0.023389` | `RMSE = 1.1937` | `RMSE = 1.2442` (`+0.0504` worse) | **PASS** |
| `N5` | 20,141 | **`-0.006484`** (`-0.92σ`) | **`-0.001790`** (`-0.25σ`) | `±0.007047` | `RMSE = 0.0342` (`FALLBACK`) | `RMSE = 0.0341` (`mean_run_ic = -0.0049`) | **PASS** |

### 3.2 Pretrained-Cutoff Redaction Memorization Audit (`<= 2024-12-31`) & Forensic Analysis of `N3` `DirAcc ~ 0.70`
- **`memorization_suspect == False` on all 4 LLM adapters (`N3, N4, N5, N6`):**
  - On `N3_y2024` (`val = 2024-01-02 .. 2024-12-31`, `n = 246`, fully inside Qwen3-8B's pretraining window), masking every company/ticker identifier to `[ENTITY]` and every calendar date/month/quarter/year to `[DATE]` yields **`DirAcc = 0.691057` redacted vs `0.691057` unredacted (`gap = 0.000000`)**, `RMSE = 1.0743` redacted vs `1.0671` unredacted (`+0.0072`), and `Spearman IC = +0.0583` redacted vs `+0.0666` unredacted.
  - On `N5_y2024` (`n = 2,706`), redacted `RMSE = 0.0244` vs `0.0245` unredacted (`DirAcc = 0.5289` vs `0.5096`, `gap = -0.0193`).
- **Why `N3` had `DirAcc ~ 0.70` in `2020` (`0.7078`), `2021` (`0.7040`), and `2024` (`0.6911`) (`OBS-NEWS-01`, Zero Leak):**
  - In bull-market years `2020`, `2021`, and `2024`, realized SPY 10-trading-day forward Sharpe (`equity_risk_10d_sharpe`) was positive on **`70.78%`**, **`70.40%`**, and **`69.92%`** of sessions respectively. Because `N3` calibrates its regression head bias to the positive causal training mean `E[y_train] > 0`, `N3` predicts `y_pred > 0` on `100.0%` (`2020`), `100.0%` (`2021`), and `99.19%` (`2024`) of days — matching an **always-positive dummy (`0.7078`, `0.7040`, `0.6992`)** while rank correlation stays modest (`IC = +0.0646, -0.0756, +0.0666`).
  - Conversely, in `2019` (trained on the 96-sample tail ending `2018-12-13` during the Q4 2018 selloff), `N3` predicted `y_pred < 0` on `100%` of 2019 sessions, yielding `DirAcc = 0.2531 = 1 - 0.7469`.
  - Better unconditional level calibration (`y_pred_mean ~ +0.35..+0.79` vs near-zero `LexiconSentimentBaseline`) also explains why `N3` beat `LexiconSentimentBaseline` on `rmse` in `5/8` years (`2020, 2021, 2023, 2024, 2025`).

### 3.3 Forensic Note on `N4` & `N6` `missing_flag = 1` (`OBS-NEWS-02`, Zero Leak)
- Pre-sealed `data/clean/articles.parquet` (`196,113` rows) contains `alpaca_news` (`104,388`), `sec_edgar_8k` (`91,638`), and `fed_fomc` (`87`). Because `configs/models/n3_n6.yaml` lists `macro_article_sources: [fed, gdelt]` (rather than `fed_fomc`) and `alpaca_news` tags crypto-linked equities (`COIN`, `MSTR`, `BTCW`) rather than `/USD` pairs, `filter_market_articles(..., market="crypto")` returned `0` pre-sealed crypto articles (`all_articles_missing = True`).
- As designed, `_score_n3_n6_from_packed` emitted `missing_flag = 1` across `N4_oof.parquet` (`2,719` rows) and `N6_oof.parquet` (`35,347` rows), and `evaluate_keep_decision` assigned **`FALLBACK_TO_BASELINE`** (`0/0` active years) to both `N4` and `N6`, ensuring Stage 4+ (`--use-kept-or-baseline`) cleanly substitutes `N4_baseline_oof.parquet` and `N6_baseline_oof.parquet`.

---

## 4. CPU Checkpoint Audit (`models/wave3/N2` & `models/wave3/n3_n6`)

- **`models/wave3/N2` (`N2MarketDeciderModel.load` on CPU):**
  - `mode = "hf"` (`answerdotai/ModernBERT-base` + hierarchical cross-article causal Transformer, `149,399,043` parameters), `trained_through = 2026-06-11T20:00:00+00:00` (`== usable_end < 2026-06-28T00:00:00Z`).
  - `100%` finite CPU parameters (`0` NaN/Inf), local tokenizer saved under `models/wave3/N2/tokenizer/`, live CPU dry-run `predict()` at `usable_end` emits valid `[0, 1]` probabilities, and retroactive `run_time < trained_through` raises `ContractViolationError`.
- **`models/wave3/n3_n6` (CPU Metadata & Adapter Tensor Inspection — Zero GPU Load):**
  - `metadata.json`: `mode = "hf_4bit"`, `hf_backbone = "Qwen/Qwen3-8B"`, `model_ids = ["N3", "N4", "N5", "N6"]`.
  - `adapters/{N3,N4,N5,N6}.pt` loaded via `torch.load(..., map_location="cpu", weights_only=True)`:
    - Every adapter records `trained_through = 2026-06-11T20:00:00+00:00` (`< 2026-06-28T00:00:00Z`).
    - Every adapter contains `504` LoRA tensors (`43,646,976` params) + `17` head/scaler tensors (`1,139,217 .. 1,142,313` params) with **`100%` finite values (`0` NaN/Inf)** (`252/252` trained nonzero `lora_B` matrices on `N3` and `N5`; `0/252` on `N4` and `N6` per `OBS-NEWS-02` with finite trained head & macro scaler buffers).
