# Wave 3 Stage 2 Independent Leak Audit — News Lane (`N2, N3, N4, N5, N6` — `EXP-034`)

- **Audit Verdict:** **`PASS`** (0 data, vintage, forward-label boundary, inner-split/shrinkage, XNYS purge-gap, or sealed-period leaks detected; all three `KEEP` LLMs `N3, N4, N5` pass the `<= 2024-12-31` redaction memorization audit with `memorization_suspect == False`, while `N6` with `memorization_suspect == True` and `4/8` years won is cleanly rejected to `FALLBACK_TO_BASELINE`)
- **Auditor Execution Mode:** Strictly read-only & CPU-only (`os.environ["CUDA_VISIBLE_DEVICES"] = "-1"`, `torch.cuda.is_available() == False`); zero sealed rows (`>= 2026-06-28T00:00:00Z`) opened or scanned.
- **Sealed Holdout Cutoff:** `2026-06-28T00:00:00Z` | **Pre-Sealed Usable End:** `2026-06-11T20:00:00+00:00` (10 XNYS sessions prior)

## Official Keep / Fallback Summary (`EXP-034`)

| Model | Role | Target Label | Baseline Comparator | Eval Rows (`N`) | Primary Metric | Model Overall | Baseline Overall | Years Won / Compared | Leak Alarm | Mem. Suspect | Authoritative Decision |
| --- | --- | --- | --- | ---: | --- | ---: | ---: | :---: | :---: | :---: | --- |
| `N2` | Market Decider | `n2_equities_switch+n2_crypto_switch` | `n2_always_both` | `4,589` | `brier_score` | `0.2124` | `0.4291` | `8/8` | `False` | n/a | **`KEEP`** |
| `N3` | Equity Risk LLM | `equity_risk_10d_sharpe` (`10d`) | `n3_n6_lexicon_sentiment` | `1,831` | `rmse` | `1.1058` | `1.1639` | `7/8` | `False` | `False` | **`KEEP`** |
| `N4` | Crypto Risk LLM | `crypto_alt_rel_14d` (`14d`) | `n3_n6_lexicon_sentiment` | `935` | `rmse` | `0.1442` | `0.2357` | `7/8` | `False` | `False` | **`KEEP`** |
| `N5` | Sector Increase LLM | `raw_5d_return` (`5d`) | `n3_n6_lexicon_sentiment` | `20,141` | `rmse` | `0.03095` | `0.03114` | `8/8` | `False` | `False` | **`KEEP`** |
| `N6` | Coin Increase LLM | `raw_7d_return` (`7d`) | `n3_n6_lexicon_sentiment` | `11,146` | `rmse` | `0.18459` | `0.18493` | `4/8` | `False` | `True` | **`FALLBACK_TO_BASELINE`** |

---

## 1. Code & Causality Audit (`src/training/wave3_stage2_3.py` & `src/models/n3_n6/`)

### 1.1 Hard Training Gate (`require_data_gate()`)
- **Verified (`PASS`):** AST inspection confirms `require_data_gate(gate_path=...)` is enforced before any real-data training or 4-bit LLM load at:
  - `main()` (`src/training/wave3_stage2_3.py:5516`)
  - `run_news_lane()` (`src/training/wave3_stage2_3.py:2281`)
  - `_fit_n2_minibatched()` (`src/training/wave3_stage2_3.py:1167`)
  - `_fit_n3_n6_minibatched()` (`src/training/wave3_stage2_3.py:1469`)
  - `load_hf_4bit_backbone()` (`src/models/n3_n6/backbone.py:384`) & `HF4BitLoRABackbone.__init__()` (`src/models/n3_n6/backbone.py:399`)

### 1.2 Hard Sealed Holdout Pushdown (`< 2026-06-28T00:00:00Z`) & PIT Joins
- **Verified (`PASS`):** Every table loader pushes `< 2026-06-28T00:00:00Z` directly into DuckDB SQL `WHERE` predicates and enforces `assert_strictly_presealed(...)`:
  - `load_presealed_articles` (`lines 212-233`): `WHERE known_time < ? AND published_time < ?` (`196,113` total pre-sealed articles; `196,035` equity-filtered; `1,703` crypto-filtered across `sec_edgar_8k=907`, `alpaca_news=709`, and `fed_fomc=87`, resolving `EXP-033` `OBS-NEWS-02`).
  - `load_presealed_series` (`lines 236-275`): `WHERE known_time < ? AND event_time < ?`, joined via `asof_join_series(..., first_published_only=True)` (`known_time <= run_time`, initial release vintage only).
  - `load_presealed_labels` (`lines 278-310`): `WHERE run_time < ? AND label_end_time < ?`.
  - `load_presealed_oof_scores` (`lines 313-344`): `WHERE run_time < ? AND trained_through < ?`, with PIT score lookups requiring BOTH `score.run_time <= query_rt` AND `score.trained_through <= query_rt`.

### 1.3 Walk-Forward Fold Causality, Purged Inner Shrinkage & Per-Fold Weight Reset
- **Verified (`PASS`):** Across all `8` expanding walk-forward folds (`y2019 .. y2026`) for `N2, N3, N4, N5, N6`:
  - **Outer Forward-Label Boundary Purging:** `N2` masks trailing `5d` equity and `7d` crypto labels where `label_end_time > fold.train_end`; `N3..N6` filter training rows to `(run_time <= fold.train_end) & (max_label_end <= fold.train_end)` (`10d`, `14d`, `5d`, `7d` forward horizons excluded from crossing `fold.train_end`).
  - **Chronological Purged Inner Split & Causal Linear Shrinkage (`EXP-034`):** Inside each fold's `<= fold.train_end` slice, `_split_purged_inner_train_val` enforces a `10`-XNYS-session / `14`-calendar-day purge gap (requiring `inner_train` `label_end_times <= inner_val_start`), fits `_fit_macro_scaler` and `_fit_target_scaler_and_winsorize(..., winsor_z=4.0)` strictly on `inner_train`, optimizes standardized Huber loss (`delta=1.0`), selects `best_epoch` on `inner_val` raw RMSE, and fits causal ridge shrinkage (`_fit_causal_inner_val_shrinkage`, `ridge_l2=0.5`, `prior_w=0.35` on scalar `N3`/`N4` and `0.0` on cross-sectional `N5`/`N6`) strictly on `inner_val`.
  - **Per-Fold Weight & Buffer Reset:** `N2` instantiates a fresh `N2MarketDeciderModel` per fold; `N3..N6` snapshot initial untrained LoRA weights once (`_snapshot_initial_adapter_states`) and restore exact initial LoRA tensors plus a brand-new `NewsTaskAdapterHead` before every fold, before each redaction-audit fit, and before the final pre-sealed live fit (`_reset_n3_n6_adapter_and_head`).

---

## 2. OOF & Baseline Parquet + XNYS Purge-Gap Audit

Every candidate OOF Parquet (`data/scores/oof/{N2..N6}_oof.parquet`) and baseline OOF Parquet (`data/scores/baselines/{N2..N6}_baseline_oof.parquet`) passed `validate_oof_scores(..., enforce_oof_gap=True, allow_live=False, require_unique_keys=True)` and exact Parquet footer row-count verification (`footer_rows == presealed_rows`, confirming **`0` sealed rows** exist in any file):

| File | Total Rows | Sealed Rows | `max(run_time)` | `max(trained_through)` | NaN / Inf | Value Range | `[0, 1]` | Dup Keys (`4k` / `5k`) | Min XNYS Gap | `missing_flag=0` / `1` |
| --- | ---: | ---: | --- | --- | :---: | --- | :---: | :---: | ---: | ---: |
| `oof/N2_oof.parquet` | 9,178 | **0** | `2026-06-11T00:00:01+00:00` | `2025-12-15T00:00:01+00:00` | `0 / 0` | `[0.284576, 0.846958]` | **Yes** | `0 / 0` | **11** | `8,292 / 886` |
| `oof/N3_oof.parquet` | 1,870 | **0** | `2026-06-10T20:00:01+00:00` | `2025-12-15T21:00:01+00:00` | `0 / 0` | `[+0.142578, +0.208984]` | n/a | `0 / 0` | **11** | `1,831 / 39` |
| `oof/N4_oof.parquet` | 2,719 | **0** | `2026-06-11T00:00:01+00:00` | `2025-12-15T00:00:01+00:00` | `0 / 0` | `[-0.018673, +0.009521]` | n/a | `0 / 0` | **11** | `935 / 1,784` |
| `oof/N5_oof.parquet` | 20,570 | **0** | `2026-06-10T20:00:01+00:00` | `2025-12-15T21:00:01+00:00` | `0 / 0` | `[-0.000113, +0.000317]` | n/a | `0 / 0` | **11** | `20,141 / 429` |
| `oof/N6_oof.parquet` | 35,347 | **0** | `2026-06-11T00:00:01+00:00` | `2025-12-15T00:00:01+00:00` | `0 / 0` | `[-0.020264, +0.026245]` | n/a | `0 / 0` | **11** | `12,155 / 23,192` |
| `baselines/N2_baseline_oof.parquet` | 9,178 | **0** | `2026-06-11T00:00:01+00:00` | `2025-12-15T00:00:01+00:00` | `0 / 0` | `[1.000000, 1.000000]` | **Yes** | `0 / 0` | **11** | `9,178 / 0` |
| `baselines/N3_baseline_oof.parquet` | 1,870 | **0** | `2026-06-10T20:00:01+00:00` | `2025-12-15T21:00:01+00:00` | `0 / 0` | `[-0.100306, +0.133532]` | n/a | `0 / 0` | **11** | `1,831 / 39` |
| `baselines/N4_baseline_oof.parquet` | 2,719 | **0** | `2026-06-11T00:00:01+00:00` | `2025-12-15T00:00:01+00:00` | `0 / 0` | `[-0.923077, +0.500000]` | n/a | `0 / 0` | **11** | `935 / 1,784` |
| `baselines/N5_baseline_oof.parquet` | 20,570 | **0** | `2026-06-10T20:00:01+00:00` | `2025-12-15T21:00:01+00:00` | `0 / 0` | `[-0.018462, +0.010000]` | n/a | `0 / 0` | **11** | `20,141 / 429` |
| `baselines/N6_baseline_oof.parquet` | 35,347 | **0** | `2026-06-11T00:00:01+00:00` | `2025-12-15T00:00:01+00:00` | `0 / 0` | `[-0.036923, +0.033333]` | n/a | `0 / 0` | **11** | `12,155 / 23,192` |

*(On `N6_oof` and `N6_baseline_oof`, `12,155` active `missing_flag == 0` predictions join `11,146` realized pre-sealed `raw_7d_return` coin labels because later-listed altcoins have no pre-listing labels prior to their inception dates; on `N4_oof` and `N4_baseline_oof`, all `935` active `missing_flag == 0` predictions join `935` realized `BTC/USD` `crypto_alt_rel_14d` labels.)*

---

## 3. 5-Seed Shuffled-Label Null Check & Pretrained-Cutoff Redaction Memorization Audit

### 3.1 5-Seed Shuffled-Label Null Check (`seeds = [42, 101, 202, 303, 404]`)
Permuting pre-sealed (`< 2026-06-28T00:00:00Z`) realized targets across 5 independent RNG seeds collapses predictive rank correlation and Brier skill to statistical white noise (`|z| <= 0.29` vs `0`) across all 5 models (`N2, N3, N4, N5, N6`):

| Model | Eval Rows (`N`) | Real Spearman IC | 5-Seed Shuffled Mean IC (`z`) | Theoretical `1σ` Null SE | Real Primary Skill | 5-Seed Shuffled Primary Skill | Null Collapse |
| --- | ---: | ---: | ---: | ---: | --- | --- | :---: |
| `N2` | 4,589 | `+0.329222` | **`+0.004248`** (`+0.29σ`) | `±0.014763` | `Brier = 0.2124` (`BSS = +0.1329`) | `Brier = 0.2744` (`BSS = -0.1200`) | **PASS** |
| `N3` | 1,831 | `-0.090240` | **`+0.004297`** (`+0.18σ`) | `±0.023376` | `RMSE = 1.1058` | `RMSE = 1.1050` | **PASS** |
| `N4` | 935 | `-0.084612` | **`+0.005864`** (`+0.18σ`) | `±0.032721` | `RMSE = 0.1442` | `RMSE = 0.1439` | **PASS** |
| `N5` | 20,141 | `-0.016885` | **`+0.000963`** (`+0.14σ`) | `±0.007046` | `RMSE = 0.03095` | `RMSE = 0.03095` (`mean_run_ic = +0.0005`) | **PASS** |
| `N6` | 11,146 | `-0.023888` | **`+0.002652`** (`+0.28σ`) | `±0.009472` | `RMSE = 0.18459` (`FALLBACK`) | `RMSE = 0.18461` (`mean_run_ic = +0.0058`) | **PASS** |

### 3.2 Pretrained-Cutoff Redaction Memorization Audit (`<= 2024-12-31`)
Verified `reports/W3_stage2_news.json` `memorization_audit` (`N3_y2024` for equities, `N2_y2024` for crypto, inside Qwen3-8B's `<= 2024-12-31` pretraining cutoff):

| Model | Audit Fold | Unredacted `N` / Redacted `N` | Unredacted RMSE | Redacted RMSE | RMSE Gap (`Red - Unred`) | Unredacted DirAcc | Redacted DirAcc | DirAcc Gap (`Unred - Red`) | `memorization_suspect` | Final Decision |
| --- | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | --- |
| `N3` | `N3_y2024` | `246 / 246` | `1.1449` | `1.1449` | `+0.0000` | `0.6992` | `0.6992` | `+0.0000` | **`False`** | **`KEEP`** (`7/8` yrs) |
| `N4` | `N2_y2024` | `159 / 35` | `0.1277` | `0.0770` | `-0.0506` | `0.4340` | `0.4857` | `-0.0518` | **`False`** | **`KEEP`** (`7/8` yrs) |
| `N5` | `N3_y2024` | `2,706 / 2,706` | `0.02239` | `0.02239` | `+0.0000` | `0.4383` | `0.4047` | `+0.0335` | **`False`** | **`KEEP`** (`8/8` yrs) |
| `N6` | `N2_y2024` | `2,067 / 455` | `0.1316` | `0.1309` | `-0.0008` | `0.5472` | `0.4667` | `+0.0805` | **`True`** | **`FALLBACK_TO_BASELINE`** (`4/8` yrs) |

- All three **`KEEP`** LLM adapters (`N3`, `N4`, `N5`) have **`memorization_suspect == False`** (`DirAcc` gap `<= +0.0335`, well below the `+0.08` threshold).
- `N6` exhibited a `+0.0805` directional accuracy drop on symbol-redacted 2024 crypto prompts (`memorization_suspect == True`) and won only `4/8` years on `rmse`, so `N6` is **`FALLBACK_TO_BASELINE`**.

---

## 4. CPU Checkpoint, Adapter & Head Tensor Integrity (`models/wave3/N2` & `models/wave3/n3_n6`)

- **`models/wave3/N2` (`N2MarketDeciderModel.load` on CPU):**
  - `mode = "hf"` (`answerdotai/ModernBERT-base` + hierarchical cross-article causal Transformer, `149,399,043` parameters), `trained_through = 2026-06-11T20:00:00+00:00` (`== usable_end < 2026-06-28T00:00:00Z`).
  - `100%` finite CPU parameters (`0` NaN/Inf), live CPU dry-run `score_n2()` at `usable_end` emits valid `[0, 1]` probabilities, and retroactive `run_time < trained_through` raises `ContractViolationError`.
- **`models/wave3/n3_n6` (CPU Metadata, Adapter & Head Buffer Inspection — Zero GPU Load):**
  - `metadata.json`: `mode = "hf_4bit"`, `hf_backbone = "Qwen/Qwen3-8B"`, `model_ids = ["N3", "N4", "N5", "N6"]`, every adapter `trained_through = 2026-06-11T20:00:00+00:00` (`< 2026-06-28T00:00:00Z`).
  - `adapters/{N3,N4,N5,N6}.pt` (bundling `adapter_state` + `head_state` per `save_shared_n3_n6`) loaded via `torch.load(..., map_location="cpu", weights_only=True)`:

| Adapter | `trained_through` | LoRA Params (`504` tensors) | Nonzero `lora_B` | `lora_B` L2 Norm `[min, max]` | Head State (`21` tensors) | Finite `target_mean / std` | Finite `output_alpha / bias` | All Tensors Finite |
| --- | --- | ---: | :---: | --- | ---: | :---: | :---: | :---: |
| `N3` | `2026-06-11T20:00:00+00:00` | `43,646,976` | **`252/252`** | `[0.1178, 0.7550]` | `1,139,221` | `0.4733 / 1.0682` | `0.0105 / +0.1545` | **100% (`0` NaN/Inf)** |
| `N4` | `2026-06-11T20:00:00+00:00` | `43,646,976` | **`252/252`** | `[0.1153, 0.4999]` | `1,139,221` | `0.0118 / 0.1547` | `0.0003 / +0.0012` | **100% (`0` NaN/Inf)** |
| `N5` | `2026-06-11T20:00:00+00:00` | `43,646,976` | **`252/252`** | `[0.1048, 0.5197]` | `1,141,841` | `mean 0.0026 / 0.0287` (`11d`) | `mean 0.0009 / -6e-6` (`11d`) | **100% (`0` NaN/Inf)** |
| `N6` | `2026-06-11T20:00:00+00:00` | `43,646,976` | **`252/252`** | `[0.1085, 0.5419]` | `1,142,365` | `mean 0.0137 / 0.1865` (`13d`) | `mean 0.0015 / -1.7e-5` (`13d`) | **100% (`0` NaN/Inf)** |
