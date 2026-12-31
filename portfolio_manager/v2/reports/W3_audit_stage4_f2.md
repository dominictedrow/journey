# Wave 3 Stage 4 Independent Leak Audit — `F2` (`SAC` Continuous Investment Sizing RL, `EXP-034` Retrain)

- **Audit Verdict:** **`PASS`** (0 lookahead, next-bar-open, episode-end `close_open_at_end`, purged inner-validation bleed, fold-bleed, XNYS purge-gap, simulator-divergence, or sealed-period leaks detected)
- **Authoritative Model Decision:** **`FALLBACK_TO_BASELINE`** (`F2` beat `EqualSizeBaseline` / `f2_equal_size` on annualized net `sharpe` after costs in only **`1 / 5`** OOF years — `2024` (`+0.0812` Sharpe delta, `+6.09%` drawdown improvement) — losing `2022`, `2023`, `2025`, and `2026-H1` where `f2_equal_size` returned `+5.03%`, `+16.41%`, `+10.67%`, and `+3.29%` net of costs with `leak_alarm = False`; `collect_keep_decisions(REPORTS_DIR)['F2'] == 'FALLBACK_TO_BASELINE'`)
- **Cold-Start Bug Elimination (`EXP-034` vs `EXP-033`):** Retraining on the 6-year `F1_oof.parquet` (`3,847,504` rows starting `2021-01-01T00:00:01+00:00`) supplied **`1,310` `F1`-populated training snapshots** to `F2_y2022` (vs `0` `F1`-populated steps in `EXP-033`), producing **`1,332` OOF validation trades** on `F2_y2022` (`$98,589.70` end NAV vs `$73,552.36` in `EXP-033`).
- **Auditor Execution Mode:** Strictly read-only on code/data/models & CPU-only (`os.environ['CUDA_VISIBLE_DEVICES'] = '-1'`, `torch.cuda.is_available() == False`); zero sealed rows (`>= 2026-06-28T00:00:00Z`) opened or scanned.
- **Sealed Holdout Cutoff:** `2026-06-28T00:00:00Z` | **Pre-Sealed Usable End:** `2026-06-11T20:00:00+00:00` (10 XNYS sessions prior)

---

## Official Keep / Fallback Summary

| Model | Role | Algorithm / Params | Baseline Comparator | Primary Metric | Years Won / Compared | Leak Alarm | Authoritative Decision | Selected OOF / Policy |
| --- | --- | --- | --- | --- | :---: | :---: | --- | --- |
| `F2` | Continuous Investment Sizing RL | Pure PyTorch `SAC` w/ Equal-Size Residual Anchor (`345,623` trainable params; `obs_dim=174`, `act_dim=10`) | `f2_equal_size` (`EqualSizeBaseline`) | Annualized Net `sharpe` (after spread, slippage, commission & borrow costs) | **`1/5`** (`2024`) | `False` | **`FALLBACK_TO_BASELINE`** | `data/scores/baselines/F2_baseline_oof.parquet` (`EqualSizeBaseline`) |

### Year-by-Year Net Sharpe & Net Return After Costs (`F2` vs `f2_equal_size`, `$100,000` Reset per Fold)

| Year | Val Steps | `F2` Trades | Baseline Trades | `F2` Net Sharpe | Baseline Net Sharpe | Sharpe Delta | `F2` Net Return | Baseline Net Return | Return Delta | Winner | Leak Alarm |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| 2022 | 1,368 | 1,332 | 1,326 | `+0.0051` | **`+0.1361`** | `-0.1310` | `-1.41%` | **`+5.03%`** | `-6.44%` | `baseline` | `False` |
| 2023 | 1,366 | 1,010 | 971 | `+0.1840` | **`+0.3989`** | `-0.2149` | `+4.96%` | **`+16.41%`** | `-11.45%` | `baseline` | `False` |
| 2024 | 1,371 | 1,030 | 1,027 | **`-0.8250`** | `-0.9062` | **`+0.0812`** | **`-20.39%`** | `-26.48%` | **`+6.09%`** | **`model`** | `False` |
| 2025 | 1,368 | 845 | 855 | `+0.1098` | **`+0.2853`** | `-0.1755` | `+3.30%` | **`+10.67%`** | `-7.37%` | `baseline` | `False` |
| 2026 | 604 | 509 | 483 | `-0.0683` | **`+0.2444`** | `-0.3127` | `-1.07%` | **`+3.29%`** | `-4.36%` | `baseline` | `False` |

---

## 1. Sealed Holdout, Upstream Routing & Walk-Forward Fold Causality Audit

### 1.1 Sealed Holdout (`< 2026-06-28T00:00:00Z`) & 16-Model Upstream Routing
- **Verified (`PASS`):**
  - `require_data_gate(gate_path=...)` is enforced at `run_stage_4_f2()` (`src/training/wave3_stage4_6.py:2914`) and `BaseV2Model.fit()` (`contracts/model_base.py:49`).
  - **Pre-Indexed Causal Extractor Self-Test (`PASS`):** Verified across 4 stratified timestamps (`2019-01-01T00:00:01+00:00`, `2021-01-01T00:00:01+00:00`, `2023-09-21T17:30:01+00:00`, `2026-06-11T17:30:01+00:00`) with **`max_abs_diff = 0.0`**.
  - **All 16 Upstream OOF Parquets (`--use-kept-or-baseline`):** Loaded via DuckDB pushdown `WHERE run_time < '2026-06-28T00:00:00Z' AND trained_through < '2026-06-28T00:00:00Z'` (`oof/{N1,N2,N3,N4,N5,P1,P3,P5,X2,X3,F1}_oof.parquet` and `baselines/{N6,P2,P4,X1,X4}_baseline_oof.parquet`). Independent Parquet footer inspection confirmed **`footer_rows == presealed_rows` (`0` sealed rows)** and **`min_xnys_gap >= 10`** (`21` on `X1`, `10` on `F1_oof.parquet` across `3,847,504` rows starting `2021-01-01T00:00:01+00:00`) across all 16 files.

### 1.2 Walk-Forward Folds, Purged Inner Validation & Cold-Start Elimination
- **Verified (`PASS`):**
  - Every fold instantiates a fresh `F2InvestmentAmountModel` and fresh `ReplayBuffer`, requiring `>= 180` `F1`-populated training snapshots (`min_f1_populated_train_steps = 180`, never falling back to `f1_missing=1` cold-start snapshots).
  - Purged inner validation (`split_purged_inner_f2_snapshots`: `val_frac=0.20`, `min_snaps=220`, `purge_sessions=14`) strictly caps inner-train bars and explicit entry opens at `<= inner_tr_cut` and inner-val bars/opens at `<= fold.train_end` while selecting checkpoint fraction (`[0.25, 0.50, 0.75, 1.0]`) and equal-size anchor `blend_alpha` (`[1.0, 0.7, 0.4, 0.15]`).
  - All 5 outer walk-forward folds maintain **`min_xnys_gap = 10`** (`>= 10` required XNYS sessions) between `trained_through` (`train_end`) and `val_start`:

| Fold | `train_steps` | `val_steps` | `train_end` (`trained_through`) | `val_start` .. `val_end` | XNYS Gap | `blend_alpha` (`ckpt_step`) | `F2` Trades | Baseline Trades | `F2` End NAV | Baseline End NAV |
| --- | ---: | ---: | --- | --- | ---: | :---: | ---: | ---: | ---: | ---: |
| `F2_y2022` | 1,310 | 1,368 | `2021-12-15T18:30:01+00:00` | `2022-01-01T00:00:01+00:00` .. `2022-12-31T00:00:01+00:00` | **10** | `1.00` (`18,340`) | **1,332** | 1,326 | `$98,589.70` | `$105,033.13` |
| `F2_y2023` | 2,682 | 1,366 | `2022-12-15T18:30:01+00:00` | `2023-01-01T00:00:01+00:00` .. `2023-12-31T00:00:01+00:00` | **10** | `1.00` (`25,000`) | 1,010 | 971 | `$104,959.78` | `$116,410.48` |
| `F2_y2024` | 4,047 | 1,371 | `2023-12-14T18:30:01+00:00` | `2024-01-01T00:00:01+00:00` .. `2024-12-31T22:00:01+00:00` | **10** | `0.15` (`50,000`) | 1,030 | 1,027 | `$79,607.70` | `$73,515.90` |
| `F2_y2025` | 5,414 | 1,368 | `2024-12-13T18:30:01+00:00` | `2025-01-01T00:00:01+00:00` .. `2025-12-31T22:00:01+00:00` | **10** | `1.00` (`25,000`) | 845 | 855 | `$103,300.72` | `$110,669.49` |
| `F2_y2026` | 6,784 | 604 | `2025-12-15T18:30:01+00:00` | `2026-01-01T00:00:01+00:00` .. `2026-06-11T17:30:01+00:00` | **10** | `0.40` (`12,500`) | 509 | 483 | `$98,928.65` | `$103,289.23` |

---

## 2. OOF & Baseline Parquet Footer + Schema Integrity Audit

Both `F2_oof.parquet` and `F2_baseline_oof.parquet` passed `validate_oof_scores(..., enforce_oof_gap=True, allow_live=False)` on CPU and Parquet footer metadata verification (`footer_rows == presealed_rows` -> **`0` sealed rows**):

| File | Footer Rows | Pre-Sealed Rows | Sealed Rows | `max(run_time)` | `max(trained_through)` | NaN / Inf | Crypto Neg Rows | `CASH` Neg Rows | Signed Equity Bounds | Dup Keys (`4k` / `5k`) | Min / Max XNYS Gap |
| --- | ---: | ---: | ---: | --- | --- | :---: | ---: | ---: | :---: | :---: | ---: |
| `oof/F2_oof.parquet` | `717,474` | `717,474` | **0** | `2026-06-11T17:30:01+00:00` | `2025-12-15T18:30:01+00:00` | `0 / 0` | **0** (`36,462` rows `>= $0`) | **0** (`6,077` rows `>= +$2,338.65`) | `[-$3,116.60, +$21,102.46]` | `0 / 0` | **10 / 261** |
| `baselines/F2_baseline_oof.parquet` | `711,397` | `711,397` | **0** | `2026-06-11T17:30:01+00:00` | `2025-12-15T18:30:01+00:00` | `0 / 0` | **0** (`36,462` rows `>= $0`) | `—` | `[-$4,604.52, +$10,000.00]` | `0 / 0` | **10 / 261** |

> **`target_dollars` Sign & Cap Verification:** Across all `717,474` `F2_oof.parquet` rows (`6,077` timestamps x `119` tradable assets + `6,077` `CASH` rows), **`0` negative `target_dollars`** occur on long-only crypto (`min = $0.00`, `max = $0.00`) or `CASH` (`min = +$2,338.65`, `max = +$129,736.04`), while signed equity `target_dollars` (`2,425` long rows, `2,596` short rows) respect the `<= 20%` single-long NAV cap and `>= -3%` single-short NAV cap.

---

## 3. CPU Checkpoint Reload & Authoritative Routing Verification (`models/wave3/F2`)

- **CPU Checkpoint Reload (`PASS`):** `F2InvestmentAmountModel.load(MODELS_DIR / "wave3" / "F2", device="cpu")` reloaded cleanly on CPU with `weights_only=True` (`metadata.json` + `weights.pt`, `0` pickle files):
  - `trained_through == 2026-06-11T20:00:00+00:00` (`< 2026-06-28T00:00:00Z`, exact match to `usable_end_utc`).
  - `345,623` trainable parameters (`574,489` total saved tensor elements including `target_critic`, learned entropy `alpha = 0.048858`), **`100%` finite** across actor, critic, target critic, and `log_alpha`.
  - `use_equal_size_anchor == True` and `blend_alpha == 1.0` (`in [0, 1]`).
  - Live CPU `predict(..., fold_id="live")` clamped bearish crypto (`F1 = -2.0`) to `$0.00`, blocked equity shorts when `cash = $1,000 < $2,000` (`min(value) = $0.00`), and raised `ContractViolationError` on retroactive `run_time < trained_through` (`2026-06-10T20:00:01+00:00 < 2026-06-11T20:00:00+00:00`).
- **Keep-Decision Routing (`PASS`):** `collect_keep_decisions(REPORTS_DIR)["F2"] == "FALLBACK_TO_BASELINE"`, routing downstream investment sizing to `EqualSizeBaseline` (`f2_equal_size` / `data/scores/baselines/F2_baseline_oof.parquet`).
