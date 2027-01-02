# START HERE

> Read this first every session, then read the newest handoff in `docs/handoffs/`.

---

## CURRENT CHECKPOINT: v51 / 2027-01-01 (Session 45 Complete, D-110 / `EXP-036` — `portfolio_manager/v2.1` (`1B+2B+3A`) Built, Audited & Wired for Fresh Forward Paper Validation `T6` on Isolated `PA3BRJ...`)

| | |
|---|---|
| **Phase** | **`portfolio_manager/v2.1` (`1B+2B+3A`) COMPLETE & `T6` FRESH FORWARD PAPER LIVE (`D-110` / `EXP-036`):** (1) **Root-Cause Fixes (`0` `contracts-v1` edits):** Fixed `F1` LambdaRank shift-invariance (`median -0.5696 -> 0.0`, `0%` zero-pick runs) via per-asset-class robust z-score calibration (**3A**); moved `F2` baseline from `5×20%` equal slots to a `10`-slot inverse-volatility diversified basket (`8%` max single-name cap, `10%` cash buffer, causal 20d realized vol) (**1B**); fixed the `O4` `0`-longs/`53,488`-shorts training bug via balanced long+short supervision + `3.2× TP / 1.8× SL` swing prior + hard `1.5×` daily-vol SL floor + pandas 3.x `ns` lookup fix (**2B**). (2) **Pre-Sealed Verification (`2022–2026-H1`, `< 2026-06-28`):** Stage 6 `O4` retrained in `28m58s` on `cuda:0` and swept **`3/3` `KEEP`** (`+13.1/+12.5/+68.3 bps` vs baseline; `52,464` long + `1,024` short OOF rows; median long SL `4.93%` / TP `9.15%`). Pre-sealed `T1`–`T4` jumped from `-22.38%` (`56.86%` MDD) to **`+0.72%` (`31.63%` MDD, `+23.1 pp` return, `-25.2 pp` MDD, `42.2%` win rate, `2022` bear `-28.98%` vs `-52.53%`, `2023 +4.96%`, `2024 +25.35%` `SR 1.305`, `2025 +6.42%` `13.18%` MDD)**. `353/353` `pytest` PASS, `ruff` `0` errors, `0` sealed rows leaked. (3) **Fresh Forward Paper Gate (`T6` on `PA3BRJ...`):** Built & verified `portfolio_manager/v2/src/live/t6_paper_runner.py` (hard `PK*`/`PA*` paper lock + `PA3BKC`/`PA3A19` cross-account guard) and scheduled isolated Windows tasks (`\quant_trader\pm_v2_t6_rebalance` Mon/Thu `16:05 ET` + `\quant_trader\pm_v2_t6_reconcile` every 15m) for `v2.1`'s strictly fresh forward paper validation starting Jan 2027. |
| **Last session** | S45 ([handoff](docs/handoffs/2027-01-01_s45_pm_v21_remediation_and_t6_paper.md)) |
| **DB / Live** | `qt_db` (`:54320`, `public` mig `18`, `dt` mig `001`) & `qt_db_backup` (`:54321`) **Up (healthy)**. `\quant_trader\scheduler` **Running** (`v1` `PA3BKC...` `\$1,000` + `day_trader` RTH `PA3A19AIG` `\$1,000`). Isolated `v2.1` `T6` tasks (`\quant_trader\pm_v2_t6_rebalance` + `\quant_trader\pm_v2_t6_reconcile`) active on `PA3BRJ...` (`\$1,000`). |
| **Git** | Branch `vibe/quant_trader` — `v2.1` (`D-110` / `EXP-036`) + `t6_paper_runner.py` + `v51` governance committed and pushed. |

### Next exact task
1. **Monitor `v2.1` `T6` fresh forward paper run (`PA3BRJ...`, Jan 2027+):** Check `portfolio_manager/v2/reports/t6_paper_runs/` after Monday/Thursday rebalances alongside `v1` (`PA3BKC...`) and `day_trader` (`PA3A19AIG`) unattended benchmarks.
2. **Optional `v2.2` turnover/cost study:** If `T6` forward paper confirms `F1` turnover drag (flagged in `T3` ablation where momentum baseline returned `+39.68%` on the same `v2.1` sizing + `O4` exits), evaluate a z-score entry hurdle (`min_long_score = 0.5..1.0`) for `v2.2`.

### Open questions for Dom
- None blocking — all three isolated `$1,000` paper accounts (`v1` `PA3BKC...`, `day_trader` `PA3A19AIG`, `v2.1` `PA3BRJ...`) are running independently.

---

## Prior checkpoints

## CHECKPOINT: v50 / 2026-12-31 (Session 44 Complete, D-109 / `EXP-035` — `portfolio_manager/v2` Wave 4 `T1`–`T5` Complete: One-Shot Sealed Holdout Evaluated Honestly on Frozen `18a54ce`)

| | |
|---|---|
| **Phase** | **`portfolio_manager/v2` WAVE 4 `T1`–`T5` COMPLETE (`D-109` / `EXP-035`):** (1) **`EXP-034` Frozen & Pushed (`18a54ce`):** Committed and pushed `EXP-034` (`13/21` `KEEP` + `8/21` live baseline adapters, `350/350` `pytest` PASS, `ruff` 0 errors, `contracts-v1` untouched) to `origin/vibe/quant_trader` prior to opening the sealed holdout. (2) **`T1`–`T4` Pre-Sealed Suite (`W4_T1_T4_presealed.md`, `< 2026-06-28`):** Once `O4` joined the stack (`2024–2026-H1`), `\$1,000` paper mode compounded **`+67.76%`** (`2024 +35.43%` SR `1.224`, `2025 +6.15%`, `2026-H1 +16.70%` SR `1.196`) and `O4` ablation proved **`+29.7 pp`** lift (`-22.38%` vs `-52.11%`); `2022` pre-`O4` crypto churn (`-52.53%`) dragged the full `2022–2026-H1` total to `-22.38%`. (3) **`T5` One-Shot Sealed Holdout (`W4_T5_sealed.md`, `2026-06-28 .. 2026-12-28`, `52/52` twice-weekly XNYS runs, zero retuning):** Frozen `18a54ce` ensemble returned **`-17.51%`** (`\$1,000 -> \$824.94`, Sharpe `-1.987`, Max DD `19.87%`, `21` trades: `3` TP / `14` SL / `2` Day-14 / `2` EoD, `28.6%` win rate, `\$2.47` costs) vs `SPY +0.47%` (`11.62%` MDD) and `BTC/USD -17.80%` (`50.27%` MDD). `N2` kept crypto OFF `52/52` runs (avoiding BTC's `50.3%` crash) and `F1` median 5d Rank IC was `+0.0191` (`52%` positive runs, mean `-0.0214`), but concentrated `20%`-NAV entries with tight `O4` stops got stopped out `14/21` times in a choppy sideways `2026-H2` tape. **`T6` paper gate held pending Dom's decision.** |
| **Last session** | S44 ([handoff](docs/handoffs/2026-12-31_s44_pm_v2_wave4_t1_t5_sealed_eval.md)) |
| **DB / Live** | `qt_db` (`:54320`, `public` mig `18`, `dt` mig `001`) & `qt_db_backup` (`:54321`) **Up (healthy)**. `\quant_trader\scheduler` **Running** (`portfolio_manager/v1` on `PA3BKC...` `\$1,000` + `day_trader` RTH on `PA3A19AIG` `\$1,000`). `v2` `T6` paper account (`PA3BRJ...`) untouched pending Dom's decision. |
| **Git** | Branch `vibe/quant_trader` — `EXP-034` (`18a54ce`) pushed; Wave 4 `T1`–`T5` scripts, reports, and `v50` governance files verified locally awaiting Dom's commit/push OK. |

### Next exact task
1. **Commit & push Wave 4 (`T1`–`T5`, `D-109` / `EXP-035`, on Dom's OK):** Commit `wave4_t1_t4.py`, `wave4_t5_sealed.py`, `W4_T1_T4_presealed.{json,md}`, `W4_T5_sealed.{json,md}`, and `v50` governance files on `vibe/quant_trader`.
2. **Decide `v2` Next Step (Dom):** Either (a) still run a `\$1,000` forward paper shadow test (`T6` on `PA3BRJ...`) alongside `v1`, (b) diagnose & fix the `14/21` stop-out concentration / `F1` positive-score sparsity for a `v2.1` iteration (with a fresh forward paper holdout since `2026-H2` is now spent), or (c) keep `portfolio_manager/v1` (`PA3BKC...`) + `day_trader` (`PA3A19AIG`) running unattended as the primary live benchmarks.

### Open questions for Dom
- [ ] Want to commit & push the Wave 4 `T1`–`T5` scripts and reports (`D-109` / `EXP-035`) on `vibe/quant_trader`?
- [ ] How do you want to proceed with `portfolio_manager/v2` after the honest `T5` sealed result (`-17.51%` vs `SPY +0.47%`)?

---

## Prior checkpoints

## CHECKPOINT: v49 / 2026-12-31 (Session 43 Complete, D-108 / `EXP-034` — `portfolio_manager/v2` Option B 12-Model Remediation & Re-Chaining Complete: `13/21` `KEEP`; Sealed Holdout Untouched)

| | |
|---|---|
| **Phase** | **`portfolio_manager/v2` `EXP-034` OPTION B REMEDIATION COMPLETE (`13 / 21` `KEEP`, NET `+5` vs `EXP-033`, `D-108`):** (1) **12-Model Remediation & Live Baseline Substitution:** While keeping the 6-month sealed holdout (`>= 2026-06-28T00:00:00Z`) 100% unopened and `contracts-v1` untouched (`0` diff bytes), remediated all 12 trainable `FALLBACK_TO_BASELINE` models from `EXP-033` (`P1..P5` Huber + `±5σ` train winsorization + compact width/dropout + purged inner-tail shrinkage; `X1` `2,048`-row hybrid recency context on 12 GB `RTX 5070`; `N3..N6` crypto-news/FOMC plumbing + `N2` crypto threshold `0.35` + standardized Huber + per-output shrinkage; `X4` trailing-4Q residual anchoring + global shared MIDAS slopes; `O3` `6,144` trajectories + causal horizon-vol bounds + purged inner-tail CRPS dispersion/drift calibration + `OnlinePathForecastAccumulator`; `F1` extended to `2021`; `F2` equal-size anchor + inner-tail blend) and wired `load_kept_or_baseline_models` in `src/live/run.py` (including `_LiveO1ClassPriorBaselineAdapter` and `O2` `TopOfBookTouchBaseline`). (2) **Authoritative `EXP-034` Scorecard (`13/21` `KEEP`, `6` Flips):** **`13` `KEEP`** (`N1` `7/8`, `N2` `8/8`, `N3` `7/8` `+2 yrs`, `N4` `7/8` **FLIP** `-38.8%` RMSE, `N5` `8/8` **FLIP**, `P1` `7/8` **FLIP**, `P3` `7/7` **FLIP**, `P5` `8/8` **FLIP**, `X2` `8/8`, `X3` `8/8`, `F1` `5/6` `+2 yrs` `2026-H1` Run IC `+0.1137`, `O3` `5/5` **FLIP** terminal CRPS `0.057..0.091` vs GARCH `54.3..83.6`, `O4` `3/3` `+65.3..+77.9 bps`/trade across `53,488` pairs); **`8` `FALLBACK_TO_BASELINE`** (`P2` `7/8` RMSE w/ `2020` alarm, `P4` `3/7`, `X1` `3/7`, `X4` `2/7`, `N6` `4/8` tie, `F2` `1/5`, `O1` `1/5` on `5.5×` multi-session grid, `O2` `0` pre-sealed OB) routed cleanly to their winning baselines both in OOF and live inference. (3) **Independent CPU Leak Audits & Verification:** All stage-gate + final 21-model CPU leak audits (`W3_audit_stage6_o4_final`) **`PASS`** (`0` sealed rows across `21` OOF + `19` baseline Parquets + `18/18` checkpoint dirs, `0` purge/geometry/NaN violations, `0` pickle files); pre-sealed `2026-06-25T20:00:01Z` `load_kept_or_baseline_models` live dry-run **`PASS`** (`21/21` models emitted, `82/82` `O2` valid rows, `0` `o4_missing` skips, valid `DOT/USD` long bracket emitted after fixing `_LiveO1ClassPriorBaselineAdapter` `chart_disagreement` veto); **`350/350` `pytest` PASS**, `ruff` `0` errors, `contracts-v1` diff empty. |
| **Last session** | S43 ([handoff](docs/handoffs/2026-12-31_s43_pm_v2_exp034_12_model_remediation.md)) |
| **DB / Live** | `qt_db` (`:54320`, `public` mig `18`, `dt` mig `001`) & `qt_db_backup` (`:54321`) **Up (healthy)**. `\quant_trader\scheduler` **Running** (`portfolio_manager/v1` on `PA3BKC...` `\$1,000` + `day_trader` RTH on `PA3A19AIG` `\$1,000`). `v2` `EXP-034` `21/21` checkpoints saved on `D:\quant_pipeline\portfolio_manager\v2\models\wave3\`; Wave 4 `T5` sealed holdout (`>= 2026-06-28T00:00:00Z`) **UNOPENED**. |
| **Git** | Branch `vibe/quant_trader` — S42 (`EXP-033`) pushed; S43 `EXP-034` (`D-108`) code, configs, tests, reports, and `v49` governance files verified locally awaiting Dom's commit/push OK. |

### Next exact task
1. **Commit & push `EXP-034` (`D-108`, on Dom's OK):** Secret-scan and commit explicit `portfolio_manager/v2` remediation code, configs, tests, reports, and `v49` governance docs on `vibe/quant_trader` (`data/` and `models/` junctions remain gitignored on `D:`).
2. **Wave 4 `T5` One-Shot Sealed Evaluation (`2026-06-28 .. 2026-12-28`, on Dom's go-ahead):** Run the frozen `EXP-034` `v2` system (`13/21` `KEEP` + `8/21` live baseline adapters) **once and only once** on the 6-month sealed holdout (`T5`), then launch the 2-week Alpaca paper gate on `PA3BRJ...` (`\$1,000`, `T6`) and write `reports/final_validation.md` (`T7`).
3. **Unattended Live Benchmarks (`v1` + `day_trader`):** Keep `\quant_trader\scheduler` + Docker `qt_db` running `v1` (`PA3BKC...` `\$1,000`) and `day_trader` (`PA3A19AIG` `\$1,000`, accumulating sub-second `dt.raw_l1_ticks` & `1m` bars during RTH).

### Open questions for Dom
- [ ] Ready to commit (and push) `EXP-034` (`D-108`, `13/21` `KEEP`) on `vibe/quant_trader`?
- [ ] Ready to open **Wave 4 `T5`** (the one-shot sealed holdout evaluation on `2026-06-28 .. 2026-12-28`), or want any final pre-sealed adjustment first?

---

## Prior checkpoints

## CHECKPOINT: v48 / 2026-12-29 (Session 42 Complete, D-107 — `portfolio_manager/v2` Wave 3 Full 21-Model Walk-Forward Training & Independent Leak Audits Complete; Sealed Holdout Untouched)

| | |
|---|---|
| **Phase** | **`portfolio_manager/v2` WAVE 3 COMPLETE (`21 / 21` MODELS TRAINED, OOF-SCORED & LEAK-AUDITED `PASS`, `D-107` / `EXP-033`):** (1) **Gates & Dual-GPU Execution:** Signed `portfolio_manager/v2/reports/data_gate.json` (`free_data`), passed per-card VRAM gates on `RTX 5070` (`cuda:0`, 12 GB) & `RTX 5060` (`cuda:1`, 8 GB), and trained **Stages `0..6`** across all **21 models** (`N1..N6`, `P1..P5`, `X1..X4`, `F1..F2`, `O1..O4`) + Stage 0 baselines strictly pre-sealed (`< 2026-06-28T00:00:00Z`, `>= 10` XNYS purge sessions, `>= 20` for `X1`) with at most 1 GPU job per card and **10 independent CPU stage-gate leak audits — ALL `PASS` (`0` sealed rows `>= 2026-06-28T00:00:00Z` opened anywhere)**. (2) **Authoritative `KEEP` vs `FALLBACK_TO_BASELINE` Scorecard:** **`8` `KEEP` models** beat their baseline out-of-fold (`N1` `ModernBERT` `7/8` yrs IC `+0.3585`, `N2` Hierarchical `ModernBERT` `8/8` yrs Brier `0.2124`, `N3` `Qwen3-8B` 4-bit LoRA Eq Risk `5/8` yrs + `<=2024` redaction audit `PASS`, `X2` Consumer SSM UMich OOF `r=+0.494`, `X3` Global Health MAE `94.5%` masked-MSE drop, `F1` `LightGBM` cross-sectional ranker `3/5` yrs `2026-H1` Run IC `+0.0853`, `O1` `Kronos-small` `24.7M` calibrated chart history `3/5` yrs Brier & log-loss, `O4` Combined Verdict Multi-Head MLP `3/3` yrs `+32..+68 bps`/trade & `100%` valid brackets); **`13` `FALLBACK_TO_BASELINE` models** (`N4..N6, P1..P5, X1, X4, F2, O2, O3`) route upstream OOF slots to their winning Stage 0 / domain baselines while keeping all `21/21` pre-sealed checkpoints (`18/18` dirs in `models/wave3/`, `0` pickle files). (3) **End-to-End Verification:** `load_pipeline_models_from_dir("models/wave3")` + pre-sealed `PortfolioPipelineRunner` (`2026-06-25T20:00:01Z`) emitted **`21/21` models** (`4,131` validated score rows); **`350 / 350` `pytest` PASS**, `ruff` `0` errors, `contracts-v1` diff empty. |
| **Last session** | S42 ([handoff](docs/handoffs/2026-12-29_s42_v2_wave3_21_model_training.md)) |
| **DB / Live** | `qt_db` (`:54320`, `public` mig `18`, `dt` mig `001`) & `qt_db_backup` (`:54321`) **Up (healthy)**. `\quant_trader\scheduler` **Running** (`portfolio_manager/v1` on `PA3BKC...` `\$1,000` + `day_trader` RTH on `PA3A19AIG` `\$1,000`). `v2` Wave 3 `21/21` checkpoints saved on `D:\quant_pipeline\portfolio_manager\v2\models\wave3\`; Wave 4 `T5` sealed period (`>= 2026-06-28T00:00:00Z`) **UNOPENED**. |
| **Git** | Branch `vibe/quant_trader` — S41 (`1157834`) pushed to `origin/vibe/quant_trader`; S42 Wave 3 code, tests, reports, `EXP-033`, and `v48` governance files verified locally awaiting Dom's commit/push OK. |

### Next exact task
1. **Commit & push Wave 3 (`D-107` / `EXP-033`, on Dom's OK):** Secret-scan and commit explicit `portfolio_manager/v2` Wave 3 drivers, model fixes, tests, reports, and `v48` governance docs on `vibe/quant_trader` (`data/` and `models/` junctions remain gitignored on `D:`).
2. **Wave 4 `T5` One-Shot Sealed Evaluation (`2026-06-28 .. 2026-12-28`, on Dom's go-ahead):** Run the frozen Wave 3 `v2` system **once and only once** (zero retuning allowed once opened) on the 6-month sealed holdout (`T5`), then launch the 2-week Alpaca paper gate on `PA3BRJ...` (`\$1,000`, `T6`) and write `reports/final_validation.md` (`T7`).
3. **Unattended Live Benchmarks (`v1` + `day_trader`):** Keep `\quant_trader\scheduler` + Docker `qt_db` running `v1` (`PA3BKC...` `\$1,000`) and `day_trader` (`PA3A19AIG` `\$1,000`, accumulating sub-second `dt.raw_l1_ticks` & `1m` bars during RTH).

### Open questions for Dom
- [ ] Ready to commit (and push) `portfolio_manager/v2` Wave 3 (`D-107` / `EXP-033`) on `vibe/quant_trader`?
- [ ] Want to proceed to **Wave 4 `T5`** (the one-shot evaluation on the untouched `2026-06-28 .. 2026-12-28` sealed holdout)?

---

## Prior checkpoints

## CHECKPOINT: v47 / 2026-12-28 (Session 41 Complete, D-106 — Unified `v1` + `day_trader` RTH Live Paper Scheduler Active on Single `qt_db` Container)

| | |
|---|---|
| **Phase** | **UNIFIED `portfolio_manager/v1` + `day_trader` (`EXP-032`) LIVE RTH SCHEDULER ACTIVE (`D-106`):** (1) **Live RTH `day_trader` Session Daemon (`live_session.py` + `run_live_paper.py`):** Built `LiveRthSessionDaemon` loading `day_trader/.env` (`prefer_local_env=True` -> isolated `\$1,000` paper account `PA3A19AIG`, hard `PAPER_SIM_ONLY` / `PK*` / `PA*` lock + `PA3BKC*`/`PA3BRJ*` cross-account contamination guard) and the `EXP-032` risk-averse PPO checkpoint (`models/exp032/` on CPU so GPUs stay 100% free). During XNYS RTH (`09:25 ET` warmup -> `09:31..15:55 ET` 1-minute candle closes, `12:55 ET` early closes -> `close + 1m` exit), it streams sub-second free IEX L1 quotes/trades (`IexL1StreamParser`) into append-only `dt.raw_l1_ticks`, polls closed `1m` IEX/SIP ETF bars & Yahoo `1m` futures/VIX bars into `dt.raw_equity_1m` / `dt.raw_futures_1m`, reads PIT context from `public.*` (`pm_bridge`), runs all 7 specialists + 79-node `GrandOrderGenGraphormer` + 48-dim `ScodFeedGate` + `1.0 bps` `CbfQpSafetyShield` at true `SPY` price scale, audits orders/fills in `dt.paper_orders` / `dt.paper_fills`, enforces hard `15:55 ET` (`12:55 ET` early-close) + shutdown broker flatten on `PA3A19AIG`, and exits cleanly after market close (`0 MB` overnight RAM/GPU). (2) **Isolated `v1` APScheduler Supervision (`jobs.py`, `scheduler.py`, `controls.py`):** Added `day_trader_rth` (`1m` interval supervisor) gated by `is_component_enabled(conn, "day_trader")` in `public.pipeline_controls`, spawning `day_trader` with `cwd=day_trader/` and stripped `ALPACA_*`/`APCA_*`/`QT_*` env vars so `v1`'s `PA3BKC...` benchmark is 100% isolated (`69/69` `day_trader` + `99/99` `v1` orchestrator/config/safety `pytest` PASS, `ruff` 0 errors). Restarted `\quant_trader\scheduler` (`Running`, PID `41260`) on single `qt_db` (`:54320`). |
| **Last session** | S41 ([handoff](docs/handoffs/2026-12-28_s41_unified_v1_day_trader_rth_scheduler.md)) |
| **DB / Live** | `qt_db` (`:54320`, `public` mig `18`, `dt` mig `001` w/ `5.72M` 7Y ETF `1m` rows) & `qt_db_backup` (`:54321`) **Up (healthy)**. `\quant_trader\scheduler` **Running** (supervising BOTH `portfolio_manager/v1` unattended on `PA3BKC...` `\$1,000` AND `day_trader` RTH daemon on `PA3A19AIG` `\$1,000` with `models/exp032/`). `v2` Data Gate **`13/13 PASS` — UNSIGNED**. |
| **Git** | Branch `vibe/quant_trader` — `EXP-032` (`1b29420`) pushed to `origin/vibe/quant_trader`; S41 unified scheduler & live RTH daemon changes verified locally awaiting Dom's commit/push OK. |

### Next exact task
1. **Commit & push S41 unified RTH scheduler (`D-106`, on Dom's OK):** Secret-scan and commit explicit `day_trader` + `portfolio_manager/v1` + `v47` ledger files on `vibe/quant_trader`.
2. **Sign `portfolio_manager/v2` Data Gate & start Wave 3 GPU training (on Dom's `"OK to train"`):** Sign `portfolio_manager/v2/reports/data_gate.json` (`13/13 PASS`) and train the 21 `v2` multi-day swing models across `cuda:0` + `cuda:1` (both GPUs remain 100% free because `day_trader_rth` runs inference on `cpu`).
3. **Accumulate live sub-second IEX L1 ticks & monitor unattended benchmarks:** Let `\quant_trader\scheduler` run `v1` (`PA3BKC...`) + `day_trader` (`PA3A19AIG`, recording live `dt.raw_l1_ticks` & `1m` bars every RTH session) unattended; once tick history accumulates (or for `EXP-033` `60m–240m` horizon test), retrain `day_trader`.

### Open questions for Dom
- [ ] Ready to commit (and push) the S41 unified `v1` + `day_trader` RTH scheduler integration (`D-106`) on `vibe/quant_trader`?
- [ ] Reply **`"OK to train"`** whenever you want to unlock `portfolio_manager/v2` Wave 3 dual-GPU training (`cuda:0` + `cuda:1` are completely free).

---

## Prior checkpoints

## CHECKPOINT: v46 / 2026-12-28 (Session 40 Complete, D-105 — `day_trader` `EXP-032` Full 7-Year `372.38M`-Bar Expansion, `1.0 bps` Notional CBF & Dual-GPU Retrain Complete)

| | |
|---|---|
| **Phase** | **`day_trader` `EXP-032` FULL 7-YEAR (`2020–2026`, `372.38M` `1m` BARS + `451.4k` PIT NEWS) EXPANSION & DUAL-GPU RETRAIN COMPLETE (`D-105`):** (1) **7-Year Survivorship-Free `1m` Database (`5.65×` Expansion):** Backfilled `2020–2025` S&P 500 `1m` SIP (`129` ZSTD shards) + `2020–2021` `21` core/sector ETFs (`+1.53M` rows synced to `dt.raw_equity_1m`, `5.72M` total) + Yahoo `1m` refresh (`38.3k` rows), bringing `day_trader` on `D:` to **`372,382,503` `1m` bars** (`6.861 GB` across `151` SPX shards + `29` ETF/macro files, `0` HTTP `4xx` errors), and streamed `429,573` `C5`-audited `v2` PIT articles/8-Ks/FOMC statements + `782` PIT SPX intervals into `dt_tier_c_v2_exp032` (`1,755` sessions, **`673,155` `1m` RTH bars**, `100%` `500`-stock memmap coverage with `122` causal PIT slot swaps + 24-bar cooldown, **`451,415` PIT news events** = `10.93×` `EXP-030`). (2) **Notional `1.0 bps` CBF & Masked Gross Edge Head:** Added `no_trade_band_min_edge_bps: 1.0` (`\$0.01755`/tranche at `\$585` `SPY`) in `CbfQpSafetyShield` and masked (`modes >= 2`) unbiased signed **gross** 15m directional USD supervision (`63/63` `day_trader` `pytest` PASS, `ruff` 0 errors). (3) **Dual-GPU Retrain & `2026-Q4` OOS Diagnosis (`REJECT`, Staged in `models/exp032/`):** 7Y data strengthened specialists (`#6 fredformer` OOF IC `+0.0070 -> +0.0098, t=+6.65`, OOS `+0.0185`; `#9 cgcma` OOF flipped `-0.0035 -> +0.0030, t=+2.04`; `#3 deltalag` OOF `+0.0044, t=+3.00`, OOS inversion halved `-0.0429 -> -0.0228`; `#1 mbo_fusion` OOS `+0.0273`; `#10 macro_regime` OOS `+0.0205`; `#2 tlob` OOS `+0.0106`) and unblocked active validation trading (`367` & `220` fills clearing `1.0 bps` CBF). Those `587` active validation fills realized `-\$0.0095`/fill (exact `1`-cent `SPY` spread + queue adverse selection + fee friction vs `~0.5–1.1 bps` `1m`-bar 15m drift), so `IQN-CVaR-PPO` + `CbfQpSafetyShield` converged to capital preservation (`\$0.00` OOS PnL, `0.00%` MDD, `100%` `60/60` flat vs `SPY` `-\$84.81`, **`Panel CPCV(6,2)` `PBO = 0.0667`** vs `0.400` in `EXP-030`). |
| **Last session** | S40 ([handoff](docs/handoffs/2026-12-28_s40_day_trader_exp032_7y_expansion.md)) |
| **DB / Live** | `qt_db` (`:54320`, `public` mig `18`, `dt` mig `001` w/ `5.72M` 7Y ETF `1m` rows) & `qt_db_backup` (`:54321`) **Up**. `\quant_trader\scheduler` **Running** (`portfolio_manager/v1` unattended on `PA3BKC...` `\$1,000`). `v2` Data Gate **`13/13 PASS` — UNSIGNED**. `day_trader` `EXP-032` staged in `models/exp032/` (`models/active/` untouched). |
| **Git** | Branch `vibe/quant_trader` — `EXP-032` code, configs, tests (`63/63` green), `results.md`, and `v46` ledger docs uncommitted locally awaiting Dom's commit/push OK. |

### Next exact task
1. **Commit & push `EXP-032` (on Dom's OK):** Secret-scan and commit explicit `EXP-032` files on `vibe/quant_trader`.
2. **Sign `portfolio_manager/v2` Data Gate & start Wave 3 GPU training (on Dom's `"OK to train"`):** Sign `portfolio_manager/v2/reports/data_gate.json` (`13/13 PASS`) and train the 21 `v2` multi-day swing models across `cuda:0` + `cuda:1`.
3. **Next `day_trader` Lever (`EXP-033`):** Either shift `day_trader` to a `60m–240m` intraday holding horizon (`~25–40 bps` target volatility vs `1`-cent spread) on the 7-year `372.38M`-bar database, or add genuine sub-second order-book microstructure (`Tier B` Databento `GLBX.MDP3` `\$125` free credit or live recorded `IexL1StreamParser` ticks).
4. **Unattended `portfolio_manager/v1` 1-month benchmark:** Leave `\quant_trader\scheduler` + Docker `qt_db`/`qt_db_backup` running unattended on `PA3BKC...` (`\$1,000`).

### Open questions for Dom
- [ ] Ready to commit (and push) `EXP-032` on `vibe/quant_trader`?
- [ ] Next up: unlock `portfolio_manager/v2` Wave 3 dual-GPU training (`"OK to train"`), test a `60m–240m` intraday horizon on `day_trader`'s new 7-year `372.38M`-bar database, or add sub-second L1/Databento L3 order-book data?

---

## Prior checkpoints

## CHECKPOINT: v45 / 2026-12-28 (Session 39 Complete, D-103 & D-104 — Multi-Account \$1k Isolation, `v1` Live + `EXP-031` Backtest, `v2` Data Gate `13/13 PASS` Unsigned, & `day_trader` `EXP-030` Option B Complete)

| | |
|---|---|
| **Phase** | **MULTI-ACCOUNT `\$1,000` ISOLATION (`D-103`), `v1` LIVE + `EXP-031` BACKTEST, `v2` `13/13 PASS` DATA GATE & `day_trader` `EXP-030` COMPLETE (`D-104`):** (1) **Three Isolated `\$1,000` Paper Accounts & `v1` Live:** `portfolio_manager/v1` live & unattended on `PA3BKC...` (`\$1,000`, `epoch_start: 2026-12-28`, `fractional_equities: true`, 5-min `PolledStopIntent`, `\quant_trader\scheduler` `Running`, Docker `qt_db`/`qt_db_backup` `Up`, `26/26` feeds fresh); `v2` aligned on `PA3BRJ...` (`\$1,000`, hybrid whole-share bracket / sub-share `DAY` + RTH watcher); `day_trader` aligned on `PA3A19...` (`\$1,000`, `0.30`-share `SPY`/`SH` tranches via `AlpacaPaperExecutionClient`). (2) **`portfolio_manager/v1` `EXP-031` (`2021–2025` OOF `\$1,000` Backtest):** Bit-verified 19 OOF folds (`790,621` tokens) of `meta_learner@10` across `1,233` sessions (`2021-01-04..2025-11-28`, incl. `2022` bear): `\$1,000 -> \$1,228.63` (**`+22.86%`**, `+4.29%` CAGR, **Sharpe `+0.598`**, **Sortino `+0.817`**, **Max DD `21.67%`**, `ECE 0.0116`; `2021`: `+25.02%`, `2022`: `-19.49%`, `2023`: `+4.59%`, `2024`: `+9.42%`, `2025`: `+6.66%`). (3) **`portfolio_manager/v2` Data Gate `13 / 13 PASS` (Unsigned):** Fixed all 4 `C5` PIT leaks (`D9` revised `gdp_qoq` dropped, `D10` CFTC holiday/shutdowns + bond-close `move_index`, `D12` PIT 2018 & 2023 GICS reshuffles), backfilled `D1` (`15.65M` rows, `798` `1d` + `36` `30m`), `D2` (`50×60d` RTH L1/trades), `D4` (`35d` streamed OKX 10-lvl L2 in `0.101 GB`, `0 ns` drift), `D5` (`0` OHLC/neg errors), `D8` (`+INDPRO`), `D11` (`775` tickers, `1.74M` sanitized financial rows + `95,364` PIT `2016–2026` Form 8-K articles), unified `articles.parquet` (`429,573` `2016–2026` articles), and rebuilt `labels.parquet` (`7,345,250` rows, `30` label series); **`349 / 349` CPU `pytest` PASS**, `ruff` 0 errors, `contracts-v1` untouched, `data_gate.json` **`13/13 PASS` (`signed_by: null`)**. (4) **`day_trader` `EXP-030` Complete (`REJECT`, Not Promoted to `models/active/`):** Backfilled `65.96M` `1m` bars (`21` 5y ETFs + `529` 2026 SPX stocks + Yahoo `1m`), built `479,270`-bar (`1,250`-session) causal cache (`51/51` pytest PASS, `ruff` 0 errors), trained all 7 dual-GPU OOF specialists (`mbo_fusion` OOS IC `+0.0349`, `fredformer` OOF `+0.0070, t=+3.83` / OOS `+0.0210`, `macro_regime` OOS `+0.0198`, while 9m-SPX `deltalag` inverted `OOF +0.0130, t=+7.15 -> OOS -0.0429`) + 2-seed `GrandOrderGenGraphormer` (`IQL -> IQN-CVaR-PPO`); on untouched `2026-Q4` OOS (`60` sessions), `CbfQpSafetyShield` (`\$0.12` flat hurdle vs `~0.5–1.0 bps` = `\$0.04–\$0.09` 1m-bar edge) suppressed all `42` candidate entries (`\$0.00` PnL, `0.00%` MDD, `100%` `15:55 ET` flat compliance across `1x`/`2x`/`3x` costs vs `SPY` intraday `-\$84.81` / `-8.48%` / `15.32%` MDD; `PBO = 0.400`, `DSR = 0.00`, `RAS = -0.0234`). |
| **Last session** | S39 ([handoff](docs/handoffs/2026-12-27_s39_multi_account_1k_alignment.md)) |
| **DB / Live** | `qt_db` (`:54320`, `public` mig `18`, `dt` mig `001`) & `qt_db_backup` (`:54321`, mig `18`) **Up**. `\quant_trader\scheduler` **Running** (`portfolio_manager/v1` unattended on `PA3BKC...` `\$1,000`). `v2` Data Gate **`13/13 PASS` — UNSIGNED**. `day_trader` `EXP-030` kept in `models/exp030/` (`models/active/` untouched). |
| **Git** | Branch `vibe/quant_trader` — all S38 + S39 code, configs, tests, reports, `EXP-031`, and `EXP-030` committed and pushed to `origin/vibe/quant_trader` (all `.env` files & `D:` data/model junctions gitignored). |

### Next exact task
1. **Sign `portfolio_manager/v2` Data Gate & start Wave 3 GPU training (on Dom's `"OK to train"`):** Review `portfolio_manager/v2/reports/data_gate.json` (`13/13 PASS`); when Dom says `"OK to train"`, sign `data_gate.json` and run Wave 3 dual-GPU real-data training across the 21 `v2` models.
2. **Next `day_trader` Iteration (`EXP-032` — Data & Bps-Hurdle Upgrade):** Backfill `2022–2025` 500-stock `1m` SIP shards onto `D:` (fixing `DeltaLag`'s 9-month 2026 regime overfit), accumulate sub-second `IexL1StreamParser` L1 / Tier B Databento `GLBX.MDP3` L3 depth (lifting `MBOFusion`/`TLOB` micro-price edge above `3–5 bps`), and re-parameterize `CbfQpSafetyShield`'s `no_trade_band_min_edge` in bps of active notional instead of flat `\$0.12` USD.
3. **Unattended `portfolio_manager/v1` 1-month benchmark:** Leave `\quant_trader\scheduler` + Docker `qt_db`/`qt_db_backup` running unattended on `PA3BKC...` (`\$1,000`).

### Open questions for Dom
- [ ] Reply **`"OK to train"`** whenever you are ready to sign `portfolio_manager/v2/reports/data_gate.json` (`13/13 PASS`) and unlock `v2` Wave 3 dual-GPU model training.
- [ ] For `day_trader`'s next pass (`EXP-032`), want to backfill the `2022–2025` 500-stock `1m` history + switch the CBF no-trade band to bps of notional first, or add Databento `Tier B` L3 depth alongside it?

---

## Prior checkpoints

## CHECKPOINT: v43 / 2026-12-27 (Session 38 Complete, D-102 — Portfolio Manager v2 Waves 0–2 Built & Verified, Stopped Unsigned at Data Gate)

| | |
|---|---|
| **Phase** | **PORTFOLIO MANAGER v2 REDESIGN — WAVES 0–2 COMPLETE, STOPPED AT DATA GATE (D-102):** (1) **v1 Shutdown & Versioning:** Stopped `qt_db`/`qt_db_backup` Docker containers (volumes preserved), disabled/terminated `\quant_trader\scheduler`, flattened all 12 v1 paper positions on `PA3F45BHP` (final v1 equity `\$9,735.53`), reorganized into `portfolio_manager/{v1,v2}` with `Portfolio_Manager_build_plan.zip` saved, junctioned `v1`/`v2` `data/` & `models/` to `D:\quant_pipeline\...` (`49.4 GB` free on `C:`, `1.76 TiB` free on `D:`), and installed v2 packages into conda `ai`. (2) **Wave 0 (`contracts-v1` `112f20d`):** Frozen Parquet/DuckDB schemas, exact XNYS holiday purge gaps, int64-ns PIT joins, hard sealed-period lock, hard unsigned `src/lock.py`, synthetic `tests/fake_data/`, and `R0` v1 reuse audit — all independently verified & leak-audited. (3) **Wave 1 (31/31 tasks independently verified `PASS`):** All 12 data downloaders (`D1–D12`; `D13` skipped), all 15 model tasks (`M1–M15`, all 21 models + CatBoost/comparator baselines, CPU-only behind `require_data_gate()`), and all 4 trading-system modules (`S1` exact-to-cent simulator, `S2` 21-model runner, `S3` paper-locked Alpaca executor, `S4` 24/7 crypto exit watcher). (4) **Wave 2 (`C1–C10` complete):** Full suite **`334/334` pytest PASS** & `ruff` 0 errors (`C9`), end-to-end fake-data pipeline news → 21 models → paper orders → crypto watcher **PASS** (`C10`), `496,964` labels + `24/24` hand-checks **PASS** (`C6`), `5,000` price-blind relevance labels + `500`-article blind 2nd-agent agreement (`94.8%` within-1-tier, `r=0.611`) **PASS** (`C7`), PIT feature joiner + shuffled-label audit (`IC=-0.0046/-0.0010`) **PASS** (`C8`), and independent data/`known_time` audits (`C1–C5`) populated **unsigned** `portfolio_manager/v2/reports/data_gate.json` (`5/13 PASS`, `8/13 FAIL`). **GPUs untouched; training strictly locked until Dom signs.** |
| **Last session** | S38 ([handoff](docs/handoffs/2026-12-27_s38_pm_v2_waves0_to_2_data_gate.md)) |
| **DB / Live** | `qt_db` & `qt_db_backup` **stopped** (volumes preserved). `\quant_trader\scheduler` **disabled**. Alpaca paper `PA3F45BHP` flattened (3 crypto filled, 9 equity sells queued for Mon Dec 28 open). `v2` Data Gate **UNSIGNED**. |
| **Git** | Wave 0 committed locally (`112f20d`, tagged `contracts-v1`); Wave 1–2 code/tests/reports uncommitted locally on `vibe/quant_trader` — NOT pushed. |

### Next exact task
1. **Resolve Data Gate blockers (`portfolio_manager/v2/reports/data_gate.json` & `waiting-for-dom.md`):** Fix the 4 `C5` timestamp leaks (`D9` revised `gdp_qoq`, `D10` CFTC holiday/shutdown Fridays & `move_index` bond early-close, `D12` backdated GICS sectors), run `D1` full S&P 500 + `D11` full 773-CIK EDGAR backfills (with XBRL outlier guard), and resolve Dom's choices on historical news (`D6`/`D7`), 30m commodities (`D5`), stock/crypto order books (`D2`/`D4`), AAII (`D10`), and `ALPHA_VANTAGE_API_KEY` (`D11`).
2. **Commit Wave 1–2 locally & await Dom's `"OK to train"` sign-off** before unlocking Wave 3 GPU training.

### Open questions for Dom
- [ ] Data Gate Choice 1 (**Stock order books**): wait for contact's paid depth data, or approve free L1 top-of-book snapshots?
- [ ] Data Gate Choice 2 (**Earnings estimates**): add `ALPHA_VANTAGE_API_KEY` and wait for estimates, or approve starting with SEC EDGAR actuals only?
- [ ] Fix the 4 `C5` timestamp leaks + run the `D1`/`D11` full backfills next, and commit Wave 1–2 locally?

---

## Prior checkpoints

## CHECKPOINT: v42 / 2026-12-24 (Session 37 Complete, D-101 — Monorepo Encapsulation `portfolio_manager/` & Full S&P 500 `day_trader/` 7-Specialist + 79-Node Graphormer + IQN-CVaR-PPO + CBF-QP Pipeline Built)

| | |
|---|---|
| **Phase** | **MONOREPO ENCAPSULATION (`portfolio_manager/`) & FULL S&P 500 `day_trader/` PIPELINE BUILD COMPLETE (D-101):** (1) **Zero-Downtime `portfolio_manager/` Cutover:** Encapsulated the live 10/10 swing/portfolio system into `portfolio_manager/` (`git mv`, root `.env` & `docker-compose.yml` resolution in `paths.py` and `backup.py`, editable reinstall in conda `ai`, `\quant_trader\scheduler` repointed & `Running`, `verify_setup.py` and `67/67` core/path regression tests all green). (2) **Full `day_trader/` S&P 500 `ES`/`MES` 1-Minute Pipeline Built & Verified via 2 Parallel Gemini Neon Subagents:** Built isolated Postgres schema `dt.*` (`001_dt_schema.sql` applied on live TimescaleDB with append-only triggers) + read-only PIT bridge `dt.db.pm_bridge` (`released_at <= T` and `scored_at <= T` into `public.*`); Dual-Tier free data collectors & `book_adapter.py` (`Tier B` Databento `GLBX.MDP3` L3 `MBO`/`MBP-10`/`1m` + causal roll adjuster $\leftrightarrow$ `Tier C` free Alpaca 500-stock `1m` SIP / live IEX L1 ticks + Yahoo `1m` futures/`VIX1D` + decaying intraday `VCRB`/`PoC` liquidity walls); strictly causal feature & label engines (`T-FFD`, prior-session bipower diurnal U-shape, causal `db4` `MODWT`, `FDispEn`, `rSig` Lévy area, `HY`, `Bures-Wasserstein` velocity & Absorption Ratio, `ES-SPY` basis, unfrozen `VIX1D` + `15:00 ET` freeze flag, `FCIX` dispersion, `LETF` EOD demand, Stoikov micro-price, `15:55 ET`-capped Triple-Barrier Labels); all **7 upstream specialists** (`#1 MBOFusion`, `#2 TLOB`, `#3 DeltaLag`, `#6 FredFormer`, `#8 Sundial/TimeFlow` 100-path ODE barrier odds, `#9 CGCMA` lag-gated news + null sink, `#10 MacroHFT` 6-regime FiLM + 10k crash memory) + Purged Walk-Forward OOF engine; **79-node `GrandOrderGenGraphormer`** (61 causal candles with `5m`/`15m` skip edges + 10 asymmetrically masked live Bid/Ask wall nodes + 8 typed specialist/portfolio feedback nodes + Full Order Ticket heads + 32-quantile `IQN` critic); `QueueReactiveFuturesEnv` + Stage 1 Offline `IQL` $\to$ Stage 2 `IQN-CVaR-PPO` (`EVT-GPD` tail critic); Ledoit-Wolf/Mahalanobis `ScodFeedGate` + sub-ms closed-form KKT `CbfQpSafetyShield` + hard paper-locked `PaperOrderExecutor` (`PAPER_SIM_ONLY`, `MES` default); `PanelCpcv(6, 2)`, `autocorrelated_dsr`, `rademacher_anti_serum`, and 1-minute orchestrator `DayTraderEnsemble` (`47/47` `day_trader` pytest green, `ruff` 0 errors, CUDA + `pm_bridge=True` CLI smoke verified). |
| **Last session** | S37 ([handoff](docs/handoffs/2026-12-24_s37_monorepo_and_day_trader_build.md)) |
| **DB / Live** | `public` migrations through **018**; `dt` migrations through **001**. Scheduler running (`\quant_trader\scheduler` -> `portfolio_manager/`). **`portfolio_manager` active paper slots (10 / 10 trained, 0 stubs).** **`day_trader` modules:** 7 specialists + 79-node Graphormer + CBF-QP paper engine verified on RTX 5070 CUDA. |
| **Git** | Committed and pushed to `origin/vibe/quant_trader` (`ruff check day_trader portfolio_manager` clean, `47/47` `day_trader` + `67/67` `portfolio_manager` pytest green). |

### Next exact task
1. **`day_trader` historical backfill & `EXP-030` training:** Backfill `Tier C` (`AlpacaSipCollector` 500-stock + ETF `1m` SIP & `YahooIntradayPoller` `1m` futures/`VIX1D`) + optional `Tier B` Databento \$125-credit `GLBX.MDP3` `ES`/`MES` archives, generate purged out-of-fold specialist predictions (`dt.models.oof`), train Stage 1 `IQL` $\to$ Stage 2 `IQN-CVaR-PPO`, and evaluate across `Panel CPCV(6, 2)`, `Autocorrelated DSR`, and `RAS`.
2. **`portfolio_manager` operational monitoring:** Monitor Active Swing single-stock fills and whole-share broker stops (`D-100`).

### Open questions for Dom
- [ ] Ready to kick off the first `day_trader` historical `1m` backfill + `EXP-030` specialist OOF / `Graphormer` RL training run?
- [ ] Carried (`portfolio_manager`): BTC held at 10.0% by the order breaker; a fractional backtest variant; crypto volume source

---

## Prior checkpoints

## CHECKPOINT: v41 / 2026-12-23 (Session 36 Complete, D-100 — Live Profitability Audit, Active Swing Turnover, `crypto_core` Bleed Fix & `market_transformer@3` Quote-Mask / `q80` Upgrade)

| | |
|---|---|
| **Phase** | **LIVE PROFITABILITY, TURNOVER & FILL-RATE FIX PACK COMPLETE (D-100):** Ran a 3-agent read-only audit across Dec 1–23 live paper telemetry and shipped fixes for every bottleneck holding back profit, order frequency, and fills: (1) **Execution & `market_transformer@3`:** Masked untrained constant-zero `quote`/`l2` columns (`mean=0, std=1`) in `BarContextScaler` so thin live Alpaca IEX spreads (`~620 bps`) no longer blow out limits (`INTU` `$268.18 → $277.69`), raised live `market_transformer.target_quantile: 0.70 → 0.80` (~97% Dec fill rate at `-18.9 bps` arrival slippage), and rounded `0.5 <= qty < 1.0` stop-bearing equity buys up to `1` whole share so `$250–$450` S&P 500 leaders always receive a broker stop. (2) **Rules, `crypto_core` protection & Active Swing turnover:** Fixed `sizing.py` `2c - 1` dead-zone (which zeroed `satellites`), fixed `_sleeve_drift()` to compare against effective cycle sleeve targets (stopping daily `REBAL_SLEEVE` dip-buys into `crypto_core`), cut `crypto_core` (`17.85% → 7.5%` + `0.5×` `< SMA200` and `risk_off` scaling) while shifting `+14%` NAV to active equities (`leaders 20%`, `standards 16.5%`, `satellites 8.4%`), aligned `min_c` (`0.490 / 0.486 / 0.483`), set Active Swing rotation/exits (`switching_hurdle: 0.008`, `min_hold_sessions: 2`, `time_limit_sessions: 15/10`, `risk_off.exit_days: 2`, `order_cap: 12`), backfilled empty `anchors` Tue–Fri, and preserved `risk_off_calm_days` on `NaN` HMM days. (3) **Daily `features` RAM & `delta_mlp` guard:** Bounded daily `load_fundamentals` lookback (4 yr pre-`bar_since`), chunked `pit.frame_asof` column-wise (`50k`/chunk, killing the `(1.65M, 7)` `MemoryError`), added `<50%` equity-feature coverage `NO TRADE` guard, and masked static/structural features (`history_days`, `amihud_*`, fundamentals) in `delta_mlp` with `±5×` robust-std clamping. Read-only simulation on live `12/22` scores confirmed exit `risk_off → normal`, `$1,355` `< SMA200` crypto trim, and `$3,461` deployed across 9 single-stock equities (`COR`, `CL`, `SNA`, `COF`, `BSX`, `PGR`, `CVX`, `INTU`, `FSLR`). |
| **Last session** | S36 ([handoff](docs/handoffs/2026-12-23_s36_audit_fixes_and_active_swing.md)) |
| **DB / Live** | Migrations through **018**. Scheduler restarted (`\quant_trader\scheduler`). **Active paper slots (10 / 10 trained, 0 stubs):** `svm_relevance@1`, `llm_news@2`, `delta_mlp@1`, `vote_mlp@4`, `vote_cnn1@6`, `vote_cnn2@7`, `vote_transformer@4`, `vote_polymarket@4`, `meta_learner@10`, `market_transformer@3`. |
| **Git** | Committed and pushed to `origin/vibe/quant_trader` (`ruff check .` clean, `253/253` + `14/14` targeted pytest suites green). |

### Next exact task
1. **Monitor Wednesday `2026-12-23` 18:30 ET `rules_daily` & Thursday `2026-12-24` (early-close) `exec_place`:** Confirm `risk_off → normal` transition, `< SMA200` `crypto_core` trim, multi-tier single-stock equity deployment (`anchors`, `leaders`, `standards`, `satellites`), high `q80` fill rate, and whole-share broker stops armed on every active equity fill.
2. **Next model quality pass (when ready):** Audit/retrain inverted crypto vote heads (`vote_cnn1@6`, `vote_polymarket@4`, `vote_transformer@4`) while leaning on strong equity leaders (`vote_mlp@4`, `vote_polymarket@4`).
3. **Operational carry-overs:** Market-hours (`10:00–15:15 ET`) `$1` live smoke test (`QT_LIVE_SMOKE=1 python -m pytest tests/test_live_smoke.py -s`); confirm first `exec_preopen` with single-stock equity holdings (`D-075`).

### Open questions for Dom
- [ ] Carried: BTC held at 10.0% by the order breaker; a fractional backtest variant; crypto volume source

---

## Prior checkpoints

## CHECKPOINT: v40 / 2026-12-18 (Session 35 Complete, D-099 / EXP-029 — Fill-Rate Fixes + All 4 Cash/Equity Actions Shipped & `meta_learner@10` Activated)

| | |
|---|---|
| **Phase** | **LIVE PAPER EXECUTION & PORTFOLIO DEPLOYMENT UPGRADE COMPLETE (D-099 / EXP-029):** Shipped the fill-rate fixes plus all 4 root-cause fixes behind the 70.8%-cash / zero-single-stock-equity week: (1) **Fill-rate fixes:** `anchor_ref_price()` anchors `market_transformer@3` and ATR fallback limits to live `mid_last` on crypto and overnight gap-up buys / gap-down sells; `arm_stops()` spares protected core tiers from `entry_max_open_min`, raised `entry_max_open_min: 15 → 60`, and added `held_add_target_quantile: 0.85` for stop-bearing held adds. (2) **Action 1 (Reconcile race):** `reconcile()` inherits `proposed_orders.tier` on instant-fill buys and `apply_fills()` upgrades `unknown` positions; repaired live `SHY` and `VTI` in Postgres from `unknown` → `supports`. (3) **Action 2 (`meta_learner@10`, EXP-029):** Replaced pooled step isotonic with per-market (`equity` vs `crypto`) monotone L2 `Platt1D` calibrated on all pre-holdout OOF folds (`spearman_ic +0.01019 → +0.01352` +33%, full-OOF ECE `0.00699` 7.2× lower); **activated `meta_learner@10`** and recalibrated `configs/rules.yaml` `min_c` / `signal_exit_c` / `hysteresis_exit_c` to honest probability scales (`leaders: 0.51`, `standards: 0.50`, `satellites: 0.495`, `crypto_risk: 0.465`). (4) **Action 3 (`anchors`):** Relaxed `eligibility.anchors` (`beta_range: [-0.5, 1.2]`, `mcap >= $75B`, `vol <= 0.35`, `fcf_margin >= 0.08`, `net_debt/EBITDA <= 2.5`, `quality >= 0.6`) — qualifying blue-chips jumped `0 / 503 → 14 / 503` (top-2: `CL`, `CTAS`). (5) **Action 4 (`hmm_p_stress` v2):** Switched to `covariance: diag`, `vol_window: 10`, `log_vol: true` (panic recall `46.7% → 93.3%`, calm FP `3.1% → 1.2%`), dual-registered v1+v2, wired `hmm_p_stress: 2` in `configs/rules.yaml`, refit 155 monthly v2 models (0 stability alerts), and backfilled `2020-01-01..2026-12-18` (Dec 18 `0.0480` vs v1 `0.9923`, cleanly exiting `risk_off → normal`). |
| **Last session** | S35 ([handoff](docs/handoffs/2026-12-18_s35_fill_fixes_and_4_actions.md)) |
| **DB / Live** | Migrations through **018**. Scheduler restarted (`\quant_trader\scheduler`). **Active paper slots (10 / 10 trained, 0 stubs):** `svm_relevance@1`, `llm_news@2`, `delta_mlp@1`, `vote_mlp@4`, `vote_cnn1@6`, `vote_cnn2@7`, `vote_transformer@4`, `vote_polymarket@4`, **`meta_learner@10`**, `market_transformer@3`. |
| **Git** | Committed and pushed to `origin/vibe/quant_trader` (`ruff check .` clean, targeted execution/rules/regime/features/meta suites all green). |

### Next exact task
1. **Monitor Monday `2026-12-21` paper cycle:** Confirm `rules_daily` exits `risk_off → normal`, deploys `anchors` (`CL`/`CTAS`), `supports` (`SHY`/`VTI`/`DBC` without `unknown` churn), active equities (`leaders`/`standards`/`satellites`), and `crypto_risk`, and confirm higher fill rates under gap-anchored `market_transformer@3`.
2. **Operational carry-overs:** Market-hours (`10:00–15:15 ET`) `$1` live smoke test (`QT_LIVE_SMOKE=1 python -m pytest tests/test_live_smoke.py -s`); confirm first `exec_preopen` with equity holdings (`D-075`).

### Open questions for Dom
- [ ] Carried: BTC held at 10.0% by the order breaker; a fractional backtest variant; crypto volume source

---

## Prior checkpoints

## CHECKPOINT: v39 / 2026-12-18 (Session 35 — End-of-Week 10/10 Paper Review, Fill-Rate Fixes & 70%-Cash Action Plan)

| | |
|---|---|
| **Phase** | **1-WEEK UNATTENDED 10/10 PAPER REVIEW & FILL-RATE FIXES:** Infrastructure ran 100% green (`26/26` collectors healthy after Polymarket v2 migration `c9bbd24`, `37.2 MB` scheduler RSS). Portfolio ended Friday at `$9,656.11` (`+0.31%` WoW, `70.8%` cash, zero single-stock equities). Implemented and verified both fill-rate fixes (`ruff` clean, `45 passed`): (1) `anchor_ref_price()` anchors `market_transformer@3` and ATR fallback limits to live `mid_last` on crypto and overnight gap-up buys / gap-down sells (preserving `decision_price = prior_close`); (2) `arm_stops()` no longer cancels buys on protected core tiers with no broker stop (`crypto_core`, `anchors`, `defensive`), raised `entry_max_open_min: 15 → 60`, and added `held_add_target_quantile: 0.85` for buys adding to stop-bearing held positions. Diagnosed the 4 exact causes of the 70.8% cash / zero single-stock equities (listed below). |
| **Last session** | S35 (live paper review + fill-rate fixes + 70%-cash audit; uncommitted working tree) |
| **DB / Live** | Migrations through **018**. Scheduler running (`\quant_trader\scheduler`, needs restart after committing fill-rate fixes). **Active paper slots (10 / 10 trained, 0 stubs):** `svm_relevance@1`, `llm_news@2`, `delta_mlp@1`, `vote_mlp@4`, `vote_cnn1@6`, `vote_cnn2@7`, `vote_transformer@4`, `vote_polymarket@4`, `meta_learner@7`, `market_transformer@3`. |
| **Git** | Head at `c9bbd24` (`origin/vibe/quant_trader`). Uncommitted fill-rate fixes in `configs/execution.yaml`, `src/qt/common/config.py`, `src/qt/execution/{pricing,stops,cycle}.py`, `src/qt/models/market_transformer/job.py`, `tests/test_exec_{pricing,fill_fixes}.py` (`45 passed`, `ruff` clean). |

### Next exact task
1. **Commit, push & restart scheduler (on Dom's OK):** Commit & push the verified fill-rate fixes (and any fixes completed below) and restart `\quant_trader\scheduler`.
2. **Action 1 — Fix instant-fill reconcile race (`tier = 'unknown'` bug, ~11.5% NAV + `SHY` stop-rebuy churn):**
   - In `src/qt/execution/cycle.py` (`apply_fills`) and `reconcile.py`, when a fill arrives for an `unknown` position—or when `reconcile` sees a new broker position matching an open/recently-filled `qt-` order in `orders`—inherit `proposed_orders.tier` instead of leaving it `unknown`.
   - Repair existing `SHY` and `VTI` rows in Postgres `positions` from `unknown` → `supports` and cancel their spurious unknown-position stops.
3. **Action 2 — Fix `meta_learner` conviction calibration (`c` plateau at `0.4667` locking out `38.55%` NAV of active equities & `crypto_risk`):**
   - `models/meta_learner/7/isotonic.npz` sits flat at `c = 0.4591–0.4667` across `s ∈ [-0.134, +2.391]` (only jumping above `0.50` at `s > 2.58`), so 0 of 731 equities ever cleared `min_c` (`0.60 / 0.62 / 0.70`).
   - Replace/upgrade pooled 3-class isotonic step calibration with separate equity vs. crypto calibrators (or Platt/logistic calibration on directional `P(y == +1 | y != 0)` / cross-sectional percentile-aware calibration) so top equity deciles cleanly separate above tier `min_c` thresholds.
4. **Action 3 — Relax `anchors` eligibility filter (currently passes `0 / 503` S&P 500 stocks, locking out `11.3%` NAV):**
   - On `2026-12-18`, `mcap >= $200B` (`53`) ∩ `vol_252d <= 0.25` (`8`) ∩ `beta in [0.6, 1.1]` (`2`) ∩ `fcf_pos_quarters >= 4` → **`0`** stocks.
   - Tune `eligibility.anchors` in `configs/rules.yaml` (e.g., `max_vol_252d: 0.30` and/or `min_market_cap_usd: 100e9`) and verify ~10–25 mega-cap quality names qualify.
5. **Action 4 — Inspect & recalibrate `hmm_p_stress` (stuck at `0.980–0.9995` since Dec 1, keeping `mode = risk_off`):**
   - `stress_score` is calm (`0.15–0.82`), `vix_z252 = -0.32`, `vix_vix3m = 0.86`, yet `hmm_p_stress ≈ 0.99` (likely driven by `spy_tlt_corr63_tsz252 = -2.76` and `ratio_hyg_ief_63d_tsz252 = -2.34`), pinning `risk_off_calm_days = 0`, halving active equities, and zeroing `crypto_risk`. Inspect the 3-state HMM emissions/refit and verify whether state labeling or feature inputs are misfiring.
6. **Operational carry-overs:** Market-hours (`10:00–15:15 ET`) `$1` live smoke test (`QT_LIVE_SMOKE=1 python -m pytest tests/test_live_smoke.py -s`); confirm first `exec_preopen` with equity holdings (D-075).

### Open questions for Dom
- [ ] Commit + push the fill-rate fixes and restart `\quant_trader\scheduler` now, or batch with Actions 1–4?
- [ ] Preferred order for Actions 1–4 (recommended: Action 1 + Action 3 first as quick wins, then Action 2 `meta_learner` calibration and Action 4 HMM audit)?
- [ ] Carried: BTC held at 10.0% by the order breaker; a fractional backtest variant; crypto volume source

---

## Prior checkpoints

## CHECKPOINT: v38 / 2026-12-14 (Session 34, D-098 — Wave 5 Full-Stack Infrastructure, RAM/DB Loading & PyTorch Kernel Hardening)

| | |
|---|---|
| **Phase** | **WAVE 5 HARDENING COMPLETE (D-098):** Completed a 3-agent code review + 3-worker parallel fix pass across collectors, scheduler, memory loading, and PyTorch kernels so the 10/10 live pipeline runs lean and unattended 24/7 on Windows. **Key wins:** (1) Fixed live stale-`vote_panel` scoring + ~35 GB daily memmap thrash via a single shared compact in-memory live `VotePanel` (`build_live_vote_panel_from_db`, ~160d from Postgres `features`), cutting live `slots.run_chain` from **190s → 58.2s** (`790/790` finite `meta_scores`); (2) Subprocess-isolated `rules_daily` (`run_rules_daily.py`) so the 24/7 scheduler never retains PyTorch/CUDA RAM; (3) Fixed `news`/`fed_rss` 100%-outage freshness gate, `collect_news` 18-min spike, `backup.py` restore retries/timeout, `sched.shutdown(wait=True)` + orphan sweep, `HttpClient` leaks, SQL `ts >= since` pushdown in `frame_asof`/`load_bars`, lean live `InputBuilder`/`hmm_refit`; (4) Enabled FlashAttention + RoPE cache in `DecoderTrunk`, multi-GPU `empty_cache()` + `default_staging_pool().clear()` in `llm/infer.py`, removed WDDM per-batch `pin_memory()`, and made training losses sync-free. |
| **Last session** | S34 ([handoff](docs/handoffs/2026-12-14_s34_wave5_infra_memory_kernels.md)) |
| **DB / Live** | Migrations through **018**. Scheduler restarted (`\quant_trader\scheduler`). **Active paper slots (10 / 10 trained, 0 stubs):** `svm_relevance@1`, `llm_news@2`, `delta_mlp@1`, `vote_mlp@4`, `vote_cnn1@6`, `vote_cnn2@7`, `vote_transformer@4`, `vote_polymarket@4`, `meta_learner@7`, `market_transformer@3`. |
| **Git** | Committed (`c83494c`) and pushed to `origin/vibe/quant_trader` (followed by Polymarket v2 migration `c9bbd24`). |

## CHECKPOINT: v37 / 2026-12-14 (Session 33 — **10 / 10 Live Trained Models on Paper**, Objective Shift to Model Quality & System Extension)

| | |
|---|---|
| **Phase** | **10 / 10 LIVE TRAINED MODELS MILESTONE (D-097):** Verified `market_transformer@3` with a 2025 pre-holdout fill-rate-matched comparison vs `q70` (`n = 280,904`: tied on equity at matched `63.39%` fill `-71.79` vs `-72.31 bps`, while cleanly hitting the `70%` target fill rate at `71.49%` eq / `74.30%` cr) and a live `pricing.py` + `limit_price_for_order` smoke check (`AAPL` & `BTC/USD`, buy & sell, 0 fallbacks, ~250ms/order). **Activated `market_transformer@3` off `stub_market_transformer@1` — all 10 / 10 model slots are now live with trained models (zero stubs remaining).** **New objective:** shift from unblocking stubs to **improving model quality even further and extending the system where appropriate**. |
| **Last session** | S33 ([handoff](docs/handoffs/2026-12-14_s33_all_10_models_live.md)) |
| **DB / Live** | Migrations through **018**. Scheduler running (`\quant_trader\scheduler`). **Active paper slots (10 / 10 trained, 0 stubs):** `svm_relevance@1`, `llm_news@2`, `delta_mlp@1`, `vote_mlp@4`, `vote_cnn1@6`, `vote_cnn2@7`, `vote_transformer@4`, `vote_polymarket@4`, `meta_learner@7`, **`market_transformer@3`**. |
| **Git** | Committed (`e5d25ac`) and pushed to `origin/vibe/quant_trader`. |

---

## CHECKPOINT: v36 / 2026-12-14 (Session 32, EXP-028 — `vote_cnn2@7` salvaged & activated, 9 / 10 live trained models, 5 / 5 positive-IC vote models)

| | |
|---|---|
| **Phase** | **EXP-028 COMPLETE (D-096):** Replaced `vote_cnn2`'s overfitting χ² bag-of-words + macro clone with fixed structured events (`11` event types, `10` SEC 8-K item buckets, sector causal `z20`, breadth/mega-cap pulse, `9` `delta_mlp` dense channels; `128` eq / `53` cr, `include_market_context: false`) weighted by strictly causal PIT `ADV_21d` (`raw_prices` `1d`, `ADV^0.75`, top-10% mega-cap flag). **`vote_cnn2@7` flipped from `-0.0345` to `+0.0229` overall IC (`+0.0345` equity, `+0.0072` crypto, dir acc `54.8%` eq / `52.4%` cr, ECE `0.0169` eq) and was activated off `stub_cnn2@1` — bringing us to 9 / 10 live trained models and 5 / 5 positive-IC vote models.** Verified live `score_slot(cnn2@7)` in `9.76s`. Retrained `meta_learner@9` (`drop_vote_slots: []`, all 5 votes): `+0.0010` IC / `0.2861` Huber — kept stronger **`meta_learner@7`** (`+0.0102` IC / `0.2846` Huber) active while all 5 live vote models feed `rules_daily` consensus & `RISK_DISAGREE` directly. |
| **Last session** | S32 ([handoff](docs/handoffs/2026-12-14_s32_exp028_cnn2_structured_events.md)) |
| **DB / Live** | Migrations through **018**. Scheduler restarted (`\quant_trader\scheduler`). **Active paper slots (9 trained + 1 stub):** `svm_relevance@1`, `llm_news@2`, `delta_mlp@1`, `vote_mlp@4`, `vote_cnn1@6`, **`vote_cnn2@7`**, `vote_polymarket@4`, `vote_transformer@4`, `meta_learner@7`; stub: `stub_market_transformer@1` (`market_transformer@3` waiting on `min_paper_fills: 300`). |
| **Git** | `EXP-028` committed (`a05714c`) and pushed to `origin/vibe/quant_trader`. |

---

## CHECKPOINT: v35 / 2026-12-13 (Session 31, EXP-027 — 1D Temporal ResNet `vote_cnn1@6` activated, `vote_cnn2@5/@6`, `meta_learner@8`)

| | |
|---|---|
| **Phase** | **EXP-027 COMPLETE (D-095):** Verified the live paper model chain (`slots.run_chain`, 790/790 finite `meta_scores`, 3m 10s), diagnosed & fixed `vote_cnn1` and `vote_cnn2` structural bottlenecks, and upgraded both to 1D Temporal Residual CNNs. **`vote_cnn1@6` achieved first-ever positive OOF IC on both markets (`+0.0360` overall, `+0.0376` eq, `+0.0387` cr, eq LL `1.0778 < 1.0833` prior, ECE `0.0143`) and was activated off `stub_cnn1@1` (now 8 / 10 live trained models, 4 / 5 vote slots positive IC).** `vote_cnn2@5` (`-0.0441`) and `@6` (`-0.0345`) improved density & IC but remained negative — kept on `stub_cnn2@1`. Retrained `meta_learner@8` (`drop_vote_slots: [cnn2]`, 4 votes): lower LL (`0.7042` vs `0.7077`) and Brier (`0.2546` vs `0.2553`), lower Spearman IC (`+0.0005` vs `+0.0102`) — kept `meta_learner@7` active. |
| **Last session** | S31 ([handoff](docs/handoffs/2026-12-13_s31_exp027_1d_cnns.md)) |
| **DB / Live** | Migrations through **018**. Scheduler restarted (`\quant_trader\scheduler`). **Active paper slots (8 trained + 2 stubs):** `svm_relevance@1`, `llm_news@2`, `delta_mlp@1`, `vote_mlp@4`, **`vote_cnn1@6`**, `vote_polymarket@4`, `vote_transformer@4`, `meta_learner@7`; stubs: `stub_cnn2@1`, `stub_market_transformer@1`. |
| **Git** | `EXP-027` committed (`fbe3298`) and pushed to `origin/vibe/quant_trader`. |

---

## CHECKPOINT: v34 / 2026-12-13 (Session 30, EXP-026 — `labels.version = 2`, 2016–2020 crypto backfill, aux heads & positive-IC `vote_transformer@4` + `meta_learner@7`)

| | |
|---|---|
| **Phase** | **EXP-026 COMPLETE (D-094):** Backfilled 30,825 free Yahoo Finance historical crypto daily bars (2016–2025, 25 coins) + 2,767,216 historical crypto features, built `labels.version = 2` (`barrier_mult = 0.75`, 6.6× more directional BTC days, 3.5× more directional SPY days; `v1` untouched), added training-only continuous return aux head (`0.35`) to full-sized `cnn1`/`cnn2`/`transformer`, and upgraded `meta_learner --compact` with `_xs`/`_xs_sec`, `delta_mlp` deltas, and `drop_vote_slots: [cnn1, cnn2]`. **First-ever positive OOF IC on both `vote_transformer@4` (`+0.0373`, eq `+0.0859`) and `meta_learner@7` (`+0.0102` across 790,621 tokens, LL `0.7077`), plus huge jumps on `vote_mlp@4` (`+0.1187`, eq `+0.1627`, cr `+0.0995`) and `vote_polymarket@4` (`+0.0688`, eq `+0.1187`).** |
| **Last session** | S30 ([handoff](docs/handoffs/2026-12-13_s30_exp026_v2_labels_aux_meta.md)) |
| **DB / Live** | Migrations through **018**. Scheduler running (`\quant_trader\scheduler`). **Active paper slots (7 trained + 3 stubs):** `svm_relevance@1`, `llm_news@2`, `delta_mlp@1`, **`vote_mlp@4`**, **`vote_polymarket@4`**, **`vote_transformer@4`**, **`meta_learner@7`**; stubs: `stub_cnn1@1`, `stub_cnn2@1`, `stub_market_transformer@1` (`market_transformer@3` waiting on 300 paper fills). |
| **Git** | `EXP-026` code, 3 new test suites (`test_backfill_crypto_bars.py`, `test_vote_aux_head.py`, `test_meta_compact.py`), `D-094`, and `EXP-026` docs committed cleanly on `vibe/quant_trader` (`ruff check .` + targeted `pytest` green). |

### Next exact task
1. **Push check (Dom):** Push `EXP-026` commit on `vibe/quant_trader` to `origin` on Dom's OK.
2. **Monitor live paper run:** Verify the first daily `rules_daily` / model chain run using the newly active `vote_mlp@4`, `vote_polymarket@4`, `vote_transformer@4`, and `meta_learner@7`.
3. **Operational carry-overs:** Market-hours (`10:00–15:15 ET`) `$1` live smoke test (`QT_LIVE_SMOKE=1 python -m pytest tests/test_live_smoke.py -s`); confirm first `exec_preopen` with equity holdings (D-075).

### Open questions for Dom
- [ ] Push `EXP-026` commit on `vibe/quant_trader` to `origin`?
- [ ] Carried: BTC held at 10.0% by the order breaker; a fractional backtest variant; crypto volume source

---

## Prior checkpoints

## CHECKPOINT: v33 / 2026-12-12 (Session 28, Stage B promoted on paper + EXP-025 stubbed-model tuning + collector dive)

| | |
|---|---|
| **Phase** | **Stage B promoted + EXP-025 complete:** Committed & pushed Stage B (`e81ab25`), activated 4 winning Stage B models on paper (`llm_news@2`, `delta_mlp@1`, `vote_mlp@3`, `vote_polymarket@3`), implemented & trained targeted upgrades for the 4 stubbed models (`vote_cnn1@4`, `vote_cnn2@3`, `vote_transformer@3`, `meta_learner@6`; `EXP-025`), and investigated today's collector notifications (root cause: 2h Alpaca Saturday outage 19:11–21:23 UTC; all 26 collectors currently `ok`). |
| **Last session** | S28 ([handoff](docs/handoffs/2026-12-12_s28_stubbed_tuning_and_collector_dive.md)) |
| **DB / Live** | Migrations through **018**. **Active paper slots (5 trained + 5 stubs):** `svm_relevance@1`, **`llm_news@2`**, **`delta_mlp@1`**, **`vote_mlp@3`**, **`vote_polymarket@3`**; stubs: `stub_cnn1@1`, `stub_cnn2@1`, `stub_transformer@1`, `stub_meta@1`, `stub_market_transformer@1` (`market_transformer@3` waiting on 300 paper fills). |
| **Git** | Stage B pushed (`e81ab25`). `EXP-025` code, 4 new test files (108/108 model+config tests green, `ruff` clean), and `EXP-025` docs uncommitted locally on `vibe/quant_trader` — ready to commit after Dom's review. |

### Next exact task
1. **Review & commit EXP-025:** Dom reviews `EXP-025` results and decides whether to commit the `EXP-025` code/tests/docs (and whether to keep or revert any config flags like `cnn1.separate_market_models`).
2. **Optional collector hygiene patches:** Mark Polymarket `HTTP 410 Gone` closed markets as permanently synced (silences 180 daily warnings) and confirm scheduler alert coalescing / `apscheduler` muting during external Alpaca outages.
3. **Next model iteration (when ready):** Shrink `vote_cnn1` channels for split mode (`[16, 32, 64, 128]`), and feed `meta_learner` only active positive-IC votes (`vote_mlp@3`, `vote_polymarket@3`) + richer per-asset technical/momentum features.
4. **Operational carry-overs:** Market-hours (`10:00–15:15 ET`) `$1` live smoke test (`QT_LIVE_SMOKE=1 python -m pytest tests/test_live_smoke.py -s`); confirm first `exec_preopen` with equity holdings (D-075).

### Open questions for Dom
- [ ] Commit `EXP-025` code + tests + scorecard locally (and push)?
- [ ] Patch Polymarket `HTTP 410` closed-market skip + verify Alpaca outage alert coalescing?
- [ ] Carried: BTC held at 10.0% by the order breaker; a fractional backtest variant; crypto volume source

---

## Prior checkpoints

## CHECKPOINT: v32 / 2026-12-10 (Session 27, Full-System Upgrade Stage A + Stage B complete)

| | |
|---|---|
| **Phase** | **Stage A & Stage B COMPLETE (D-093, EXP-024):** Dual-GPU Windows infrastructure (`comm.py`, `parallel.py`, `--gpus 0,1` fold queues), 2-expert MoE `llm_news@2` + 114,805 pre-holdout digests, standalone `delta_mlp@1` slot + 3,622-day `vote_panel` backfill, `vote_cnn1@3` 2× scale + `silu`/focal loss, and full Stage B dual-GPU retrains (`vote_mlp@3`, `vote_cnn1@3`, `vote_polymarket@3`, `vote_transformer@2`, `vote_cnn2@2`, `meta_learner@5`). |
| **Last session** | S27 ([handoff](docs/handoffs/2026-12-10_s27_stage_a_b_upgrade.md)) |
| **DB / Live** | Migrations through **018**. Active slots unchanged (never auto-activated): `svm_relevance@1`, `llm_news@1`; all vote/delta/meta/market_transformer slots remain on stubs pending Dom's promotion decision. |
| **Git** | Stage A (`e23874a`) + Stage B code/tests (`a6e0462`, `deddbd2`) committed locally on `vibe/quant_trader`; remaining `configs/models.yaml` (`compile: "off"`) + Stage B docs/EXP-024 ready to commit locally — NOT pushed (needs Dom's OK). |

### Next exact task
1. **Commit Stage B:** Commit Stage B code + tests + docs locally on `vibe/quant_trader` after Dom's review.
2. **Model promotion decision:** Decide with Dom which Stage B models to activate from stubs (`llm_news@2`, `delta_mlp@1`, `vote_mlp@3`, `vote_polymarket@3`, `vote_cnn1@3`, `vote_transformer@2`, `vote_cnn2@2`, `meta_learner@5`, `market_transformer@3`).
3. **Push check:** Get Dom's OK to push local commits on `vibe/quant_trader` to `origin`.
4. **Operational carry-overs:** Market-hours (`10:00–15:15 ET`) `$1` live smoke test (`QT_LIVE_SMOKE=1 python -m pytest tests/test_live_smoke.py -s`); confirm first `exec_preopen` with equity holdings (D-075).

### Open questions for Dom
- [ ] Commit Stage B changes locally?
- [ ] Which Stage B models should we activate on paper?
- [ ] OK to push local commits on `vibe/quant_trader`?
- [ ] Carried: BTC held at 10.0% by the order breaker; a fractional backtest variant; crypto volume source

---

## Prior checkpoints

## CHECKPOINT: v31 / 2026-12-09 (Session 26, Quant Pipeline Terminal Dashboard built & live)

| | |
|---|---|
| **Phase** | **Dashboard built & live** (`http://127.0.0.1:8420`, D-092): FastAPI + WebSocket backend (`src/qt/dashboard/`), React/TypeScript/Three.js terminal SPA (`dashboard/`), migration **018** (`pipeline_controls` + `pipeline_commands`). **Next:** Dom review + commit; then Phase 11 / v3 model upgrades. |
| **Last session** | S26 ([handoff](docs/handoffs/2026-12-09_s26_dashboard.md)) |
| **DB / Live** | Migrations through **018** (`pipeline_controls` + `pipeline_commands`). Active slots: `svm_relevance@1`, `llm_news@1`. Dashboard launcher: `python scripts/run_dashboard.py`. |
| **Git** | `vibe/quant_trader` has uncommitted dashboard files + 32 prior local commits ahead of `origin` — NOT pushed (needs Dom's OK) |

### Next exact task
1. **Dashboard check & commit:** Dom inspects `http://127.0.0.1:8420` across `HOME`, `PORTFOLIO`, `HEALTH`, `QUANT MODELS`, then commit dashboard files cleanly.
2. **Push check:** Get Dom's OK to push local commits on `vibe/quant_trader` to `origin`.
3. **Optional v3 model upgrades:** `market_transformer v3` (unified `y_fav >= 0` target) and `meta_learner v3` (lean `QuantileRankGauss` per-asset subset + 3 OOF votes + HMM regime).
4. **Operational carry-overs:** Market-hours (`10:00–15:15 ET`) `$1` live smoke test (`QT_LIVE_SMOKE=1 python -m pytest tests/test_live_smoke.py -s`); confirm first `exec_preopen` with equity holdings (D-075).

### Open questions for Dom
- [ ] Any visual or data tweaks wanted on the dashboard before committing?
- [ ] OK to push local commits on `vibe/quant_trader`?
- [ ] Carried: BTC held at 10.0% by the order breaker; a fractional backtest variant; crypto volume source

---

## Prior checkpoints

## CHECKPOINT: v30 / 2026-12-07 (Session 25, Phase 8 gate passed + Phases 9 & 10 built & v1/v2 trained — Phase 11 next)

| | |
|---|---|
| **Phase** | **Phase 8 exit gate PASSED** (`svm_relevance@1` + `llm_news@1` running live). **Phase 9 & Phase 10 built, code-reviewed, and all unblocked v1/v2 models trained & registered** (`EXP-018`..`EXP-023`, `EXP-003`). **Next: Phase 11 (Go-Live) questioning** (`docs/interrogation/11_go_live.md`) |
| **Last session** | S25 ([handoff](docs/handoffs/2026-12-07_s25_phases8_9_10_v1_complete.md)) |
| **DB / Live** | Migrations through **017** (`polymarket` + `crypto_l2` live). Active slots: `svm_relevance@1`, `llm_news@1`; vote/meta/market_transformer safely on stubs while v3 optimizations & 6m news/300-fill gates accrue. All GPU slots pinned to **RTX 5070 (`gpu: 0`)** (D-088) |
| **Workflow** | Parallel `master`/`slave`/`code-reviewer` subagent workflow **ENABLED** (D-086); Main owns shared contracts, migrations, training, and git mutations |
| **Git** | `vibe/quant_trader` clean, **32 local commits ahead of `origin` — NOT pushed** (needs Dom's OK) |

### Next exact task
1. **Phase 11 (Go-Live) questioning:** Work through `docs/interrogation/11_go_live.md` one question at a time with Dom and write `docs/components/11_go_live.md`.
2. **Push check:** Get Dom's OK to push local commits on `vibe/quant_trader` to `origin`.
3. **Optional v3 model upgrades (after Phase 11 spec):** `market_transformer v3` (unified `y_fav >= 0` target to fix buy/sell sign-mixing from `EXP-023`) and `meta_learner v3` (lean `QuantileRankGauss` per-asset subset + 3 OOF votes + HMM regime).
4. **Operational carry-overs:** Market-hours (`10:00–15:15 ET`) `$1` live smoke test (`QT_LIVE_SMOKE=1 python -m pytest tests/test_live_smoke.py -s`); confirm first `exec_preopen` with equity holdings (D-075).

### Open questions for Dom
- [ ] Start Phase 11 Go-Live Q&A (`docs/interrogation/11_go_live.md`)?
- [ ] OK to push local commits on `vibe/quant_trader`?
- [ ] Carried: BTC held at 10.0% by the order breaker; a fractional backtest variant; crypto volume source

---

## Prior checkpoints

## CHECKPOINT: v29 / 2026-12-02 (Session 22, Phase 7 gate passed + Phase 8 step 2 SVM)

| | |
|---|---|
| **Phase** | **Phase 7 gate passed** (12-01 18:30 stub cycle ok). Phase 8: step 2 (SVM) built (D-079), waiting for Dom's check + the commit. Migration 015 applied; the 8-K backfill is running. Phase 4 gate 7: day 1 ok |
| **Last session** | S22 ([handoff](docs/handoffs/2026-12-02_s22_phase7_gate_svm.md)) |
| **Paper** | `PA3F45...`, $10k. The $1 smoke test missed its 12-01 window, so rerun it in market hours |
| **Git** | step 2 committed locally, not pushed |

### Next exact task
1. (done) Step 2 committed.
2. Backfill `pending` 0, then `python -m qt.models.svm.job --fit` (the first real fit, an EXP row), then activate it on the `svm` slot (D-080) and check the next 18:30 `article_relevance` rows.
3. Phase 4 gate 7 checks (12-01, 12-02); the first `exec_preopen` with holdings (D-075); the $1 smoke test in market hours.
4. Phase 8 step 3 (the LLM trunk).

### Open questions for Dom
- [x] SVM activation under D-063: **(a)**: activate the 8-K-trained SVM on RSS (D-080)
- [ ] Carried: BTC held at 10.0% by the order breaker; a fractional backtest variant; crypto volume source

---

## CHECKPOINT: v28 / 2026-12-01 (Session 21, step G confirmed + 8c futures variant)

| | |
|---|---|
| **Phase** | Phase 6/7: step G done (the scheduler has the exec jobs since 12-01 02:48 UTC). **The first stub cycle is 12-01 18:30 ET** (the Phase 7 gate). Phase 8: plan approved (D-072), step 0 done (D-073), + 8c futures variant (D-074). Phase 4 gate 7: day 1 ok |
| **Last session** | S21 ([handoff](docs/handoffs/2026-12-01_s21_stepG_futures_variant.md)). There's no S20 handoff; its work is in the commits |
| **Paper** | Reset: account `PA3F45...`, $10k. The Alpaca MCP server has the new keys (reconnect with `/mcp`) |
| **Git** | pushed through `2b142f2`; the smoke-test commit is local |

### Next exact task
1. 12-01, 10:00–15:15 ET: run `QT_LIVE_SMOKE=1 python -m pytest tests/test_live_smoke.py -s`.
2. After 12-01 18:30 ET: check `model_votes`, `meta_scores`, `runs.model_versions` (Phase 7 gate).
3. Phase 4 gate 7 checks for 12-01 and 12-02.
4. The first `exec_preopen` with holdings: fractional DAY stops accepted? (D-075; this replaces the pre-open probe)
5. After the 18:30 check: apply migration 015, then run the 8-K backfill (`--source edgar_8k`, repeat until `pending` 0).
6. Phase 8 step 2: the SVM. Steps 1 + 1b are built (D-077, D-078).

### Open questions for Dom
- [x] 8c questioning done (D-076), spec `docs/components/08c_futures_variant.md`
- [ ] Carried: BTC held at 10.0% by the order breaker; a fractional backtest variant; crypto volume source

---


## CHECKPOINT: v27 / 2026-11-29 (Session 19, Phase 7 two-job gate + Phase 8 questioning)

| | |
|---|---|
| **Phase** | Phase 7: the two-job gate **passed** (`c5cc2e1`). Only the paper cycle through stubs (step G) is still open. Phase 8: questioning done (D-071), spec `docs/components/08_news_models.md`, build after the Phase 7 gate. Phase 4 gate 7 still open |
| **Last session** | S19 ([handoff](docs/handoffs/2026-11-29_s19_phase8_questioning.md)) |
| **Workflow** | **Subagents disabled** (CLAUDE.md). The plan gate holds: Dom approves the Phase 8 build plan before any code |
| **Git** | pushed through `c5cc2e1`; the S19 docs commit is local |
| **Scheduler** | still the **old** job set. Step G is deferred until after Monday's probe (Dom agreed) |

### Next exact task
1. **Mon 11-30, market hours: the paper order probe** + bracket buy + cancel-then-sell timing. Pre-open Tue: a fractional DAY stop at 09:00. Then the $1 live smoke test.
2. Dom: paper reset to $10k, and set the PC to never sleep. Then **step G Mon evening**, and check the first 18:30 run (`model_votes`, `meta_scores`, `runs.model_versions`).
3. Phase 4 gate 7 checks (11-30, 12-01, 12-02). Then the Phase 8 build plan (approval first).

### Open questions for Dom
- [x] S19 pushed
- [x] `llm.max_finetune_hours` = **48** (Dom, S19)
- [x] nano-gpt_manual: `origin/manual-models`, `fundamentals/nano-gpt_manual/`
- [ ] Carried: BTC held at 10.0% by the order breaker; a fractional backtest variant; crypto volume source

---


## CHECKPOINT: v26 / 2026-11-29 (Session 18, Phase 7 build)

| | |
|---|---|
| **Phase** | Phase 7 built (D-068..070), green. Exit gate open: two toy jobs at once (RAM guard refused, Bloons bot running) and the paper cycle through stubs (at step G). Phase 6: probe Mon 11-30, then step G. Phase 4 gate 7 still open |
| **Last session** | S18 ([handoff](docs/handoffs/2026-11-29_s18_phase7_build.md)) |
| **Workflow** | **Subagents disabled** (CLAUDE.md, Dom: low usage). Plans: `docs/plan/07_scaffolding_build_plan.md`, `06_executor_build_plan.md` |
| **Git** | pushed through `e71d87d`; S18 commits local, **not pushed** |
| **DB** | migrations through 014 on live; stubs register on the first 18:30 `rules_daily` after step G |
| **Env** | torch 2.11+cu128 + triton-windows 3.7.1 now in the conda `ai` env (D-069); torch.compile OK on both GPUs |
| **Scheduler** | still the **old** job set; exec jobs (and the slot chain) start only on restart (step G) |

### Next exact task
1. **Mon 11-30, market hours: the paper order probe** + bracket buy + cancel-then-sell timing. Pre-open Tue: a fractional DAY stop at 09:00. Then the $1 live smoke test.
2. With the Bloons bot/game closed: `python -m pytest tests/test_train_step4.py -k two_toy` (Phase 7 gate).
3. Phase 4 gate 7 checks; then step G (restart the scheduler with exec jobs; paper reset to $10k). Check the first 18:30 run's `model_votes`, `meta_scores`, `runs.model_versions` (Phase 7 gate).

### Open questions for Dom
- [ ] Push S18?
- [ ] Two-job gate: close the Bloons bot for a run, or wait for the 12-10 RAM upgrade?
- [ ] Carried: BTC held at 10.0% by the order breaker; a fractional backtest variant; paper reset to $10k; LLM size; crypto volume source

---


## CHECKPOINT: v25 / 2026-11-29 (Session 17, Phase 6 verify pass + step 5)

| | |
|---|---|
| **Phase** | Phase 6: steps 1–5 built, verify pass clean (D-067). Next: push (Dom's OK), then the paper probe. Phase 4 gate 7 still open (`labels_daily` on 11-30, 12-01, 12-02) |
| **Last session** | S17 ([handoff](docs/handoffs/2026-11-29_s17_verify_step5.md)) |
| **Workflow** | Follow `docs/plan/AGENTIC_WORKFLOW.md`. Plan: `docs/plan/06_executor_build_plan.md` |
| **Git** | `vibe/quant_trader` committed through step 5 (`668d089` fix, then feat), **not pushed** (S15–S17, since `d5bf16f`) |
| **Scheduler** | The running service has the **old** job set; exec jobs start only on restart (step G) |
| **Tests** | 1093 passed, ruff clean |

### Next exact task
1. Push S15–S17 (needs Dom's OK).
2. **Mon 11-30, market hours: the paper order probe** + a bracket buy on a held name + the cancel-then-sell timing. Pre-open Tue: a fractional DAY stop at 09:00. Then the $1 live smoke test.
3. Phase 4 gate 7 checks; then step G (restart the scheduler with the exec jobs; paper reset to $10k).

### Open questions for Dom
- [ ] OK to commit? Push S15–S17?
- [ ] Carried: BTC held at 10.0% by the order breaker; a fractional backtest variant; paper reset to $10k; LLM size; crypto volume source

---



## CHECKPOINT: v24 / 2026-11-29 (Session 16, Phase 6 executor jobs + report)

| | |
|---|---|
| **Phase** | Phase 6: build steps 1–4 done (D-066). Next: the verify pass, then the paper probe. Phase 4 gate 7 still open (`labels_daily` on 11-30, 12-01, 12-02) |
| **Last session** | S16 ([handoff](docs/handoffs/2026-11-29_s16_executor_jobs.md)) |
| **Workflow** | Follow `docs/plan/AGENTIC_WORKFLOW.md`. Plan: `docs/plan/06_executor_build_plan.md` (step V next) |
| **Git** | `vibe/quant_trader` at `2177009`, **not pushed** (7 commits since `d5bf16f`) |
| **Scheduler** | The running service has the **old** job set; exec jobs start only on restart (step G). Don't restart before the probe and the verify pass |
| **Bar** | EXP-001b: Sharpe 0.69 after 1× costs (D-065), and SPY buy-and-hold 0.82 |
| **Tests** | 1065 passed, ruff clean (full suite ~6.5 min) |

### Next exact task
1. **Verify pass** (all Sonnet): Code Review 1 → Debugger 1 (money paths), Code Review 2 → Debugger 2 (spec + hard rules), QA (pytest/ruff). Loop until clean.
2. **Mon 11-30, market hours: the paper order probe** + the 2 extra checks in the S16 handoff. Pre-open Tue: a fractional DAY stop at 09:00. Then the $1 live smoke test.
3. Phase 4 gate 7 checks; then step G (restart the scheduler with the exec jobs; paper reset to $10k).

### Open questions for Dom
- [ ] D-066 (4): no broker stop while an order on that name rests (until fill or the 15:30 sweep; up to 24 h for crypto). OK?
- [ ] D-066 (5): the 09:00 stress re-run is alert-only until an intraday stress feed exists. OK?
- [ ] Push the S15–S16 commits?
- [ ] Carried: BTC held at 10.0% by the order breaker; a fractional backtest variant; paper reset to $10k; LLM size; crypto volume source

---


## CHECKPOINT: v23 / 2026-11-29 (Session 15, Phase 6 executor build)

| | |
|---|---|
| **Phase** | Phase 6: questioning done (D-062); build steps 1, 2, 3a done. Phase 4 gate 7 still open (`labels_daily` on 11-30, 12-01, 12-02) |
| **Last session** | S15 ([handoff](docs/handoffs/2026-11-29_s15_executor_build.md)) |
| **Workflow** | Follow `docs/plan/AGENTIC_WORKFLOW.md` (Dom's agent architecture). Plan: `docs/plan/06_executor_build_plan.md` |
| **Git** | `vibe/quant_trader` at `39f6340`, **not pushed** (5 commits since `d5bf16f`) |
| **Data** | Migration 012 applied; features through 2026-11-28 incl. the holdout period for all assets |
| **Bar** | **EXP-001b: Sharpe 0.69 after 1× costs** (D-065) and SPY buy-and-hold 0.82 (D-061) |
| **Tests** | 1039 passed, ruff clean |

### Next exact task
1. **Mon 11-30, market hours: the paper order probe** (approved). Fractional stops are contradictory in Alpaca's docs; the result decides step 3b. Pre-open Tue: a fractional DAY stop at 09:00.
2. Step 3b: the executor jobs (09:00 / 09:45 / fills / 15:30) + scheduler + watchdog. Then step 4 and the verify pass.
3. Phase 4 gate 7 checks.

### Open questions for Dom
- [ ] Push the S15 commits?
- [ ] BTC is held at 10.0% (not 10.2%) by the 10%-of-NAV single-order breaker: OK?
- [ ] A fractional-share backtest variant?
- [ ] Paper reset to $10k: deferred by Dom "until it matters" (D-065); needed before the 10-session run counts
- [ ] Carried: LLM size, crypto volume source

---

## CHECKPOINT: v22 / 2026-11-28 (Session 14, Phase 5 rules engine + EXP-001)

| | |
|---|---|
| **Phase** | Phase 5: all three exit gates met, EXP-001 = RETAIN as the bar. Awaiting Dom's scoring. Phase 4 gate 7 still open (`labels_daily` on 11-30, 12-01, 12-02) |
| **Last session** | S14 ([handoff](docs/handoffs/2026-11-28_s14_rules_engine_exp001.md)) |
| **Git** | `manual-transformer`, S10–S14 committed locally (`049c6b3` to HEAD), **nothing pushed** |
| **Data** | + SHY/GLD/DBC/VTI bars from 2016 and per-asset features through 2025-11-30 (D-059) |
| **Service** | Dom shut the PC down 2026-11-28 evening (PSU swap for 2nd GPU). **Check the scheduler restarted and catch up missed daily jobs** |
| **Tests** | 974 passed and ruff clean at `23e13ac`; rules tests green at `fbeaf56` |

### Next exact task
1. After reboot: check the scheduler task `\quant_trader\scheduler`, then run any missed 11-28/11-29 daily collectors by hand.
2. Dom scores EXP-001 (`experiments/EXP-001_momentum_baseline/results.md`). Then push, with his OK.
3. Phase 4 gate 7 checks; then Phase 6 (executor).

### Open questions for Dom
- [ ] EXP-001 satisfied? OK to push?
- [ ] Keep the active-tier c bars (0.62–0.75) for the meta learner? Equity momentum c is flat at about 0.47.
- [ ] Holdout-period features for the 4 new ETFs need a `--since 2025-12-01` build before the holdout is ever used.
- [ ] Alpaca paper reset to $10k (Dom, dashboard)
- [ ] Carried: LLM size, crypto volume source

---

---

## CHECKPOINT: v21 / 2026-11-28 (Session 13, Phase 4 labels build)

| | |
|---|---|
| **Phase** | Phase 4: gates 1–6 and 8 pass. Open: 7 (`labels_daily` unattended for 3 sessions, from 11-30). Phase 12 gates 1 and 5 skipped (Dom) |
| **Last session** | S13 ([handoff](docs/handoffs/2026-11-28_s13_labels_build.md)) |
| **Git** | `manual-transformer` at `cd01e0d`; S10–S13 work uncommitted |
| **Data** | `labels` 1,748,941 rows (migration 011, D-056); features 2016-01-01 → 2026-11-26 |
| **Service** | Windows scheduler restarted 2026-11-28 09:25Z with `labels_daily` (19:30 ET). Missed 11-27/28 daily feeds caught up by hand |
| **Tests** | 817 passed, ruff clean |

### Next exact task
1. Gate 7: check `labels_daily` ran `ok` on 11-30, 12-01 and 12-02. Phase 4 then closes.
2. Phase 5 rules-engine build (`docs/components/05_rules_engine.md`), then EXP-001.

### Open questions for Dom
- [ ] Commit S10–S13 work?
- [ ] m = 1.5 leaves ~84% of labels at 0: keep it, or revisit at the first model?
- [ ] Alpaca paper reset to $10k (Dom, dashboard)
- [ ] Carried: LLM size, crypto volume source

---

### v20 / 2026-11-28 (Sessions 11–12, Phase 12 build)
- Phase 12 gates 2, 3, 4, 6, 7 pass; Windows scheduler service, watchdog fix D-055, `verify_setup`, 814 passed. [Handoff](docs/handoffs/2026-11-28_s12_windows_build.md)
### v19 / 2026-11-26 (Session 10, Phase 5 questioning)
- Phase 5 Q1–Q10 (D-052), spec `docs/components/05_rules_engine.md`; defaults accepted in D-053. [Handoff](docs/handoffs/2026-11-26_s10_rules_questioning.md)
### v18 / 2026-11-26 (Session 09, Windows setup)
- Windows home in conda `ai` (D-047/D-048), Phase 12 + Phase 4 questioning (D-049/D-050), Phase 4 DB-free build (D-051), 804 passed. Mac DB down 11-27. [Handoff](docs/handoffs/2026-11-26_s09_windows_setup.md)
### v17 / 2026-11-27 (Session 08, Phase 3 exit gate check)
- Exit gate 6/7; alert mute D-046 `c67453b`; scheduler PID 89957. [Handoff](docs/handoffs/2026-11-27_s08_exit_gate_check.md)

### v16 / 2026-11-26 (Session 07, Phase 3 build step 5c)
- Survivorship (D-043, migration 010), rebuild verified, fundamentals v2 (D-045), `build --only`. Pushed through `c3ac2fa`. [Handoff](docs/handoffs/2026-11-26_s07_survivorship_step5c.md)
### v15 / 2026-11-26 (Session 05, Phase 3 build step 5b)
- Build/matrix/jobs, migration 009, D-042; inflation v2 (D-041b). `d8c37b4`/`70b05bf`/`153e9ad` on origin.
### v14 / 2026-11-26 (Session 05, Phase 3 build step 5a)
- Regime (quadrant, HMM, stress), normalization, masks, staleness (D-040). Pushed as `8bab645`/`97ba2f2`.
### v13 / 2026-11-26 (Session 04, Phase 3 build step 4b)
- Event clock + crypto structure (D-039), SoSoValue envelope fix. Pushed as `89f522d`/`6cbfad0`.
### v12 / 2026-11-26 (Session 04, Phase 3 build step 4a)
- 57 market features (`features/market.py`), ALFRED fixes, D-038. Pushed as `509f639`.
### v11 / 2026-11-26 (Session 04, Phase 3 build step 3)
- Fundamentals, ranks, composites, EDGAR top-up + predecessor CIKs, D-037. Pushed as `32ad4b8`.
### v10 / 2026-11-26 (Session 04, Phase 3 build step 2)
- 35 per-asset price features, per-feature readiness, D-036. Pushed as `498b7f2`.
### v9 / 2026-11-26 (Session 04, Phase 3 questioning + build step 1)
- Q1–Q9 answered, spec `docs/components/03_features.md`, D-033 to D-035: top-up, migration 008, registry/inputs/adjust, identity overrides. [Handoff](docs/handoffs/2026-11-26_s04_features_questioning.md)
### v8 / 2026-11-26 (Session 03e, Phase 2 build step 5)
- Phase 2 build complete (5 of 5): yfinance, corp actions, EDGAR facts, earnings, Congress, crypto structure, SoSoValue collector (D-031, D-032). `32c5117`/`e147c04` pushed, `308483b` not. [Handoff](docs/handoffs/2026-11-26_s03e_collectors_build_rest.md)
### v7 / 2026-11-26 (Session 03d, Phase 2 build step 4)
- Alpaca bars/assets, S&P 500 membership as securities, aliases, migration 007, D-030. Committed as `eca541a`, pushed. [Handoff](docs/handoffs/2026-11-26_s03d_collectors_build_prices.md)
### v6 / 2026-11-25 (Session 03c, Phase 2 build step 3)
- FRED/ALFRED all vintages (186k rows), HY archive, migration 006, D-029. Committed as `ba2804b`. [Handoff](docs/handoffs/2026-11-25_s03c_collectors_build_fred.md)
### v5 / 2026-11-25 (Session 03b, Phase 2 build step 2)
- News loop, Fed RSS, scheduler, launchd service (paper). Committed as `434e551`. [Handoff](docs/handoffs/2026-11-25_s03b_collectors_build_news_scheduler.md)
### v4 / 2026-11-25 (Session 03, Phase 2 build step 1)
- Migration 005, `collect/{pit,http,base}.py`, `db/pit.py`, PIT + no-lookahead tests. Committed as `34fbe52`. [Handoff](docs/handoffs/2026-11-25_s03_collectors_build_foundations.md)
### v3 / 2026-11-25 (Session 02, Phase 2 questioning)
- Phase 1 closed (pushes confirmed). Phase 2 questioning done, spec `docs/components/02_collectors.md`, D-021 to D-026. [Handoff](docs/handoffs/2026-11-25_s02_collectors_questioning.md)
### v2 / 2026-11-25 (Session 01, build)
- Phase 1 built: config, run_id, logging, ntfy alerts, calendar, migrations 001–004, backup job. 55 tests green. Committed in S02 as `9788e9c`.

### v1 / 2026-11-25 (Session 01, questioning)
- Phase 1 questioning done and the build spec written (D-012 to D-018). Commit `5e6985a`.

### v0 / 2026-11-25 (Session 00)
- Phase 0 (Framework) done: repo, docs, folder tree and branch.
- Next task was the Phase 1 questioning, which was completed in S01.
- [Handoff](docs/handoffs/2026-11-25_s00_framework.md)
