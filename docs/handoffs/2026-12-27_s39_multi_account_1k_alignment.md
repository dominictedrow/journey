# Handoff: S39 · 2026-12-28 · Multi-Account \$1,000 Isolation, `v1` Unattended Reactivation & `EXP-031` Backtest, `v2` `13/13 PASS` Data Gate, and `day_trader` `EXP-030` Dual-GPU OOF Specialists

**Phase:** Multi-Pipeline Paper Infrastructure (`portfolio_manager/v1`, `portfolio_manager/v2`, `day_trader`), `v2` Data Gate Remediation (`13/13 PASS`), `v1` Historical OOF Simulation (`EXP-031`), and `day_trader` Dual-GPU Training (`EXP-030`) (`D-103`, `D-104`)
**Session goal:** (1) Isolate `v1`, `v2`, and `day_trader` onto three separate `\$1,000` Alpaca paper accounts and reactivate `v1` unattended for a 1-month benchmark; (2) run a `2021–2025` (`1,233`-session) out-of-fold historical simulation of `portfolio_manager/v1` (`EXP-031`); (3) remediate all 8 failing `portfolio_manager/v2` Data Gate datasets to `13 / 13 PASS` (keeping `data_gate.json` unsigned until Dom says `"OK to train"`); (4) backfill Option B `1m` data and run dual-GPU (`cuda:0` + `cuda:1`) training on `day_trader` (`EXP-030`); and (5) commit and push everything on `vibe/quant_trader`.
**Outcome:** ✅ `v1` live + `EXP-031` complete; `v2` `13/13 PASS` (`349/349` pytest green, unsigned); `day_trader` `EXP-030` Phases 1–6 complete (`65.96M` `1m` bars, all 7 dual-GPU OOF specialists + 2-seed `Graphormer` RL + untouched Q4-2026 OOS evaluation -> `REJECT`, `51/51` pytest green, `ruff` 0 errors); all committed & pushed to `origin/vibe/quant_trader`.

## What was done
- **Three Isolated `\$1,000` Alpaca Paper Accounts & `portfolio_manager/v1` Unattended Reactivation (`D-103`):**
  - Created three gitignored per-pipeline `.env` files (`portfolio_manager/v1/.env` -> `PA3BKC...`, `portfolio_manager/v2/.env` -> `PA3BRJ...`, `day_trader/.env` -> `PA3A19...`), inheriting shared secrets from root `.env`.
  - Aligned `v1` (`nav: 1000`, `epoch_start: 2026-12-28`, `fractional_equities: true`, 5-min `PolledStopIntent` stops), brought Docker `qt_db` (`:54320`) & `qt_db_backup` (`:54321`) up, reconciled `public.positions` to `0`, caught up collectors (`26/26` fresh), and restarted `\quant_trader\scheduler` (`Running`, all 10 scale-free checkpoints frozen).
  - Aligned `v2` (`allow_fractional_equities: true`, `initial_paper_equity_usd: 1000.0`, hybrid whole-share `bracket` / sub-share `DAY` + RTH watcher exits) and `day_trader` (`0.30`-share `SPY`/`SH` tranches routed via `AlpacaPaperExecutionClient` to `PA3A19...`).
- **`portfolio_manager/v1` `EXP-031` (`2021–2025` Out-of-Fold `\$1,000` Portfolio Backtest, `D-104`):**
  - Verified bit-exact alignment across all 19 OOF folds (`790,621` tokens) of `meta_learner@10` (`meta_learner_6e78888ac1fa`) and simulated `1,233` sessions (`2021-01-04..2025-11-28`, sealed `2025-12-01+` holdout untouched) under `D-100`/`D-103` Active Swing + `hmm_p_stress` v2 rules:
    - **`meta10_exp_oof` (`1×` VWAP):** `\$1,000 -> \$1,228.63` (**`+22.86%`**, `+4.29%` CAGR, **Sharpe `+0.598`**, **Sortino `+0.817`**, **Max DD `21.67%`**, `ECE 0.0116`, `2,838` fills; `2×`: `+18.53%` / `SR +0.512`; `3×`: `+15.77%` / `SR +0.430`), beating single-slice `meta10_fold_cal` (`+7.79%`, `SR +0.237`) by nearly 3×.
    - **Yearly:** `2021` **`+25.02%`** (`SR +2.167`, `6.03%` MDD); `2022` bear **`-19.49%`** (`\$1,250.16 -> \$1,006.54`, `21.29%` MDD vs `SPY` `25.36%` & `BTC` `66.80%`); `2023` **`+4.59%`** (`SR +1.464`, `3.18%` MDD, `DD10` half-size); `2024` **`+9.42%`** (`SR +1.739`, `2.68%` MDD, `DD10` half-size); `2025` **`+6.66%`** (`SR +1.265`, `4.47%` MDD).
- **`portfolio_manager/v2` Data Gate Remediation (`13 / 13 PASS`, Unsigned, `D-104`):**
  - Deployed two `Gemini Neon (High)` subagents to resolve all 4 `C5` PIT leaks and backfill all remaining datasets under Dom's approved free-tier choices (`approve_free_top_of_book_snapshots` & `approve_edgar_actuals_only`):
    - **`D1`:** `15,653,965` clean rows across `834` files (`798/798` `2016–2026` `1Day` + `36/36` core `2016–2026` `30Min`, `0` errors).
    - **`D2`:** `50` cross-sector S&P 500 stocks × `60` XNYS sessions O2-aligned RTH sub-bursts (`147,202` L1 quotes + `362,698` trades, `0` crossed/locked).
    - **`D4`:** Fixed `int64` ns parsing (`0 ns` drift) and streamed `105` daily OKX 400lv archives (`35` days across `BTC`/`ETH`/`SOL`) into `3,034,000` 10-level L2 rows (`0.101 GB`).
    - **`D5`:** Repaired Yahoo `1d` OHLC envelope inversions (`0` violations) and floored April-2020 negative WTI settlements to `0.01` in clean Parquet.
    - **`D6` + `D7` + `D11` (8-K) -> Unified `data/clean/articles.parquet`:** `429,573` deduplicated `2016–2026` articles (`95,364` strictly PIT SEC EDGAR Form 8-K filings + `331,674` full-body `D6` Alpaca News + `2,444` deduped `D7` GDELT + `91` exact-UTC FOMC statements).
    - **`D8`, `D9`, `D10`, `D11`, `D12`:** Added `INDPRO` (`15` ALFRED series, `11,087` rows); removed all `430` revised `gdp_qoq` rows (`0` remain in `D9`); fixed `D10` CFTC holiday/2018–19 & 2025 shutdown delays and `move_index` US bond-market close (`19:30:01Z > 19:17:15Z` on `2026-12-24`); backfilled `775/777` `D11` tickers (`1,740,059` XBRL-sanitized rows); fixed `D12` `2018-09-28` & `2023-03-17` PIT GICS reshuffles.
    - **Labels & Gate:** Rebuilt `data/labels/labels.parquet` (**`7,345,250` rows across `8,808` IDs & `30` label series**, incl. `7,992` `2016–2026` price-blind `article_relevance` rows), updated `reports/data_gate.json` to **`13 / 13 PASS`** (`ready_to_train_free_data: true`, **`signed_by: null`**, `is_gate_signed() == False`), verified `git diff contracts-v1 -- portfolio_manager/v2/contracts` empty, and passed **`349 / 349` CPU `pytest` tests (`0` failures)** + `ruff` `0` errors.
- **`day_trader` `EXP-030` Option B Backfill & Dual-GPU Specialist OOF Training (`Gemini Carbon (High)`, `D-104`):**
  - Junctioned `day_trader/{data,models}` to `D:\quant_pipeline\day_trader\{data,models}`, pre-registered `experiments/EXP-030_day_trader_hybrid_5y_1y_spy_1k/design.md`, and backfilled **`65,956,640` `1m` bars** (`12,080,449` 5-year `21`-ETF `1m` SIP + `53,843,121` 2026 `529`-stock SPX `1m` SIP + `33,070` Yahoo `1m` futures/`VIX`, plus `4.22M` rows in `dt.raw_*_1m`).
  - Built causal `data/processed_exp030/` tensor cache (`1,250` sessions, `479,270` RTH `1m` bars, `41,307` PIT news/digest events; zero-lookahead future-perturbation test passed, `51/51` `day_trader` pytest green).
  - Completed **Phase 4 Dual-GPU (`cuda:0` RTX 5070 + `cuda:1` RTX 5060) Purged Walk-Forward OOF training for all 7/7 specialists** (`302,890` `is_oof=True` bars + `22,740` frozen-dev OOS bars): `deltalag` OOF IC **`+0.0130` (`t=+7.15`)**, `fredformer` OOF IC **`+0.0070` (`t=+3.83`)** / OOS IC **`+0.0210`**, `mbo_fusion` OOS IC **`+0.0349`**, `macro_regime` OOS IC **`+0.0198`**, `tlob` OOS IC **`+0.0096`**, `sundial_flow` OOF IC `+0.0015`.
  - Completed **Phase 5 Dual-GPU 79-Node `GrandOrderGenGraphormer` (`Stage 1 IQL -> Stage 2 IQN-CVaR-PPO`, `cuda:0` seed `42` + `cuda:1` seed `137`)** on `254,380` OOF bars (`<= 2026-03-31`) + `48,510` purged pre-holdout OOF val bars (`2026-04-01..2026-09-30`), and **Phase 6 Strict Untouched OOS Evaluation (`2026-10-01..2026-12-24`, `60` sessions, `22,740` bars)**:
    - **OOS (`1x` / `2x` / `3x` costs):** `\$0.00` PnL (`0.00%` return, `0.00%` MDD, `0` fills, `42` candidate entries suppressed by `CbfQpSafetyShield` `\$0.12` flat hurdle, `100.0%` `60/60` flat by `15:55 ET` / `12:55 ET`) vs Q4 2026 intraday `1.50`-sh `SPY` buy-and-hold `-\$84.81` (`-8.48%`, `15.32%` MDD).
    - **Multiple-Testing:** `Panel CPCV(6, 2)` `PBO = 0.4000` (`< 0.50`), `Autocorrelated DSR = 0.0000`, `RAS = -0.023424` -> **Verdict: `REJECT`** (kept in `day_trader/models/exp030/`, not promoted to `models/active/`). Root causes documented in `experiments/EXP-030_day_trader_hybrid_5y_1y_spy_1k/results.md` (`1m` bar IC `~0.02–0.035` yields `~0.5–1.0 bps` = `\$0.04–\$0.09` < flat `\$0.12` CBF band, and `DeltaLag` saw only 9 months of 2026 500-stock `1m` bars).

## Files touched
| File | Change |
|---|---|
| `portfolio_manager/v1/**` | `D-103` `\$1,000` alignment + `scripts/exp031_meta10_backtest.py` + `experiments/EXP-031_meta10_active_swing_backtest/` |
| `portfolio_manager/v2/src/{ingest,labels,live}/**`, `tests/**`, `reports/**` | Wave 1–2 implementation, all 4 `C5` PIT fixes, Form 8-K historical news ingest, `7.35M`-row label builder, `13/13 PASS` unsigned `data_gate.json`, post-remediation `C1`–`C9` audit reports |
| `day_trader/{configs,scripts,src/dt,tests}/**`, `experiments/EXP-030_day_trader_hybrid_5y_1y_spy_1k/design.md` | `\$1,000` `SPY`/`SH` routing, `backfill_exp030.py`, Phases 3–6 causal cache, dual-GPU 7-specialist OOF trainer, 2-seed `Graphormer` `IQL -> IQN-CVaR-PPO` trainer, OOS `CPCV`/`DSR`/`RAS` evaluator |
| `DECISIONS.md`, `EXPERIMENTS.md`, `START_HERE.md` | Logged `D-103` & `D-104`, added `EXP-030` & `EXP-031`, updated top checkpoint to `v44` |

## Tests
- `portfolio_manager/v2`: `ruff check` **0 errors**; CPU-only `pytest` **`349 passed, 0 failed`**; `git diff contracts-v1 -- portfolio_manager/v2/contracts` empty; `is_gate_signed() == False`.
- `portfolio_manager/v1`: `ruff check` **0 errors**; CPU-only `pytest` **`83 passed, 0 failed`**; `verify_setup.py` **ALL PASS**.
- `day_trader`: `ruff check` **0 errors**; `51 passed, 0 failed` (`test_exp030_dataset_and_trainers.py` + full `day_trader/tests` suite).

## Decisions made (also in DECISIONS.md)
- `D-103`: Multi-account `\$1,000` paper isolation (`PA3BKC...`, `PA3BRJ...`, `PA3A19...`) and `v1` unattended 1-month reactivation.
- `D-104`: `v2` free-tier Data Gate scope approvals & `13/13 PASS` remediation (unsigned), `day_trader` `EXP-030` Option B dual-GPU training, and `v1` `EXP-031` `2021–2025` OOF portfolio simulation.

## State of the system
- DB & Live `v1`: `qt_db` (`:54320`) & `qt_db_backup` (`:54321`) **Up**; `\quant_trader\scheduler` **Running** (`portfolio_manager/v1` unattended on `PA3BKC...` `\$1,000`).
- `v2` Data Gate: **`13 / 13 PASS` — UNSIGNED / LOCKED** (`signed_by: null`; awaiting Dom's `"OK to train"`).
- `day_trader` `EXP-030`: Phases 1–6 complete (`REJECT`, kept in `day_trader/models/exp030/`, `models/active/` untouched; `65.96M` `1m` bars + causal cache + all 7 OOF specialists persisted on `D:\quant_pipeline\day_trader\`).
- Git: All code, tests, configs, reports, `EXP-031`, and `EXP-030` `results.md` committed and pushed to `origin/vibe/quant_trader` (zero `.env` secrets or raw data binaries staged).

## Next exact task
1. **Unlock `portfolio_manager/v2` Wave 3 GPU Training (on Dom's `"OK to train"`):** Once Dom reviews `portfolio_manager/v2/reports/data_gate.json` (`13/13 PASS`) and says `"OK to train"`, sign `data_gate.json` and launch Wave 3 dual-GPU real-data training across the 21 `v2` models.
2. **Next `day_trader` Iteration (`EXP-032` — Data & Bps-Hurdle Upgrade):** Backfill `2022–2025` 500-stock `1m` SIP shards onto `D:` (fixing `DeltaLag`'s 9-month 2026 regime overfit), accumulate sub-second `IexL1StreamParser` L1 / Tier B Databento L3 depth, and switch `CbfQpSafetyShield`'s `no_trade_band_min_edge` from flat `\$0.12` USD to basis points of active notional.
3. **Leave `portfolio_manager/v1` unattended** for its 1-month live paper benchmark on `PA3BKC...` (`\$1,000`).

## Questions to ask Dom next session
- After reviewing `portfolio_manager/v2/reports/data_gate.json` (`13 / 13 PASS`), say **`"OK to train"`** whenever you want to sign the `v2` Data Gate and start Wave 3 GPU model training.
- For `day_trader`'s next upgrade (`EXP-032`), want to backfill `2022–2025` 500-stock `1m` shards + bps-scaled CBF band first, or add Databento `Tier B` L3 depth alongside it?
