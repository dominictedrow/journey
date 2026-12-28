# Handoff: S40 · 2026-12-28 · `day_trader` `EXP-032` Full 7-Year (`2020–2026`, `372.38M` `1m` Bars) Database Expansion, `1.0 bps` Notional CBF & Dual-GPU Retrain

**Phase:** `day_trader` Option B Full 7-Year Database Expansion, Bps-Scaled CBF-QP & Dual-GPU Retrain (`EXP-032`, `D-105`)
**Session goal:** Expand `day_trader`'s historical `1m` database from `65.96M` bars (`2022–2026` ETFs + `2026`-only SPX + `41.3k` `v1` news rows) to the full **7-year (`2020-01-02..2026-12-24`) survivorship-free S&P 500 + core/sector ETF `1m` SIP cross-section** plus **`429,573` `C5`-audited PIT `v2` articles/8-Ks/FOMC statements**, fix `CbfQpSafetyShield`'s flat `\$0.12` USD hurdle (`1.0 bps` notional scaling) and `expected_edge_head`'s `HOLD`-dilution / double-friction target bug, and run a full dual-GPU (`cuda:0` RTX 5070 + `cuda:1` RTX 5060) retrain and untouched `2026-Q4` OOS evaluation (`EXP-032`).
**Outcome:** ✅ `372,382,503` `1m` bars persisted (`6.861 GB` ZSTD-6 Parquet on `D:`, `5.72M` 7-year core ETF rows synced in `dt.raw_equity_1m`); `dt_tier_c_v2_exp032` 7-year causal cache built (`1,755` sessions, `673,155` bars, `100%` 500-stock memmap coverage with `122` causal PIT slot swaps, `451,415` PIT news events); dual-GPU 7-specialist OOF + 2-seed `GrandOrderGenGraphormer` `IQL -> IQN-CVaR-PPO` + untouched `2026-Q4` OOS evaluation complete (`REJECT`, staged in `day_trader/models/exp032/`, `63/63` `pytest` PASS, `ruff` `0` errors). Live `portfolio_manager/v1` and unsigned `portfolio_manager/v2` left 100% untouched.

## What was done
- **7-Year (`2020–2026`) Survivorship-Free `1m` SIP & Yahoo Backfill (`backfill_exp032.py`, `D-105`):**
  - Built thread-safe `GlobalRateLimiter(2.50 rps)` resumable backfiller (`day_trader/src/dt/collect/backfill_exp032.py` + `scripts/backfill_exp032.py` + `5` offline unit tests in `tests/test_backfill_exp032.py`).
  - Backfilled `2020–2021` `1m` SIP across all `21` core + sector ETFs (`+4.63M` new bars merged with `12.08M` `2022–2026` bars = **`16,711,621` 7Y ETF `1m` bars**, syncing `+1,527,396` rows into `dt.raw_equity_1m` for `5,715,107` total DB rows), refreshed trailing Yahoo `1m` futures/VIX (`38,277` rows in `dt.raw_futures_1m`), and backfilled all `6` historical S&P 500 years (`2020..2025`, `129` ZSTD-6 shards = `301,789,484` bars) alongside verified `2026` (`22` shards = `53,843,121` bars) for **`355,632,605` 7Y S&P 500 `1m` bars** (**`372,382,503` grand total `1m` bars**, `6.861 GB` on `D:`, `0` HTTP `4xx` errors).
- **Notional-Scaled `1.0 bps` `CbfQpSafetyShield`, Masked Gross `expected_edge_head`, & 7-Year Streaming Cache (`D-105`):**
  - Added `no_trade_band_min_edge_bps: 1.0` (`risk_exec.yaml` & `config.py`) and `reference_price` support to `CbfQpSafetyShield` (`cbf_qp.py` & `executor.py`), scaling the base no-trade margin to `delta_q * point_value_usd * reference_price * 1e-4 * max(1.0, ellipsoid_norm)` (`\$0.01755`/tranche at `\$585` `SPY`, with seamless USD fallback when `reference_price` is omitted).
  - Replaced `rl_trainer.py`'s `HOLD`-diluted / double-friction regression target with `compute_signed_gross_15m_edge_usd` + `compute_masked_expected_edge_loss` (`modes >= 2` only, zero `max(0, .)` rectification bias) across Stage 1 IQL and Stage 2 PPO auxiliary calibration.
  - Upgraded `dataset.py` (`dt_tier_c_v2_exp032`) with year-by-year streaming (`< 2 GB` peak RAM, 390-bar rolling carry-over across `Dec 31 -> Jan 2`), `allocate_dynamic_pit_slots` (`122` causal PIT constituent swaps across `2020–2026` with a strict 24-bar swap cooldown on recycled slots), and `< 20s` PyArrow batch streaming + memoized BLAKE2b 64-dim embeddings over `portfolio_manager/v2/data/clean/articles.parquet` (`429,573` rows -> `392,469` deduplicated `2020–2026` PIT events + `58,946` `public.*` events = **`451,415` PIT news events**).
- **`EXP-032` Dual-GPU Training & Untouched `2026-Q4` OOS Evaluation (`results.md`):**
  - **Phase 4 (All 7 Purged Walk-Forward Specialists, `458,455` OOF bars + `22,740` OOS bars, `3,888.9s`):**
    - `#6 fredformer` (`cuda:1`): OOF Rank IC **`+0.00982` (`t = +6.65`, `+41%` vs `EXP-030`)**, `2026-Q4` OOS **`+0.01845`**.
    - `#3 deltalag` (`cuda:0`, 500 stocks × 7Y): OOF Rank IC **`+0.00444` (`t = +3.00`, `50.95%` dir acc)**, `2026-Q4` OOS **`-0.02275`** (regime inversion nearly halved vs `EXP-030`'s `-0.04287`).
    - `#9 cgcma` (`cuda:1`, `451.4k` PIT news): OOF Rank IC flipped from `-0.00350` (`t = -1.92`) in `EXP-030` to **`+0.00302` (`t = +2.04`)** (`2026-Q4` OOS `-0.03431` on lexical hashing).
    - `#1 mbo_fusion` (`cuda:1`): OOS **`+0.02731`**; `#10 macro_regime` (`cuda:1`): OOS **`+0.02049`**; `#2 tlob` (`cuda:0`): OOS **`+0.01057`**; `#8 sundial_flow` (`cuda:0`): OOF `+0.00074` (`50.66%` acc), OOS `-0.00222`.
  - **Phase 5 (`GrandOrderGenGraphormer` `IQL -> IQN-CVaR-PPO`, `888.4s`):** Active candidate policies cleanly cleared the `1.0 bps` CBF shield (`367` validation fills post-IQL on `seed=42` -> `-\$3.54` = `-\$0.0096`/fill; `220` validation fills at PPO iter 16 on `seed=137` -> `-\$2.08` = `-\$0.0095`/fill — empirically equal to round-trip `1`-cent spread + queue adverse selection + fees), causing `IQN-CVaR-PPO` (`seed=42` iter 8) to select flat capital preservation (`\$0.00` MDD).
  - **Phase 6 (`2026-Q4` OOS Holdout, `60` sessions / `22,740` bars):** `\$0.00` PnL (`0.00%` MDD, `0` fills, `100.0%` `60/60` flat compliance across `1x`/`2x`/`3x` costs vs `SPY` intraday `-\$84.81` / `-15.32%` MDD); **`Panel CPCV(6, 2)` `PBO = 0.0667` (`6.67% < 0.50`, improved from `0.4000` in `EXP-030`)**, `DSR = 0.00`, `RAS = -0.0263` -> **Verdict: `REJECT`** (kept in `day_trader/models/exp032/`, `models/active/` untouched).

## Files touched
| File | Change |
|---|---|
| `day_trader/src/dt/common/config.py`, `day_trader/configs/{data,risk_exec}.yaml` | Added `Exp032BackfillCfg` (`2020–2026`, `max_rps: 2.50`) and `CbfQpCfg.no_trade_band_min_edge_bps: 1.0` |
| `day_trader/src/dt/collect/backfill_exp032.py`, `day_trader/scripts/backfill_exp032.py` | Resumable 2-worker `GlobalRateLimiter` 7-year (`2020–2026`) S&P 500 + ETF `1m` SIP + Yahoo backfiller |
| `day_trader/src/dt/execution/{cbf_qp,executor}.py` | Notional-scaled `1.0 bps` CBF no-trade band with `reference_price` and legacy USD fallback |
| `day_trader/src/dt/training/{dataset,specialist_trainer,rl_trainer,evaluator}.py`, `day_trader/scripts/train_pipeline.py` | Year-by-year 7Y `673,155 × 500` SPX memmap, dynamic PIT slot recycling + 24-bar cooldown, 429k `v2` PIT article streaming, masked gross 15m edge supervision, `--exp exp032` routing |
| `day_trader/tests/test_{backfill_exp032,exp032_pit_and_cbf_bps}.py` | `12` new offline unit & future-perturbation no-lookahead PIT tests (`63` total `day_trader` tests) |
| `experiments/EXP-032_day_trader_full_7y_sp500_1m_and_bps_cbf/{design,results}.md` | Pre-registered design and full quantitative evaluation report |
| `DECISIONS.md`, `EXPERIMENTS.md`, `START_HERE.md` | Appended `D-105`, logged `EXP-032`, updated top checkpoint to `v46` |

## Tests
- `day_trader`: `python -m ruff check day_trader` -> **`All checks passed!` (`0` errors)**; `python -m pytest day_trader\tests -q` -> **`63 passed, 0 failed`**.
- `portfolio_manager/v1` (live unattended) and `portfolio_manager/v2` (`contracts-v1` frozen, `data_gate.json` `13/13 PASS` unsigned) untouched.

## Decisions made (also in DECISIONS.md)
- `D-105`: `day_trader` `EXP-032` full 7-year (`2020–2026`, `372.38M` `1m` bars + `451.4k` PIT news) database expansion, `1.0 bps` notional `CbfQpSafetyShield`, masked gross `expected_edge_head`, and empirical diagnosis of `1m`-bar vs `15m`-spread microstructure limit.

## State of the system
- DB & Live `v1`: `qt_db` (`:54320`, `dt.raw_equity_1m` expanded to `5.72M` 7Y rows) & `qt_db_backup` (`:54321`) **Up**; `\quant_trader\scheduler` **Running** (`portfolio_manager/v1` unattended on `PA3BKC...` `\$1,000`).
- `v2` Data Gate: **`13 / 13 PASS` — UNSIGNED / LOCKED** (`signed_by: null`; awaiting Dom's `"OK to train"`).
- `day_trader` `EXP-032`: Complete (`REJECT`, staged in `day_trader/models/exp032/`; `372.38M` `1m` bars + `673,155`-bar 7Y causal cache on `D:\quant_pipeline\day_trader\data\`).
- Git: `EXP-032` code, tests, configs, experiment report, and ledger docs uncommitted locally on `vibe/quant_trader` awaiting Dom's commit/push OK.

## Next exact task
1. **Commit & push `EXP-032` (on Dom's OK):** Stage explicit `EXP-032` code, tests, configs, `experiments/EXP-032_.../`, and ledger docs (secret-scanned, `.env` & `D:` junctions gitignored), commit, and push with Dom's approval.
2. **Choose next workstream:**
   - **Workstream A (`portfolio_manager/v2` Wave 3 Dual-GPU Training):** Reply `"OK to train"` to sign `portfolio_manager/v2/reports/data_gate.json` (`13/13 PASS`) and train the 21 `v2` swing/multi-horizon models across `cuda:0` + `cuda:1`.
   - **Workstream B (`day_trader` `EXP-033` Architecture Shift):** Either add genuine sub-second order-book depth (`Tier B Databento GLBX.MDP3` `\$125` signup credit or recorded live `IexL1StreamParser` ticks into `dt.raw_l1_ticks`) OR shift `day_trader`'s target/holding horizon from `15m` (`~13 bps` vol) to `60m–240m` intraday swings (`~25–40 bps` vol vs fixed `1`-cent spread) on the newly built 7-year `372.38M`-bar database.

## Questions to ask Dom next session
- Ready to commit (and push) the `EXP-032` 7-year backfiller, bps-CBF/pipeline upgrades, tests, and results?
- Next up, want to unlock `portfolio_manager/v2` Wave 3 GPU training (`"OK to train"`), shift `day_trader` to a longer `60m–240m` intraday horizon on our new 7-year `372M`-bar dataset, or wire sub-second L1/Databento L3 order-book data?
