# EXP-030 Results: Day Trader Hybrid 5Y/1Y Option B Backfill & Dual-GPU Training ($1,000 SPY 1x)

## Results
- **Run:**
  - **Base commit:** `0f3dea1` (branch `vibe/quant_trader`)
  - **Date:** 2026-12-28
  - **Feature / cache version:** `dt_tier_c_v1_exp030` (`479,270` synchronized XNYS `1m` RTH decision bars across `1,250` sessions `2022-01-03..2026-12-24`, `94,735` 2026 bars × `500` PIT S&P 500 constituents, `41,307` strictly PIT news/8-K/digest events)
  - **Hardware:** Dual-GPU Windows workstation — `cuda:0` NVIDIA GeForce RTX 5070 (12.82 GB) + `cuda:1` NVIDIA GeForce RTX 5060 (8.55 GB), 34.13 GB system RAM, storage junctioned to `D:\quant_pipeline\day_trader\{data,models}`
  - **Wall time:**
    - Phase 2 Option B historical `1m` backfill (`65,956,640` `1m` bars across 558 symbols at courteous `rps <= 1.28`): `1h 45m 47s` (`core_5y`: `1,469.2s`; `sp500_2026`: `4,869.4s`; `yahoo_1m`: `~4s`)
    - Phase 3 vectorized causal tensor & liquidity-wall cache build: `~210s`
    - Phase 4 parallel dual-GPU 5-fold purged walk-forward + full-dev training across all 7 specialists: `~28m` total across initial + resumed dual-GPU runs (`1,241.3s` final dual-GPU pass)
    - Phase 5 parallel dual-GPU 79-node `GrandOrderGenGraphormer` (`Stage 1 IQL -> Stage 2 IQN-CVaR-PPO`, `cuda:0` seed `42` + `cuda:1` seed `137`): `856.95s` (`14.3m`)
    - Phase 6 untouched OOS holdout (`1x`/`2x`/`3x` costs) + `Panel CPCV(6, 2)` + `Autocorrelated DSR` + `RAS`: `59.56s`

---

### 1. Phase 2 Historical `1m` Backfill Summary (`released_at = ts_open + 1 min`)

| Dataset Panel | Date Window | Instruments | `1m` Bars Persisted (`D:\` ZSTD Parquet) | TimescaleDB Rows Inserted (`dt.*`) | Skipped / Failed Tickers |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Core + Sector 5Y ETFs (`alpaca_sip`, `adj=all`)** | `2022-01-03..2026-12-24` | `21` (`SPY, SH, IVV, VOO, RSP, TLT, IEF, HYG, FXY, VIXY` + `11` GICS SPDRs `XLK..XLB`) | `12,080,449` | `4,187,711` (`dt.raw_equity_1m`: `SPY, SH, TLT, IEF, HYG, FXY, RSP`) | `0` |
| **Yahoo `1m` Futures & Vol (`yahoo_1m`)** | Trailing `7d` closed `1m` | `8` (`ES=F, MES=F, ZN=F, ZT=F, 6J=F, ^VIX, ^VIX1D, ^VIX9D`) | `33,070` | `33,070` (`dt.raw_futures_1m`) | `0` |
| **2026 S&P 500 Cross-Section (`alpaca_sip`, `adj=all`)** | `2026-01-02..2026-12-24` | `529` PIT `public.index_membership` (`SPX`) tickers (`22` batches) | `53,843,121` | `0` (kept off `C:` Docker volume by design) | `0` |
| **Total** | | **`558`** | **`65,956,640`** | **`4,220,781`** | **`0`** |

---

### 2. Phase 4 Dual-GPU Purged Walk-Forward OOF & OOS Specialist Metrics
- **Split protocol:** `PurgedWalkForwardSplitter(n_splits=5, purge_minutes=30, embargo_minutes=60, min_train_sessions=400)` over development (`<= 2026-09-30`), producing **`302,890` strictly `is_oof=True` 1-minute bars** (`~60,578` OOF bars/fold), plus a frozen full-dev fit (`<= 2026-09-30`, internal purged early-stopping validation) evaluated on **`22,740` untouched OOS 1-minute bars** (`2026-10-01..2026-12-24`, `60` XNYS sessions).

| Specialist | GPU Worker | OOF Samples | OOF Val Loss | OOF Dir Acc | OOF Rank IC (`15m`) | OOF IC `t`-Stat | OOS Rank IC (`2026-Q4`) | Wall Time (s) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`#1 mbo_fusion`** | `cuda:1` (RTX 5060) | `302,890` | `0.7103` | `49.71%` | `-0.01011` | `-5.57` | **`+0.03492`** | `170.8s` |
| **`#2 tlob`** | `cuda:0` (RTX 5070) | `302,890` | `0.5487` | `50.12%` | `-0.00003` | `-0.02` | `+0.00959` | `601.2s` |
| **`#3 deltalag`** | `cuda:0` (RTX 5070) | `302,890` | `0.5479` | **`51.16%`** | **`+0.01299`** | **`+7.15`** | `-0.04287` | `1,088.6s` |
| **`#6 fredformer`** | `cuda:1` (RTX 5060) | `302,890` | `0.3499` | **`50.77%`** | **`+0.00696`** | **`+3.83`** | **`+0.02095`** | `316.4s` |
| **`#8 sundial_flow`** | `cuda:0` (RTX 5070) | `302,890` | `97.8184` | **`51.04%`** | `+0.00153` | `+0.84` | `+0.00082` | `140.0s` |
| **`#9 cgcma`** | `cuda:1` (RTX 5060) | `302,890` | `0.0755` | `48.49%` | `-0.00350` | `-1.92` | `-0.00763` | `158.5s` |
| **`#10 macro_regime`** | `cuda:1` (RTX 5060) | `302,890` | `11.8110` | `48.23%` | `+0.00103` | `+0.57` | **`+0.01977`** | `115.0s` |

---

### 3. Phase 5 Dual-GPU 79-Node `GrandOrderGenGraphormer` (`Stage 1 IQL -> Stage 2 IQN-CVaR-PPO`)
- Trained strictly on `slot_status == 1` (`is_oof=True`) specialist slots: `254,380` OOF training bars (`<= 2026-03-31`) and `48,510` purged pre-holdout OOF validation bars (`2026-04-01..2026-09-30`, `126` XNYS sessions).
- Both workers fit `EVT-GPD` left-tail thresholds (`evt_used_gpd = 1.0`) and calibrated `expected_edge_head` with unbiased MSE against signed 15m net-of-cost USD payoff:
  - **Worker `cuda:0` (`seed=42`, `lambda_cvar=0.50`, `lr=1.0e-4`):** Stage 1 IQL (`v_loss=0.0031`, `q_loss=0.2411`, `bc_loss=0.7378`) -> Stage 2 IQN-CVaR-PPO (`24` iters, `iqn_loss=0.000135`, `approx_kl=0.0211`); validation `PnL=$0.00`, `MDD=$0.00`, `cbf_modifications=43`, `scod_blocks=24`, `flatten_compliance=100.0%` (`682.4s`). Selected as pre-holdout tie-break winner (`seed=42`).
  - **Worker `cuda:1` (`seed=137`, `lambda_cvar=0.675`, `lr=8.0e-5`):** Stage 1 IQL (`v_loss=0.00015`, `q_loss=0.0241`, `bc_loss=0.3999`) -> Stage 2 IQN-CVaR-PPO (`24` iters, `iqn_loss=0.000067`, `approx_kl=0.0100`); post-IQL validation executed `2` fills (`PnL=-$0.06`), converged under PPO + CBF-QP `$0.12` hurdle to `PnL=$0.00`, `MDD=$0.00`, `flatten_compliance=100.0%` (`851.4s`).

---

### 4. Phase 6 Strict Out-of-Sample Holdout (`2026-10-01..2026-12-24`, `60` XNYS Sessions, `22,740` Bars)

| Strategy / Cost Regime (`$1,000.00` Initial Cash, `SPY` `0.30`-sh Tranches, Max `1.50` sh) | Net PnL ($) | Net Return (%) | Ann. Sharpe | Ann. Sortino | Max Drawdown ($ / %) | Worst Day ($) | Trade Fills | Fees + Adv. Sel. ($) | `15:55` / `12:55` Flat Compliance |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Frozen Ensemble (`1x` Baseline Costs)** | **`$0.00`** | **`0.00%`** | `0.0000` | `0.0000` | **`$0.00` (`0.00%`)** | **`$0.00`** | `0` (`42` CBF-suppressed, `32` SCOD-blocked) | `$0.00` | **`100.0%` (`60/60`)** |
| **Frozen Ensemble (`2x` Stressed Spread/Slippage)** | **`$0.00`** | **`0.00%`** | `0.0000` | `0.0000` | **`$0.00` (`0.00%`)** | **`$0.00`** | `0` (`42` CBF-suppressed, `32` SCOD-blocked) | `$0.00` | **`100.0%` (`60/60`)** |
| **Frozen Ensemble (`3x` Severe Spread/Slippage)** | **`$0.00`** | **`0.00%`** | `0.0000` | `0.0000` | **`$0.00` (`0.00%`)** | **`$0.00`** | `0` (`41` CBF-suppressed, `32` SCOD-blocked) | `$0.00` | **`100.0%` (`60/60`)** |
| **Baseline 0: Zero-Skill Flat** | `$0.00` | `0.00%` | `0.0000` | `0.0000` | `$0.00` (`0.00%`) | `$0.00` | `0` | `$0.00` | `100.0%` (`60/60`) |
| **Baseline 1: Intraday `09:31->15:55 ET` `1.50`-sh `SPY` Buy-Hold (`1x` Costs)** | `-$84.81` | `-8.48%` | `-1.9473` | — | `$153.17` (`15.32%`) | — | `120` | — | `100.0%` (`60/60`) |

#### Combinatorial & Multiple-Testing Diagnostics (`2026-Q4` OOS Panel, `M = 6` Candidate Trials)
- **`Panel CPCV(6, 2)` (`15` purged/embargoed splits, `5` reconstructed OOS paths):**
  - **`PBO`:** **`0.4000`** (`< 0.50` threshold; `mean_oos_rank = 0.5389`)
  - **Reconstructed OOS Path Sharpes:** `[0.0, 0.0, 0.0, 0.0, 0.0]` (`mean = 0.0000`)
- **`Autocorrelated DSR` (`n_trials = 6`, `max_ac_lags = 5`):**
  - **`DSR` probability:** `0.0000` (`bar_annualized_sharpe = 0.0000`, `passes_95pct_confidence = false`)
- **`Paleologo Rademacher Anti-Serum (RAS)` (`delta = 0.05`, `2,000` Rademacher draws):**
  - **Empirical Rademacher complexity:** `0.002694`
  - **Concentration + complexity haircut (per bar):** `0.023424` (`winner_ras_adjusted_per_bar_sharpe = -0.023424`, `winner_passes_ras = false`)

---

## Artifacts
- Checkpoints & summaries (kept in `exp030/`, **not** promoted to `models/active/`):
  - `day_trader/models/exp030/specialists/{mbo_fusion,tlob,deltalag,fredformer,sundial_flow,cgcma,macro_regime}_full_dev.pt`
  - `day_trader/models/exp030/specialists/specialist_summary.json`
  - `day_trader/models/exp030/graphormer.pt` & `day_trader/models/exp030/scod_gate.npz`
  - `day_trader/models/exp030/rl_training_summary.json`
  - `day_trader/models/exp030/oos_evaluation_report.json`
- Processed causal cache & raw Parquet shards on `D:\quant_pipeline\day_trader\data\`:
  - `day_trader/data/equity_1m_core/` (`21` ETFs, `12.08M` `1m` bars)
  - `day_trader/data/yahoo_1m/` (`8` futures/vol symbols, `33.07k` `1m` bars)
  - `day_trader/data/sp500_1m_2026/` (`529` SPX stocks, `53.84M` `1m` bars)
  - `day_trader/data/processed_exp030/` (`479,270` RTH `1m` bars + `500`-stock 2026 `float16` memmap)

---

## Verdict: **REJECT** (`Do Not Promote to day_trader/models/active/`)
- Per the pre-registered decision rule (`REJECT` if OOS 1x-cost Sharpe `<= 0.00`, `RETAIN` only if OOS 1x-cost Sharpe `> 0.50`, `DSR > 0.50`, `trade_fill_events > 0`), `EXP-030` is **REJECTED for promotion to `day_trader/models/active/`** and remains staged in `day_trader/models/exp030/`.
- **Important operational positive:** The white-box safety architecture (`ScodFeedGate` + `CbfQpSafetyShield` + unbiased USD edge head + `15:55 ET`/`12:55 ET` hard flatten) behaved exactly per `GEMINI.md`'s *"Default to NO TRADE"* principle — preserving `100.0%` of the `$1,000.00` capital (`$0.00` drawdown vs `-$84.81` / `-15.32%` MDD for intraday `SPY` buy-and-hold during Q4 2026, and vs `-$334` churn loss observed on pre-holdout validation before removing `max(0, R)` edge-rectification bias).

### Quantitative Root-Cause Diagnosis & What Changes Next
1. **Fundamental Law Edge vs `$0.12` CBF No-Trade Band on `$1,000` Notional:**
   - Across `479,270` 1-minute Tier C bars, the best 15-minute rank correlations (`#6 FredFormer` OOF `+0.0070` / OOS `+0.0210`; `#1 MBOFusion` OOS `+0.0349`; `#10 MacroRegimeHft` OOS `+0.0198`) translate under 15-minute `SPY` volatility (`~13 bps`) to an unbiased conditional expected move of `~0.5–1.0 bps` (`$0.04–$0.09` USD on `$875` max `1.50`-share notional, or `$0.01–$0.02` on a `0.30`-share tranche).
   - Meanwhile, `CbfQpSafetyShield` (`no_trade_band_min_edge_usd = $0.12`) plus `1`-cent `SPY` spread (`$0.003`/tranche) + `$0.004` round-trip fee requires **`$0.127` USD (`7.2 bps` on 1 tranche) to `$0.225` USD (`2.6 bps` on 5 tranches)** of net 15-minute edge before permitting entry — so `CbfQpSafetyShield` suppressed all `42` OOS entry attempts (`cbf_no_trade_band_suppressed`).
   - **Next experiment fix:** Either (a) acquire genuine sub-second order-book microstructure (`Tier B Databento GLBX.MDP3 L3 MBO` or recorded live `IexL1StreamParser` `dt.raw_l1_ticks`) so `#1 MBOFusion` and `#2 TLOB` reach `>3–5 bps` short-horizon micro-price edge, and/or (b) re-parameterize `no_trade_band_min_edge_usd` in **basis points of active trade notional** (e.g., `1.0–1.5 bps` safety margin above round-trip spread/fees, ~$0.025–$0.04 on `$1,000` fractional `SPY`) rather than a flat `$0.12` USD constant originally scaled down from larger futures contracts.
2. **`#3 DeltaLag` Single-Year 2026 Cross-Section Regime Inversion (`OOF +0.0130, t=+7.15` -> `OOS -0.0429`):**
   - Under Option B, `#3 DeltaLag` saw 21 ETF/sector proxies in `2022–2025` and only 9 months (`Jan–Sep 2026`) of 500-stock `1m` SIP bars before Q4 2026 shifted into a sharp intraday selloff (`-8.48%`). Backfilling `2022–2025` 500-stock `1m` SIP shards onto `D:\` will train the 500-stock lead-lag attention graph across a full multi-year bull/bear cycle (`2022` bear + `2023–2025` expansion).
3. **`#9 CGCMA` Real-Time PIT Digest Accumulation (`d.scored_at <= T`):**
   - Enforcing `d.scored_at <= T` prevented December-2026 LLM backfill digests from leaking into `2022–2026-Q3` training (leaving pre-Dec-2026 bars on lexical 8-K/title hashes only). As `portfolio_manager` continues scoring live articles in real time (`scored_at ≈ released_at + seconds`), `#9 CGCMA` will gain consistent PIT LLM sentiment/keyword coverage.
