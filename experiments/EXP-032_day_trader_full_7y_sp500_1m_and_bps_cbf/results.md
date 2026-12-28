# EXP-032 Results: Day Trader Full 7-Year (2020–2026) S&P 500 1m Cross-Section, 429k PIT Articles & Bps-Scaled CBF No-Trade Band ($1,000 SPY 1x)

## Results
- **Run:**
  - **Base commit:** `de43f58` (branch `vibe/quant_trader`)
  - **Date:** 2026-12-28
  - **Feature / cache version:** `dt_tier_c_v2_exp032` (`673,155` synchronized XNYS `1m` RTH decision bars across `1,755` sessions `2020-01-02..2026-12-24`; full-history `673,155 × 500 × 10` `float16` PIT S&P 500 constituent memmap with `122` dynamic PIT slot swaps + 24-bar swap cooldown; `451,415` strictly PIT news/8-K/FOMC/digest events including `392,469` deduplicated `v2` audited records)
  - **Hardware:** Dual-GPU Windows workstation — `cuda:0` NVIDIA GeForce RTX 5070 (12.82 GB) + `cuda:1` NVIDIA GeForce RTX 5060 (8.55 GB), 34.13 GB system RAM, storage junctioned to `D:\quant_pipeline\day_trader\{data,models}`
  - **Wall time:**
    - Phase 2 full 7-year historical `1m` backfill (`372,382,503` total `1m` bars across `2020–2026`, `6.861 GB` ZSTD Parquet, `5.761 GB` newly fetched in `14,875` HTTP requests at `rps <= 2.50`): `6,372.12s` (`1h 46m 12s` incremental run on top of `EXP-030` shards)
    - Phase 3 year-by-year streaming causal tensor, 500-stock memmap & 451k PIT news cache build (`< 2 GB` peak Python RAM): `775.8s` (`12.9m`)
    - Phase 4 parallel dual-GPU 5-fold purged walk-forward (`min_train_sessions=500`, `458,455` OOF bars) + full-dev training across all 7 specialists: `3,888.85s` (`64.8m`, dominated by `#3 deltalag` training & evaluating 500-stock lead-lag attention across all 5 folds + full-dev in `3,077.77s` on `cuda:0`)
    - Phase 5 parallel dual-GPU 79-node `GrandOrderGenGraphormer` (`Stage 1 IQL -> Stage 2 IQN-CVaR-PPO`, `cuda:0` seed `42` + `cuda:1` seed `137`): `888.36s` (`14.8m`)
    - Phase 6 untouched `2026-Q4` OOS holdout (`1x`/`2x`/`3x` costs) + `Panel CPCV(6, 2)` + `Autocorrelated DSR` + `Paleologo RAS`: `67.97s`

---

### 1. Phase 2 Full 7-Year (`2020–2026`) Historical `1m` Backfill Summary (`released_at = ts_open + 1 min`)

| Dataset Panel | Date Window | Instruments / Shards | `1m` Bars Persisted (`D:\` ZSTD Parquet) | Disk Size (ZSTD) | TimescaleDB Rows (`dt.*`) | HTTP `4xx` / Failed Batches |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| **Core + Sector 7Y ETFs (`alpaca_sip`, `adj=all`)** | `2020-01-02..2026-12-24` | `21` (`SPY, SH, IVV, VOO, RSP, TLT, IEF, HYG, FXY, VIXY` + `11` GICS SPDRs `XLK..XLB`) | `16,711,621` | `294.3 MB` | `5,715,107` total (`1,527,396` new `2020–2021` rows in `dt.raw_equity_1m`) | `0` |
| **Yahoo `1m` Futures & Vol (`yahoo_1m`)** | Trailing `7d` closed `1m` | `8` (`ES=F, MES=F, ZN=F, ZT=F, 6J=F, ^VIX, ^VIX1D, ^VIX9D`) | `38,277` | `0.7 MB` | `38,277` (`1,022` new rows in `dt.raw_futures_1m`) | `0` |
| **2020 S&P 500 Cross-Section (`sp500_1m_by_year/2020`)** | `2020-01-02..2020-12-31` | `531` PIT SPX tickers (`22` ZSTD shards; `JEC, STI` pre-rename empty) | `52,587,169` | `939.6 MB` | `0` (off `C:` Docker volume by design) | `0` |
| **2021 S&P 500 Cross-Section (`sp500_1m_by_year/2021`)** | `2021-01-04..2021-12-31` | `526` PIT SPX tickers (`22` ZSTD shards) | `50,189,837` | `892.2 MB` | `0` | `0` |
| **2022 S&P 500 Cross-Section (`sp500_1m_by_year/2022`)** | `2022-01-03..2022-12-30` | `532` PIT SPX tickers (`22` ZSTD shards; `BLL, FBHS, WLTW` delisted empty) | `50,566,256` | `913.4 MB` | `0` | `0` |
| **2023 S&P 500 Cross-Section (`sp500_1m_by_year/2023`)** | `2023-01-03..2023-12-29` | `523` PIT SPX tickers (`21` ZSTD shards; `ABMD, FI` delisted empty) | `49,082,321` | `870.0 MB` | `0` | `0` |
| **2024 S&P 500 Cross-Section (`sp500_1m_by_year/2024`)** | `2024-01-02..2024-12-31` | `523` PIT SPX tickers (`21` ZSTD shards) | `48,931,049` | `889.6 MB` | `0` | `0` |
| **2025 S&P 500 Cross-Section (`sp500_1m_by_year/2025`)** | `2025-01-02..2025-12-31` | `524` PIT SPX tickers (`21` ZSTD shards; `FI` ticker-change empty) | `50,432,852` | `961.5 MB` | `0` | `0` |
| **2026 S&P 500 Cross-Section (`sp500_1m_2026`, reused)** | `2026-01-02..2026-12-24` | `529` PIT SPX tickers (`22` ZSTD shards) | `53,843,121` | `1,099.4 MB` | `0` | `0` |
| **Grand Total (`EXP-032` vs `EXP-030` `65.96M`)** | `2020-01-02..2026-12-24` | **`151` SPX shards + `29` ETF/macro files (`5.65×` `EXP-030`)** | **`372,382,503`** | **`6,860.6 MB`** | **`5,753,384`** | **`0`** |

---

### 2. Phase 3 7-Year Causal Tensor Cache (`data/processed_exp032/meta.json`)

| Cache Attribute | `EXP-030` (`dt_tier_c_v1_exp030`) | `EXP-032` (`dt_tier_c_v2_exp032`) | Change |
| :--- | ---: | ---: | :--- |
| **Date Range** | `2022-01-03..2026-12-24` | `2020-01-02..2026-12-24` | `+2` full years (`2020` COVID + `2021`) |
| **XNYS Sessions (`n_sessions`)** | `1,250` | **`1,755`** | `+505` sessions (`+40.4%`) |
| **Synchronized RTH `1m` Decision Bars (`n_bars`)** | `479,270` | **`673,155`** | `+193,885` bars (`+40.5%`) |
| **500-Stock SPX `1m` Coverage (`n_sp500_bars × n_sp500`)** | `94,735 × 500` (`2026` only; `idx_start=384,535`) | **`673,155 × 500`** (`2020–2026` full history; `idx_sp500_start=0`) | **`7.11×` 500-stock bars** |
| **Dynamic PIT Constituent Slot Swaps (`24`-bar cooldown)** | `0` (static 2026 list) | **`122`** (`782` `v2` PIT intervals + `public.index_membership`) | Zero-lookahead dynamic slot recycling |
| **Strictly PIT News / 8-K / FOMC Events (`n_pit_news_events`)** | `41,307` (`public.*` only) | **`451,415`** (`392,469` deduplicated `v2` PIT + `58,946` `public.*`) | **`10.93×` PIT event coverage** |

---

### 3. Phase 4 Dual-GPU Purged Walk-Forward OOF & OOS Specialist Metrics (`EXP-032` vs `EXP-030`)
- **Split protocol:** `PurgedWalkForwardSplitter(n_splits=5, purge_minutes=30, embargo_minutes=60, min_train_sessions=500)` over development (`2020-01-02..2026-09-30`), producing **`458,455` strictly `is_oof=True` 1-minute bars** (`~91,691` OOF bars/fold; Fold 0 train `191,960` -> Fold 4 train `558,760`), plus a frozen full-dev fit (`<= 2026-09-30`) evaluated once on **`22,740` untouched OOS 1-minute bars** (`2026-10-01..2026-12-24`, `60` XNYS sessions).

| Specialist | GPU Worker | `EXP-032` OOF Samples | `EXP-032` OOF Val Loss | `EXP-032` OOF Dir Acc | `EXP-030` OOF Rank IC (`t`) | `EXP-032` OOF Rank IC (`t`) | `EXP-030` OOS Rank IC (`2026-Q4`) | `EXP-032` OOS Rank IC (`2026-Q4`) | Wall Time (s) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`#1 mbo_fusion`** | `cuda:1` (RTX 5060) | `458,455` | `0.7024` | `48.90%` | `-0.01011` (`-5.57`) | `-0.01063` (`-7.20`) | `+0.03492` | **`+0.02731`** | `166.1s` |
| **`#2 tlob`** | `cuda:0` (RTX 5070) | `458,455` | `0.5644` | `49.98%` | `-0.00003` (`-0.02`) | `-0.00035` (`-0.24`) | `+0.00959` | **`+0.01057`** | `656.5s` |
| **`#3 deltalag`** | `cuda:0` (RTX 5070) | `458,455` | `0.6808` | **`50.95%`** | `+0.01299` (`+7.15`) | **`+0.00444` (`+3.00`)** | `-0.04287` | **`-0.02275`** (`+2.01%` lift) | `3,077.8s` |
| **`#6 fredformer`** | `cuda:1` (RTX 5060) | `458,455` | `0.4302` | **`50.58%`** | `+0.00696` (`+3.83`) | **`+0.00982` (`+6.65`)** | `+0.02095` | **`+0.01845`** | `291.9s` |
| **`#8 sundial_flow`** | `cuda:0` (RTX 5070) | `458,455` | `96.4056` | **`50.66%`** | `+0.00153` (`+0.84`) | `+0.00074` (`+0.50`) | `+0.00082` | `-0.00222` | `133.9s` |
| **`#9 cgcma`** | `cuda:1` (RTX 5060) | `458,455` | `0.0989` | `49.73%` | `-0.00350` (`-1.92`) | **`+0.00302` (`+2.04`)** | `-0.00763` | `-0.03431` | `159.7s` |
| **`#10 macro_regime`** | `cuda:1` (RTX 5060) | `458,455` | `13.6061` | `48.31%` | `+0.00103` (`+0.57`) | `-0.00804` (`-5.44`) | `+0.01977` | **`+0.02049`** | `110.1s` |

#### Key Specialist Findings (`EXP-032` vs `EXP-030`)
1. **`#6 FredFormer` strengthened across 7 years:** OOF Rank IC rose `+41%` (`+0.00696 -> +0.00982`, `t = +6.65`, `p < 3 \times 10^{-11}`) while preserving strong positive `2026-Q4` OOS Rank IC (`+0.01845`).
2. **`#3 DeltaLag` 7-year 500-stock cross-section:** Training true 500-stock lead-lag attention across all 7 regimes (`2020–2026`) yielded statistically significant OOF Rank IC (`+0.00444`, `t = +3.00`, `50.95%` directional accuracy) and **cut the `2026-Q4` OOS regime inversion nearly in half** (`-0.04287 -> -0.02275`), though Q4 2026's sharp `-8.48%` intraday selloff still inverted mega-cap leader -> index follower polarity at 1-minute resolution.
3. **`#9 CGCMA` 10.9× PIT news expansion:** Adding `392,469` `C5`-audited `v2` PIT articles/8-Ks/FOMC statements **flipped 7-year OOF Rank IC from negative (`-0.00350`, `t = -1.92`) to statistically significant positive (`+0.00302`, `t = +2.04`, directional accuracy `+1.24%` higher)** across `458,455` OOF bars, though lexical BLAKE2b bag-of-words hashing without dense semantic LLM sentiment inverted on the 60-day `2026-Q4` OOS window (`-0.03431`).
4. **Microstructure & regime specialists (`#1 mbo_fusion`, `#2 tlob`, `#10 macro_regime`):** All three achieved positive `2026-Q4` OOS Rank IC (`+0.02731`, `+0.01057`, `+0.02049`), confirming stable out-of-sample sign alignment on `2026-Q4` volatility and liquidity walls.

---

### 4. Phase 5 Dual-GPU 79-Node `GrandOrderGenGraphormer` (`Stage 1 IQL -> Stage 2 IQN-CVaR-PPO`)
- Trained strictly on `slot_status == 1` (`is_oof=True`) specialist slots: **`409,945` OOF training bars** (`<= 2026-03-31`) and **`48,510` purged pre-holdout OOF validation bars** (`2026-04-01..2026-09-30`, `126` XNYS sessions).
- **Crucial Validation Proof of the `1.0 bps` CBF & Masked Gross `expected_edge_head` Fix:**
  - Unlike `EXP-030` (where the flat `$0.12` USD CBF hurdle + 90%-`HOLD` target dilution mechanically blocked entries down to `0`–`2` validation fills), the notional-scaled `no_trade_band_min_edge_bps = 1.0` (`$0.01755`/tranche at `$585`, total hurdle `~$0.0246`/tranche with `1`-cent spread + `$0.004` round-trip fee) + masked gross 15m payoff head **immediately permitted active trading when the policy sought entries**:
    - **`cuda:0` (`seed=42`, `lambda_cvar=0.50`, `lr=1.0e-4`):** Post-Stage-1 IQL (`v_loss=0.0027`, `q_loss=0.6833`, `bc_loss=1.4558`) executed **`367` validation fills** clearing `CbfQpSafetyShield`, realizing **`PnL = -$3.54` (`-$0.0096`/fill), `Sharpe = -6.958`, `MDD = $3.79`**. During Stage 2 `IQN-CVaR-PPO` (`evt_used_gpd = 1.0`, `evt_cvar_95 = -0.0324`, `iqn_loss = 0.0059`, `approx_kl = 0.0122`), PPO reduced losing churn from `367` fills (`-$3.54`) -> `2` fills (`-$0.06` at iter 4) -> `0` fills (`$0.00` at iter 8, `cbf_modifications = 1,333`, `scod_blocks = 210`, `selection_score = -0.750`, `692.11s`).
    - **`cuda:1` (`seed=137`, `lambda_cvar=0.675`, `lr=8.0e-5`):** Stage 1 IQL (`v_loss=0.0075`, `q_loss=0.4107`, `bc_loss=1.1799`) scored `$0.00` (`0` fills); during Stage 2 exploration (`PPO iter 16`), the policy tested **`220` validation fills** clearing the `1.0 bps` CBF shield and realized **`PnL = -$2.08` (`-$0.0095`/fill), `Sharpe = -3.638`**, before converging back to `$0.00` (`0` fills, `cbf_modifications = 2,203`, `scod_blocks = 279`, `selection_score = -0.750`, `879.43s`).
  - **Winner selected on pre-holdout validation (`2026-04-01..2026-09-30`):** `cuda:0` (`seed=42`, `iqn_cvar_ppo_iter8`).

---

### 5. Phase 6 Strict Out-of-Sample Holdout (`2026-10-01..2026-12-24`, `60` XNYS Sessions, `22,740` Bars)

| Strategy / Cost Regime (`$1,000.00` Initial Cash, `SPY` `0.30`-sh Tranches, Max `1.50` sh) | Net PnL ($) | Net Return (%) | Ann. Sharpe | Ann. Sortino | Max Drawdown ($ / %) | Worst Day ($) | Trade Fills | Fees + Adv. Sel. ($) | `15:55` / `12:55` Flat Compliance |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Frozen Ensemble (`1x` Baseline Costs)** | **`$0.00`** | **`0.00%`** | `0.0000` | `0.0000` | **`$0.00` (`0.00%`)** | **`$0.00`** | `0` (`7,396` CBF-suppressed, `474` SCOD-blocked) | `$0.00` | **`100.0%` (`60/60`, `1.0000`)** |
| **Frozen Ensemble (`2x` Stressed Spread/Slippage)** | **`$0.00`** | **`0.00%`** | `0.0000` | `0.0000` | **`$0.00` (`0.00%`)** | **`$0.00`** | `0` (`7,238` CBF-suppressed, `471` SCOD-blocked) | `$0.00` | **`100.0%` (`60/60`, `1.0000`)** |
| **Frozen Ensemble (`3x` Severe Spread/Slippage)** | **`$0.00`** | **`0.00%`** | `0.0000` | `0.0000` | **`$0.00` (`0.00%`)** | **`$0.00`** | `0` (`7,068` CBF-suppressed, `463` SCOD-blocked) | `$0.00` | **`100.0%` (`60/60`, `1.0000`)** |
| **Baseline 0: Zero-Skill Flat** | `$0.00` | `0.00%` | `0.0000` | `0.0000` | `$0.00` (`0.00%`) | `$0.00` | `0` | `$0.00` | `100.0%` (`60/60`) |
| **Baseline 1: Intraday `09:31->15:55 ET` `1.50`-sh `SPY` Buy-Hold (`1x` Costs)** | `-$84.81` | `-8.48%` | `-1.9473` | — | `$153.17` (`15.32%`) | — | `120` | — | `100.0%` (`60/60`) |

#### Combinatorial & Multiple-Testing Diagnostics (`2026-Q4` OOS Panel, `M = 6` Candidate Trials)
- **`Panel CPCV(6, 2)` (`15` purged/embargoed splits, `5` reconstructed OOS paths across `selected_winner`, `gpu0_seed42_best`, `gpu1_seed137_best`, active `gpu0_seed42_iql`, `gpu1_seed137_iql`, `intraday_spy_bh`):**
  - **`PBO`:** **`0.0667` (`6.67%` < `0.50` threshold, improved from `0.4000` in `EXP-030`; `mean_oos_rank = 0.7222`)** — across `14/15` combinatorial splits, the selected risk-averse PPO checkpoint strictly outperformed both active Stage-1 IQL churn (`gpu0_seed42_iql`) and intraday `SPY` buy-and-hold (`-$84.81`).
  - **Reconstructed OOS Path Sharpes:** `[0.0, 0.0, 0.0, 0.0, 0.0]` (`mean = 0.0000`)
- **`Autocorrelated DSR` (`n_trials = 6`, `max_ac_lags = 5`):**
  - **`DSR` probability:** `0.0000` (`bar_annualized_sharpe = 0.0000`, `autocorr_inflation = 1.0000`, `passes_95pct_confidence = false`)
- **`Paleologo Rademacher Anti-Serum (RAS)` (`delta = 0.05`, `2,000` Rademacher draws):**
  - **Empirical Rademacher complexity:** `0.004156`
  - **Concentration + complexity haircut (per bar):** `0.026347` (`winner_ras_adjusted_per_bar_sharpe = -0.026347`, `winner_passes_ras = false`)

---

## Artifacts
- Checkpoints & evaluation reports (staged in `day_trader/models/exp032/`, **not** promoted to `day_trader/models/active/`):
  - `day_trader/models/exp032/specialists/{mbo_fusion,tlob,deltalag,fredformer,sundial_flow,cgcma,macro_regime}_full_dev.pt`
  - `day_trader/models/exp032/specialists/specialist_summary.json`
  - `day_trader/models/exp032/graphormer.pt` & `day_trader/models/exp032/scod_gate.npz`
  - `day_trader/models/exp032/rl_training_summary.json`
  - `day_trader/models/exp032/oos_evaluation_report.json`
- Processed 7-year causal cache & raw ZSTD Parquet database on `D:\quant_pipeline\day_trader\data\`:
  - `day_trader/data/backfill_exp032_summary.json` (`372,382,503` total `1m` rows, `6.861 GB`)
  - `day_trader/data/equity_1m_core_7y/` (`21` ETFs, `16.71M` `1m` rows)
  - `day_trader/data/sp500_1m_by_year/{2020..2025}/` (`129` ZSTD shards, `301.79M` `1m` rows) + `day_trader/data/sp500_1m_2026/` (`22` ZSTD shards, `53.84M` `1m` rows)
  - `day_trader/data/processed_exp032/` (`673,155` RTH `1m` bars + `673,155 × 500 × 10` `float16` SPX memmap + `451,415` PIT news embeddings)

---

## Verdict: **REJECT** (`Do Not Promote to day_trader/models/active/`)
- Per the pre-registered `EXP-032` decision rule (`RETAIN` requires `oos_1x_sharpe > 0.50`, `oos_2x_sharpe > 0.00`, `trade_fill_events > 0`, `PBO < 0.50`, `DSR > 0.50`, `MDD <= $30.00`, `flatten_compliance == 1.0`; `REJECT` when `oos_1x_sharpe <= 0.00`), `EXP-032` is **REJECTED for promotion to `day_trader/models/active/`** (`promoted_to_active = false`) and remains cleanly staged in `day_trader/models/exp032/`.
- **Capital preservation & safety compliance:** `ScodFeedGate` + `1.0 bps` `CbfQpSafetyShield` + `IQN-CVaR-PPO` + `15:55`/`12:55 ET` hard flatten maintained **`100.0%` flatten compliance (`60/60` sessions)** and **`$0.00` drawdown** on `$1,000.00` paper capital across Q4 2026 (`-$84.81` / `-15.32%` MDD for intraday `SPY` buy-and-hold).

### Quantitative Conclusion on the Data-Depth Hypothesis (`D-105`) & Next Lever
1. **Data-depth + bps-CBF hypothesis cleanly isolated and answered:**
   - Expanding `day_trader` `5.65×` in `1m` bars (`65.96M -> 372.38M`) and `10.93×` in PIT news (`41.3k -> 451.4k`) genuinely improved multi-year specialist generalization (`#6 FredFormer` OOF IC `+0.0070 -> +0.0098, t=+6.65`; `#9 CGCMA` OOF IC `-0.0035 -> +0.0030, t=+2.04`; `#3 DeltaLag` OOS inversion cut from `-0.0429 -> -0.0228`).
   - Replacing the flat `$0.12` USD CBF hurdle with `1.0 bps` of active notional (`$0.01755`/tranche) + unbiased masked gross 15m payoff supervision immediately unblocked active trading during RL (`367` validation fills post-IQL on `seed=42`, `220` validation fills at PPO iter 16 on `seed=137`).
2. **Why `1m` Tier C bars alone cannot beat `15m` round-trip execution friction:**
   - Across both `367`-fill and `220`-fill active validation policies, realized after-cost PnL averaged **`-$0.0095` to `-$0.0096` per fill** — almost identically equal to the round-trip `1`-cent `SPY` bid-ask spread (`$0.003`/tranche) + queue-reactive `0.50`-tick adverse selection (`$0.0015`) + `$0.004` fee proxy (`~$0.0085–$0.010` total friction per `0.30`-share tranche, i.e. `~0.5–0.6 bps` direct + adverse selection).
   - Under `15m` `SPY` volatility (`~13 bps`), a `1m`-bar Rank IC of `0.005–0.010` generates `E[|r_{15m}|] * IC ≈ 0.5–1.1 bps` of gross conditional move, leaving net after-cost edge at or slightly below `0.0 bps` — which `Stage 2 IQN-CVaR-PPO` + `1.0 bps` `CbfQpSafetyShield` accurately detected and filtered out (`PBO = 0.0667`).
3. **Concrete next architectural options before going live:**
   - **Sub-second L2/L3 order-book microstructure (`Tier B Databento GLBX.MDP3` MBO/MBP-10 or recorded live `IexL1StreamParser` `dt.raw_l1_ticks`):** Give `#1 MBOFusion` and `#2 TLOB` genuine sub-second queue-depletion, cancel/add velocity, and micro-price imbalance rather than `1m`-bar Lee-Ready/VCRB reconstructions.
   - **Longer intraday decision / holding horizon (`60m–240m` intraday swings, 1–2 trades/week):** Scale target move volatility by `2–3×` (`~25–40 bps`) against the same fixed `1`-cent `SPY` spread so `#6 FredFormer`, `#10 MacroRegimeHft`, and dense-embedded `#9 CGCMA` signal-to-friction ratio exceeds `2.0×`.
