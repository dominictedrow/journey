# EXP-032: Day Trader Full 7-Year (2020–2026) S&P 500 1m Cross-Section, 429k PIT Articles & Bps-Scaled CBF No-Trade Band ($1,000 SPY 1x)

## Design (pre-registered)
- **Date / phase / session:** 2026-12-28 / `day_trader` Option B Full 7-Year Database Expansion & Dual-GPU Retrain (`D-105`)
- **Hypothesis:** Expanding `day_trader`'s training database from `65.96M` `1m` bars (`2022–2026` ETFs + `2026`-only SPX + `41.3k` `v1` news rows) to the **full 7-year (`2020-01-02..2026-12-24`, `~1,753` sessions, `~672k` RTH bars, `~395M` `1m` bars) survivorship-free S&P 500 + core/sector ETF `1m` SIP cross-section** plus **`429,573` `C5`-audited PIT `2016–2026` articles/8-Ks/FOMC statements**, and replacing `CbfQpSafetyShield`'s flat `$0.12` USD hurdle (+ `expected_edge_head` 90%-`HOLD` dilution / double-friction bug) with a notional-scaled **`no_trade_band_min_edge_bps = 1.0` (`1.0 bps` of active trade notional above round-trip spread + fees)** and unbiased gross directional 15m payoff supervision will:
  1. Eliminate `#3 DeltaLag`'s single-year 2026 regime inversion (`OOF +0.0130 -> OOS -0.0429` in `EXP-030`) by training lead-lag attention across COVID-crash `2020`, low-rate `2021`, bear `2022`, regional-bank `2023`, and `2024–2026`.
  2. Lift `#9 CGCMA` (`OOS -0.0076` in `EXP-030`) via a >10× expansion in strictly PIT corporate 8-K, Alpaca News, GDELT, and FOMC events.
  3. Allow genuine positive-edge `$1,000` fractional `SPY` trades (`0.30`–`1.50` shares) to clear `CbfQpSafetyShield` while blocking sub-cost noise, achieving positive OOS after-cost Sharpe (`> 0.50`), `PBO < 0.50` on `Panel CPCV(6, 2)`, and `Autocorrelated DSR > 0.50` on the untouched `2026-Q4` holdout.
- **Why it matters:** Directly tests Dom's data-depth hypothesis for `day_trader` before deciding whether to promote `day_trader/models/exp032/` to `day_trader/models/active/` or add paid/credit Tier B Databento `GLBX.MDP3` L3 order-book data next.
- **Data (`D:\quant_pipeline\day_trader\data\`):**
  - **7-Year Core + Sector `1m` ETF Panel (`2020-01-02..2026-12-24`):** `21` ETFs (`SPY, SH, IVV, VOO, RSP, TLT, IEF, HYG, FXY, VIXY` + `11` GICS SPDRs `XLK..XLB`), extending existing `2022–2026` ZSTD Parquets with `2020–2021` Alpaca SIP `1Min` (`adjustment=all`, `released_at = ts_open + 1 min`) into `data/equity_1m_core_7y/` and syncing core ETFs into `dt.raw_equity_1m`.
  - **7-Year Survivorship-Free S&P 500 `1m` Cross-Section (`2020-01-02..2026-12-24`):** Year-partitioned ZSTD Parquet shards (`data/sp500_1m_by_year/{2020..2025}/batch_*.parquet` + reused `data/sp500_1m_2026/batch_*.parquet`) covering all PIT active SPX constituents per year from `portfolio_manager/v2/data/clean/d12_sp500_membership/membership_intervals.parquet` (`782` PIT intervals) unioned with `public.index_membership` (`index_code = 'SPX'`), strictly gated at inference/training bar `T` by PIT membership (`start_known_time <= T < end_known_time`).
  - **Unified PIT News, Form 8-K & FOMC Stream (`2020–2026`):** `429,573` `C5`-audited PIT records read-only from `portfolio_manager/v2/data/clean/articles.parquet` (`known_time <= T`) merged & deduplicated with `public.{articles, article_relevance, article_digest}` (`released_at <= T` and `scored_at <= T`).
  - **Yahoo `1m` Futures / Vol + `pm_bridge` PIT Macro/Regime:** Trailing Yahoo `1m` (`ES=F, MES=F, ZN=F, ZT=F, 6J=F, ^VIX, ^VIX1D, ^VIX9D`) + causal ETF/daily `public.{regime, raw_macro, meta_scores}` proxies (`asof / released_at <= T`).
  - **Feature version:** `dt_tier_c_v2_exp032` (full-history `2020–2026` 500-stock `(T, 500, 10)` `float16` memmap, full-history 500-stock `FCIX` dispersion, 48-channel causal candle matrix, Tier C `VCRB`/`PoC` liquidity walls, and `15:55 ET`/`12:55 ET`-capped Volatility-Floored Triple-Barrier Labels).
- **Splits (identical sealed OOS boundary as `EXP-030`):**
  - **Development / Purged OOF Window (`2020-01-02..2026-09-30`):** `PurgedWalkForwardSplitter(n_splits=5, purge_minutes=30, embargo_minutes=60, min_train_sessions=500)` generating strictly `is_oof=True` specialist predictions across the expanded 7-year development window, plus frozen full-dev (`<= 2026-09-30`) specialist fits for OOS inference.
  - **Pre-Holdout Model Selection Fold (`2026-04-01..2026-09-30`):** Purged OOF validation window (`126` XNYS sessions) used strictly to select between parallel dual-GPU `GrandOrderGenGraphormer` seeds (`cuda:0` seed `42` vs `cuda:1` seed `137`) before touching OOS once.
  - **Strict Out-of-Sample Holdout (`2026-10-01..2026-12-24`):** `60` XNYS sessions (`22,740` bars) purged (`30m`) and embargoed (`60m`) from development, evaluated once at `1x`, `2x`, and `3x` costs + `Panel CPCV(6, 2)`, `Autocorrelated DSR`, and `RAS`.
- **Baseline to beat:**
  1. Zero-skill flat baseline (`$0.00` PnL, `0.00` Sharpe) and `EXP-030` (`$0.00` PnL, `0` fills).
  2. Intraday `09:31 ET -> 15:55 ET` (`12:55 ET` early-close) `1.50`-share `SPY` buy-and-hold-flatten baseline (`-$84.81` / `-8.48%` in Q4 2026).
- **Model / config:**
  - `day_trader/configs/{data,features,models,rl_train,risk_exec}.yaml` (`exp032_backfill`, `no_trade_band_min_edge_bps: 1.0`).
  - **Dual-GPU Specialist OOF Orchestrator:**
    - `cuda:0` (RTX 5070 12 GB): `#2 TLOB`, `#3 DeltaLag`, `#8 SundialFlow`
    - `cuda:1` (RTX 5060 8 GB): `#1 MBOFusion`, `#6 FredFormer`, `#9 CGCMA`, `#10 MacroRegimeHft`
  - **Dual-GPU 79-Node `GrandOrderGenGraphormer` (`Stage 1 IQL -> Stage 2 IQN-CVaR-PPO`):**
    - `cuda:0`: seed `42` (`lambda_cvar=0.50`, `lr=1.0e-4`)
    - `cuda:1`: seed `137` (`lambda_cvar=0.675`, `lr=8.0e-5`)
    - `expected_edge_head` supervised on directional non-`HOLD` actions against unbiased signed **gross** 15-minute USD payoff (no `max(0, .)` rectification, no `HOLD -> 0` shrinkage, no double-counted friction), paired with `CbfQpSafetyShield(no_trade_band_min_edge_bps=1.0)` comparing predicted gross USD edge against `round_trip_friction + notional * 1.0e-4 * max(1.0, ellipsoid_norm)`.
- **Costs:**
  - `SPY` `$1,000.00` initial cash; `unit_shares=0.30`, `tick_size=$0.01`, `tick_value_usd=$0.003`, `exchange_fee_per_side_usd=$0.002` per `0.30`-share unit; queue-reactive passive adverse selection `0.50` ticks; marketable slippage `0.25` ticks + empirical half-spread (`>= 1` tick), evaluated at `1x`, `2x`, and `3x` cost multipliers.
- **Metrics & Decision Rule:**
  - **RETAIN** (promote `models/exp032/` -> `day_trader/models/active/`) if: OOS `1x`-cost Sharpe `> 0.50`, `2x`-cost Sharpe `> 0.00`, `trade_fill_events > 0`, `Panel CPCV(6, 2)` `PBO < 0.50`, `Autocorrelated DSR > 0.50`, OOS Max Drawdown `<= $30.00` (`3.0%`), and `100%` sessions end flat by `15:55 ET`/`12:55 ET`.
  - **REJECT** if: OOS `1x`-cost Sharpe `<= 0.00`, `PBO >= 0.65`, or any overnight inventory / paper-lock / PIT violation occurs.
  - **INCONCLUSIVE** (keep staged in `day_trader/models/exp032/` without promoting to `active/`) if: `0.00 < OOS 1x-cost Sharpe <= 0.50`, or `0.50 <= PBO < 0.65`, or `DSR <= 0.50`.
- **Leak checks:**
  - `released_at = ts_open + 1 min` verified on every `1m` bar across `2020–2026`.
  - Deterministic `2020-01-02` PIT SPX constituent slot assignment (future `2021–2026` SPX additions never permute earlier slot indices) + per-bar PIT membership mask (`start_known_time <= T < end_known_time`).
  - Strict `known_time <= T` on `v2/data/clean/articles.parquet` and `released_at <= T` & `scored_at <= T` on `public.*`.
  - No-lookahead future-perturbation unit tests pass (`pytest day_trader/tests` + `ruff check day_trader`).
