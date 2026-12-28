# EXP-030: Day Trader Hybrid 5Y/1Y Option B Backfill & Dual-GPU Training ($1,000 SPY 1x)

## Design (pre-registered)
- **Date / phase / session:** 2026-12-28 / `day_trader` Option B Real-Data Training & Validation (`D-103`)
- **Hypothesis:** Training the 7 purged walk-forward OOF intraday specialists (`#1 MBOFusion`, `#2 TLOB`, `#3 DeltaLag`, `#6 FredFormer`, `#8 SundialFlow`, `#9 CGCMA`, `#10 MacroRegimeHft`) + 79-node `GrandOrderGenGraphormer` (`Stage 1 IQL -> Stage 2 IQN-CVaR-PPO` with `EVT-GPD` tail penalty) on Option B (`2022–2026` 5-year `1m` `SPY` + `SH` + macro ETFs + `public.*` PIT news/macro/regime + `2026` 1-year `1m` 500-stock S&P 500 cross-section) for the `$1,000` `SPY` contract spec (`0.30`-share tranches, max `1.50` shares, `15:55 ET` flatten) achieves positive OOS after-cost Sharpe, `PBO < 0.50` on `Panel CPCV(6, 2)`, and positive `Autocorrelated DSR` vs zero-skill / intraday buy-and-hold baseline.
- **Why it matters:** Determines whether to promote the Option B real-data `day_trader` checkpoints into `day_trader/models/active/` for autonomous `$1,000` `SPY`/`SH` intraday paper execution alongside `portfolio_manager`, or keep them staged in `day_trader/models/exp030/` pending deeper historical L3/constituent data expansion.
- **Data:**
  - **Core 5-Year `1m` ETF Panel (`2022-01-03..2026-12-24`):** Alpaca SIP `1Min` (`adjustment=all`, `recent_guard_min >= 16`) for `SPY`, `SH` (1x inverse ETF for bearish `$1k` legs), `IVV`, `VOO`, `RSP`, `TLT`, `IEF`, `HYG`, `FXY`, plus sector ETF proxies if available; persisted to ZSTD Parquet on `D:\quant_pipeline\day_trader\data\equity_1m_core\` and `dt.raw_equity_1m` with strict `released_at = ts_open + 1 min`.
  - **Yahoo `1m` Futures / Vol Panel:** Live/recent `YahooIntradayPoller` `1m` bars (`ES=F, MES=F, ZN=F, ZT=F, 6J=F, ^VIX, ^VIX1D, ^VIX9D`) into `dt.raw_futures_1m` and `day_trader/data/yahoo_1m/`, paired with strictly causal ETF + `pm_bridge` daily `VIX`/macro proxies and explicit proxy/missing indicators prior to Yahoo's trailing `1m` window.
  - **2026 500-Stock S&P 500 `1m` Cross-Section (`2026-01-02..2026-12-24`):** Survivorship-free PIT S&P 500 constituents queried read-only from `public.index_membership` (`index_code = 'SPX'`), fetched via Alpaca SIP `1Min` (`adjustment=all`) into ZSTD Parquet on `D:\quant_pipeline\day_trader\data\sp500_1m_2026\` (with explicit pre-2026 cross-ETF availability mask for `#3 DeltaLag`).
  - **Read-Only `pm_bridge` PIT Joins (`public.*`):** `public.articles` + `public.article_relevance` + `public.article_digest` (`released_at <= T` AND `scored_at <= T`), `public.regime` (`asof <= T`), `public.features` (`asset_id IS NULL`, `asof <= T`), and `public.meta_scores` (`asof <= T`).
  - **Feature version:** `dt_tier_c_v1_exp030` (`48`-dim causal candle vector + `BookSnapshotContract` Tier C `VCRB`/`PoC` decaying Bid/Ask liquidity walls + `15:55 ET`/`12:55 ET`-capped Volatility-Floored Triple-Barrier Labels).
- **Splits:**
  - **Development / Purged OOF Window (`2022-01-03..2026-09-30`):** `PurgedWalkForwardSplitter(n_splits=5, purge_minutes=30, embargo_minutes=60)` generating strictly `is_oof=True` specialist predictions (`SpecialistOutput`) across the development window, plus a frozen full-dev specialist fit (`<= 2026-09-30`, purged from holdout) exclusively for OOS inference.
  - **Pre-Holdout Model Selection Fold (`2026-04-01..2026-09-30`):** Used to select between parallel dual-GPU `GrandOrderGenGraphormer` training runs (`cuda:0` seed `42` vs `cuda:1` seed `137`) before touching the OOS holdout once.
  - **Strict Out-of-Sample Holdout (`2026-10-01..2026-12-24`):** ~60 XNYS sessions purged (`30m`) and embargoed (`60m`) from development, with full 500-stock `DeltaLag` and `pm_bridge` PIT coverage, evaluated once + `PanelCpcv(6, 2)` (15 combinatorial purged/embargoed splits, 5 reconstructed OOS paths).
- **Baseline to beat:**
  1. Zero-skill flat baseline (`$0.00` PnL, `0.00` Sharpe).
  2. Intraday `09:31 ET -> 15:55 ET` (`12:55 ET` early-close) `1.50`-share `SPY` buy-and-holdflatten baseline after identical spread/slippage/fee friction.
- **Model / config:**
  - `day_trader/configs/{data,features,models,rl_train,risk_exec}.yaml`
  - **Dual-GPU Specialist OOF Orchestrator:**
    - `cuda:0` (RTX 5070 12 GB): `#2 TLOB`, `#3 DeltaLag`, `#6 FredFormer`, `#8 SundialFlow`
    - `cuda:1` (RTX 5060 8 GB): `#1 MBOFusion`, `#9 CGCMA`, `#10 MacroRegimeHft`
  - **Dual-GPU 79-Node `GrandOrderGenGraphormer` (`Stage 1 IQL -> Stage 2 IQN-CVaR-PPO`):**
    - `cuda:0`: seed `42` (`cvar_alpha=0.05`, `lambda_cvar=0.50`)
    - `cuda:1`: seed `137` (`cvar_alpha=0.05`, `lambda_cvar=0.65`)
  - **Execution Safety Shield:** `ScodFeedGate` + `CbfQpSafetyShield` (`max_contracts=5` x `0.30` shares = `1.50` shares max, `max_daily_loss_usd=30.0`, `no_trade_band_min_edge_usd=0.12`, mandatory `15:55 ET`/`12:55 ET` flatten, `PAPER_SIM_ONLY`, `connect_alpaca=False`).
- **Costs:**
  - `SPY` `$1,000.00` initial cash; `unit_shares=0.30`, `tick_size=$0.01`, `tick_value_usd=$0.003`, `exchange_fee_per_side_usd=$0.002` per `0.30`-share unit; queue-reactive passive adverse selection `0.50` ticks; marketable slippage `0.25` ticks + empirical half-spread (`>= 1` tick).
  - Evaluated under both **1x** baseline spread/slippage and **2x** stressed spread/slippage costs.
- **Metrics:**
  - **Primary:** OOS annualized after-cost Sharpe ratio (1x costs), `Panel CPCV(6, 2)` `PBO`, `Autocorrelated DSR`, and `100%` `15:55 ET`/`12:55 ET` flatten compliance.
  - **Secondary:** Per-specialist OOF loss, directional accuracy, and Rank IC; OOS net PnL (`$` and `%` on `$1,000`), 2x-cost Sharpe, Sortino, Max Drawdown (`$` and `%`), daily win rate, trade count, and `Rademacher Anti-Serum (RAS)` haircut.
- **Decision rule:**
  - **RETAIN** (promote to `day_trader/models/active/`) if: OOS 1x-cost Sharpe > `0.50`, 2x-cost Sharpe > `0.00`, `Panel CPCV(6, 2)` `PBO < 0.50`, `Autocorrelated DSR > 0.50` (positive skill over null trials and beats zero-skill baseline), OOS Max Drawdown <= `$30.00` (`3.0%`), and `100%` sessions end flat by `15:55 ET`/`12:55 ET`.
  - **REJECT** if: OOS 1x-cost Sharpe <= `0.00`, `PBO >= 0.65`, or any overnight inventory / paper-lock / PIT violation occurs.
  - **INCONCLUSIVE** (keep staged in `day_trader/models/exp030/` without promoting to `active/`) if: `0.00 < OOS 1x-cost Sharpe <= 0.50`, or `0.50 <= PBO < 0.65`, or `DSR <= 0.50` due to limited ~60-session OOS sample length.
- **Leak checks:**
  - Future-perturbation no-lookahead unit tests pass on all feature, book-wall, `pm_bridge`, and dataset builders.
  - `released_at = ts_open + 1 min` enforced on every historical `1m` bar (`released_at <= T` and `scored_at <= T` on all `pm_bridge` rows).
  - `GrandOrderGenGraphormer` consumes strictly `is_oof=True` purged walk-forward specialist predictions on development (`<= 2026-09-30`) and frozen dev-only specialist weights on OOS (`>= 2026-10-01`).
  - Survivorship-free PIT S&P 500 membership from `public.index_membership` (`released_at <= T`).
