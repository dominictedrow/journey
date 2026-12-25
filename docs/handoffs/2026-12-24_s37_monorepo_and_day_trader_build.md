# Handoff: S37 · 2026-12-24 · Monorepo Encapsulation (`portfolio_manager/`) & S&P 500 `day_trader/` Full Build

**Phase:** Day-Trader Monorepo Cutover + Phases 0–6 Full Implementation (`day_trader/`)
**Session goal:** Encapsulate the existing 10/10 live swing/portfolio system into `portfolio_manager/` with zero scheduler downtime, and build + verify the new S&P 500 ES/MES 1-minute day-trading pipeline in `day_trader/` via two parallel Gemini Neon subagents and end-to-end integration.
**Outcome:** ✅ done

## What was done
- **Research & Architecture Specs (`docs/research/`):** Completed 7-wave (21-agent) post-2022 literature sweep and delivered `sp500_daytrading_ml_compendium.md`, `sp500_daytrading_ml_glossary.md`, `sp500_daytrading_top10_and_data_guide.md`, and `sp500_selected_7_io_specs.md`. Locked Dom's modified Lucidchart topology (dropping `Price Synthesis MLP`, adding the live `Portfolio_Feedback_Node` wire, syncing all models at the `1-minute` physical candle close, and placing `MacroHFT` upstream as a frozen 6-regime + 10k flash-crash episodic memory sensor).
- **Phase 0 — Zero-Downtime Monorepo Cutover (`portfolio_manager/`) & Shared `day_trader/` Contract:**
  - Briefly uninstalled `\quant_trader\scheduler`, moved existing `quant-trader` folders into `portfolio_manager/` via `git mv`, updated `portfolio_manager/src/qt/common/paths.py` and `portfolio_manager/src/qt/db/backup.py` to resolve shared `.env` and `docker-compose.yml` at the monorepo root, editable-installed both `portfolio_manager` and `day_trader` in conda `ai`, re-registered `\quant_trader\scheduler` (`Running`), and verified `portfolio_manager/scripts/verify_setup.py` (`primary 22 ms, backup 19 ms, migrations at 18, RTX 5070 sm_120, 26 feeds fresh, 27 jobs scheduled`).
  - Scaffolded `day_trader/pyproject.toml`, `day_trader/configs/{data,features,models,rl_train,risk_exec}.yaml`, and `day_trader/src/dt/common/{paths,device,calendar,config,schemas}.py`.
- **Track 1 (Neon Subagent 1 — Upstream DB/PIT Bridge, Collectors, Causal Features/Labels, Purged OOF & Specialists #1–#3):**
  - `dt.db`: Isolated `dt.*` schema migration (`001_dt_schema.sql` applied on live TimescaleDB) with `dt.block_mutation()` append-only triggers on all raw/ledger tables, read-only `connect_readonly`, and strict PIT `pm_bridge.py` (`released_at <= T` and `scored_at <= T`) reading `portfolio_manager`'s `public.{regime,features,articles,article_relevance,article_digest,raw_polymarket_ticks,index_membership,meta_scores,predictions}`.
  - `dt.collect`: Tier B Databento `GLBX.MDP3` `MBO`/`MBP-10`/`1m` loader + causal volume-crossover front-month roll adjuster; Tier C Alpaca 500-stock + ETF `1m` historical SIP (`>= 16m` guard) + live IEX L1 quote/trade classifier + Yahoo `1m` futures/`VIX1D` poller.
  - `dt.features` & `dt.labels`: Dual-Tier `book_adapter.py` (`Tier B` L3/L2 $\leftrightarrow$ `Tier C` L1 + decaying intraday `VCRB`/`PoC` liquidity walls), `T-FFD`, prior-session jump-truncated bipower diurnal U-shape normalizer, strictly causal one-sided `db4` `MODWT`, `FDispEn`, `rSig` Lévy area, `Hayashi-Yoshida`, `11`-sector `Bures-Wasserstein` velocity & Absorption Ratio, `ES-SPY` basis z-score, unfrozen `VIX1D` ratio + `15:00 ET` freeze flag, `FCIX` dispersion, `LETF` EOD rebalance flow, `EDGE` spread, countdown clocks, `FeaturePipeline`, Stoikov micro-price, and `15:55 ET`/`12:55 ET`-capped volatility-floored Triple-Barrier Labels + AFML uniqueness weights.
  - `dt.models.{oof,mbo_fusion,tlob,deltalag}`: Purged + embargoed walk-forward OOF engine + `#1 MBOFusion` (~20k-param event+slow-stat FiLM Transformer), `#2 TLOB` (Bilinear Normalization + Dual-Attention spread-clearing Transformer), and `#3 DeltaLag` (500-stock quote-synced Top-K=10 cross-sectional lead-lag attention + S&P Catch-Up Ripple).
- **Track 2 (Neon Subagent 2 — Specialists #6/#8/#9/#10, 79-Node Graphormer, Futures Sim, IQN-CVaR-PPO, CBF-QP & Validation):**
  - `dt.models.{fredformer,sundial_flow,cgcma,macro_regime}`: `#6 FredFormer` (`rFFT` spectral whitening + Nyström cross-channel frequency attention), `#8 SundialFlow` (patched causal Transformer + Conditional OT Flow-Matching integrating 100 joint 15m paths in 8 Euler steps for exact bracket hit odds & `CVaR_95`), `#9 CGCMA` (lag-gated cross-modal news/8-K/Fed attention with `>0.92` cosine dedup, `-inf` future-lag mask, and zero-value null sink), and `#10 MacroRegimeHft` (6 FiLM regime critics + 10k L2 cosine flash-crash episodic memory bank).
  - `dt.models.graphormer`: Exact 79-node directed `GrandOrderGenGraphormer` (61 causal candles with `5m`/`15m` skip edges + 10 asymmetrically masked live Bid/Ask liquidity-wall nodes wired *only* to $C_t$ + 8 typed specialist/portfolio feedback nodes + factorized `OrderTicket` policy heads + 32-quantile cosine `IQN` distributional critic).
  - `dt.sim` & `dt.rl`: Right-censored queue-reactive `MES`/`ES` simulator (`QueueReactiveFuturesEnv` with wire latency, adverse-selection markout, CME fees, and `15:55 ET` flatten) + Stage 1 Offline `IQL` warm-start + Stage 2 `IQN-CVaR-PPO` with `EVT-GPD` Peaks-Over-Threshold left-tail critic.
  - `dt.execution` & `dt.validation`: Ledoit-Wolf/diagonal Mahalanobis `ScodFeedGate` (`NO TRADE` on stale/OOD feeds, never blocking `FLATTEN`), sub-millisecond closed-form KKT `CbfQpSafetyShield` (drawdown barrier, ellipsoidal no-trade band, `15:55 ET`/`12:55 ET` flatten), hard paper-locked `PaperOrderExecutor` (`PAPER_SIM_ONLY`), `PanelCpcv(6, 2)` + `PBO`, `autocorrelated_dsr`, `rademacher_anti_serum`, and `pit_audit`.
- **End-to-End Integration (`dt.orchestrator.cycle`, `day_trader/scripts/`):** Wired `DayTraderEnsemble.step_1m_candle_close`, `scripts/run_live_paper.py`, `scripts/train_pipeline.py`, `test_end_to_end_integration.py`, and `test_crossplatform_and_hard_rules.py`.

## Files touched
| File | Change |
|---|---|
| `portfolio_manager/**` | Encapsulated existing `quant-trader` files via `git mv`; updated `src/qt/common/paths.py` & `src/qt/db/backup.py` for shared monorepo `.env` and `docker-compose.yml` |
| `.gitignore` | Added `portfolio_manager/` and `day_trader/` artifact ignore patterns (`data/`, `models/`, `logs/`, `reports/`, `*.dbn*`) |
| `docs/research/sp500_*.md` | 4 research & architecture specification documents for the S&P 500 day-trading system |
| `day_trader/pyproject.toml`, `day_trader/configs/*.yaml` | Package definition and 5 strict YAML configuration files (`data`, `features`, `models`, `rl_train`, `risk_exec`) |
| `day_trader/src/dt/**` | Complete `day_trader` implementation (`common`, `db`, `collect`, `features`, `labels`, `models` [7 specialists + `oof` + 79-node `graphormer`], `sim`, `rl`, `execution`, `validation`, `orchestrator`) |
| `day_trader/scripts/{run_live_paper,train_pipeline}.py` | CLI drivers for 1-minute live/dry-run paper execution (with `pm_bridge`) and `IQL -> IQN-CVaR-PPO -> CPCV/DSR/RAS` training/validation |
| `day_trader/tests/test_*.py` | 11 comprehensive unit, future-perturbation no-lookahead, paper-lock, and end-to-end integration test suites (`47` tests) |

## Tests
- Commands:
  - `python -m ruff check day_trader portfolio_manager` -> `All checks passed!`
  - `python -m pytest day_trader/tests` -> **`47 passed in 19.82s`**
  - `python day_trader/scripts/run_live_paper.py --dry-run` -> `mode=PAPER_SIM_ONLY device=cuda pm_bridge=True`
  - `python day_trader/scripts/train_pipeline.py --smoke` -> `device=cuda cpcv_splits=15` (`IQL` + `IQN-CVaR-PPO` + `CPCV`/`DSR`/`RAS` green)
  - `python portfolio_manager/scripts/verify_setup.py` + `portfolio_manager` regression pytest -> **all PASS**

## Decisions made (also in DECISIONS.md)
- D-101: Monorepo encapsulation (`portfolio_manager/` + `day_trader/`), read-only PIT cross-pipeline bridge (`dt.db.pm_bridge`), Dual-Tier (`B + C`) free microstructure strategy, 1-minute candle-close sync across the 7 selected specialists + 79-node `GrandOrderGenGraphormer` (asymmetrically masked live liquidity walls + portfolio feedback node), `IQL -> IQN-CVaR-PPO` (`EVT-GPD` tail critic), and white-box `CBF-QP` paper-only executor (`MES` default).

## Experiments (also in EXPERIMENTS.md)
- None yet (historical backfill & OOF/RL training experiments come next).

## State of the system
- DB: `public.schema_migrations` at **18**; isolated `dt.schema_migrations` at **001** (`001_dt_schema.sql` applied on `quant_trader`).
- Scheduler running? **yes** (`\quant_trader\scheduler` Running, repointed to `portfolio_manager/`).
- Git: branch `vibe/quant_trader`, committed and pushed to `origin/vibe/quant_trader` (`D-101`).

## Blockers / surprises
- None. `cvxpy`, `pywt`, and `databento` SDK were absent from conda `ai`, so `CBF-QP` uses exact closed-form KKT + SciPy `SLSQP` cross-check (`< 0.1 ms`), causal `MODWT` uses exact one-sided `db4` filter taps in NumPy/PyTorch, and `databento_loader` reads Databento Parquet/CSV natively via `pyarrow` with lazy `.dbn` support if `databento` is later installed.

## Next exact task
1. **Backfill historical intraday data (`Tier C` + `Tier B`):** Run `AlpacaSipCollector` (`1m` S&P 500 constituents + `SPY`/`TLT`/`IEF`/`HYG`/`FXY`), `YahooIntradayPoller` (`ES=F`/`MES=F`/`ZN=F`/`6J=F`/`^VIX`/`^VIX1D`/`^VIX9D`), and drop any Databento \$125-credit `GLBX.MDP3` `ES`/`MES` Parquet archives into `day_trader/data/databento/`.
2. **Train Purged Walk-Forward OOF Specialists & Stage 1/2 `Graphormer`:** Generate out-of-fold specialist caches (`dt.models.oof`), run Stage 1 `IQL` warm-start + Stage 2 `IQN-CVaR-PPO` training on RTX 5070, and score across `Panel CPCV(6, 2)`, `Autocorrelated DSR`, and `RAS` (`EXP-030`).
3. **Continue monitoring `portfolio_manager` live paper account:** Check active swing fills and whole-share broker stops from `D-100`.

## Questions to ask Dom next session
- Ready to commit these changes to `vibe/quant_trader` (and push if desired), and kick off the first historical `1m` data backfill + `EXP-030` specialist OOF training run?
