# Portfolio Manager v2 — Build Status

Last updated: 2026-12-28T08:20:00Z
Concurrency cap: max 6 subagents at a time
Data storage: `portfolio_manager/v2/data` -> NTFS junction to `D:\quant_pipeline\portfolio_manager\v2\data` (~1.75 TiB free)
Python env: conda `ai` (Python 3.14)
Git freeze tag: `contracts-v1` (`112f20d`, `git diff contracts-v1 -- portfolio_manager/v2/contracts` = empty)
Data gate: **13 / 13 DATASETS PASS — UNSIGNED / LOCKED** (`reports/data_gate.json`: `ready_to_train_free_data: true`, `signed_by: null`, `signed_date: null` — awaiting Dom's explicit `"OK to train"` sign-off before Wave 3 real-data training)

## Wave 0 — Foundations
| Task | Description | Status | Verifier | Notes |
| --- | --- | --- | --- | --- |
| W1 | Repo layout, configs, lock, reports | DONE | PASS | Verified + leak-audited |
| W2 | Data formats, validators, as-of join, wiring, folds | DONE | PASS | Frozen at `contracts-v1` |
| W3 | Deterministic synthetic data (`tests/fake_data/`) | DONE | PASS | All 5 Parquet tables verified |
| R0 | Read-only v1 reuse audit | DONE | N/A | Saved to `reports/v1-reuse-audit.md` |

## Wave 1 — Data Lane (12/12 PASS + Full Backfills & PIT Remediation Complete; D13 skipped)
| Task | Source | Status | Verifier | Post-Remediation Coverage |
| --- | --- | --- | --- | --- |
| D1 | Alpaca stock/ETF candles | DONE | PASS | `15,653,965` rows (`798/798` `1Day` 2016–2026 + `36/36` core `30Min` 2016–2026) |
| D2 | Alpaca stock quotes/trades | DONE | PASS | `509,900` rows (`50` S&P 500 stocks × `60` sessions RTH O2-aligned snapshots) |
| D3 | Binance / Alpaca crypto candles | DONE | PASS | `11,029,905` rows (`13` coins × `30m`, `2h`, `1d`, 2017–2026) |
| D4 | CryptoHFTData / OKX order book depth | DONE | PASS | `3,034,000` rows (`35` days streamed OKX 10-lvl L2 across `BTC`/`ETH`/`SOL`, `0.101 GB`, `0 ns` drift) |
| D5 | Yahoo 6 commodities | DONE | PASS | `124,670` rows (`0` OHLC violations, `0` non-positive prices; 2016–2026 `1d` + 60d `30m`) |
| D6 | Alpaca stock & crypto news | DONE | PASS | `331,674` full-body articles (`2026-04-29..2026-12-28`, `0` missing bodies) |
| D7 | GDELT & Fed FOMC statements | DONE | PASS | `2,535` articles (`91` 2016–2026 FOMC w/ exact UTC release + `2,444` deduped GDELT) + `182` series |
| D8 | ALFRED US macro vintages | DONE | PASS | `11,087` first-published rows across `15` series (incl. `INDPRO` -> `world_industrial_production`) |
| D9 | BIS / OECD / Taiwan foreign macro | DONE | PASS | `30,128` rows (`policy_rate` 10/10 + `gdp_first_pub` 8/10; `0` revised `gdp_qoq` rows) |
| D10 | Yahoo / CFTC / F&G / SoSoValue / Farside | DONE | PASS | `7,755` rows (holiday/shutdown-aware CFTC + bond-close `move_index` + T+1 ETF flows) |
| D11 | SEC EDGAR actuals + Form 8-K news | DONE | PASS | `1,740,059` sanitized financial rows (`775/777` tickers) + `95,364` PIT 2016–2026 Form 8-K articles |
| D12 | S&P 500 historical membership & calendars | DONE | PASS | `13,025` series + `782` intervals (PIT GICS 2018 & 2023 reshuffles enforced) |
| D13 | Paid contact data | SKIPPED | N/A | Deferred per Dom's free-data selection |

## Wave 1 — Model Lane (15/15 PASS — all 21 models + baselines)
| Task | Models | Status | Verifier |
| --- | --- | --- | --- |
| M1 | P1 S&P tracker (TimeXer) | DONE | PASS |
| M2 | P2 International tracker (GAT + GRU) | DONE | PASS |
| M3 | P3 Crypto tracker (Mamba-style) | DONE | PASS |
| M4 | P4 Commodity tracker (MoE TCN) | DONE | PASS |
| M5 | P5 Fat cap tracker (MASTER-style) | DONE | PASS |
| M6 | N1 News filter + N2 Market decider | DONE | PASS |
| M7 | N3–N6 Shared LLM + 4 LoRA adapters | DONE | PASS |
| M8 | X1 Crypto risk (TabPFN) + X4 GDP (MIDAS) | DONE | PASS |
| M9 | X2 Consumer well-being (SSM) + X3 Global health (MAE) | DONE | PASS |
| M10 | F1 Asset decision (LightGBM ranker) | DONE | PASS |
| M11 | F2 Investment amount (SAC / PPO) | DONE | PASS |
| M12 | O1 Chart history (Kronos-small) + O2 Order book survival | DONE | PASS |
| M13 | O3 Trajectory generator (Diffusion + GARCH) | DONE | PASS |
| M14 | O4 Combined verdict (Multi-head MLP) | DONE | PASS |
| M15 | CatBoost baselines + shared scoring tools | DONE | PASS |

## Wave 1 — System Lane (4/4 PASS)
| Task | Component | Status | Verifier |
| --- | --- | --- | --- |
| S1 | Trade simulator (`src/backtest/`) | DONE | PASS |
| S2 | Run orchestrator (`src/live/run.py`) | DONE | PASS |
| S3 | Alpaca paper orders (`src/live/orders.py`, `$1,000` fractional + bracket hybrid) | DONE | PASS |
| S4 | 24/7 crypto + RTH fractional equity exit watcher (`src/live/watcher.py`) | DONE | PASS |

## Wave 2 — Check and Join (C1–C10: ALL PASS)
| Task | Check | Status | Verdict |
| --- | --- | --- | --- |
| C1 | Data audit: prices (D1, D3, D5, D12) | DONE | **PASS** (`798` D1 `1d` + `36` `30m`, `11.03M` D3, `0` D5 OHLC/neg errors, PIT D12 GICS) |
| C2 | Data audit: news (`articles.parquet`: D6, D7, D11 8-K) | DONE | **PASS** (`429,573` unified 2016–2026 articles; `91/91` exact UTC FOMC; `0` GDELT dups) |
| C3 | Data audit: macro & earnings (D8, D9, D10, D11) | DONE | **PASS** (`15` ALFRED series, `0` revised `gdp_qoq`, holiday/shutdown CFTC, `775` D11 tickers) |
| C4 | Data audit: order books (D2, D4) | DONE | **PASS** (`50×60d` D2 stock L1/trades + `35d` streamed OKX 10-lvl L2 in `0.101 GB`) |
| C5 | Audit `known_time` across all 12 sources | DONE | **AUDIT: PASS** (All 4 PIT findings `F1`–`F4` fixed & verified `0` leaks) |
| C6 | Build & hand-check price, barrier, fill, relevance labels | DONE | **PASS** (`7,345,250` labels across `8,808` IDs & `30` label series; `24/24` hand-checks) |
| C7 | Label 5,000 articles + 500 blind 2nd-agent check (+ 3k 8-K) | DONE | **PASS** (`94.8%` within-1-tier, `r=0.611`; `7,992` 2016–2026 `article_relevance` in `labels.parquet`) |
| C8 | Feature join & shuffled-label leak check | DONE | **PASS** (null Rank IC near `0.00`, `atol=0.0` future-perturbation invariance) |
| C9 | Full test suite & ruff pass | DONE | **PASS** (100% CPU tests pass, `ruff` 0 errors, `contracts-v1` untouched) |
| C10 | End-to-end fake-data pipeline (news -> paper order) | DONE | **PASS** (0 manual steps; isolated `$1,000` `PA3BRJ...` paper account configured) |
