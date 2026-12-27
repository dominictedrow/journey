# Portfolio Manager v2 — Build Status

Last updated: 2026-12-27 UTC
Concurrency cap: max 6 subagents at a time
Data storage: `portfolio_manager/v2/data` -> NTFS junction to `D:\quant_pipeline\portfolio_manager\v2\data` (~1.78 TiB free)
Python env: conda `ai` (Python 3.14)

## Wave 0 — Foundations
| Task | Description | Status | Verifier | Notes |
| --- | --- | --- | --- | --- |
| W1 | Repo layout, configs, lock, reports | DONE | PASS | Verified + leak-audited |
| W2 | Data formats, validators, as-of join, wiring, folds | DONE | PASS | Frozen at `contracts-v1` |
| W3 | Deterministic synthetic data (`tests/fake_data/`) | DONE | PASS | All 5 Parquet tables verified |
| R0 | Read-only v1 reuse audit | DONE | N/A | Saved to `reports/v1-reuse-audit.md` |

## Wave 1 — Data Lane (D1–D12; D13 skipped until paid data arrives)
| Task | Source | Status | Verifier |
| --- | --- | --- | --- |
| D11 | SEC EDGAR actuals (+ AV hook) | PENDING | PENDING |
| D1 | Alpaca stock/ETF candles | PENDING | PENDING |
| D2 | Alpaca stock quotes/trades sample | PENDING | PENDING |
| D3 | Binance / Alpaca crypto candles | PENDING | PENDING |
| D4 | CryptoHFTData / OKX order book depth | PENDING | PENDING |
| D5 | Dukascopy 6 commodities | PENDING | PENDING |
| D6 | Alpaca stock & crypto news | PENDING | PENDING |
| D7 | GDELT & Fed FOMC statements | PENDING | PENDING |
| D8 | ALFRED US macro vintages | PENDING | PENDING |
| D9 | BIS / OECD / Taiwan foreign macro | PENDING | PENDING |
| D10 | Yahoo / CFTC / AAII / F&G / SoSoValue / Farside | PENDING | PENDING |
| D12 | S&P 500 historical membership & calendars | PENDING | PENDING |
| D13 | Paid contact data | SKIPPED | N/A |

## Wave 1 — Model Lane (M1–M15)
| Task | Models | Status | Verifier |
| --- | --- | --- | --- |
| M1 | P1 S&P tracker (TimeXer) | PENDING | PENDING |
| M2 | P2 International tracker (GAT + GRU) | PENDING | PENDING |
| M3 | P3 Crypto tracker (Mamba-style) | PENDING | PENDING |
| M4 | P4 Commodity tracker (MoE TCN) | PENDING | PENDING |
| M5 | P5 Fat cap tracker (MASTER-style) | PENDING | PENDING |
| M6 | N1 News filter + N2 Market decider | PENDING | PENDING |
| M7 | N3–N6 Shared LLM + 4 LoRA adapters | PENDING | PENDING |
| M8 | X1 Crypto risk (TabPFN) + X4 GDP (MIDAS) | PENDING | PENDING |
| M9 | X2 Consumer well-being (SSM) + X3 Global health (MAE) | PENDING | PENDING |
| M10 | F1 Asset decision (LightGBM ranker) | PENDING | PENDING |
| M11 | F2 Investment amount (SAC / PPO) | PENDING | PENDING |
| M12 | O1 Chart history (Kronos-small) + O2 Order book survival | PENDING | PENDING |
| M13 | O3 Trajectory generator (Diffusion + GARCH) | PENDING | PENDING |
| M14 | O4 Combined verdict (Multi-head MLP) | PENDING | PENDING |
| M15 | CatBoost baselines + shared scoring tools | PENDING | PENDING |

## Wave 1 — System Lane (S1–S4)
| Task | Component | Status | Verifier |
| --- | --- | --- | --- |
| S1 | Trade simulator (`src/backtest/`) | PENDING | PENDING |
| S2 | Run orchestrator (`src/live/run.py`) | PENDING | PENDING |
| S3 | Alpaca paper orders (`src/live/orders.py`) | PENDING | PENDING |
| S4 | 24/7 crypto exit watcher (`src/live/watcher.py`) | PENDING | PENDING |

## Wave 2 — Check and Join (C1–C10)
| Task | Check | Status |
| --- | --- | --- |
| C1 | Data audit: prices (D1, D3, D5, D12) | PENDING |
| C2 | Data audit: news (D6, D7) | PENDING |
| C3 | Data audit: macro & sentiment (D8, D9, D10, D11) | PENDING |
| C4 | Data audit: order books (D2, D4) | PENDING |
| C5 | Audit known_time across all sources | PENDING |
| C6 | Build & hand-check price, barrier, fill labels | PENDING |
| C7 | Label 5,000 articles relevance + 500 inter-rater check | PENDING |
| C8 | Feature join & leak hunt (shuffled labels) | PENDING |
| C9 | Full integration & test suite pass | PENDING |
| C10 | End-to-end fake-data pipeline run (news -> paper order) | PENDING |
