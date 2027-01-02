# Portfolio Manager v2 — Build Status

Last updated: 2027-01-01T18:55:00Z
Concurrency cap: max 6 subagents at a time (at most 1 GPU job per physical graphics card)
Data storage: `portfolio_manager/v2/data` -> NTFS junction to `D:\quant_pipeline\portfolio_manager\v2\data` (~1.75 TiB free)
Python env: conda `ai` (Python 3.14)
Git freeze tag: `contracts-v1` (`112f20d`, `git diff contracts-v1 -- portfolio_manager/v2/contracts` = empty)
Data gate: **13 / 13 DATASETS PASS — SIGNED BY DOM** (`reports/data_gate.json`: `signed_by: "Dom"`, `signed_date: "2026-12-28"`, `approved_mode: "free_data"`)
Sealed holdout (`2026-06-28 .. 2026-12-28`): **OPENED ONCE (`T5`, frozen commit `18a54ce`, zero retuning)** — see `reports/W4_T5_sealed.md`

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

## Wave 3 — Train in Order (`21 / 21` Models Trained, Remediated in `EXP-034`, OOF-Scored & Independently Leak-Audited `PASS`)
- **VRAM Gates:** `W3_vram_cuda0.md` (`RTX 5070` 12 GB) = **PASS**; `W3_vram_cuda1.md` (`RTX 5060` 8 GB) = **PASS** (max 1 GPU job per card enforced across every stage).
- **Stage 0 CPU Baselines:** `W3_stage0_baselines.{md,json}` = **DONE** (`19` baseline OOF Parquets in `data/scores/baselines/`, `7` live CatBoost checkpoints in `models/wave3_baselines/`).
- **`EXP-034` Remediation Summary (`D-108`):** **`13 / 21` `KEEP`** (`N1, N2, N3, N4, N5, P1, P3, P5, X2, X3, F1, O3, O4` — net `+5` `KEEP` vs `EXP-033`'s `8/21`, with `6` fallback models flipped: `P1, P3, P5, N4, N5, O3`) + **`8 / 21` `FALLBACK_TO_BASELINE`** cleanly routed to live baselines via `load_kept_or_baseline_models` (including `O1` `_LiveO1ClassPriorBaselineAdapter` and `O2` `TopOfBookTouchBaseline`).

| Stage | Model | Architecture | Comparator Baseline | OOF Rows | Years Won | Decision | Independent Leak Audit |
| :---: | :---: | --- | --- | ---: | :---: | --- | --- |
| 1 | `N1` | `ModernBERT-base` News Filter | `n1_keyword_filter` | `146,499` | **`7/8`** | **`KEEP`** | **PASS** (`W3_audit_stage1_n1`) |
| 1 | `P1` | `TimeXer` S&P 500 Tracker | `p1_catboost_tracker` | `10,195` | **`7/8`** | **`KEEP`** | **PASS** (`W3_audit_stage1_p1_x1_x2`) |
| 1 | `X1` | `TabPFN v2` Crypto Risk (`20d` purge) | `x1_catboost_tabular` | `10,141` | `3/7` | `FALLBACK_TO_BASELINE` | **PASS** (`W3_audit_stage1_p1_x1_x2`) |
| 1 | `X2` | Consumer Well-Being SSM | UMich sentiment anchor (`r=+0.494`) | `10,195` | **`8/8`** | **`KEEP`** | **PASS** (`W3_audit_stage1_p1_x1_x2`) |
| 2 | `N2` | Hierarchical `ModernBERT` Decider | `n2_always_both` | `9,178` | **`8/8`** | **`KEEP`** | **PASS** (`W3_audit_stage2_news`) |
| 2 | `N3` | `Qwen/Qwen3-8B` 4-bit LoRA Eq Risk | `n3_n6_lexicon_sentiment` | `1,870` | **`7/8`** | **`KEEP`** | **PASS** (`W3_audit_stage2_news`, redaction `PASS`) |
| 2 | `N4` | `Qwen/Qwen3-8B` 4-bit LoRA Cr Risk | `n3_n6_lexicon_sentiment` | `2,719` | **`7/8`** | **`KEEP`** | **PASS** (`W3_audit_stage2_news`) |
| 2 | `N5` | `Qwen/Qwen3-8B` 4-bit LoRA Eq Ret | `n3_n6_lexicon_sentiment` | `20,570` | **`8/8`** | **`KEEP`** | **PASS** (`W3_audit_stage2_news`) |
| 2 | `N6` | `Qwen/Qwen3-8B` 4-bit LoRA Cr Ret | `n3_n6_lexicon_sentiment` | `35,347` | `4/8` | `FALLBACK_TO_BASELINE` | **PASS** (`W3_audit_stage2_news`) |
| 2–3 | `P2` | International Tracker (`GAT + GRU`) | `p2_catboost_tracker` | `16,830` | `7/8` (`alarm`) | `FALLBACK_TO_BASELINE` | **PASS** (`W3_audit_stage2_3_trackers_macro`) |
| 2–3 | `P3` | Crypto Tracker (`Mamba`-style SSM) | `p3_catboost_tracker` | `2,354` | **`7/7`** | **`KEEP`** | **PASS** (`W3_audit_stage2_3_trackers_macro`) |
| 2–3 | `P4` | Commodity Tracker (`6`-Expert MoE TCN) | `p4_catboost_tracker` | `34,055` | `3/7` | `FALLBACK_TO_BASELINE` | **PASS** (`W3_audit_stage2_3_trackers_macro`) |
| 2–3 | `P5` | Fat-Cap Tracker (`MASTER`-style) | `p5_catboost_tracker` | `18,700` | **`8/8`** | **`KEEP`** | **PASS** (`W3_audit_stage2_3_trackers_macro`) |
| 2–3 | `X3` | Global Health MAE (`INDPRO` anchor) | `94.5%` masked-MSE drop | `7,480` | **`8/8`** | **`KEEP`** | **PASS** (`W3_audit_stage2_3_trackers_macro`) |
| 2–3 | `X4` | Multi-Frequency Almon `MIDAS` GDP | `x4_trailing_4q_gdp_mean` | `17,600` | `2/7` | `FALLBACK_TO_BASELINE` | **PASS** (`W3_audit_stage2_3_trackers_macro`) |
| 4 | `F1` | `LightGBM` Cross-Sectional Ranker | `f1_momentum_ranker` | `3,847,504` | **`5/6`** | **`KEEP`** | **PASS** (`W3_audit_stage4_f1`) |
| 4 | `F2` | `SAC` Investment Sizing RL | `f2_equal_size` | `717,474` | `1/5` | `FALLBACK_TO_BASELINE` | **PASS** (`W3_audit_stage4_f2`) |
| 5 | `O1` | `Kronos-small` (`24.7M`) Chart History | `o1_causal_barrier_class_prior` | `656,316` | `1/5` | `FALLBACK_TO_BASELINE` | **PASS** (`W3_audit_stage5_o1`) |
| 5 | `O2` | Order Book Survival (`0` pre-sealed OB) | `o2_top_of_book_touch_baseline` | `80,136` | `0/0` | `FALLBACK_TO_BASELINE` | **PASS** (`W3_audit_stage5_o2`) |
| 5 | `O3` | `CoFinDiff` 100-Path Trajectory Gen | `o3_garch11_jump_baseline` | `388,928` | **`5/5`** | **`KEEP`** | **PASS** (`W3_audit_stage5_o3`) |
| 6 | `O4` | Combined Verdict Multi-Head MLP | `o4_fixed_vol_levels` | `160,464` | **`3/3`** | **`KEEP`** | **PASS** (`W3_audit_stage6_o4_final`) |

## Wave 4 — Final Evaluation & Paper Gate (`T1`–`T5` COMPLETE)
| Task | Description | Status | Notes |
| --- | --- | --- | --- |
| T1–T4 | Pre-sealed walk-forward (`2022–2026-H1`), leak hunt, ablations, stress tests | DONE (`v2.1`) | `v2.1` (`1B+2B+3A`, `EXP-036`): `\$1,000 -> \$1,007.18` (`+0.72%`, `+23.1 pp` vs `v2.0`), MDD `31.63%` (`-25.2 pp`), Win `42.2%`, 2022 bear `-28.98%` (`+23.6 pp`), 2023 `+4.96%`, 2024 `+25.35%` (`SR 1.305`), 2025 `+6.42%`, 2026-H1 `+1.29%`; `O4` retrained balanced long+short (`3/3` `KEEP`, `+8.2 pp` ablation lift) |
| T5 | One-shot evaluation on 6-month sealed test period (`2026-06-28 .. 2026-12-28`) | DONE (`v2.0` SPENT) | `W4_T5_sealed.md` (frozen `18a54ce`, `52/52` runs): `\$1,000 -> \$824.94` (`-17.51%`, Sharpe `-1.987`, MDD `19.87%`, `21` trades: `3` TP / `14` SL). Sealed `2026-H2` is now spent and retired; `v2.1` validates strictly on a fresh forward paper window (`T6`) |
| T6 | Fresh forward Alpaca paper gate (`PA3BRJ...` `$1,000` account, `v2.1`) | ACTIVE | `src/live/t6_paper_runner.py` (isolated `PA3BRJ...` lock, Mon/Thu `16:05 ET` rebalance + 15m exit/Day-14 reconcile) |
| T7 | Final validation report (`reports/final_validation.md`) | PENDING | After `T6` fresh forward paper window completes |
