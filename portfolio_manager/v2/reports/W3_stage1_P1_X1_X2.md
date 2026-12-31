# Wave 3 Stage 1 Report — Models `P1`, `X1`, `X2`

## Execution & Guardrail Summary
- **Data Gate:** `SIGNED` (`signed_by=Dom`, `signed_date=2026-12-28`, `mode=free_data`)
- **Latest Run GPU Pinning:** `CUDA_VISIBLE_DEVICES="0"` -> `NVIDIA GeForce RTX 5070` (`12226.56 MB`)
- **Models Updated in Latest Run:** `X1`
- **Sealed Test Period Lock:** `SEALED_START = 2026-06-28T00:00:00Z` — zero rows read, trained on, or scored at or after `2026-06-28T00:00:00Z`
- **Canonical Pre-Sealed Decision Grid:** `13,631` distinct `run_time`s (`2016-02-02T18:00:01+00:00` .. `2026-06-20T00:00:01+00:00`)
- **Extractor Bitwise Equivalence Check:** `PASS` (24 stratified timestamps/model verified within `1e-6` against reference `dataset.py` builders)

---

## 1. Model `P1` — S&P 500 Tracker (`TimeXer`, `purge_gap_trading_days = 10`)
- **OOF Scores:** `C:\Users\blazi\AI_projects\Vibe_models\quant_pipeline\portfolio_manager\v2\data\scores\oof\P1_oof.parquet` (`10,195` canonical OOF rows across `8` folds; `1,870` SPY `scaled_5d_return` validation rows)
- **Live Pre-Sealed Checkpoint:** `C:\Users\blazi\AI_projects\Vibe_models\quant_pipeline\portfolio_manager\v2\models\wave3\P1` (`trained_through = 2026-06-11T20:00:00+00:00`, `2,600` rows, reload diff `0.00e+00`)
- **Overall Validation Metrics (`2019..2026`):** `spearman_ic = -0.0365`, `rmse = 1.0735`, `direction_accuracy = 0.4610`, `leak_alarm = 0`

### `P1` Fold Boundaries & Training Fit
| Fold | Train End (`trained_through`) | Val Start | Val End | Train Rows | OOF Scored | Min XNYS Gap | Train R2 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| `wf_2019` | `2018-12-13T18:30:01+00:00` | `2019-01-01T00:00:01+00:00` | `2019-12-31T22:00:01+00:00` | 717 | 1,370 | 10 | `-0.0295` |
| `wf_2020` | `2019-12-13T18:30:01+00:00` | `2020-01-01T00:00:01+00:00` | `2020-12-31T22:00:01+00:00` | 969 | 1,376 | 10 | `-0.0282` |
| `wf_2021` | `2020-12-15T18:30:01+00:00` | `2021-01-01T00:00:01+00:00` | `2021-12-31T22:00:01+00:00` | 1,222 | 1,372 | 10 | `0.0027` |
| `wf_2022` | `2021-12-15T18:30:01+00:00` | `2022-01-01T00:00:01+00:00` | `2022-12-31T00:00:01+00:00` | 1,474 | 1,368 | 10 | `-0.0290` |
| `wf_2023` | `2022-12-15T18:30:01+00:00` | `2023-01-01T00:00:01+00:00` | `2023-12-31T00:00:01+00:00` | 1,726 | 1,366 | 10 | `-0.0175` |
| `wf_2024` | `2023-12-14T18:30:01+00:00` | `2024-01-01T00:00:01+00:00` | `2024-12-31T22:00:01+00:00` | 1,976 | 1,371 | 10 | `-0.0183` |
| `wf_2025` | `2024-12-13T18:30:01+00:00` | `2025-01-01T00:00:01+00:00` | `2025-12-31T22:00:01+00:00` | 2,227 | 1,368 | 10 | `-0.0246` |
| `wf_2026` | `2025-12-15T18:30:01+00:00` | `2026-01-01T00:00:01+00:00` | `2026-06-11T17:30:01+00:00` | 2,477 | 604 | 10 | `-0.0216` |

### `P1` Per-Year Validation Metrics (`SPY` `scaled_5d_return`)
| Year | Samples | Spearman IC | RMSE | MAE | Direction Acc | Leak Alarm (`>0.60`) |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 2019 | 252 | `-0.0085` | `1.0231` | `0.7881` | `0.3333` | `0` |
| 2020 | 253 | `0.0476` | `1.3002` | `0.9361` | `0.5534` | `0` |
| 2021 | 252 | `0.0517` | `0.9807` | `0.7843` | `0.4802` | `0` |
| 2022 | 251 | `-0.0113` | `1.0491` | `0.8273` | `0.4701` | `0` |
| 2023 | 250 | `0.0515` | `1.0437` | `0.8367` | `0.4280` | `0` |
| 2024 | 252 | `0.0709` | `1.0778` | `0.8485` | `0.4722` | `0` |
| 2025 | 250 | `0.0507` | `1.0212` | `0.8030` | `0.4880` | `0` |
| 2026 | 110 | `-0.1722` | `1.0405` | `0.8518` | `0.4636` | `0` |

---

## 2. Model `X1` — Crypto Risk Score (`TabPFN v2`, `purge_gap_trading_days = 20`)
- **Backend & License Status:** `backend=tabpfn`, `tabpfn=10.5.0`, `model_version=v2`
  - **Package License:** Apache-2.0 (Copyright Prior Labs GmbH)
  - **Weights License:** Prior Labs License (Apache-2.0 + attribution requirement) for TabPFN-v2 weights; non-commercial v2.5/v2.6/v3/v3.5 weights explicitly blocked by runtime guard. Confirm attribution/commercial compliance with Dom before live real-money trading.
  - **GPU Execution & VRAM Envelope:** `Hybrid recency-preserving causal context (max 2048 rows: 100% of most recent 75% + 25% uniformly strided earlier history, n_estimators=16) with 128-row query chunking on 12227 MB GPU.`
- **OOF Scores:** `C:\Users\blazi\AI_projects\Vibe_models\quant_pipeline\portfolio_manager\v2\data\scores\oof\X1_oof.parquet` (`10,141` canonical OOF rows across `8` folds; `2,705` `BTC/USD` `scaled_20d_return` validation rows)
- **Live Pre-Sealed Checkpoint:** `C:\Users\blazi\AI_projects\Vibe_models\quant_pipeline\portfolio_manager\v2\models\wave3\X1` (`trained_through = 2026-05-28T20:00:00+00:00`, `2,048` rows, reload diff `0.00e+00`)
- **Overall Validation Metrics (`scaled_20d_return`, `2019..2026`):** `spearman_ic = -0.1106`, `rmse = 1.8921`, `direction_accuracy (20d) = 0.4799`
- **7-Day Crypto Move Leak Check (`scaled_7d_return`):** `direction_accuracy (7d) = 0.4780`, `leak_alarm = False`

### `X1` Fold Boundaries & 20-Session XNYS Purge Verification
| Fold | Train End (`trained_through`) | Val Start | Val End | Train Rows | OOF Scored | Min XNYS Gap (`>=20`) | Train MSE |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| `wf_2019` | `2018-11-28T18:30:01+00:00` | `2019-01-01T00:00:01+00:00` | `2019-12-31T22:00:01+00:00` | 420 | 1,370 | 20 | `2.2008` |
| `wf_2020` | `2019-11-29T00:00:01+00:00` | `2020-01-01T00:00:01+00:00` | `2020-12-31T22:00:01+00:00` | 786 | 1,376 | 21 | `3.8610` |
| `wf_2021` | `2020-12-01T18:30:01+00:00` | `2021-01-01T00:00:01+00:00` | `2021-12-31T22:00:01+00:00` | 1,154 | 1,372 | 20 | `4.8197` |
| `wf_2022` | `2021-12-01T18:30:01+00:00` | `2022-01-01T00:00:01+00:00` | `2022-12-31T00:00:01+00:00` | 1,519 | 1,368 | 20 | `2.2767` |
| `wf_2023` | `2022-12-01T18:30:01+00:00` | `2023-01-01T00:00:01+00:00` | `2023-12-31T00:00:01+00:00` | 1,884 | 1,366 | 20 | `1.2675` |
| `wf_2024` | `2023-11-30T18:30:01+00:00` | `2024-01-01T00:00:01+00:00` | `2024-12-31T22:00:01+00:00` | 2,048 | 1,371 | 20 | `1.2091` |
| `wf_2025` | `2024-11-29T00:00:01+00:00` | `2025-01-01T00:00:01+00:00` | `2025-12-31T22:00:01+00:00` | 2,048 | 1,368 | 21 | `0.1712` |
| `wf_2026` | `2025-12-01T18:30:01+00:00` | `2026-01-01T00:00:01+00:00` | `2026-05-28T17:30:01+00:00` | 2,048 | 550 | 20 | `2.4598` |

### `X1` Per-Year Validation Metrics (`BTC/USD` `scaled_20d_return` + `7d` Leak Check)
| Year | Samples (20d) | Spearman IC (20d) | RMSE (20d) | Dir Acc (20d) | Dir Acc (7d) | 7d Leak Alarm (`>0.60`) |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 2019 | 365 | `-0.1717` | `2.0482` | `0.3644` | `0.4767` | `False` |
| 2020 | 366 | `0.4076` | `2.4636` | `0.2951` | `0.3661` | `False` |
| 2021 | 365 | `-0.1647` | `1.9883` | `0.4877` | `0.5260` | `False` |
| 2022 | 365 | `0.0409` | `1.8240` | `0.4137` | `0.4301` | `False` |
| 2023 | 365 | `0.4104` | `2.0892` | `0.5151` | `0.4548` | `False` |
| 2024 | 366 | `0.2219` | `1.5863` | `0.6475` | `0.5246` | `False` |
| 2025 | 365 | `0.1783` | `1.0033` | `0.6027` | `0.5452` | `False` |
| 2026 | 148 | `0.5461` | `1.6284` | `0.5608` | `0.5338` | `False` |

---

## 3. Model `X2` — Consumer Well-Being (`Variational SSM`, `purge_gap_trading_days = 10`)
- **Direction Anchor (`consumer_sentiment_umich`):** All `8` folds achieved strictly positive training correlation (`min=0.0228`, `max=0.8200`); overall OOF validation correlation with first-published `consumer_sentiment_umich`: `pearson_r = 0.4942`, `spearman_ic = 0.2436`
- **OOF Scores:** `C:\Users\blazi\AI_projects\Vibe_models\quant_pipeline\portfolio_manager\v2\data\scores\oof\X2_oof.parquet` (`10,195` canonical OOF rows across `8` folds)
- **Live Pre-Sealed Checkpoint:** `C:\Users\blazi\AI_projects\Vibe_models\quant_pipeline\portfolio_manager\v2\models\wave3\X2` (`trained_through = 2026-06-11T20:00:00+00:00`, `1,802` daily macro windows, `train_umich_pearson = 0.5159`, reload diff `0.00e+00`)
- **5-Day SPY Move Leak Check:** `direction_accuracy (5d) = 0.4733`, `leak_alarm = 0`

### `X2` Per-Fold Direction-Anchor & ELBO Diagnostics
| Fold | Train End (`trained_through`) | Train Days | OOF Scored | Min XNYS Gap | Recon MSE Red. | AR(1) `a` | Sign | Train UMich `r` | Val UMich `r` | Val UMich Spearman |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wf_2019` | `2018-12-13T18:30:01+00:00` | 433 | 1,370 | 10 | `0.8586` | `0.9517` | `+1` | `0.7449` | `0.0259` | `0.1949` |
| `wf_2020` | `2019-12-13T18:30:01+00:00` | 616 | 1,376 | 10 | `0.8020` | `0.9662` | `+1` | `0.3703` | `0.9304` | `0.7031` |
| `wf_2021` | `2020-12-15T18:30:01+00:00` | 800 | 1,372 | 10 | `0.7861` | `0.9721` | `+1` | `0.7988` | `-0.1356` | `0.0219` |
| `wf_2022` | `2021-12-15T18:30:01+00:00` | 982 | 1,368 | 10 | `0.8045` | `0.9734` | `+1` | `0.8200` | `-0.1751` | `-0.4321` |
| `wf_2023` | `2022-12-15T18:30:01+00:00` | 1,165 | 1,366 | 10 | `0.8063` | `0.9750` | `+1` | `0.6477` | `0.1920` | `-0.1831` |
| `wf_2024` | `2023-12-14T18:30:01+00:00` | 1,347 | 1,371 | 10 | `0.7446` | `0.9764` | `-1` | `0.0228` | `0.7023` | `0.6092` |
| `wf_2025` | `2024-12-13T18:30:01+00:00` | 1,529 | 1,368 | 10 | `0.7183` | `0.9776` | `-1` | `0.1045` | `-0.5108` | `-0.3980` |
| `wf_2026` | `2025-12-15T18:30:01+00:00` | 1,713 | 604 | 10 | `0.7682` | `0.9777` | `-1` | `0.4553` | `-0.1137` | `0.0406` |

---

## Contract & Validator Notes
- Every OOF Parquet (`P1_oof.parquet`, `X1_oof.parquet`, `X2_oof.parquet`) passed `validate_oof_scores(..., enforce_oof_gap=True, allow_live=False, require_unique_keys=True)`, `save_scores(...)`, `load_scores(..., enforce_oof_gap=True, allow_live=False)`, and explicit `< 2026-06-28T00:00:00Z` + `<= usable_end` `SealedPeriodError` assertions.
- Note on frozen `contracts/folds.py::ExpandingWalkForwardSplitter.check_sealed_access`: when called on an already pre-sealed-filtered DataFrame without full-horizon sentinel dates, `resolve_sealed_start(ser.max())` computes `min(sealed_start, ser.max() - 183d)`, which tautologically flags the trailing 183 days of any pre-filtered slice. Neither `contracts/` (frozen `contracts-v1`) nor `src/baselines/scoring.py` (outside task ownership) was modified; sealed-period exclusion is enforced both at DuckDB query time (`< 2026-06-28T00:00:00Z`) and by explicit timestamp assertions.
