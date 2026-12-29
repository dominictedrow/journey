# Wave 3 — Stage 0 CPU CatBoost & Benchmark Baselines Report

- **Executed UTC:** `2026-12-29T03:47:36.133949+00:00`
- **Total Wall Time:** `310.03s`
- **Compute Device:** `CPU only` (`CUDA_VISIBLE_DEVICES=""`)
- **Data Gate Signed By:** `Dom` on `2026-12-28` (`free_data`)
- **Sealed Holdout Lock:** `SEALED_START = 2026-06-28T00:00:00Z` (`0` rows read, trained, or scored `>= 2026-06-28T00:00:00Z`)

## 1. Overall OOF Baseline Scorecard (`2019 .. 2026-06` Pre-Sealed Validation)

| Model | Baseline Comparator | OOF Rows | Eval Rows | Spearman IC | Mean Run IC | RMSE | MAE | Dir Acc | Brier | Mean NDCG@10 | Leak Alarm | Parquet |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | --- |
| `P1` | CatBoostRegressor (CPU) | 1,870 | 1,870 | 0.0567 | — | 1.1691 | 0.9080 | 0.5043 | — | 1.0000 | no | `data/scores/baselines/P1_baseline_oof.parquet` |
| `P2` | CatBoostRegressor (CPU) | 16,830 | 16,830 | 0.0342 | 0.0074 | 1.2187 | 0.9229 | 0.5037 | — | 0.8168 | no | `data/scores/baselines/P2_baseline_oof.parquet` |
| `P3` | CatBoostRegressor (CPU) | 2,354 | 2,354 | 0.0274 | — | 1.3076 | 0.9473 | 0.4936 | — | 1.0000 | no | `data/scores/baselines/P3_baseline_oof.parquet` |
| `P4` | CatBoostRegressor (CPU) | 39,347 | 11,238 | 0.0150 | 0.0209 | 22.7283 | 1.0794 | 0.5271 | — | 0.9075 | no | `data/scores/baselines/P4_baseline_oof.parquet` |
| `P5` | CatBoostRegressor (CPU) | 18,700 | 18,700 | -0.0332 | 0.0013 | 1.0883 | 0.7981 | 0.4965 | — | 0.8026 | no | `data/scores/baselines/P5_baseline_oof.parquet` |
| `X1` | CatBoostRegressor (CPU, 20d XNYS purge gap) | 2,340 | 2,340 | 0.1869 | — | 1.6789 | 1.2350 | 0.5487 | — | 1.0000 | no | `data/scores/baselines/X1_baseline_oof.parquet` |
| `X4` | Ridge AR + Economy-Mean Panel Baseline (CPU, 10d XNYS purge gap) | 18,700 | 14,080 | 0.2934 | 0.4237 | 3.7888 | 1.4696 | 0.7212 | — | 0.9242 | no | `data/scores/baselines/X4_baseline_oof.parquet` |
| `N1` | KeywordFilterBaseline (rule-based comparator) | 4,945 | 4,945 | 0.1154 | 0.3195 | 0.3336 | 0.2903 | 1.0000 | — | 0.9946 | no | `data/scores/baselines/N1_baseline_oof.parquet` |
| `N2` | AlwaysBothDeciderBaseline (prob=1.0 for equities & crypto) | 9,178 | 4,589 | — | — | 0.6550 | 0.4291 | — | 0.4291 | 1.0000 | no | `data/scores/baselines/N2_baseline_oof.parquet` |
| `N3` | LexiconSentimentBaseline (N1-weighted rule-based comparator) | 1,870 | 1,848 | -0.0038 | — | 1.1644 | 0.9234 | 0.4332 | — | 1.0000 | no | `data/scores/baselines/N3_baseline_oof.parquet` |
| `N4` | LexiconSentimentBaseline (N1-weighted rule-based comparator) | 2,719 | 625 | -0.0715 | — | 0.2886 | 0.1674 | 0.4713 | — | 1.0000 | no | `data/scores/baselines/N4_baseline_oof.parquet` |
| `N5` | LexiconSentimentBaseline (N1-weighted rule-based comparator) | 20,570 | 20,320 | 0.0299 | — | 0.0309 | 0.0217 | 0.5154 | — | 0.7630 | no | `data/scores/baselines/N5_baseline_oof.parquet` |
| `N6` | LexiconSentimentBaseline (N1-weighted rule-based comparator) | 35,347 | 7,648 | 0.0210 | 0.1600 | 0.1851 | 0.0989 | 0.5120 | — | 0.6954 | no | `data/scores/baselines/N6_baseline_oof.parquet` |
| `F1` | MomentumRankerBaseline (20-day PIT return across PIT S&P 500 + core crypto) | 956,093 | 948,713 | -0.0118 | 0.0395 | 1.1960 | 0.8535 | 0.5032 | — | 0.7450 | no | `data/scores/baselines/F1_baseline_oof.parquet` |

## 2. Per-Year Validation Metrics (`When to keep a model` Reference Tables)

### `P1` — CatBoostRegressor (CPU)
- **Primary Output / Label:** `sp500_score` vs `scaled_5d_return` (purge gap = `10` XNYS sessions, usable_end = `2026-06-11T20:00:00+00:00`)
- **Final Pre-Sealed Checkpoint:** `models/wave3_baselines/P1`

| Year | Samples | Spearman IC | Mean Run IC | RMSE | MAE | Dir Acc | Brier | Mean NDCG@10 | Leak Alarm |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 2019 | 252 | 0.0471 | — | 1.1935 | 0.9671 | 0.3770 | — | 1.0000 | no |
| 2020 | 253 | -0.0249 | — | 1.4142 | 0.9755 | 0.6008 | — | 1.0000 | YES |
| 2021 | 252 | 0.1893 | — | 1.0993 | 0.8991 | 0.4603 | — | 1.0000 | no |
| 2022 | 251 | 0.0453 | — | 1.1626 | 0.9185 | 0.5418 | — | 1.0000 | no |
| 2023 | 250 | 0.1181 | — | 1.1387 | 0.9410 | 0.4440 | — | 1.0000 | no |
| 2024 | 252 | 0.0561 | — | 1.0887 | 0.8671 | 0.5119 | — | 1.0000 | no |
| 2025 | 250 | -0.0077 | — | 1.1057 | 0.8232 | 0.5640 | — | 1.0000 | no |
| 2026 | 110 | 0.0746 | — | 1.0381 | 0.8252 | 0.5727 | — | 1.0000 | no |

### `P2` — CatBoostRegressor (CPU)
- **Primary Output / Label:** `intl_etf_score` vs `scaled_5d_return` (purge gap = `10` XNYS sessions, usable_end = `2026-06-11T20:00:00+00:00`)
- **Final Pre-Sealed Checkpoint:** `models/wave3_baselines/P2`

| Year | Samples | Spearman IC | Mean Run IC | RMSE | MAE | Dir Acc | Brier | Mean NDCG@10 | Leak Alarm |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 2019 | 2,268 | -0.0526 | 0.0238 | 1.2238 | 0.9444 | 0.4601 | — | 0.8247 | no |
| 2020 | 2,277 | -0.1236 | 0.0019 | 1.4830 | 1.0114 | 0.5534 | — | 0.8281 | no |
| 2021 | 2,268 | 0.1869 | 0.0625 | 1.0073 | 0.7515 | 0.5653 | — | 0.8294 | no |
| 2022 | 2,259 | -0.0436 | -0.0238 | 1.4103 | 1.1231 | 0.5053 | — | 0.8196 | no |
| 2023 | 2,250 | 0.0084 | 0.0013 | 1.1023 | 0.8931 | 0.5047 | — | 0.8033 | no |
| 2024 | 2,268 | 0.0208 | 0.0360 | 1.1130 | 0.8524 | 0.4858 | — | 0.8175 | no |
| 2025 | 2,250 | 0.0440 | -0.0048 | 1.1829 | 0.9248 | 0.4259 | — | 0.8075 | no |
| 2026 | 990 | 0.1600 | -0.0970 | 1.0567 | 0.8317 | 0.5602 | — | 0.7879 | no |

### `P3` — CatBoostRegressor (CPU)
- **Primary Output / Label:** `crypto_market_score` vs `scaled_7d_return` (purge gap = `10` XNYS sessions, usable_end = `2026-06-11T20:00:00+00:00`)
- **Final Pre-Sealed Checkpoint:** `models/wave3_baselines/P3`

| Year | Samples | Spearman IC | Mean Run IC | RMSE | MAE | Dir Acc | Brier | Mean NDCG@10 | Leak Alarm |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 2020 | 366 | -0.0413 | — | 1.4298 | 0.9800 | 0.5055 | — | 1.0000 | no |
| 2021 | 365 | -0.0473 | — | 1.1392 | 0.8872 | 0.4356 | — | 1.0000 | no |
| 2022 | 365 | 0.1082 | — | 1.2588 | 0.9479 | 0.5507 | — | 1.0000 | no |
| 2023 | 365 | 0.1828 | — | 1.5477 | 1.0844 | 0.5479 | — | 1.0000 | no |
| 2024 | 366 | -0.1965 | — | 1.2052 | 0.8864 | 0.4344 | — | 1.0000 | no |
| 2025 | 365 | -0.0170 | — | 1.1141 | 0.8542 | 0.5041 | — | 1.0000 | no |
| 2026 | 162 | -0.0549 | — | 1.5022 | 1.0453 | 0.4568 | — | 1.0000 | no |

### `P4` — CatBoostRegressor (CPU)
- **Primary Output / Label:** `commodity_score` vs `scaled_5d_return` (purge gap = `10` XNYS sessions, usable_end = `2026-06-11T20:00:00+00:00`)
- **Final Pre-Sealed Checkpoint:** `models/wave3_baselines/P4`

| Year | Samples | Spearman IC | Mean Run IC | RMSE | MAE | Dir Acc | Brier | Mean NDCG@10 | Leak Alarm |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 2019 | 1,512 | 0.0455 | 0.0310 | 1.0621 | 0.7813 | 0.5193 | — | 0.9068 | no |
| 2020 | 1,518 | -0.0209 | 0.0095 | 61.7549 | 2.5183 | 0.5613 | — | 0.9131 | no |
| 2021 | 1,512 | -0.0318 | -0.0603 | 1.1019 | 0.8012 | 0.5427 | — | 0.9059 | no |
| 2022 | 1,506 | 0.0805 | 0.0502 | 1.0681 | 0.8209 | 0.5110 | — | 0.9045 | no |
| 2023 | 1,504 | 0.0067 | 0.1020 | 1.1235 | 0.8625 | 0.4920 | — | 0.9188 | no |
| 2024 | 1,512 | 0.0260 | 0.0921 | 1.1035 | 0.8317 | 0.5348 | — | 0.9159 | no |
| 2025 | 1,512 | -0.0691 | -0.0643 | 1.2587 | 0.9250 | 0.5518 | — | 0.8971 | no |
| 2026 | 662 | 0.0017 | -0.0091 | 2.6785 | 1.0961 | 0.4727 | — | 0.8820 | no |

### `P5` — CatBoostRegressor (CPU)
- **Primary Output / Label:** `fat_cap_score` vs `scaled_5d_excess_return` (purge gap = `10` XNYS sessions, usable_end = `2026-06-11T20:00:00+00:00`)
- **Final Pre-Sealed Checkpoint:** `models/wave3_baselines/P5`

| Year | Samples | Spearman IC | Mean Run IC | RMSE | MAE | Dir Acc | Brier | Mean NDCG@10 | Leak Alarm |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 2019 | 2,520 | -0.0389 | -0.0102 | 1.0666 | 0.7925 | 0.4690 | — | 0.8118 | no |
| 2020 | 2,530 | -0.0764 | -0.0408 | 1.1939 | 0.8721 | 0.4763 | — | 0.7682 | no |
| 2021 | 2,520 | 0.0019 | -0.0520 | 1.0320 | 0.7586 | 0.5103 | — | 0.7853 | no |
| 2022 | 2,510 | -0.0517 | 0.0861 | 0.9522 | 0.6970 | 0.5231 | — | 0.8340 | no |
| 2023 | 2,500 | -0.1114 | -0.0693 | 1.0534 | 0.7968 | 0.4764 | — | 0.7915 | no |
| 2024 | 2,520 | 0.0311 | 0.0600 | 1.1798 | 0.8618 | 0.5262 | — | 0.8139 | no |
| 2025 | 2,500 | -0.0325 | 0.0140 | 1.1068 | 0.7903 | 0.4876 | — | 0.8062 | no |
| 2026 | 1,100 | -0.0148 | 0.0499 | 1.1171 | 0.8370 | 0.5118 | — | 0.8207 | no |

### `X1` — CatBoostRegressor (CPU, 20d XNYS purge gap)
- **Primary Output / Label:** `crypto_macro_risk` vs `scaled_20d_return` (purge gap = `20` XNYS sessions, usable_end = `2026-05-28T20:00:00+00:00`)
- **Final Pre-Sealed Checkpoint:** `models/wave3_baselines/X1`

| Year | Samples | Spearman IC | Mean Run IC | RMSE | MAE | Dir Acc | Brier | Mean NDCG@10 | Leak Alarm |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 2020 | 366 | 0.2954 | — | 1.7804 | 1.4672 | 0.6913 | — | 1.0000 | no |
| 2021 | 365 | 0.1900 | — | 1.3566 | 1.1477 | 0.5014 | — | 1.0000 | no |
| 2022 | 365 | 0.0349 | — | 1.4787 | 1.0855 | 0.4685 | — | 1.0000 | no |
| 2023 | 365 | 0.4259 | — | 2.4783 | 1.6596 | 0.4630 | — | 1.0000 | no |
| 2024 | 366 | 0.3926 | — | 1.4147 | 1.0581 | 0.6393 | — | 1.0000 | no |
| 2025 | 365 | 0.0465 | — | 1.1164 | 0.8778 | 0.5397 | — | 1.0000 | no |
| 2026 | 148 | -0.2155 | — | 1.9041 | 1.5160 | 0.5203 | — | 1.0000 | no |

### `X4` — Ridge AR + Economy-Mean Panel Baseline (CPU, 10d XNYS purge gap)
- **Primary Output / Label:** `gdp_projection` vs `gdp_first_pub` (purge gap = `10` XNYS sessions, usable_end = `2026-06-11T20:00:00+00:00`)
- **Final Pre-Sealed Checkpoint:** `models/wave3_baselines/X4`

| Year | Samples | Spearman IC | Mean Run IC | RMSE | MAE | Dir Acc | Brier | Mean NDCG@10 | Leak Alarm |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 2019 | 2,016 | 0.6151 | 0.6772 | 1.3490 | 0.8989 | 0.6855 | — | 0.9797 | no |
| 2020 | 2,024 | 0.2837 | 0.3199 | 9.3425 | 6.3661 | 0.5968 | — | 0.9045 | no |
| 2021 | 2,016 | 0.0244 | 0.0232 | 3.1289 | 1.5575 | 0.7426 | — | 0.8029 | no |
| 2022 | 2,008 | 0.2957 | 0.3232 | 0.6742 | 0.4157 | 0.6648 | — | 0.8962 | no |
| 2023 | 2,000 | 0.6553 | 0.7281 | 0.5334 | 0.4121 | 0.6920 | — | 0.9600 | no |
| 2024 | 2,016 | 0.3619 | 0.3865 | 0.3416 | 0.2702 | 0.7961 | — | 0.9556 | no |
| 2025 | 2,000 | 0.5327 | 0.5109 | 0.4111 | 0.3256 | 0.8807 | — | 0.9710 | no |

### `N1` — KeywordFilterBaseline (rule-based comparator)
- **Primary Output / Label:** `relevance` vs `article_relevance` (purge gap = `10` XNYS sessions, usable_end = `2026-06-11T20:00:00+00:00`)

| Year | Samples | Spearman IC | Mean Run IC | RMSE | MAE | Dir Acc | Brier | Mean NDCG@10 | Leak Alarm |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 2019 | 281 | 0.0461 | — | 0.2691 | 0.2281 | 1.0000 | — | 1.0000 | no |
| 2020 | 282 | 0.1033 | — | 0.2626 | 0.2219 | 1.0000 | — | 1.0000 | no |
| 2021 | 280 | 0.0987 | — | 0.2810 | 0.2385 | 1.0000 | — | 1.0000 | no |
| 2022 | 280 | 0.1498 | — | 0.2595 | 0.2146 | 1.0000 | — | 1.0000 | no |
| 2023 | 280 | 0.1178 | — | 0.2813 | 0.2375 | 1.0000 | — | 1.0000 | no |
| 2024 | 280 | 0.2220 | — | 0.2558 | 0.2122 | 1.0000 | — | 1.0000 | no |
| 2025 | 280 | 0.1203 | — | 0.2537 | 0.2091 | 1.0000 | — | 1.0000 | no |
| 2026 | 2,982 | 0.2261 | 0.3195 | 0.3713 | 0.3345 | 1.0000 | — | 0.9884 | no |

### `N2` — AlwaysBothDeciderBaseline (prob=1.0 for equities & crypto)
- **Primary Output / Label:** `trade_equities_prob+trade_crypto_prob` vs `n2_equities_switch+n2_crypto_switch` (purge gap = `10` XNYS sessions, usable_end = `2026-06-11T20:00:00+00:00`)

| Year | Samples | Spearman IC | Mean Run IC | RMSE | MAE | Dir Acc | Brier | Mean NDCG@10 | Leak Alarm |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 2019 | 617 | — | — | 0.6712 | 0.4506 | — | 0.4506 | 1.0000 | no |
| 2020 | 619 | — | — | 0.5880 | 0.3457 | — | 0.3457 | 1.0000 | no |
| 2021 | 617 | — | — | 0.6566 | 0.4311 | — | 0.4311 | 1.0000 | no |
| 2022 | 616 | — | — | 0.7071 | 0.5000 | — | 0.5000 | 1.0000 | no |
| 2023 | 615 | — | — | 0.6452 | 0.4163 | — | 0.4163 | 1.0000 | no |
| 2024 | 618 | — | — | 0.6348 | 0.4029 | — | 0.4029 | 1.0000 | no |
| 2025 | 615 | — | — | 0.6699 | 0.4488 | — | 0.4488 | 1.0000 | no |
| 2026 | 272 | — | — | 0.6697 | 0.4485 | — | 0.4485 | 1.0000 | no |

### `N3` — LexiconSentimentBaseline (N1-weighted rule-based comparator)
- **Primary Output / Label:** `equity_risk_on` vs `equity_risk_10d_sharpe` (purge gap = `10` XNYS sessions, usable_end = `2026-06-11T20:00:00+00:00`)

| Year | Samples | Spearman IC | Mean Run IC | RMSE | MAE | Dir Acc | Brier | Mean NDCG@10 | Leak Alarm |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 2019 | 248 | 0.0335 | — | 1.2903 | 1.0667 | 0.4211 | — | 1.0000 | no |
| 2020 | 252 | -0.0312 | — | 1.2016 | 0.9476 | 0.2174 | — | 1.0000 | no |
| 2021 | 249 | -0.0399 | — | 1.1405 | 0.8621 | 0.4000 | — | 1.0000 | no |
| 2022 | 246 | -0.0338 | — | 1.0378 | 0.8253 | 0.5417 | — | 1.0000 | no |
| 2023 | 248 | 0.0141 | — | 1.1448 | 0.9520 | 0.4167 | — | 1.0000 | no |
| 2024 | 247 | 0.0044 | — | 1.2193 | 0.9744 | 0.4000 | — | 1.0000 | no |
| 2025 | 248 | 0.0304 | — | 1.0851 | 0.8508 | 0.3125 | — | 1.0000 | no |
| 2026 | 110 | 0.1480 | — | 1.1894 | 0.8877 | 0.6111 | — | 1.0000 | no |

### `N4` — LexiconSentimentBaseline (N1-weighted rule-based comparator)
- **Primary Output / Label:** `crypto_risk_on` vs `crypto_alt_rel_14d` (purge gap = `10` XNYS sessions, usable_end = `2026-06-11T20:00:00+00:00`)

| Year | Samples | Spearman IC | Mean Run IC | RMSE | MAE | Dir Acc | Brier | Mean NDCG@10 | Leak Alarm |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 2019 | 38 | -0.1337 | — | 0.2070 | 0.1560 | 0.4375 | — | 1.0000 | no |
| 2020 | 50 | -0.1077 | — | 0.4581 | 0.3005 | 0.4444 | — | 1.0000 | no |
| 2021 | 82 | -0.0997 | — | 0.4261 | 0.2718 | 0.3750 | — | 1.0000 | no |
| 2022 | 59 | -0.2328 | — | 0.2873 | 0.1739 | 0.4375 | — | 1.0000 | no |
| 2023 | 72 | -0.1935 | — | 0.2408 | 0.1514 | 0.3125 | — | 1.0000 | no |
| 2024 | 90 | 0.0182 | — | 0.2864 | 0.1684 | 0.6875 | — | 1.0000 | no |
| 2025 | 143 | 0.0724 | — | 0.2257 | 0.1226 | 0.6250 | — | 1.0000 | no |
| 2026 | 91 | 0.0349 | — | 0.1204 | 0.0827 | 0.4651 | — | 1.0000 | no |

### `N5` — LexiconSentimentBaseline (N1-weighted rule-based comparator)
- **Primary Output / Label:** `sector_projected_return` vs `raw_5d_return` (purge gap = `10` XNYS sessions, usable_end = `2026-06-11T20:00:00+00:00`)

| Year | Samples | Spearman IC | Mean Run IC | RMSE | MAE | Dir Acc | Brier | Mean NDCG@10 | Leak Alarm |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 2019 | 2,728 | 0.0823 | — | 0.0201 | 0.0156 | 0.5550 | — | 0.7729 | no |
| 2020 | 2,772 | 0.0905 | — | 0.0506 | 0.0336 | 0.5952 | — | 0.7639 | no |
| 2021 | 2,739 | 0.0604 | — | 0.0242 | 0.0183 | 0.5110 | — | 0.7621 | no |
| 2022 | 2,706 | -0.0151 | — | 0.0376 | 0.0292 | 0.5057 | — | 0.7856 | no |
| 2023 | 2,728 | 0.0409 | — | 0.0251 | 0.0195 | 0.5209 | — | 0.7572 | no |
| 2024 | 2,717 | -0.0479 | — | 0.0224 | 0.0174 | 0.3470 | — | 0.7421 | no |
| 2025 | 2,728 | 0.0241 | — | 0.0262 | 0.0190 | 0.4830 | — | 0.7530 | no |
| 2026 | 1,202 | 0.0012 | — | 0.0265 | 0.0206 | 0.5581 | — | 0.7724 | no |

### `N6` — LexiconSentimentBaseline (N1-weighted rule-based comparator)
- **Primary Output / Label:** `coin_projected_return` vs `raw_7d_return` (purge gap = `10` XNYS sessions, usable_end = `2026-06-11T20:00:00+00:00`)

| Year | Samples | Spearman IC | Mean Run IC | RMSE | MAE | Dir Acc | Brier | Mean NDCG@10 | Leak Alarm |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 2019 | 253 | -0.0389 | — | 0.1141 | 0.0840 | 0.5377 | — | 0.8043 | no |
| 2020 | 454 | -0.0828 | — | 0.1677 | 0.1099 | 0.3550 | — | 0.7353 | no |
| 2021 | 1,066 | -0.0216 | — | 0.3898 | 0.1738 | 0.4663 | — | 0.6369 | no |
| 2022 | 767 | 0.0433 | — | 0.1449 | 0.1054 | 0.5673 | — | 0.7033 | no |
| 2023 | 936 | 0.0645 | — | 0.1138 | 0.0757 | 0.5625 | — | 0.6618 | no |
| 2024 | 1,170 | 0.0215 | — | 0.1356 | 0.0919 | 0.3846 | — | 0.6860 | no |
| 2025 | 1,859 | 0.1585 | — | 0.1142 | 0.0866 | 0.7163 | — | 0.6782 | YES |
| 2026 | 1,143 | 0.0967 | 0.1600 | 0.0933 | 0.0697 | 0.5029 | — | 0.7388 | no |

### `F1` — MomentumRankerBaseline (20-day PIT return across PIT S&P 500 + core crypto)
- **Primary Output / Label:** `rank_score` vs `scaled_5d_return (equities) + scaled_7d_return (crypto)` (purge gap = `10` XNYS sessions, usable_end = `2026-06-11T20:00:00+00:00`)

| Year | Samples | Spearman IC | Mean Run IC | RMSE | MAE | Dir Acc | Brier | Mean NDCG@10 | Leak Alarm |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 2019 | 127,582 | -0.0649 | 0.0692 | 1.1718 | 0.8230 | 0.5048 | — | 0.7657 | no |
| 2020 | 128,469 | -0.0098 | 0.0992 | 1.2539 | 0.8871 | 0.5038 | — | 0.7502 | no |
| 2021 | 128,271 | -0.0185 | 0.0538 | 1.1143 | 0.8229 | 0.5115 | — | 0.7175 | no |
| 2022 | 127,404 | -0.0193 | 0.1037 | 1.1311 | 0.8509 | 0.5006 | — | 0.7609 | no |
| 2023 | 126,781 | 0.0261 | -0.0336 | 1.2699 | 0.8641 | 0.5145 | — | 0.7443 | no |
| 2024 | 127,735 | -0.0193 | -0.0472 | 1.2341 | 0.8746 | 0.5045 | — | 0.7231 | no |
| 2025 | 126,748 | -0.0433 | 0.0537 | 1.1871 | 0.8392 | 0.4841 | — | 0.7599 | no |
| 2026 | 55,723 | 0.0008 | -0.0114 | 1.1984 | 0.8814 | 0.4990 | — | 0.7297 | no |

## 3. Integrity, Causality & Known Gaps

- **Strict CPU Execution:** `os.environ["CUDA_VISIBLE_DEVICES"] = ""` set prior to all imports; CatBoost configured with `task_type="CPU"`, `thread_count=1`, `allow_writing_files=False`. Neither GPU (`cuda:0`, `cuda:1`) was queried or allocated.
- **Strict Sealed Period Lock:** All five DuckDB Parquet loaders pushed `< '2026-06-28T00:00:00Z'` directly into SQL predicates, and every emitted OOF score table passed `run_time <= usable_end < 2026-06-28T00:00:00Z` and `trained_through < 2026-06-28T00:00:00Z` plus exact XNYS session purge-gap verification (`>= 10` sessions, `>= 20` sessions for `X1`).
- **Exact Feature Equivalence Self-Tests:** Fast pre-indexed NumPy extractors passed `np.testing.assert_allclose` equivalence checks against `src/baselines/catboost_trackers.py::featurize_tracker_inputs`, `src/models/x1/dataset.py::raw_inputs_to_x1_features`, `src/baselines/benchmarks.py::LexiconSentimentBaseline.predict`, `src/baselines/benchmarks.py::MomentumRankerBaseline.predict`, and `src/features/asset_features.py::filter_pit_sp500_members`.
- **Known Gaps:**
  1. `CN` and `TW` lack public first-published historical GDP vintage archives in D9 (`reports/D9.md`); `X4_baseline_oof.parquet` emits all 10 economies per `WIRING_TABLE["X4"]` with `missing_flag=1` on `CN` and `TW`, while year-by-year evaluation covers the 8 first-published economies (`CA, DE, EU, IN, JP, KR, UK, US`).
  2. Pre-2026-04-29 news coverage consists of SEC EDGAR Form 8-K filings, GDELT macro headlines, and Fed FOMC statements (`reports/data_gate.json`); days without crypto-tagged headlines in the trailing 2-day lookback emit `missing_flag=1` in `N4`/`N6` lexicon baselines as designed.
  3. `contracts/folds.py::ExpandingWalkForwardSplitter.check_sealed_access` (frozen under `contracts-v1`) computes `min(sealed_start, ser.max() - 183d)`, which is unconditionally `<= ser.max()` when passed already-pre-sealed timestamps without the dataset's `2026-12-28T00:00:00Z` upper bound; Stage 0 therefore enforces both `validate_oof_scores(..., enforce_oof_gap=True, allow_live=False, require_unique_keys=True)` and explicit `run_time <= usable_end < 2026-06-28T00:00:00Z` + `trained_through < 2026-06-28T00:00:00Z` assertions without modifying `contracts/`.
