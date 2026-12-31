# Wave 3 Stage 2 News Lane Report (`N2`, `N3`, `N4`, `N5`, `N6`)

- **Sealed Holdout Cutoff:** `2026-06-28T00:00:00Z` (`allow_sealed=False`)
- **Pre-Sealed Usable End:** `2026-06-11T20:00:00+00:00`
- **Device:** `cuda:0` | **Elapsed:** `16078.818s`

## 1. Overall Scorecard & Keep / Fallback Decisions

| Model | Target Label | Baseline | OOF Rows | Eval Rows | Primary Metric | Model Overall | Baseline Overall | Years Won / Total | Leak Alarm | Decision | Checkpoint |
| --- | --- | --- | ---: | ---: | --- | ---: | ---: | :---: | :---: | --- | --- |
| `N2` | `n2_equities_switch+n2_crypto_switch` | `n2_always_both` | 9,178 | 4,589 | `brier_score` | 0.2124 | 0.4291 | `8/8` | `False` | **KEEP** | `C:\Users\blazi\AI_projects\Vibe_models\quant_pipeline\portfolio_manager\v2\models\wave3\N2` |
| `N3` | `equity_risk_10d_sharpe` | `n3_n6_lexicon_sentiment` | 1,870 | 1,831 | `rmse` | 1.1058 | 1.1639 | `7/8` | `False` | **KEEP** | `C:\Users\blazi\AI_projects\Vibe_models\quant_pipeline\portfolio_manager\v2\models\wave3\n3_n6` |
| `N4` | `crypto_alt_rel_14d` | `n3_n6_lexicon_sentiment` | 2,719 | 935 | `rmse` | 0.1442 | 0.2357 | `7/8` | `False` | **KEEP** | `C:\Users\blazi\AI_projects\Vibe_models\quant_pipeline\portfolio_manager\v2\models\wave3\n3_n6` |
| `N5` | `raw_5d_return` | `n3_n6_lexicon_sentiment` | 20,570 | 20,141 | `rmse` | 0.0309 | 0.0311 | `8/8` | `False` | **KEEP** | `C:\Users\blazi\AI_projects\Vibe_models\quant_pipeline\portfolio_manager\v2\models\wave3\n3_n6` |
| `N6` | `raw_7d_return` | `n3_n6_lexicon_sentiment` | 35,347 | 11,146 | `rmse` | 0.1846 | 0.1849 | `4/8` | `False` | **FALLBACK_TO_BASELINE** | `C:\Users\blazi\AI_projects\Vibe_models\quant_pipeline\portfolio_manager\v2\models\wave3\n3_n6` |

## 2. Year-by-Year Model vs Baseline Comparisons

### `N2` vs `n2_always_both` (`brier_score`, higher_is_better=`False`)
- **Reason:** Model beat baseline on 'brier_score' in 8/8 years (ties=0, losses=0).

| Year | Model `brier_score` | Baseline `brier_score` | Delta (Model - Base) | Model IC / LogLoss | Base IC / LogLoss | Model DirAcc | Winner | Leak Alarm |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| 2019 | 0.2066 | 0.4506 | -0.2439 | 0.6036 | 12.4496 | — | `model` | no |
| 2020 | 0.2202 | 0.3457 | -0.1256 | 0.6280 | 9.5526 | — | `model` | no |
| 2021 | 0.2149 | 0.4311 | -0.2162 | 0.6190 | 11.9122 | — | `model` | no |
| 2022 | 0.2036 | 0.5000 | -0.2964 | 0.5965 | 13.8155 | — | `model` | no |
| 2023 | 0.2207 | 0.4163 | -0.1955 | 0.6322 | 11.5017 | — | `model` | no |
| 2024 | 0.2156 | 0.4029 | -0.1873 | 0.6201 | 11.1329 | — | `model` | no |
| 2025 | 0.2133 | 0.4488 | -0.2355 | 0.6147 | 12.4003 | — | `model` | no |
| 2026 | 0.1941 | 0.4485 | -0.2545 | 0.5737 | 12.3933 | — | `model` | no |

### `N3` vs `n3_n6_lexicon_sentiment` (`rmse`, higher_is_better=`False`)
- **Reason:** Model beat baseline on 'rmse' in 7/8 years (ties=0, losses=1).

| Year | Model `rmse` | Baseline `rmse` | Delta (Model - Base) | Model IC / LogLoss | Base IC / LogLoss | Model DirAcc | Winner | Leak Alarm |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| 2019 | 1.2000 | 1.2935 | -0.0935 | — | -0.0354 | 0.7469 | `model` | no |
| 2020 | 1.1388 | 1.2100 | -0.0712 | — | 0.0311 | 0.7078 | `model` | no |
| 2021 | 1.0485 | 1.1356 | -0.0872 | — | 0.0383 | 0.7040 | `model` | no |
| 2022 | 1.0651 | 1.0272 | 0.0379 | — | -0.0485 | 0.4362 | `baseline` | no |
| 2023 | 1.0996 | 1.1449 | -0.0453 | -0.1163 | 0.0113 | 0.6599 | `model` | no |
| 2024 | 1.1449 | 1.2180 | -0.0731 | — | 0.0590 | 0.6992 | `model` | no |
| 2025 | 1.0070 | 1.0827 | -0.0757 | — | 0.0350 | 0.6935 | `model` | no |
| 2026 | 1.1645 | 1.1984 | -0.0340 | — | 0.1304 | 0.5229 | `model` | no |

### `N4` vs `n3_n6_lexicon_sentiment` (`rmse`, higher_is_better=`False`)
- **Reason:** Model beat baseline on 'rmse' in 7/8 years (ties=0, losses=1).

| Year | Model `rmse` | Baseline `rmse` | Delta (Model - Base) | Model IC / LogLoss | Base IC / LogLoss | Model DirAcc | Winner | Leak Alarm |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| 2019 | 0.0975 | 0.1383 | -0.0409 | -0.0492 | -0.0118 | 0.5152 | `model` | no |
| 2020 | 0.1151 | 0.3163 | -0.2012 | 0.0290 | -0.1653 | 0.5644 | `model` | no |
| 2021 | 0.2753 | 0.3468 | -0.0716 | — | -0.0624 | 0.4417 | `model` | no |
| 2022 | 0.0729 | 0.1922 | -0.1193 | -0.3358 | -0.1343 | 0.4352 | `model` | no |
| 2023 | 0.0863 | 0.0837 | 0.0026 | — | — | 0.2222 | `baseline` | no |
| 2024 | 0.1277 | 0.2213 | -0.0936 | — | -0.0078 | 0.4340 | `model` | no |
| 2025 | 0.0821 | 0.1892 | -0.1072 | -0.0024 | 0.0490 | 0.4162 | `model` | no |
| 2026 | 0.0522 | 0.1203 | -0.0681 | -0.0357 | -0.0987 | 0.2323 | `model` | no |

### `N5` vs `n3_n6_lexicon_sentiment` (`rmse`, higher_is_better=`False`)
- **Reason:** Model beat baseline on 'rmse' in 8/8 years (ties=0, losses=0).

| Year | Model `rmse` | Baseline `rmse` | Delta (Model - Base) | Model IC / LogLoss | Base IC / LogLoss | Model DirAcc | Winner | Leak Alarm |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| 2019 | 0.0201 | 0.0201 | -0.0000 | 0.0116 | 0.0885 | 0.4549 | `model` | no |
| 2020 | 0.0513 | 0.0514 | -0.0001 | -0.0213 | 0.0757 | 0.5052 | `model` | no |
| 2021 | 0.0242 | 0.0245 | -0.0003 | 0.0282 | 0.0968 | 0.4952 | `model` | no |
| 2022 | 0.0377 | 0.0378 | -0.0002 | 0.0631 | -0.0407 | 0.5331 | `model` | no |
| 2023 | 0.0250 | 0.0251 | -0.0001 | -0.0424 | 0.0318 | 0.5271 | `model` | no |
| 2024 | 0.0224 | 0.0228 | -0.0005 | -0.1074 | -0.0655 | 0.4383 | `model` | no |
| 2025 | 0.0262 | 0.0266 | -0.0004 | 0.0379 | 0.0255 | 0.5721 | `model` | no |
| 2026 | 0.0265 | 0.0266 | -0.0001 | 0.0321 | 0.0009 | 0.4897 | `model` | no |

### `N6` vs `n3_n6_lexicon_sentiment` (`rmse`, higher_is_better=`False`)
- **Reason:** Model beat baseline on 'rmse' in only 4/8 years (ties=0, losses=4); falling back to baseline.

| Year | Model `rmse` | Baseline `rmse` | Delta (Model - Base) | Model IC / LogLoss | Base IC / LogLoss | Model DirAcc | Winner | Leak Alarm |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| 2019 | 0.1338 | 0.1342 | -0.0004 | 0.0529 | 0.0320 | 0.5212 | `model` | no |
| 2020 | 0.1786 | 0.1803 | -0.0017 | 0.0022 | -0.0968 | 0.5083 | `model` | no |
| 2021 | 0.3295 | 0.3302 | -0.0007 | -0.0178 | -0.0355 | 0.4904 | `model` | no |
| 2022 | 0.1377 | 0.1366 | 0.0011 | 0.0132 | 0.0258 | 0.4907 | `baseline` | no |
| 2023 | 0.1063 | 0.1063 | 0.0000 | 0.0066 | — | 0.5556 | `baseline` | no |
| 2024 | 0.1316 | 0.1325 | -0.0009 | 0.0161 | -0.0225 | 0.5472 | `model` | no |
| 2025 | 0.1133 | 0.1127 | 0.0005 | -0.0590 | 0.1188 | 0.4587 | `baseline` | no |
| 2026 | 0.0938 | 0.0937 | 0.0001 | -0.0018 | -0.2244 | 0.3866 | `baseline` | no |

## 3. Pretrained-Cutoff Anonymized / Redacted LLM Memorization Audit

- **Pretrained Cutoff Reference:** `2024-12-31T23:59:59+00:00`

| Model | Audit Fold | Target Label | Unredacted RMSE | Redacted RMSE | RMSE Gap (Red - Unred) | Unredacted IC | Redacted IC | Unredacted DirAcc | Redacted DirAcc | DirAcc Gap (Unred - Red) | Memorization Suspect |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `N3` | `N3_y2024` | `equity_risk_10d_sharpe` | 1.1449 | 1.1449 | 0.0000 | — | — | 0.6992 | 0.6992 | 0.0000 | **no** |
| `N4` | `N2_y2024` | `crypto_alt_rel_14d` | 0.1277 | 0.0770 | -0.0506 | — | — | 0.4340 | 0.4857 | -0.0518 | **no** |
| `N5` | `N3_y2024` | `raw_5d_return` | 0.0224 | 0.0224 | 0.0000 | -0.1074 | -0.1256 | 0.4383 | 0.4047 | 0.0335 | **no** |
| `N6` | `N2_y2024` | `raw_7d_return` | 0.1316 | 0.1309 | -0.0008 | 0.0161 | -0.0056 | 0.5472 | 0.4667 | 0.0805 | **YES** |
