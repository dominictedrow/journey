# Wave 3 Stage 2 News Lane Report (`N2`, `N3`, `N4`, `N5`, `N6`)

- **Sealed Holdout Cutoff:** `2026-06-28T00:00:00Z` (`allow_sealed=False`)
- **Pre-Sealed Usable End:** `2026-06-11T20:00:00+00:00`
- **Device:** `cuda:0` | **Elapsed:** `3641.828s`

## 1. Overall Scorecard & Keep / Fallback Decisions

| Model | Target Label | Baseline | OOF Rows | Eval Rows | Primary Metric | Model Overall | Baseline Overall | Years Won / Total | Leak Alarm | Decision | Checkpoint |
| --- | --- | --- | ---: | ---: | --- | ---: | ---: | :---: | :---: | --- | --- |
| `N2` | `n2_equities_switch+n2_crypto_switch` | `n2_always_both` | 9,178 | 4,589 | `brier_score` | 0.2124 | 0.4291 | `8/8` | `False` | **KEEP** | `C:\Users\blazi\AI_projects\Vibe_models\quant_pipeline\portfolio_manager\v2\models\wave3\N2` |
| `N3` | `equity_risk_10d_sharpe` | `n3_n6_lexicon_sentiment` | 1,870 | 1,831 | `rmse` | 1.1937 | 1.1644 | `5/8` | `False` | **KEEP** | `C:\Users\blazi\AI_projects\Vibe_models\quant_pipeline\portfolio_manager\v2\models\wave3\n3_n6` |
| `N4` | `crypto_alt_rel_14d` | `n3_n6_lexicon_sentiment` | 2,719 | 0 | `rmse` | — | 0.2886 | `0/0` | `False` | **FALLBACK_TO_BASELINE** | `C:\Users\blazi\AI_projects\Vibe_models\quant_pipeline\portfolio_manager\v2\models\wave3\n3_n6` |
| `N5` | `raw_5d_return` | `n3_n6_lexicon_sentiment` | 20,570 | 20,141 | `rmse` | 0.0342 | 0.0309 | `0/8` | `False` | **FALLBACK_TO_BASELINE** | `C:\Users\blazi\AI_projects\Vibe_models\quant_pipeline\portfolio_manager\v2\models\wave3\n3_n6` |
| `N6` | `raw_7d_return` | `n3_n6_lexicon_sentiment` | 35,347 | 0 | `rmse` | — | 0.1851 | `0/0` | `False` | **FALLBACK_TO_BASELINE** | `C:\Users\blazi\AI_projects\Vibe_models\quant_pipeline\portfolio_manager\v2\models\wave3\n3_n6` |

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
- **Reason:** Model beat baseline on 'rmse' in 5/8 years (ties=0, losses=3).

| Year | Model `rmse` | Baseline `rmse` | Delta (Model - Base) | Model IC / LogLoss | Base IC / LogLoss | Model DirAcc | Winner | Leak Alarm |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| 2019 | 1.5026 | 1.2903 | 0.2122 | 0.1159 | 0.0335 | 0.2531 | `baseline` | no |
| 2020 | 1.1150 | 1.2016 | -0.0866 | 0.0646 | -0.0312 | 0.7078 | `model` | no |
| 2021 | 1.0151 | 1.1405 | -0.1254 | -0.0756 | -0.0399 | 0.7040 | `model` | no |
| 2022 | 1.3573 | 1.0378 | 0.3195 | -0.0499 | -0.0338 | 0.5638 | `baseline` | no |
| 2023 | 1.1392 | 1.1448 | -0.0056 | -0.1854 | 0.0141 | 0.5749 | `model` | no |
| 2024 | 1.0671 | 1.2193 | -0.1523 | 0.0666 | 0.0044 | 0.6911 | `model` | no |
| 2025 | 1.0440 | 1.0851 | -0.0411 | 0.0609 | 0.0304 | 0.5847 | `model` | no |
| 2026 | 1.2771 | 1.1894 | 0.0878 | -0.3162 | 0.1480 | 0.4312 | `baseline` | no |

### `N4` vs `n3_n6_lexicon_sentiment` (`rmse`, higher_is_better=`False`)
- **Reason:** Insufficient overlapping years (0 < min_years=1) for metric 'rmse'.

| Year | Model `rmse` | Baseline `rmse` | Delta (Model - Base) | Model IC / LogLoss | Base IC / LogLoss | Model DirAcc | Winner | Leak Alarm |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |

### `N5` vs `n3_n6_lexicon_sentiment` (`rmse`, higher_is_better=`False`)
- **Reason:** Model beat baseline on 'rmse' in only 0/8 years (ties=0, losses=8); falling back to baseline.

| Year | Model `rmse` | Baseline `rmse` | Delta (Model - Base) | Model IC / LogLoss | Base IC / LogLoss | Model DirAcc | Winner | Leak Alarm |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| 2019 | 0.0262 | 0.0201 | 0.0061 | 0.0777 | 0.0823 | 0.4718 | `baseline` | no |
| 2020 | 0.0549 | 0.0506 | 0.0044 | -0.0983 | 0.0905 | 0.4497 | `baseline` | no |
| 2021 | 0.0259 | 0.0242 | 0.0017 | 0.0224 | 0.0604 | 0.5536 | `baseline` | no |
| 2022 | 0.0402 | 0.0376 | 0.0026 | -0.0239 | -0.0151 | 0.4987 | `baseline` | no |
| 2023 | 0.0312 | 0.0251 | 0.0061 | -0.0904 | 0.0409 | 0.5063 | `baseline` | no |
| 2024 | 0.0245 | 0.0224 | 0.0021 | 0.0167 | -0.0479 | 0.5096 | `baseline` | no |
| 2025 | 0.0285 | 0.0262 | 0.0022 | 0.0191 | 0.0241 | 0.5061 | `baseline` | no |
| 2026 | 0.0288 | 0.0265 | 0.0022 | -0.0962 | 0.0012 | 0.4758 | `baseline` | no |

### `N6` vs `n3_n6_lexicon_sentiment` (`rmse`, higher_is_better=`False`)
- **Reason:** Insufficient overlapping years (0 < min_years=1) for metric 'rmse'.

| Year | Model `rmse` | Baseline `rmse` | Delta (Model - Base) | Model IC / LogLoss | Base IC / LogLoss | Model DirAcc | Winner | Leak Alarm |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |

## 3. Pretrained-Cutoff Anonymized / Redacted LLM Memorization Audit

- **Pretrained Cutoff Reference:** `2024-12-31T23:59:59+00:00`

| Model | Audit Fold | Target Label | Unredacted RMSE | Redacted RMSE | RMSE Gap (Red - Unred) | Unredacted IC | Redacted IC | Unredacted DirAcc | Redacted DirAcc | DirAcc Gap (Unred - Red) | Memorization Suspect |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `N3` | `N3_y2024` | `equity_risk_10d_sharpe` | 1.0671 | 1.0743 | 0.0072 | 0.0666 | 0.0583 | 0.6911 | 0.6911 | 0.0000 | **no** |
| `N4` | `N2_y2024` | `crypto_alt_rel_14d` | — | 0.0401 | — | — | — | — | 0.0000 | — | **no** |
| `N5` | `N3_y2024` | `raw_5d_return` | 0.0245 | 0.0244 | -0.0001 | 0.0167 | 0.0464 | 0.5096 | 0.5289 | -0.0193 | **no** |
| `N6` | `N2_y2024` | `raw_7d_return` | — | 0.0939 | — | — | -0.7527 | — | 0.8462 | — | **no** |
