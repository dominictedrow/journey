# Wave 3 Stage 5 — O3 CoFinDiff Trajectory Generator

- **Sealed Holdout Cutoff:** `2026-06-28T00:00:00Z` (`allow_sealed=False`)
- **Pre-Sealed Usable End:** `2026-06-11T20:00:00+00:00`
- **Device:** `cuda:0` | **Elapsed:** `4839.435s`

## Keep / Fallback Decision

| Model | Baseline | OOF Rows | Eval Rows | Primary Metric | Years Won / Total | Leak Alarm | Decision | Checkpoint |
| --- | --- | ---: | ---: | --- | :---: | :---: | --- | --- |
| `O3` | `o3_garch11_jump_baseline` | `62328` | `—` | `crps_terminal` | `0/5` | `False` | **FALLBACK_TO_BASELINE** | `C:\Users\blazi\AI_projects\Vibe_models\quant_pipeline\portfolio_manager\v2\models\wave3\O3` |

- **Verdict Reason (`O3`):** Model beat baseline on 'crps_terminal' in only 0/5 years (ties=0, losses=5); falling back to baseline.

## Upstream OOF Sources (`O3`, `--use-kept-or-baseline`)

| Upstream Model | Resolved OOF Source |
| --- | --- |
| `F1` | `oof:F1_oof.parquet` |
| `O1` | `oof:O1_oof.parquet` |
| `N3` | `oof:N3_oof.parquet` |
| `N4` | `baseline:N4_baseline_oof.parquet` |
| `P1` | `baseline:P1_baseline_oof.parquet` |
| `P2` | `baseline:P2_baseline_oof.parquet` |
| `P3` | `baseline:P3_baseline_oof.parquet` |
| `P4` | `baseline:P4_baseline_oof.parquet` |
| `P5` | `baseline:P5_baseline_oof.parquet` |
| `X1` | `baseline:X1_baseline_oof.parquet` |

## Year-by-Year Comparison (`O3` vs `o3_garch11_jump_baseline`, `crps_terminal`)

| Year | Model `crps_terminal` | Baseline `crps_terminal` | Delta | Winner | Leak Alarm |
| ---: | ---: | ---: | ---: | :---: | :---: |
| 2022 | `1.6063` | `0.0632` | `1.5430` | `baseline` | `False` |
| 2023 | `0.2241` | `0.0492` | `0.1749` | `baseline` | `False` |
| 2024 | `0.3672` | `0.0528` | `0.3145` | `baseline` | `False` |
| 2025 | `0.6006` | `0.0532` | `0.5473` | `baseline` | `False` |
| 2026 | `0.0850` | `0.0568` | `0.0283` | `baseline` | `False` |
