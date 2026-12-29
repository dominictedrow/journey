# Wave 3 Stage 5 — O2 Order Book Survival

- **Sealed Holdout Cutoff:** `2026-06-28T00:00:00Z` (`allow_sealed=False`)
- **Pre-Sealed Usable End:** `2026-06-11T20:00:00+00:00`
- **Device:** `cuda:0` | **Elapsed:** `327.328s`

## Keep / Fallback Decision

| Model | Baseline | OOF Rows | Eval Rows | Primary Metric | Years Won / Total | Leak Alarm | Decision | Checkpoint |
| --- | --- | ---: | ---: | --- | :---: | :---: | --- | --- |
| `O2` | `o2_top_of_book_touch_baseline` | `80136` | `—` | `brier_score` | `0/0` | `False` | **FALLBACK_TO_BASELINE** | `C:\Users\blazi\AI_projects\Vibe_models\quant_pipeline\portfolio_manager\v2\models\wave3\O2` |

- **Verdict Reason (`O2`):** Pre-sealed order_book.parquet (`time < 2026-06-28T00:00:00Z`) contains 0 rows because Wave 1 D2 stock quotes (`2026-10-01..2026-12-24`) and D4 crypto L2 order-book depth (`2026-11-22..2026-12-28`) lie 100% inside the sealed holdout period (`>= 2026-06-28T00:00:00Z`). Per SEALED-PERIOD INTEGRITY RULE, zero rows `>= 2026-06-28T00:00:00Z` were opened. O2 was calibrated strictly on pre-sealed `ob_missing_flag=1` + pre-sealed upstream OOF scores + pre-sealed daily candle volatility (`< 2026-06-28T00:00:00Z`), emitted `O2_oof.parquet` with `missing_flag=1`, and recorded `FALLBACK_TO_BASELINE` plainly.

## Upstream OOF Sources (`O2`, `--use-kept-or-baseline`)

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

## Data Coverage & Sealed-Period Note

> Pre-sealed order_book.parquet (`time < 2026-06-28T00:00:00Z`) contains 0 rows because Wave 1 D2 stock quotes (`2026-10-01..2026-12-24`) and D4 crypto L2 order-book depth (`2026-11-22..2026-12-28`) lie 100% inside the sealed holdout period (`>= 2026-06-28T00:00:00Z`). Per SEALED-PERIOD INTEGRITY RULE, zero rows `>= 2026-06-28T00:00:00Z` were opened. O2 was calibrated strictly on pre-sealed `ob_missing_flag=1` + pre-sealed upstream OOF scores + pre-sealed daily candle volatility (`< 2026-06-28T00:00:00Z`), emitted `O2_oof.parquet` with `missing_flag=1`, and recorded `FALLBACK_TO_BASELINE` plainly.
