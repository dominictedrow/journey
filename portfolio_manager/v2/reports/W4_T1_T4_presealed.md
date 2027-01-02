# Wave 4 Pre-Sealed Evaluation (`T1`–`T4`, `< 2026-06-28T00:00:00Z`)

- **Sealed Holdout Cutoff:** `2026-06-28T00:00:00Z` (`0` sealed rows accessed)
- **SPY Buy-and-Hold (`2022–2026-H1`):** Return `62.19%`, Sharpe `0.704`, Max DD `24.5%`

## T1 — Yearly Walk-Forward Backtest After Costs (`$1,000` Paper Mode)

| Year | Start ($) | End ($) | Return (%) | Sharpe | Max DD (%) | Trades | Win Rate (%) | Costs ($) | SPY (%) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2022 | 1000.00 | 710.20 | -28.98% | -0.800 | 31.63% | 480 | 34.8% | 26.66 | -18.64% |
| 2023 | 710.20 | 745.44 | +4.96% | 0.394 | 7.09% | 426 | 43.7% | 28.04 | 26.71% |
| 2024 | 745.70 | 934.71 | +25.35% | 1.305 | 10.35% | 459 | 48.6% | 37.60 | 25.59% |
| 2025 | 935.29 | 995.36 | +6.42% | 0.327 | 13.18% | 518 | 41.7% | 112.96 | 18.01% |
| 2026 | 994.37 | 1007.18 | +1.29% | 0.175 | 9.63% | 268 | 42.9% | 40.47 | 7.28% |

- **Total (`$1,000` Paper):** `$1000.00 -> $1007.18` (`+0.72%`, CAGR `+0.16%`, Sharpe `0.074`, Sortino `0.104`, Max DD `31.63%`, `2151` trades, Win `42.2%`)
- **Total (`$100,000` L/S Institutional):** `$100000.00 -> $69778.84` (`-30.22%`, CAGR `-7.71%`, Sharpe `-0.457`, Max DD `39.57%`, `4110` trades)

## T2 — Leak Hunt

- **Unperturbed (`$1,000`):** Return `+0.72%`, Sharpe `0.074`
- **5-Seed Shuffled Dates:** Mean Return `-2.90%`, Mean Sharpe `0.012`
- **+1 Trading-Day Delay:** Return `+1.06%`, Sharpe `0.078`
- **+5 Trading-Day Delay:** Return `-24.56%`, Sharpe `-0.270`

## T3 — Component Ablations (`$1,000`)

| Variant | Return (%) | Sharpe | Max DD (%) | Trades | Win Rate (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `full_exp034_13keep_8base` | +0.72% | 0.074 | 31.63% | 2151 | 42.2% |
| `ablate_no_n2_always_both` | +0.95% | 0.077 | 31.63% | 2153 | 42.2% |
| `ablate_f1_momentum_baseline` | +39.68% | 0.416 | 26.19% | 1522 | 44.0% |
| `ablate_o4_fixed_vol_baseline` | -7.46% | -0.023 | 31.63% | 2164 | 41.7% |
| `swap_f2_sac_model_weights` | +2.45% | 0.094 | 31.63% | 2104 | 42.5% |
| `swap_o1_kronos_chart_filter` | -2.47% | -0.090 | 8.88% | 188 | 38.8% |

## T4 — Stress Tests (`$1,000`)

- **2022 Bear Market:** Return `-28.98%`, Max DD `31.63%` (vs SPY `-18.64%`)
- **2x Spreads & Slippage:** Return `-23.69%`, Sharpe `-0.247`, Max DD `31.71%`
- **3x Spreads & Slippage:** Return `-34.71%`, Sharpe `-0.431`, Max DD `39.04%`
- **25% Missed Entries (5-seed):** Mean Return `-5.25%`, Mean Sharpe `-0.011`, Worst MDD `33.72%`
- **+25 bps Extra Slippage:** Return `-62.61%`, Sharpe `-0.957`, Max DD `65.55%`
