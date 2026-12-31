# Wave 4 Pre-Sealed Evaluation (`T1`–`T4`, `< 2026-06-28T00:00:00Z`)

- **Sealed Holdout Cutoff:** `2026-06-28T00:00:00Z` (`0` sealed rows accessed)
- **SPY Buy-and-Hold (`2022–2026-H1`):** Return `62.19%`, Sharpe `0.704`, Max DD `24.5%`

## T1 — Yearly Walk-Forward Backtest After Costs (`$1,000` Paper Mode)

| Year | Start ($) | End ($) | Return (%) | Sharpe | Max DD (%) | Trades | Win Rate (%) | Costs ($) | SPY (%) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2022 | 1000.00 | 474.68 | -52.53% | -1.168 | 53.51% | 228 | 28.1% | 100.30 | -18.64% |
| 2023 | 472.19 | 462.71 | -2.01% | -0.073 | 18.20% | 176 | 34.1% | 27.72 | 26.71% |
| 2024 | 462.71 | 626.64 | +35.43% | 1.224 | 11.96% | 131 | 46.6% | 18.06 | 25.59% |
| 2025 | 626.64 | 665.16 | +6.15% | 0.252 | 27.62% | 180 | 43.9% | 86.53 | 18.01% |
| 2026 | 665.16 | 776.23 | +16.70% | 1.196 | 10.13% | 85 | 42.4% | 11.31 | 7.28% |

- **Total (`$1,000` Paper):** `$1000.00 -> $776.23` (`-22.38%`, CAGR `-5.49%`, Sharpe `-0.110`, Sortino `-0.158`, Max DD `56.86%`, `800` trades, Win `37.5%`)
- **Total (`$100,000` L/S Institutional):** `$100000.00 -> $61411.29` (`-38.59%`, CAGR `-10.30%`, Sharpe `-0.325`, Max DD `53.72%`, `3145` trades)

## T2 — Leak Hunt

- **Unperturbed (`$1,000`):** Return `-22.38%`, Sharpe `-0.110`
- **5-Seed Shuffled Dates:** Mean Return `-15.11%`, Mean Sharpe `-0.135`
- **+1 Trading-Day Delay:** Return `-51.83%`, Sharpe `-0.492`
- **+5 Trading-Day Delay:** Return `-51.62%`, Sharpe `-0.528`

## T3 — Component Ablations (`$1,000`)

| Variant | Return (%) | Sharpe | Max DD (%) | Trades | Win Rate (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `full_exp034_13keep_8base` | -22.38% | -0.110 | 56.86% | 800 | 37.5% |
| `ablate_no_n2_always_both` | -19.86% | -0.084 | 55.21% | 809 | 38.2% |
| `ablate_f1_momentum_baseline` | +16.63% | 0.219 | 45.80% | 699 | 40.1% |
| `ablate_o4_fixed_vol_baseline` | -52.11% | -0.470 | 63.33% | 784 | 34.3% |
| `swap_f2_sac_model_weights` | -19.96% | -0.087 | 53.52% | 905 | 38.2% |
| `swap_o1_kronos_chart_filter` | -13.64% | -0.271 | 19.06% | 147 | 34.0% |

## T4 — Stress Tests (`$1,000`)

- **2022 Bear Market:** Return `-52.53%`, Max DD `53.51%` (vs SPY `-18.64%`)
- **2x Spreads & Slippage:** Return `-65.85%`, Sharpe `-0.774`, Max DD `69.02%`
- **3x Spreads & Slippage:** Return `-70.05%`, Sharpe `-0.874`, Max DD `72.99%`
- **25% Missed Entries (5-seed):** Mean Return `-28.53%`, Mean Sharpe `-0.207`, Worst MDD `61.98%`
- **+25 bps Extra Slippage:** Return `-72.77%`, Sharpe `-0.986`, Max DD `74.74%`
