# Wave 4 `T5` — One-Shot Sealed Test Period Evaluation (`2026-06-28 .. 2026-12-28`)

- **Frozen Pre-`T5` Commit:** `18a54ce` (`EXP-034`, `13/21` `KEEP` + `8/21` live baseline adapters, zero retuning)
- **Sealed Window:** `2026-06-28T00:00:00Z` .. `2026-12-28T23:59:59Z` (`52` twice-weekly XNYS runs, `9754.33s` on `cuda:0`)
- **N2 Market Decider Activity:** Equities ON `52/52` runs, Crypto ON `0/52` runs
- **F1 Sealed 5-Day Cross-Sectional Rank IC:** Mean `-0.0214`, Median `0.0191` (`52.0%` positive runs across `50` runs)

## Sealed Holdout Portfolio Performance (`2026-06-28 .. 2026-12-28`)

| Portfolio | Start ($) | End ($) | Return (%) | Sharpe | Sortino | Max DD (%) | Trades | Win Rate (%) | Costs ($) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **PM v2 (`$1,000` Paper, `1x` costs)** | 1000.00 | 824.94 | **-17.51%** | **-1.987** | -2.392 | 19.87% | 21 | 28.6% | 2.47 |
| PM v2 (`$1,000` Paper, `2x` costs) | 1000.00 | 822.47 | -17.75% | -2.013 | -2.419 | 20.09% | 21 | 28.6% | 4.94 |
| PM v2 (`$100,000` Reference, `1x` costs) | 100000.00 | 82493.97 | -17.51% | -1.987 | -2.392 | 19.87% | 21 | 28.6% | 246.82 |
| `SPY` Buy-and-Hold | — | — | +0.47% | 0.141 | — | 11.62% | — | — | — |
| `BTC/USD` Buy-and-Hold | — | — | -17.80% | -0.524 | — | 50.27% | — | — | — |

## Exit Breakdown (`$1,000` Paper, `1x` Costs)

- Take-Profit exits: `3` | Stop-Loss exits: `14` | Day-14 exits: `2` | End-of-Data: `2` | Avg Hold: `5.13d`
