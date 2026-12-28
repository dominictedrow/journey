# EXP-031 Results: `meta_learner@10` Out-of-Fold Historical Portfolio Backtest (`2021–2025`, $1,000 Active Swing Rules)

Design: [design.md](design.md)

## Run
- **Run ID:** `20261228T0727Z-exp031-7882` (`results.json`, `nav.csv`, `fills_meta10_exp_oof.csv`, `fills_meta10_fold_cal.csv`)
- **Code / Config:** git base `112f20d9f09f` + `D-103` `$1,000` `portfolio_manager/v1` config (`python scripts/exp031_meta10_backtest.py`, CPU-only, read-only `QT_PROFILE=backtest`)
- **OOF Verification:** Reconstructed all `19` quarterly walk-forward folds (`790,621` asset-day tokens, `2021-04-01` → `2025-11-26`) from `data/meta_ckpt/meta_learner_6e78888ac1fa` (`EXP-029`) with **100.0% bit-exact match** on `test_y`, `test_t`, and `test_cls` (`0` mismatches).
- **Window:** `2021-01-04` → `2025-11-28` (`1,233` XNYS sessions; sealed holdout `>= 2025-12-01` untouched).
- **Wall Time:** `32m 05s` across 9 full 1,233-session variants on CPU.

## 5-Year Aggregate Summary ($1,000 Starting NAV, Fractional Shares)

| Strategy / Variant | Ending NAV | Total Return | CAGR | Sharpe | Sortino | Max DD | Turnover/yr | Fills | OOF ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`meta10_exp_oof` (`1×` VWAP, primary)** | **$1,228.63** | **+22.86%** | **+4.29%** | **+0.598** | **+0.817** | **21.67%** | 10.62× | 2,838 | **0.0116** |
| `meta10_exp_oof` (`2×` VWAP costs) | $1,185.27 | +18.53% | +3.53% | +0.512 | +0.701 | 22.12% | 10.34× | 2,818 | 0.0116 |
| `meta10_exp_oof` (`3×` VWAP costs) | $1,157.67 | +15.77% | +3.03% | +0.430 | +0.587 | 21.65% | 9.60× | 2,372 | 0.0116 |
| `meta10_exp_oof` (`1×` Open fills) | $1,161.45 | +16.14% | +3.10% | +0.378 | +0.513 | 19.24% | 36.88× | 10,441 | 0.0116 |
| `meta10_fold_cal` (`1×` VWAP, single-slice cal) | $1,077.94 | +7.79% | +1.54% | +0.237 | +0.323 | 18.44% | 22.84× | 6,581 | 0.0488 |
| `momentum_cur_rules` (`1×` VWAP, D-100/103 rules) | $1,290.69 | +29.07% | +5.35% | +0.669 | +0.938 | 20.21% | 8.46× | 2,969 | — |
| *Historical Bar: `EXP-001b` (old D-064 rules)* | *—* | *~+47.7%* | *+8.30%* | *+0.693* | *+0.960* | *26.60%* | *0.96×* | *~450* | *0.0040* |
| *Context: `SPY` Buy-and-Hold* | *$1,852.16* | *+85.22%* | *+13.41%* | *+0.816* | *+1.183* | *25.36%* | *0.00×* | *1* | *—* |
| *Context: `BTC/USD` Buy-and-Hold* | *$2,758.80* | *+175.88%* | *+23.02%* | *+0.647* | *+0.955* | *76.68%* | *0.00×* | *1* | *—* |

## Year-by-Year Breakdown ($1,000 Starting NAV, `1×` VWAP Costs)

| Year | Sessions | `meta10_exp_oof` End NAV | `meta10_exp_oof` Return | `meta10_exp_oof` Sharpe | `meta10_exp_oof` Intra-Yr MDD | `SPY` B&H Return (MDD) | `BTC/USD` B&H Return (MDD) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **2021** *(Bull)* | 252 | **$1,250.16** | **+25.02%** | **+2.167** | **6.03%** | +28.73% (5.42%) | +42.35% (53.16%) |
| **2022** *(Bear & Crypto Winter)* | 251 | **$1,006.54** | **-19.49%** | **-2.198** | **21.29%** | -19.48% (25.36%) | -64.73% (66.80%) |
| **2023** *(Recovery)* | 250 | **$1,052.72** | **+4.59%** | **+1.464** | **3.18%** | +24.29% (10.29%) | +156.25% (20.10%) |
| **2024** *(Expansion)* | 252 | **$1,151.86** | **+9.42%** | **+1.739** | **2.68%** | +23.30% (8.41%) | +117.54% (26.17%) |
| **2025** *(through Nov 28)* | 228 | **$1,228.63** | **+6.66%** | **+1.265** | **4.47%** | +16.60% (19.00%) | -1.42% (30.62%) |

## Engine Diagnostics (`meta10_exp_oof`, `1×` VWAP)
- **Days per mode:** `normal`: `630` (51.1%), `opportunity`: `488` (39.6%), `risk_off`: `115` (9.3%).
- **Order / Exit Mix:** `377` `ENTRY_TIER`, `263` `ENTRY_OPPORTUNITY`, `175` `ENTRY_SWITCH`, `26` `ENTRY_CORE`, `945` `REBAL_SIZING`, `406` `EXIT_SIGNAL`, `224` `EXIT_TIME`, `61` `STOP_HARD`, `42` `STOP_TRAIL`, `12` `STOP_PARTIAL`, `105` `RISK_BREAKER_DD10`, `72` `RISK_OFF`, `58` `RISK_VOL_TARGET`.
- **Sanity Checks:** `replay_bit_identical = True`, `holdout_untouched = True` (`2025-11-28 < 2025-12-01`), `cash_floor_breaches = 0` (`min_cash_frac = 10.10%`), `nav_finite_positive = True`.

## Key Takeaways
1. **Profitable in 4 of 5 years with very strong single-year risk-adjusted returns in non-bear years:** Sharpe `+2.17` (`+25.0%`, `6.0%` MDD) in 2021, `+1.46` (`3.2%` MDD) in 2023, `+1.74` (`2.7%` MDD) in 2024, and `+1.27` (`4.5%` MDD) in 2025.
2. **2022 Bear Market Survival + Post-2022 `DD10` De-Risking Effect:** During 2022 (`SPY -19.5%`, `BTC -64.7%`), `v1` capped peak-to-trough drawdown at `21.67%` (keeping year-end NAV at `$1,006.54`, above initial `$1,000` capital, and ~5 pts lower drawdown than `EXP-001b`'s `26.6%`). Once NAV fell >10% below its Dec-2021 `$1,250.16` peak, `RISK_BREAKER_DD10` (`105` triggers) halved position sizing until NAV reclaimed `$1,125+` in late 2024 — compressing 2023–2024 drawdowns to `2.7%–3.2%` at the cost of capping upside capture vs `SPY` (`+4.6%` / `+9.4%` vs `+24.3%` / `+23.3%`). On a fresh `epoch_start: 2026-12-28` `$1,000` book, `peak_nav` starts unencumbered at `$1,000`.
3. **Validation of `EXP-029` Full-OOF Platt Calibration (`meta_learner@10`):** Expanding OOF `Platt1D` calibration (`ECE 0.0116`) nearly **tripled** 5-year net return (`+22.86%` vs `+7.79%`) and **2.5×'d Sharpe** (`+0.598` vs `+0.237`) compared to single-slice fold calibration (`ECE 0.0488`) by cutting false conviction churn (`6,581 → 2,838` fills).
4. **Why Building `v2` & `day_trader` Still Matters:** Over the full 5-year cycle, `v1` (`+22.86%`, `Sharpe +0.598`) trailed both `SPY` buy-and-hold (`+85.22%`, `Sharpe +0.816`) and the lower-turnover `momentum_cur_rules` run (`+29.07%`, `Sharpe +0.669`, `8.46×` turnover), confirming that `v1` is a safe, low-drawdown live benchmark while `v2` targets higher cross-sectional alpha and lower churn.

## Verdict: **BENCHMARK RECORDED** (frozen `v1` reference for the 1-month live `$1,000` paper run)
