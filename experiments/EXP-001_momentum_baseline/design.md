# EXP-001: Momentum baseline through the rules engine

## Design (pre-registered)
- **Date / phase / session:** 2026-11-28 / Phase 5 / S13. This file is committed before any run.
- **Hypothesis:** The momentum baseline (s = `comp_momentum` for equities and ETFs, the 63-day return rank for crypto; c = isotonic P(label = +1 | s) fitted out of fold) run through the full rules engine yields a positive Sharpe after 1× costs over 2021-01-04 → 2025-11-30.
- **Why it matters:** this sets the bar. Every later model (Phases 7–10) must beat this run's Sharpe after costs and its rank IC, using this same engine, window and costs. A model that only beats a raw IC number, not this engine-level result, does not ship.
- **Data:**
  - Universe: PIT weekly snapshots (`universe_weekly` / `index_membership` as of each T), plus Supports ETFs and crypto core.
  - Date range: 2021-01-04 → 2025-11-30 (walk-forward test range). The sealed holdout from 2025-12-01 is never read (the backtest raises on it).
  - Features: `feature_version = 1`, the Windows-rebuilt data (D-047).
  - Labels: `triple_barrier` v1 (D-056), used only to fit c.
  - `news_available`: not used. The asymmetric slot needs a news catalyst, so it never fires (component doc 05 §8).
- **Splits:**
  - walk-forward, expanding, quarterly test blocks, first train end 2020-12-31 (`configs/validation.yaml`)
  - purge = label horizon (5 sessions equity/ETF, 7 days crypto)
  - c for each quarter comes only from folds before it
- **Baseline to beat:** none. This is the baseline. For context only, not part of the verdict: SPY buy-and-hold and BTC buy-and-hold over the same window.
- **Model / config:**
  - `src/qt/rules/baseline.py` (`MomentumBaseline`), `configs/rules.yaml` and `configs/validation.yaml` at the run's git SHA
  - deterministic: no seeds (isotonic and the engine are deterministic)
  - starting NAV $10,000, fractional quantities
- **Costs:** equities 10 bps/side, ETFs 10, crypto 40 (Phase 4 Q5). Stress 1×/2×/3×.
- **Fills:** the next session's daily-bar VWAP (fallback open, logged). Sensitivity run: every fill at open.
- **Metrics:**
  - Primary:
    - Sharpe after 1× costs, daily NAV, 252/yr
    - mean daily rank IC of s against the triple-barrier excess return, with Newey-West t (lag = horizon − 1), per asset class
  - Secondary:
    - Sortino, max drawdown, annual turnover
    - Sharpe at 2× and 3× costs
    - the open-fill Sharpe
    - days in each cash mode
    - empty-slot days per tier
    - reason-code counts
    - orders cut by the 8-order cap
    - whole-share rounding: buys that floor to 0 shares at $10k, and the notional lost
    - calibration of c: ECE and the reliability table
- **Decision rule** (a baseline is recorded, not "kept"):
  - **RETAIN** as the bar if all four sanity checks pass:
    1. the replay test is bit-identical
    2. no holdout date is read
    3. c's ECE ≤ 0.05 out of fold
    4. there are no unexplained engine anomalies: every order has a reason code, no cash-floor breach after trades, no position above its cap
  - The Sharpe and IC are recorded whatever their sign. A negative Sharpe is a valid bar, and it is reported as such.
  - **INCONCLUSIVE** if any sanity check fails. Fix the cause and re-run as EXP-001b, with a note here.
- **Pre-stated expectations** (so a surprise is visible):
  - Phase 4 gate 6 (raw `mom_12_1` signal) gave pooled IC +0.0135, t 1.28, so the IC of s should be small and not significant.
  - Most of the return should come from the core sleeves (Anchors, Supports, crypto core), not the active tiers.
- **Leak checks:**
  - the baseline's planted-future-label test passes (`tests/test_rules_baseline.py`)
  - the input builder's no-lookahead test passes (`tests/test_rules_inputs.py`)
  - PIT universe; features with `released_at <= T` only
  - c is out of fold only

## Results
- **Run:** git SHA, data hash, wall time, hardware
- **Numbers:** a table per year plus the aggregate
- **Plots/artifacts:** paths under `experiments/EXP-001_momentum_baseline/`
- **Verdict:** RETAIN / INCONCLUSIVE
- **What changes because of this:**
- **Caveats:**
  - known data gaps in the candidate inputs (W3's report)
  - the D-058 provisional engine choices
