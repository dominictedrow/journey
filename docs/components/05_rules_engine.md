# Component 05: Portfolio rules engine + baseline backtest

> Build spec for Phase 5. Written from Dom's answers in [`docs/interrogation/05_rules_engine.md`](../interrogation/05_rules_engine.md) (S10, 2026-11-26).
> Where this file and `docs/spec/system_spec_v2.md` disagree, this file wins. Decision: D-052.
> Items marked **(default)** were not asked in the questioning. Claude picked them; Dom has to accept them before the build closes.

## 1. Purpose
Turn per-asset scores (s) and convictions (c) into target weights, check them against hard limits, and
emit at most 8 orders a cycle, each with a reason code. The engine is deterministic code, not a model,
and it is the only stage allowed to create an order. Phase 5 drives it with a momentum-rank baseline
and backtests the result: **EXP-001**, the bar every later model must beat.

Out of scope: placing orders (Phase 6 executor), the price transformer and q70 limit fills (Phase 7),
and the meta learner (Phase 10). The engine reads s and c through one interface, so the meta learner later
replaces the baseline without engine changes.

## 2. Answers that change the spec
| Topic | Spec | Phase 5 rule | Q |
|---|---|---|---|
| Starting NAV | — (paper $100k) | $10,000 for backtests; Dom resets the Alpaca paper account to $10k | 1 |
| Same-session round trip | "never sell same session" | `block_same_session_round_trip: true`, but risk exits are exempt (§6.4). D-002 accepted | 2 |
| Anchors short of 2 | stays in cash | unchanged; backtest logs empty-slot days per tier | 3 |
| Supports switch | regime change held 2 weeks | official quadrant read every 2nd Monday (week A); the switch is evaluated the next Monday (week B) on that read; one read is enough | 4 |
| Opportunity restore | within 10 days by trimming active tiers | per-stock paybacks days 1–9 (natural exits + strength trims), forced lowest-c trim on day 10 | 5 |
| Order priority ties | — | §6.5 | 6 |
| Backtest fill | — | next-session daily-bar VWAP + Phase 4 costs; open as fallback and as a sensitivity run | 7 |
| Reason codes | — | closed enum, §7 | 8 |
| Config | "all percentages are config values" | every number in `configs/rules.yaml` | 9 |
| Short history | — (left to Phase 5 by Phase 3 Q) | entry needs `history_days` ≥ 252 (equity) / 90 (crypto) | 10 |

Everything else follows the spec's "Portfolio rules engine" section unchanged: cash modes, tier map,
eligibility, protected holdings, sizing, the vol target, hard constraints, exits, bands, order generation
and circuit breakers.

## 3. Inputs (one `EngineInput` per cycle, built point-in-time)
| Input | Source | Notes |
|---|---|---|
| Holdings, cash, NAV, peak NAV | `positions`, `portfolio_daily` (live); the simulated book (backtest) | live reconciles with Alpaca first (Phase 6 wires this; Phase 5 takes a book object) |
| s, c per asset | `ScoreSource` protocol: `scores(T) -> DataFrame[asset_id, s, c]` | Phase 5: `MomentumBaseline` (§8); Phase 10: meta learner |
| Base-model P(up) spread | optional column `p_up_std` | absent for the baseline → disagreement rule is a no-op |
| Features | `features` at T: ranks/composites, `rvol_*`, `beta_252d`, ATR, `history_days`, fundamentals, earnings dates | `released_at <= T` only |
| Regime | quadrant, `hmm_stress`, stress score at T | quadrant read only on regime weeks for Supports (§6.2) |
| Tradability | `assets` (Alpaca Assets API snapshot) | crypto risk needs tradable + 30-day ADV ≥ $50M |
| Feed freshness | collector staleness (D-040) | a critical feed older than 1 trading day → skip the cycle (`BLOCK_STALE_FEED`), NO TRADE |

## 4. Module layout (`src/qt/rules/`)
Pure functions over plain dataframes and dataclasses; no DB calls inside the engine.
| File | Content |
|---|---|
| `types.py` | `Book`, `Position`, `EngineInput`, `ProposedOrder`, `ScoreSource` protocol |
| `reasons.py` | `Reason` enum (§7) |
| `modes.py` | cash mode state machine: Normal / Opportunity / Risk-off, with entry, exit and the risk-off 5-day exit |
| `tiers.py` | weekly eligibility, tier mapping (highest tier wins, one tier per ticker), Supports regime cadence |
| `sizing.py` | core equal-weight; active `w_i = B · (e_i/σ_i)/Σ`, `e = max(0, 2c−1)`, cap 1.5× slot weight; vol target (Ledoit-Wolf 63-day, `sklearn.covariance.LedoitWolf`) |
| `exits.py` | stops, trailing stops, partials, time limits, signal exits, hysteresis |
| `constraints.py` | hard constraints (single name, altcoin, sector, redundancy, liquidity, earnings blackout, min trade, switching hurdle, same session) |
| `breakers.py` | the circuit breakers |
| `engine.py` | `run_cycle(inp, cfg) -> CycleResult(orders, blocked, mode, targets, log)`: the spec's 10 order-generation steps in order |
| `baseline.py` | `MomentumBaseline` (§8) |
| `backtest.py` | daily event loop over `run_cycle` with a simulated book (§9) |
| `src/qt/common/config.py` | `RulesCfg` loaded from `configs/rules.yaml` |

## 5. Config (`configs/rules.yaml`)
Every spec threshold at its spec default, overridden only by the answers in §2. Top-level keys:
`nav`, `allocation` (cash/equity/crypto split), `modes` (opportunity, risk_off), `tiers` (budgets,
slots, eligibility thresholds), `supports` (tickers by regime, cadence), `sizing`, `vol_target`,
`constraints`, `exits` (per tier), `bands`, `order_cap`, `breakers`, `eligibility`, `opportunity`,
`backtest`. Keys added by the answers:
```yaml
nav: 10000
block_same_session_round_trip: true      # risk exits exempt (§6.4)
supports:
  regime_read_every_weeks: 2
  act_lag_weeks: 1
  cadence_anchor: 2021-01-04             # a Monday; regime weeks are anchor + 2k weeks (default)
opportunity:
  restore_days: 10
  strength_high_days: 10
  strength_gain_pct: 0.05
eligibility:
  min_history_days: {equity: 252, crypto: 90}
backtest:
  fill: vwap
  fill_fallback: open
  sensitivity_fills: [open]
```
Rule tests load `configs/rules.yaml`, so a hard-coded number that drifts from the config fails them.

## 6. Rules beyond the spec text
### 6.1 Short history (Q10)
New entries into any equity tier need `history_days ≥ 252`; crypto risk needs ≥ 90. Held names are
never sold for this. Supports (ETFs) and crypto core are exempt **(default)**; they're fixed tickers with long histories.

### 6.2 Supports regime cadence (Q4)
- Regime weeks: Mondays where `(monday − cadence_anchor).weeks % 2 == 0`. On a regime week the engine
  stores the official quadrant reading (`supports_regime_read`) in the cycle log/state.
- Act weeks: the Monday after a regime week. If the stored reading differs from the quadrant the bond and
  commodity Supports are currently set for, switch them (`EXIT_SUPPORT_SWITCH` + `ENTRY_CORE`).
- The "TLT in HMM stress" bond override is checked on act weeks only (Supports are protected long holds).
- A holiday Monday moves to the first session of that week **(default)**.
- The commodity "bought low" rule (price ≤ SMA200 or mean-reversion z ≤ −1) still gates buys/adds on any
  Monday cycle; until then the slot's budget waits in cash.
- HMM P(stress) and the stress score keep their own cadences; risk-off, Opportunity mode and the breakers
  read them every cycle.

### 6.3 Opportunity payback (Q5)
While in Opportunity mode with cash below the normal target:
- Days 1–9: cash freed by natural exits (`OPP_NATURAL`) is held back, not redeployed, until cash ≥ 15%.
  A held active name whose close is a `strength_high_days`-day high or ≥ `strength_gain_pct` above its
  entry is trimmed (`OPP_STRENGTH_TRIM`), lowest c first among qualifying names, but only by the gap still owed.
- Day 10: any remaining gap is force-trimmed from the lowest-c active names, Standards and Satellites
  before Leaders (`OPP_FORCED_DAY10`). Core is never trimmed.
- Risk-off during the window overrides all of this.

### 6.4 Same-session round trips (Q2)
With the flag on, a sell of a name bought in the same session is blocked (`BLOCK_SAME_SESSION`) unless its
primary reason is a risk exit: any `STOP_*`, `RISK_BREAKER_*` or `RISK_OFF`. In the daily backtest this
only fires on re-runs (the 09:00 pre-open check); the test covers the re-run path.

### 6.5 Order priority (Q6)
1. Circuit-breaker exits (largest position $ first)
2. Stops (largest position $ first)
3. Opportunity day-10 forced trims
4. Band rebalances + strength trims (largest |drift| first)
5. New entries (c descending; larger target weight breaks exact ties)

Keep the top 8, sells before buys. Orders cut by the cap are logged `BLOCK_ORDER_CAP` and recomputed next
cycle (not queued) **(default)**. A rebalance whose target hasn't changed comes back naturally.

## 7. Reason codes (Q8)
`Reason` is a `StrEnum`; `proposed_orders.reason_code` stores the primary code, and secondary BLOCK
codes (when an order is clipped) go in `proposed_orders.rule_checks` jsonb (no migration needed).
- ENTRY: `ENTRY_TIER`, `ENTRY_SWITCH`, `ENTRY_ASYM`, `ENTRY_OPPORTUNITY`, `ENTRY_CORE`
- EXIT: `EXIT_SIGNAL`, `EXIT_TIME`, `EXIT_ELIGIBILITY`, `EXIT_SUPPORT_SWITCH`
- STOP: `STOP_HARD`, `STOP_TRAIL`, `STOP_PARTIAL`
- RISK: `RISK_BREAKER_DD10`, `RISK_BREAKER_DD20`, `RISK_OFF`, `RISK_VOL_TARGET`, `RISK_DISAGREE`
- REBAL: `REBAL_CORE_BAND`, `REBAL_SLEEVE`, `REBAL_SIZING`
- OPP: `OPP_STRENGTH_TRIM`, `OPP_NATURAL`, `OPP_FORCED_DAY10`
- BLOCK (logged, never sent): `BLOCK_SINGLE_CAP`, `BLOCK_SECTOR`, `BLOCK_REDUNDANT`, `BLOCK_LIQUIDITY`,
  `BLOCK_EARNINGS`, `BLOCK_MIN_TRADE`, `BLOCK_SAME_SESSION`, `BLOCK_ORDER_CAP`, `BLOCK_CASH_FLOOR`,
  `BLOCK_STALE_FEED`, `BLOCK_SANITY`

## 8. Momentum baseline (`MomentumBaseline`) (defaults accepted by Dom, S13, D-057)
- **s (equities):** `comp_momentum` (mean universe rank of `mom_12_1` and `ret_63d`, from Phase 3).
- **s (crypto):** percentile rank of `ret_63d` across the tradable coins at T.
- **c:** calibrated P(up | a barrier was hit) = P(label = +1 | label != 0, s) (D-059, superseding the
  P(label = +1) form: 84% of labels are 0, so that c stayed near the base rate and 2c-1 was never
  positive). Fitted with isotonic regression (`sklearn.isotonic`) on the decisive (label != 0) rows of the
  walk-forward training folds from the Phase 4 harness, per asset class; `min_train_rows` counts decisive
  rows; c is predicted for every test row, label-0 rows included. Each
  test block's c comes from the model fitted on the folds before it (out-of-fold, no lookahead). Before
  the first test block (2021-Q1) there's no c, so the backtest starts on 2021-01-04.
- No `p_up_std` → the disagreement breaker is inactive for the baseline. The asymmetric slot needs a
  news catalyst (Phase 8) → it never fires in EXP-001; the test covers it with synthetic inputs.

## 9. Backtester (`qt/rules/backtest.py`)
- Daily loop over XNYS sessions (crypto positions marked daily on their own 7-day bars, valued at each
  XNYS close). At each close T: build `EngineInput` from data released by T, `run_cycle`, then fill the
  orders at session T+1's daily-bar `vwap` (fallback open, logged) with Phase 4 costs
  (`validation.costs_bps_per_side`).
- Fractional quantities in the backtest **(default)**; whole vs fractional shares is the Phase 6 question,
  and EXP-001 reports how many orders would round to 0 whole shares at $10k.
- Window: 2021-01-04 → 2025-11-30 (walk-forward test range). The sealed holdout (from 2025-12-01) is
  never touched (`holdout` guard).
- Output (Phase 4 run report + additions): Sharpe, Sortino, MDD, turnover, IC of s (Newey-West t),
  cost stress 1×/2×/3×, the open-fill sensitivity, days in each mode, empty-slot days per tier, reason
  code counts, orders cut by the cap, and whole-share rounding losses. All of it goes to
  `experiments/EXP-001_momentum_baseline/`.

## 10. Tests
Every rule has a unit test on a hand-built `EngineInput`, with expected values worked by hand in the test:
- Modes: each trigger, the 10% floor, risk-off cuts (core untouched), the 5-day risk-off exit
- Tiers: each eligibility criterion, highest tier wins, one tier per ticker, Anchor 2-week replacement,
  empty Anchors stay in cash, short-history block, Supports regime/act-week cadence incl. a holiday Monday
- Sizing: formula, 1.5× cap → cash, vol-target k and its 0.5 floor, core never scaled
- Each hard constraint: clip vs reject, and the logged code
- Each exit row of the spec's table, hysteresis, the switching hurdle
- Bands: core band math (BTC 8.2–12.2%), Monday-only core trades, sleeve drift any day
- Opportunity payback: strength trim, natural exit held back, day-10 forced trim order, risk-off override
- Same session: model sell blocked, stop/breaker sell allowed
- Order cap: priority classes and tie-breaks, sells before buys
- Breakers: each of the five
- Post-trade check (step 10): a book that would breach the cash floor is rejected
- Reasons: every emitted code is in the enum
- Baseline: isotonic c uses training folds only (no-lookahead test with a planted future label)
- Backtest: a 3-asset toy with known prices reproduces hand-computed NAV, fills and costs

## 11. Exit gate (from MASTER_PLAN)
1. Every rule in §6 and the spec's rules section has a unit test (§10), and the suite is green.
2. **EXP-001 baseline** run on the Windows-rebuilt data: IC and Sharpe recorded in `EXPERIMENTS.md` with the
   report in `experiments/EXP-001_momentum_baseline/`.
3. A replay test: one cycle's `proposed_orders` rows regenerate bit-identically from the same inputs.

## 12. Build order
1. DB-free (can start now): `types`, `reasons`, `RulesCfg` + `rules.yaml`, then `modes`, `tiers`, `sizing`,
   `exits`, `constraints`, `breakers`, `engine`, with their tests.
2. `baseline.py` + `backtest.py` on synthetic data.
3. After the Phase 12 data rebuild and the Phase 4 labels backfill: EXP-001 on real data.
