# EXP-001 results: momentum baseline through the rules engine

Design: [design.md](design.md) (pre-registered in `d2d302d`, before any run).

## Run
- **Run id:** `20261128T2031Z-exp001-3d2e` (artifacts in that folder: `results.json`, `nav.csv`, `fills.csv`)
- **Code:** git `fbeaf56` (clean tree), `python scripts/exp001.py`
- **Data:** the Windows-rebuilt DB (D-047), features v1 (`comp_value` v4), `triple_barrier` labels v1. SHY/GLD/DBC/VTI were backfilled 2026-11-28 (D-059).
- **Window:** 2021-01-04 → 2025-11-28, 1,233 XNYS sessions. The holdout (from 2025-12-01) is never read.
- **Wall time:** about 2 min of data preload plus about 100 s per variant. Hardware: Intel 16-thread desktop, Windows 11.

## Numbers
Starting NAV is $10,000, with fractional quantities.

| Variant | Sharpe | Sortino | Max DD | Turnover/yr |
|---|---|---|---|---|
| **VWAP fills, 1× costs (primary)** | **0.67** | 0.96 | 26.6% | 0.96 |
| VWAP fills, 2× costs | 0.65 | 0.93 | 27.0% | 0.96 |
| VWAP fills, 3× costs | 0.63 | 0.90 | 27.5% | 0.97 |
| Open fills, 1× costs | 0.69 | 0.99 | 26.3% | 0.96 |
| *Context: SPY buy-and-hold* | *0.82* | | | |
| *Context: BTC buy-and-hold* | *0.65* | | | |

- **Annualized return (primary):** 8.3%, with 13.1% annualized volatility.
- **NAV at each year end (primary):**

  | Year end | NAV |
  |---|---|
  | 2021 | $12,954 |
  | 2022 | $10,100 |
  | 2023 | $11,729 |
  | 2024 | $14,224 |
  | 2025-11 | $14,766 |

**Rank IC of s** against the triple-barrier excess return, with the Newey-West t:

| Class | Mean IC | NW t | Days |
|---|---|---|---|
| Equity | +0.001 | +0.10 | 1,233 |
| Crypto | −0.005 | −0.31 | 1,729 |

**Calibration of c:** ECE 0.004 out of fold. Per D-059, it is measured on rows where a barrier was hit.

**Engine behaviour (primary run):**
- **Days in each mode:** Normal 1,042, Risk-off 176, Opportunity 15.
- **Orders:**
  - Core: 22 ENTRY_CORE, 13 Supports switches, 354 sleeve and 15 core-band rebalances.
  - Active and other: 4 ENTRY_TIER, 21 ENTRY_OPPORTUNITY, 9 EXIT_TIME, 10 RISK_VOL_TARGET, 1 STOP_HARD, 1 RISK_OFF.
- **Blocked:** 1,802 min-trade, 42 same-session, 27 liquidity, 11 single-name cap, 1 sanity clip.
- **Other counts:** 0 orders cut by the 8-order cap, 0 fallback fills, 0 cash-short buys, 1 delisting liquidation.
- **Cash:** at least 44.9% of NAV after every cycle; no cash-floor breaches.
- **Whole shares:** 174 buys would round to 0 whole shares at $10k. The fractional notional lost to flooring, summed over every buy, is $13.6k; it is inflated by the many small sleeve rebalances.

## Sanity checks (the decision rule)
| Check | Result |
|---|---|
| Replay bit-identical (first 20 sessions, twice) | pass |
| Holdout never read | pass. Since review finding R2-3, the loaders also filter at the query. |
| c ECE ≤ 0.05 | pass (0.004) |
| No unexplained engine anomalies | pass after two fixes found by this run. Both are now regression-tested (see Caveats). |

## Verdict: **RETAIN** as the bar
This is the bar for every later model, using the same engine, window and costs:
- **Sharpe 0.67 after 1× costs**
- **max drawdown 26.6%**
- **rank IC ≈ 0**

## What changes because of this
- **Momentum carries no information about which barrier is hit.** The out-of-fold isotonic c is flat, about 0.47 for every equity in every quarter. It never reaches the Standards bar (0.62), so the active equity tiers almost never fire. The baseline is in effect the **core sleeves alone**: Supports, crypto core and the Opportunity extras. They hold 45% or more in cash.
- **That 45%+ cash is the room a real scorer has to earn.** A model only needs to beat this result. A model whose c clears the tier bars on real signal will deploy that cash. A model that deploys it without signal will show up as worse IC and a worse Sharpe here.
- **Costs barely matter at this turnover.** 3× costs take 0.04 off the Sharpe. The open-fill sensitivity is within noise of VWAP.

## Caveats
- **Survivorship:** tradability and sector come from today's asset snapshot, not from history (accepted in Round 2).
- **Splits:** market cap uses the raw close times the shares from the last filing, so it is wrong for a few weeks after a split. It only affects the Anchor size screen (accepted in Round 2).
- **No PIT weekly universe:** `universe_weekly` is empty, so the universe is the S&P 500 membership at each T plus all ETFs and coins.
- **Crypto history:** crypto bars start 2021-01-01, so coins enter only once their features have enough history (about 2021-Q2).
- **Crypto price timing:** crypto is marked at the previous UTC-day close (about 22 h old at T) and fills on the next UTC day's bar. This smooths NAV slightly (review finding R2-5).
- **Two engine fixes during the run, both regression-tested** (`fbeaf56`):
  - an Opportunity-only entry had no tier, which crashed the run;
  - a re-entered Opportunity day 1 emitted one sell labelled as an entry; the label is now fixed and the numbers did not change.
- **D-058 engine choices** are provisional, and **D-059** changed the definition of c before this run.
- **Fundamental coverage is partial:** quality rank about 62% and FCF margin about 74% of equities. Missing data means a name does not qualify, which shrinks the Anchor pool.

## Human score (Dom, 2026-11-29): **Accept with very few notes** (D-061)
| Question | Answer |
|---|---|
| 1. Is this the bar? | Yes, and **models must also beat SPY buy-and-hold** (Sharpe 0.82) to go live |
| 2. Are the numbers believable? | Yes. The 2022 drawdown is plausible |
| 3. Are the caveats acceptable? | Yes, none stand out |
| 4. Fractional vs whole shares | **Fractional** (D-003 answered); this bar stays valid, no EXP-001b |
| 5. Do the c bars stay at 0.62–0.75? | Yes |

## EXP-001b (2026-11-29): re-run after D-064
D-064 exempts the protected core (anchors, supports, crypto core) from the redundancy check and the ADV cap.
Same script, data and window; run `20261129T0508Z-exp001-b4eb` (EXP-001 was `20261128T2031Z-exp001-3d2e`).

| Variant | EXP-001 Sharpe | EXP-001b Sharpe | MDD (b) |
|---|---|---|---|
| VWAP 1× costs | 0.673 | **0.693** | 26.6% |
| VWAP 2× | 0.653 | 0.673 | 27.0% |
| VWAP 3× | 0.634 | 0.654 | 27.5% |
| Open 1× | 0.690 | 0.689 | 26.3% |

- Context: SPY buy-and-hold 0.82, BTC buy-and-hold 0.65 (unchanged).
- IC, calibration (ECE 0.004) and every sanity check are unchanged: replay bit-identical, holdout untouched, no cash-floor breaches.
- The gain is small (+0.02 Sharpe). Which of the two exemptions drives it was not split out; at the backtest's $10k NAV the ADV cap binds far less than at the live $97k.
- **Still whole shares:** the backtest rounds to whole shares (≈180 zero-share buys; `rounding_loss_usd` ≈ $13k over the run, as the script reports it), while live trades fractional (D-061). A fractional-share backtest variant would match live better. Proposed as a follow-up, not run.
- **Human score (Dom, 2026-11-29): accepted. EXP-001b replaces EXP-001 as the bar** (Sharpe 0.69 after 1× costs; D-065). Models must still also beat SPY buy-and-hold (0.82, D-061).
