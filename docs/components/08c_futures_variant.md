# Component 08c: Futures variant (MNQ + MES)

> Build spec from `docs/interrogation/08c_futures_variant.md` (Dom, 2026-12-01; D-074, D-076).
> **Build order:** after Phase 10 (it needs the vote models and the meta learner). Steps 1–2 (data + labels) may
> start after Phase 9a so label history is ready. Hard rules apply unchanged (PIT, append-only raw, walk-forward
> only, config numbers, paper only, NO TRADE on stale feeds).

## 1. What it is
A second output layer on the same pipeline. It uses the same collectors, features, news models, vote-model trunks
and meta learner as the main pipeline. It doesn't allocate a portfolio. Each session it outputs one of
**short / flat / long** for each of two micro futures, **MNQ** (Nasdaq-100, $2/pt) and **MES** (S&P 500, $5/pt),
1 contract when in. It's filled by an **in-house simulated futures book**, not a broker: Alpaca has no futures.
It runs beside the main pipeline and never touches the Alpaca account.

## 2. Config (`configs/futures.yaml`, new)
```yaml
futures:
  enabled: false                 # on only after the exit gate
  contracts:
    MNQ: {yf: "NQ=F", multiplier: 2.0, tick: 0.25}
    MES: {yf: "ES=F", multiplier: 5.0, tick: 0.25}
  hold_mode: intraday            # intraday | overnight (the EXP)
  intraday: {decide_et: "09:00", enter_et: "09:30", flat_et: "15:59"}
  overnight: {decide_et: "18:30"}   # hold to the next decision
  roll_days_before_expiry: 8     # 3rd-Friday quarterly expiry
  max_contracts: 1               # per symbol
  stop_atr_k: 2.0                # protective stop, k × ATR(14, daily) from entry
  daily_loss_stop_pct: 2.0       # % of book equity; flattens + blocks entries until the next session
  label: {band_sigma: 0.25}      # flat band, in units of the 20-day σ of the horizon return
  costs: {fee_per_side: 0.62, slippage_ticks: 1}
  book_start_equity: 10000
```
The numbers above are starting values. Changing one needs a DECISIONS entry, as with every other config.

## 3. Data
- **Daily:** add `ES=F` to `configs/collect.yaml` next to the existing `NQ=F` (yfinance, `futures_fx` rule). Daily
  history backfills from 2000, so nothing needs to start early.
- **1-min bars** (for live stop checks only): yfinance `interval=1m`, fetched each session for the two contracts,
  appended to raw. History is only ~7 days, so backtests use daily OHLC (see §5).
- **Roll calendar:** computed, not fetched. Quarterly (H/M/U/Z) 3rd-Friday expiries; roll date = expiry −
  `roll_days_before_expiry` sessions (XNYS calendar).
- **Continuous series:** yfinance `=F` is a spliced front month. We back-adjust it at our roll dates by the
  splice gap so no return crosses a roll. This is a feature version of its own; raw stays untouched.

## 4. Labels
- **Intraday (default):** r = open(09:30) → close(16:00) on the back-adjusted series.
  Label = +1 if r > `band_sigma` × σ20, −1 if r < −`band_sigma` × σ20, else 0.
  Claude's note: with daily bars only, the intraday triple barrier collapses to its vertical barrier (the close),
  so this is the band rule. A true intra-session triple barrier needs intraday history we don't have.
- **Overnight (EXP):** horizon = decision to next decision (close → close). Same band rule; or the Phase 4
  triple-barrier with the main pipeline's params, on daily bars.
- `known_at` = the horizon's end. The no-lookahead test covers both modes.

## 5. Models
- The vote models (9a/9b) and the meta learner (10a) each get a **futures head**: 3-class softmax (short/flat/long)
  over a shared trunk, with the same inputs as the main heads plus a contract embedding (MNQ vs MES).
- Training: walk-forward with purge + embargo; the meta trains on OOF futures-head votes only.
- Decision: argmax of the calibrated meta probabilities. Flat wins ties.

## 6. Simulated book (`src/qt/futures/`)
- `sim.py`: `FuturesBook` (positions, cash, realized/unrealized P&L in $ via `multiplier`).
  - Fills at the next 1-min bar open after the order time ± `slippage_ticks`, plus `fee_per_side`.
  - Backtest fills use the daily open/close.
  - Protective stop: live checks each 1-min bar's low/high. The backtest assumes a stop hit whenever the day's
    low/high crosses it, filled at the stop ∓ slippage (worst case, and the stop is taken before the close).
  - Daily loss stop: flatten when the book equity drops more than `daily_loss_stop_pct` from the session start.
- Gates carried over: NO TRADE on stale critical feeds, the breakers and the stress score. A short **is** allowed
  in risk-off.
- **Tables (migration):** `fut_orders`, `fut_fills` (insert-only + trigger), `fut_positions`, `fut_daily`
  (equity, P&L, exposure). Tagged with `run_id` like the main tables.
- **Jobs:** intraday mode runs `fut_decide` 09:00, `fut_enter` 09:30, a 1-min `fut_watch` (stops, loss stop)
  while open, and `fut_flat` 15:59. Overnight mode runs `fut_decide` + entry at 18:30, and `fut_watch` follows
  the futures session.

## 7. Tests
1. Roll calendar: expiries and roll dates for 2020–2027 against a hand list.
2. Back-adjust: no return crosses a roll; a fixture splice gap is removed exactly.
3. Labels: the band rule on hand cases; no-lookahead for both hold modes.
4. Sim: P&L in $ for long and short on both contracts; fees and slippage; the stop fills worst-case; the daily loss
   stop flattens and blocks; max 1 contract can't be exceeded; NO TRADE on a stale feed.
5. The intraday mode is always flat by `flat_et`.
6. A full simulated day (fixture bars) for each hold mode.

## 8. Exit gate
- OOS (walk-forward) Sharpe after 1× costs beats **buy-and-hold MES/MNQ over the same exposure window**
  (intraday: open→close every session; overnight: held throughout), for each mode.
- The main pipeline's Sharpe over the same window is reported beside it (informational).
- 10 sessions of the live sim run unattended. Then Dom scores.
- EXP (pre-registered): intraday vs overnight hold.

## 9. Out of scope
A real broker (IBKR is reconsidered before any go-live), full-size contracts, sizing beyond 1 contract, other
contracts.
