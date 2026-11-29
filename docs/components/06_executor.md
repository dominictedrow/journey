# Component 06: Executor (Alpaca paper)

> Build spec for Phase 6. Written from Dom's answers in [`docs/interrogation/06_executor.md`](../interrogation/06_executor.md) (S15, 2026-11-29).
> Where this file and `docs/spec/system_spec_v2.md` disagree, this file wins. Decisions: D-061 (fractional), D-062 (this spec).
> Items marked **(default)** were not asked in the questioning. Claude picked them; Dom has to accept them before the build closes.

## 1. Purpose
Run the live daily paper cycle: turn the rules engine's `proposed_orders` into Alpaca paper orders, keep
every held position protected by a stop at the broker, account for every fill and its slippage, and keep
the DB's book in line with Alpaca's. The rules engine stays the only stage that decides an order. The
executor only prices, places, re-arms, sweeps and records.

Out of scope: the price transformer and its q70 limit (Phase 7), the LLM news_shock trigger (Phase 8),
the meta learner (Phase 10; until then the live score source is `MomentumBaseline`), and live trading
(Phase 11 gate plus Dom's explicit authorization).

## 2. Answers that change the spec
| Topic | Spec | Phase 6 rule | Q |
|---|---|---|---|
| Share type | — (D-003 open) | fractional shares; qty = notional / price, rounded down to Alpaca's 9 dp | 1 |
| Equity stops | broker GTC `stop` / `trailing_stop` | **DAY `stop` orders re-armed every session** at the pre-open cycle, for every held equity position. The executor computes trailing levels (Leaders, the Standards/Satellites trails) and replaces the stop. One code path | 2 |
| Crypto stops | stop_limit, executor trails (D-004) | GTC `stop_limit`, limit = stop − k_crypto × ATR (default k_crypto = 0.5, daily ATR(14)); the executor moves it each cycle; an unfilled triggered stop → market sell next cycle | 3 |
| Pre-open trigger | stress Δ > 1 **or** large news_shock on a held name | **stress Δ > 1 only** until Phase 8; then add news_shock_pct ≥ 0.95 on a held name | 4 |
| Uptime | — | the PC never sleeps on AC (Dom's setting); a missed or late cycle and any held position with no armed stop → ntfy alert | 5 |
| Reconciliation | reconcile first | **trust Alpaca**: sync the DB to Alpaca's positions, append a `risk_events` row `reconcile_diff` with the diff, log WARNING, carry on | 6 |
| Slippage report | weekly report | `reports/slippage/YYYY-Www.md`, weekly job; ntfy when realised slippage is above modeled cost by more than a threshold | 7 |
| Entry limit | q70 of the session low (price transformer) | **prior close − k × ATR** (buy) / **+ k × ATR** (sell), default k = 0.25, until Phase 7 swaps in q70 behind the same function | 8 |

Everything else follows the spec's "Execution layer" section: urgency by reason code, the 15:30 sweep,
crypto on the 09:45 clock with GTC entries cancelled after 24 h, fill accounting against decision and
arrival price, paper only.

## 3. The daily cycle (America/New_York, XNYS sessions; crypto also runs on these slots)
| Time (ET) | Job | Does |
|---|---|---|
| 18:30 (after `features_daily`) | `rules_daily` | reconcile → build `EngineInput` from live data (`InputBuilder` for one session + the live `Book` and `EngineState`) → `run_cycle` → write `proposed_orders` (status `proposed`) and the new `EngineState`. NO TRADE (zero rows, `BLOCK_STALE_FEED`) if a critical feed is stale |
| 09:00 | `exec_preopen` | reconcile → **re-arm DAY stops** for all held equities (cancel yesterday's leftovers first) and move the crypto stop_limits → **live stress (D-067):** live ^VIX from the Yahoo 1m chart (VIX3M stays the prior close), stress recomputed with only that sample replaced; redo the 18:30 decision from its stored pre-run snapshot with the live stress, and **keep it only if the mode changes** (new proposals supersede the old; state/positions are the re-run's). No VIX / bar > 30 min old / a fill since 18:30 → the 18:30 proposals stand (warn) |
| 09:45 | `exec_place` | reconcile → for each `proposed` row from the latest live run: price it (§4), check the breakers (single order > 10% NAV, limit > 5% from last trade → reject), submit → `orders` row. Sells go before buys (the engine's order is kept). After an entry fill, its stop is armed in the same cycle |
| 15:30 | `exec_sweep` | cancel unfilled equity entries (never chased); turn unfilled exits into marketable limits; write `portfolio_daily` |
| every 5 min, 09:30–16:00 | `exec_fills` (**default**) | poll the orders and activities endpoints for fills → update `orders`, `positions`; arm stops for new fills; take partials |
| every 5 min while XNYS is closed (24/7) | `exec_crypto` (D-067) | crypto positions only: book fills, arm/move stops, convert a triggered-unfilled stop_limit to a marketable sell, cancel crypto entries > 24 h; own watchdog (`crypto_watchdog_min` 20) |
| Sunday 18:00 | `slippage_weekly` | §7 report |

**Stops during open orders (D-067):** an open qt- sell leaves the stop on the shares it isn't selling (a
full exit has no stop; the sell is the protection). Alpaca's wash-trade rule rejects any buy while a sell
stop rests, so an open buy on a held name has no stop and is cancelled after `entry_max_open_min` (15),
then the stop is re-armed.

The 09:00 stops are DAY orders queued before the open, so they are live from 09:30. Between 16:00 and
the next 09:30 equities have no broker stop. That's accepted: a GTC stop would also only trigger at the
open. Crypto stop_limits are GTC and rest 24/7.

## 4. Pricing (`execution/pricing.py`)
| Reason class | Order | Price |
|---|---|---|
| Stops, breaker exits, risk-off exits (`STOP_HARD`, `STOP_TRAIL`, `RISK_BREAKER_DD10/20`, `RISK_OFF`, `RISK_VOL_TARGET`) | marketable limit, DAY (crypto: GTC, IOC fallback) | buy: ask × (1 + `marketable_pct`), sell: bid × (1 − `marketable_pct`); `marketable_pct` = 0.001 |
| New entries, adds, rebalances, time/signal exits | limit, DAY (crypto: GTC, cancelled after 24 h) | `entry_limit(side, prior_close, atr)`: buy = prior_close − k·ATR, sell = prior_close + k·ATR, k = `entry_limit_atr` (0.25). Phase 7 replaces only this function |
| Stop orders | equity `stop` DAY; crypto `stop_limit` GTC | stop price from `stop_level(pos, cfg)` (§5); crypto limit = stop − `crypto_stop_limit_atr` × ATR (0.5) |

Prices round to the tick (equities: $0.01 at ≥ $1, $0.0001 below; crypto: Alpaca's `price_increment`).
Quantity is fractional: notional ÷ limit price, rounded down to `qty_decimals` (9). An order below
Alpaca's $1 minimum notional is dropped with `BLOCK_MIN_TRADE`.

## 5. Stop levels (`execution/stops.py`)
`stop_level(pos, cfg) -> float | None` reads the same `configs/rules.yaml` `exits` rows as
`rules/exits.check_exit`, but returns the price that would trigger instead of a signal:
- Leaders: peak × (1 − `trail_from_peak_pct`).
- Standards: entry − `stop_atr`·ATR, raised to peak − `trail_atr`·ATR once the trail is armed.
- Satellites / asymmetric: entry − `stop_atr`·ATR; after the partial, peak − `trail_atr`·ATR. The +3 ATR
  partial is **not** a resting order: Alpaca reserves the position's qty for open sell orders, so a full stop
  plus a partial limit would oversell and be rejected. The partial is taken like the backtest does it, by the
  engine's close-based `STOP_PARTIAL` proposal at the next 09:45 (S15 change to a default).
- Any planned sell (exit, partial, trim) cancels that symbol's stop first, then re-arms the stop for the
  remaining qty once the sell fills or is swept.
- Tier `unknown` (a position Alpaca holds that the DB didn't know): entry − `unknown_position_stop_atr`·ATR.
- Crypto risk: entry − `stop_atr`·ATR.
- Protected tiers (anchors, supports, crypto core): `None`, no stop.
- A stop is never lowered: `max(previous, new)` (**default**).

One test pins `stop_level` to `check_exit`: for random positions, `check_exit(pos, p)` returns a stop
reason exactly when `p <= stop_level(pos)`.

**Known difference vs EXP-001:** the backtest checks stops on closes, while broker stops fire
intraday. The weekly report counts stop fills, so the gap can be measured.

## 6. State, reconciliation and the DB
Migration **012_executor.sql**:
- `positions` + `entry_price`, `entry_atr`, `entry_date`, `sessions_held`, `days_held`, `partial_taken`,
  `low_c_runs`, `ticker`, `asset_class` (the `rules.types.Position` fields). It's a state table, not raw, so
  rows update in place. Every change also appends a `risk_events` row (`position_change`), so history is
  kept.
- `engine_state` (append-only): `session date, run_id, state jsonb`. The live cycle loads the newest row.
- `orders` + `client_order_id text unique` (= `qt-<proposed_id>-<kind>-<n>`, so a resubmit is
  idempotent), `kind` (`entry|exit|stop|partial|sweep`), `order_type`, `tif`, `stop_price`,
  `decision_price` (prior close), `arrival_price` (mid at submission), `filled_at`, `run_id`.
- `fills` (append-only): `alpaca_activity_id unique, order_id, ts, qty, price`.

**Reconcile** (`execution/reconcile.py`), at the start of every job: fetch Alpaca positions, open
orders and account. For each asset where qty differs by > `qty_tolerance` (1e-6), or that exists on only
one side, Alpaca wins: upsert or delete `positions`, append `risk_events(reconcile_diff, {db, alpaca})`,
and log WARNING. A position Alpaca holds that the DB doesn't know gets tier `unknown` and a
conservative stop (entry − 2.5·ATR, **default**), and an ntfy alert. Open orders that the DB doesn't know
are logged, not cancelled.

**Paper guard:** a new `execution/broker.py` trading client reuses the existing `ALPACA_PAPER_BASE_URL`
constant and the `PK` key check. It also refuses an account whose `account_number` doesn't start with
`PA`. There is no URL parameter, so live trading can't be reached from config.

## 7. Fill accounting and the weekly report (`execution/report.py`)
- Per fill: `slippage_decision_bps` = side · (fill − prior close) / prior close · 1e4, and the same
  against `arrival_price`. Stored on `orders` (the size-weighted average across the order's fills).
- `reports/slippage/YYYY-Www.md`: a table by asset class × order kind (count, fill rate, mean and p90 bps
  vs decision and arrival, the modeled cost `costs_bps_per_side` from `configs/validation.yaml`), the 10 worst fills, the
  entry fill rate (target ~70%, Q8), stop fills vs close-based stop hits, and the week's
  `reconcile_diff` events.
- ntfy `warn` if mean realised slippage minus modeled cost > `slippage_alert_bps` (10, **default**) for
  any class with at least `min_fills` (5).

## 8. Alerts and failure handling
- **Missed cycle:** each job writes the heartbeat; the scheduler watchdog alerts if `exec_preopen`,
  `exec_place` or `exec_sweep` hasn't finished `ok` within `late_after_min` (15) of its slot.
- **Unarmed stop:** after `exec_preopen` and after each fill poll, any held non-protected position with
  no live stop at Alpaca → ntfy `critical`, and one retry.
- **Broker errors:** submit is retried with the same `client_order_id` (idempotent). A 4xx reject is
  logged to `orders` with status `rejected` and not retried. 5xx/timeouts use the existing `HttpClient`
  backoff.
- **Stale feed:** `rules_daily` writes no proposals (NO TRADE). The executor still re-arms stops.
- **Breakers** (`NAV −3%`, drawdown 10%/20%) stay in the engine. The executor only enforces the per-order
  ones (> 10% NAV, limit > 5% from last).

## 9. Config (`configs/execution.yaml`, new)
```yaml
schedule_et: {preopen: "09:00", place: "09:45", sweep: "15:30", rules: "18:30", fills_every_min: 5,
              crypto_every_min: 5}
crypto_watchdog_min: 20          # D-067
entry_max_open_min: 15           # D-067
preopen_vix: {url: <yahoo 1m chart>, max_age_min: 30}   # D-067; replaces rerun_stress_delta
entry_limit_atr: 0.25            # Q8, until the Phase 7 q70
marketable_pct: 0.001
crypto_stop_limit_atr: 0.5       # Q3
crypto_entry_cancel_hours: 24
qty_decimals: 9
min_notional_usd: 1.0
max_order_nav_frac: 0.10
max_limit_dev_from_last: 0.05
qty_tolerance: 1.0e-6
unknown_position_stop_atr: 2.5   # default
late_after_min: 15
max_quote_age_sec: 120           # D-067: older equity quote = no quote
cancel_wait_tries: 20            # + cancel_wait_pause_sec 0.5, first_fill_lookback_days 7, fill_overlap_min 1
report: {slippage_alert_bps: 10, min_fills: 5, worst_n: 10, dir: reports/slippage}
```

## 10. Module layout (`src/qt/execution/`)
| File | Content |
|---|---|
| `broker.py` | paper trading client: account, positions, orders (submit/replace/cancel by `client_order_id`), activities, latest quote; paper guard |
| `pricing.py` | `entry_limit`, `marketable_limit`, tick rounding, fractional qty |
| `stops.py` | `stop_level`, `partial_level`, re-arm plan (cancel + place set) |
| `reconcile.py` | Alpaca vs DB diff and sync |
| `book.py` | load/save the live `Book` and `EngineState`; `positions` ↔ `rules.types.Position` |
| `cycle.py` | the five jobs in §3 as functions `(settings, connect, broker, now) -> Outcome` |
| `report.py` | slippage report |
The jobs are registered in `orchestrator/scheduler.py` as session jobs (XNYS only; crypto rides along).

## 11. Tests
1. Paper guard: a non-`PK` key, a non-`PA` account, or any attempt to set a base URL raises.
2. `stop_level` ↔ `check_exit` property test (§5); a stop is never lowered.
3. Pricing: entry limit, marketable limit, tick rounding, fractional qty, the $1 minimum, the 10%-NAV and
   5%-from-last rejects.
4. Reconcile: a missing, an extra and a changed position each sync to Alpaca and append one
   `reconcile_diff`.
5. Re-arm: given held positions and yesterday's dead DAY stops, the plan arms exactly one stop per
   non-protected position (crypto: replace, not duplicate).
6. Idempotency: running `exec_place` twice submits each `client_order_id` once.
7. The 15:30 sweep cancels entries and converts exits; it never touches stops.
8. Stale feed → no proposals, but stops are still re-armed.
9. A full simulated day against a fake broker (recorded JSON fixtures): 18:30 → 09:00 → 09:45 → fills →
   15:30, checking `orders`, `fills`, `positions` and `portfolio_daily`.
10. Live smoke test (marked, run by hand): one $1 fractional SPY buy + its DAY stop + cancel on the paper
    account.

## 12. Exit gate (MASTER_PLAN Phase 6)
1. All tests above pass; ruff clean.
2. Dom has reset the paper account to $10k (open item).
3. **The full daily paper cycle runs end to end, unattended, for 10 consecutive XNYS sessions:** every
   job `ok`, zero unarmed-stop alerts left unresolved, every fill accounted for, and the reconcile diff
   empty on at least 8 of the 10 days (each diff explained in the handoff).
4. Two weekly slippage reports written.

## 13. Build order
1. Migration 012, `configs/execution.yaml` and its config model, `broker.py` with the paper guard and fake broker.
2. `pricing.py`, `stops.py` (+ the property test), `book.py`, `reconcile.py`.
3. `cycle.py` jobs + scheduler registration; the simulated-day test.
4. `report.py`; live smoke test; start the 2-week run.
