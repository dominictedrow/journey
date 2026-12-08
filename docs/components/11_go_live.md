# Component 11: Go-Live Gate, Live Switch & Kill Switch

> Build spec from `docs/interrogation/11_go_live.md` (Q1–Q4, answered by Dom 2026-12-07) and **D-091**.
> Sources: `docs/spec/` (Validation · go-live gate), `docs/components/05_rules_engine.md` (D-052, D-059), `docs/components/06_executor.md` (D-062, D-067).
> **Paper trading remains the hard default until Dom explicitly passes the gate and flips the live switch.**

---

## 1. Purpose
Provide the **hard gate, broker-agnostic live switch, and CLI kill switch** that govern moving the pipeline from paper trading to real capital:
1. **Go-Live Gate (`qt.go_live.gate`):** Evaluates the 3-month paper-trading run against both the spec's statistical checks and Dom's weekly-performance / S&P 500 downside-resilience criteria, outputting an auditable JSON + Markdown scorecard.
2. **Broker-Agnostic Live Switch (`qt.go_live.switch` + `qt.execution.broker.Broker` protocol):** Keeps `PaperBroker` (Alpaca paper `PK`/`PA`) sealed for paper mode while defining a broker-agnostic `Broker` protocol and live-mode activation flow (config flag + separate live brokerage credentials in `.env` + explicit manual confirmation — never automatic).
3. **CLI Kill Switch & Lightweight Resume (`qt.go_live.kill`):** Gives Dom a one-command CLI halt (`cancel_open` default, optional `--flatten`) persisted in `engine_state` + `risk_events`, and a lightweight Dom-controlled CLI resume (`--resume`) with zero bureaucratic hoops.

---

## 2. Answers That Refine the Spec (D-091)
| Topic | Spec said | Now |
|---|---|---|
| Capital & ramp (Q1) | Live capital + fixed ramp schedule | Start live at **\$10,000** (matching the paper account). **No fixed ramp schedule locked in yet** — ramp is discretionary after reviewing the 3-month paper run and final model suite. Target framing on scorecard: ~30%/yr hands-off baseline vs ~30% in 2 months aggressive stretch target. Config supports optional `capital_cap_usd` and future ramp tiers when enabled. |
| Who flips the switch & how (Q2) | Config flag + live key + confirmation | **Only Dom**, via a config flag (`go_live.enabled: true` + `--profile live`) combined with separate live brokerage API keys in `.env` and an explicit interactive confirmation step (never automatic). **Broker-agnostic:** live mode may use a brokerage other than Alpaca Markets, so credential loading, account verification, and order routing live behind a `Broker` protocol (`go_live.broker: <adapter>`), not hard-coded to Alpaca `AK` prefixes. |
| Kill switch & reset (Q3) | Kill switch + manual-reset procedure | **CLI kill switch** (`python -m qt.go_live.kill`) that immediately persists `halted = true` in DB (`engine_state`), cancels open orders (with optional `--flatten` to liquidate to cash), and blocks new orders across all scheduled jobs. **Lightweight manual reset:** Dom simply chooses when to resume via `python -m qt.go_live.kill --resume --reason "..."` (logged to `risk_events` + `engine_state`). |
| Extra go-live criteria (Q4) | 3 months paper, drawdown `< 1.5×` backtest worst, IC within `1 SE` | Add: (1) **No weekly bleed** at the end of 3 months (positive cumulative paper return, non-negative trailing weekly P&L / average weekly return, and weekly win rate above threshold); (2) **S&P 500 downside resilience** — explicit scorecard metrics for excess return vs `SPY` overall and specifically during `SPY` down weeks/periods (outperforming while S&P 500 falls is highlighted as a primary green-light signal). |

---

## 3. Go-Live Gate & Scorecard (`src/qt/go_live/gate.py`)

### 3.1 Hard Pass Criteria (all config-driven under `go_live.gate`)
1. **Paper trading duration:** at least `min_paper_days: 90` calendar days (or `min_trading_days: 63` NYSE sessions) in `portfolio_daily` under the paper profile with continuous run history.
2. **Drawdown bound:** realized paper max drawdown `<= max_dd_ratio * backtest_worst_dd` (`max_dd_ratio: 1.5`), where `backtest_worst_dd` is read from the active model's OOS validation metrics (or explicit baseline config).
3. **IC consistency:** realized paper rank IC (from `meta_scores` vs realized forward returns) within `max_ic_se: 1.0` standard error of backtest OOS IC (`realized_ic >= backtest_ic - max_ic_se * se_ic`).
4. **No weekly losing trend (Q4):**
   - Cumulative paper return over the evaluation window `> 0.0` (`min_cum_return: 0.0`).
   - Mean weekly return `>= 0.0` and trailing `trailing_weeks: 4` net return `>= 0.0` (not losing on a weekly basis entering go-live).
   - Positive-week fraction `>= min_positive_week_frac: 0.50` (configurable).

### 3.2 Scorecard & S&P 500 Downside Resilience (Q1, Q4)
In addition to pass/fail checks, the gate report writes an auditable scorecard (`reports/go_live/<YYYY-MM-DD>.md` + `.json`) showing:
- **S&P 500 (`SPY`) benchmark comparison:**
  - Total paper return vs `SPY` over the exact same window (`excess_return_vs_spy`).
  - **Down-week alpha:** average and cumulative portfolio return vs `SPY` restricted to weeks where `SPY` return `< 0` (`down_week_excess_return`, `down_week_win_rate`, `down_capture_ratio`).
  - Highlighted **`downside_resilience_badge`** (`STRONG` when `down_week_excess_return >= down_market_alpha_strong_bps / 10_000` and portfolio is flat/positive during SPY down weeks).
- **Target pacing reference (Q1, informational):** annualized pace vs the **30%/yr** hands-off reference and 2-month pace vs the **30%/2mo** aggressive stretch goal.
- **Operational hygiene (informational / soft warnings):** count of failed `rules_daily` / `exec_*` runs, reconciliation breaks, and realized vs `q70` slippage bps.

### 3.3 Interface
```python
@dataclass(frozen=True)
class GateCheck:
    name: str
    passed: bool
    observed: float | None
    threshold: float | None
    detail: str

@dataclass(frozen=True)
class GateReport:
    asof: date
    passed: bool
    checks: tuple[GateCheck, ...]
    spy_comparison: dict[str, float | None]
    target_pacing: dict[str, float | None]
    ops_summary: dict[str, int | float]

def evaluate_gate(conn: psycopg.Connection, settings: Settings, asof: date | None = None) -> GateReport: ...
```
CLI: `python -m qt.go_live.gate [--asof YYYY-MM-DD] [--write-report]` (exits `0` on PASS, `1` on FAIL).

---

## 4. Broker-Agnostic Interface & Live Switch (`src/qt/execution/broker.py`, `src/qt/go_live/switch.py`)

### 4.1 `Broker` Protocol (Q2)
Extract a structural `Protocol` (`Broker`) matching the existing `PaperBroker` surface:
- `verify_mode(expected: Literal["paper", "live"]) -> dict[str, Any]`
- `account() -> dict[str, Any]`
- `positions() -> list[dict[str, Any]]`
- `open_orders() -> list[dict[str, Any]]`
- `orders(after: datetime | None, status: str = "all") -> list[dict[str, Any]]`
- `order_by_client_id(cid: str) -> dict[str, Any] | None`
- `submit(*, symbol, side, qty, type, tif, limit_price=None, stop_price=None, client_order_id) -> dict[str, Any]`
- `cancel(broker_order_id: str) -> None`
- `cancel_all() -> int`

Factory: `make_broker(settings: Settings, http: HttpClient) -> Broker`:
- When `profile == "paper"`: **always** returns `PaperBroker.connect_checked(...)` (Alpaca paper URL constant + `PK` key + `PA` account check — unchanged, impossible to accidentally hit live).
- When `profile == "live"`:
  1. Refuses unless `go_live.enabled` is `true` in config **and** `LIVE_TRADING_CONFIRMED=yes` (or DB live-activation token written by Dom's interactive confirmation CLI) is present.
  2. Refuses if `engine_state` indicates `halted = true`.
  3. Dispatches on `go_live.broker` (registry of named adapters, e.g., `"alpaca_live"`, `"ibkr"`, `"tradier"`, etc. — starting with a stub/adapter registry so whichever brokerage Dom chooses after 3 months plugs in cleanly without touching rules or execution).
  4. Reads live credentials exclusively from dedicated live `.env` variables (`LIVE_BROKER_API_KEY`, `LIVE_BROKER_API_SECRET`, `LIVE_BROKER_BASE_URL`, never reusing `ALPACA_API_KEY_ID`).
  5. Enforces `go_live.initial_capital_usd` (`10000.0`) cap against reported live account buying power / allocation so sizing never exceeds the configured live capital ceiling.

### 4.2 Interactive Confirmation CLI (`python -m qt.go_live.switch`)
- `python -m qt.go_live.switch --enable`:
  1. Runs `evaluate_gate(...)` and prints the full scorecard. If any hard check fails, refuses unless Dom explicitly passes `--override-gate --reason "..."` (logged permanently to `risk_events`).
  2. Verifies live `.env` credentials are present and distinct from paper credentials.
  3. Prompts Dom to type an explicit confirmation phrase (e.g., `ENABLE LIVE 10000`) interactively from stdin (refuses non-TTY).
  4. Records the live activation event in `engine_state` + `risk_events` (`event_type = 'live_enabled'`).
- `python -m qt.go_live.switch --disable`: immediately reverts `engine_state` back to paper-only mode and logs `live_disabled`.

---

## 5. CLI Kill Switch & Lightweight Resume (`src/qt/go_live/kill.py`)

### 5.1 Halt Flow (`python -m qt.go_live.kill`)
- Flags:
  - `--reason "..."` (optional, default `"manual_cli_halt"`)
  - `--flatten` (optional; default is **cancel open orders only**, keeping existing positions untouched unless `--flatten` is explicitly passed)
  - `--no-cancel` (optional; persist halt flag only without touching broker)
- Actions (idempotent, works in both `paper` and `live` profiles):
  1. Immediately sets `halted = true`, `halt_reason`, `halted_at = now()` in `engine_state` and commits **first** so concurrent scheduler jobs stop immediately.
  2. Logs an immutable row in `risk_events` (`event_type = 'kill_switch_triggered'`, payload with profile, reason, cancel/flatten flags).
  3. Unless `--no-cancel`, cancels all open orders via the active `Broker` and logs count canceled.
  4. If `--flatten`, submits market/IOC closing orders for all non-zero positions via the active `Broker` and logs each close order.
  5. Emits a high-priority alert via `qt.common.alerts`.

### 5.2 Enforcement in Execution Cycle
- Every order-placing job (`exec_place`, `exec_sweep`, `exec_crypto`, `exec_preopen`) checks `is_halted(conn)` at entry and immediately before `broker.submit(...)`. If halted, logs `execution_skipped_halted` and submits **zero** orders.
- Read-only jobs (`collect_*`, `features`, `labels_daily`, `exec_fills`, `backup`) continue running normally so data and audit history never have gaps during a halt.

### 5.3 Lightweight Manual Resume (Q3)
- `python -m qt.go_live.kill --resume [--reason "..."]`:
  - Clears `halted = false` in `engine_state`, logs `kill_switch_resumed` to `risk_events`, prints current open positions & cash summary, and exits `0`.
  - No multi-stage lockouts or mandatory cooldowns — Dom decides when to resume.

---

## 6. Config Keys (`configs/base.yaml` → `GoLiveCfg` in `src/qt/common/config.py`)
```yaml
go_live:
  enabled: false                    # hard off by default; Dom flips to true only for live
  broker: "unconfigured"            # adapter name (e.g. "alpaca_live", "ibkr", ...)
  initial_capital_usd: 10000.0      # Q1: matches $10k paper account
  max_capital_usd: 10000.0          # hard cap on live notional allocation until Dom raises it
  ramp_schedule: []                 # Q1: empty until post-3-month paper review (discretionary)
  targets:
    hands_off_annual_return: 0.30   # Q1: informational reference (30%/yr)
    aggressive_two_month_return: 0.30  # Q1: stretch reference (30% in 2 months)
  gate:
    min_paper_days: 90
    min_trading_days: 63
    max_dd_ratio: 1.5               # realized DD <= 1.5x backtest worst DD
    max_ic_se: 1.0                  # realized IC >= backtest IC - 1.0 * SE
    min_cum_return: 0.0             # Q4: net positive after 3 months
    min_mean_weekly_return: 0.0     # Q4: not losing on a weekly basis
    trailing_weeks: 4               # Q4: trailing 4-week P&L >= 0
    min_positive_week_frac: 0.50
    benchmark_symbol: "SPY"         # Q4: S&P 500 benchmark for downside resilience
    down_market_alpha_strong_bps: 200  # highlight badge when outperforming SPY in down weeks
  kill_switch:
    default_cancel_open: true
    default_flatten: false
```

`.env` (live credentials, **separate from paper keys**, never committed):
```dotenv
LIVE_BROKER_API_KEY=
LIVE_BROKER_API_SECRET=
LIVE_BROKER_BASE_URL=
```

---

## 7. DB Schema
Reuses existing tables — **no new migration required** unless a future live broker needs extra metadata:
- `engine_state`: persists `halted`, `halt_reason`, `halted_at`, `live_enabled_at`, `live_broker` (via existing key/state columns or JSON payload).
- `risk_events`: append-only audit trail for `kill_switch_triggered`, `kill_switch_resumed`, `live_enabled`, `live_disabled`, `live_gate_overridden`.
- `portfolio_daily`, `meta_scores`, `raw_prices` (`SPY`), `runs`: read-only inputs to `evaluate_gate`.

---

## 8. Tests (`tests/test_go_live.py`)
1. **Gate evaluation:**
   - Passes when paper window `>= 90d`, DD `< 1.5×`, IC within `1 SE`, positive cumulative + weekly returns.
   - Fails when paper window `< 90d`, when DD `> 1.5×` backtest worst, when IC `< backtest - 1 SE`, or when trailing/mean weekly return `< 0` (losing on a weekly basis).
   - Correctly computes `SPY` down-week excess return, down-capture ratio, and `STRONG` downside-resilience badge when portfolio rises while `SPY` falls.
2. **Broker-agnostic live switch:**
   - `make_broker` in `paper` profile always returns `PaperBroker` and rejects non-`PK` keys even if `go_live.enabled: true`.
   - `make_broker` in `live` profile refuses when `go_live.enabled: false`, when live activation is not recorded, when `halted = true`, when live `.env` keys are missing, or when live keys accidentally match paper `PK` keys.
   - Plugging in a mock third-party `Broker` adapter works end-to-end without referencing Alpaca.
3. **Kill switch & lightweight resume:**
   - `kill` sets `halted = true` in DB, logs `risk_events`, cancels open orders, and leaves positions open by default.
   - `kill --flatten` cancels open orders AND submits closing orders for all open positions.
   - Execution cycle (`exec_place`, `exec_crypto`, `exec_sweep`) submits **zero** orders while `halted = true`.
   - `kill --resume` clears `halted = false`, logs `kill_switch_resumed`, and allows execution to proceed on the next tick.

---

## 9. Acceptance Criteria
- [ ] `python -m qt.go_live.gate` runs cleanly against the live TimescaleDB paper history and outputs both Markdown and JSON scorecards with `SPY` down-week resilience metrics.
- [ ] `Broker` protocol extracted cleanly with zero regression in existing `PaperBroker` / `execution` tests.
- [ ] Live mode is impossible to enter accidentally (requires `profile == "live"`, `go_live.enabled == true`, separate `.env` live credentials, interactive confirmation, and `halted == false`).
- [ ] `python -m qt.go_live.kill` halts execution in `< 1s` and `python -m qt.go_live.kill --resume` cleanly restores execution.
- [ ] `pytest tests/test_go_live.py` and full non-live suite pass; `ruff check` clean.
