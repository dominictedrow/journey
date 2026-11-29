# Phase 6 build plan (executor)

> Written by the main agent (Opus) in S15, 2026-11-29, from `docs/components/06_executor.md` and two Sonnet
> research reports (the Alpaca trading API, and code to reuse in this repo). Follows `docs/plan/AGENTIC_WORKFLOW.md`.
> **Status: approved by Dom 2026-11-29 (D-063)**: steps 1–2 start now; the probe runs Mon 11-30; holdout = read but never fit.

## What the research changed
1. **Fractional stops may not exist.** Alpaca's docs contradict each other. The fractional and order-types
   pages list fractional `stop` and `stop_limit` as DAY-only. The POST /v2/orders reference says fractional
   `qty` is "only for market orders with day TIF". Whether a fractional DAY stop is accepted before the open
   (09:00) is also undocumented. The Q2 design depends on all of this, so **step 0 tests it on the paper
   account before anything is built on it.**
2. Other confirmed facts:
   - `client_order_id` is at most 128 characters. After a timeout, look the order up by client id; don't resend.
   - Replace (PATCH) returns a new order id, can't change a fractional qty, and doesn't work on notional orders.
     So the stop re-arm is **cancel + resubmit**, not replace.
   - Prices round to 2 decimals at ≥ $1 and 4 below. Use `Decimal`, because float artefacts get rejected.
   - The fill endpoint is `/v2/account/activities/FILL`, paged by `page_token`.
   - A wash trade (a buy limit at or above our own resting sell) gets a 403, so the partial-sell limit must be
     cancelled before an add.
   - The rate limit is about 200 requests a minute; one cycle uses fewer than 60.
   - The `PA` account prefix isn't documented. Step 0 checks it on your real paper account.
3. Repo gaps (from the reuse scan):
   - No live `c`: `fit_oof_c` only fits walk-forward folds. Live needs one fit on all labelled history.
   - `InputBuilder` and `load_panel` clip at the sealed holdout (2025-12-01). Every live day is after that date.
   - `stale_feeds=()` is hard-coded, so NO TRADE on a stale feed isn't wired yet. A few lines with
     `collect.base.freshness` fix it.
   - `HttpError` drops the 4xx body, which we need for `orders.status='rejected'` reasons.
   - Missing pieces: a `live` pytest marker, and an `execution:` field on `Config`.

## Decision needed before step 3 (holdout)
Live paper trading happens after the holdout start. **Proposal:** the live path may *read* features and
prices dated after 2025-12-01 to make today's decision. Every *fit* (the live `c` isotonic) uses only labels
before 2025-12-01. `holdout.unlock` stays false. One new flag, `InputBuilder(..., live=True)`, lifts the clip
for inputs only, and a test proves no holdout label reaches the fit. So the holdout stays sealed for
evaluation, and the paper record is a true forward test. This needs a DECISIONS entry (D-063).

## Steps
| # | Step | Who | Files (disjoint per worker) |
|---|---|---|---|
| 0 | **Paper probe** (needs Dom's OK, places paper orders; run Mon 11-30 in market hours, then pre-open Tue): $5 fractional SPY market buy; then a DAY `stop` sell on the fractional qty during market hours, and another at 09:00 the next day; a fractional `limit`; a duplicate `client_order_id` (what code?); a crypto `stop_limit` on 0.0001 BTC; read `account_number`; then cancel and flatten everything. Write the results to `docs/research/alpaca_order_probe.md`. **If fractional stops are rejected, stop and bring Dom the fallback** (whole-share stop + executor-checked fraction, or executor-side stops only) | Main | `scripts/probe_alpaca_orders.py` |
| 1a | Migration 012 (`positions` columns, `engine_state` + `fills` append-only, `orders` columns, `orders.status` values) + migration test | Worker 1 | `src/qt/db/migrations/012_executor.sql`, `tests/test_migration_012.py` |
| 1b | `ExecutionCfg` + `configs/execution.yaml` + the `live` marker | Worker 2 | `src/qt/common/config.py` (new class + 1 field), `configs/execution.yaml`, `pyproject.toml` |
| 1c | `broker.py` (account, positions, orders, activities, latest quotes, the PK/PA guard, idempotent submit with lookup by client id) + `FakeBroker` + `HttpError.body` | Worker 3 | `src/qt/execution/broker.py`, `src/qt/collect/http.py` (body only), `tests/fakes_broker.py`, `tests/test_broker.py` |
| — | Dom tests / looks over step 1 | Dom | |
| 2a | `pricing.py` (Decimal ticks, entry limit ∓ k·ATR, marketable limit, fractional qty, $1 minimum, the 10%-NAV and 5%-from-last rejects) | Worker 1 | `execution/pricing.py`, `tests/test_exec_pricing.py` |
| 2b | `stops.py` (`stop_level`, `partial_level`, never-lower, re-arm plan) + the property test against `check_exit` | Worker 2 | `execution/stops.py`, `tests/test_exec_stops.py` |
| 2c | `book.py` + `reconcile.py` (positions ↔ `Position`, the session counters, `bought_this_session`, Alpaca-wins sync + `reconcile_diff`) | Worker 3 | `execution/book.py`, `execution/reconcile.py`, `tests/test_exec_book.py`, `tests/test_exec_reconcile.py` |
| — | Dom tests / looks over step 2 | Dom | |
| 3 | **Live decision path** (tightly coupled, so not parallel): the live `c` fit, `InputBuilder(live=True)`, stale-feed wiring, the `rules_daily` job; then `cycle.py` with the five jobs; scheduler registration + watchdog | Main + Helper (Helper writes the tests) | `rules/baseline.py`, `rules/inputs.py`, `execution/cycle.py`, `orchestrator/scheduler.py`, `orchestrator/jobs.py`, tests |
| — | Dom tests / looks over step 3 | Dom | |
| 4a | `report.py` + the weekly job | Worker 1 | `execution/report.py`, `tests/test_exec_report.py` |
| 4b | Simulated-day test (18:30 → 09:00 → 09:45 → fills → 15:30 on `FakeBroker` + the test DB) | Worker 2 | `tests/test_exec_day.py` |
| V | **Verify:** Code Review 1 → Debugger 1 (correctness, money paths), Code Review 2 → Debugger 2 (spec conformance + the hard rules: paper-only, append-only, PIT, config numbers), QA (full `pytest`, `ruff`, the live $1 smoke test) → Main loops until clean | Sonnet ×5, Main | |
| G | Restart the scheduler with the exec jobs; Dom sets the PC to never sleep; the 10-session unattended run starts | Main + Dom | |
| S | Dom tests and scores; push on his OK | Dom | |

All subagents run on Sonnet. Commits are made by the main agent after each human check, staged by name.
Tests run with `python -m pytest`, and every step ends with `ruff` clean.

## Questions for Dom
1. Approve the plan?
2. Holdout proposal above (live reads, no live fits on holdout labels)?
3. OK to run the step-0 paper probe on Monday (it places and cancels a few $1–$5 paper orders)?

## Step 5 (S17, D-067): verify-pass follow-ups, approved by Dom 2026-11-28
- **A. Pre-open stress (Main + Helper):** `execution/live_stress.py` (live ^VIX from the Yahoo 1m chart, stress with the last VIX sample replaced); `rules_daily` stores its pre-run snapshot in `_marks`; `exec_preopen` -> `preopen_rerun` redoes the 18:30 decision with the live stress in a savepoint and keeps it only if the mode changes.
- **B. Crypto checker (Worker 1):** `execution/crypto.py` `exec_crypto` every 5 min while XNYS is closed, crypto only; `exec_crypto_watch` watchdog.
- **C. Stops during open orders (Worker 2 + Main wiring):** `rearm_plan(sells_pending: dict, buys_pending)`: the stop covers the shares not being sold; a buy on a held name is cancelled after 15 min.
- **D. Records:** D-067, 06_executor.md sections 3 and 9.
- **E. Verify:** both reviews and fixers, then QA.
