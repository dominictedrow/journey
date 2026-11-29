# Handoff: S16 · 2026-11-29 · Phase 6 build steps 3b + 4 (executor jobs, report, simulated day)

**Phase:** 6 (executor), (b) build steps 3b and 4 done; the verify pass is next
**Session goal:** step 3b (executor jobs, scheduler, watchdog) and step 4 (slippage report, simulated-day test), using Dom's agentic workflow
**Outcome:** 🟡 partial. Plan steps 1–4 are built and committed. The verify pass, the paper probe and the 10-session run remain.

> Date note: the machine clock said 2026-11-28 (Saturday). This file is dated 11-29 so it sorts after S15. The paper probe could not run because it needs market hours.

## What was done
- **Step 3b** `95f0352` (main codes, Sonnet helper writes the tests):
  - Four jobs in `execution/cycle.py`:
    - `exec_preopen` (09:00): re-arms the stops, then the stress check.
    - `exec_place` (09:45): prices and submits the proposals, sells first. It cancels a held name's stop before trading that name.
    - `exec_fills` (every 5 min while XNYS is open): books fills into `positions` and arms stops.
    - `exec_sweep` (15:30, or earlier on an early close): cancels unfilled entries, converts unfilled exits to marketable limits, re-arms stops and writes `portfolio_daily`.
  - Shared helpers: `apply_fills`, `arm_stops`, `write_portfolio_daily`, and `missed_job` (the watchdog).
  - `rules_daily` now saves a `_marks` snapshot (close, ATR, stress) in `engine_state`.
  - `stops.rearm_plan` rounds stops to the tick, keeps a stop that hasn't changed, and never reuses a client id spent that day.
  - Scheduler: `rules_daily` 18:30; preopen and place on weekdays with watchdogs at +15 min; fills on a 5-min interval; the sweep and its watchdog are re-planned each morning for early closes.
- **Own review fixes before the tests:**
  - A reused client id made Alpaca return the old dead order, so a re-arm later in the day would have silently failed. Spent ids are now skipped.
  - A mid-job crash would have rolled back the DB records of orders the broker already had. Each record is now committed as soon as it is written.
  - Crypto stops that triggered but didn't fill, and crypto orders older than 24 h, are now handled.
- **Step 4** `2177009` (two Sonnet workers in parallel, disjoint files):
  - `execution/report.py` + the `slippage_weekly` job, Sunday 18:00 ET.
  - `tests/test_exec_day.py`: the full simulated day. It passed and found no bugs.
- D-066 records the build choices.

## Files touched
| File | Change |
|---|---|
| `src/qt/execution/cycle.py` | exec jobs, fills, stop arming, portfolio_daily, watchdog; `_marks` |
| `src/qt/execution/stops.py` | tick rounding, keep for all classes, `increments`, `used_cids` |
| `src/qt/execution/book.py` | `save_state(marks=)`, `load_marks`, `load_exact` |
| `src/qt/execution/report.py` | new: weekly slippage report |
| `src/qt/orchestrator/{scheduler,jobs}.py` | exec jobs, watchdogs, sweep planner, slippage_weekly |
| `src/qt/common/config.py`, `configs/execution.yaml` | `report.weekly` slot |
| `tests/` | `test_exec_jobs.py`, `test_exec_day.py`, `test_exec_report.py` new; `fakes_broker.py` (uuid ids, `fill()`), `test_exec_stops.py`, `test_scheduler.py`, `test_exec_pricing.py` updated |

## Tests
- Command: `python -m pytest -q -p no:cacheprovider` (conda `ai`)
- Result: **1065 passed**, ruff clean. The full suite takes about 6.5 min.

## Decisions made (also in DECISIONS.md)
- D-066: the 3b/4 build choices. Items (4) (no stop while an order on that name is open) and (5) (the stress re-run is alert-only) still need Dom's explicit OK.

## Experiments (also in EXPERIMENTS.md)
- None.

## State of the system
- DB: migrations through 012. Nothing new this session; no live run against the primary DB.
- Scheduler: the running service still has the **old** job set. The exec jobs only start when the service restarts (plan step G). **Don't restart it before the probe and the verify pass.**
- Git: `vibe/quant_trader` at `2177009`, **not pushed** (7 commits since `d5bf16f`).
- Paper account: unchanged (~$97k, no positions).

## Blockers / surprises
- Fractional stops are still unverified (probe on Mon 11-30). If Alpaca rejects them, the stop is recorded as `rejected` and `stop_unarmed` fires as a critical alert. Nothing is silently dropped.
- Add to the probe: cancel a resting stop, then submit a sell or a buy on the same fractional position right away. Does the reserved qty free up within `_await_cancel` (20 × 0.5 s)? Is the buy-above-our-stop really a 403 wash trade?
- Gap check before the open uses the IEX bid at 09:00, which may be missing or stale. With no bid, the stop goes out as-is, and a reject leads to the unarmed alert.
- `rules_daily` (18:30) needs `features_daily` (18:00) to have finished. A slow build means NO TRADE that evening (by design), which shows as `stale_inputs`.

## Next exact task
1. **Verify pass** (AGENTIC_WORKFLOW step 11), all Sonnet:
   - Code Review 1 → Debugger 1: correctness and the money paths in `cycle.py`, `stops.py` and `report.py`.
   - Code Review 2 → Debugger 2: spec conformance and the hard rules (paper-only, append-only, PIT, numbers in config).
   - QA: full pytest + ruff.
   - The main agent loops until clean.
2. **Mon 11-30, market hours:** `scripts/probe_alpaca_orders.py` (approved) → `docs/research/alpaca_order_probe.md`, including the two extra checks above. Pre-open Tue: a fractional DAY stop at 09:00. Then the live $1 smoke test (spec §11 item 10).
3. Phase 4 gate 7: `labels_daily` ok on 11-30, 12-01 and 12-02.
4. Step G: restart the scheduler with the exec jobs once 1 and 2 are clean. Dom sets the PC to never sleep. Paper reset to $10k before the 10-session run counts.

## Questions to ask Dom next session
- D-066 (4): is it OK that a name has no broker stop while an order on it rests (up to the 15:30 sweep; up to 24 h for crypto)?
- D-066 (5): is the 09:00 stress check OK as alert-only until an intraday stress feed exists?
- Push the S15–S16 commits?
- Carried: BTC held at 10.0% by the 10%-of-NAV order breaker; a fractional backtest variant; LLM size; crypto volume source.
