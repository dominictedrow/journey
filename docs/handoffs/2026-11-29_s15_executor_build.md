# Handoff: S15 · 2026-11-29 · Phase 6 executor questioning + build steps 1–3a

**Phase:** 6 (executor), (a) questioning done, (b) build steps 1, 2, 3a done
**Session goal:** run the holdout feature build, question Dom on Phase 6, start the build with Dom's agentic workflow
**Outcome:** 🟡 partial. Steps 1–3a are committed. Step 3b waits for the paper order probe (Mon 11-30, market hours).

## What was done
- **Holdout feature build** (`--since 2025-12-01`): 143,482 new rows (the 4 Supports ETFs SHY/GLD/DBC/VTI), exit 0, no errors. Dom says the NaN gaps (crypto structure, earnings, event clock, fundamentals) are expected.
- **Phase 6 questioning:** Q1–Q7, plus a new Q8 (entry limit before q70), in `docs/interrogation/06_executor.md` (D-062). Spec: `docs/components/06_executor.md`.
- **Dom's agentic workflow** is now written down in `docs/plan/AGENTIC_WORKFLOW.md`, transcribed from his Lucidchart: Opus main, Sonnet subagents, a plan gate, workers or main + helper, then 2 reviews + 2 debuggers + QA. Read it before any build.
- **Research agents (Sonnet):** Alpaca trading API facts, and code in the repo to reuse. Plan: `docs/plan/06_executor_build_plan.md`, approved by Dom (D-063).
- **Step 1** `3f722a6`: migration 012 (applied to the primary DB), `configs/execution.yaml` + `ExecutionCfg`, and `PaperBroker` (paper URL only, PK/PA guard, Decimal prices, idempotent submit).
- **Step 2** `49ffa34`: `pricing.py`, `stops.py` (property test against `check_exit`), `book.py`, `reconcile.py`.
- **Step 3a** `84390c3`: `cycle.run_rules_daily`, `InputBuilder(live=True)`, `baseline.fit_live_c` / `live_scores`, and the stale-feed NO TRADE wiring.
  - It was dry-run on real data (11-27) inside a rolled-back transaction.
  - The dry run found a NaN→jsonb bug, now fixed.
- **D-064 (Dom):** core tiers are exempt from the redundancy check and the ADV cap. The dry run showed BTC cut from 10.2% to 1.1% and ETH/SOL vetoed.
- **EXP-001b** `aaafecb`, accepted as the new bar `39f6340` (D-065): Sharpe 0.69 after 1× costs.

## Files touched
| File | Change |
|---|---|
| `src/qt/execution/{broker,pricing,stops,book,reconcile,cycle}.py` | new |
| `src/qt/db/migrations/012_executor.sql` | new, applied |
| `configs/execution.yaml`, `src/qt/common/config.py` | ExecutionCfg; 2 core-exemption switches |
| `configs/rules.yaml`, `src/qt/rules/constraints.py` | D-064 exemptions |
| `src/qt/rules/{baseline,inputs}.py` | live c fit, live read flag |
| `src/qt/collect/http.py` | `HttpError.body`, `patch`/`delete` |
| `tests/` | fakes_broker + 9 new test files; constraints test updated |
| docs | 06 interrogation/spec/plan, AGENTIC_WORKFLOW, EXPERIMENTS, results.md, D-062 to D-065 |

## Tests
- Command: `python -m pytest -q -p no:cacheprovider` (conda `ai`)
- Result: **1039 passed**, ruff clean. A run that overlapped a real-DB dry run gave 5 flaky failures; avoid running both at once.

## Decisions made (also in DECISIONS.md)
- D-062: Phase 6 answers.
- D-063: holdout rule (live reads, never fits); plan approved.
- D-064: core exempt from redundancy/ADV.
- D-065: EXP-001b is the bar; the paper reset is deferred.

## Experiments (also in EXPERIMENTS.md)
- EXP-001b: Sharpe 0.69 / 0.67 / 0.65 (1×/2×/3×), open fills 0.69, MDD 26.6%. RETAIN as the bar. EXP-001 is superseded.

## State of the system
- DB: migrations through 012; features through 2026-11-28 (holdout period included for all assets).
- Scheduler: `\quant_trader\scheduler` was Running at session start. The exec jobs are **not** registered yet.
- Git: `vibe/quant_trader` at `39f6340`, **not pushed** (5 commits since `d5bf16f`).
- Paper account: ~$97,052, PA account, no positions, no orders. The reset to $10k is deferred (D-065).

## Blockers / surprises
- **Alpaca docs contradict each other on fractional stop/limit orders.** The order reference says fractional orders are market + DAY only. Q2 depends on this, so the **step-0 probe must run before step 3b**. If fractional stops are rejected, bring Dom the fallback: a whole-share stop with the fraction checked by the executor, or executor-side stops only.
- Alpaca reserves the qty of open sell orders, so there is no resting partial order. Any planned sell cancels the symbol's stop first (spec §5 updated).
- The engine `KeyError`s on tier `unknown`, so Alpaca-only positions stay outside the engine (their value counts as cash) until Dom assigns a tier.
- A stop level can be at or above the market after a gap. Step 3b must send an urgent marketable sell instead of the stop.
- The backtest uses whole shares and live uses fractional. A fractional backtest variant is a proposed follow-up.
- I haven't checked whether the 11-28/11-29 daily collectors that may have been missed during the PC shutdown were caught up.

## Next exact task
1. Mon 11-30, market hours: write and run `scripts/probe_alpaca_orders.py` (Dom approved). Write the results to `docs/research/alpaca_order_probe.md` and check broker.py's six API assumptions. Pre-open Tue: the fractional DAY stop at 09:00.
2. Step 3b (main + helper): the `exec_preopen` / `exec_place` / `exec_fills` / `exec_sweep` jobs, gap-stop handling, scheduler registration + missed-cycle watchdog.
3. Step 4 (workers): `report.py` + weekly job; the simulated-day test. Then verify: 2 reviews + 2 debuggers + QA.
4. Phase 4 gate 7: `labels_daily` ok on 11-30, 12-01, 12-02.

## Questions to ask Dom next session
- Push the S15 commits?
- Does crypto core need the full 10.2% BTC, given the 10%-of-NAV single-order breaker holds it at 10.0%?
- Run a fractional-share backtest variant?
