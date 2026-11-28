# Handoff: S14 · 2026-11-28 · Phase 5 rules engine + EXP-001

**Phase:** 5 (rules engine + baseline backtest), step (b) build
**Session goal:** build Phase 5 using Dom's agentic workflow (D-057): Main orchestrates and three Sonnet workers build each round. Then run EXP-001.
**Outcome:** ✅ All three exit gates are met. Dom's human scoring of EXP-001 is still pending.

## What was done
- **Round 0** (`a70afa3`): the shared contract: `types.py`, `reasons.py`, `RulesCfg` and `rules.yaml`.
- **Round 1** (`a806c7c`):
  - W1 built modes and breakers, W2 built tiers and sizing, W3 built exits and constraints.
  - Main built `engine.py`.
  - Main's integration fixes: one strict top-X% rule; exits are locked before switching; switch-ins are included in sizing.
- **Round 2** (`e8a33cd`):
  - W1 built `baseline.py`: momentum s, and an isotonic c fitted out of fold.
  - W2 built `backtest.py`: next-session VWAP fills.
  - W3 built `inputs.py`: the point-in-time `InputBuilder`.
  - EXP-001 was pre-registered in `d2d302d`.
- **Round 3** (`23e13ac`, `fbeaf56`):
  - Two code reviews found 9 rule-logic issues and 9 data-path issues.
  - Two debuggers fixed them, each with a regression test.
  - Main wrote `scripts/exp001.py` and fixed two bugs found by the full run: an Opportunity-only entry with no tier, and a sell labelled as an entry.
- **Found in the smoke run, decided by Dom (D-059):**
  - c = P(up | barrier hit).
  - SHY/GLD/DBC/VTI added to the collector, backfilled from 2016, and their per-asset features built.
- **EXP-001:** RETAIN as the bar. Sharpe 0.67 after 1× costs, max drawdown 26.6%, rank IC ≈ 0. See `experiments/EXP-001_momentum_baseline/results.md`.

## Files touched
| File | Change |
|---|---|
| `src/qt/rules/*.py` | new package: types, reasons, modes, breakers, tiers, sizing, exits, constraints, engine, baseline, backtest, inputs |
| `tests/test_rules_*.py` | about 170 tests |
| `configs/rules.yaml`, `src/qt/common/config.py` | `RulesCfg` with the baseline, inputs and backtest keys. Standards budget changed 0.113 → 0.112, so budgets plus cash = 1 |
| `configs/collect.yaml` | `extra_etfs` += SHY, GLD, DBC, VTI |
| `scripts/exp001.py` | EXP-001 runner (`--smoke N` stays out of `runs` and alerts) |
| `experiments/EXP-001_momentum_baseline/` | `design.md`, `results.md`, run `20261128T2031Z-exp001-3d2e` |
| `DECISIONS.md` | D-058, D-059 |
| `EXPERIMENTS.md` | EXP-001 row |
| `docs/components/05_rules_engine.md` | §8 c definition (D-059) |

## Tests
- Command: `python -m pytest`, then `python -m ruff check .`
- Result: 974 passed and ruff clean at `23e13ac`, plus 2 regression tests in `fbeaf56`. All rules tests pass there; the full suite was not re-run after `fbeaf56`.

## Decisions made (also in DECISIONS.md)
- **D-058** (provisional): the asymmetric slot outranks Leaders; missing return history and missing earnings dates fail open; the TLT override is re-checked on each act week.
- **D-059:** c = P(up | barrier hit). The Supports ETFs are added to the collector.

## Experiments (also in EXPERIMENTS.md)
- **EXP-001: RETAIN as the bar.** Sharpe 0.67, 0.65 and 0.63 at 1×, 2× and 3× costs; open fills give 0.69. SPY buy-and-hold for context: 0.82.
  - Equity c is flat at about 0.47, so the active equity tiers almost never fire. The return is core sleeves plus Opportunity extras, and the book holds 45% or more in cash.

## State of the system
- **DB:**
  - New `raw_prices` rows for SHY/GLD/DBC/VTI from 2016.
  - Their features are built (`--only` per-asset set) through 2025-11-30.
  - ⚠ Features for those 4 from 2025-12-01 onward come only from the daily job from now on. The holdout period for them is not backfilled. That needs a `--since 2025-12-01` build before the holdout is ever used.
- **Scheduler:** running before Dom's shutdown on the evening of 2026-11-28 (PSU swap for a second GPU). It must be restarted after boot.
- **Git:** `manual-transformer` at the S14 docs commit. **Nothing pushed** (commits `049c6b3` → now).

## Blockers / surprises
- `universe_weekly` is empty. The input builder uses the S&P 500 membership at each T instead.
- **Restart gap (known since S13):** when the scheduler restarts on a non-session day, it doesn't catch up the previous session's jobs. After the shutdown, check the 11-28/11-29 crypto and stock daily runs, and run any missed ones by hand: `python -m qt.collect.backfill --source bars_crypto` and the others.

## Next exact task
1. After reboot: check the scheduler service is running (`\quant_trader\scheduler`), and catch up any missed daily jobs.
2. Dom scores EXP-001 (the human-scoring step in his workflow). Then push with his OK.
3. Phase 4 gate 7: `labels_daily` ok on 11-30, 12-01 and 12-02.
4. Then Phase 6 (executor), or revisit the c and threshold design if Dom wants it before models.

## Questions to ask Dom next session
- EXP-001 score / satisfied? OK to push `049c6b3..HEAD`?
- Should the active-tier c bars (0.62 to 0.75) stay as they are for the meta learner? With D-059's c, a weak model will rarely clear them.
- Carried: Alpaca paper reset to $10k, LLM size, crypto volume source.
