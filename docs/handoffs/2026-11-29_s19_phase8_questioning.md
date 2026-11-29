# Handoff: S19 · 2026-11-29 · Phase 7 two-job gate + Phase 8 questioning

**Phase:** 7 (gate), and 8 (news models) step (a) questioning
**Session goal:** move the plan forward on a Sunday (no market hours)
**Outcome:** ✅ two-job gate passed; Phase 8 questioning done and spec written

## What was done
- **Phase 7 two-job gate:** `tests/test_train_step4.py -k two_toy` now **passes**.
  - Freed RAM: stopped BloonsTD6 and closed the Bloons bot VS Code window (available RAM went from 2.9 to 7.0 GB).
    Docker/WSL (7.8 GB) was left running.
  - Bug: `scripts/train_toy.py` put one row on each day, so 20k rows ran to 2072, into the sealed holdout.
    The fix puts 10 rows on each day (2018 to mid-2023). Commit `c5cc2e1`, pushed.
- **Step G deferred** (Dom agreed): restarting now would fire the exec jobs Monday 09:00, before the probe.
  Order: the probe Mon → Dom resets paper to $10k + PC never sleeps → restart Mon evening.
- **Phase 8 questioning:** Q1–Q18 answered inline in `docs/interrogation/08_news_models.md`. Spec written in
  `docs/components/08_news_models.md`. D-071 added. MASTER_PLAN Phase 8 status updated.
- **Q7 revised after sizing the live DB:** about 560 assets × 129 features + 169 market features is about 72k
  numeric tokens, not about 8k. Dom chose the full 72k first, with the hybrid (about 2–3k) as the fallback.

## Files touched
| File | Change |
|---|---|
| `scripts/train_toy.py` | dates 10 rows/day (holdout fix) |
| `docs/interrogation/08_news_models.md` | answers Q1–Q18 |
| `docs/components/08_news_models.md` | new build spec |
| `DECISIONS.md` | D-071 |
| `docs/plan/MASTER_PLAN.md` | Phase 8 status |

## Tests
- Command: `python -m pytest tests/test_train_step4.py -k two_toy`.
- Result: 1 passed. Ruff is clean on the script. The full suite was not re-run, because only the toy script
  changed and no test imports it.

## Decisions made (also in DECISIONS.md)
- D-071: the Phase 8 questioning answers and spec.

## Experiments (also in EXPERIMENTS.md)
- none

## State of the system
- **DB:** migrations through 014. Nothing new.
- **Scheduler:** still the **old** job set. Step G not done.
- **Git:** `vibe/quant_trader`. `c5cc2e1` pushed; the docs commit for this session is local.

## Blockers / surprises
- RAM: the two-job gate only fits with the Bloons bot window closed, until the 12-10 RAM upgrade.
- The 72k LLM context is a big compute bet. Watch the first fine-tune's projected time against
  `llm.max_finetune_hours` (the value still needs setting in config at build time).
- `manual-models` (nano-gpt_manual) isn't a branch in this clone. Locate it before Phase 8 step 3.
- The new dependency `tokenizers` (HF, Apache-2.0) needs a DECISIONS entry when Phase 8 starts.

## Next exact task
1. **Mon 11-30, market hours:** `scripts/probe_alpaca_orders.py`, the bracket buy and the cancel-then-sell
   timing. Pre-open Tue: a fractional DAY stop at 09:00. Then the $1 live smoke test.
2. Dom: reset paper to $10k, and set the PC to never sleep.
3. **Step G, Mon evening:** restart the scheduler with the exec jobs. Check the first 18:30 run's `model_votes`,
   `meta_scores` and `runs.model_versions` (the last Phase 7 gate item).
4. Phase 4 gate 7 checks (`labels_daily` on 11-30, 12-01, 12-02).
5. After the Phase 7 gate: the Phase 8 build plan from `docs/components/08_news_models.md` §13 (Dom approves
   before any code).

## Questions to ask Dom next session
- Value for `llm.max_finetune_hours` (the hybrid fallback trigger)?
- Where does nano-gpt_manual live?
- Carried: BTC held at 10.0%; a fractional backtest variant; crypto volume source.
