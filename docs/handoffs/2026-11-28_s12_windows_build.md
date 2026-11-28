# Handoff: S11–S12 · 2026-11-28 · Phase 12 build (Windows scheduler + data rebuild)

**Phase:** 12 (Windows migration), step (b) build
**Session goal:** Build Phase 12 and rebuild the data on Windows. S11 ended without a handoff, so this file covers both sessions.
**Outcome:** 🟡 nearly done. The scheduler runs on Windows, the kill test passed after the D-055 fix (relaunch in 36 s) and `verify_setup` passes. Still open: Dom's sign-out check and the Mac retirement.

## What was done
- S11: `scheduler --profile`, console-less logging, `service.windows` config, Windows `install_scheduler`,
  `scripts/verify_setup.py`, the duplicate-market-row writer guard, the full data rebuild, and the market,
  `regime` and `earn_*` deletes and rebuilds (D-053, D-054).
- S12: the `earn_*` rebuild finished (exit 0, 0 ERRORs, 4,136,995 rows, the same count as deleted).
  `earn_surprise_last` is 88% non-NaN, so the D-047 regression is fixed. Tests and ruff pass; `verify_setup` exits 0.
- `docs/setup/WINDOWS_SETUP.md` written from the steps that ran.
- Dom installed the task; the scheduler started and its first news run came back `ok`. The kill test failed:
  no relaunch within 2.5 min, because the logon trigger's repetition never engaged. Added a repeating
  `TimeTrigger` watchdog (D-055) and updated the test. Dom reinstalled; the retest relaunched it in 36 s
  (PID 4288 → 19900). `verify_setup` task check: PASS. Deleted the one-off `earn_rebuild` task (Dom).

## Files touched
| File | Change |
|---|---|
| `scripts/install_scheduler.py`, `scripts/verify_setup.py` | Windows task, verifier (S11) |
| `src/qt/{orchestrator/scheduler,common/config,common/logging,features/build,collect/survivorship}.py` | profile, pythonw logging, dup guard, LF YAML (S11) |
| `configs/app.yaml` | `service.windows` (S11) |
| `tests/test_{install_scheduler,verify_setup,scheduler,logging,features_build}.py` | new/extended (S11) |
| `docs/setup/WINDOWS_SETUP.md` | written (S12) |
| `DECISIONS.md` | D-052–D-055 |

## Tests
- `python -m pytest -q`: 814 passed. `ruff check .`: clean.

## State of the system
- DB: migration 10. `features` 2016-01-01 → 2026-11-26, 343 registry rows (vs Mac 350; explained in D-054 (8)).
- Scheduler running? **Yes**, `\quant_trader\scheduler` (D-055 XML), since 2026-11-28 06:36Z.
- `verify_setup`: exit 0. WARNs: FINNHUB key blank, and the daily/weekly feeds are stale until their next runs.
- Git: `manual-transformer` at `cd01e0d`; S10–S12 work uncommitted.

## Blockers / surprises
- Claude Code's auto mode blocked `install_scheduler.py` (persistent service install). Dom runs it or allows it.

## Next exact task
1. Dom's sign-out/sign-in check (gate 1).
2. Confirm tomorrow's daily jobs clear the `verify_setup` freshness WARN.
3. Retire the Mac service when Dom is at the Mac (§10, D-053). Then the Phase 2/3 unattended gates restart on Windows.
4. Then: Phase 4 migration 011 + labels backfill → EXP-001, or the Phase 5 DB-free build.

## Questions to ask Dom next session
- Commit the S10–S12 work (several commits by area)?
- Carried: LLM size (Phase 8), crypto size-cap volume source (Phase 6).
