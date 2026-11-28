# Handoff: S10 · 2026-11-26 · Phase 5 questioning (rules engine)

**Phase:** 5 (rules engine + baseline), step (a) questioning
**Session goal:** Work through `docs/interrogation/05_rules_engine.md` with Dom and write the build spec.
**Outcome:** ✅ done. 10 questions answered (9 + the short-history question carried from Phase 3), spec written.

## What was done
- Q1–Q10 answered and recorded inline in `docs/interrogation/05_rules_engine.md`.
- Build spec `docs/components/05_rules_engine.md`: inputs, module layout, config keys, the rules the
  answers add, reason codes, the momentum baseline, the backtester, tests, the exit gate and the build order.
- D-052; it also closes D-002 (same-session flag accepted with a risk-exit carve-out).

## Files touched
| File | Change |
|---|---|
| `docs/interrogation/05_rules_engine.md` | answers Q1–Q10 |
| `docs/components/05_rules_engine.md` | new build spec |
| `DECISIONS.md` | D-052 |
| `START_HERE.md` | checkpoint v19 |

## Tests
- None run (docs only).

## Decisions made (also in DECISIONS.md)
- D-052: Phase 5 answers. NAV $10k; same-session flag on with risk exits exempt; Anchors as spec; Supports
  on a biweekly regime-week/act-week cadence; Opportunity paybacks per stock + forced day 10; order
  priority ties; VWAP fills; reason-code enum; all numbers in `configs/rules.yaml`; history minimum 252/90.

## Experiments (also in EXPERIMENTS.md)
- None. EXP-001 is defined in the spec (§9) and runs after the Windows data rebuild.

## State of the system
- Unchanged from S09: Windows DB at migration 010, no data; Mac service status is Dom's call.
- Git: branch `manual-transformer` clean at `cd01e0d` before this session; S10 docs uncommitted.

## Blockers / surprises
- EXP-001 needs the Windows data backfill (Phase 12) and the Phase 4 labels backfill first.
- At $10k many Satellite/crypto-risk positions are ~$100–250, so whole shares often round to 0. That feeds
  the Phase 6 fractional-shares question; EXP-001 reports the rounding count.

## Next exact task
1. Either build the Phase 12 Windows migration (still the critical path to data), or start the Phase 5
   DB-free build (spec §12 step 1), Dom's choice.

## Questions to ask Dom next session
- Accept the 5 Phase 5 defaults (spec §6.1, §6.2 holiday Monday, §6.5 cut orders recomputed, §8 baseline, §9 fractional backtest)?
- Carried: duplicate `D-041` note; LLM size (Phase 8), whole vs fractional shares (Phase 6), crypto size-cap volume source (Phase 6).
