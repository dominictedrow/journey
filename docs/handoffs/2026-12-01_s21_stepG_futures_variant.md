# Handoff: S21 · 2026-12-01 · step G confirmed, 8c futures variant

**Phase:** 6/7 (executor + scaffolding gates), 8 (planning only)
**Session goal:** status check, paper reset, step G, Dom's futures idea
**Outcome:** ✅ done

## What was done
- **No S20 handoff exists.** S20 (11-29 → 11-30) did the Phase 8 build plan (D-072), the step 0 probes (D-073),
  the Mon paper probe (`557fc13`) and the IEX quote fix (`8de7672`). See those commits and
  `docs/research/{llm_context_probe,alpaca_order_probe}.md`.
- **Paper reset confirmed.** The project keys hit account `PA3F45...`, created 12-01 02:43 UTC, with $10,000 cash and
  no positions. **The Alpaca MCP server is still on the old account** `PA3JLKMQ6` ($98.8k, JAZZ), so don't trust it
  for checks. Use `PaperBroker` with `config.load(profile="paper")`.
- PC sleep on AC = never (powercfg).
- **Step G is effectively done.** The scheduler restarted 02:48 UTC with the full exec job set. There were no
  errors through 07:35 UTC: `exec_crypto` ok every 5 min, `exec_fills` skipped while closed.
  `rules_daily` didn't run 11-30 (the old process didn't have it), so the **first stub cycle is 12-01 18:30 ET**.
- Phase 4 gate 7, day 1: `labels_daily` 11-30 wrote 653 rows.
- **8c futures variant** (D-074): the same pipeline and inputs, but the output trades NQ + ES futures. Alpaca has no
  futures. Micros fit $10k. The build needs Phases 9–10. Questions are in `docs/interrogation/08c_futures_variant.md`.
- **Pre-open probe dropped** (D-075). `data/probe/state.json` was reset to 0.

## Files touched
| File | Change |
|---|---|
| `docs/interrogation/08c_futures_variant.md` | new |
| `docs/plan/MASTER_PLAN.md` | Phase 8 row: 8c |
| `DECISIONS.md` | D-074, D-075 |
| `docs/research/alpaca_order_probe.md` | pre-open run dropped |

## Tests
- Docs only, no code changed.

## Decisions made (also in DECISIONS.md)
- D-074: 8c futures variant (accepted)
- D-075: pre-open probe dropped; the first `exec_preopen` with holdings tests it

## State of the system
- Scheduler running: yes, the full job set since 12-01 02:48 UTC
- Git: `vibe/quant_trader`. Local, not pushed: `a785a78`, `8de7672`, `557fc13`, `52c414c`, `a890eff` + this commit

## Blockers / surprises
- The MCP Alpaca server points at the old paper account.
- The Fed RSS `press_all` feed failed once (non-critical).

## Next exact task
1. **12-01 after 18:30 ET:** check the first stub cycle: `model_votes`, `meta_scores`, `runs.model_versions`
   (Phase 7 gate). The DB user is `qt`, DB `quant_trader`.
2. Phase 4 gate 7 checks for 12-01 and 12-02.
3. The first `exec_preopen` with holdings (about Thu 12-03): check the fractional DAY stops were accepted (D-075).
4. Once the Phase 7 gate passes: Phase 8 build step 1.

## Questions to ask Dom next session
- Push the 6 local commits?
- Point the Alpaca MCP server at the new paper keys?
- Is the "$1 live smoke test" in the old plan still wanted? Live trading stays unreachable until the go-live gate.
