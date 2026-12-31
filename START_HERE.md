# START HERE

> Read this first every session, then the newest file in `docs/handoffs/`, then this session's section in `docs/PLAN.md`.

**Project:** Checks where a text or image came from. It lists every piece of evidence it found, ranks cryptographic proof above guesses, and says "inconclusive" when that's the honest answer.

---

## CURRENT CHECKPOINT: v0 / 2026-12-31 (S00, research and planning)

| | |
|---|---|
| **Done** | Research, plan, repo scaffold, `ceo_stim` env |
| **App state** | No application code yet |
| **Tests** | None yet |
| **Last handoff** | [S00](docs/handoffs/2026-12-31_s00_planning.md) |
| **Windows box** | Busy. Training code gets written and smoke-tested on the Mac first |

### Next exact task
Start **S01**. Write `src/provenance/schemas.py` (`Tier`, `CheckStatus`, `Claim`, `Evidence`, `Report`) and `registry.py`, then brief Subagent A (C2PA) and Subagent B (metadata, hidden characters).

### Open questions for Dom
- None blocking.

---

## Session map
- [ ] S01 Foundation and hard image evidence
- [ ] S02 Detectors, API and UI (MVP)
- [ ] S03 Watermarks and robustness lab
- [ ] S04 Evaluation and calibration
- [ ] S05 Audit round 1
- [ ] S06 Training pipeline for the Windows box
- [ ] S07+ Expand and audit loop
- [ ] Final: polish and ship

## Prior checkpoints
None yet.
