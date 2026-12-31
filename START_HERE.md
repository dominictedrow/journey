# START HERE

> Read this first every session, then the newest file in `docs/handoffs/`, then this
> session's section in `docs/PLAN.md`.

**Project:** Dermatology fairness audits stratify by skin tone. SCIN carries four different
measurements of skin tone for the same photographs, and they disagree. This measures how
much, and whether the fairness verdict changes depending on which one you pick.

---

## CURRENT CHECKPOINT: v0 / 2026-12-31 (S00, research and planning)

| | |
|---|---|
| **Done** | Scope chosen, SCIN label distributions computed, repo scaffold |
| **App state** | No application code yet |
| **Tests** | Package import test only |
| **Last handoff** | [S00](docs/handoffs/2026-12-31_s00_planning.md) |
| **Windows box** | Not needed. Linear probes on frozen features run on the Mac |

### Next exact task
Start **S01**. Before any code: run the prior-art check in `docs/RESEARCH.md` §8.1. Then
write `src/skin_tone_labels/load.py` (fetch and cache the two SCIN CSVs) and
`harmonize.py` (the four tone labels into one tidy frame), and reproduce the distribution
tables in `docs/RESEARCH.md` §2 as a test.

### Open questions for Dom
- Project name is provisional; say the word and it gets renamed.
- Prior-art check not yet run. It is the one thing that could sink the novelty claim.

---

## Session map
- [ ] S01 Prior art, data loading, label harmonisation, reproduce the distributions
- [ ] S02 Agreement statistics (weighted kappa, Krippendorff alpha, Bland-Altman)
- [ ] S03 Condition classifier (linear probes on frozen features, 2-3 variants)
- [ ] S04 Stratified fairness metrics with bootstrap CIs, swappable stratification label
- [ ] S05 Audit round 1
- [ ] S06 Streamlit app: change the stratification label, watch the verdict move
- [ ] S07 Write-up, plots, limitations
- [ ] Final: polish and ship

## Prior checkpoints
None yet.
