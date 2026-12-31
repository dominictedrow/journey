# START HERE

> Read this first every session, then the newest file in `docs/handoffs/`, then this
> session's section in `docs/PLAN.md`.

**Project:** Dermatology fairness audits stratify by skin tone. SCIN carries four different
measurements of skin tone for the same photographs, and they disagree. This measures how
much, and whether the fairness verdict changes depending on which one you pick.

---

## CURRENT CHECKPOINT: v0.4 / 2026-12-31 (S04, the question has an answer)

| | |
|---|---|
| **Done** | Stratified fairness metrics with bootstrap CIs, swappable label, and a paired contrast between labels |
| **App state** | `load`, `harmonize`, `agreement`, `targets`, `features`, `classify`, `fairness`. No UI |
| **Tests** | 161 pass (123 fast, 38 network/slow). `ruff check` clean |
| **Last handoff** | [S04](docs/handoffs/2026-12-31_s04_fairness.md) |
| **Windows box** | Not needed |

### What S04 found
On the same 1,412 cases with the same model, self-reported and dermatologist-estimated
Fitzpatrick give fairness gaps that differ significantly: the paired contrast is
-0.227 [-0.371, -0.041] balanced accuracy on CLIP. It is negative on all three backbones and
clears zero on at least one metric for each. Monk US vs Monk India, the pair S02 found agrees
most, never moves on any backbone. So the verdict is stable where labels measure the same
construct and moves where they measure different ones. Full tables are in RESEARCH §10.

On the full sample the direction is striking. Self-reported Fitzpatrick reports a
significant disparity favouring *darker* skin (-0.127 [-0.245, -0.003]), and US Monk reports
one favouring *lighter* skin on macro AUC (+0.106 [+0.019, +0.178]).

### Next exact task
Start **S05**: `code-reviewer` audit of `features.py`, `classify.py`, `fairness.py` and their
tests against the four PLAN S05 targets. Verify each finding before fixing. Then write a
decision row on multiple comparisons (6 pairs × 2 metrics × 3 backbones, none corrected yet).

### Open questions for Dom
- S04 added the paired contrast (D-022), which wasn't in the plan. Without it the headline had
  no test behind it.
- Multiple-comparison correction: state one (e.g. Holm within backbone), or rest the claim on
  cross-backbone replication? I lean towards both. It's your call before the write-up.
- ResNet-50 (D-021) and the project name are still open from S03.

---

## Session map
- [x] S01 Prior art, data loading, label harmonisation, reproduce the distributions
- [x] S02 Agreement statistics (weighted kappa, Krippendorff alpha, Bland-Altman)
- [x] S03 Condition classifier (linear probes on frozen features, 3 variants)
- [x] S04 Stratified fairness metrics with bootstrap CIs, swappable stratification label
- [ ] S05 Audit round 1
- [ ] S06 Streamlit app: change the stratification label, watch the verdict move
- [ ] S07 Write-up, plots, limitations
- [ ] Final: polish and ship

## Prior checkpoints
- v0.3 / 2026-12-31 (S03): three frozen backbones, fixed split, out-of-fold predictions.
  CLIP 0.753 / DINOv2 0.736 / ResNet-50 0.593 macro AUC.
  [handoff](docs/handoffs/2026-12-31_s03_classifier.md)
- v0.2 / 2026-12-31 (S02): agreement measured with ordinal statistics. Monk US vs India reach
  the table's highest kappa (0.632) and still disagree about the darkest stratum, Jaccard
  0.195; the two "Fitzpatrick" columns are not the same measurement (Spearman 0.284 vs 0.554
  against Monk tone).
  [handoff](docs/handoffs/2026-12-31_s02_agreement.md)
- v0.1 / 2026-12-31 (S01): prior-art gate resolved, SCIN loader, four-label harmonisation.
  [handoff](docs/handoffs/2026-12-31_s01_gate_loader_harmonise.md)
- v0 / 2026-12-31 (S00): scope chosen, SCIN distributions computed, repo scaffold.
  [handoff](docs/handoffs/2026-12-31_s00_planning.md)
