# START HERE

> Read this first every session, then the newest file in `docs/handoffs/`, then this
> session's section in `docs/PLAN.md`.

**Project:** Dermatology fairness audits stratify by skin tone. SCIN carries four different
measurements of skin tone for the same photographs, and they disagree. This measures how
much, and whether the fairness verdict changes depending on which one you pick.

---

## CURRENT CHECKPOINT: v1.0 / 2026-12-31 (plan complete, branch shipped)

| | |
|---|---|
| **Done** | Every planned session: S07 skipped by Dom (D-030), final polish done |
| **App state** | Pipeline, verdict, app. `streamlit run app/streamlit_app.py` on 8501 |
| **Tests** | 183 pass. `ruff check` clean |
| **Last handoff** | [Final](docs/handoffs/2026-12-31_final_polish.md) |

### Result in one paragraph
On each working backbone, one of the four skin-tone labels leads a single-label audit to report
a disparity against darker skin and the other three don't, with a different label each time.
Under the pre-registered D-029 bar, no pair of labels can be shown to genuinely differ,
because the darkest common-sample strata hold 247, 82, 35 and 9 cases. At SCIN's scale a
fairness audit can't tell whether its verdict depends on the label, and its verdict visibly
changes with the label. RESEARCH §10.

### Next exact task
None scheduled. Open for Dom: add a LICENSE (the README says MIT but there's no file), the
project name, and whether to pursue a second dataset.

---

## Session map
- [x] S01 Prior art, data loading, label harmonisation, reproduce the distributions
- [x] S02 Agreement statistics (weighted kappa, Krippendorff alpha, Bland-Altman)
- [x] S03 Condition classifier (linear probes on frozen features, 3 variants)
- [x] S04 Stratified fairness metrics with bootstrap CIs, swappable stratification label
- [x] S05 Audit round 1
- [x] S06 Streamlit app: change the stratification label, watch the verdict move
- [~] S07 Write-up: skipped by Dom (D-030); README limitations section written instead
- [x] Final: polish and ship

## Prior checkpoints
- v0.6 / 2026-12-31 (S05-S06): audit, corrections, D-029 bar, app.
  [S05](docs/handoffs/2026-12-31_s05_audit.md) [S06](docs/handoffs/2026-12-31_s06_app.md)
- v0.4 / 2026-12-31 (S04): fairness metrics and paired contrast. Headline -0.227 on CLIP,
  later shown fragile by S05. [handoff](docs/handoffs/2026-12-31_s04_fairness.md)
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
