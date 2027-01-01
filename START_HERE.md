# START HERE

> Read this first every session, then the newest file in `docs/handoffs/`, then this
> session's section in `docs/PLAN.md`.

**Project:** Dermatology fairness audits stratify by skin tone. SCIN carries four different
measurements of skin tone for the same photographs, and they disagree. This measures how
much, and whether the fairness verdict changes depending on which one you pick.

---

## CURRENT CHECKPOINT: v0.6 / 2026-12-31 (S05 audited, S06 app built)

| | |
|---|---|
| **Done** | Audit round 1 with every finding verified and fixed; tie rule corrected and split regenerated; Holm plus replication rule (D-029); Streamlit app |
| **App state** | Full pipeline, plus `verdict.py`, `view.py`, `app/streamlit_app.py` |
| **Tests** | 182 pass (142 fast, 40 network/slow). `ruff check` clean |
| **Last handoffs** | [S05](docs/handoffs/2026-12-31_s05_audit.md), [S06](docs/handoffs/2026-12-31_s06_app.md) |
| **Windows box** | Not needed |

### Where the result stands now
The S04 headline did not survive the audit. Under the pre-registered D-029 bar, **no label pair
moves the verdict**. The self-vs-dermatologist Fitzpatrick contrast is negative on every model
and metric but fails Holm on both working backbones. Single-label audits still disagree: on
each working backbone exactly one of the four labels reports a disparity against darker skin,
and it is a different label each time. The honest finding (RESEARCH §10.4): at SCIN's scale a
fairness audit can't tell whether its verdict depends on the label, and its verdict visibly
changes with the label.

### Next exact task
S07 is skipped (D-030); the README now has its limitations section. Next is **Final: polish
and ship**: a last read of the README top to bottom against RESEARCH §10, then decide with Dom
whether the branch is done. Known small leftovers: usable-resample counts aren't surfaced in
`_percentiles`, and chart colours are unchecked in dark mode.

### Open questions for Dom
- Project name is still provisional.
- `Other` is now 52.5% of evaluation labels (D-028). Balanced accuracy and macro AUC stay the
  metrics.

---

## Session map
- [x] S01 Prior art, data loading, label harmonisation, reproduce the distributions
- [x] S02 Agreement statistics (weighted kappa, Krippendorff alpha, Bland-Altman)
- [x] S03 Condition classifier (linear probes on frozen features, 3 variants)
- [x] S04 Stratified fairness metrics with bootstrap CIs, swappable stratification label
- [x] S05 Audit round 1
- [x] S06 Streamlit app: change the stratification label, watch the verdict move
- [~] S07 Write-up: skipped by Dom (D-030); README limitations section written instead
- [ ] Final: polish and ship

## Prior checkpoints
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
