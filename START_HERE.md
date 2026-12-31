# START HERE

> Read this first every session, then the newest file in `docs/handoffs/`, then this
> session's section in `docs/PLAN.md`.

**Project:** Dermatology fairness audits stratify by skin tone. SCIN carries four different
measurements of skin tone for the same photographs, and they disagree. This measures how
much, and whether the fairness verdict changes depending on which one you pick.

---

## CURRENT CHECKPOINT: v0.3 / 2026-12-31 (S03, the model to be audited exists)

| | |
|---|---|
| **Done** | Three frozen backbones, a fixed condition-stratified split, and out-of-fold per-case predictions for all three |
| **App state** | `load.py`, `harmonize.py`, `agreement.py`, `targets.py`, `features.py`, `classify.py`. No fairness metric, no UI |
| **Tests** | 143 pass (105 fast, 38 network/slow). `ruff check` clean |
| **Last handoff** | [S03](docs/handoffs/2026-12-31_s03_classifier.md) |
| **Windows box** | Still not needed. Probes train in ~8s each from cached features |

### What S03 produced
`data/preds_<backbone>.parquet` for all three backbones: 3,061 rows each, one per case, 11
`pred_<class>` columns per D-018, out-of-fold against the five-fold seeded split. Metrics are
balanced accuracy and macro AUC, never raw accuracy, because `Other` is 44.7% of cases.

| backbone | balanced acc | macro AUC | top-3 |
|---|---|---|---|
| clip-vit-b32 | 0.241 | 0.753 | 0.744 |
| dinov2-small | 0.224 | 0.736 | 0.751 |
| resnet50 | 0.135 | 0.593 | 0.511 |

This is deliberately an ordinary classifier (D-001) and must not be tuned. ResNet-50 is weak
enough that D-021 now fixes how it is read: a noise floor and a control, never a standalone
fairness finding.

### Next exact task
Start **S04**, the stratified fairness metrics. Write `src/skin_tone_labels/fairness.py`
reading `data/preds_<backbone>.parquet`, with the stratification label **swappable** across
the four tone columns — that swap is the whole experiment. Bootstrap confidence intervals on
every gap (D-004), both denominators from D-017 reported side by side (all 3,061 cases, and
the 1,412 four-way-complete cases as the secondary common-sample analysis), and D-013's
three-valued missingness shown as separate counts in every table. Say the stratum size next
to every dark-end number.

### Open questions for Dom
- Project name is still provisional.
- ResNet-50 at macro AUC 0.593 is barely above chance. D-021 keeps it as a control rather
  than dropping it or tuning it; say if you would rather it went.
- S03 ran the probes directly instead of through `scripts/heavy.py`, since cached features
  make each one an 8-second CPU job. Extraction still went through the queue.

---

## Session map
- [x] S01 Prior art, data loading, label harmonisation, reproduce the distributions
- [x] S02 Agreement statistics (weighted kappa, Krippendorff alpha, Bland-Altman)
- [x] S03 Condition classifier (linear probes on frozen features, 3 variants)
- [ ] S04 Stratified fairness metrics with bootstrap CIs, swappable stratification label
- [ ] S05 Audit round 1
- [ ] S06 Streamlit app: change the stratification label, watch the verdict move
- [ ] S07 Write-up, plots, limitations
- [ ] Final: polish and ship

## Prior checkpoints
- v0.2 / 2026-12-31 (S02): agreement measured with ordinal statistics. Monk US vs India reach
  the table's highest kappa (0.632) and still disagree about the darkest stratum, Jaccard
  0.195; the two "Fitzpatrick" columns are not the same measurement (Spearman 0.284 vs 0.554
  against Monk tone).
  [handoff](docs/handoffs/2026-12-31_s02_agreement.md)
- v0.1 / 2026-12-31 (S01): prior-art gate resolved, SCIN loader, four-label harmonisation.
  [handoff](docs/handoffs/2026-12-31_s01_gate_loader_harmonise.md)
- v0 / 2026-12-31 (S00): scope chosen, SCIN distributions computed, repo scaffold.
  [handoff](docs/handoffs/2026-12-31_s00_planning.md)
