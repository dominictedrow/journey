# START HERE

> Read this first every session, then the newest file in `docs/handoffs/`, then this
> session's section in `docs/PLAN.md`.

**Project:** Dermatology fairness audits stratify by skin tone. SCIN carries four different
measurements of skin tone for the same photographs, and they disagree. This measures how
much, and whether the fairness verdict changes depending on which one you pick.

---

## CURRENT CHECKPOINT: v0.2 / 2026-12-31 (S02, labels measured)

| | |
|---|---|
| **Done** | Agreement measured with ordinal statistics; the thesis now has evidence before any model exists |
| **App state** | `load.py`, `harmonize.py`, `agreement.py`. No model, no fairness metric, no UI |
| **Tests** | 106 pass (70 offline, 36 network/slow). `ruff check` clean |
| **Last handoff** | [S02](docs/handoffs/2026-12-31_s02_agreement.md) |
| **Windows box** | Not needed. Linear probes on frozen features run on the Mac |

### What S02 found
Monk US vs India have the **highest** agreement in the table (kappa 0.632) — better than two
dermatologists agreeing with each other — and still disagree about who is in the darkest
stratum: 206 cases vs 51, sharing 42, **Jaccard 0.195**. Fitzpatrick V-VI, self vs
dermatologist, is worse at 0.160. So "the labels agree well enough" is not a defence, and the
S04 fairness tables have a reason to differ that is already measured.

Second finding: the two columns both called "Fitzpatrick" are not the same measurement.
Self-reported correlates with Monk tone at Spearman 0.284, dermatologist-estimated at 0.554.
A clinician reading a photograph rates pigmentation; the self-report instrument asks about
sun response. That moves `docs/RESEARCH.md` §6 from [U] to supported and makes it the spine
of the write-up rather than a footnote.

PMC12494915 was read in full and **does not collide** with D-011. It is now the best citation
for why the question matters: its own conclusion calls for this experiment without running it.

### Next exact task
Start **S03**, the classifier to be audited — deliberately ordinary (D-001). Write
`src/skin_tone_labels/features.py`: frozen embeddings over the 3,061 condition-labelled
cases, one backbone at a time through `scripts/heavy.py`, cached to `data/`. **Fix the split
before any model runs**: stratified by condition, never by tone label, seeded and written to
disk so S04 reads the same one. Then `classify.py` for the linear probe, per-case predictions
to `data/preds_<backbone>.parquet`.

### Open questions for Dom
- Project name is provisional; say the word and it gets renamed.
- S02 went beyond its plan: `subgroup_overlap` and `agreement_by_band` were added because the
  planned coefficients turned out not to carry the finding. Flagging the scope change.
- PLAN S02 assigned the statistics module to a subagent and I wrote it myself. Reasoning in
  the handoff; say if you want the plan's subagent allocation followed more literally in S03.

---

## Session map
- [x] S01 Prior art, data loading, label harmonisation, reproduce the distributions
- [x] S02 Agreement statistics (weighted kappa, Krippendorff alpha, Bland-Altman)
- [ ] S03 Condition classifier (linear probes on frozen features, 2-3 variants)
- [ ] S04 Stratified fairness metrics with bootstrap CIs, swappable stratification label
- [ ] S05 Audit round 1
- [ ] S06 Streamlit app: change the stratification label, watch the verdict move
- [ ] S07 Write-up, plots, limitations
- [ ] Final: polish and ship

## Prior checkpoints
- v0.1 / 2026-12-31 (S01): prior-art gate resolved, SCIN loader, four-label harmonisation.
  [handoff](docs/handoffs/2026-12-31_s01_gate_loader_harmonise.md)
- v0 / 2026-12-31 (S00): scope chosen, SCIN distributions computed, repo scaffold.
  [handoff](docs/handoffs/2026-12-31_s00_planning.md)
