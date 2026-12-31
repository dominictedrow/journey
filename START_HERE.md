# START HERE

> Read this first every session, then the newest file in `docs/handoffs/`, then this
> session's section in `docs/PLAN.md`.

**Project:** Dermatology fairness audits stratify by skin tone. SCIN carries four different
measurements of skin tone for the same photographs, and they disagree. This measures how
much, and whether the fairness verdict changes depending on which one you pick.

---

## CURRENT CHECKPOINT: v0.1 / 2026-12-31 (S01, gate passed, data layer in)

| | |
|---|---|
| **Done** | Prior-art gate resolved, SCIN loader, four-label harmonisation, distributions pinned |
| **App state** | Data layer only: `load.py` + `harmonize.py`. No model, no metrics, no UI |
| **Tests** | 52 pass (34 offline, 18 network). `ruff check` clean |
| **Last handoff** | [S01](docs/handoffs/2026-12-31_s01_gate_loader_harmonise.md) |
| **Windows box** | Not needed. Linear probes on frozen features run on the Mac |

### The contribution, as of the S01 gate
Monk annotator-geography variation is **already published** (Schumann et al., NeurIPS 2023;
`docs/RESEARCH.md` §9.1), so the 455-vs-115 split is a quantification in a new domain, cited
to them, not a discovery. The untaken question, and now the headline, is whether the
**fairness verdict itself moves** when you swap the stratifying label (§9.2, D-011). Frame it
against the proxy-error fairness literature, which runs this analysis under assumed error
rates because it has no ground truth; SCIN has four real simultaneous measurements.

### Next exact task
Start **S02**. First read PMC12494915 ("Validity of two subjective skin tone scales and its
implications on healthcare model fairness") in full and record whether it collides with
D-011 — only its abstract has been seen and its title is the closest thing to a collision.
Then write `src/skin_tone_labels/agreement.py` per `docs/PLAN.md` S02, test-first on
synthetic cases, and recompute `docs/RESEARCH.md` §3 with ordinal statistics.

### Open questions for Dom
- Project name is provisional; say the word and it gets renamed.
- The restated contribution (D-011) is a real narrowing. The repo still has a strong
  question, but the "sitting in the public data" headline belongs to Google's paper.

---

## Session map
- [x] S01 Prior art, data loading, label harmonisation, reproduce the distributions
- [ ] S02 Agreement statistics (weighted kappa, Krippendorff alpha, Bland-Altman)
- [ ] S03 Condition classifier (linear probes on frozen features, 2-3 variants)
- [ ] S04 Stratified fairness metrics with bootstrap CIs, swappable stratification label
- [ ] S05 Audit round 1
- [ ] S06 Streamlit app: change the stratification label, watch the verdict move
- [ ] S07 Write-up, plots, limitations
- [ ] Final: polish and ship

## Prior checkpoints
- v0 / 2026-12-31 (S00): scope chosen, SCIN distributions computed, repo scaffold.
  [handoff](docs/handoffs/2026-12-31_s00_planning.md)
