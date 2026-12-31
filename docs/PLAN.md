# Plan

One section per session. Each session ends shippable: fast tests green, handoff written,
branch pushed.

---

## S01 — Prior art, loading, harmonisation

**Gate first.** Run the prior-art check (`docs/RESEARCH.md` §8.1) before writing code. Two
questions: has anyone published on Monk-scale annotator-geography variation, and has anyone
published on fairness-conclusion sensitivity to the choice of skin-tone label? If both are
taken, stop and talk to Dom before continuing.

**Files**
- `src/skin_tone_labels/load.py` — fetch `dataset/scin_cases.csv` and `dataset/scin_labels.csv`
  from the public bucket into `data/`, cache, return DataFrames. Network-marked test.
- `src/skin_tone_labels/harmonize.py` — one tidy frame keyed by `case_id` with columns:
  `fst_self`, `fst_derm_1..3`, `fst_derm_modal`, `monk_us`, `monk_india`, plus the binned
  versions per D-003, plus `has_condition_label`.
- `tests/test_distributions.py` — reproduce the tables in `docs/RESEARCH.md` §2 exactly.

**Decide and record:** whether the dermatologist Fitzpatrick value is rater 1, the modal, or
the mean (RESEARCH §8.2). Handle Monk tone 10 having 2 cases (US) and 0 (India).

**Subagents:** none. This is the shared interface; write it yourself.

---

## S02 — Agreement statistics

**Files**
- `src/skin_tone_labels/agreement.py` — pairwise over all four labels: quadratic-weighted
  Cohen's kappa, Krippendorff's alpha, signed mean difference with Bland-Altman limits,
  exact and within-one rates (reported but never used alone).
- `tests/test_agreement.py` — synthetic cases with known answers, including perfect
  agreement, perfect disagreement and a constant offset.

Monk (1-10) and Fitzpatrick (I-VI) are different scales. Compare like with like; if you map
between them, record the mapping as a decision and show the result both ways.

Expected output: a table reproducing and correcting RESEARCH §3, which currently holds only
exact-match percentages from a delegated pass.

**Subagent A:** the statistics module against a written interface. **Subagent B:** none.

---

## S03 — The classifier to be audited

Deliberately ordinary (D-001). Frozen pretrained features plus a linear probe, 2-3 backbone
variants so conclusions are not about one model. Target is the condition label; train on the
weighted differential as a soft target.

**Files**
- `src/skin_tone_labels/features.py` — extract and cache frozen embeddings. Runs through
  `scripts/heavy.py`.
- `src/skin_tone_labels/classify.py` — probe training, cross-validated, seeded.

Keep the split fixed and stratified by condition, never by tone label. Save per-case
predictions to `data/preds_<backbone>.parquet`; everything downstream reads those.

**Subagent A:** feature extraction. **Subagent B:** probe training and CV.

---

## S04 — Stratified fairness metrics

**Files**
- `src/skin_tone_labels/fairness.py` — accuracy, balanced accuracy, macro AUC and TPR per
  stratum, gap between the lightest and darkest bin, all with bootstrap CIs (D-004). The
  stratification label is an argument, not a constant.
- `tests/test_fairness.py` — synthetic data with a known injected gap.

The deliverable is one table per stratification label, side by side. Three things to look
at: does the gap's magnitude change, does its ordering change, and does the set of cases
called "darkest" change enough to move which subgroup looks underserved.

---

## S05 — Audit round 1

`code-reviewer` over everything so far. Specific things to hunt: leakage between feature
extraction and probe training, bootstrap resampling at the wrong unit (must be case, not
image — cases have up to 3 images), silent dropping of empty labels changing the denominator
between tables, and any point estimate printed without an interval.

---

## S06 — Streamlit app

One dropdown for the stratification label, and the fairness picture moves. That is the whole
demo and it should be immediately legible: same model, same predictions, different verdict.
Also show the four label distributions and the agreement matrix.

---

## S07 — Write-up

A paper-shaped README: the question, the four labels, agreement, the fairness tables, and a
limitations section that leads with the thin darkest strata rather than burying them. Include
the Fitzpatrick-as-UV-response argument (RESEARCH §6) — it is the spine, not a footnote.
