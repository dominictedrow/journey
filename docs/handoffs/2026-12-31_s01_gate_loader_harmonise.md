# Handoff S01: prior-art gate, loader, harmonisation

**Date:** 2026-12-31 | **Session:** S01 | **Commit:** `91b3a47` | **Pushed:** yes

## Done
- **Ran the S01 prior-art gate. It passed, but the headline moved** (D-011, RESEARCH §9).
  Annotator-geography variation in Monk labels is already published; fairness-verdict
  sensitivity to the stratifying label is not. The second question is now the contribution.
- `src/skin_tone_labels/load.py` — fetch and cache `scin_cases.csv` and `scin_labels.csv`
  from the public bucket into the gitignored `data/`.
- `src/skin_tone_labels/harmonize.py` — one tidy frame keyed by `case_id`: four tone labels
  as integers, D-003 bins as ordered categoricals, a three-valued status column per label,
  condition-label presence and rater counts.
- `tests/test_distributions.py` (network) — reproduces RESEARCH §2 and §4 exactly.
- `tests/test_harmonize_units.py` (offline) — the tie rule, missingness split and bins on
  synthetic frames, so the fast suite actually covers the logic.
- Decided D-012 (dermatologist Fitzpatrick → modal, ties darker) and D-013 (missingness
  stays three-valued), both of which S01 was asked to decide.

## Verified
```
conda run -n ceo_stim python -m pytest -q                        -> 52 passed in 1.71s
conda run -n ceo_stim python -m pytest -m "not slow and not network" -q
                                                                 -> 34 passed, 18 deselected
conda run -n ceo_stim ruff check .                               -> All checks passed!
```
Both CSVs fetched live: `scin_cases.csv` 1,293,926 bytes, `scin_labels.csv` 895,734 bytes,
5,033 rows each. Every number in RESEARCH §2 reproduces from this repo's own code, including
Monk 6-10 at 455 (US) vs 115 (India) and Fitzpatrick VI at 143 self-reported vs 69
dermatologist. §4 joins reproduce: Monk India 3,055, Monk US 3,050, dermatologist rater 1
2,891, self-report 1,464, condition labels 3,061, rater split 2,409 / 652.

**NOT verified**
- RESEARCH §3's agreement percentages. Still the delegated pass's numbers; S02 recomputes
  them with ordinal statistics.
- "Validity of two subjective skin tone scales and its implications on healthcare model
  fairness" (PMC12494915) was seen only as a search abstract. Its title is the closest thing
  to a collision with D-011; **read it properly in S02** before the novelty claim is relied on.
- The prior-art check was four searches plus one full paper read, not a systematic review.
  Re-check before any submission.
- No model, no features, no fairness metric exists yet.

## Broken or unfinished
- Nothing broken. S01's scope is complete.
- `fst_derm_*_status` reports every ungraded dermatologist cell as `ungradable` rather than
  `missing`, because SCIN sets the gradability flag to `NO` on all 731 of them. Accurate,
  but it means `missing` is always 0 for those columns; don't read that as a bug in S02.
- Project name still provisional.

## Learned the hard way
- **An unlabelled case carries the literal string `{}`, not an empty cell.** Testing
  `weighted_skin_condition_label != ""` marks all 5,033 cases as labelled instead of 3,061.
- **`dermatologist_gradable_for_skin_condition_*` is a different vocabulary from
  `dermatologist_gradable_for_fitzpatrick_skin_type_*`.** The first is a three-valued enum
  (`DEFAULT_YES_IMAGE_QUALITY_SUFFICIENT` / `NO_IMAGE_QUALITY_INSUFFICIENT` /
  `YES_IMAGE_QUALITY_SUFFICIENT_NO_DISCERNIBLE_PATHOLOGY`), the second is `YES`/`NO`. A
  shared parser silently returns all-NA on the first.
- Fitzpatrick values are `FST1`..`FST6` plus `NONE_IDENTIFIED`; Monk values are bare `1`..`10`.
  Monk gradability is `True`/`False`, Fitzpatrick gradability is `YES`/`NO`. Four vocabularies
  in two files.
- `read_csv(..., keep_default_na=False, na_values=[])` matters here. Default NA inference
  treats empty cells inconsistently across columns and quietly moves denominators.
- Collapsing dermatologist raters to a modal value is strictly better than rater 1: 68 cases
  across the dataset were graded by rater 2 or 3 but not rater 1, 48 of them inside the
  labelled set. No sample is lost either way.
- RESEARCH §4 implied the four-way sample was ~1,464. It is **1,412**; 1,464 was the
  self-report count alone. Corrected in the doc and pinned by a test.

## Next exact step
Start **S02**. First read PMC12494915 in full and record whether it collides with D-011.
Then write `src/skin_tone_labels/agreement.py` against the interface in `docs/PLAN.md` S02:
pairwise quadratic-weighted Cohen's kappa, Krippendorff's alpha, and signed mean difference
with Bland-Altman limits over the four labels, comparing like scale with like. Build
`tests/test_agreement.py` on synthetic cases with known answers first (perfect agreement,
perfect disagreement, constant offset), then recompute and correct RESEARCH §3.
