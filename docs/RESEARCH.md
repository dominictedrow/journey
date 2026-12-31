# Research notes

Everything below was gathered on 2026-12-31. Tags: **[C]** confirmed against a primary
source or computed from the downloaded files, **[S]** secondary source only,
**[U]** unconfirmed or inferred.

The numbers in "Label distributions" were computed directly from the public SCIN CSVs,
not taken from a paper. Recompute them in S01 and treat any mismatch as a bug.

---

## 1. Why this project exists

Dermatology fairness work almost always stratifies model performance by Fitzpatrick skin
type and reports a gap between light and dark strata. SCIN is the only public dermatology
dataset that carries **four** measurements of skin tone for the same images:

| Label | Column(s) | Who produced it |
|---|---|---|
| Self-reported Fitzpatrick | `fitzpatrick_skin_type` (in `scin_cases.csv`) | the person in the photo, via sun-response questions |
| Dermatologist Fitzpatrick | `dermatologist_fitzpatrick_skin_type_label_{1,2,3}` | up to 3 of 10 US board-certified dermatologists |
| Monk Skin Tone, US | `monk_skin_tone_label_us` | annotators in the US |
| Monk Skin Tone, India | `monk_skin_tone_label_india` | annotators in India |

If those four disagree substantially, then the fairness gap a paper reports is partly an
artifact of which label it happened to stratify by. That is the question this repo answers.

## 2. Label distributions [C, computed from the public CSVs]

All 5,033 cases. Fitzpatrick:

| Type | Self-reported | Dermatologist (rater 1) |
|---|---|---|
| I | 188 | 391 |
| II | 542 | 1,432 |
| III | 661 | 1,332 |
| IV | 427 | 719 |
| V | 214 | 359 |
| VI | **143** | **69** |
| empty | 2,530 | 731 |
| NONE_IDENTIFIED | 328 | - |

Dermatologists assign type VI to about half as many people as describe themselves that
way, while assigning I and II far more freely.

Monk Skin Tone, same images, two rater pools:

| Tone | US | India |
|---|---|---|
| 1 | 577 | 187 |
| 2 | 1,660 | 2,427 |
| 3 | 1,265 | 1,591 |
| 4 | 687 | 522 |
| 5 | 361 | 177 |
| 6 | 248 | 63 |
| 7 | 137 | 35 |
| 8 | 57 | 14 |
| 9 | 11 | 3 |
| 10 | 2 | 0 |
| empty | 28 | 14 |

**US raters place roughly four times as many images in tones 6-10 as India-based raters do
(455 vs 115), on identical photographs.** This is the headline result and it was sitting in
the public data. Gradability is ~99.6% for both pools, so this is not a coverage artifact.

## 3. Agreement already measured [S, from the delegated research pass]

| Comparison | Pairs | Exact match | Within one type |
|---|---|---|---|
| Self vs dermatologist rater 1 | 1,878 | 31% | 73% |
| Self vs rater 2 | 559 | 27% | 67% |
| Self vs rater 3 | 554 | 30% | 70% |
| Dermatologist vs dermatologist | ~577 | 40-44% | 82-88% |

Self-reports run 0.26-0.49 types darker than dermatologist estimates. Recompute all of this
in S01 with proper ordinal statistics, not exact-match percentages.

## 4. Usable sample sizes [C, computed]

3,061 of 5,033 cases carry a non-empty `weighted_skin_condition_label`. Of those:

| Also has | Cases |
|---|---|
| Monk, India | 3,055 |
| Monk, US | 3,050 |
| Dermatologist Fitzpatrick | 2,891 |
| Self-reported Fitzpatrick | **1,464** |

Self-report is the binding constraint, so the full four-way comparison runs on ~1,464
complete cases.

**The darkest strata are thin.** Dermatologist FST VI is 69 cases; Monk 8-10 is 70 (US) and
17 (India). Per-stratum model accuracy cannot be estimated reliably at those sizes. Two
consequences, both decided in `DECISIONS.md`:

- bin the scales before measuring model performance (D-003), and
- bootstrap every interval and publish the width (D-004).

Note the recursion, which is the thesis in miniature: **the size of the darkest subgroup
itself depends on who labeled it.**

## 5. SCIN dataset facts [C unless tagged]

- 5,033 cases, release 1.0.0; `scin_cases.csv` holds 10,407 image path references
  (10,381 unique); the bucket holds 10,379 objects, about 12.6 GB.
- Cases with 1 / 2 / 3 images: 1,948 / 796 / 2,289.
- Known defects: 15 duplicate images appearing 42 times, one missing image, 48 cases marked
  gradable with no label.
- Public bucket: `dx-scin-public-data`. Files used here:
  `dataset/scin_cases.csv`, `dataset/scin_labels.csv`.
- Schema doc: https://github.com/google-research-datasets/scin/blob/main/dataset_schema.md
  (it omits the `on_` in `dermatologist_skin_condition_on_label_name`).
- Paper: https://jamanetwork.com/journals/jamanetworkopen/fullarticle/2826506

### Condition labels
- The differential **is** weighted: each dermatologist gives up to 3 conditions with
  confidence 1-5; within a rater, weights are inverse rank (1, 1/2, 1/3), summed across
  raters, then normalised. Confidence only affects ranking.
- `weighted_skin_condition_label` is a dict, e.g. `{'Eczema': 0.41, 'Psoriasis': 0.41}`.
- Condition names and confidences are pooled across raters, with **no per-rater column**, so
  inter-rater agreement on *condition* cannot be measured directly. Skin type is per-rater.
- 2,409 of 3,061 labelled cases have only one rater; 652 have three.
- **There is no atopic dermatitis label.** None of the 370 label strings contains "atop".
  Eczema is the nearest class.

### Structured metadata available as covariates
`age_group`, `sex_at_birth`, `race_ethnicity_*`, `combined_race`, `condition_duration`
(4,036 cases), `textures_*`, `body_parts_*` (12 flags), `condition_symptoms_*`,
`other_symptoms_*`, `image_{1,2,3}_shot_type` (CLOSE_UP / AT_AN_ANGLE / AT_DISTANCE).
`age_group` is AGE_UNKNOWN in 2,864 cases and `sex_at_birth` unspecified in 2,559.
There is **no prior-treatment field**.

### Licence [C, read in full]
SCIN Data Use License: worldwide, royalty-free, irrevocable; reproduce, share and adapt.
**No non-commercial clause.** Conditions: attribution, indicate modifications, link the
licence, impose no downstream restrictions, and do not attempt re-identification. Model
weights are not mentioned. A third-party repo calling it "CC BY 4.0" is wrong.

This is why SCIN is the only base used here (D-002).

## 6. Why the Fitzpatrick scale argument matters

Fitzpatrick built the scale in 1975 to classify **UV response** - burning and tanning
propensity - for phototherapy dosing. It was not designed as a pigmentation measure or a
proxy for race.

SCIN's self-report is derived from sun-response questions, which is the instrument used as
intended. A dermatologist estimating type from a photograph is using it off-label.

So the usual assumption, that expert labels are ground truth and self-report is noise, may
be backwards here. This argument is the spine of the write-up. [U as a claim about what the
field assumes; the 1975 origin and purpose are well established]

## 7. Datasets deliberately NOT used

| Dataset | Reason |
|---|---|
| Fitzpatrick17k | 12,672 of 16,577 URLs (DermaAmin) are dead - confirmed 301 then 404, including with a browser user agent. The live Atlas Dermatologico images are "All Rights Reserved" and the repo is CC BY-NC-SA 3.0. Independent audits find ~1,400 duplicate pairs and an estimated 32% label errors. |
| DDI | Stanford research-use agreement: non-commercial, bans derivative works. |
| SkinCAP | CC BY-NC-SA 4.0 and includes DDI images. |
| PASSION, DermaCon-IN | Non-commercial. |
| SkinCon | Concept annotations are presence/absence only, not severity; also built on Fitzpatrick17k. |

Fitzpatrick17k's `fitzpatrick_scale` vs `fitzpatrick_centaur` columns agree exactly only
47.9% of the time (91.0% within one) across 15,230 images - a useful corroborating statistic
to cite even though the images are unusable here. [C]

## 8. Open questions for S01

1. **Prior art.** Has anyone published on Monk-scale annotator-geography variation, or on
   fairness-conclusion sensitivity to the choice of skin-tone label? Not yet searched. This
   is the one finding that could sink the novelty claim - check it before writing code.
2. Does the dermatologist Fitzpatrick label need to be the modal, mean or rater-1 value?
   Decide and record.
3. Monk tone 10 has 2 cases (US) and 0 (India). Confirm the binning handles empty cells.
