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
(455 vs 115), on identical photographs.** Gradability is ~99.6% for both pools, so this is
not a coverage artifact. This is a *quantification*, not a discovery: annotator-region
variation in Monk labels is already published (§9.1). What is new here is the magnitude, the
domain, and the consequence for subgroup size. Do not write this up as an original finding.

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
| Dermatologist Fitzpatrick, modal over raters (D-012) | 2,939 |
| Dermatologist Fitzpatrick, rater 1 only | 2,891 |
| Self-reported Fitzpatrick | **1,464** |

Self-report is the binding constraint. **Corrected in S01:** the full four-way comparison
runs on **1,412** cases, not the ~1,464 implied here before. 1,464 is the self-report count
alone; 52 of those cases are missing one of the other three tone labels. Both numbers are
pinned by `tests/test_distributions.py`.

Collapsing the dermatologist raters to a modal value rather than taking rater 1 recovers 48
cases inside the labelled set (2,939 vs 2,891) and 68 across all 5,033, because 68 cases were
graded by rater 2 or 3 but not rater 1.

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

1. ~~**Prior art.**~~ **Resolved in S01, see §9.** Annotator-geography variation is
   published; fairness-conclusion sensitivity to the choice of skin-tone label is not. The
   contribution moved to the second question (D-011).
2. Does the dermatologist Fitzpatrick label need to be the modal, mean or rater-1 value?
   Decide and record.
3. Monk tone 10 has 2 cases (US) and 0 (India). Confirm the binning handles empty cells.

## 9. Prior art [checked 2026-12-31, S01 gate]

Four web searches plus a full read of the central paper. This resolves the S01 gate. The
searches were not an exhaustive survey; treat the "nobody has done X" claims as "not found
in a focused search", and re-check before any submission.

### 9.1 Monk-scale annotator-geography variation: PUBLISHED [C, paper read]

Schumann et al., *Consensus and Subjectivity of Skin Tone Annotation for ML Fairness*,
NeurIPS 2023 Datasets & Benchmarks. https://arxiv.org/abs/2305.09073

What it establishes, in its own terms:
- Crowdsourced annotators in India, the Philippines, Brazil, Hungary and Ghana, 5
  replications per region, 25 annotations per image. MANOVA with annotator region as the
  independent variable: "subject annotations were a significantly high predictor of the
  region of the annotators" (Pillai's trace = 1.97, p<0.05). Open Images: V²=0.0766, p<0.05.
- A **US vs India** comparison exists but is small and separate: 5 professional
  photographers per country, 19 MST-E images, twice each, per-image Mann-Whitney U.
  Significant on 3 of 19 images. India annotated lighter (MST3-5), the US darker (MST5-7).
  The authors call this "suggestive evidence".
- Agreement is reported as ICC (per-subject 0.86-0.94), **not** weighted kappa or
  Krippendorff's alpha. No per-region means, mean shifts or effect sizes in the body text.
- Imagery is general face and portrait (MST-E from TONL, 1,515 images, 19 subjects; plus
  86,809 Open Images faces). **Not dermatology.** The authors deliberately rejected
  dermatologist annotators: they "did not want experts who were practiced in reviewing
  images taken under highly controlled conditions for medical issues".

So §2's US/India split is not new as a phenomenon. It is new as a measurement: 5,033
dermatology images against their 19, full annotator pools rather than 5-per-side, and an
effect size (4x in tones 6-10) where they report only significance. Cite Schumann as the
source of the claim and position §2 as domain-specific confirmation at scale.

### 9.2 Fairness-verdict sensitivity to the stratifying label: NOT FOUND [S]

This is the contribution (D-011).

- Schumann et al. **do not test it.** They train and evaluate no model and run no disparity
  analysis. Their own stated limitation: "future work should focus on usefulness of the
  annotations in fairness analysis or mitigations." This repo is that future work, so the
  framing is theirs, not a stretch.
- Scale-comparison work in dermatology compares the *reliability* of Monk vs Fitzpatrick and
  the accuracy of predicting each, but stops short of swapping the label inside a fairness
  audit and watching the verdict move. Closest: "Beyond Fitzpatrick" (npj Digit. Med. 2025,
  https://www.nature.com/articles/s41746-025-01770-4), a prospective-comparative scale
  evaluation (https://pmc.ncbi.nlm.nih.gov/articles/PMC12749783/), and "Validity of two
  subjective skin tone scales and its implications on healthcare model fairness"
  (https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12494915/) — read that last one properly in
  S02, the title is the closest thing to a collision and only the abstract was seen.
- The general ML-fairness literature does run this analysis, but **under assumed error
  rates**, because no ground truth is available: *The Fragility of Fairness* (NeurIPS 2024,
  https://arxiv.org/abs/2410.09600) varies a proxy-error sensitivity parameter; *Weak Proxies
  are Sufficient and Preferable for Fairness with Missing Sensitive Attributes* (ICML 2023,
  https://arxiv.org/abs/2210.03175) bounds disparity error by proxy error; *Measuring
  Fairness of Rankings under Noisy Sensitive Information* (FAccT 2022) argues proxy-based
  fairness assessment is impossible without assumptions.

**This is the gap and the strongest available framing.** That literature assumes an error
rate because it has no ground truth. SCIN supplies four real, simultaneous measurements of
the same construct on the same photographs, so the sensitivity analysis can be run on
observed disagreement instead of a simulated parameter. Write the paper against that line of
work, not against the derm scale-comparison papers.

### 9.3 Also worth citing [S]

- *Which Skin Tone Measures Are the Most Inclusive?* ACM, https://dl.acm.org/doi/10.1145/3632120
- FACET (https://arxiv.org/abs/2309.00035) for a fairness benchmark that ships MST labels.
- Fitzpatrick17k's own internal disagreement: `fitzpatrick_scale` vs `fitzpatrick_centaur`
  match exactly 47.9% of the time over 15,230 images (§7). Corroborates §3.
