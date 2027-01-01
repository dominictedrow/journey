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

## 3. Agreement, measured in this repo [C, computed in S02]

Recomputed from `src/skin_tone_labels/agreement.py`, with 2,000 case-level bootstrap draws.
The delegated pass's exact-match percentages **were correct** and are reproduced to within
rounding; they were incomplete, not wrong. Everything below is pinned by
`tests/test_agreement_real.py`.

Quadratic-weighted Cohen's kappa and ordinal Krippendorff's alpha, 95% CIs in brackets:

| Comparison | Pairs | Weighted kappa | Ordinal alpha | Bias (a-b) | 95% limits of agreement | Exact | Within one |
|---|---|---|---|---|---|---|---|
| Self vs dermatologist, modal | 1,935 | 0.310 [0.269, 0.349] | 0.283 [0.240, 0.325] | +0.43 | -2.25 to +3.11 | 31.4% | 73.4% |
| Self vs rater 1 | 1,878 | 0.304 [0.262, 0.344] | 0.268 [0.223, 0.311] | +0.49 | -2.21 to +3.19 | 31.1% | 73.1% |
| Self vs rater 2 | 559 | 0.299 [0.223, 0.370] | 0.296 [0.215, 0.370] | +0.27 | -2.90 to +3.43 | 26.7% | 66.9% |
| Self vs rater 3 | 554 | 0.342 [0.274, 0.408] | 0.370 [0.297, 0.435] | +0.27 | -2.73 to +3.27 | 30.3% | 69.9% |
| Rater 1 vs rater 2 | 577 | 0.597 [0.537, 0.653] | 0.536 [0.470, 0.596] | -0.27 | -2.21 to +1.68 | 41.1% | 87.7% |
| Rater 1 vs rater 3 | 576 | 0.623 [0.571, 0.672] | 0.549 [0.484, 0.612] | -0.32 | -2.13 to +1.49 | 44.3% | 87.3% |
| Rater 2 vs rater 3 | 578 | 0.506 [0.439, 0.571] | 0.441 [0.368, 0.513] | -0.05 | -2.16 to +2.06 | 40.0% | 82.4% |
| **Monk US vs Monk India** | **5,004** | **0.632 [0.612, 0.651]** | **0.586 [0.566, 0.605]** | **+0.35** | **-1.83 to +2.53** | **40.1%** | **83.6%** |

Krippendorff's alpha over all three dermatologist raters at once: **0.511** ordinal, 0.571
interval.

Three things to take from this.

**Self-report and dermatologist estimate barely agree.** Kappa around 0.30 and alpha around
0.28 on a six-point scale. The limits of agreement span more than five Fitzpatrick types,
so for an individual case neither label constrains the other at all. Self-reports run about
0.4-0.5 types darker, confirming the direction the delegated pass reported.

**They are not measuring the same construct, and the cross-scale correlations show it.**
Spearman against Monk tone (no mapping between scales, D-014):

| | vs Monk US | vs Monk India | Pairs |
|---|---|---|---|
| Self-reported Fitzpatrick | 0.284 | 0.280 | 2,163 / 2,172 |
| Dermatologist Fitzpatrick, modal | 0.554 | 0.582 | 4,359 / 4,365 |

A dermatologist's Fitzpatrick estimate tracks a Monk pigmentation rating about twice as
closely as the patient's own Fitzpatrick answer does. That is what section 6 predicts: the
self-report instrument asks about sun response, while a clinician looking at a photograph is
rating pigmentation. **This converts section 6 from [U] to supported**: the two columns both
labelled "Fitzpatrick" behave like two different measurements, and only one of them behaves
like a tone scale.

**Aggregate agreement is decoupled from subgroup membership, which is what an audit uses.**
Monk US vs India post the *highest* agreement in the table (kappa 0.632) -- better than two
dermatologists agreeing with each other -- while still producing the 4x difference in section
2. Aggregate agreement is simply not the quantity a fairness audit depends on.

### 3.1 The darkest stratum is barely the same people [C]

No model and no scale assumption is needed for this, which is why it carries more weight here
than the coefficients above.

| Darkest stratum | Label A says | Label B says | Both | Either | Jaccard |
|---|---|---|---|---|---|
| Monk 7-10, US vs India | 206 | 51 | 42 | 215 | **0.195** |
| Fitzpatrick V-VI, self vs dermatologist | 321 | 115 | 60 | 376 | **0.160** |

An audit stratifying by Monk-US evaluates a darkest subgroup of 206 cases. The same audit
stratifying by Monk-India evaluates 51. They share 42. Two audits of one model on one dataset,
differing only in which annotator pool's labels they used, are not evaluating the same people.

### 3.2 Agreement by band, and the control that limits the claim [C]

Monk US vs India, restricted to cases either pool placed in each band:

| Band | n | Weighted kappa | Bias | SD of difference | Exact | Within one |
|---|---|---|---|---|---|---|
| 1-3 (light) | 4,331 | 0.309 | +0.24 | 1.06 | 42.3% | 86.6% |
| 4-6 (mid) | 1,584 | 0.266 | +1.19 | 1.26 | 9.8% | 53.5% |
| 7-10 (dark) | 215 | 0.052 | +2.01 | 1.50 | 9.8% | 28.8% |

**Do not quote the dark-end kappa on its own.** Restricting to any narrow band shrinks the
marginal variance kappa is normalised against, and the light band shows it: kappa falls from
0.632 overall to 0.309 there, where almost nothing else has changed. Much of the drop to
0.052 is that same range-restriction artifact. A reviewer would say so immediately.

**The bias column is the one that survives the control.** A shift in central tendency is not
manufactured by range restriction, and it grows monotonically: +0.24, +1.19, +2.01 Monk
points. Restricting to cases *both* pools called dark (tones 7+, n=42) still leaves a +0.43
shift, against -0.06 for cases both called light (n=3,365).

So the defensible claims are the subgroup overlap in 3.1 and the monotone bias here. The
dark-end kappa collapse is consistent with them and is reported, but it is not evidence by
itself.

### 3.3 How this compares to published reliability [S]

Cu, Dundas et al., *npj Digit Med* 2025;8:595 (section 9.2) rated 810 facial images of 90
patients on both scales with three annotators: Krippendorff's alpha 0.41 on both, pairwise
weighted kappa 0.29-0.64, ICC(2,k) 0.66 Fitzpatrick and 0.64 Monk. This repo's
dermatologist-panel alpha of 0.511 and pairwise kappas of 0.506-0.623 sit inside those ranges
on a sample 56 times larger and in a different imaging setting, which is useful independent
corroboration. Their self-report-vs-annotator mixed model (beta -0.73 Fitzpatrick, -0.82
Monk) runs in the same direction as the bias column above.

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
  (npj Digit Med 2025;8:595, doi:10.1038/s41746-025-01975-7). **Read in full in S02: it does
  not collide.** Cu, Dundas et al. rated 810 facial images of 90 VA surgical patients on both
  scales with three annotators and report reliability only. They train and evaluate no model
  and report no per-subgroup performance; "implications on healthcare model fairness" is a
  discussion section. Their own conclusion — "the inter-annotator variability calls into
  question the utility of subjective skin tone scales for fairness evaluation" — motivates
  this repo's experiment without running it, which makes them the strongest citation
  available for why the question matters. Their reliability figures corroborate §3.3.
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

---

## 10. The fairness verdict, measured in this repo [C, computed in S04, corrected in S05]

§3 established that the four labels disagree about who is in the darkest stratum. §9.2
established that nobody has published what that does to a fairness audit. This section is
that measurement, **after** the S05 audit's corrections (D-024 to D-028). Every number below
comes from the regenerated split and retrained probes. The pre-audit numbers are in the S04
handoff and are superseded.

Audited model: the S03 linear probe on frozen features, three backbones (D-020). Metrics:
balanced accuracy and macro AUC (D-018). Gaps are **lightest minus darkest**, so positive means
the model does better on lighter skin. Every interval is a 95% bootstrap.

### 10.1 What an auditor using one label would report [C]

Full sample, all 3,061 condition-labelled cases. Darkest-stratum sizes: self-reported FST V-VI
253, dermatologist FST V-VI 264, Monk-US 7-10 108, Monk-India 7-10 **27**.

| label | CLIP bal. acc | CLIP macro AUC | DINOv2 bal. acc | DINOv2 macro AUC |
|---|---|---|---|---|
| self-reported FST | -0.097 [-0.233, +0.025] | -0.063 [-0.124, +0.010] | -0.102 [-0.240, +0.024] | -0.055 [-0.116, +0.011] |
| dermatologist FST | +0.088 [-0.004, +0.156] | +0.021 [-0.047, +0.104] | **+0.087 [+0.010, +0.152]** | +0.010 [-0.059, +0.085] |
| Monk, US | +0.069 [-0.119, +0.183] | **+0.133 [+0.010, +0.237]** | +0.063 [-0.094, +0.132] | +0.025 [-0.090, +0.121] |
| Monk, India | +0.056 [-0.178, +0.101] | +0.020 [-0.086, +0.346] | -0.005 [-0.316, +0.063] | -0.078 [-0.181, +0.236] |

Both bold intervals also clear zero on the shared label space (D-026). On each working
backbone, **exactly one of the four labels leads an auditor to report a disparity against
darker skin, and it is a different label on each**: Monk-US on CLIP's macro AUC, dermatologist
Fitzpatrick on DINOv2's balanced accuracy. The other three labels report no clear disparity.
Self-reported Fitzpatrick points the *other* way (better on darker skin) in every cell: 3
backbones × 2 samples × 2 metrics. Those 12 cells share cases and are not independent, so this
is a description, not a test.

### 10.2 Does the verdict *move*? The pre-registered test says: not established [C]

Whether two labels' gaps *differ* is tested by the paired contrast `gap(a) - gap(b)` on the
1,412 four-way-complete cases (D-022). D-029 fixed the bar before these results existed. A
contrast moves the verdict only if it clears zero in both label spaces, survives Holm in both,
on both CLIP and DINOv2, and keeps its sign on ResNet-50 and without the duplicate-image cases.

**No contrast meets that bar, and none reaches "suggestive" either.** The closest candidates:

| contrast (complete sample) | CLIP | DINOv2 | ResNet-50 (control) |
|---|---|---|---|
| self vs derm FST, bal. acc | -0.180 [-0.379, -0.011], Holm p 0.36 | -0.062 [-0.288, +0.085] | -0.211 [-0.304, -0.102], Holm p < 0.001 |
| self vs derm FST, macro AUC | -0.099 [-0.268, -0.010], Holm p 0.36 | -0.112 [-0.258, -0.011], Holm p 0.37 | -0.120 [-0.257, +0.011] |
| self FST vs Monk-US, macro AUC | -0.286 [-0.513, -0.074], Holm p 0.02 | -0.150 [-0.396, +0.002] | -0.104 [-0.293, +0.123] |

The self-vs-dermatologist Fitzpatrick contrast is negative on all six backbone × metric cells,
and three raw intervals clear zero. After Holm correction over the 12 contrasts per backbone,
none does on a working backbone. The self-FST-vs-Monk-US contrast survives Holm on CLIP with
all classes, but not on the shared space (p 0.32), so it fails D-026. ResNet-50's strong
Fitzpatrick contrast is the noise-floor control and is not quoted as a finding (D-021).

Without the duplicate-image cases (D-025), the signs hold everywhere. CLIP's balanced-accuracy
contrast is -0.151 [-0.350, -0.003].

### 10.3 How fragile the earlier headline was [C]

Through S04 this section led with a CLIP contrast of **-0.227 [-0.371, -0.041]**. Each S05
correction moved it:

| state | CLIP self-vs-derm FST, bal. acc |
|---|---|
| S04 as published | -0.227 [-0.371, -0.041] |
| after the D-012 tie-rule fix (D-024) | -0.227 [-0.371, -0.041], unchanged (measured) |
| after the soft-target tie fix and regenerated split (D-028) | -0.180 [-0.379, -0.011] |
| also without the 4 duplicate-image cases (D-025) | -0.151 [-0.350, -0.003] |

The direction never changed. The size fell by a third, and at no stage did it survive a
multiple-comparison correction. A single-backbone, uncorrected interval just clear of zero is
what this study would have published without an audit.

### 10.4 What this means [C/S]

1. **Label choice changes what a single-label audit reports.** On each working backbone one
   label of four produces a reported disparity and three do not. Which label does so depends on
   the backbone. An auditor picking one label, as standard practice does, gets an answer
   decided partly by that pick (§10.1).
2. **SCIN cannot establish that the difference between labels is real.** With darkest
   common-sample strata of 247, 82, 35 and 9 cases, the pre-registered paired test does not
   clear Holm on either working backbone (§10.2). So the data cannot separate "the labels
   measure the disparity differently" from "a thin stratum is noisy".
3. Read together, these are the finding. **At SCIN's scale a skin-tone fairness audit is
   underpowered to tell whether its own verdict depends on the label it used, and its verdict
   does visibly change with that label.** Both cannot be ignored. An audit that reports one
   label's gap with a clean interval is reporting a number the same data would not reproduce
   under the next label. That is the measurement-validity result, stated without overreach
   (D-006).
4. What would settle it: darker strata several times larger (the contrast intervals are
   roughly ±0.15 to ±0.2 now), or a second dataset with simultaneous labels. §7 explains why
   none of the excluded datasets qualify.

**Not quotable (D-023):** every contrast involving Monk-India on the complete sample rests on a
9-case darkest stratum.
