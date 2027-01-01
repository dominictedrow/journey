# skin_tone_labels

**Whose skin tone?** Dermatology fairness audits almost always stratify model performance by
Fitzpatrick skin type and report a gap between light and dark strata. This project asks what
happens to that gap when you change which skin-tone label you stratify by.

Google's [SCIN dataset](https://github.com/google-research-datasets/scin) is the only public
dermatology dataset carrying four separate measurements of skin tone for the *same*
photographs:

- self-reported Fitzpatrick type, from sun-response questions
- dermatologist-estimated Fitzpatrick type, up to three raters per case
- Monk Skin Tone, rated by annotators in the US
- Monk Skin Tone, rated by annotators in India

They disagree. Substantially, and not at random.

## How much they disagree

Counted directly from the public SCIN CSVs, over the same 5,033 images:

| Monk tone | US raters | India raters |
|---|---|---|
| 1 | 577 | 187 |
| 2 | 1,660 | 2,427 |
| 6-10 | **455** | **115** |

US-based annotators place roughly four times as many images in the darkest tones as
India-based annotators do, on identical photographs. For Fitzpatrick type VI, self-report
gives 143 cases where dermatologists give 69.

**That annotator region shifts Monk ratings is not a new finding** — it is established by
[Schumann et al., NeurIPS 2023](https://arxiv.org/abs/2305.09073), who ran it across five
regions on portrait imagery. What is new here is the size of the effect in dermatology, on
5,033 clinical photographs rather than 19 portraits, and what follows from it.

## The question this repo actually answers

Agreement between the two Monk rater pools is the *highest* in the dataset — quadratic
weighted kappa 0.632, better than two dermatologists agreeing with each other. And they still
disagree about who belongs in the darkest stratum:

| Darkest stratum | Label A | Label B | Both | Either | Overlap |
|---|---|---|---|---|---|
| Monk 7-10, US vs India | 206 | 51 | 42 | 215 | **0.195** |
| Fitzpatrick V-VI, self vs dermatologist | 321 | 115 | 60 | 376 | **0.160** |

An audit stratifying by Monk-US evaluates a darkest subgroup of 206 cases. The same audit
stratifying by Monk-India evaluates 51. They share 42. So "the labels agree closely enough
that the choice cannot matter" is not available as a defence, and the open question is
whether the fairness *verdict* moves with the label — which, as far as a focused search
found, nobody has tested empirically. This repo tests it; the answer is below, and it is
more careful than a yes. Schumann et al. name it as future work; a [2025 npj Digital Medicine reliability study](https://doi.org/10.1038/s41746-025-01975-7)
concludes that annotator variability "calls into question the utility of subjective skin tone
scales for fairness evaluation" without running the experiment.

Also, and unexpectedly: the two columns both labelled "Fitzpatrick" are not the same
measurement. Self-reported Fitzpatrick correlates with Monk tone at Spearman 0.284;
dermatologist-estimated Fitzpatrick at 0.554. A clinician reading a photograph is rating
pigmentation, while the self-report instrument asks about sun response — which is what
Fitzpatrick's 1975 scale was actually built to measure.

## The answer, measured

A deliberately ordinary classifier (a linear probe on frozen image features, eleven condition
classes, out-of-fold, three different backbones) was audited four times over, changing only
which skin-tone label defines the strata. Gaps are lightest minus darkest, so a positive gap
means the model does better on lighter skin.

**What a single-label audit reports depends on the label.** Across all 3,061 labelled
cases, on CLIP features, stratifying by
US Monk ratings finds a disparity against darker skin in macro AUC,
+0.133 [+0.010, +0.237], and the other three labels find none. On DINOv2 features,
dermatologist-estimated Fitzpatrick finds one in balanced accuracy, +0.087 [+0.010, +0.152],
and the other three find none. Self-reported Fitzpatrick leans the opposite way on every model
and metric. So on each model one label of four produces a reported disparity, and which one
depends on the model.

**But the data cannot establish that the labels genuinely disagree.** The direct test is
whether two labels' gaps differ, paired on the 1,412 cases that carry all four labels. Under a
correction rule fixed before the final results existed (Holm across comparisons, agreement
across two models, robustness to a label-space restriction and to duplicate images), **no
label pair clears the bar**. The closest, self-reported vs dermatologist Fitzpatrick, is
negative on every model but does not survive correction. The darkest strata on that common
sample hold 247, 82, 35 and 9 cases, and that is the binding constraint.

Read together: **at SCIN's scale, a skin-tone fairness audit is too underpowered to tell
whether its own verdict depends on the label it used, and its verdict visibly changes with
that label.** An audit that reports one label's gap with a tidy interval is reporting a number
the same data does not reproduce under the next label.

This is a more modest result than an earlier version of this page stated. An independent audit
of the code (S05) found a label-derivation bug, a tie-breaking bias in the evaluation labels,
duplicate images across folds, and comparisons of macro metrics over different class sets.
Correcting them shrank the earlier headline contrast from -0.227 to -0.151. Its
uncorrected interval still just clears zero, but it does not survive the multiple-comparison
correction, which the earlier version never applied. The full trail is in [docs/RESEARCH.md §10](docs/RESEARCH.md) and
[DECISIONS.md](DECISIONS.md) (D-024 to D-029).

## Try it

```bash
conda run --no-capture-output -n ceo_stim streamlit run app/streamlit_app.py --server.port 8501
```

One dropdown picks the stratification label. The model, predictions and cases stay fixed, and
the verdict moves. Tabs show the pre-registered contrast test, the four label distributions
with their missingness reasons, and the agreement between labels.

## Limitations

In order of how much they constrain the result.

1. **The darkest strata are thin, and thin differently under each label.** Among the 3,061
   condition-labelled cases, the darkest bin holds 253 cases under self-reported Fitzpatrick,
   264 under dermatologist Fitzpatrick, 108 under US Monk ratings and **27** under India Monk
   ratings. On the 1,412 cases carrying all four labels, the common sample the paired test
   needs, those fall to 247, 82, 35 and **9**. This is the binding constraint on everything
   above. The paired-contrast intervals are roughly ±0.15 to ±0.2 wide, too wide to separate a
   real disagreement between labels from a noisy stratum. Contrasts resting on the 9-case
   stratum are reported but never quoted.
2. **One dataset.** SCIN is the only public dermatology dataset with four simultaneous
   skin-tone labels and a licence that permits this use (RESEARCH §7). No second dataset can
   replicate the result. The Monk ratings also come from two specific annotator pools, one in
   the US and one in India, so "Monk" here means those raters, not the scale in general.
3. **Self-report is missing for half the cases.** 1,387 cases left it blank and 210 declined,
   1,597 of 3,061 in all. The full-sample self-report strata are therefore a self-selected
   subset. The common-sample analysis removes that confound, at the price of limitation 1.
4. **The classifier is deliberately ordinary.** It is a linear probe on frozen features from
   three backbones, with none fine-tuned. Fine-tuned models, or ones trained with skin-tone
   information, could behave differently across strata. One backbone (ResNet-50, macro AUC
   0.59) barely works and serves only as a noise-floor control.
5. **The evaluation labels are a simplification.** Dermatologists gave weighted differentials.
   The probe trains on those soft targets but is scored against their single top class, and
   ties go to the class with the most total weight. `Other` (conditions outside the ten most
   common) is 52.5% of evaluation labels. That is why balanced accuracy and macro AUC are the
   metrics, and why a thin stratum can hold only a few of the eleven classes. Every gap is
   also reported restricted to the classes both ends share.
6. **The scales are binned** into three pre-registered bands per scale (Fitzpatrick I-II /
   III-IV / V-VI, Monk 1-3 / 4-6 / 7-10), fixed before any model ran. Other cut points would
   give other strata. The bins were registered so they could not be chosen after seeing
   results, but they remain a choice.
7. **Thirteen cases share identical images with another case.** Eleven of them fall in
   different folds, so the probe has seen their exact features in training. The split is kept
   fixed and the main contrasts are re-scored without them. The signs hold, and one magnitude
   drops by about a sixth.
8. **Calibration is not measured.** The claims rest on ranking (AUC) and argmax (balanced
   accuracy), not on predicted probabilities, so a miscalibrated probe would not change them.
   But nothing here says the probabilities are trustworthy.
9. **The statistics are pre-registered but bootstrap-based.** Intervals are case-level
   percentile bootstraps with 2,000 resamples, and p-values are bootstrap tail proportions
   with Holm correction. Both are approximate in thin strata, which is one more reason the
   thin-stratum contrasts are not quoted.

## Status

The data layer, agreement analysis, classifier, fairness comparison, first audit round and
interactive app are done and tested. The label distributions and agreement statistics on this
page are reproduced by the test suite. The fairness figures come from seeded runs of the
pipeline (`python -m skin_tone_labels.fairness`, then `python -m skin_tone_labels.verdict`).
The tests check the method on synthetic data, but no test pins the real fairness figures.

See [START_HERE.md](START_HERE.md) for the current checkpoint and
[docs/RESEARCH.md](docs/RESEARCH.md) for the verified findings and the prior-art check behind
the design.

## What this is not

This is a study of labels, not a medical tool. There is no diagnosis, no severity scoring,
no treatment recommendation and no clinical claim anywhere in this repository. The condition
classifier exists only so that there is something to audit; it is deliberately ordinary.

## Data and attribution

Data comes from the SCIN (Skin Condition Image Network) dataset, by Google LLC and Stanford
Medicine, used under the [SCIN Data Use
License](https://github.com/google-research-datasets/scin/blob/main/LICENSE). The data is
modified in this project: the four skin-tone labels are harmonised into a single tidy frame
and the ordinal scales are binned as described in `DECISIONS.md` (D-003).

No dataset files or images are committed to this repository; they are fetched at run time.

## Licence

Code in this repository is released under the MIT licence. The SCIN data is governed by its
own licence, linked above.
