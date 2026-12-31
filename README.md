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
found, nobody has tested empirically. This repo tests it; the answer is below. Schumann et al. name it as future work; a
[2025 npj Digital Medicine reliability study](https://doi.org/10.1038/s41746-025-01975-7)
concludes that annotator variability "calls into question the utility of subjective skin tone
scales for fairness evaluation" without running the experiment.

Also, and unexpectedly: the two columns both labelled "Fitzpatrick" are not the same
measurement. Self-reported Fitzpatrick correlates with Monk tone at Spearman 0.284;
dermatologist-estimated Fitzpatrick at 0.554. A clinician reading a photograph is rating
pigmentation, while the self-report instrument asks about sun response — which is what
Fitzpatrick's 1975 scale was actually built to measure.

## The answer, measured

A deliberately ordinary classifier (a linear probe on frozen CLIP ViT-B/32 features, eleven
condition classes, out-of-fold) was audited four times over, changing only which skin-tone
label defines the strata. Gaps are lightest minus darkest, so a positive gap means the model
does better on lighter skin.

| Stratifying label | darkest n | balanced-accuracy gap |
|---|---|---|
| self-reported Fitzpatrick | 253 | **-0.127 [-0.245, -0.003]** |
| dermatologist Fitzpatrick | 267 | +0.063 [-0.023, +0.134] |
| Monk, US raters | 108 | +0.056 [-0.113, +0.151] |
| Monk, India raters | 27 | +0.088 [-0.144, +0.139] |

An auditor stratifying by self-reported Fitzpatrick finds a disparity favouring *darker* skin,
with an interval clear of zero. An auditor stratifying by US Monk ratings finds one favouring
*lighter* skin on macro AUC (+0.106 [+0.019, +0.178]). Same model, same cases, same code.

It is not an artifact of missing self-reports. Restricted to the 1,412 cases that carry all
four labels, so that every label describes *identical* people, the balanced-accuracy gap is
still **-0.119** by self-reported Fitzpatrick and **+0.108** by dermatologist Fitzpatrick.

And the difference between those two is itself significant, which is the claim that actually
matters: bootstrapping `gap(a) - gap(b)` paired on the same cases gives
**-0.227 [-0.371, -0.041]** for the two Fitzpatrick labels. Two columns a reader would both
call "Fitzpatrick skin type" disagree about the direction of the harm.

This replicates across all three frozen backbones the study uses (CLIP, DINOv2, ResNet-50).
The Fitzpatrick-vs-Fitzpatrick contrast is negative on every model and metric, and clears zero
on at least one metric for each model. The Monk US vs Monk India contrast, the pair that
agrees most (kappa 0.632), never clears zero on any of them. Where the labels measure the same
construct the verdict is stable; where they measure different constructs it is not. That
rules out "any two labels disagree, so this is just noise".

What does *not* replicate is how many label pairs move: five of six on CLIP, two of six on the
other two backbones. That broader count is a single-model result and is not claimed here.

## Status

In progress. The data layer, the agreement analysis, the classifier and the fairness
comparison are done and tested. Still to come: the audit pass, the interactive app, and the
write-up. Every number on this page is reproduced from the public CSVs by this repository's
own test suite.

See [START_HERE.md](START_HERE.md) for the current checkpoint and
[docs/RESEARCH.md](docs/RESEARCH.md) for the verified findings and the prior-art check behind
the design.

### A caveat that belongs up front

The darkest strata are thin, and they are thin differently depending on the label. Among the
condition-labelled cases, the darkest Monk bin holds 108 cases under US labels and 27 under
India labels. Per-stratum performance cannot be estimated precisely at those sizes, so every
gap in this repository is published with a bootstrap confidence interval beside it, and the
interval is usually wide. That is the honest state of the evidence, not a presentation
choice.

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
