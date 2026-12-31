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

## The finding that started this

Counted directly from the public SCIN CSVs, over the same 5,033 images:

| Monk tone | US raters | India raters |
|---|---|---|
| 1 | 577 | 187 |
| 2 | 1,660 | 2,427 |
| 6-10 | **455** | **115** |

US-based annotators place roughly four times as many images in the darkest tones as
India-based annotators do, on identical photographs.

And for Fitzpatrick type VI, self-report gives 143 cases where dermatologists give 69 — so
even *the size of the darkest subgroup* depends on who labeled it.

## Status

Early. See [START_HERE.md](START_HERE.md) for the current checkpoint and
[docs/RESEARCH.md](docs/RESEARCH.md) for the verified findings behind the design.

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
