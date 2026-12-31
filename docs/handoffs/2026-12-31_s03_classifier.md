# Handoff S03: the classifier to be audited

**Date:** 2026-12-31 | **Session:** S03 | **Commit:** `<filled at commit>` | **Pushed:** yes

## Done
- `features.py` extracted frozen embeddings for all three backbones (D-020) over the 3,061
  condition-labelled cases, mean-pooled to one row per case, cached to
  `data/features_<backbone>.parquet`. None of the three was fine-tuned and none was ever
  shown a skin-tone label.
- The split was fixed before any model ran and written to `data/split.parquet`: five folds,
  seed 20261231, stratified by condition and never by tone (D-019).
- `classify.py` trained the linear probe for each backbone and wrote out-of-fold per-case
  predictions to `data/preds_<backbone>.parquet`. Everything in S04 reads those three files.
- Added a test ruling out image count as a tone confound, since D-020's mean-pooling hides
  how many photographs a case contributed (commit `ccca44f`).
- Recorded D-021: ResNet-50 is kept but its fairness gaps are read as a noise floor.

## Verified
`conda run -n ceo_stim python -m pytest -q` → **143 passed in 8.80s** (105 fast, 38
slow/network). `ruff check` → all checks passed.

Feature files, checked directly:

| backbone | rows | dim | unique cases | NaNs |
|---|---|---|---|---|
| resnet50 | 3061 | 2048 | 3061 | 0 |
| clip-vit-b32 | 3061 | 512 | 3061 | 0 |
| dinov2-small | 3061 | 384 | 3061 | 0 |

Probe results, out-of-fold, metrics per D-018 (**balanced accuracy and macro AUC, never raw
accuracy** — `Other` is 44.7% of cases so the majority baseline of 0.447 is not a bar the
probe is trying to clear):

| backbone | balanced acc | macro AUC | top-3 | accuracy | predicts `Other` |
|---|---|---|---|---|---|
| clip-vit-b32 | 0.241 | 0.753 | 0.744 | 0.416 | 50.4% |
| dinov2-small | 0.224 | 0.736 | 0.751 | 0.402 | 51.3% |
| resnet50 | 0.135 | 0.593 | 0.511 | 0.277 | 39.1% |

Chance balanced accuracy on 11 classes is 0.091. All three use all 11 classes, so none has
collapsed onto the majority.

Prediction files, checked directly: 3,061 rows each, one per case, case IDs matching the
split exactly, all five folds present, the 11 `pred_<class>` columns summing to 1.000000, and
`predicted` equal to the argmax in every row.

**Not verified:** nothing reads the predictions yet beyond `evaluate`, so the fold assignment
is confirmed to be out-of-fold by construction and by test, not yet by a downstream result.
Calibration was not measured; S04 needs it if any claim depends on probabilities rather than
the argmax.

## Broken or unfinished
- Nothing broken. S03's deliverables are complete.
- ResNet-50's macro AUC of 0.593 is close enough to chance that its per-stratum gaps will be
  mostly noise. D-021 says keep it and read it as a noise floor; S04 must not quote it as a
  fairness finding in its own right.

## Learned the hard way
- The probe trains in about 8 seconds per backbone from cached features, so it does not need
  `scripts/heavy.py`. Only the extraction does. Re-running a probe is cheap; re-extracting is
  not.
- ImageNet-supervised ResNet-50 transfers badly here while the two self-supervised /
  language-supervised backbones do roughly twice as well on macro AUC. Worth a line in the
  write-up, but it is not this project's contribution and must not turn into tuning (D-001).
- `preds_*.parquet` columns are `pred_<class name>` with spaces in the class names, not a
  `p_` prefix. Filtering on the wrong prefix silently yields an empty column set whose sum is
  0.0, which looks like broken probabilities rather than a bad filter.

## Next exact step
Start **S04**: `src/skin_tone_labels/fairness.py`. Compute per-stratum performance from
`data/preds_<backbone>.parquet` with the stratification label swappable across the four tone
columns, bootstrap confidence intervals on every gap (D-004), both denominators from D-017
(all 3,061 cases, and the 1,412 four-way-complete cases as a secondary analysis), and the
three-valued missingness of D-013 reported as separate counts in every table.
