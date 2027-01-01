# S06 audit (c): licence, attribution, sources, experiments

**Auditor:** `code-reviewer`, read-only. It re-ran the oracle and placebo stages on the local
snapshots.

## Findings

| # | Finding | Auditor | Lead check | Action |
|---|---|---|---|---|
| c1 | **The oracle is not an upper bound.** For state covariates, `_state_column(oracle=True)` *replaces* the as-of value with the realised one instead of adding it. At h=4 the oracle also gains 8 `_lead2w` columns (9 → 17). So the oracle can score worse than the real run for reasons other than signal. `sarimax_exog` at h=2 goes from 7.05 (real) to 9.22 (oracle), and the whole gap comes from the Gatun substitution: without Gatun, both runs score 6.24. | CONFIRMED | Confirmed by reading `design.py:116-120` | **Decision for Dom.** The proposed fix is a nested oracle: keep every real column and add the realised values as extra columns. Until then, "even the oracle loses" is not an upper-bound claim. |
| c2 | Near-verbatim ACP advisory and SCA circular text is committed under `tests/fixtures/payloads/` (ACP lines over 40 characters match fetched documents 8-13 of 9-14, and the SCA `circulars.json` holds real article text). The README says no third-party data is committed, and `test_acp_advisories.py` calls these "hand-written excerpts". | CONFIRMED | Dom's open "SCA fixture" question, now with evidence | **Decision for Dom.** Either paraphrase the text into synthetic fixtures, or record a short-excerpt exception and correct the README and docstring. |
| c3 | Circular shifts are capped by the shortest covariate grid (137 weeks), so there are only 86 possible shifts. The 200 draws for `sarimax_exog` contain 79 distinct values, and the 20 for `gbm_exog` contain 18. The effective resolution is at most 1/80, not 1/201. | CONFIRMED | Not re-run | **Open.** Report the distinct-shift count beside p. Sampling without replacement is a design change (decision row). |
| c4 | There is no LICENSE file, though the README says MIT. | CONFIRMED | Confirmed | **Decision for Dom:** the copyright holder line. |
| c5 | A gapless feature rolled inside its own span keeps its "anything announced" pattern aligned, so the placebo never tests presence. Features wrap on different grids, so "mutual structure is kept" is false near the seams. | CONFIRMED | Confirmed by reading | **Open.** Correct the docstring. The design limitation goes in the write-up. |
| c6 | 95% of random-date placements overlap and merge, so the null has less exposure (median 182 flagged weeks against 213). | CONFIRMED | Not re-run | The conclusion does not change (p 0.0084 over 20k draws, 0.0123 on non-overlapping draws). Correct the docstring. |
| c7 | Weak tests. A one-sided p-value passes the two-sided test, the oracle "one switch" test only checks that the hashes differ, and no oracle test uses a lead feature or h=4. | CONFIRMED | Accepted | **Open.** Add tests together with the c1 fix. |
| c8 | README attribution and status are stale. It credits GDELT and UCDP (not fetched) and omits holiday-cn and AlAdhan (fetched). It says "no model has been fitted yet" and "93 tests". | CONFIRMED | Confirmed | **Fixed.** |

## Clean
- **Required citation.** Present verbatim in the README. The app does not exist yet.
- **Synthetic panel.** Genuinely synthetic: its correlation with the real series is -0.09 to -0.01.
- **`src/chokepoint/data/*.csv`.** Project-authored labels.
- **`MANIFEST.json` and the results JSON.** Metadata and derived aggregates only.
- **Excluded sources.** No FRED, ACLED or IRI in code.
- **Target-family features (D-019).** None.
- **Secrets.** No secrets found.
- **Ablation.** Correct.
- **Random-date placebo.** The episode definition, sign, season matching and two-sided p are correct.
