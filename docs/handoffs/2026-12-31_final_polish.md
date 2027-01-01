# Handoff: final polish

**Date:** 2026-12-31 | **Session:** Final | **Commit:** see `git log` | **Pushed:** yes

## Done
- Read the README top to bottom against RESEARCH §10 and the computed results. Fixed two
  claims:
  - "Removed its significance" was wrong. The corrected contrast -0.151 [-0.350, -0.003]
    still clears zero uncorrected; what it fails is Holm.
  - "The other three labels find none" is true on the full sample only, and now says so.
  - Reflowed one overlong line.
- Contrast rows now carry `<metric>_usable`, the share of bootstrap resamples that produced a
  value (S05 finding 7). Regenerated with the same seeds: every existing column is
  byte-identical. The worst usable share is 94.1%.
- Dark-mode check of the app (run with `--theme.base dark`, screenshotted). It's legible. I
  removed a white marker ring that read as an outline on dark.

## Verified
`pytest -q` → **183 passed**. `ruff check` clean. The contrast parquets matched the pre-change
copies on all old columns, for all three backbones.

## Broken or unfinished
- **No LICENSE file**, although the README says MIT. Adding one needs a copyright line and is
  Dom's call.
- Not merged anywhere. Per D-010 this branch is pushed and `main` is never touched.

## Next exact step
Nothing scheduled. Possible follow-ups, if Dom wants any: add the LICENSE, rename the project
(the name is still provisional), or look for a second dataset with simultaneous labels (RESEARCH
§10.4 item 4).
