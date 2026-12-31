# CLAUDE.md: skin_tone_labels

A measurement-validity study of skin-tone labels in dermatology fairness auditing, built on
Google's SCIN dataset. It lives on branch `vibe/skin_tone_labels` of the public `journey`
repo.

## Start of every session
1. Read `START_HERE.md`: current checkpoint and next exact task.
2. Read the newest file in `docs/handoffs/`.
3. Read this session's section in `docs/PLAN.md`. Open `docs/RESEARCH.md` only for the part
   you need.
4. Tell Dom in two or three lines where we are and what you are about to do, then start.
   Don't wait for approval.

## End of every session (also when context or usage is running low)
1. Fast tests and `ruff check` pass, or the failure is written down.
2. Write `docs/handoffs/YYYY-MM-DD_sNN_<topic>.md` from the template.
3. Update `START_HERE.md`: new checkpoint on top, tick the session, set the next exact task.
4. Record design changes in `DECISIONS.md` (append-only).
5. Secret-scan the diff, commit files by name, push this branch.

Commit after each working piece, not only at the end.

## What this project is and is not
- It studies **labels**, not skin. There is no diagnosis, no severity score, no treatment
  recommendation and no clinical claim anywhere in this repo (D-005).
- The classifier exists only to be audited. It does not need to be good, it needs to be
  representative of what people actually build (D-001). Do not spend sessions chasing
  accuracy.
- The interesting output is a comparison of fairness verdicts across four stratification
  labels, with honest intervals. A stable verdict is a publishable answer (D-006).

## Statistics rules
- Skin-tone scales are **ordinal**. Use quadratic-weighted Cohen's kappa and Krippendorff's
  alpha, not plain exact-match percentages. Report Bland-Altman style bias and limits of
  agreement for the signed difference.
- Every gap gets a bootstrap confidence interval printed beside it (D-004). A point estimate
  with no interval is a bug, not a result.
- The bins in D-003 are pre-registered. Changing them after seeing results needs a new
  decision row explaining why.
- The darkest strata are small (dermatologist FST VI = 69; Monk 8-10 = 70 US, 17 India).
  Say so in every table that touches them.

## Data
- SCIN public bucket `dx-scin-public-data`, files `dataset/scin_cases.csv` and
  `dataset/scin_labels.csv`. Fetch and cache into `data/`, which is gitignored.
- **Never commit dataset files or images.** The licence allows redistribution, but the repo
  is public and the files are large; fetch at run time.
- Attribution is a licence condition: credit SCIN, link the licence, and state that the data
  was modified. The README must carry this.
- Never attempt re-identification of contributors. This is an explicit licence term and
  breaching it ends all rights, including to adapted material.
- Fitzpatrick17k, DDI, SkinCAP, PASSION and DermaCon-IN are excluded on licence or data
  quality grounds. See `docs/RESEARCH.md` §7 before reaching for any of them.

## Environment
- Conda env `ceo_stim` (Python 3.12), shared with the sibling projects. Never use `ai`,
  never create a venv.
- Run things as `conda run --no-capture-output -n ceo_stim <command>`.
- Installing: add to `pyproject.toml`, then `python scripts/heavy.py pip install ...`, then
  `pip check`. Never change the installed version of torch, numpy, pandas, transformers or
  streamlit; the siblings depend on them. If a package demands that, pick another package.
- The Mac is an M3 with 8 GB of RAM. Load one model at a time and free it afterwards. Run
  model loads and slow tests through `scripts/heavy.py`, which queues across projects.
- Ports: Streamlit 8501.
- The drive is FAT: no symlinks, 4 GB file limit, and stray `._*` files. Leave Hugging Face
  caches in the home folder.

## Tests
- `pytest -m "not slow and not network"` is the fast suite. Keep it under a minute, with no
  model downloads.
- Mark model-loading or long tests `slow` and anything online `network`.
- The distribution tables in `docs/RESEARCH.md` §2 are reproduced by a test. If it fails,
  the data changed or the loader is wrong; do not edit the expected numbers to match.
- Never weaken a test to make it pass. Report real numbers, including bad ones.

## Subagents
- 1-2 subagents in most sessions. `docs/PLAN.md` names them and the files each one owns.
  Never more than 2 at once.
- Write the shared interfaces yourself first, then hand out parts that don't overlap.
- Builders are `general-purpose` agents. A builder's prompt contains its files, the
  interface, the tests it must pass, and "don't touch git or other files, don't spawn
  agents".
- Audits use `code-reviewer`. Check each finding against the code before fixing it.
- Subagents never commit or push. You do.

## Git
- Remote `origin` is `github.com/dominictedrow/journey`. Dom gave standing permission to
  push `vibe/skin_tone_labels` at the end of each session.
- Never push any other branch, never force-push, never touch `main`.
- The repo is public. Stage by name (never `git add -A` or `.`), and check for keys, `.env`
  content, personal files and dataset files first.
