# CLAUDE.md: chokepoint

Exogenous-only forecasting of maritime chokepoint throughput, scored against IMF PortWatch.
It lives on branch `vibe/chokepoint` of the public `journey` repo.

## Start of every session
1. Read `START_HERE.md`: current checkpoint and next exact task.
2. Read the newest file in `docs/handoffs/`.
3. Read this session's section in `docs/PLAN.md`. Open `docs/RESEARCH.md` only for the part
   you need — it holds verified endpoints, field names and event dates.
4. Tell Dom in two or three lines where we are and what you are about to do, then start.
   Don't wait for approval.

## End of every session (also when context or usage is running low)
1. Fast tests and `ruff check` pass, or the failure is written down.
2. Write `docs/handoffs/YYYY-MM-DD_sNN_<topic>.md` from the template.
3. Update `START_HERE.md`: new checkpoint on top, tick the session, set the next exact task.
4. Record design changes in `DECISIONS.md` (append-only).
5. Secret-scan the diff, commit files by name, push this branch.

Commit after each working piece, not only at the end.

## The rules that make the result mean anything
- **No shipping telemetry as a predictor.** That is the whole premise. PortWatch is the
  target and the baseline, never a feature. An exogenous-plus-lags variant is run alongside
  for contrast (D-001), and it must be labelled as the variant that breaks the constraint.
- **Publication date, not reference period** (D-006). A monthly index covering September is
  not known in September. Every covariate carries its own availability date and the harness
  enforces it.
- **Rolling origin, never a random split.** Refit at each origin. A random split on time
  series is leakage.
- **Beat the right baseline.** The bar is a trailing 4-week mean at 4-8% WAPE
  (`docs/RESEARCH.md` §6), not a last-value naive. Report the full baseline suite every time.
- **Score per regime** (RESEARCH §5). A model that looks good only because it learned the
  Red Sea step change has learned nothing useful.
- **Hormuz after 2026-03-01 is out of headline scoring** (D-007). GPS jamming corrupts the
  truth there and the residual error is unquantified.
- A negative result is the expected result and gets reported plainly (D-009). Do not tune
  until something looks good.

## Data
- All fetched at run time; **nothing third-party is committed** (D-008). `data/` is
  gitignored.
- PortWatch snapshots go to `data/snapshots/YYYY-MM-DD/` (D-004). History is restated in
  batches and there is no official vintage archive.
- **FRED is not used**, at all. Its terms ban storing, caching and archiving. Pull from EIA,
  BTS, BLS or Census instead. Baltic Dry and Freightos have no legitimate free feed; do not
  scrape them.
- Required attribution, in the README and the app:
  **"Sources: Kpler; UN Global Platform; IMF PortWatch (portwatch.imf.org)."**
- IMF terms allow redistribution with attribution but require permission for commercial reuse
  and prohibit automated bulk download without permission. Keep pulls modest and incremental;
  if a session needs a heavy pull, ask Dom to email `copyright@imf.org` first.
- Be a polite client: cache aggressively, back off on errors, and never hammer an endpoint in
  a loop.

## Environment
- Conda env `ceo_stim` (Python 3.12), shared with the sibling projects. Never use `ai`,
  never create a venv.
- Run things as `conda run --no-capture-output -n ceo_stim <command>`.
- Installing: add to `pyproject.toml`, then `python scripts/heavy.py pip install ...`, then
  `pip check`. Never change the installed version of torch, numpy, pandas, transformers or
  streamlit; the siblings depend on them. If a package demands that, pick another package.
- This project is tabular — no torch. If a session wants a neural model, that is a new
  decision row first.
- Ports: Streamlit 8501.
- The drive is FAT: no symlinks, 4 GB file limit, and stray `._*` files.

## Tests
- `pytest -m "not slow and not network"` is the fast suite. Keep it under a minute.
- Mark anything online `network` and anything over a few seconds `slow`. Network tests must
  not run in the fast suite — the endpoints are someone else's service.
- The baseline table in `docs/RESEARCH.md` §6 is reproduced by a test against a pinned
  snapshot. If it drifts, PortWatch restated history; investigate before touching the
  expected numbers.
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
- Remote `origin` is `github.com/dominictedrow/journey`. Dom gave standing permission to push
  `vibe/chokepoint` at the end of each session.
- Never push any other branch, never force-push, never touch `main`.
- The repo is public. Stage by name (never `git add -A` or `.`), and check for keys, `.env`
  content, API tokens and third-party data files first.
