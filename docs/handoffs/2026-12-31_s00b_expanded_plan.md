# Handoff S00b: expanded plan, fleet model, idea scout

**Date:** 2026-12-31 | **Session:** S00b | **Commit:** `<pending>` | **Pushed:** no

## Done
- Ran four research passes in parallel: evaluation methodology for a defensible null, GitHub
  showcase standards, forward-looking covariate sources, and the mechanics of a background
  scout agent. Distilled into `docs/RESEARCH.md` §8-§11 (959 lines, was 240).
- Rewrote `docs/PLAN.md` from 7 sessions to 10 (423 lines, was 99), with the files, the trap
  each file must handle, and the builder allocation named per session.
- Appended D-013 to D-019 and rewrote the `CLAUDE.md` rules they change.
- Committed `PREREGISTRATION.md` **before** any model code exists. `git log` is the timestamp.
- Built the idea scout: `scripts/scout_prompt.md`, `scripts/run_scout.sh`,
  `scripts/com.chokepoint.scout.plist`, `docs/IDEAS.md`, `docs/ideas/inbox/`. **Not activated.**
- Fixed `.gitignore`, which swallowed all of `data/*` and every `*.parquet` — the manifest, the
  committed results and the hand-coded ground truth would all have been written and never
  committed.

## Verified
- `conda run -n ceo_stim ruff check .` → `All checks passed!`
- `conda run -n ceo_stim pytest -m "not slow and not network" -q` → `1 passed in 0.02s`
- `bash -n scripts/run_scout.sh` → clean. `plutil -lint scripts/com.chokepoint.scout.plist` → OK.
- `git check-ignore -v` on `data/MANIFEST.json` and `docs/ideas/inbox/.gitkeep` → both match
  their un-ignore rules, so both will commit.
- The builder dry-ran `run_scout.sh` against a stub `claude` that exits 3: path derivation, log
  ledger lines and both quiet no-ops behaved, and the wrapper still exited 0.
- RESEARCH §8-§11 were diffed programmatically against the research briefs for every URL, DOI,
  arXiv id, version number, date and figure. Zero lost.

**NOT verified**
- No real scout tick has run. Whether a launchd-spawned `claude -p` draws on the subscription
  pool rather than demanding an API key is untested; the first tick is the test, and
  `logs/scout.log` will show an auth error if not.
- `shellcheck` is not installed on this machine, so `run_scout.sh` had no lint pass.
- Still nothing has been run against a live endpoint *from inside this repo*. All endpoint
  facts in RESEARCH are from delegated passes.
- MARAD MSCI advisories, UKMTO incident reports and the SCA statistics endpoint: all three
  return 403 or need a browser, and auto mode blocked the browser route.
- NGA ASAM (`msi.nga.mil`) returned 503 on every path including the root. The endpoint shape in
  RESEARCH §12 is from memory and must be re-probed before anyone trusts it.

## Broken or unfinished
- No application code, still. S01 writes the first of it.
- The idea scout is built but not scheduled. One `launchctl bootstrap` away; Dom's call.
- `docs/IDEAS.md` holds one example row, clearly marked, and no real ideas.
- Project name `chokepoint` is still provisional.
- `scripts/run_scout.sh` passes `--permission-mode dontAsk` with `Write` allowed and
  `--add-dir` on the parent directory, so only the prompt stops a tick writing outside the
  inbox. A stray write would show up in `git status`, which is the backstop.

## Learned the hard way
- **The SCA circulars change the project's shape.** Suez has an announced-policy channel with
  real lead time, just like Panama — toll surcharges are published months ahead (circulars
  dated 23 Dec 2026 take effect 15 Mar 2027). D-003's "Panama is the only place this can work"
  was an assumption, and it is now a testable comparison (D-015). That comparison is a better
  headline than Panama alone.
- **The ACP advisory archive is 1,006 PDFs going back to 2002, all enumerable from one page**,
  and they carry slot counts and maximum draft with future effective dates. The planned 25-row
  hand-coded CSV was the wrong instrument — it is now the parser's test set (D-014).
- **A non-rejection is not a null result.** With ~250 origins and overlapping 4-week forecasts
  the effective sample is nearer 75, so a Diebold-Mariano p-value proves almost nothing on its
  own. What makes a null credible is a pre-registered margin, a minimum-detectable-effect
  number, and the perfect-foresight oracle.
- **Don't brute-force URLs on either canal's site.** SCA circular slugs are not a function of
  the circular number (`PC_49_2026` exists; `PC_1_2019`, `PC_1_2021`, `PC_2_*` all 404), and
  its index pages by ASP.NET postback, six rows at a time. Harvest `ServerUrl` from the index.
- **IRI is dead to us.** Expired TLS certificate, and the Data Library now requires login.
  Seasonal forecasts come from Copernicus CDS; point-in-time ENSO status from the CPC
  Diagnostic Discussion archive, not from observed ONI, which is revised and is hindsight.
- **MLflow's file backend is labelled for deprecation.** The obvious local tracker is the one
  not to build on (D-017).
- Four parallel research agents cost ~490k subagent tokens and took about 22 minutes wall
  clock. Three parallel doc builders cost ~306k and took about 7 minutes. The fleet works, but
  it is not free — spend it on breadth, not on work one agent could do.

## Next exact step
Write `src/chokepoint/portwatch.py` and `src/chokepoint/fetch.py` per `docs/PLAN.md` S01: page
the FeatureServer on `exceededTransferLimit`, fetch through `pooch` hashing the canonicalised
frame, snapshot to `data/snapshots/YYYY-MM-DD/`, emit `data/MANIFEST.json`, return a tidy daily
frame. Then reproduce the RESEARCH §6 baseline table as a test against a pinned snapshot. No
subagents.
