# Handoff S01: PortWatch loader, snapshots, manifest, baseline reproduction

**Date:** 2026-12-31 | **Session:** S01 |  **Commit:** `7014bba` code, `fa543fb` pre-registration amendment | **Pushed:** pending

## Done
- **First application code in the repo.** `src/chokepoint/fetch.py` (canonicalisation, hashing,
  snapshots, manifest, `as_of`, HTTP with backoff, ArcGIS paging), `src/chokepoint/portwatch.py`
  (the target loader, the only module allowed to read PortWatch) and
  `src/chokepoint/calendar.py` (weekly aggregation, defect detection).
- **Fetched the first real snapshot:** 81,704 rows, 28 chokepoints, 2019-01-01 → 2026-12-27,
  `sha256 8e175da41ad8e29b4650423d962557ca9e8a2c40c372e2164946c19bbaaaecf8`. Exactly the row
  count and coverage RESEARCH §1 recorded. `data/MANIFEST.json` is committed; the parquet is not
  (D-008), and `git check-ignore` confirms both.
- **Reproduced the RESEARCH §6 baseline table from this repo's own loader**: all 48 cells at
  **0.054pp mean absolute error, 0.200pp worst case**. The bar is now a measurement, not a quote.
- **Found and corrected three things the research notes had wrong or unstated** — see below.
- 95 tests (93 fast, 2 network), `tests/fixtures/synthetic_panel.csv` for the offline modelling
  path, `tests/baseline_pins.json` holding the recovered protocol and justified tolerances.
- Added `pooch`, `respx`, `pytest-recording` to `pyproject.toml` and installed via
  `scripts/heavy.py`. `pip check` clean. No shared-version package was touched.

## Verified
```
conda run -n ceo_stim ruff check .                              -> All checks passed!
conda run -n ceo_stim python -m pytest -m "not slow and not network" -q
                                                                -> 93 passed, 2 deselected in 1.95s
conda run -n ceo_stim python -m pytest -m network -q            -> 2 passed, 93 deselected in 1.51s
conda run -n ceo_stim python -m pip check                       -> No broken requirements found.
conda run -n ceo_stim python -m chokepoint.portwatch --snapshot -> 81,704 rows, 2019-01-01 -> 2026-12-27
git check-ignore data/MANIFEST.json                             -> not ignored (commits)
git check-ignore data/snapshots/.../*.parquet                   -> ignored (D-008 holds)
```
Live endpoint facts confirmed from inside the repo, which S00b could not do: `maxRecordCount`
is **10,000**, the field list matches RESEARCH §1 exactly, `date` arrives as an ISO string not
epoch ms, and `exceededTransferLimit` is set even when `resultRecordCount` is 3.

**NOT verified**
- The manifest has one row, so `make verify-manifest` and the drift report do not exist yet
  (S08). Re-fetch drift has never been exercised.
- No `Makefile`, so `make check` does not exist. Deliberately left to S08 rather than guessing
  its shape now; the entry point today is `python -m chokepoint.portwatch --snapshot`.
- `fetch.fetch_file` (the `pooch` route) is written but **never called** — no file source exists
  until S03. It has no test and should not be trusted until one uses it.
- `pytest-recording` is installed but no cassette exists; the offline HTTP tests all use `respx`.
- Only the chokepoints layer has been touched. `Daily_Ports_Data`, the disruptions database and
  the static metadata layers are untouched.
- The idea scout is still **not activated**, and still has never ticked.

## Broken or unfinished
- Nothing is broken. No model code, no backtest harness, no metrics — all S02.
- `tests/fixtures/synthetic_panel.csv` is 469 KB, which is larger than a fixture should be. It
  is 3 chokepoints × 4 years because S02's harness needs a 156-week minimum train plus origins.
  Shrink it if S02 proves it can be shorter.
- `coverage_outliers` uses a **centred** rolling median, so it is a diagnostic only. If it is
  ever called inside a backtest fold it leaks the future. It says so in its docstring; nothing
  stops it mechanically.

## Learned the hard way
- **The §6 protocol was underspecified and the missing half mattered more than the stated
  half.** "Weekly means, data before 2023-10-01, forecast origins from early 2021" pins neither
  the week anchor nor "early", and those two choices move the table by more than restatement
  does. Sweeping three anchors × three origin starts found Sunday-start weeks from 2021-02-01
  at 0.054pp mean error; Monday-start sits at 0.28pp with six cells over 0.5pp. **Weeks start on
  Sunday in this project** (D-022) and the whole recovered protocol is pinned in
  `tests/baseline_pins.json`. Do not re-derive it.
- **Panama's bar is the 52-week mean, not the 4-week mean, and it was sitting in the published
  table unremarked** (D-023). 4.8 against 4.9 at h=2, 4.9 against 5.6 at h=4. Clearing the
  4-week mean at h=4 by the pre-registered 10% relative margin lands at 5.04%, still worse than
  the 4.9% an average already gets — so under the old wording a model could pass
  pre-registration at Panama and lose to an average. `PREREGISTRATION.md` and `CLAUDE.md` were
  amended **before any model was fitted**, which is the only point at which that is free.
  RESEARCH §6's own note about Panama's missing 4-week autocorrelation was the clue, and it had
  been read as a remark about difficulty rather than about which baseline wins.
- **RESEARCH §1's three blackout days are not blackouts** (D-021). 2022-05-12 is 4% *above* the
  local median and Suez reads 67 that day against 60/68/63/75 either side. Had the loader
  dropped them as instructed it would have discarded three good days. The real defects are
  platform-wide AIS gaps on entirely different dates — 2021-10-11 (14 of 28 chokepoints below
  60% of their own local median, Luzon at zero), 2024-08-15 to 18, 2025-12-08 to 11. **Check a
  documented data defect against the data before coding around it.**
- **Bering 62.1% zero days and Magellan 4.10 ships/day both check out**, so those two exclusions
  rest on measurement now rather than on a research note.
- `ObjectId` and `year`/`month`/`day` are deliberately dropped from the tidy frame. `ObjectId`
  is server-side bookkeeping that changes when PortWatch reloads the layer even if no value
  moved; keeping it would make the canonical hash track the server's row ids instead of the
  data. It is still used *inside* the loader as `orderByFields`, because `resultOffset` paging
  is only well defined under a unique deterministic sort — `orderByFields=date` ties across 28
  chokepoints every single day.
- **`returnCountOnly` before paging is the cheapest real integrity check available.** A short
  page that clears `exceededTransferLimit` early is the failure that looks like success, and
  nothing else catches it.
- `pooch` cannot address a paged API query, so S01's "everything through pooch" was narrowed to
  two routes writing one manifest (D-020). Do not try to force the API sources through `pooch`.
- pandas 3.1 deprecates `Series.dt.weekday`; use `day_of_week`.

## Next exact step
Start **S02** per `docs/PLAN.md`: write `tests/test_backtest.py` **first** — the leakage guard
that fails when a feature's availability date is later than the forecast origin — then
`src/chokepoint/results.py` (freeze the row schema before any builder starts),
`src/chokepoint/backtest.py` (expanding window, 156-week minimum train, refit at every origin,
`gap` for overlapping horizons), and only then spawn the two builders for `baselines.py` and
`metrics.py`. Score Panama against the 52-week mean (D-023). When `baselines.py` and
`metrics.py` land, check them against the independent implementations in
`tests/test_research_baselines.py`, which already reproduce all 48 cells — two implementations
agreeing is the point, so do not refactor that test to import theirs.
