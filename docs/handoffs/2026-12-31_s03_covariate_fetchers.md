# Handoff S03: the covariate contract, six fetchers, and what they revealed about lead time

**Date:** 2026-12-31 | **Session:** S03 | **Commits:** `3f4b08b`, `5fd8ad2`, `e301a8e`, `1994009` | **Pushed:** pending

## Done

**The session's question was whether six people writing six covariate fetchers in parallel
would produce one coherent feature frame. They did**, and the interface that made that true
was frozen and committed before any of them started.

`tests/test_features.py` was written **first**, per `docs/PLAN.md`, then
`src/chokepoint/features.py`. The contract is one sentence: a covariate is a long frame of
`(week_start, feature, value, available_at)` whose `available_at` is a **publication date,
shifted once at construction time** (D-006). Everything else follows from it.

**Lead-owned, frozen before the fleet started:**
- `tests/test_features.py` (58 tests) and `src/chokepoint/features.py`. Every check
  `validate_features` makes earns its place by catching something that is otherwise
  **silent**: a NaN the harness reads as a number, a duplicate `(feature, week_start)`
  nothing downstream raises on, a Monday anchor from pandas' `freq="W"` (which is
  Sunday-*ending*, D-022), a geography named three ways by three builders, a missing
  publication date.
- `calendar.week_start_of` is now public and `weekly_index` delegates to it, so the Sunday
  anchor has **one** implementation rather than one per module.
- `tests/conftest.py` — shared fixtures, and `harness_smoke`, which runs a source's frame
  through the real `run_backtest` and asserts a model was handed non-empty `X` at a real
  origin. All six modules use it.
- `src/chokepoint/sources/__init__.py` — the registry, importing **lazily**: for most of a
  six-builder session some modules do not exist, and an eager import would make the package
  unimportable until the last one landed.
- `scripts/build_features.py` — fetch every available source serially, validate each alone,
  assemble, snapshot and hash.

**Six builders, one module each** (`src/chokepoint/sources/`):

| module | features | availability basis |
|---|---|---|
| `gatun` | 9 | level: Saturday + 3 (next-day publication observed once, weekend margin assumed). Projection: reduced by fixed lead — the `lead2w` row for week W comes from the newest vintage issued on or before W−14, stamped with **that vintage's** date |
| `enso` | 9 | the issue date printed on each Diagnostic Discussion, carried weekly to the next issue, 5 weeks maximum. Observed ONI carried separately and labelled revised |
| `openmeteo` | 6 variables × 8 chokepoints + watershed precipitation | week_start + 14. ERA5's 5-day delay is documented, 6 days was observed, the rest is margin |
| `cds_seasonal` | 18 (request path only) | the 6th of the issue month from March 2023 |
| `economic` | spot ×4, GPR ×3, TPU, GSCPI, CLI ×5, STEO ×5×7 | GSCPI on its documented fourth business day; GPR next-day; others assumed and labelled |
| `calendar_features` | 5 | China: the State Council notice date from its URL. Ramadan and FAS: 1 Dec of the prior year |

**`DECISIONS.md` D-029 … D-034.**

## Verified

```
conda run -n ceo_stim python -m pytest -m "not slow and not network" -q
                                             -> 363 passed, 73 deselected in 11.8s
conda run -n ceo_stim ruff check .           -> All checks passed!
conda run -n ceo_stim python -c "from chokepoint import sources; print(sources.available())"
                                             -> all six True
```

Checked by hand rather than taken from the fleet's report:

- Every module's `available_at` logic read against the publication story in its own
  `SourceMeta.publication`. **No reference-period stamping anywhere.**
- `openmeteo` sends `models=era5` to the archive API and `models=era5_ocean` to the marine
  API, not the reverse. The archive deviation is justified in its docstring: the default
  `best_match` blends models.
- Every `min_days` below 7 is argued in code — 5 of 7 for Gatun's gauge, 3 for business-day
  price series ("a trading week has 5 days, 4 with a holiday, 3 around Christmas"), and
  `min_days=1` on the 28-day rolling precipitation sum, which is correct because
  `min_periods=28` already enforces the full window and there is one Saturday per week.
- All six test files use `harness_smoke` on their own output.
- The committed payload fixtures total **22 KB** across 25 files — response *shapes*, not
  datasets, consistent with D-008. The 2 MB `du` reading is FAT block overhead on `._*`
  files, which are gitignored and were not staged.
- No keys, tokens or personal names in the staged diff. `data/MANIFEST.json` is unchanged
  and carries no query string.

### The finding: the two covariate families with real lead time are not point-in-time

The ACP water-level projection and EIA's STEO both serve **only the current issue** and
carry no issue date. Every row either one produces in a fresh snapshot is therefore stamped
with the day it was downloaded, and **no past forecast origin could have seen it**.
`backtest.assert_features_usable` refuses both — correctly, since they are unreachable at
every origin in the run.

The response (D-032) is not to weaken the guard and not to drop the rows silently, which is
the vacuous-guard failure of D-025 exactly. It is `features.drop_unusable`, an **explicit**
split the caller asks for and is expected to print, with `features.availability_report` as
the table to read before believing any covariate did any work.

Three things follow and all three go in the write-up:

1. Those features become usable as vintages accumulate under `data/snapshots/` (D-004),
   which is why each fetch archives its own. A project snapshotting since 2019 would have a
   series this one cannot reconstruct. **It is worth starting the accumulation now even
   though nothing uses it this session.**
2. **The announced-policy channel is untouched.** An ACP advisory and an SCA circular carry
   a real announcement date, so their rows are available *before* the weeks they describe
   and survive the same filter. The lead-time thesis (D-003, D-015) rests on the **S04
   parsers**, not on the projection CSV — which raises S04's weight in the project.
3. CDS seasonal reforecasts back to 1981 are the one forecast family with a genuinely
   point-in-time training set. That makes the CDS blocker below more than a nice-to-have.

### Two fixes in my own `fetch.py` (D-033)

- **Keyed URLs were reaching exception messages and the committed manifest.** EIA, FAS and
  CDS all carry a key in the query string; `data/MANIFEST.json` is committed to a public
  repository. `fetch.redact` now strips the query at both boundaries rather than at each
  call site, because the call sites are written by six different people. Nothing had leaked
  — the manifest carries one ArcGIS URL with no key — but nothing prevented it either.
- **The `User-Agent` carried this repository's URL, and so an account name**, to every
  third-party service the project touches. None of them asks for a contact string. It is
  now generic.

## Broken or unfinished

**Blocked on Dom, all three:**

1. **CDS seasonal produces no data.** It needs (a) a free CDS account, an API token and the
   dataset licence accepted on the web, and (b) a GRIB or netCDF decoder — `cfgrib` +
   `eccodes`, or netCDF plus `xarray`/`h5netcdf`. None is installed and adding one is a
   D-027-class decision. The request, polling and download path is written and the failure
   is a clear `FetchError` at the decode step. **This is the only covariate family with a
   point-in-time training set back to 1981, so it is worth unblocking.**
2. **Neither EIA feed is verified.** A `DEMO_KEY` probe on STEO returned 403; the series ids
   and field names are from the builder's memory, not from a live response. To close: set
   `EIA_API_KEY` and run `pytest tests/test_economic.py -m network`.
3. **`truststore` is an undeclared dependency.** `esrqs.fas.usda.gov` omits its intermediate
   certificate, so the FAS marketing-year fetch succeeds only because `truststore` happens
   to be installed as another package's dependency. The module imports it optionally and
   falls back, so nothing crashes, but the feature silently depends on an accident. Either
   declare it in `pyproject.toml` or accept that the FAS window features will fail
   elsewhere.

**Not verified, and not claimed:**
- **No module's full `fetch()` has been run over the real date range** except
  `calendar_features` (2019-2020). The live verification in the table above is of
  endpoints, headers and response shapes, from small probes; the fixtures for `gatun`,
  `openmeteo` and `cds_seasonal` are hand-built in the observed shape.
- **The assembled frame has never existed.** `features.assemble` refusing a cross-source
  name collision is structurally safe — `validate_features(source=...)` pins each module to
  its own namespace — but the real assembly, and the first `run_backtest` with covariates
  in it, has not run.
- `enso`'s first full archive run is ~600 requests. It has not been made, so archive
  coverage is unknown and an unrecognised alert-status string will raise.
- `openmeteo`'s full multi-year fetch is estimated at 6-7 minutes and has not run.
- The idea scout is **still not activated** and has still never ticked. Three sessions now.
  The inbox was empty again.

**Smaller, recorded rather than smoothed over:**
- A narrow same-day `enso` run overwrites a wider snapshot of the same date.
- `economic` STEO stops at 6 months of lead rather than the ~24 the API offers, and has no
  `middle_east` features.
- `calendar_features` uses aladhan's Umm al-Qura method rather than the default, and adds a
  `raw_from_payloads` helper beyond its brief.
- The fast suite has grown from 4.8s to ~12s. Still well inside the one-minute rule, but
  the trend is worth watching as S04 adds parsers.

## Learned the hard way

- **A closed vocabulary is what makes six parallel builders produce one frame.** The
  geography segment of a feature name is a join key; six people naming places freely produce
  `panama`, `panama_canal` and `pan` for one place, and a join key invented in parallel does
  not join. `features.GEOGRAPHIES` is fixed and a builder needing a new one **reports it**
  (D-030). Not one of the six needed a geography that was not there, which suggests the
  vocabulary was drawn from the research notes rather than guessed.
- **Required keyword arguments beat documented conventions.** `weekly_from_daily` takes
  `available_lag_days` with no default, because stamping a weekly aggregate with
  `week_start` leaks up to six days — smaller than every real publication lag in this
  project and therefore invisible in every plot and every diagnostic. A default would have
  been taken by at least one builder.
- **The plan's per-horizon feature mechanism was unnecessary and would have been wrong**
  (D-029). Availability is a property of a **row**, not a column, so one covariate with
  honest publication dates already routes itself per horizon; two differently-lagged copies
  would collide on `(feature, week_start)` and the model would see the same week twice.
- **A guard that fires is not a guard to soften.** `assert_features_usable` refused two
  whole covariate families and the temptation was to relax it. Relaxing it would have
  produced a run reporting exogenous-only results built from covariates nobody could have
  had. The explicit split plus a printed report keeps the guard intact and makes the
  condition legible at build time instead of at backtest time (D-032).
- **Six builders will each invent an answer to any question the interface leaves open.**
  Four came back: how a monthly observation, a monthly forecast, a status bulletin and a
  daily series each become weekly rows. They agreed by luck more than design; D-034 fixes
  all four now, before S04's parsers add a fifth case.
- **A privacy defect hides in shared infrastructure, not in the new code.** Both `fetch.py`
  problems — keys in error text, an account name in the `User-Agent` — existed since S01 and
  only became reachable when six keyed sources were written against it. Check the shared
  module when the fleet's work changes what flows through it.

**Fleet conduct.** Six `general-purpose` builders under `master`, spawned in one message,
none sent back. No builder touched git, spawned an agent, edited outside its three paths, or
installed anything; `data/MANIFEST.json` is byte-identical. Deviations are listed above
rather than smoothed over. The `master` flagged `scripts/build_features.py` as an unexplained
file change — correctly, and it was mine, written while the fleet ran.

## Next exact step

Start **S04**, the announcement parsers, per `docs/PLAN.md` — and note that D-032 raised its
weight: the ACP advisory archive (1,006 PDFs) and the SCA navigation circulars (322 items)
now carry the **whole** announced-policy thesis, because the projection CSV cannot support
it from a single snapshot. The hand-coded ~25-row advisory CSV is the parser's labelled test
set, not the feature source (D-014), and the 2023-10-30 announcement of 22/20/18 slots that
was later eased is its hardest case: announcement date, effective date and realised outcome
stay three separate fields.

Before writing a parser, read `docs/RESEARCH.md` §11.2 — the SCA index is a SharePoint
`dsQueryResponse` block paged by ASP.NET `__doPostBack`, six rows at a time, and **the URL
slug is not a function of the circular number**, so `ServerUrl` is harvested from the index
rows and never brute-forced.

The parsers emit the same `features.FEATURE_COLUMNS` frame through the same contract, so
S04's builders get the same brief this session's did, plus one addition: an announcement's
`available_at` is its **announcement** date and its `week_start` is the week it takes effect,
which is the row shape `test_an_announced_feature_survives_the_cutoff_filter` already pins.
