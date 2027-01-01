# START HERE

> Read this first every session, then the newest file in `docs/handoffs/`, then this
> session's section in `docs/PLAN.md`. Merge `docs/ideas/inbox/` into `docs/IDEAS.md` before
> anything else.

**Project:** Can economic and environmental data **alone** forecast maritime chokepoint
throughput 2-4 weeks ahead, scored against AIS-derived truth? No shipping telemetry as a
predictor. The honest answer may be no, and that is a publishable result.

---

## CURRENT CHECKPOINT: v0.5 / 2026-12-31 (S03, six covariates and a lead-time finding)

| | |
|---|---|
| **Done** | The covariate contract, frozen and committed before the fleet started, and six source modules written against it in parallel. **The two covariate families with real lead time turn out not to be point-in-time from one snapshot** — see below |
| **App state** | `fetch.py`, `portwatch.py`, `calendar.py`, `backtest.py`, `results.py`, `regimes.py`, `baselines.py`, `metrics.py`, `features.py`, and `sources/{gatun,enso,openmeteo,cds_seasonal,economic,calendar_features}.py`. No announcement parsers yet — all S04 |
| **Tests** | 363 fast in ~12s, `ruff` clean, `pip check` clean |
| **Data** | Snapshot `2026-12-31`, 81,704 rows, 2019-01-01 → 2026-12-27, `sha256 8e175da4…`. No feature snapshot yet |
| **Last handoff** | [S03](docs/handoffs/2026-12-31_s03_covariate_fetchers.md) |
| **Windows box** | Not needed before S10, which is gated and may never run |

### A single-vintage forecast product is not point-in-time (D-032)
The ACP water-level projection and EIA's STEO serve **only the current issue** and carry no
issue date, so every row either produces is stamped with the day it was downloaded and no
past forecast origin could have seen it. `assert_features_usable` refuses both, correctly.
`features.drop_unusable` splits them off **explicitly** — the caller asks and prints the
result, because an automatic drop is the vacuous-guard failure of D-025 — and
`scripts/build_features.py` reports it at build time. Three consequences:

1. They become usable as vintages accumulate under `data/snapshots/` (D-004). **Worth
   starting that accumulation now**, even though nothing uses it this session.
2. **The announced-policy channel is untouched**: an ACP advisory and an SCA circular carry a
   real announcement date, so their rows are available before the weeks they describe. The
   lead-time thesis (D-003, D-015) therefore rests on the **S04 parsers** — which raises
   S04's weight in the whole project.
3. CDS seasonal reforecasts to 1981 are the one forecast family with a point-in-time
   training set, so the CDS blocker below is more than a nice-to-have.

### The bar to beat — unchanged since S01, and still the only thing any claim is measured against
The **strongest naive baseline per series and horizon** (D-023), not the trailing 4-week mean
everywhere. Beating it by less than **10% relative** is not an improvement anyone would act on
(`PREREGISTRATION.md`). **136 forecast origins at h=2, 134 at h=4.**

| Chokepoint | Benchmark | WAPE 2wk / 4wk |
|---|---|---|
| Malacca | 4-week mean | 3.9 / 4.5 |
| Bab el-Mandeb | 4-week mean | 4.2 / 4.6 |
| Suez | 4-week mean | 4.5 / 5.0 |
| **Panama** | **52-week mean** | **4.8 / 4.9** (the 4-week mean gets 4.9 / 5.6) |
| Cape | 4-week mean | 6.7 / 7.4 |
| Hormuz | 4-week mean | 7.3 / 7.9 |

And it is **not one bar**: inside the events the same 4-week mean runs 7.99 at Suez, 11.15 at
Panama and 16.16 at Cape (S02). The weeks exogenous data could plausibly help are the weeks
persistence is already at 10-16%, and those windows are small. Both halves go in the write-up.

### Next exact task
Start **S04**, the announcement parsers. Read `docs/RESEARCH.md` §11.2 first: the SCA index is
a SharePoint `dsQueryResponse` paged by ASP.NET `__doPostBack`, six rows at a time, and **the
URL slug is not a function of the circular number** — harvest `ServerUrl` from the index rows,
never brute-force it. The ~25-row hand-coded advisory CSV is the parser's labelled test set,
not the feature source (D-014); the 2023-10-30 announcement of 22/20/18 slots that was later
eased is its hardest case, and announcement date, effective date and realised outcome stay
three separate fields. S04's builders get this session's brief plus one addition: an
announcement's `available_at` is its **announcement** date and its `week_start` is the week it
takes effect — the row shape
`tests/test_features.py::test_an_announced_feature_survives_the_cutoff_filter` already pins.

### Open questions for Dom — three of these block code
- **CDS seasonal needs a free account, an API token, the dataset licence accepted on the web,
  and a GRIB/netCDF decoder** (`cfgrib`+`eccodes`, or netCDF + `xarray`/`h5netcdf`). None is
  installed; adding one is a D-027-class decision. The request path is written and fails
  cleanly at the decode step.
- **Neither EIA feed is verified.** A `DEMO_KEY` probe on STEO returned 403 and the series ids
  are from a builder's memory. Set `EIA_API_KEY` and run `pytest tests/test_economic.py -m network`.
- **`truststore` is an undeclared dependency.** `esrqs.fas.usda.gov` omits its intermediate
  certificate, so the FAS fetch works only because `truststore` is installed as another
  package's dependency. Declare it in `pyproject.toml`, or accept that those features fail
  elsewhere.
- The idea scout is **built but has still never ticked — three sessions now**. One
  `launchctl bootstrap`, in the comment at the top of `scripts/com.chokepoint.scout.plist`.
- `connect-chrome` is still blocked by auto mode, so MARAD advisories, UKMTO incidents and the
  SCA statistics endpoint remain unverified (RESEARCH §12). One approved browser session
  settles all three, and the SCA statistics endpoint would give Suez an independent ground
  truth.
- Project name is still provisional.

---

## Session map
- [x] S01 PortWatch loader, snapshots, manifest, reproduce the naive baselines
- [x] S02 Baseline suite, rolling-origin harness, results schema
- [x] S03 Covariate fetchers (six builders)
- [ ] S04 Announcement parsers: ACP advisories and SCA circulars
- [ ] S05 Panama models, oracle and placebos
- [ ] S06 Audit round 1 (three reviewers)
- [ ] S07 Generalise, and the Panama-vs-Suez comparison
- [ ] S08 Showcase hardening
- [ ] S09 Streamlit app and write-up
- [ ] S10 GPU arm — gated, optional, needs a new decision row

## Prior checkpoints
- **v0.4 / 2026-12-31 (S02, the harness scores the bar).** Leakage guard, rolling-origin
  harness, frozen result schemas, regime windows, six baselines, WAPE/MASE/RelMAE; the §6 bar
  reproduced through the production path at 0.0537pp mean / 0.200pp worst, agreeing with S01's
  hand walk to 1e-6pp. **The bar degrades inside the events** — trailing 4-week mean WAPE at
  h=4 runs 4.25 at Suez in baseline weeks against 7.99 inside the Red Sea diversion, 5.00 at
  Panama against 11.15 in the acute drought, 7.94 at Cape against 16.16 in the 2026 decline —
  so the pooled 3.9-7.9% bar is partly an average over periods where persistence is easy, and
  the windows where exogenous data could help are small (n=8 at Cape, n=22 at the 2026
  blockade). Both halves go in the write-up. Handoff:
  [S02](docs/handoffs/2026-12-31_s02_harness_baselines_metrics.md).
- **v0.3 / 2026-12-31 (S01, the loader works).** PortWatch loader, canonical hashing, dated
  snapshots, committed manifest, weekly calendar; the §6 bar reproduced by hand to 0.054pp.
  Handoff: [S01](docs/handoffs/2026-12-31_s01_portwatch_loader.md).
- **v0.2 / 2026-12-31 (S00b, expanded plan).** Four research passes, ten-session plan, fleet
  model, pre-registration committed, idea scout built. Handoff:
  [S00b](docs/handoffs/2026-12-31_s00b_expanded_plan.md).
- **v0 / 2026-12-31 (S00, research and planning).** Scope chosen, data sources verified live,
  naive baselines measured, repo scaffolded. Handoff:
  [S00](docs/handoffs/2026-12-31_s00_planning.md).
