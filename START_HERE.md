# START HERE

> Read this first every session, then the newest file in `docs/handoffs/`, then this
> session's section in `docs/PLAN.md`. Merge `docs/ideas/inbox/` into `docs/IDEAS.md` before
> anything else.

**Project:** Can economic and environmental data **alone** forecast maritime chokepoint
throughput 2-4 weeks ahead, scored against AIS-derived truth? No shipping telemetry as a
predictor. The honest answer may be no, and that is a publishable result.

---

## CURRENT CHECKPOINT: v0.6 / 2026-12-31 (S04, announced policy as data, scored held-out)

| | |
|---|---|
| **Done** | `announcements.py`, the contract both parsers share: an announcement table resolved point-in-time by "latest announced wins each day", with fixed-lead `_lead2w`/`_lead4w` rows. Hand-coded ground truth (88 ACP rows, 34 SCA rows) as package data. `sources/acp_advisories.py` and `sources/sca_circulars.py`, each scored on documents its author never saw |
| **Tests** | 448 fast in ~30s, `ruff` clean, all eight sources importable |
| **Data** | Full archives fetched: 629 ACP advisories, 322 SCA circulars. **First assembled feature snapshot** `2027-01-01`, 46,403 rows, 129 features, `sha256 fca06357…`; the live ground-truth tests pass on it |
| **Last handoff** | [S04](docs/handoffs/2026-12-31_s04_announcement_parsers.md) |
| **Windows box** | Not needed before S10 |

### Parser scores: precision is 1.0 everywhere, and the in-sample numbers were not the real ones
| parser | in-sample | held-out, fresh |
|---|---|---|
| ACP | P 1.0 / R 0.989 (86/87) | **P 1.0 / R 0.90** (9/10, six 2019-20 advisories) |
| SCA | P 1.0 / R 1.0 (33/33) | **P 1.0 / R 1.0** (4/4, plus a pilotage "surcharge of 50%" trap, correctly ignored) |

The first ACP held-out check scored **recall 0.57 with a wrong number** — a Panamax draft
assigned to the Neopanamax locks — against 0.99 in-sample. The builder got the failing
sentences, not the answers, fixed the rules generally, and a *second* fresh set gave the row
above. Held-out sets live in `src/chokepoint/data/*_holdout.csv` and **never go into a
builder brief**.

### The bar to beat — unchanged since S01
The **strongest naive baseline per series and horizon** (D-023), beaten by at least **10%
relative** (`PREREGISTRATION.md`). Panama's bar is the **52-week mean, 4.8 / 4.9 WAPE** at
2 / 4 weeks; Suez's is the 4-week mean, 4.5 / 5.0. Inside the events the 4-week mean runs
7.99 at Suez and 11.15 at Panama (S02) — the windows where announced policy could help are
the windows where persistence is already worst, and they are small.

### Next exact task
Start **S05**, the Panama models, oracle and placebos, on `data/snapshots/2027-01-01/features.parquet`
(129 features: ACP, SCA and gatun). Run the oracle on the announced-policy features first:
they are the only Panama covariates with point-in-time lead (D-032). Three things to settle
before code:
1. **Panama's bar is the 52-week mean** (D-023), although `docs/PLAN.md` S05 still says
   the 4-week mean.
2. **There are no slot rows before November 2023**, because normal capacity is never
   announced. Whether "nothing announced" means normal capacity is a decision row, not a
   silent fill.
3. **`arch` is not installed**, and the SPA and Model Confidence Set need it. That is a
   dependency decision.

### Open questions for Dom
- **The SCA test fixture is 16 KB of trimmed real circular payloads.** That follows S03's
  precedent of committing response shapes, but it is closer to the line than paraphrase. Keep
  or replace?
- Unchanged from S03, and still blocking code: the **CDS account + GRIB/netCDF decoder**, the
  **EIA key**, and **`truststore`** as an undeclared dependency.
- The idea scout has **never ticked — four sessions now**. One `launchctl bootstrap`, in the
  comment at the top of `scripts/com.chokepoint.scout.plist`.
- `connect-chrome` is still blocked by auto mode (MARAD, UKMTO, the SCA statistics endpoint).
- Project name is still provisional.

---

## Session map
- [x] S01 PortWatch loader, snapshots, manifest, reproduce the naive baselines
- [x] S02 Baseline suite, rolling-origin harness, results schema
- [x] S03 Covariate fetchers (six builders)
- [x] S04 Announcement parsers: ACP advisories and SCA circulars
- [ ] S05 Panama models, oracle and placebos
- [ ] S06 Audit round 1 (three reviewers)
- [ ] S07 Generalise, and the Panama-vs-Suez comparison
- [ ] S08 Showcase hardening
- [ ] S09 Streamlit app and write-up
- [ ] S10 GPU arm — gated, optional, needs a new decision row

## Prior checkpoints
- **v0.5 / 2026-12-31 (S03, six covariates and a lead-time finding).** The covariate contract
  and six source modules. The ACP water-level projection and EIA's STEO serve only the current
  issue, so they are not point-in-time from one snapshot (D-032), which put the lead-time thesis
  on the S04 parsers. Handoff: [S03](docs/handoffs/2026-12-31_s03_covariate_fetchers.md).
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
