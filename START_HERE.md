# START HERE

> Read this first every session, then the newest file in `docs/handoffs/`, then this
> session's section in `docs/PLAN.md`. Merge `docs/ideas/inbox/` into `docs/IDEAS.md` before
> anything else.

**Project:** Can economic and environmental data **alone** forecast maritime chokepoint
throughput 2-4 weeks ahead, scored against AIS-derived truth? No shipping telemetry as a
predictor. The honest answer may be no, and that is a publishable result.

---

## CURRENT CHECKPOINT: v0.7 / 2026-12-31 (S05, Panama scored: no skill beyond persistence)

| | |
|---|---|
| **Done** | Design matrix (D-037), `sarimax_exog`/`gbm_exog` and their plus-lags twins, `stats/tests.py` (HAC CI, MDE, DM-HLN, TOST, BH, SPA, MCS), oracle, ablation, circular-shift and random-date placebos. All run on Panama; numbers in `results/s05_panama.json` |
| **Tests** | 487 fast in ~44s, `ruff` clean |
| **Last handoff** | [S05](docs/handoffs/2026-12-31_s05_panama_models_oracle_placebos.md) |
| **Windows box** | Not needed before S10 |

### The result, both ways, because D-039 is open
| WAPE % (h=2 / h=4) | mean52 (named bar) | **mean4 (strongest here)** | `sarimax_exog` | `gbm_exog` | `gbm_exog` oracle |
|---|---|---|---|---|---|
| Panama, 259/257 origins | 8.98 / 9.35 | **5.24 / 5.67** | 7.05 / 6.57 | 6.13 / 6.86 | 5.93 / 6.52 |

- Against mean4 every covariate model loses. For `gbm_exog` at h=2 the 90% CI is [-32%, -2%],
  so any improvement is ruled out. SPA p is 0.91 / 0.96. **Even the oracle loses to mean4.**
- Against mean52 the covariate models "win" by 21-32%, but last value, ETS and SARIMA win by more.
  mean52 is the best baseline only before 2023-10. The scored window contains the drought.
- The signal is real but small. `gbm_exog` beats all 20 circular shifts (p = 0.048), draft
  restrictions sit 3.0 transits/day below trend (random-date p = 0.013, **5 episodes**), and
  slots are the family that matters.

### Next exact task
**Dom decides D-039**: is Panama's bar the pre-registered *rule* (strongest baseline, which
is mean4 on this window; recommended, gives a null) or the *named* mean52? Then start
**S06**, audit round 1, with the three briefs in the S05 handoff, and add a slow test
pinning `results/s05_panama.json`.

### Open questions for Dom
- **D-039**, above. It decides the headline.
- Unchanged: the SCA fixture (keep it or paraphrase it), the CDS account and GRIB decoder,
  the EIA key, `truststore`, the idea scout (never ticked; `launchctl bootstrap`),
  `connect-chrome`, and the project name.

---

## Session map
- [x] S01 PortWatch loader, snapshots, manifest, reproduce the naive baselines
- [x] S02 Baseline suite, rolling-origin harness, results schema
- [x] S03 Covariate fetchers (six builders)
- [x] S04 Announcement parsers: ACP advisories and SCA circulars
- [x] S05 Panama models, oracle and placebos
- [ ] S06 Audit round 1 (three reviewers)
- [ ] S07 Generalise, and the Panama-vs-Suez comparison
- [ ] S08 Showcase hardening
- [ ] S09 Streamlit app and write-up
- [ ] S10 GPU arm — gated, optional, needs a new decision row

## Prior checkpoints
- **v0.6 / 2026-12-31 (S04, announced policy as data).** Announcement table resolved
  point-in-time, ACP and SCA parsers scored on held-out documents (precision 1.0), full
  archives fetched, first feature snapshot `2027-01-01`. Handoff:
  [S04](docs/handoffs/2026-12-31_s04_announcement_parsers.md).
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
