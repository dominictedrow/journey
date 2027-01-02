# START HERE

> Read this first every session, then the newest file in `docs/handoffs/`, then this
> session's section in `docs/PLAN.md`. Merge `docs/ideas/inbox/` into `docs/IDEAS.md` before
> anything else.

**Project:** Can economic and environmental data **alone** forecast maritime chokepoint
throughput 2-4 weeks ahead, scored against AIS-derived truth? No shipping telemetry as a
predictor. The honest answer may be no, and that is a publishable result.

---

## CURRENT CHECKPOINT: v0.10 / 2027-01-01 (S07 closed: a null at all seven chokepoints)

| | |
|---|---|
| **Done** | S07b pre-registered then run on five series + Hormuz, cross-series reading (D-051), all-series figure, Panama validated against the ACP (D-050) |
| **Tests** | 540 fast, 75 slow, `ruff` clean |
| **Last handoff** | [S07b](docs/handoffs/2027-01-01_s07b_five_series.md) |
| **Windows box** | Not needed before S10 |

### The result: no exogenous-only model beats the trailing 4-week mean anywhere
| WAPE % (h=2 / h=4) | **mean4 (the bar)** | `sarimax_exog` | `gbm_exog` | `gbm_exog` nested oracle |
|---|---|---|---|---|
| Panama | **5.24 / 5.67** | 7.05 / 6.57 | 6.13 / 6.86 | 6.52 / 6.79 |
| Suez | **4.97 / 6.03** | 9.65 / 10.36 | 6.19 / 7.54 | 6.19 / 7.11 |
| Bosporus | **7.43 / 7.94** | 8.50 / 10.69 | 8.34 / 8.71 | 7.30 / 8.17 |
| Bab el-Mandeb | **5.46 / 6.81** | 11.06 / 21.20 | 11.08 / 14.62 | 11.51 / 15.01 |
| Malacca | **2.93 / 3.13** | 4.05 / 7.77 | 3.71 / 4.49 | 3.51 / 4.49 |
| Cape | **6.43 / 7.63** | 11.52 / 15.97 | 10.23 / 11.25 | 9.72 / 10.70 |
| Gibraltar | **3.75 / 4.07** | 4.27 / 7.06 | 4.12 / 4.62 | 3.86 / 4.35 |

- S07b verdict (pre-registered reading): a null at every series, and the oracle does not
  clear the 10% margin at any of them. No headline interval lies wholly above zero.
  Hormuz (not headline) agrees.
- Bab el-Mandeb is twice the bar's error: no Red Sea covariate in the shared set. Gibraltar's
  SPA rejection at h=4 is ETS, a baseline, not our models.
- **The target's error is not stationary**: PortWatch runs -7% against the ACP at Panama
  (-9.7% in 2026) and -22 to -31% against the ministry at Bosporus in 2026.

### Next exact task
S08, showcase hardening (PLAN S08): `Makefile`, `scripts/aggregate.py` →
`results/headline_metrics.json` + `results/backtest_scores.csv` with provenance, and
`tests/test_published_results.py`. Check the `.gitignore` sweep of `results/` first.

### Open questions for Dom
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
- [x] S06 Audit round 1 (three reviewers)
- [x] S07 Generalise, and the Panama-vs-Suez comparison
- [ ] S08 Showcase hardening
- [ ] S09 Streamlit app and write-up
- [ ] S10 GPU arm — gated, optional, needs a new decision row

## Prior checkpoints
- **v0.9 / 2027-01-01 (S07, Panama vs Suez: a null at both canals).** Audit stragglers
  closed, Suez scored, PortWatch validated at Bosporus (D-047), shared covariates, the
  Panama-vs-Suez figure. Handoff: [S07](docs/handoffs/2027-01-01_s07_panama_vs_suez.md).
- **v0.8 / 2026-12-31 (S06, audit round 1: no leakage, nested oracle, the null holds).**
  Three audits, nested oracle (D-041/D-042), Panama still a null against mean4. Handoff:
  [S06](docs/handoffs/2026-12-31_s06_audit_round1.md).
- **v0.7 / 2026-12-31 (S05, Panama scored: no skill beyond persistence).** Design matrix,
  covariate models, comparison statistics, oracle, ablation and placebos, run on Panama.
  Against mean4 (D-040) every covariate model loses. Handoff:
  [S05](docs/handoffs/2026-12-31_s05_panama_models_oracle_placebos.md).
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
