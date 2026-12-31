# START HERE

> Read this first every session, then the newest file in `docs/handoffs/`, then this
> session's section in `docs/PLAN.md`.

**Project:** Can economic and environmental data **alone** forecast maritime chokepoint
throughput 2-4 weeks ahead, scored against AIS-derived truth? No shipping telemetry as a
predictor. The honest answer may be no, and that is a publishable result.

---

## CURRENT CHECKPOINT: v0 / 2026-12-31 (S00, research and planning)

| | |
|---|---|
| **Done** | Scope chosen, data sources verified live, naive baselines measured, repo scaffold |
| **App state** | No application code yet |
| **Tests** | Package import test only |
| **Last handoff** | [S00](docs/handoffs/2026-12-31_s00_planning.md) |
| **Windows box** | Not needed. Everything here is tabular and runs on the Mac |

### The bar to beat
A trailing 4-week mean of PortWatch gets **4-8% WAPE** at 2-4 weeks on the major chokepoints.
Malacca 3.9%, Bab el-Mandeb 4.2%, Suez 4.5%, Panama 4.9%. That is the number to beat, and it
uses telemetry this project is not allowed to use as input.

### Next exact task
Start **S01**. Write `src/chokepoint/portwatch.py`: page the `Daily_Chokepoints_Data`
FeatureServer (loop on `exceededTransferLimit`, never assume a page size), write a dated
snapshot to `data/snapshots/`, and return a tidy daily frame. Then reproduce the §6 baseline
table in `docs/RESEARCH.md` as a test.

### Open questions for Dom
- Project name is provisional.
- Heavy PortWatch pulls may need an email to `copyright@imf.org`; see `docs/RESEARCH.md` §1.

---

## Session map
- [ ] S01 PortWatch loader, weekly snapshots, reproduce the naive baselines
- [ ] S02 Full baseline suite (seasonal naive, ETS/SARIMA, rolling-origin harness)
- [ ] S03 Panama covariates: Gatun, ENSO, hand-coded ACP advisories
- [ ] S04 Panama models, exogenous-only vs exogenous-plus-lags
- [ ] S05 Audit round 1
- [ ] S06 Generalise to the other chokepoints, regime-aware scoring
- [ ] S07 Streamlit app and write-up
- [ ] Final: polish and ship

## Prior checkpoints
None yet.
