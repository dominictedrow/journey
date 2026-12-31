# START HERE

> Read this first every session, then the newest file in `docs/handoffs/`, then this
> session's section in `docs/PLAN.md`. Merge `docs/ideas/inbox/` into `docs/IDEAS.md` before
> anything else.

**Project:** Can economic and environmental data **alone** forecast maritime chokepoint
throughput 2-4 weeks ahead, scored against AIS-derived truth? No shipping telemetry as a
predictor. The honest answer may be no, and that is a publishable result.

---

## CURRENT CHECKPOINT: v0.3 / 2026-12-31 (S01, the loader works)

| | |
|---|---|
| **Done** | PortWatch loader, canonical hashing, dated snapshots, committed manifest, weekly calendar. **The §6 baseline bar is reproduced from our own code to 0.054pp** |
| **App state** | `fetch.py`, `portwatch.py`, `calendar.py`. No models, no harness, no metrics — all S02 |
| **Tests** | 93 fast in 1.95s, 2 network. `ruff` clean, `pip check` clean |
| **Data** | Snapshot `2026-12-31`, 81,704 rows, 2019-01-01 → 2026-12-27, `sha256 8e175da4…` |
| **Last handoff** | [S01](docs/handoffs/2026-12-31_s01_portwatch_loader.md) |
| **Windows box** | Not needed before S10, which is gated and may never run |

### The bar to beat — restated in S01, and it moved
The bar is the **strongest naive baseline per series and horizon**, which is the trailing
4-week mean on five of the six headline series and **the 52-week mean at Panama** (D-023).

| Chokepoint | Benchmark | WAPE 2wk / 4wk |
|---|---|---|
| Malacca | 4-week mean | 3.9 / 4.5 |
| Bab el-Mandeb | 4-week mean | 4.2 / 4.6 |
| Suez | 4-week mean | 4.5 / 5.0 |
| **Panama** | **52-week mean** | **4.8 / 4.9** (the 4-week mean gets 4.9 / 5.6) |
| Cape | 4-week mean | 6.7 / 7.4 |
| Hormuz | 4-week mean | 7.3 / 7.9 |

All of it uses telemetry this project is not allowed to use as input, and beating it by less
than **10% relative** is not an improvement anyone would act on — see `PREREGISTRATION.md`.
**136 forecast origins at h=2, 134 at h=4** — that is the denominator for every test in S05.

### Next exact task
Start **S02**. Write `tests/test_backtest.py` **first**: the leakage guard that fails when a
feature's availability date is later than the forecast origin (D-006). Then
`src/chokepoint/results.py` — freeze the row schema before any builder starts — then
`src/chokepoint/backtest.py`. Only then spawn the two builders for `baselines.py` and
`metrics.py`. Nothing parallel touches the harness.

### Open questions for Dom
- **D-023 needs your sign-off.** S01 amended `PREREGISTRATION.md` and `CLAUDE.md` to benchmark
  Panama on the 52-week mean instead of the 4-week mean, because the 4-week bar there is
  beatable-by-the-margin while still losing to an average. Done before any model was fitted,
  which is the only point at which amending a pre-registration is free, but it is your call.
- Project name is still provisional.
- The idea scout is **built but not running**, and has never ticked. One `launchctl bootstrap`,
  in the comment at the top of `scripts/com.chokepoint.scout.plist`.
- `connect-chrome` was blocked by auto mode during research, so MARAD advisories, UKMTO
  incidents and the SCA statistics endpoint are still unverified (RESEARCH §12).
- Heavy PortWatch pulls may need an email to `copyright@imf.org`; see RESEARCH §1 and §9.1. One
  full-history pull per snapshot is the current pattern and is modest.

---

## Session map
- [x] S01 PortWatch loader, snapshots, manifest, reproduce the naive baselines
- [ ] S02 Baseline suite, rolling-origin harness, results schema
- [ ] S03 Covariate fetchers (5-6 builders)
- [ ] S04 Announcement parsers: ACP advisories and SCA circulars
- [ ] S05 Panama models, oracle and placebos
- [ ] S06 Audit round 1 (three reviewers)
- [ ] S07 Generalise, and the Panama-vs-Suez comparison
- [ ] S08 Showcase hardening
- [ ] S09 Streamlit app and write-up
- [ ] S10 GPU arm — gated, optional, needs a new decision row

## Prior checkpoints
- **v0.2 / 2026-12-31 (S00b, expanded plan).** Four research passes, ten-session plan, fleet
  model, pre-registration committed, idea scout built. Handoff:
  [S00b](docs/handoffs/2026-12-31_s00b_expanded_plan.md).
- **v0 / 2026-12-31 (S00, research and planning).** Scope chosen, data sources verified live,
  naive baselines measured, repo scaffolded. Handoff:
  [S00](docs/handoffs/2026-12-31_s00_planning.md).
