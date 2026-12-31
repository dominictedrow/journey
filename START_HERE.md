# START HERE

> Read this first every session, then the newest file in `docs/handoffs/`, then this
> session's section in `docs/PLAN.md`. Merge `docs/ideas/inbox/` into `docs/IDEAS.md` before
> anything else.

**Project:** Can economic and environmental data **alone** forecast maritime chokepoint
throughput 2-4 weeks ahead, scored against AIS-derived truth? No shipping telemetry as a
predictor. The honest answer may be no, and that is a publishable result.

---

## CURRENT CHECKPOINT: v0.4 / 2026-12-31 (S02, the harness scores the bar)

| | |
|---|---|
| **Done** | Leakage guard, rolling-origin harness, frozen result schemas, regime windows, six baselines, WAPE/MASE/RelMAE. **The §6 bar reproduces through the production path at 0.0537pp mean / 0.200pp worst, and the harness agrees with S01's hand walk to 1e-6pp** |
| **App state** | `fetch.py`, `portwatch.py`, `calendar.py`, `backtest.py`, `results.py`, `regimes.py`, `baselines.py`, `metrics.py`. No covariates yet — all S03 |
| **Tests** | 213 fast in 4.8s, 63 slow in 21s, 2 network. `ruff` clean, `pip check` clean |
| **Data** | Snapshot `2026-12-31`, 81,704 rows, 2019-01-01 → 2026-12-27, `sha256 8e175da4…` |
| **Last handoff** | [S02](docs/handoffs/2026-12-31_s02_harness_baselines_metrics.md) |
| **Windows box** | Not needed before S10, which is gated and may never run |

### The bar is not one bar — it degrades inside the events
S02 scored the baselines per regime for the first time. Trailing 4-week mean WAPE at h=4:
Suez 4.25 in baseline weeks against **7.99** inside the Red Sea diversion; Bab el-Mandeb 4.09
against **10.49**; Panama 5.00 against **11.15** in the acute drought; Cape 7.94 against
**16.16** in the 2026 decline. So the pooled 3.9-7.9% bar is partly an average over periods
where persistence is easy, and the weeks exogenous data could plausibly help are the weeks the
naive baseline is at 10-16%. The headroom inside an event is larger than the pooled bar
suggests **and** those windows are small — n=8 at Cape, n=22 at the 2026 blockade — so nothing
there will be significant alone. Both halves go in the write-up.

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
**Dom signed off on D-023 on 2026-12-31**, so the per-series benchmark is settled and the
Panama row is binding on S02 and S05.
**136 forecast origins at h=2, 134 at h=4** — that is the denominator for every test in S05.

### Next exact task
Start **S03**, the covariate fetchers. Write `tests/test_features.py` **first**: the
builder-facing contract that a feature frame is `(week_start, feature, value, available_at)` and
that every covariate's `available_at` is its **publication date, shifted at construction time**
(D-006). Then freeze a `features.py` assembly interface before spawning the 5-6 fetcher builders
`docs/PLAN.md` names. The guard they must satisfy already exists and already fails correctly, so
wire each fetcher through a one-origin `run_backtest` smoke test rather than trusting its own
unit tests. Read `docs/RESEARCH.md` §11 before re-researching any source, and §11.4 for the
contamination list — D-019 means a canal authority's own transit table is the target wearing a
different hat, not a feature.

### Open questions for Dom
- Project name is still provisional.
- The idea scout is **built but not running**, and has never ticked — two sessions on now. One
  `launchctl bootstrap`, in the comment at the top of `scripts/com.chokepoint.scout.plist`.
- `CLAUDE.md` and `docs/PLAN.md` disagreed over who owns `metrics.py`; S02 split it along the
  real seam (D-024) rather than picking a winner. Worth a read before S03 hands out scope.
- `connect-chrome` was blocked by auto mode during research, so MARAD advisories, UKMTO
  incidents and the SCA statistics endpoint are still unverified (RESEARCH §12).
- Heavy PortWatch pulls may need an email to `copyright@imf.org`; see RESEARCH §1 and §9.1. One
  full-history pull per snapshot is the current pattern and is modest.

---

## Session map
- [x] S01 PortWatch loader, snapshots, manifest, reproduce the naive baselines
- [x] S02 Baseline suite, rolling-origin harness, results schema
- [ ] S03 Covariate fetchers (5-6 builders)
- [ ] S04 Announcement parsers: ACP advisories and SCA circulars
- [ ] S05 Panama models, oracle and placebos
- [ ] S06 Audit round 1 (three reviewers)
- [ ] S07 Generalise, and the Panama-vs-Suez comparison
- [ ] S08 Showcase hardening
- [ ] S09 Streamlit app and write-up
- [ ] S10 GPU arm — gated, optional, needs a new decision row

## Prior checkpoints
- **v0.3 / 2026-12-31 (S01, the loader works).** PortWatch loader, canonical hashing, dated
  snapshots, committed manifest, weekly calendar; the §6 bar reproduced by hand to 0.054pp.
  Handoff: [S01](docs/handoffs/2026-12-31_s01_portwatch_loader.md).
- **v0.2 / 2026-12-31 (S00b, expanded plan).** Four research passes, ten-session plan, fleet
  model, pre-registration committed, idea scout built. Handoff:
  [S00b](docs/handoffs/2026-12-31_s00b_expanded_plan.md).
- **v0 / 2026-12-31 (S00, research and planning).** Scope chosen, data sources verified live,
  naive baselines measured, repo scaffolded. Handoff:
  [S00](docs/handoffs/2026-12-31_s00_planning.md).
