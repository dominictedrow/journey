# Plan

One section per session. Each session ends shippable: fast tests green, handoff written,
branch pushed.

---

## S01 — PortWatch loader and snapshots

**Files**
- `src/chokepoint/portwatch.py` — page `Daily_Chokepoints_Data/FeatureServer/0`. Loop on
  `exceededTransferLimit`; never assume a page size (it returned 10,000 despite the FAQ
  saying 1,000). Write a dated snapshot to `data/snapshots/YYYY-MM-DD/` (D-004) and return a
  tidy daily frame.
- `src/chokepoint/calendar.py` — daily → weekly aggregation, with the blackout days
  (2022-05-12, 2023-02-14, 2024-01-09) handled explicitly rather than silently averaged over.
- `tests/test_portwatch.py` — network-marked fetch test, plus offline tests on a small pinned
  fixture.

Drop Bering, Magellan and Kerch from the target set (RESEARCH §1) and record why.

**Subagents:** none. This is the shared interface.

---

## S02 — Baseline suite and scoring harness

**Files**
- `src/chokepoint/baselines.py` — last value, 4-week mean, 52-week mean, seasonal naive, ETS,
  SARIMA.
- `src/chokepoint/backtest.py` — rolling origin with refitting, horizons 2 and 4 weeks, WAPE
  and MASE, scored overall **and per regime** (RESEARCH §5).
- `tests/test_backtest.py` — the harness must fail loudly if any feature's availability date
  is later than the forecast origin. Write that test first; it is the leakage guard (D-006).

Reproduce the §6 table in `docs/RESEARCH.md` against a pinned snapshot. Expect small
differences from revisions; investigate rather than overwrite.

**Subagent A:** baselines. **Subagent B:** scoring metrics.

---

## S03 — Panama covariates

The one place exogenous data plausibly carries signal (D-003).

**Files**
- `src/chokepoint/sources/gatun.py` — history CSV and the projection CSV (two preamble lines;
  archive each vintage, only the current one is served).
- `src/chokepoint/sources/enso.py` — ONI and weekly SST from NOAA CPC.
- `src/chokepoint/sources/openmeteo.py` — precipitation, wind, gusts; waves with
  `models=era5_ocean` (the default returns nulls before ~Oct 2021).
- `data/acp_advisories.csv` — hand-coded, ~25 rows, from RESEARCH §2. **Announcement date and
  effective date are separate columns**; the 2023-10-30 announcement of 22/20/18 slots was
  later eased, so `realised` is a third column.

Every row carries an availability date (D-006).

**Subagent A:** Gatun and ENSO. **Subagent B:** Open-Meteo. The advisories CSV is hand-coded
by the lead, not a subagent — the easing nuance matters.

---

## S04 — Panama models

Exogenous-only and exogenous-plus-lags, side by side (D-001). SARIMAX with exogenous
regressors, then pooled LightGBM. Nothing neural without a new decision row.

The headline number: does exogenous-only beat the 4-week mean at 4.9% / 5.6% WAPE? Report it
whichever way it falls (D-009).

---

## S05 — Audit round 1

`code-reviewer` over everything. Hunt specifically for: any path where PortWatch values reach
a feature column, availability dates off by the publication lag, rolling-origin refitting that
silently reuses a fitted model, regime boundaries off by a week, and WAPE computed on a
different denominator between tables.

---

## S06 — Generalise

Apply the Panama pipeline to Suez, Bab el-Mandeb, Malacca, Cape and Gibraltar. Pooled vs
per-chokepoint models. Hormuz runs but is reported separately (D-007).

This is where the real answer appears: Panama may have skill because of announced draft
restrictions, and nowhere else may. That asymmetry is the interesting finding, not a failure.

---

## S07 — App and write-up

Streamlit: pick a chokepoint and a horizon, see forecast vs actual vs baselines, with regime
bands shaded and the disruption windows marked. The write-up leads with the baseline bar,
then the exogenous-only result, then the per-regime breakdown, then limitations — AIS
spoofing, modelled tonnage, and restated history.
