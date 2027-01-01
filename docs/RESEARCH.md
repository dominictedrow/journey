# Research notes

Gathered 2026-12-31 by a delegated research pass that queried the endpoints directly.
Tags: **[C]** confirmed against a primary source or computed, **[S]** secondary source only,
**[U]** unconfirmed or inferred.

---

## 0. The four things that shape the design

1. **The ground truth has three large regime breaks:** Red Sea (Dec 2023 on), Panama
   (2023-24, and live again in 2026), Hormuz (Mar 2026 on). [C]
2. **The naive bar is high.** A trailing 4-week mean of PortWatch gets about 4-8% WAPE on
   weekly counts at 2-4 weeks on the major chokepoints (§6). That baseline uses telemetry, so
   it is a benchmark, not an input.
3. **Do not build on FRED, and commit no third-party data.** FRED's terms ban caching and
   archiving. IMF commercial reuse needs permission.
4. **"GBM beats a fancy spatiotemporal model" is a weak headline** — it is the expected
   result from the general forecasting literature. The defensible question is *do exogenous
   data add skill over persistence, scored without leakage?* (D-001)

## 1. IMF PortWatch — the target variable [C]

Base: `https://services9.arcgis.com/weJ1QsnbMYJlCHdG/arcgis/rest/services`. No API key.

| Service (`/FeatureServer/0`) | Content | Coverage at check |
|---|---|---|
| `Daily_Chokepoints_Data` | 81,704 rows, 28 chokepoints | 2019-01-01 → 2026-12-27 |
| `Daily_Ports_Data` | 6,039,036 rows, 2,071 ports | 2019-01-01 → 2026-12-25 |
| `PortWatch_chokepoints_database` | id, name, lat/lon, vessel counts, top industries | static |
| `PortWatch_ports_database` | port metadata, `LOCODE`, `ISO3` | static |
| `portwatch_disruptions_database` | `eventtype, eventname, fromdate, todate, affectedports` | events |

**Chokepoint fields:** `date` (DateOnly); `year, month, day`; `portid, portname`; `ObjectId`;
counts `n_container, n_dry_bulk, n_general_cargo, n_roro, n_tanker, n_cargo, n_total`;
tonnes `capacity_container, capacity_dry_bulk, capacity_general_cargo, capacity_roro,
capacity_tanker, capacity_cargo, capacity`. (`*_cargo` means all non-tanker.)

**Paging.** Ports cap at 1,000 rows, or 5,000 with `maxRecordCountFactor=5`. Chokepoints
returned 10,000 per page despite the FAQ saying 1,000. **Loop on `exceededTransferLimit` and
never assume a page size.**

```
.../Daily_Chokepoints_Data/FeatureServer/0/query
  ?where=portid%3D%27chokepoint2%27&outFields=*&orderByFields=date
  &resultOffset=1000&resultRecordCount=1000&f=json
```

Working date filter: `where=portid='chokepoint2' AND date >= DATE '2024-01-01'`.

**The 28 ids** (`chokepointN`): 1 Suez, 2 Panama, 3 Bosporus, 4 Bab el-Mandeb, 5 Malacca,
6 Hormuz, 7 Cape of Good Hope, 8 Gibraltar, 9 Dover, 10 Oresund, 11 Taiwan, 12 Korea,
13 Tsugaru, 14 Luzon, 15 Lombok, 16 Ombai, 17 Bohai, 18 Torres, 19 Sunda, 20 Makassar,
21 Magellan, 22 Yucatan, 23 Windward Passage, 24 Mona, 25 Balabac, 26 Bering, 27 Mindoro,
28 Kerch.

**Poor targets:** Bering (63% zero days), Magellan (~4 ships/day), Kerch (very noisy). [C]

**Cadence and revisions.** Updated weekly, Tuesdays 9am ET; newest data is 2-9 days old. [C]
History *is* restated, mostly in method batches: 2024 coverage backfill; 2025 ballast and
vessel-classification changes plus chokepoints 25-28 added; Mar 2026 Hormuz boundary change;
Jul and Aug 2026 more AIS sampling and spoofing filters. A 19 Dec mirror snapshot matched
current data exactly on all 81,312 shared rows, so revisions are batchy rather than constant
churn. **There is no official vintage archive — snapshot weekly** (D-004).

**Counts vs tonnes.** A count is a boundary crossing, same ship recounted only after 48h.
`capacity*` is **not** ship capacity: it is modelled cargo — payload share from reported
draft, dimensions and block coefficient, times deadweight tonnage, with a ballast adjustment.
Draft is typed in by crews and is often wrong; IMF advises relative changes and 7- or 14-day
smoothing. IMF reports 0.80 correlation between its global trade *volume* nowcast and CPB
data, but that is port-based, not chokepoint-level; **no chokepoint-level validation against
canal authorities was found** [C for the figure, U for chokepoint accuracy].
→ Weekly `n_total` is the primary target, `capacity` secondary (D-002).

**Known defects:** blackout days 2022-05-12, 2023-02-14, 2024-01-09.
> **Checked in S01 against the 2026-12-31 snapshot and not reproduced (D-021).** None of
> the three is defective. Against the centred 29-day median of all-chokepoint totals they
> run 1.041, 1.010 and 0.890, and Suez reads 67 transits on 2022-05-12 against 60/68/63/75
> on the days either side. They are kept, not excluded. The days that *are* defective are
> platform-wide AIS coverage gaps — 11 of them, clustered as **2021-10-11** (14 of 28
> chokepoints below 60% of their own local median, Luzon Strait at zero), **2024-08-15 to
> 18** and **2025-12-08 to 11**. Detector: `chokepoint.calendar.coverage_outliers`. Receiver expansion in
Nov 2021 raised Malacca traffic. Hormuz anomalies flagged 27-28 Apr 2026, and a spike to 39
transits on 29 Apr against 3-11 on neighbouring days. [C]

**Licence.** [IMF terms](https://www.imf.org/en/about/copyright-and-terms): copy, use and
redistribute with attribution; commercial reuse needs permission (`copyright@imf.org`). The
general terms also prohibit automated bulk download without permission and use for LLM
training. The documented API is the intended route, but that tension is real — email them
before any heavy pull. Required citation, from the current FAQ:
**"Sources: Kpler; UN Global Platform; IMF PortWatch (portwatch.imf.org)."**

**Mirror:** [datahub.io/core/shipping-chokepoints](https://datahub.io/core/shipping-chokepoints),
`data/daily.csv`, renamed columns (`total_ships`, `total_tonnes`), ~2 weeks behind, update
cadence unproven. Fallback only.

## 2. Panama — the best shot at real skill

ACP draft restrictions are **announced weeks ahead** and are genuinely exogenous. This is the
one place where exogenous-only forecasting has a plausible edge (D-003).

**Gatun Lake, easy [C].** Daily history 1965-01-01 → 2026-12-30:
`https://evtms-rpts.pancanal.com/eng/h2o/Download_Gatun_Lake_Water_Level_History.csv`
(`DATE_LOG, GATUN_LAKE_LEVEL(FEET)`). Projection:
`.../eng/h2o/Gatun_Water_Level_Projection.csv` (two preamble lines; `projected_date,
projected_gatun_water_level, surcharge_pcent, max_neopanamax_draft_ft, max_panamax_draft_ft`)
— only the current vintage is served, so archive it. No licence statement found [U]: fetch at
run time, commit nothing.

**Restrictions and transits, a pain.** The [advisories
page](https://pancanal.com/en/maritime-services/advisory-to-shipping/) embeds ~1,000 PDF
links; text extracts but there is no structured draft history. Hand-code a ~25-row CSV. No
machine-readable daily transit series from the ACP; monthly operations PDFs only. [C/S]

**2023-24 window** [C unless tagged]

| Effective | Change |
|---|---|
| 2023-03-01 / 03-15 / 03-28 | Neopanamax draft 49.5 / 49.0 / 48.5 ft (normal 50) |
| 2023-05-03 | 47.0 ft, falling to 44 ft by late Oct |
| 2023-07-30 | ~32 transits/day |
| 2023-11-03 / 11-07 | 25 / 24 booking slots |
| announced 2023-10-30 | 22 (Dec), 20 (Jan), 18 (Feb 2024) — **later eased, do not label as realised** |
| 2024-01-16 | slots raised to 24 [S] |
| 2024-08-15 | 50 ft restored |
| 2024-09-01 | 36 slots restored |

PortWatch magnitude: ~33 transits and 935 kt/day in 2022 → trough 19.5 and 514 kt in Jan 2024
(−41%, −45%). PortWatch's own event window is 2023-11-03 → 2024-08-05.
Suggested labels: onset 2023-03-01; acute 2023-11-03 → 2024-08-05; normal from 2024-09-01.

**Corrected in S04 from the advisories themselves.** The 2023 steps in the table above are
*effective* dates that were mostly announced four weeks ahead (A-08-2023 on 28 Feb for 28 Mar,
A-09 on 9 Mar for 7 Apr, ...), and several were moved: A-17-2023 brought A-14's and A-16's
steps forward, and A-22, A-25/A-26 and A-30-2023 postponed the 44.0 and 43.5 ft steps, the
last indefinitely. The 2026 list below is missing **A-25-2026's second step, 47.5 ft from
3 Sep**, which A-29-2026 (20 Aug) postponed to 1 Oct and A-33-2026 then postponed
indefinitely; A-29 also cut slots to 9 Neopanamax and 25, then 23, Panamax. The index has
**1,136 rows**, not 1,006 — duplicates across categories included — and at least two index
labels point at the wrong PDF (A-22-2024 serves A-43-2024; A-43-2024 serves A-11-2026).

**2026 episode** [C]: A-18 (4 Jun) 49.5 ft from 3 Jul; A-22 (1 Jul) 49.0 from 24 Jul, 48.5
from 15 Aug; A-25 (5 Aug) 48.0 from 26 Aug; A-33 (4 Sep) 47.5 step postponed; A-36 (28 Sep)
back to 49.0, 33 slots from 15 Oct; A-42 (9 Nov) 50 ft, 34 slots; A-44 (2 Dec) 49.0 again
from 27 Dec. PortWatch Panama ran ~34-35/day in Apr and 27-28 in Oct-Dec 2026.

## 3. Weather and environment

| Source | Access | Licence | Pain |
|---|---|---|---|
| Open-Meteo archive | `https://archive-api.open-meteo.com/v1/archive?latitude=9.12&longitude=-79.77&start_date=2019-01-01&end_date=2019-01-03&daily=precipitation_sum,wind_speed_10m_max,wind_gusts_10m_max&timezone=UTC` | CC BY 4.0, no key, ~10k calls/day | Easy [C] |
| Open-Meteo marine | `https://marine-api.open-meteo.com/v1/marine?latitude=-34.9&longitude=20.9&start_date=2019-01-01&end_date=2019-01-01&daily=wave_height_max&models=era5_ocean` | same | Easy [C] |
| ERA5 (CDS) | `~/.cdsapirc` with `url: https://cds.climate.copernicus.eu/api` + token; `cdsapi>=0.7.7`; accept dataset terms on the web first | CC BY 4.0 | Moderate: queues, request caps |
| Copernicus Marine waves | `GLOBAL_MULTIYEAR_WAV_001_032`, dataset `cmems_mod_glo_wav_my_0.2deg_PT3H-i`, variable `VHM0` | own licence, attribution | Moderate |

**Use Open-Meteo first** — enough for point or small-grid covariates (D-005).

- **Wave trap:** the default marine model returns nulls for 2019; data exists from ~Oct 2021.
  Pass `models=era5_ocean`. [C]
- **Visibility** comes back null from the archive API [C]; ERA5 single levels likely has no
  visibility variable [U].
- ERA5 datasets [C]: `reanalysis-era5-single-levels` (~6 days behind),
  `derived-era5-single-levels-daily-statistics`, `derived-drought-historical-monthly`.
  Wave reanalysis ends 31 Oct 2026 in the catalogue, so recent data needs the
  analysis/forecast product [U].
- Volume estimate [U]: 6 boxes of 5°×5°, 2019-2026, hourly, 6 variables ≈ 2 GB packed; daily
  statistics ≈ 0.1 GB. Chunk monthly.

**Panama basin drought:** Gatun level is the most direct measure. Also ERA5-Drought
(SPI/SPEI, monthly, 1940 → Nov 2026) [C]; CHIRPS v3 daily rainfall at
`https://data.chc.ucsb.edu/products/CHIRPS/v3.0/` [C, directory only]; ENSO at
`https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt` and `.../wksst9120.for` — both
live, and a strong El Niño is under way (ONI 2.73 for SON 2026). [C]

## 4. Economic covariates

| Source | Access | Freq | Verdict |
|---|---|---|---|
| EIA (Brent, fuels) | `https://api.eia.gov/v2/petroleum/pri/spt/data/` (free key; `DEMO_KEY` worked) | daily | **Easy** [C] |
| NY Fed GSCPI | `https://www.newyorkfed.org/medialibrary/research/interactives/data/gscpi/gscpi_interactive_data.csv` | monthly → Nov 2026 | Easy [C] |
| Geopolitical risk (Caldara-Iacoviello) | `https://www.matteoiacoviello.com/gpr_files/data_gpr_daily_recent.xls` | daily | Easy [C]; likely the most useful event signal |
| Trade policy uncertainty | `https://www.policyuncertainty.com/media/All_Daily_TPU_Data.csv` | daily | Easy [C] |
| OECD CLI (PMI substitute) | `https://sdmx.oecd.org/public/rest/data/OECD.SDD.STES,DSD_STES@DF_CLI,/USA.M.LI...AA...H?startPeriod=2019-01&format=csvfile` | monthly → Nov 2026 | Easy [C], revised |
| RWI/ISL container index | xlsx at `https://www.rwi-essen.de/containerindex` | monthly | Free [C]; filename changes each release |
| UN Comtrade | `https://comtradeapi.un.org/public/v1/preview/C/M/HS?reporterCode=156&period=202401&cmdCode=TOTAL&flowCode=M` | monthly, lagged | Keyless preview 500 rows [C]; redistribution restricted [S]. Weights only |
| **FRED** | works, but terms ban storing/caching/archiving [C] | — | **Do not use.** Pull from EIA/BTS/BLS/Census instead |
| Freightos FBX | public page | weekly | **Paywalled behind a free-looking front** [S] |
| Baltic Dry Index | — | — | **No legitimate free feed.** Do not scrape |
| Global PMI | — | — | Paid, proprietary [U] |
| Bunker prices | Ship & Bunker pages | daily | No licence or API found [U]. Use Brent as proxy |

**Leakage rule:** key every covariate by **publication date, not reference period**. A
monthly index for September is not known in September (D-006).

## 5. Event windows [C unless tagged]

| Label | Dates | PortWatch magnitude, transits/day |
|---|---|---|
| Panama drought | §2 | 33 → 19.5 |
| Red Sea diversion | Galaxy Leader seized 2023-11-19 [S]; PortWatch event from 2023-12-16, open-ended | Bab el-Mandeb 77 (Nov 2023) → 39 (Jan 2024) → ~31-33 through 2025; tonnes ~3.5 Mt → ~1.0 Mt. Suez 77 → 48 → ~37. Cape 49 → 86 (Feb 2024) |
| Red Sea sub-events | US-Houthi ceasefire 2025-05-06; ships sunk Jul 2025; halt 2025-10-10 [S] | no clear recovery in counts |
| Red Sea 2026 | Houthi blockade on Saudi shipping 2026-07-20 [S], [MARAD](https://www.maritime.dot.gov/msci/2026-013-red-sea-bab-el-mandeb-strait-gulf-aden-arabian-sea-and-somali-basin-houthi-attacks) | Bab el-Mandeb 34 (Jul) → 26-28 (Aug-Dec) |
| Hormuz | war from 2026-02-28 [S]; PortWatch event from 2026-03-01, open-ended | 89 on 26 Feb → 20 on 1 Mar → 0 on 4 Mar; monthly 3-13 since |

The Cape also fell to 70-74 in Nov-Dec 2026; cause not investigated.

**Jamming and spoofing.** Windward reports 393 of 642 logged Hormuz transits in Aug 2026
(61%) were false, from GPS jamming [S — vendor, about its own pipeline, not PortWatch]. Dark
tankers mean counts understate real traffic [S]. PortWatch added spoofing filters in Jul and
Aug 2026 [C]. **How much error remains in PortWatch for Hormuz or the Red Sea is
unquantified** [U] → exclude Hormuz after Mar 2026 from headline scoring, or report it
separately (D-007).

## 6. Baselines [C, computed by the research pass]

Weekly means, data before 2023-10-01, forecast origins from early 2021. WAPE %, 2wk / 4wk
ahead, on counts. Ignores publication lag and revisions, so real-time figures are worse.

> **Reproduced from this repo's own loader in S01.** All 48 cells, at **0.054pp mean
> absolute error and 0.200pp worst case**, against the 2026-12-31 snapshot
> (`sha256 8e175da4...`). Test: `tests/test_research_baselines.py`; protocol and tolerances
> pinned in `tests/baseline_pins.json`.
>
> Two things the protocol above did not record, recovered by sweeping for them (D-022):
> **weeks start on Sunday** — Monday-start leaves 0.28pp mean error with six cells over
> 0.5pp — and **"early 2021" is 2021-02-01**, giving **136 origins at h=2 and 134 at h=4**.
> Those origin counts are the denominator for every significance test in S05 (D-016) and
> are pinned.
>
> **Superseded by D-040:** on the scored window the 4-week mean is Panama's bar too. The
> paragraph below is the pre-drought §6 fact and stays true of this table.
>
> **Panama's bar is the 52-week mean, not the 4-week mean** (D-023). It is in the table
> below and was simply not called out: 4.8 against 4.9 at h=2, 4.9 against 5.6 at h=4. The
> note under the table about Panama's missing autocorrelation is the reason. Panama is
> co-primary, so `PREREGISTRATION.md` and `CLAUDE.md` were amended before any model was fitted.

| Chokepoint | Last week | 4-wk mean | 52-wk mean | Same week last year |
|---|---|---|---|---|
| Suez | 5.6 / 5.8 | **4.5 / 5.0** | 7.4 / 7.8 | 13.3 / 13.4 |
| Panama | 5.0 / 6.1 | **4.9 / 5.6** | 4.8 / 4.9 | 7.3 / 7.3 |
| Bab el-Mandeb | 5.3 / 5.2 | **4.2 / 4.6** | 6.7 / 7.0 | 11.5 / 11.6 |
| Hormuz | 8.0 / 9.2 | **7.3 / 7.9** | 10.2 / 10.4 | 11.9 / 11.8 |
| Malacca | 4.4 / 5.0 | **3.9 / 4.5** | 8.6 / 9.2 | 13.8 / 13.9 |
| Cape | 8.1 / 8.7 | **6.7 / 7.4** | 9.1 / 9.3 | 12.3 / 12.2 |

**Panama and Cape weekly counts have almost no autocorrelation at 4 weeks (~0.1)** in this
period, so there may be little to predict beyond the level.

**Table stakes:** last value, 4-week mean, 52-week mean, seasonal naive, ETS or SARIMA,
SARIMAX with exogenous regressors, pooled LightGBM. Run an exogenous-only *and* an
exogenous-plus-lags variant so the cost of the constraint is visible (D-001).

## 7. Prior art

- General: LightGBM dominated [M5](https://doi.org/10.1016/j.ijforecast.2021.11.013); linear
  models beat several transformers in [Zeng et al.](https://arxiv.org/abs/2205.13504).
- Ports, mixed: on [Singapore container
  throughput](https://doi.org/10.3390/forecast6030038) SARIMAX beat XGBoost, and LightGBM
  reportedly beat LSTM [S].
- **No** solid TFT / PatchTST / graph-temporal benchmark on chokepoints or port throughput was
  found. That is a search result, not proof of absence.

| Work | What it does | Difference from this project |
|---|---|---|
| [Bhaduri & Yusuf, Dec 2026](https://arxiv.org/abs/2612.38648) | recovery after 334 sharp falls across PortWatch chokepoints | uses traffic history, event-conditional |
| [maritime-disruption-agent](https://github.com/adityagujjar2001-ui/maritime-disruption-agent) | XGBoost + SARIMAX, 8 chokepoints, 1-16 days; WAPE 14.6% vs 15.0% for a 28-day mean | traffic-based, short horizon. **Closest baseline evidence — it barely beat naive** |
| [Beni-18 PR #20](https://github.com/Beni-18/AI_Powered_Prediction_of_Global_Supply_Chain_Logistics_Bottlenecks/pull/20) | LSTM, Transformer, GCN on 23 nodes; no graph benefit [S] | unfinished |
| IMF [WP 2025/93](https://www.imf.org/en/Publications/WP/Issues/2025/05/16/Nowcasting-Global-Trade-from-Space-566957), [WP 2026/099](https://www.imf.org/en/publications/wp/issues/2026/05/19/nowcasting-country-level-trade-estimates-using-imf-portwatch-576176) | nowcasting trade from PortWatch | nowcast, not forecast |

Nobody was found doing exogenous-only, 2-4 week, chokepoint-level, AIS-scored forecasting.

## 8. Making a negative result defensible

### 8.1 The gap that kills most null results: power, not tests

~410 weekly points, a 156-week minimum train and h=4 give ~250 origins per series, but loss
differentials at h=4 overlap, so the **effective n is nearer 75**. A Diebold-Mariano test on
that has poor power against a 5% improvement. "p=0.31, therefore no skill", published without
a minimum detectable effect, is one sentence from being dismissed.

**Required**, per series × horizon: the MDE at 80% power from the observed HAC standard error
of the loss differential — `mde = (1.96 + 0.84) * se_dhat / mean_baseline_loss` — then the
sentence *"we can rule out improvements larger than X%; we cannot rule out improvements
smaller than X%."* That sentence is what makes the null credible. [C, methodological]

### 8.2 Tests, and which claim each one supports

| Claim | Tool |
|---|---|
| "A is not *better* than B" (weak) | Diebold-Mariano + Harvey-Leybourne-Newbold, per series × horizon |
| "No model in the pool beats B" (familywise-controlled) | Hansen SPA, benchmark = trailing 4-week mean |
| "B cannot be excluded from the set of best models" | Model Confidence Set |
| "A and B are *equivalent* within Δ" (the strong claim) | TOST / HAC CI on the loss differential vs a pre-registered Δ — hand-rolled |
| "We could not have detected an improvement below X" | MDE — hand-rolled |

**`statsmodels.tsa.stattools.diebold_mariano_test` exists as of statsmodels 0.15.0
(2026-08-27)** [C]:

```python
diebold_mariano_test(y, forecast_a, forecast_b, *, lags=None, criterion='mse',
                     power=2, harvey_adj=False, horizon=1)
```

- `harvey_adj=True` applies the HLN (1997) small-sample rescaling and switches to Student's t.
- **Always pass `horizon=2` / `horizon=4`.** It sets the Newey-West lag count to
  `max(horizon-1, ceil(nobs**(1/3)))`; the default of 1 under-corrects the HAC variance for
  overlapping multi-step forecasts.
- `criterion` takes a callable, so DM can run directly on the absolute errors feeding WAPE.
- `clark_west_test` appears **only in the 0.16 dev docs** (the 0.15 page 404s). Do not write
  code against it. [C]
- Cross-check once against `dieboldmariano` 1.1.0 (pure stdlib) — independent implementations
  historically disagreed on the long-run-variance normalisation at h>1. [C]

**Nesting caveat — two sentences in the write-up, not a research project.** A SARIMAX without
exogenous terms nests a trailing mean; under nesting DM is undersized (Clark & West 2007,
10.1016/j.jeconom.2006.05.023). Counter-argument to cite and adopt: Diebold (2015,
10.1080/07350015.2014.983236) — DM compares *forecasts*, not models, so the objection does not
bite on realised pseudo-out-of-sample paths.

**`arch` 9.0.0 (2026-11-11)** for the multiple-comparison machinery [C]:

```python
arch.bootstrap.MCS(losses, size, reps=1000, block_size=None, method='R'|'max', bootstrap='stationary', *, seed=None)
arch.bootstrap.SPA(benchmark, models, block_size=None, reps=1000, bootstrap='stationary', studentize=True, nested=False, *, seed=None)
arch.bootstrap.StepM(benchmark, models, size=0.05, ...)
arch.bootstrap.optimal_block_length(x)  # -> DataFrame with b_sb, b_cb (Politis-White)
```

Set `block_size` from `optimal_block_length` rather than guessing — a free credibility point.
The MCS yields a *constructive* sentence: *"the trailing 4-week mean is retained in the 90%
Model Confidence Set for 7/7 series at both horizons."* Report the MCS **size** alongside: a
90% set containing all eight models means the data cannot distinguish anything, which is
itself the finding.

**Equivalence testing: no forecasting-specific procedure or package exists** [C — searched
for]. Hand-roll TOST — regress the loss differential on a constant with `OLS(d,
ones(n)).fit(cov_type='HAC', cov_kwds={'maxlags': h-1})`, then two one-sided tests against ±Δ;
or equivalently report the HAC 90% CI on the relative loss differential and show it sits
inside ±Δ. Do **not** use `ttost_paired` — it assumes i.i.d. and will understate variance. Set
Δ before looking at results and justify it operationally. Say in the README that this is
borrowed from biostatistics rather than standard forecasting practice; the honesty is itself a
credibility signal.

**`PREREGISTRATION.md`, committed and dated before the backtest runs, is the cheapest
credibility available.** Git history is the timestamp.

### 8.3 Multiple comparisons: 7 series × 8 models × 2 horizons = 112 tests

- **Hansen SPA is the primary instrument** — `H0: no model in the pool has superior predictive
  ability to the benchmark`, familywise error controlled via a stationary-bootstrap joint
  distribution. Strictly better than eight DM tests with Bonferroni, because it accounts for
  dependence between models' loss differentials. Hansen (2005) 10.1198/073500105000000063;
  White's Reality Check 10.1111/1468-0262.00152.
- **Benjamini-Hochberg across series** — `statsmodels.stats.multitest.multipletests(pvals,
  method='fdr_bh')` on the 14 (series × horizon) DM p-values for the headline model. One
  function call, table stakes.
- **Driscoll-Kraay panel pooling (strong flex):** chokepoint series are contemporaneously
  correlated through shared weather and ENSO shocks, which BH does not handle. Stack all loss
  differentials and test the pooled mean with `cov_type='hac-groupsum', cov_kwds={'time':
  t_index, 'maxlags': h-1}`. There is no maintained panel-DM package; this is the hand-rolled
  equivalent. [C, signature verified]
- **Romano-Wolf StepM** adds little beyond SPA for a null — it returns an empty superior set.
  Nice-to-have.
- **MCB / Nemenyi** (`scikit-posthocs` 0.20.0, 2026-12-20) is what the M-competitions use for
  ranking, but **7 series is badly underpowered** and the critical difference will be
  enormous. Include the diagram if you like the picture; label it underpowered.
- **Multi-horizon joint testing:** Quaedvlieg (2021) 10.1080/07350015.2019.1620074 has no
  Python implementation. Cite it, test the horizons separately, note the limitation.

### 8.4 Metric conventions

Report three families:

1. **WAPE** — keep it; the 3.9-7.3% bar in §6 is quoted in it. `utilsforecast.losses.wape`. It
   is scale-free but **not unit-free across series**, so it is valid within a chokepoint and
   dubious averaged across chokepoints of very different volume.
2. **MASE** — the M-competition lingua franca. **The denominator question, settled from the
   primary source:** M4's own `M4-info.csv` sets Weekly frequency to **1**, and the benchmark
   code computes the denominator as the in-sample MAE of a lag-`freq` naive. So **M4 used a
   plain random-walk denominator for weekly data, not a 52-week seasonal naive.** Use
   `seasonality=1` for comparability; report `seasonality=52` as a clearly-labelled second
   column. [C, pulled the file directly] Hyndman & Koehler 10.1016/j.ijforecast.2006.03.001.
3. **RelMAE / skill score** — `utilsforecast.losses.rmae(df, models, baseline, ...)`. A table
   of RelMAE values clustered on 1.00 with HAC CIs straddling 1.00 is the **single most
   legible artifact of a null result**.

Skip RMSSE (a column, no argument). Do not headline sMAPE — asymmetric, undefined at zero, and
transit counts hit zero during closures. Driver: `utilsforecast.evaluation.evaluate(df,
metrics, train_df=..., ...)` with `functools.partial(mase, seasonality=1)`. utilsforecast
0.2.17 (2026-10-05), maintained. [C]

### 8.5 Forecastability, reported *before* the results

This reframes the project from "my models failed" to "I measured the ceiling first, then
confirmed it."

- **Spectral entropy, table stakes.** `antropy.spectral_entropy(x, sf, method='welch',
  normalize=True)`; antropy 0.2.3 (2026-10-17). This is what Hyndman's `tsfeatures` calls
  `entropy`. Kang, Hyndman & Smith-Miles (2017) 10.1016/j.ijforecast.2016.09.004.
- **Permutation entropy** at `order=3` only — order 5 needs 120 ordinal patterns and 410
  points cannot support it.
- **Kaboudan κ** with a stated caveat: it returns ~0.875 on a *pure random walk*, which is
  close to what these series may be. Use the **block-shuffle** variant and report both. Same
  machinery as the §8.6 placebo, so one implementation buys two exhibits.
- **The `tsfeatures` Python port is stale** (0.4.5, 2023-06-20). Prefer `antropy`; pin if
  used.
- **Skip the largest Lyapunov exponent** — it needs thousands of points; using it on 410
  invites a reviewer to say you don't know what the method needs.
- **Be honest about bounds.** None of these yields a *bound*; the literature claims only
  correlation with observed performance (arXiv:2507.13556). Do not write "entropy implies a
  WAPE floor of X%."

**The strongest single exhibit available: the perfect-foresight covariate oracle.** Give
LightGBM the *realised future* covariate values. If it still cannot beat the trailing mean,
the covariates carry no signal, full stop, and no amount of modelling fixes it. That is a
constructive upper bound you can actually compute.

### 8.6 Placebos and ablations, ranked by value per line

1. **Leave-one-covariate-out.** Refit dropping each covariate family. The table every reviewer
   looks for. Trivial inside the existing backtest loop.
2. **Perfect-foresight oracle** (above).
3. **Circular-shift covariate placebo, not i.i.d. permutation.** Permuting a column breaks its
   autocorrelation and pushes the model off its training manifold, inflating apparent
   importance — Hooker, Mentch & Zhou (2021) 10.1007/s11222-021-10057-z. Shift the covariate
   by a random number of weeks, wrapping around: preserves marginal distribution *and*
   autocorrelation, destroys only alignment with the target. Citing Hooker for *why* signals
   reading past the tutorials.
4. **Block bootstrap of loss differentials** — free, since the same resampling already runs
   inside SPA/MCS. `StationaryBootstrap` (Politis & Romano 1994), `optimal_block_length`.
5. **Random-date placebo for draft restrictions** — redraw the restriction dates 1000 times,
   season-matched, and show the true-date effect sits inside the placebo distribution. Also
   the in-space version: assign a restriction to a chokepoint that never had one. Abadie,
   Diamond & Hainmueller (2010) 10.1198/jasa.2009.ap08746. High narrative value.

### 8.7 Rolling-origin mechanics

- **Expanding by default, 156-week (3-year) minimum train.** SARIMAX with annual seasonality
  needs ≥2 full cycles; the series start in 2019, so 156 weeks puts the first origin in early
  2022, *after* COVID. ~250 origins. 104 weeks is the floor below which seasonal terms are
  unidentified. **State the number of origins per series in the results table** — it is the
  denominator for every test in §8.2.
- Report a 156-week **sliding-window** robustness run too; one line, free via `input_size` /
  `fixed_train_size`.
- **Refit every origin.** 7 series × 250 origins × 8 models is nothing on CPU.
- **Two distinct leakage channels.** (a) Overlapping horizons → the `gap` parameter. (b)
  **Covariate vintage leakage, the one that will actually bite:** training on a draft
  restriction's *effective* date rather than its *announcement* date leaks the future. For a
  null claim this is conservative, but it must be documented per covariate, because a reader's
  first objection to a null is "maybe you used the covariates wrong."
- Canon: Tashman (2000) 10.1016/S0169-2070(00)00065-0; Bergmeir & Benítez (2012)
  10.1016/j.ins.2011.12.028; Bergmeir, Hyndman & Koo (2018) 10.1016/j.csda.2017.11.003.

**Library support, verified [C]:**

| Library | Version | Rolling origin | Exog | Gap | Per-feature availability dates |
|---|---|---|---|---|---|
| `skforecast` | 0.28.0 / 2026-12-17 | `TimeSeriesFold` + `backtesting_forecaster` | yes | **native `gap`** | no |
| `mlforecast` | 1.1.0 / 2026-07-10 | `MLForecast.cross_validation` | yes | no | **partial, see below** |
| `statsforecast` | 2.1.1 / 2026-07-16 | `.cross_validation(...)` | via `X_df` | no | no |
| `sktime` | 1.3.0 / 2026-11-08 | `ExpandingWindowSplitter` + 10 more | yes | implicit | no |
| `darts` | 0.48.1 / 2026-10-16 | `historical_forecasts` | yes | no | no |

**No library handles per-feature availability dates.** Hand-roll it: shift each covariate by
its own publication lag *once at feature-construction time*, so every column reaching the
backtester is already "as-known-at-t". Then no library-level embargo is needed.

**The one near-miss, and the most useful API finding in this pass:** `mlforecast`'s
`horizon_features` / `horizon_feature_templates` map 1-indexed horizons to *different* dynamic
exogenous columns (templates contain exactly one `{h}`, e.g. `['enso_h{h}']`), used with
`max_horizon` / `horizons`. That is precisely the mechanism for "this covariate is known 2
weeks ahead but not 4": build `enso_h2` and `enso_h4` with different vintage lags and let
mlforecast route them per horizon. Barely documented outside the parameter table. Worth
implementing and documenting in the README — a non-obvious leakage detail that shows the
project was built by someone who thought about it. [C]

Embargo concept: López de Prado (2018), *Advances in Financial Machine Learning*, ISBN
978-1-119-48208-6. Note `mlfinlab`, which implemented it, is no longer freely maintained.

### 8.8 Intervals — supporting exhibit, not headline

The interesting version of the claim is *"the naive baseline's intervals are as sharp as the
model's at equal empirical coverage"*, which needs only residual-quantile intervals plus a
coverage/sharpness table. Full conformal machinery is where projects go to die.

If it is wanted anyway: **`skforecast` 0.28.0** fits the pipeline best —
`backtesting_forecaster(..., interval=..., interval_method='conformal', n_boot=250,
use_binned_residuals=True)`. **MAPIE 1.6.0** `TimeSeriesRegressor(estimator,
method='enbpi'|'aci', cv=BlockBootstrap)` works with `LGBMRegressor` but **not** with
statsmodels SARIMAX (not an sklearn estimator); for SARIMAX use
`sktime.forecasting.conformal.ConformalIntervals`, or just take empirical quantiles of
rolling-origin residuals — 5 lines and perfectly defensible.

Dead or to avoid: **`aws-fortuna` abandoned** (0.2.0, 2024-12-08); **`properscoring` dead**
(2015) → use **`scoringrules` 0.12.0** (2026-11-08) for CRPS. `scoringrules.crps_poisson` and
`crps_negbinom` are **directly relevant — transit counts are counts**, and scoring them
against a count distribution rather than a Gaussian is a cheap, genuine differentiator. Also
report `utilsforecast.losses.coverage` and `winkler_score`: coverage plus sharpness is the
honest two-number summary. [S] A third-party benchmark (arXiv:2611.36063) reports
statsforecast's default `ConformalIntervals` undercovering badly (~61-66% against a 90%
target), improving to ~80% at 10 windows — verify empirical coverage yourself whichever
library is used.

### 8.9 Skip list for §8

NEX-CP / weighted non-exchangeable conformal (no package, no payoff); `aws-fortuna`;
`properscoring`; Lyapunov exponents; Quaedvlieg multi-horizon uniform SPA (cite, don't build);
StepM on top of SPA; full CRPS over a predictive distribution when only points and intervals
are produced; Nemenyi as a load-bearing test.

## 9. What makes the repo credible on GitHub

**Three things carry almost all the signal:** (1) one command reproduces the README's numbers,
(2) the numbers exist as committed machine-readable artifacts that a test asserts against, (3)
the README states the negative result as a measurement with a tolerance, not as an apology.
Most of the rest is cargo cult at this scale.

### 9.1 Reproducibility when the data cannot be committed

- **`pooch` for every fetch** — the scientific-Python standard for "download on demand, verify
  SHA-256 against a registry, cache locally". SciPy itself uses it (`scipy.datasets`); 1.9.0
  released 2026-01-30. Gives hash verification and cache management, which is 90% of what DVC
  would give here. JOSS: 10.21105/joss.01943. [C]
- **Committed `data/MANIFEST.json`** per snapshot: URL/endpoint, UTC fetch timestamp, row
  count, min/max date, schema version, and the SHA-256 of the **canonicalised** frame (sorted,
  fixed dtypes, fixed float formatting — *not* raw bytes, which vary with server-side
  serialisation). Multiple independent 2026 projects converge on exactly this. [C]
- **`make data` / `make backtest` / `make figures` / `make check` / `make all`.** Makefile as
  dependency graph, with `check` asserting the write-up's headline numbers, is the
  best-documented pattern for this. The Turing Way has a Make case study; suchow.io's
  templates turn each claimed number into one assertion with an explicit tolerance. [C]
- **Handle restatement explicitly.** (a) An `--as-of` / vintage concept in the fetch layer
  that trims the tail by N days before anything is scored. (b) `make verify-manifest`
  re-fetches and **reports** row-count and hash deltas rather than failing — restatement is
  data, not a bug — writing a drift report to `data/manifest_drift.md` so the repo visibly
  tracks it.
- **Skip: DVC** (it versions *stored* data you control; also just changed hands —
  lakeFS/Treeverse acquired the OSS project from Iterative.ai, repo now `treeverse/dvc`),
  **git-lfs** (not the problem), **datalad** (needs git-annex, wrong size of project).
- **Zenodo: archive the code, not the data.** If the licence forbids committing the data to
  GitHub it almost certainly forbids depositing it on Zenodo, which is redistribution with a
  DOI attached. Archive (i) code, (ii) the hash manifest, (iii) our own derived metrics. A DOI
  cannot be reserved before cutting a release, and published records cannot be deleted. [S]
  `.zenodo.json` may be preferred over `CITATION.cff` by the GitHub integration —
  single-sourced, unverified.
- **Action for Dom:** the pass could not find IMF's PortWatch terms in primary form and
  recommends emailing **IMF-PortWatch@IMF.ORG** before planning any archive. A second address
  alongside the `copyright@imf.org` note in §1.

### 9.2 Verifiable results — the highest-leverage section

In order of value per hour:

1. **`results/` as committed, script-generated artifacts.** Two schools exist: never commit
   and have CI regenerate, or commit a canonical table and fail on drift. **Here: commit the
   headline** (`results/headline_metrics.json`, `results/backtest_scores.csv`, each with a
   `provenance` block — manifest hash, git SHA, package versions, UTC timestamp) **and
   gitignore the bulky per-fold intermediates**, precisely *because* the data is not
   committable: a stranger who cannot fetch the data still needs to see the numbers. Note the
   current `.gitignore` ignores `*.parquet` and all of `data/*`, so `results/` must be
   CSV/JSON and must not be swept up.
2. **`tests/test_published_results.py` asserting every README number** with
   `pytest.approx(..., abs=tol)`, tolerances read from a pin file rather than hardcoded, each
   tolerance's justification documented (~3 significant figures default; looser for p-values).
   **Almost nobody does this and a technical reader notices immediately.**
3. **`pytest-regressions`** (ESSS, pushed Dec 2026) for structured outputs — dataframes and
   arrays against committed baselines, with `--regen-all` as an explicit reviewed step.
4. **Figures: regression-test a sidecar JSON of the plotted numbers, not pixels.**
   `pytest-mpl` exists and is maintained, but image-hash comparison across matplotlib/freetype
   versions is a known maintenance tax. Have every figure script also emit the raw plotted
   values.
5. **Notebooks:** `nbmake` (does it run?) first, `nbval --nbval-lax` only where output
   stability matters. Caveat: nbmake last pushed Mar 2025 — pin it.
6. **`paperswithcode/releasing-research-code`** is still the canonical checklist (2,980 stars;
   became the NeurIPS code-release guidelines; repo static since May 2023 — cite as a
   checklist, not a living project). Its load-bearing rule: *a table of results in the README
   accompanied by the precise command that produces them.*

**Badges.** Badge inflation is actively counterproductive (a CMU study catalogued 88 distinct
badge types). **Keep four:** CI status (pointing at the offline suite), DOI, licence, Python
versions — plus optionally a *separate* "upstream API" badge for the scheduled network
workflow, which genuinely tells a visitor whether the live demo will work today. **Drop:**
coverage %, code style, "made with Python", downloads, chat links. A coverage badge on a
research repo invites the reader to notice you are testing glue code, not science.

### 9.3 README craft, and presenting a null

Exemplars verified live and worth opening:

| Repo | What to steal |
|---|---|
| `Nixtla/statsforecast` | Tagline → badges → install → 12-line runnable quickstart → "Why" → **each performance claim links to the experiment folder that produced it**. Weakness to avoid: no figures, numbers are claims-with-links rather than artifacts |
| `karpathy/nanoGPT` | One sentence saying what it *is not*; a quick runnable win before the big reproduction table |
| `cure-lab/LTSF-Linear` | The best-known "simple beats fancy" forecasting repo — the title *is* the question. Cautionary tale: results are **images**, so the numbers aren't greppable, and an update admits results "are slightly different now". Do the opposite: markdown tables generated from CSV |
| `MaurizioFD/RecSys2019_DeepLearning_Evaluation` | The reference negative-result repo. Title → authors → papers with BibTeX → **code organisation (folder → role)** → exact console commands → "the script will:" bullets → installation. Neutral academic tone, and when they found a metric bug they added a dated update saying the conclusions were unaffected. That is how to handle an error in public |
| `alexhallam/tablespoon` | A README that says out loud "a naive forecast may be good enough" and tells you to beat the best simple method *by a statistically significant margin*. Exactly the register |

**Structure to copy:** one-line what-it-is → ≤4 badges → **the headline finding in the first
screen as a small markdown table** → one figure committed to `docs/img/` with its sidecar JSON
→ conda one-liner install → 60-second quickstart → "reproduce the paper numbers" (one command
plus expected runtime) → **Limitations / what this does not show** → data provenance and why
no data is committed → link out to `docs/`. **Target under ~250 lines.**

**Framing the null — name the genre.**

- The ICML 2024 position paper **"Embracing Negative Results in Machine Learning"**
  (arXiv:2406.03980) defines a negative result as a case where the usual null hypothesis
  cannot be rejected. Cite it.
- **ICBINB** ("I Can't Believe It's Not Better") runs at NeurIPS/ICLR explicitly for negative
  results; the NeurIPS 2026 edition ran 10 Dec 2026, and ICLR 2026's offers an award for *most
  surprising negative result*. Saying "this is an ICBINB-style result" tells a knowledgeable
  reader you know the genre.
- **The strongest framing specific to forecasting:** a peer-reviewed review
  (10.1007/s10489-025-06268-w) argues most ML time-series studies *neglect the naive
  benchmark* and calls that a significant flaw in the field. So the selling point is not "my
  model lost" — it is **"this repo measures, correctly and reproducibly, how much
  exogenous-only signal exists above persistence, and the answer is X."** A positive
  contribution with a negative number.
- Wording pattern: headline table shows baseline / model / skill score with CIs, then *"Across
  N chokepoints and K rolling origins, exogenous-only features do not improve on the trailing
  4-week mean at horizon h (RelMAE 1.02, 95% CI [0.97, 1.08]). The repo exists to make that
  number checkable; here is the command that regenerates it."* Then **"Why this might be"**
  with 3-5 falsifiable hypotheses and **"What would change this conclusion"**. That last
  section is what separates a credible null from a quitter's null.
- The pass **could not find a GitHub README stating "does not beat seasonal naive" in so many
  words**. Treat that as an opening: being the clean reference implementation of an honest
  null in this space is the differentiator.

### 9.4 Layout, configs, docs

**src-layout, not flat** — the package is the deliverable and src-layout forces tests to
exercise the installed package (`uv` 0.12.0 flipped its own default from flat to src). The
repo already does this.

Do **not** adopt cookiecutter-data-science wholesale: v2 puts the package at top level with no
`src/`, and its tree assumes committed data. Cherry-pick the `data/{raw,interim,processed}`
split and the `NN-initials-description` notebook naming.

Proposed additions to the existing tree: `conf/` (plain YAML + pydantic, **not Hydra** — Hydra
earns its keep for multirun sweeps, and the "Hydra is frozen since 2022" claim is **false**:
it moved to `hydra-ecosystem/hydra`, pushed 31 Dec 2026, so the reason to skip it is "more
machinery than this needs", not "dead"); `scripts/01_fetch.py 02_backtest.py 03_figures.py
04_check.py`; `tests/{unit,network,fixtures}`; `results/`; `docs/img/`; `app/`;
`.github/workflows/`.

- **`CITATION.cff`: yes, 15 minutes, real payoff** — GitHub renders a "Cite this repository"
  sidebar with APA and BibTeX. Spec maintained, pushed Dec 2026.
- **`CONTRIBUTING.md`: yes, short** — the paperswithcode checklist asks for it; for a solo
  repo it mostly says "run `make check` before opening a PR, here is how to regenerate
  baselines".
- **Model cards: skip.** Built for deployed predictive systems with fairness surfaces; a
  SARIMAX fit has none, and shipping one reads as box-ticking.
- **`docs/DATA.md`: yes, datasheet-lite** — provenance, endpoint, licence, why nothing is
  committed, revision behaviour, coverage gaps, units, manifest schema. It answers the first
  question any reviewer will ask about this repo. Plus `docs/METHODS.md` and
  `docs/LIMITATIONS.md`.

### 9.5 Experiment tracking: none

**Plain parquet result logs. No tracker.** Decisive fact: **MLflow's file-system backend is in
maintenance mode and labelled "TO BE DEPRECATED SOON"** in the current docs — the exact option
one would reach for here is the one not to build on, and the recommendation is now a SQLite
backend, i.e. a binary DB that doesn't diff and doesn't belong in git. [C] `Aim` 6.3k★ (pushed
Nov 2026) is the best local-first tracker *if* a run-comparison UI is ever wanted — an
addition, not a foundation. `sacred` is coasting (last push Oct 2025). W&B offline is a cloud
product in offline mode, the wrong shape for a repo whose selling point is reproduction
without an account.

**The design, which fits a rolling-origin loop perfectly because the loop naturally emits
rows:** one row per `(run_id, model, chokepoint, fold, cutoff, horizon)` with `train_start,
train_end, test_start, test_end, gap, window_type, horizon, step, seed, metric_name,
metric_value, fit_seconds, config_hash, manifest_hash, git_sha, pkg_versions`. Write
`results/runs/<run_id>.parquet` (gitignored), then `aggregate.py` → committed
`results/backtest_scores.csv` + `results/headline_metrics.json`. Diffable, greppable,
testable, loadable by Streamlit with zero extra services.

### 9.6 CI for a repo whose tests hit external APIs

- Markers already exist in `pyproject.toml`; add `addopts = "-m 'not network and not slow'"`
  so the default local run is offline.
- **Cassettes: `pytest-recording`** (VCR.py-backed, `@pytest.mark.vcr`, `--record-mode`, **can
  block network access during tests**, cassettes namespaced per module). 618★, pushed Dec 2026
  — the healthiest option. Prefer it over raw `vcrpy` and over `betamax` (requests-only).
- **Mocks: `respx`** — the project fetches with `httpx`, so respx, not `responses`. Don't
  install both.
- **A committed synthetic fixture panel** in `tests/fixtures/` — ~50 rows of fake chokepoint
  traffic with the real schema. This is what lets the whole modelling path be unit-tested with
  zero network and zero licensed data, and it is the piece most repos forget.

**Workflows:**

1. `ci.yml` on push/PR: `lint` (ruff), `test` (`pytest -m "not network"`, matrix over two
   Python versions), `cassettes` (`pytest -m network --record-mode=none --block-network`, so a
   missing cassette fails), `check` (`make check`). **This workflow owns the CI badge.**
2. `network.yml` on weekly `schedule` + `workflow_dispatch`: live endpoints, plus `make
   verify-manifest`, opening or updating an issue on failure. **GitHub Actions badges are
   per-workflow, so this cannot break the main badge.**

Runner facts [C]: standard GitHub-hosted runners are **free on public repositories**,
reaffirmed in the 2026 pricing update; larger runners are not. Prices cut up to 39% from 1 Jan
2026; the planned self-hosted charge is postponed with no new date. Practical:
`timeout-minutes` on every job, `concurrency` with `cancel-in-progress`, cache the env with
`setup-micromamba`, and **pin library versions in CI** because sklearn/scipy numerics shift
between versions and will trip the tolerance tests. A claimed Oct 2026 switch to dollar-based
allowances could not be confirmed in GitHub's changelog and is irrelevant while the repo is
public. [U]

### 9.7 Streamlit hosting, late 2026

**Streamlit Community Cloud, with the README honest about cold start, plus a static
fallback.** Official docs [C]: memory 690 MB min / 2.7 GB max; **apps sleep after 12 hours of
no traffic** (visiting wakes them); Debian 11; all apps hosted in the US; GitHub-triggered
updates rate-limited to 5/min; `showErrorDetails = false` is **force-overridden**, so an
unhandled exception shows an opaque error; published IPs change without notice. Community
reports conflict on 12h vs 24h sleep — trust the docs. A run of Nov 2026 forum threads reports
apps hanging on Streamlit's own static JS returning HTTP 500. No evidence of deprecation, but
the Snowflake relationship is worth watching. [S]

**The obvious fallback is gone:** per HF's own hub docs, **Gradio and Docker Spaces now
require a paid plan to create** (PRO for personal accounts); free accounts can host up to 2
Gradio Spaces on ZeroGPU. CPU Basic hardware is still listed free, but *creating* a compute
Space is not. Reports date the change to mid-2026 with no advance announcement; pre-June-2026
Spaces still work. Streamlit's status there is ambiguous — the hub overview names only
Gradio/Docker/static, yet the Streamlit SDK page still documents `sdk: streamlit`. **Verify by
trying to create one before planning on it.** [S/U]

Patterns for a README-linked demo:

- `@st.cache_data(ttl=...)` on every fetch, TTL 6-24h given the multi-day publication lag;
  `@st.cache_resource` for fitted models.
- **Ship a small pre-computed snapshot of our own derived aggregates and forecasts** so the
  app renders instantly on cold start and only hits PortWatch when the user clicks "refresh
  with live data". The single biggest UX difference for a stranger clicking from a README.
- Wrap every network call in a try/except that degrades to the snapshot with a visible banner.
- **A static screenshot or GIF above the demo link, non-negotiable** — the repo must still
  communicate when the app is asleep.

### 9.8 Build order

**Tier 1, or the repo is just code:** Makefile; pooch-based fetch + `data/MANIFEST.json` +
`data/README.md`; committed `results/headline_metrics.json` and `backtest_scores.csv` with
provenance; `tests/test_published_results.py`; `tests/fixtures/` synthetic panel + `ci.yml`;
README rewritten to §9.3 with the headline table in the first screen.

**Tier 2, credibility multipliers:** `network.yml` + cassettes; `docs/DATA.md`, `METHODS.md`,
`LIMITATIONS.md`; `CITATION.cff` + a Zenodo DOI; `pytest-regressions` baselines and figure
sidecar JSONs.

**Tier 3:** Streamlit app with snapshot fallback; mkdocs; `nbmake` over 2-3 narrative
notebooks; Aim if a run-comparison UI is genuinely wanted.

**Parallelisation:** Tier-1 items 1-3 are *one coupled unit* (fetch layer + manifest + results
schema) and belong to a single agent. Items 4, 5, 6 and the Tier-2 docs are genuinely
independent file-ownership slices once the results schema is frozen.

## 10. Mechanism for the idea scout

**A long-lived in-session agent is the wrong mechanism.** Use stateless, scheduled runs that
each write one file, plus a merge step.

| Option | Survives parent exit | Quota | Output lands |
|---|---|---|---|
| Background subagent (Agent tool) | not documented; assume no | same subscription limits | final report to the parent, not a file |
| `/loop` (interval or self-paced) | no, session-scoped; fires only while Claude Code runs and is idle | normal session quota | a turn in the same session, so **context grows** |
| `CronCreate` (session-scoped) | no | — | a run session |
| Cloud scheduled task / routine | **yes**, runs on Anthropic infrastructure | draws down subscription usage; 100 scheduled runs/hour per account | writes files only by committing, usually to a `claude/`-prefixed branch |
| Background `claude -p` | `claude --bg` survives closing the terminal, not a reboot | subscription by default | stdout or a file you choose; nothing enters a parent context |

**The recommendation: a scheduled, stateless `claude -p` run per tick**, so nothing
accumulates:

```
claude -p "<scout prompt>" --output-format json \
  --allowedTools "Read,Grep,Glob,WebSearch,WebFetch" \
  --permission-mode dontAsk --permission-prompts none \
  --max-budget-usd 2
```

- Schedule with launchd on macOS. A **cloud routine** is the alternative but has a 1-hour
  minimum and clones the default branch, so it **cannot see uncommitted local files** — a real
  limitation here, since `vibe/chokepoint` is not the default branch.
- Do **not** pass `--bare`: it ignores the subscription login and demands `ANTHROPIC_API_KEY`.
- **One run writes one file.** `docs/ideas/inbox/<timestamp>.md`. A separate merge step
  consolidates into `docs/IDEAS.md`. No concurrent writers ever exist, so no locking is
  needed. macOS has no `flock` by default; if appending to one file were ever necessary,
  `mkdir .lock` is the atomic primitive, or write-to-temp-then-`mv`.
- **Dedupe requires feeding the scout the existing ideas file** and having it skip matching
  slugs. Stateless runs produce duplicates otherwise.
- **"At all times" wastes quota on ticks with nothing new.** A 2-4 hour cadence, or a trigger
  on new commits, is enough for ideas.
- Concurrency: the default cap is **64 concurrent subagents** above 4 GB RAM, 32 below,
  overridable with `CLAUDE_CODE_MAX_CONCURRENT_SUBAGENTS`. Exceeding it fails the spawn with
  "Concurrent subagent limit reached" and there is no queue. Foreground subagents block the
  parent; background ones do not. **Every subagent's requests count against the same usage
  limits** — many in parallel drain quota quickly.
- Scheduled tasks: session tasks expire after 30 days, 50 per session; `CronList` /
  `CronDelete <8-char-id>`; `CLAUDE_CODE_DISABLE_CRON=1` kills the scheduler. A prompt
  beginning `/skill-name` does invoke a skill.
- **Hooks are the right trigger for event-driven scouting, not a substitute for a running
  agent.** `SessionStart` can inject `additionalContext` — e.g. a short summary of pending
  ideas — but it adds tokens to every turn, so keep it small. A `Stop` hook with `async: true`
  can kick off `claude -p` after each turn, but it fires every turn (debounce) and the spawned
  run loads the same hooks, so guard against recursion with an environment variable.
- A launchd job does **not** run while the Mac is asleep.

**Unverified** [U]: whether top-level background subagents survive parent exit; the
`run_in_background` parameter name; whether a launchd `claude -p` draws on the same
subscription pool (implied yes, since subscription login is the default).

## 11. Additional covariate sources

This pass hit the endpoints itself. Below, **[C]** means a real HTTP status and field names
were observed; **[S]** means secondary, unverified by a live request.

### 11.1 The five additions that most plausibly add skill

**1. The full ACP "Advisory to Shipping" archive, parsed into a capacity series. [C]** The
advisories page enumerates **1,006 PDFs covering 2002-2026** — every year present (2019:42,
2020:42, 2021:51, 2022:38, 2023:58, 2024:45, 2025:35, 2026:48) at
`pancanal.com/wp-content/uploads/YYYY/MM/a-NN-YYYY.pdf` and `.../ADV-NN-YYYY-<slug>.pdf`. They
announce **daily booking slot counts** (Panamax / Neopanamax), **maximum allowable draft**,
lane outages and maintenance windows, each with a **future effective date**. A literal hard
ceiling on Panama transits, published weeks ahead, with no AIS in it.
→ **This supersedes the planned 25-row hand-coded `acp_advisories.csv`** (§2). The hand-coded
CSV stays as the labelled validation set for the parser — the 2023-10-30 easing nuance is
exactly the case a parser would get wrong — but the feature itself should come from parsing
the archive.

**2. Copernicus CDS `seasonal-monthly-single-levels` (ECMWF SEAS5 + 8 other centres). [C]**
The only covariate family with genuine **1-6 month lead** on the Panama drought chain, *and*
reforecasts back to **1981**, so a point-in-time-correct training set is possible with no
look-ahead. Process endpoint
`https://cds.climate.copernicus.eu/api/retrieve/v1/processes/seasonal-monthly-single-levels`.
Confirmed input schema: `originating_centre ∈ {bom, dwd, jma, cmcc, eccc, ncep, ukmo, ecmwf,
meteo_france}`, `system` (51 for current ECMWF), `leadtime_month ∈ {1..6}`, `product_type ∈
{ensemble_mean, hindcast_climate_mean, monthly_mean, monthly_max/min/std}`, `area`,
`data_format`. Free CDS account + API token. Pull `total_precipitation` and `2m_temperature`
over the Panama watershed box plus Niño-3.4 SST. Non-European centres carry an *additional*
licence to accept [S].

**3. USDA FAS Export Sales (ESR / ESRQS) — weekly outstanding (unshipped) sales by
destination. [C]** Forward *commitments* to ship grain that have not yet sailed: a natural 2-8
week lead into US-Gulf → Panama transits, and nothing in §4 captures forward cargo bookings.
Key-free lookups confirmed: `https://apps.fas.usda.gov/esrqs/api/lookups/Commodities` (200,
46 KB JSON), `.../lookups/DataStartDate` → `"2011-12-01T00:00:00"`. The bulk data route was
*not* mapped — the weekly report renders through a legacy ASP.NET page with a client-side
`DownloadCSV()`, and `esrqs.fas.usda.gov/api/lookups/Countries` bounces to USDA
eAuthentication. **Plan on the keyed `api.fas.usda.gov` ESR endpoints** (`commodities`,
`countries`, `exports/commodityCode/{c}/allCountries/marketYear/{y}`; free api.data.gov key)
and treat key-free ESRQS as a bonus. Bonus: `/lookups/Commodities` carries
`marketingYearTypeId`, `myStartDate`, `myEndDate` per commodity — **use that for
harvest-season windows instead of hand-coding them.**

**4. SCA Navigation Circulars — toll, surcharge and rebate schedule. [C]** **The find that
changes the project's framing.** Price is the main policy lever on Suez volume and it is
announced months ahead: twelve circulars dated **23 Dec 2026** raise temporary surcharges
across 12 vessel classes **effective 15 Mar 2027** (oil/gas/chemical tankers +10 pp,
others +5 pp) [C for the dates and subjects, S for the numbers]. **322 items** in the index
(`ListContentViewer_TotalItemsCount="322"`).
→ Suez therefore has an announced-policy channel with real lead time, just like Panama.
"Panama is the only place exogenous data can work" (D-003) is now **testable rather than
assumed**, and that comparison is a better headline than Panama alone.

**5. CPC ENSO Diagnostic Discussion archive + LMA Joint War Committee Listed Areas. [C]** The
ENSO DD archive
(`https://www.cpc.ncep.noaa.gov/products/expert_assessment/ENSO_DD_archive.php`, items at
`.../analysis_monitoring/enso_disc_<mon><yyyy>/`, **2001-2026**, jan2019/jun2019/jan2020 all
verified 200) gives a **point-in-time** monthly alert status and headline probability — no
hindsight contamination, unlike observed ONI (§3). Regex out the `ENSO Alert System Status`
string and the Synopsis probability. JWC Listed Areas give dated official **step changes** in
war-risk geography (JWLA-033 added Bahrain/Djibouti/Kuwait/Oman/Qatar 3 Mar 2026; JWLA-034
amended Saudi Arabia 29 Jul 2026; JWLA-035 extended to the whole Black Sea 16 Sep 2026 [S]) —
the closest free thing to a war-risk premium. Encode as per-chokepoint listed/not-listed step
features plus days-since-last-change. LMA asserts copyright with no reuse grant: **derive the
boolean, do not redistribute the PDFs.**

**Live context:** CPC's 10 Dec 2026 discussion says a strong-to-very-strong El Niño is likely
through Jan-Mar 2027 (>81% chance), Niño-3.4 at +2.3 °C, and ACP has already issued
*ADV-29-2026 Additional Measures to Address Reduced Precipitation in the Canal Watershed*.
**The Panama drought chain is live inside the forecast window.**

### 11.2 SCA circulars: how to actually get them [C]

The index at `.../NavigationCirculars/Pages/default.aspx` embeds a SharePoint
`<dsQueryResponse>` block; each `<Row>` carries `ID`, `Title` ("Periodical No. (54/2026) on
23/12/2026"), `Brief` (the subject line), `PublishingDate`, `ServerUrl`, `FileLeafRef`.
Individual pages (`.../Pages/PC_<n>_<year>.aspx`) carry the item ID, date, vessel category,
dues-schedule rate number, decision text, signing officer, **and an explicit amendment graph**
("amended / renewed / cancelled by more recent article") — so the full toll schedule can be
reconstructed as a dated state machine.

Gotchas, all confirmed: the index renders **6 rows per page** and paging is ASP.NET
`__doPostBack`, not a query string (`?page=2`, `?p=2`, `?pageIndex=2`, `?PagedPrev=TRUE`,
`?CurrentPage=2` all return the same 6 rows). Use a `requests`/`httpx` session carrying
`__VIEWSTATE` / `__EVENTVALIDATION` and post the date-range filter year by year — a normal
form submission on a public page. The SharePoint REST API is closed (`/_api/web/lists` → 403).
**The URL slug is not a clean function of the circular number** (`PC_49_2026`…`PC_54_2026`
exist; `PC_1_2019`, `PC_1_2021`, `PC_1_2023`, `PC_1_2025`, `PC_1_2026`, `PC_2_*`, `PC_3_*` all
404) — harvest `ServerUrl` from the index rows, never brute-force. No robots.txt (404s), no
published terms: scrape politely, cache locally, do not rehost the HTML.

**Corrected in S04 (D-035).** The item pages do **not** carry the decision text in their HTML:
they are AngularJS shells with `{{a.ArticleText}}` placeholders. The text and the amendment
graph come from a public JSON GET that `Style Library/Scripts/NavigationCircularsScript.js`
calls: `/SCAAPI/api/values/GetUpdatedCircularsAndArticles?circularSPID=<index row ID>&lang=English&publishingDate=<MM/dd/yyyy>`
(`lang=en` returns empty lists). `DependencyType` 1 = amended, 2 = renewed, 3 = cancelled or
suspended. **The graph is incomplete on the site itself** — the 2024-06-05 renewal of circular
2/2016 carries no links — so the text is parsed and the graph only fills `revises`. Paging
the index works by posting `__EVENTTARGET=<...>$_aspNetContentPager` with the page number as
`__EVENTARGUMENT`, no date filter needed: 54 pages, 322 unique IDs, matching
`ListContentViewer_TotalItemsCount`. The index `PublishingDate` can differ by a day from the
date in the `Title`.

**SCA monthly transit statistics are *not* machine-readable today.** The statistics page
returns 200 / 132 KB but is an AngularJS + Google charts shell with zero `<table>` tags and no
data arrays; the loading endpoint could not be identified without a real browser. **Worth
revisiting with a browser — SCA's own transit counts would be a better ground truth for Suez
than AIS-derived PortWatch.**

### 11.3 Other confirmed sources worth adding

| Source | Endpoint | Cadence / depth | Licence | Lead |
|---|---|---|---|---|
| **GDELT 2.0 raw** | `data.gdeltproject.org/gdeltv2/lastupdate.txt` (200); `masterfilelist.txt` (200, **130.9 MB**) | 15 min, 2015→ | *"unlimited and unrestricted"*, **redistribution/mirroring permitted**, citation required [S] | nowcast |
| **UCDP Candidate GED** | `ucdp.uu.se/downloads/candidateged/GEDEvent_v26_0_11.csv` (200, 1.73 MB, 2,638 events, **49 fields**) | monthly, ~1-mo lag | **CC BY 4.0** | nowcast |
| **CPB World Trade Monitor** (the §12 404 is fixed) | xlsx `cpb.nl/system/files/cpbmedia/cpb-world-trade-monitor-october-2026.xlsx`; long CSV `.../cpb-data-world-trade-monitor_18.csv` (200, 119,829 B) | monthly, ~2-mo lag | free with attribution [S] | none |
| **Japan Customs first-10 / first-20 days** | index `customs.go.jp/toukei/shinbun/happyou_e.htm`; items `./trade-st_e/2026/2026112e.xml` | **twice a month**, table back to Jan 2021 | MoF Japan copyright | **first-10d lands ~24th-30th of the same month** |
| **EIA STEO** | `api.eia.gov/v2/steo` (live, wants only `api_key` — Dom has one) | monthly | US Gov PD | **published forecast, ~24 months** |
| **China holidays** (State Council notices, parsed) | `raw.githubusercontent.com/NateScarlet/holiday-cn/master/<YYYY>.json`, 2007→**2027** | annual, published ~Nov | MIT (repo), PRC gov (source) | **~12 months** |
| **Hijri ↔ Gregorian** | `api.aladhan.com/v1/gToH/DD-MM-YYYY` (200, keyless) | on demand | free | years |
| **IBTrACS v04r01 / HURDAT2** | `ncei.noaa.gov/.../ibtracs.last3years.list.v04r01.csv` (12.1 MB); `nhc.noaa.gov/data/hurdat/hurdat2-1851-2024-040425.txt` (7.03 MB) | seasonal | NOAA PD | climatology only |

The China holiday files are the best of the calendar sources: each cites the State Council
notice it was built from, and `isOffDay:false` entries mark the **make-up working weekends**
that drive pre-holiday front-loading. **2027 is already published.** Nager.Date works but
gives a single-day CNY with no Golden Week span — too coarse.

### 11.4 Contamination and exclusion list

**AIS-derived — never a predictor:** Kiel Trade Indicator (*"vessel data … provided by
FleetMon"* [S] — a ship-tracking nowcast, i.e. the target in disguise; ifw-kiel.de moved
domains, live pointer is `www.ifw-kiel.de/tradeindicator`); Leth Agencies' Suez tables
(Lloyd's AIS observed); CEIC port-call series including Gibraltar (MarineTraffic); PortWatch
itself.

**Target-family — not AIS, but still a ship or port traffic count. Use as an alternative
target or a validation series, never as a feature.** This distinction is missing from the
current plan and is needed: SCA navigation statistics; ACP Monthly Canal Operations Summary
and FYTD transits; Turkish Straits quarterly XLS (`denizcilikistatistikleri.uab.gov.tr`, 40
files on the page, portal claims 1,788 files 2004-2026, VTS/pilotage sourced, all rights
reserved); Gibraltar GPA.4 (`gibraltar.gov.gi/uploads/statistics/<YEAR>/port/GPA.4.pdf`,
**2019-2026 all 200**); MPA Singapore vessel arrivals (`data.gov.sg` CKAN `datastore_search`,
resource `d_8f264219109e61fffa87ac64dd5a9a65`, **1995-01→**, 3,064 records, fields `month,
vessel_type, number_of_vessels, gross_tonnage` — port *clearance declarations*, not AIS);
World Bank `IS.SHP.GOOD.TU`; RWI/ISL container index.
→ Useful consequence: **Turkish Straits and ACP figures are independent validation of
PortWatch's counts at Bosporus and Panama** — the chokepoint-level validation §1 flagged as
missing [U]. Cheap, and genuinely novel.

**Noise, leave out:** ACLED (disqualified twice — the Research tier is **12 months delayed**,
and the Content Usage terms bar AI/ML/LLM training that creates a functional substitute
"regardless of whether such use is commercial, academic, or experimental"; also
`api.acleddata.com` no longer resolves, so every tutorial referencing it is dead); NOAA
seasonal hurricane outlooks (~7 usable observations); CPC US seasonal outlooks (CONUS-only,
wrong geography); CPC/NMME CPT text files (**rolling-overwritten, no archive → cannot
train**); Ship & Bunker scraping (EIA spot prices already cover it with a clean licence);
Drewry WCI and Container xChange (paywalled); World Bank annual container traffic.

**IRI is broken, today:** `iri.columbia.edu` serves an **expired TLS certificate** (curl error
60 on every path; WebFetch fails the same way), and the IRI Data Library now **requires
login** (`iridl.ldeo.columbia.edu/SOURCES/.Models/.NMME/...` redirects to `/auth/login`). **Do
not build on the IRI ENSO plume.** Use CDS seasonal + the CPC ENSO DD archive instead.

### 11.5 Open items

**ACP publishes fiscal-year-to-date transits** (FY starts 1 October), not monthly totals; the
clean route to a monthly series is differencing consecutive cumulative FYTD values, which is
what Lloyd's List does [S]. `pancanal.com/en/statistics/` is nearly empty and
`/en/monthly-canal-operations-summary/` and `/en/transit-statistics/` 404 — everything real is
under `/en/maritime-services/advisory-to-shipping/`. The rest is in §12.

## 12. Not verified

From the first pass: CDS and Copernicus Marine downloads (no account used), current CDS
request limits, Freightos and bunker terms, PMI licensing, the CPB download URL (404 on the
page tried — a working URL is now in §11.3), and ACP reuse terms.

From the addendum passes:

- **NGA ASAM** (Anti-Shipping Activity Messages). `msi.nga.mil` **returned HTTP 503 on every
  path, including the root.** If it comes back it is probably the best free structured Red Sea
  / Hormuz incident feed in existence — geocoded, incident-level, officially curated, keyless
  — and it would displace GDELT for that role. The endpoint shape
  (`/api/publications/asam?output=json&minOccurDate=…&maxOccurDate=…`) is **from memory, [S],
  unverified. Re-probe before trusting it.**
- **MARAD MSCI advisories and UKMTO incident reports.** Both return HTTP 403 to plain curl
  *and* to WebFetch. The workarounds — a browser User-Agent on curl, a Wayback snapshot fetch,
  and launching `connect-chrome` — were denied by auto mode. So it is unknown whether MARAD
  has a feed, and Wayback reports **zero** snapshots of the UKMTO incidents path, so it may be
  login-walled. One approved browser session would settle these plus the SCA statistics
  endpoint.
- **Korea Customs first-20-days exports.** No official free API found. Figures reach the
  public via press releases and CEIC (paid); `data.go.kr` has trade APIs (15102108, 15100475)
  whose descriptions do not confirm the series. Would need a Korean-language pass. [S]
- **The SCA statistics endpoint.** The page is an AngularJS shell (§11.2); the endpoint its
  charts load from could not be identified without a real browser.
