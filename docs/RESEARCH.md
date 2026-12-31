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

**Known defects:** blackout days 2022-05-12, 2023-02-14, 2024-01-09. Receiver expansion in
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

## 8. Not verified
CDS and Copernicus Marine downloads (no account used), current CDS request limits, Freightos
and bunker terms, PMI licensing, the CPB download URL (404 on the page tried), and ACP reuse
terms.
