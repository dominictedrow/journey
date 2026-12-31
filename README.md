# chokepoint

**Can economics and weather alone tell you what the ships are doing?**

Maritime chokepoint traffic is measured from AIS transponders. This project asks whether you
can forecast it 2-4 weeks ahead *without* that telemetry — using only exogenous economic and
environmental data — and scores the answer against the AIS-derived truth.

## The question, stated honestly

The naive bar is high. A trailing 4-week mean of IMF PortWatch's own series achieves:

| Chokepoint | WAPE, 2wk / 4wk ahead |
|---|---|
| Malacca | 3.9% / 4.5% |
| Bab el-Mandeb | 4.2% / 4.6% |
| Suez | 4.5% / 5.0% |
| Panama | 4.9% / 5.6% |
| Cape of Good Hope | 6.7% / 7.4% |

Persistence is hard to beat, and Panama and Cape weekly counts have almost no autocorrelation
at four weeks — so there may be little to predict beyond the level. The honest likely result
of this project is **"exogenous data add little skill over persistence,"** and that is worth
establishing properly rather than assuming.

## Where skill might actually exist

Wherever an authority **announces** something before it happens.

The Panama Canal Authority publishes draft restrictions and booking-slot counts weeks ahead,
across 1,006 advisories going back to 2002; Gatun Lake levels are public daily back to 1965;
and the record holds two separate drought episodes (2023-24 and 2026). The Suez Canal
Authority publishes toll surcharges and rebates months ahead — circulars dated 23 December
2026 raise surcharges effective 15 March 2027 — and price is the main policy lever on Suez
volume.

Both are genuine causal chains with real lead time and no telemetry in them, so Panama and
Suez are built first and the rest are the generalisation test. The sharper question the two
of them pose together is whether **announced policy** carries lead time while weather does
not.

## What makes it different

Nobody appears to have done exogenous-only, 2-4 week, chokepoint-level forecasting scored
against AIS. The closest public work is traffic-based and short-horizon — and it beat a
28-day mean by 0.4 percentage points of WAPE.

## Status

Early. See [START_HERE.md](START_HERE.md) for the current checkpoint and
[docs/RESEARCH.md](docs/RESEARCH.md) for verified endpoints, field names, event windows and
the full baseline table.

## Method rules

- No shipping telemetry as a predictor — it is the target and the baseline only.
- Covariates keyed by publication date, not reference period.
- Rolling origin with refitting, never a random split.
- Scored per regime: Red Sea (Dec 2023 on), Panama (2023-24, 2026), Hormuz (Mar 2026 on).
- Hormuz after March 2026 is reported separately — GPS jamming corrupts the ground truth
  there.

## Data and attribution

Ground truth: **Sources: Kpler; UN Global Platform; IMF PortWatch (portwatch.imf.org).**

Covariates: Panama Canal Authority (Gatun Lake levels, advisories to shipping), Suez Canal
Authority (navigation circulars), Open-Meteo (CC BY 4.0), Copernicus Climate Data Store
(ECMWF SEAS5 seasonal forecasts), NOAA CPC (ENSO observations and diagnostic discussions),
US EIA (energy prices and the Short-Term Energy Outlook), Federal Reserve Bank of New York
(GSCPI), Caldara & Iacoviello (Geopolitical Risk Index), policyuncertainty.com (Trade Policy
Uncertainty), OECD (composite leading indicators), GDELT, UCDP (CC BY 4.0), USDA FAS (export
sales).

No ship-traffic count is used as a predictor, from any source. Canal authority transit
tables, port vessel-arrival statistics and AIS-derived trade nowcasts are the quantity being
forecast, so they are held back as validation series.

No third-party data is committed to this repository; everything is fetched at run time.

## Licence

Code in this repository is released under the MIT licence. Each data source is governed by
its own terms.
