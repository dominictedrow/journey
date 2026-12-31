# chokepoint

**Can economics and weather alone tell you what the ships are doing?**

Maritime chokepoint traffic is measured from AIS transponders. This project asks whether you
can forecast it 2-4 weeks ahead *without* that telemetry — using only exogenous economic and
environmental data — and scores the answer against the AIS-derived truth.

## The question, stated honestly

The naive bar is high. Scored on weekly transit counts, the strongest naive baseline for
each series achieves:

| Chokepoint | Benchmark | WAPE, 2wk / 4wk ahead |
|---|---|---|
| Malacca | trailing 4-week mean | 3.9% / 4.5% |
| Bab el-Mandeb | trailing 4-week mean | 4.2% / 4.6% |
| Suez | trailing 4-week mean | 4.5% / 5.0% |
| **Panama** | **trailing 52-week mean** | **4.8% / 4.9%** |
| Cape of Good Hope | trailing 4-week mean | 6.7% / 7.4% |
| Hormuz | trailing 4-week mean | 7.3% / 7.9% |

136 forecast origins at 2 weeks, 134 at 4 weeks. Every figure here is reproduced from this
repository's own loader and asserted by
[`tests/test_research_baselines.py`](tests/test_research_baselines.py), to a mean absolute
error of 0.054 percentage points against the published table it came from. The protocol and
the tolerance behind each assertion are pinned in
[`tests/baseline_pins.json`](tests/baseline_pins.json).

**Panama's benchmark is a 52-week mean, not a 4-week mean**, and the difference is the whole
reason to state a benchmark per series rather than one for all of them. Panama weekly counts
have almost no autocorrelation at four weeks, so with nothing to extrapolate the better
estimator of the level is the one averaged over more weeks — and a model that cleared
Panama's 4-week mean by this project's pre-registered margin would still lose to the
52-week average.

Persistence is hard to beat. The honest likely result of this project is **"exogenous data
add little skill over persistence,"** and that is worth establishing properly rather than
assuming — see [PREREGISTRATION.md](PREREGISTRATION.md), committed before any model was
fitted.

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

Early, and the numbers above are the only ones in it so far. The PortWatch loader, the
content-addressed snapshot layer and the weekly calendar are in place and tested; no model
has been fitted yet. See [START_HERE.md](START_HERE.md) for the current checkpoint and
[docs/RESEARCH.md](docs/RESEARCH.md) for verified endpoints, field names, event windows and
the full baseline table.

```bash
python -m chokepoint.portwatch --snapshot   # fetch, snapshot, record the manifest
pytest -m "not slow and not network"        # 93 tests, under 2 seconds
```

Every snapshot is recorded in [`data/MANIFEST.json`](data/MANIFEST.json) with the SHA-256 of
the *canonicalised* frame — sorted rows, pinned dtypes, pinned float format — because ArcGIS
re-serialises its JSON between calls and a hash of the raw bytes would change when nothing
had. PortWatch restates its history in batches and publishes no vintage archive, so a number
in this repository cites the manifest hash of the data it was scored against.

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
