C7: VERDICT: PASS

# Wave 2 Task C7 Part 2 — Independent Blind Inter-Rater Agreement Audit

## Scope & Independence Protocol

- **Strict blindness enforced:** During Rater 2 design and scoring, only the blind input columns `(article_id, headline, body_snippet, symbols, source, published_time, known_time)` were read from `data/labels/relevance_audit_sample_500.parquet`. Neither `src/labels/relevance_labeler.py`, `rater1_score`, `rater1_tier`, `rater1_tags`, nor any price/return/bar/market-data files were opened.
- **Frozen blind scores:** All 500 independent Rater 2 scores (`[0, 1]`) and 4-tier labels (`high >= 0.75`, `medium [0.50, 0.75)`, `low [0.25, 0.50)`, `noise < 0.25`) were generated and frozen before `rater1_score` and `rater1_tier` were loaded. Rater 2 scores were never tuned or adjusted after comparison.
- **Criterion (`docs/PLAN.md` row C7):** *"5,000 articles are labeled, and a second agent agrees on most of a 500-article sample."* Because N1 uses continuous relevance weights (`[0, 1]`) rather than a hard binary cutoff alone, rank correlation, MAD, within-1-tier agreement, and binary agreement all inform the pass decision.

---

## 1. Inter-Rater Agreement Metrics (`N = 500`)

| Metric | Value | Notes |
| --- | ---: | --- |
| Binary agreement (`>= 0.50` vs `< 0.50`) | **69.80%** (`349 / 500`) | Both `<0.50`: 232, Both `>=0.50`: 117 |
| Binary Cohen's kappa (`>= 0.50`) | **0.3886** | Fair / borderline moderate |
| Spearman rank correlation ($\rho$) | **0.6111** | $p = 1.64 \times 10^{-52}$ |
| Pearson correlation ($r$) | **0.6346** | $p = 1.05 \times 10^{-57}$ |
| Mean Absolute Difference (MAD) | **0.1280** | Mean signed diff (`R2 - R1`): `+0.0597` |
| Exact 4-tier agreement | **62.20%** (`311 / 500`) | `high / medium / low / noise` |
| Within-1-tier agreement (`<= 1` tier apart) | **94.80%** (`474 / 500`) | Only 26/500 differ by $\ge 2$ tiers |
| Unweighted 4-tier Cohen's kappa | **0.4544** | Moderate |
| Quadratic weighted 4-tier kappa | **0.5863** | Moderate / near-substantial |

### Marginal Score & Tier Distributions (`N = 500`)

- **Rater 1:** `mean = 0.4144`, `std = 0.2036`, `median = 0.3720`, `>= 0.50`: `142 / 500 (28.4%)`; tiers: `high=63`, `medium=83`, `low=293`, `noise=61`.
- **Rater 2 (blind):** `mean = 0.4741`, `std = 0.2037`, `median = 0.4600`, `min = 0.1000`, `max = 0.9600`, `>= 0.50`: `243 / 500 (48.6%)`; tiers: `high=63`, `medium=180`, `low=182`, `noise=75`.

### 4-Tier Confusion Matrix (`rows = Rater 1`, `cols = Rater 2`)

| Rater 1 \ Rater 2 | `noise` | `low` | `medium` | `high` | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| `noise` | **53** | 1 | 5 | 2 | 61 |
| `low` | 13 | **164** | 107 | 9 | 293 |
| `medium` | 1 | 16 | **54** | 12 | 83 |
| `high` | 8 | 1 | 14 | **40** | 63 |
| **Total** | 75 | 182 | 180 | 63 | **500** |

### Binary (`>= 0.50`) Confusion Matrix (`rows = Rater 1`, `cols = Rater 2`)

| Rater 1 \ Rater 2 | `< 0.50` | `>= 0.50` | Total |
| --- | ---: | ---: | ---: |
| `< 0.50` | **232** | 126 | 358 |
| `>= 0.50` | 25 | **117** | 142 |
| **Total** | 257 | 243 | **500** |

### Agreement Breakdown by Source

| Source | `n` | `R1 mean` | `R2 mean` | Binary Agree (`>=0.50`) | MAD | Exact Tier | Within-1-Tier | Spearman $\rho$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `alpaca_news` | 391 | 0.419 | 0.486 | 0.668 | 0.118 | 0.601 | 0.977 | 0.544 |
| `fed_fomc` | 9 | 0.968 | 0.960 | 1.000 | 0.026 | 1.000 | 1.000 | — |
| `gdelt` | 100 | 0.347 | 0.385 | 0.790 | 0.174 | 0.670 | 0.830 | 0.619 |

---

## 2. Top 10 Largest Disagreements (Honest Inspection)

| Rank | `|R2 - R1|` | Rater 1 (`score`, `tier`, `tags`) | Rater 2 (`score`, `tier`, `reason`) | Source & Headline |
| ---: | ---: | --- | --- | --- |
| 1 | `0.720` | `0.140` (`noise`, `asset_macro,gdelt_off_topic_or_general`) | `0.860` (`high`, `tier1_macro_policy_or_fda`) | `[gdelt]` `US trade deals with India and Vietnam signed at G20 – Ghanamma . com` |
| 2 | `0.720` | `0.140` (`noise`, `asset_macro,gdelt_off_topic_or_general`) | `0.860` (`high`, `tier1_macro_policy_or_fda`) | `[gdelt]` `US manufacturing rebounds as industry optimism hits a four - year high` |
| 3 | `0.680` | `0.780` (`high`, `asset_macro,geopol_supply_tariff_shock`) | `0.100` (`noise`, `off_topic_general_news`) | `[gdelt]` `US Slaps Sanctions on ICC Following Ex - Judge Nobel Prize Win - Jowhar News Leader` |
| 4 | `0.610` | `0.850` (`high`, `asset_macro,macro_release_or_cb_policy`) | `0.240` (`noise`, `personal_finance_or_clickbait`) | `[gdelt]` `Fed raises interest rates : What it could mean for your mortgage or car loan` |
| 5 | `0.610` | `0.850` (`high`, `asset_macro,macro_release_or_cb_policy`) | `0.240` (`noise`, `personal_finance_or_clickbait`) | `[gdelt]` `Fed rate hike will hit those with credit card debt hardest` |
| 6 | `0.610` | `0.850` (`high`, `asset_macro,macro_release_or_cb_policy`) | `0.240` (`noise`, `personal_finance_or_clickbait`) | `[gdelt]` `What the Fed interest rate hike really means for Black households` |
| 7 | `0.580` | `0.140` (`noise`, `asset_macro,gdelt_off_topic_or_general`) | `0.720` (`medium`, `market_price_action_macro`) | `[gdelt]` `US markets weighed down by extended sell - off in the tech sector` |
| 8 | `0.580` | `0.140` (`noise`, `asset_macro,gdelt_off_topic_or_general`) | `0.720` (`medium`, `market_price_action_macro`) | `[gdelt]` `GQG Partners Shares Extend Rout to New Record Low After $17 . 7 Billion October Funds Plunge Rattles Investors` |
| 9 | `0.560` | `0.780` (`high`, `asset_macro,geopol_supply_tariff_shock`) | `0.220` (`noise`, `geopolitical_political`) | `[gdelt]` `Trump says ICC sanctions aimed at defending Netanyahu and others` |
| 10 | `0.560` | `0.780` (`high`, `asset_macro,geopol_supply_tariff_shock`) | `0.220` (`noise`, `geopolitical_political`) | `[gdelt]` `Iran asks Iraq to restore air links disrupted by US sanctions` |

### Systematic Differences Observed

1. **Calibration / tier-cutoff offset on `alpaca_news` (`107` of `151` binary disagreements):** Rater 1 defines `medium` as `0.40–0.74` (per `reports/C7.md`) and scores non-S&P/small corporate updates, contracts, and secondary analyst notes in `0.34–0.49` (`low`), whereas Rater 2 used `>= 0.50` for `medium` and scored them `0.50–0.60`. Despite the threshold offset, `alpaca_news` achieves **97.7% within-1-tier agreement** and **MAD = 0.118**.
2. **GDELT keyword false negatives in Rater 1 (`#1, #2, #7, #8`):** Genuine macro/market-moving GDELT headlines (`US trade deals... signed at G20`, `US manufacturing rebounds`, `US markets weighed down by extended sell-off in the tech sector`, `GQG Partners Shares Extend Rout... $17.7 Billion Funds Plunge`) fell into Rater 1's `0.140 (noise)` fallback (`gdelt_off_topic_or_general`).
3. **GDELT keyword false positives in Rater 1 (`#3, #4, #5, #6, #9, #10`):** Non-market ICC/diplomatic sanction headlines triggered Rater 1's `geopol_supply_tariff_shock` (`0.780`), and consumer personal-finance articles (`mortgage or car loan`, `credit card debt`, `Black households`) triggered `macro_release_or_cb_policy` (`0.850`). All 10 largest disagreements occurred in `gdelt`, where `body_snippet` is empty (`body_snippet == ""` on all 100 GDELT audit rows).

---

## 3. Dataset & Contract Validation (`data/labels/relevance_labels.parquet`)

- **Row count:** `5,000` (`5,000` unique `asset_id`s, `label_name == "article_relevance"`).
- **Schema & contract (`contracts.validators.validate_labels`):** **PASSED** (`run_time` and `label_end_time` timezone-aware UTC; `label_end_time > run_time` on all `5,000` rows; `run_time` range `2016-01-27 19:00:00+00:00` to `2026-12-26 23:45:00+00:00`).
- **Nulls & duplicates:** `0` nulls across all 5 columns; `0` exact duplicate rows; `0` duplicate `(asset_id, run_time, label_name)` keys.
- **Value bounds:** All `5,000` values finite and within `[0, 1]` (`min = 0.08`, `max = 0.99`, `mean = 0.4168`).
- **Audit sample consistency:** All `500` `article_id`s in `relevance_audit_sample_500.parquet` are unique, satisfy `known_time >= published_time`, and match `relevance_labels.parquet` with `max |rater1_score - value| = 0.0`.
- **Tests & lint (rerun independently):**
  - `pytest portfolio_manager/v2/tests/labels/test_relevance_labeler.py -v` -> `5 passed in 1.56s` (`PYTEST_EXIT=0`).
  - `ruff check portfolio_manager/v2/src/labels/relevance_labeler.py portfolio_manager/v2/tests/labels/test_relevance_labeler.py` -> `All checks passed!` (`RUFF_EXIT=0`).

## Recommendation for Data Gate

- C7 satisfies the Wave 2 deliverable criteria (`5,000` validated labels, `69.8%` binary agreement, `94.8%` within-1-tier agreement, Spearman $\rho = 0.6111$, Pearson $r = 0.6346$, MAD $= 0.1280$).
- Note for Dom: Rater 1's GDELT heuristic has a handful of documented keyword false positives (ICC sanctions, personal-finance Fed articles) and false negatives (trade deals, manufacturing PMI/rebound, market sell-offs) affecting ~10% of the GDELT slice (`20%` of the dataset). Since N1 uses continuous weights rather than hard binary filtering and `alpaca_news` + `fed_fomc` show strong directional alignment, the dataset is usable as-is for N1 training, or Rater 1's GDELT rules can optionally be tightened before signing `reports/data_gate.json`.
