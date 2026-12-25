# EXP-028: `vote_cnn2@7` Structured Events + PIT `ADV_21d` Weighting + `delta_mlp` Signals (D-096)

**Date:** 2026-12-14  
**Decision:** `D-096`  
**Verdict:** **RETAIN** — `vote_cnn2@7` activated off `stub_cnn2@1` (**9 / 10 live trained models**, **5 / 5 vote models positive IC**); `meta_learner@7` kept active over `meta_learner@9`.

## Hypothesis
`vote_cnn2@6` (`-0.0345` IC) failed because:
1. Fold-specific χ² keyword selection overfit 384 sparse bag-of-words channels on ~1,000 train days/fold.
2. Corporate 8-Ks were equal-weighted (a #500 stock carried the same weight as `AAPL`/`NVDA`/`MSFT`, and small alts equaled `BTC/USD`).
3. Concatenating `adj_market` turned `cnn2` into a noisy macro clone of `cnn1`.

Replacing χ² keywords and macro context with a **fixed, pure orthogonal news/event tensor** weighted by strictly causal **PIT `ADV_21d`** plus dense **`delta_mlp`** news-shock / feature-delta summaries should eliminate overfitting and unlock positive OOF IC on both equities and crypto.

## Architecture & Feature Changes
- **`VoteCnn2Cfg.feature_mode = "structured_events"`**, `include_market_context = false`, `temporal_1d = true`, `window_days = 16`, `channels = [128, 256, 256, 512]`, `scaler_mode = "per_row"`, `separate_market_models = true`, `lr = 3e-4`, `dropout = 0.3`, `weight_decay = 5e-2`, `warmup_frac = 0.1`.
- **PIT Asset Importance Weights (`load_pit_asset_weights` / `compute_pit_asset_weights`):**
  - Strictly causal trailing 21-day dollar volume (`ADV_21d = mean(close * volume)` from `raw_prices` `timeframe='1d'` with `released_at <= panel.dates[t]`).
  - `w(t, a) = clip(ADV^0.75 / mean_active(ADV^0.75), 0.1, 15.0)`, plus top-10% `is_megacap` flag per day and market.
- **`Cnn2StructuredEventDataset` Channels (`128` equity / `53` crypto, 0 χ² keywords):**
  1. `11` canonical `event_type` classes × 3 (`33` ch): `log1p(w_cnt)`, `w_sent_sum`, `w_event_share`.
  2. `10` canonical SEC 8-K item buckets × 2 (`20` ch equity only): `1.01, 2.02, 2.05, 2.06, 3.02, 4.02, 5.02, 7.01, 8.01, 9.01`.
  3. Sector + `ALL` intensity & strictly causal 20-day rolling z-score (`60` ch equity / `5` ch crypto).
  4. Market-wide breadth & mega-cap pulse (`6` ch).
  5. `delta_mlp` dense news-shock & feature-delta summaries (`9` ch): cap-weighted `news_shock` mean/max, `news_catalyst` mean, `news_available` share, cap-weighted `adj_asset - raw_asset` L2 mean/max & signed mean, `adj_market - raw_market` L2 & signed mean.

## Results (Strict Pre-Holdout OOF, `< 2025-12-01`)

### `vote_cnn2@7` vs `vote_cnn2@6` (`n = 3,028`, 20 / 20 folds, `17m 21s` on `cuda:0` + `cuda:1`)
| Metric | `vote_cnn2@6` | **`vote_cnn2@7`** | Delta |
|---|---:|---:|---:|
| Overall Rank IC | `-0.0345` | **`+0.0229`** | **`+0.0574`** |
| Equity Rank IC (`n=1,233`) | `-0.0442` | **`+0.0345`** | **`+0.0787`** |
| Crypto Rank IC (`n=1,795`) | `-0.0252` | **`+0.0072`** | **`+0.0324`** |
| Dir Accuracy (Eq / Cr) | — | **`54.8%` / `52.4%`** | — |
| ECE (Eq / Cr) | — | **`0.0169` / `0.0509`** | — |
| Log-Loss (Overall / Prior) | — | `1.0906` / `1.0751` | — |

- Live `score_slot(cnn2@7)` end-to-end smoke check passed in **9.76s** (`equity`: `0.3215 / 0.3396 / 0.3390`; `crypto`: `0.3096 / 0.3518 / 0.3387`).

### `meta_learner@9` (`drop_vote_slots: []`, all 5 vote slots) vs Active `meta_learner@7` (`n = 790,621`, 19 folds)
| Version | Vote Slots | Spearman IC | Huber Loss | Log-Loss | Brier | Status |
|---|---|---:|---:|---:|---:|---|
| **`meta_learner@7`** | `mlp`, `polymarket`, `transformer` | **`+0.010190`** | **`0.2846`** | `0.7077` | `0.2553` | **Active (kept)** |
| `meta_learner@8` | + `cnn1@6` | `+0.000535` | `0.2864` | `0.7042` | `0.2546` | Registered |
| `meta_learner@9` | + `cnn1@6` + `cnn2@7` | `+0.001008` | `0.2861` | `0.7124` | `0.2565` | Registered |
