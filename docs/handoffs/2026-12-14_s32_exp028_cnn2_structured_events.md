# Session 32 Handoff — EXP-028: `vote_cnn2@7` Structured Events + PIT `ADV_21d` + `delta_mlp` (Activated)

**Date:** 2026-12-14  
**Branch:** `vibe/quant_trader`  
**Decision:** `D-096`  
**Experiment:** `EXP-028` ([experiments/EXP-028_cnn2_structured_events/README.md](../../experiments/EXP-028_cnn2_structured_events/README.md))

## What Happened
1. **Implemented EXP-028 (`vote_cnn2` structured-event + PIT `ADV_21d` + `delta_mlp` 1D CNN):**
   - `src/qt/common/config.py` & `configs/models.yaml`: Added `feature_mode: structured_events`, `weight_lookback_days: 21`, `weight_power: 0.75`, `weight_clip_min: 0.1`, `weight_clip_max: 15.0`, `intensity_z_window: 20`, and set `include_market_context: false` so `cnn2` is a pure orthogonal news/event model.
   - `src/qt/models/votes/news_keywords.py`: Added fast `extract_8k_item_codes(title, body, source)` helper.
   - `src/qt/models/votes/cnn2.py`: Added `compute_pit_asset_weights` (strictly causal trailing `ADV_21d` weights + top-10% mega-cap flag), `_causal_rolling_zscore`, and `Cnn2StructuredEventDataset` (`128` equity / `53` crypto channels, `0` χ² keywords: 11 event types × 3, 10 SEC 8-K item buckets × 2 eq-only, sector + ALL × 5 incl. causal `z20`, 6 breadth/mega-cap pulse channels, and 9 `delta_mlp` dense news-shock & feature-delta channels).
   - `src/qt/models/votes/job.py`: Added `load_pit_asset_weights` (queries `raw_prices` `timeframe='1d'` with `released_at <= max_asof`, bounded lookback in live `score_slot`) and wired `feature_mode == "structured_events"` into `_load_raw_digests`, `_prepare_cnn2_market_fold`, `fit_slot`, and `score_slot` (persisting config in `artifact_meta.json`).
   - `tests/models/test_vote_cnn2_upgrade.py`: Added strict PIT causality tests for `compute_pit_asset_weights` and `_causal_rolling_zscore`, mega-cap weighting, `128`/`53` tensor shapes, `delta_mlp` channels, and 1D forward pass.
2. **Trained & Activated `vote_cnn2@7` (`cuda:0` + `cuda:1`, 17m 21s, 20/20 folds):**
   - Overall Rank IC **`+0.0229`** (`+0.0574` swing vs `@6`'s `-0.0345`), Equity **`+0.0345`**, Crypto **`+0.0072`**, Dir Acc `54.8%` eq / `52.4%` cr, ECE `0.0169` eq / `0.0509` cr.
   - Activated **`vote_cnn2@7`** off `stub_cnn2@1` per Dom → **9 / 10 live trained models** (all 5/5 vote models live with positive OOF IC).
   - Live `score_slot(cnn2@7)` end-to-end smoke check passed in `9.76s` (`equity`: `0.3215 / 0.3396 / 0.3390`; `crypto`: `0.3096 / 0.3518 / 0.3387`).
3. **Retrained `meta_learner@9` (`--fit --compact`, `drop_vote_slots: []`, all 5 vote slots, 20m 43s):**
   - Spearman IC `+0.0010` (2× `@8`'s `+0.0005`), Huber `0.2861`, LL `0.7124`, Brier `0.2565`.
   - Kept **`meta_learner@7`** (`+0.0102` IC, `0.2846` Huber) active while all 5 live vote models feed `rules_daily` consensus & `RISK_DISAGREE`.
4. **Verified, Committed, Pushed & Restarted Scheduler:**
   - `ruff check .` + targeted `pytest` green, secret scan clean, committed & pushed to `origin/vibe/quant_trader`, and restarted `\quant_trader\scheduler`.

## Active Paper Slots (9 Trained + 1 Stub)
`svm_relevance@1`, `llm_news@2`, `delta_mlp@1`, `vote_mlp@4`, `vote_cnn1@6`, **`vote_cnn2@7`**, `vote_polymarket@4`, `vote_transformer@4`, `meta_learner@7`; stub: `stub_market_transformer@1` (`market_transformer@3` waiting on `min_paper_fills: 300`).

## Next Steps
1. Verify tonight's `18:10 ET` `rules_daily` / `slots.run_chain` run with all 5 trained vote models + `meta_learner@7`.
2. Accumulate paper fills toward `min_paper_fills: 300` for `market_transformer`.
3. Operational carry-overs: market-hours (`10:00–15:15 ET`) `$1` live smoke test (`QT_LIVE_SMOKE=1 python -m pytest tests/test_live_smoke.py -s`); confirm first `exec_preopen` with equity holdings (D-075).
