# Session 28 Handoff — Stage B Promotion, EXP-025 Stubbed-Model Tuning & Collector Dive

- **Date:** 2026-12-12
- **Branch:** `vibe/quant_trader` (`HEAD` pushed at `e81ab25`; `EXP-025` changes uncommitted locally)

## What Was Done
1. **Committed & Pushed Stage B (`e81ab25`):** Staged and pushed remaining Stage B config, slot test, `DECISIONS.md` (`D-093`), `EXPERIMENTS.md` (`EXP-024`), `START_HERE.md`, and S27 handoff to `origin/vibe/quant_trader`.
2. **Activated 4 Winning Stage B Models on Paper (Dom-approved):**
   - `llm` → `llm_news@2` (2-expert MoE)
   - `delta_mlp` → `delta_mlp@1`
   - `mlp` → `vote_mlp@3`
   - `polymarket` → `vote_polymarket@3`
   - Remaining 5 slots (`cnn1`, `cnn2`, `transformer`, `meta`, `market_transformer`) stayed on stubs.
3. **Implemented & Verified 4 Targeted Model Upgrades (`EXP-025`) Using 3 Parallel Subagents + Main Agent:**
   - `src/qt/models/votes/cnn1.py`, `src/qt/models/votes/job.py`, `tests/models/test_cnn1_split.py`: Separate 2-channel equity & crypto `VoteCnn1` models (`separate_market_models: true`, `in_channels=2`, fit-only `active_market_row_indices`) + `weight_decay: 5.0e-2`. Labels untouched.
   - `src/qt/models/votes/cnn2.py`, `tests/models/test_cnn2_loss.py`: Added `train_cnn2_one` / `train_cnn2_seeds` with `sqrt_balanced` + `focal_gamma: 1.5` + `directional_loss_weight: 0.25` only.
   - `src/qt/models/votes/transformer.py`, `tests/models/test_transformer_heads.py`: Added `separate_market_heads: true` (`equity_head` + `crypto_head`) only.
   - `src/qt/models/meta/model.py`, `src/qt/models/meta/job.py`, `tests/models/test_meta_rank_loss.py`: Added `cross_sectional_rank_loss` (`listnet` + `corr`) and `meta_composite_loss` (`rank_loss_weight: 0.5`).
   - Verified: **108/108** tests pass (`tests/test_config.py`, `tests/models/`, `tests/test_vote_transformer.py`) + `ruff check .` clean.
4. **Dual-GPU Retraining & `EXP-025` Scorecard (Pre-Holdout `< 2025-12-01`):**
   - `vote_cnn1@4` (30m 46s): Equity calibration & dir acc improved (`LL 0.6245`, `ECE 0.0613`, `dir 42.6%`), but 7M params overfit crypto on half the rows (`LL 0.8837`, `IC -0.1401`).
   - `vote_cnn2@3` (38m 16s): Equity IC nearly halved (`-0.0578 -> -0.0301`), crypto IC `-0.0604`, overall LL `0.6232`, still `99.97%` flat.
   - `vote_transformer@3` (1h 13m): **Equity dir acc jumped `52.0% -> 57.4%`** and **equity IC halved (`-0.0540 -> -0.0291`)**; crypto head degraded (`31.6%` dir, `-0.0937` IC).
   - `meta_learner@6` (10m 55s): **Binary LL `0.7644 -> 0.7297`** and **Brier `0.2753 -> 0.2647`**; Spearman IC flat (`-0.0051`).
   - None auto-activated; all 4 kept on stubs.
5. **Data Collector Failure Dive (Today's Notifications):**
   - All 26 collectors in `collector_state` are currently `ok`.
   - Today's failures (27× `exec_crypto`, 8× `collect_crypto_l2`) were 100% caused by a 2-hour Saturday Alpaca outage (`19:11–21:23 UTC` = `11:11 AM–1:23 PM PST`: HTTP 503 then `ConnectTimeout`), self-recovered at `21:23 UTC`.
   - Non-fatal warnings spotted: `180×` Polymarket `HTTP 410 Gone` on closed markets, `3×` transient Fed RSS `HTTP 404`.

## Next Exact Steps
1. Get Dom's OK to commit (and optionally push) the `EXP-025` changes.
2. Decide if Dom wants the Polymarket `HTTP 410` skip + scheduler outage-alert coalescing check.
3. Next ML tuning step when ready: downsize split `vote_cnn1` channels (`[16, 32, 64, 128]`), and feed `meta_learner` only active positive-IC votes (`vote_mlp@3`, `vote_polymarket@3`) + richer per-asset features.
