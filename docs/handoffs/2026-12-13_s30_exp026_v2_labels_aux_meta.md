# Session Handoff — 2026-12-13 (S30: EXP-026 `labels.version = 2`, Crypto Backfill, Aux Heads & Meta Upgrade)

## Summary
Executed the full **`EXP-026`** plan (`D-094`) using 3 parallel subagents + main agent without downsizing any model architecture:
1. **Crypto 2016–2020 Daily Bar Backfill + Features:** Added [scripts/backfill_crypto_bars.py](../../scripts/backfill_crypto_bars.py) + 25 unit tests, added `crypto` to `bars.yfinance_classes` in `configs/features.yaml`, backfilled **30,825** Yahoo Finance daily bars across 25 active crypto assets (strictly `< earliest_existing` and `< 2025-12-01`; excluded `ARB/USD` and `SKY/USD` due to Yahoo pre-launch ticker collisions), backfilled **2,767,216** historical crypto feature rows, rebuilt `data/vote_panel/`, and re-applied `delta_mlp@1` adjusted features (3,622 days / 2,808 news days / 114,805 articles).
2. **`labels.version = 2` (`barrier_mult = 0.75`):** Bumped `configs/labels.yaml` to `version: 2`, `barrier_mult: 0.75` (keeping `v1` untouched in Postgres). Built 1,657,157 `v2` rows: **6.6×** more directional BTC/USD days (`1,914` vs `291`) and **3.5×** more directional SPY days (`1,379` vs `390`).
3. **Training-Only Continuous Return Aux Head (`0.35`):** Added `VoteTargets.y_cont` (`clip(excess_ret / (sigma * sqrt(h)), -4, 4)`) and training-only `aux_ret_head` + `masked_aux_huber_loss` to full-sized `VoteCnn1`, `VoteCnn2`, and `VoteTransformer` (separate `equity_aux_head`/`crypto_aux_head` on `VoteTransformer`), wired into `votes/job.py` (with `label_version` in `ckpt_key`).
4. **Meta Learner `--compact` Enrichment & Vote Filtering:** Added `compact_include_xs: true` (`_xs`/`_xs_sec`), `compact_include_adj_delta: true` (`adj_asset - raw_asset`), and `drop_vote_slots: [cnn1, cnn2]` in `meta/data.py` & `meta/job.py` with `artifact_meta.json` persistence for live inference parity.

## EXP-026 Model Results (Strictly Pre-Holdout `< 2025-12-01`, Dual GPUs)
- **`vote_mlp@4`:** Overall IC **`+0.1187`**, Equity **`+0.1627`** (2× `v1`), Crypto **`+0.0995`** (3.6× `v1`), LL `1.0707 < 1.0751` prior, dir acc `58.2%` (`62.5%` eq / `55.0%` cr).
- **`vote_polymarket@4`:** Overall IC **`+0.0688`**, Equity **`+0.1187`** (2.4× `v1`, beats prior LL), Crypto **`+0.0297`**, dir acc `55.1%`.
- **`vote_transformer@4`:** Overall IC **`+0.0373`** (first-ever positive IC!), Equity **`+0.0859`** (beats prior LL `1.0806 < 1.0833`, ECE **`0.0061`**!), Crypto `-0.0096`.
- **`meta_learner@7`:** Spearman IC **`+0.0102`** across **790,621 OOF tokens** (19 folds, first-ever positive IC!), binary LL **`0.7077`** (best ever), Brier **`0.2553`** (best ever), Huber `0.2846`.
- **`vote_cnn1@5` & `vote_cnn2@4`:** Overall IC `-0.0411` and `-0.0509` (excluded from `meta_learner` via `drop_vote_slots: [cnn1, cnn2]`; kept on stubs).

## Verification
- `python -m ruff check .`: **All checks passed!**
- Targeted `pytest` (`test_backfill_crypto_bars.py`, `test_vote_aux_head.py`, `test_meta_compact.py`, `test_config.py`, `test_labels.py`, plus all existing vote/meta tests): **All passed**.
- **Activated on paper (approved by Dom):** `vote_mlp@4`, `vote_polymarket@4`, `vote_transformer@4`, `meta_learner@7` (7 of 10 slots now active trained models; `cnn1`, `cnn2`, `market_transformer` remain on stubs).

## Next
- Push `EXP-026` commit on `vibe/quant_trader` to `origin` on Dom's OK.
- Monitor the first daily live paper run with `vote_transformer@4` + `meta_learner@7` active.
