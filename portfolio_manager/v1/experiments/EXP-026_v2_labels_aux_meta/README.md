# EXP-026 — Denser Labels (`v2`), 2016–2020 Crypto Backfill, Continuous Auxiliary Head & Meta Learner Upgrade

- **Date:** 2026-12-13
- **Decision:** `D-094`
- **Hardware:** Windows · 32 GB RAM · `cuda:0` RTX 5070 (12 GB, 48 SMs) + `cuda:1` RTX 5060 (8 GB, 30 SMs)
- **Holdout Guard:** Strictly pre-holdout (`released_at < 2025-12-01` and `known_at < 2025-12-01`); sealed holdout untouched. `labels.version = 1` remains untouched in Postgres for active paper models.
- **Architecture Constraint:** Zero model downsizing — `vote_cnn1` (7.06M), `vote_cnn2` (full), `vote_transformer` (8L `d=256`), and `meta_learner` (3L `d=128`) all trained at full size.

## What Changed (`D-094`)
1. **Free 2016–2020 Crypto Daily Bar Backfill (`scripts/backfill_crypto_bars.py`):**
   - Committed **30,825** Yahoo Finance daily OHLCV bars (`source='yfinance'`, `timeframe='1d'`, `ON CONFLICT DO NOTHING`) across 25 active crypto assets strictly `< earliest_existing` and `< 2025-12-01` (excluding `ARB/USD` and `SKY/USD` due to pre-launch Yahoo ticker collisions).
   - Added `crypto` to `bars.yfinance_classes` in `configs/features.yaml` (crypto never splits) and backfilled **2,767,216** historical crypto feature rows (`2016-01-01 .. 2025-11-30`), then rebuilt `data/vote_panel/` and re-applied `delta_mlp@1` adjusted features (3,622 days / 2,808 news days / 114,805 articles).
2. **Denser Triple-Barrier Labels (`labels.version = 2`, `barrier_mult = 0.75`):**
   - Lowered `barrier_mult` from `1.5` to `0.75` (`configs/labels.yaml`, `version: 2`), materializing **1,657,157** `v2` label rows across `2016-01-01 .. 2025-11-30`:
     - **BTC/USD (`market_cash`):** `291` directional days (`v1`, 83.1% flat) → **`1,914` directional days** (`v2`, 46.1% flat, **6.6×** increase).
     - **SPY (`market_cash`):** `390` directional days (`v1`, 84.3% flat) → **`1,379` directional days** (`v2`, 44.6% flat, **3.5×** increase).
3. **Training-Only Continuous Return Auxiliary Head (`aux_ret_loss_weight = 0.35`):**
   - Extended `VoteTargets` with `y_cont = clip(excess_ret / (sigma * sqrt(h)), -4.0, 4.0)` and added a training-only `aux_ret_head` (separate `equity_aux_head`/`crypto_aux_head` on `VoteTransformer`) trained with masked Huber loss (`smooth_l1_loss`) on `vote_cnn1`, `vote_cnn2`, and `vote_transformer`. Inference (`return_aux=False`) unchanged; validation early stopping remains on primary vote loss only.
4. **Meta Learner `--compact` Enrichment & Vote Filtering:**
   - Enabled `compact_include_xs: true` (retaining `_xs` and `_xs_sec` cross-sectional features for `COMPACT_ASSET_FAMILIES`), `compact_include_adj_delta: true` (appending `adj_asset - raw_asset` from `delta_mlp@1`), and `drop_vote_slots: [cnn1, cnn2]` (ingesting only the 3 positive-IC `v2` vote slots: `vote_mlp@4`, `vote_polymarket@4`, `vote_transformer@4`), persisted in `artifact_meta.json` for train/live parity.

## Side-by-Side Scorecard: EXP-024 / EXP-025 (`v1`) vs. EXP-026 (`v2`)

| Model | Version | Overall IC | Equity IC | Crypto IC | Dir Acc (Overall / Eq / Cr) | Log-Loss (vs Prior) | ECE | Verdict |
|---|---|---|---|---|---|---|---|---|
| **`vote_mlp`** | `@3` (`v1`) → **`@4` (`v2`)** | `+0.0495` → **`+0.1187`** | `+0.0855` → **`+0.1627`** | `+0.0279` → **`+0.0995`** | **`58.2%`** / **`62.5%`** / **`55.0%`** | **`1.0707`** (`< 1.0751` prior; Eq `1.0454 < 1.0833`) | `0.0396` (Eq `0.0314`) | **STRONG WIN** (2× Eq IC, 3.6× Cr IC) |
| **`vote_polymarket`** | `@3` (`v1`) → **`@4` (`v2`)** | `+0.0771` → **`+0.0688`** | `+0.0492` → **`+0.1187`** | `+0.0950` → **`+0.0297`** | **`55.1%`** / **`58.8%`** / **`52.3%`** | `1.0906` (Eq **`1.0765 < 1.0833`**) | `0.0328` (Eq **`0.0203`**) | **POSITIVE BOTH** (2.4× Eq IC) |
| **`vote_transformer`** | `@3` (`v1`) → **`@4` (`v2`)** | `-0.0562` → **`+0.0373`** | `-0.0291` → **`+0.0859`** | `-0.0937` → `-0.0096` | `50.8%` / **`56.3%`** / `46.8%` | `1.0833` (Eq **`1.0806 < 1.0833`**) | `0.0490` (Eq **`0.0061`**) | **BREAKTHROUGH** (first positive OOF IC; Eq beats prior LL) |
| **`vote_cnn1`** | `@4` (`v1`) → `@5` (`v2`) | `-0.1095` → `-0.0411` | `-0.0930` → `-0.0823` | `-0.1401` → `-0.0099` | `51.6%` / `50.8%` / `52.2%` | `1.1033` (prior `1.0751`) | `0.0419` | Keep on stub (crypto near-zero, eq still overfits) |
| **`vote_cnn2`** | `@3` (`v1`) → `@4` (`v2`) | `-0.0474` → `-0.0509` | `-0.0301` → `-0.0036` | `-0.0604` → `-0.0867` | `48.6%` / `51.6%` / `46.3%` | `1.0960` (prior `1.0751`) | `0.0625` | Keep on stub (`90.8%` flat preds) |
| **`meta_learner`** | `@6` (`v1`) → **`@7` (`v2`)** | **`-0.0051` → `+0.0102`** (`n=790,621`, 19 folds) | — | — | — | **LL `0.7077`** (`-0.0220` vs `@6`), **Brier `0.2553`** (`-0.0094`), Huber `0.2846` | — | **BREAKTHROUGH** (first positive Spearman IC + best LL/Brier ever) |

## Promotion Candidates (Awaiting Dom's Approval — None Auto-Activated)
1. **`vote_mlp@4`** (replaces active `vote_mlp@3`) — **+0.1187 overall IC**, +0.1627 equity, +0.0995 crypto, beats prior log-loss.
2. **`vote_polymarket@4`** (replaces active `vote_polymarket@3`) — **+0.0688 overall IC**, +0.1187 equity, +0.0297 crypto, beats prior log-loss on equity.
3. **`vote_transformer@4`** (promotes off `stub_transformer@1`) — **+0.0373 overall IC**, +0.0859 equity (beats prior log-loss, `0.0061` ECE), near-zero crypto `-0.0096`.
4. **`meta_learner@7`** (promotes off `stub_meta@1`) — **+0.0102 Spearman IC** across 790,621 OOF tokens, best binary log-loss (`0.7077`) and Brier (`0.2553`) in project history; consumes only the 3 positive-IC vote slots (`drop_vote_slots: [cnn1, cnn2]`) + `_xs`/`_xs_sec` + `delta_mlp@1` news deltas.
5. **Keep on stubs:** `vote_cnn1` (`stub_cnn1@1`), `vote_cnn2` (`stub_cnn2@1`), and `market_transformer` (`stub_market_transformer@1`, waiting on `min_paper_fills: 300`).
