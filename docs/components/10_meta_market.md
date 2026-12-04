# Component 10: Meta learner (10a) + Market Transformer (10b)

> Build spec from `docs/interrogation/10_meta_market.md` (Q1–Q12, answered by Dom 2026-12-03) and D-084.
> Sources: `docs/spec/model_descriptions_v1.md` (Meta Learner, Market Transformer), `docs/components/07_model_scaffolding.md` (D-068), `docs/components/05_rules_engine.md` (D-052, D-059), `docs/components/06_executor.md` (D-062, D-067).
> Where this doc and `model_descriptions_v1.md` disagree, Phase 7 (D-068), this doc, and D-084 win.
> **Nothing here is built before the Phase 9 exit gate passes** (except the lightweight crypto L2 recorder if started early so history accrues).

## 1. Purpose
Replace the final two stubs from Phase 7:
- **10a Meta Learner (`meta` slot):** replaces `stub_meta@1` (the `MomentumBaseline` pass-through), combining all active vote models, LLM outputs, raw features, regime state, and current portfolio weights to output `(s, c)` per screened asset into `meta_scores`.
- **10b Market Transformer (`market_transformer` slot):** replaces the executor's `q70` limit-price rule (once it beats `q70` on **EXP-009**), predicting `% move` quantiles (`q10..q90`) to set each order's limit price while the rules engine retains sole authority over *which* orders and sizes are created.

## 2. Answers that refine the spec (D-084)
| Topic | Spec said | Now |
|---|---|---|
| Meta inputs (Q1) | 4 votes + LLM + raw numbers | **All 5 vote slots** (`mlp`, `cnn1`, `transformer`, `cnn2`, `polymarket`) + LLM outputs ($\Delta$, `news_shock`, `news_catalyst`, `news_available`, digest summary) + raw numeric features + **filtered HMM regime probabilities + quadrant** + **each asset's current portfolio weight** |
| Meta attention (Q2) | 12L paged attention, 8 heads | **12 standard bidirectional self-attention layers via `F.scaled_dot_product_attention`** (Flash/Memory-Efficient CUDA kernel natively, no external `flash-attn`), 8 heads at `d = 256` (`d_head = 32`), attending **across the day's assets**; paged KV cache stays in the LLM only |
| Meta output shape & screening (Q3, Q5) | Fixed 500-slot S&P 500 head, screened afterward | **Shared-weight per-asset scorer** running directly on the **weekly screened equity list (~80 stocks) + ETFs + crypto pool** (~130 tokens/day; crypto bypasses the equity screen), eliminating survivorship bias and cutting cross-asset attention compute ~21× |
| Meta output head & loss (Q4) | Cross-entropy | **1 scalar score `s` per asset token (`output_dim = 1`)**; **isotonic calibration** fit on the held-out `cal` fold (`configs/models.yaml`) maps `s → c = calibrated P(up | barrier hit)` for the Phase 5 rules engine |
| Meta activation & init (Q6) | ReLU, Kaiming FFN, default attention, LayerNorm | Kept as written: pre-LayerNorm, ReLU FFN with Kaiming-normal init, PyTorch default init on attention projections |
| Market Transformer role (Q8) | Outputs `(price, ticker, buy/sell)` | **(A)** Replaces the executor's `q70` limit-price rule; rules engine still chooses orders/sizes, Market Transformer outputs limit price (auxiliary `buy/sell` CE check), executor submits/manages Alpaca orders |
| Market Transformer order book (Q9) | Order book per ticker | **Stocks:** free IEX top-of-book quote, spread, and bid/ask size imbalance. **Crypto:** add lightweight append-only **crypto L2 snapshot recorder** so real L2 history accrues before Phase 10b |
| Market Transformer outputs & loss (Q10) | `output_dim = 1`, CE | **(A)** **Pinball / quantile loss (`q10..q90`)** predicting `% move` from last price to next session's favorable extreme (low for buys, high for sells) + auxiliary `buy/sell` CE head |
| Market Transformer size (Q11) | 6L, 16H, `d = 256` (`d_head = 16`) | **6 layers, 16 heads, `d = 512`** (`d_head = 32`, ~19M params, Flash/SDPA-friendly) |
| Market Transformer data & promotion (Q12) | Historical bars + fills | Historical bars back to 2016 + paper fills once **~300 fills** accrue (noting D-011 zero-slippage optimism); promoted over `q70` only if fill rate stays within **$\pm 5\%$** of target and measured slippage is strictly lower (**EXP-009**) |

---

## 3. Phase 10a — Meta Learner (`meta` slot)

### 3.1 Contract & Placement
- **Slot:** `meta`, `gpu: 0` (RTX 5070, 12 GB; `split: none` default, PP candidate), `seeds: 3` (averaged), `calibration: isotonic`, `val_frac: 0.15`, `cal_frac: 0.10`.
- **Outputs:** `DataFrame[s, c]` indexed by `asset_id` written append-only to `meta_scores` (`run_id, asset_id, asof, score, conviction, model, version`).
- **Universe per day (Q3, Q5):** Weekly screened equities (`universe_weekly`, ~80 names, D-025) + core/Supports ETFs + crypto pool (~130 total asset tokens per trading day; crypto bypasses the equity screen).

### 3.2 Inputs (Q1)
Each asset token $i$ on day $t$ concatenates (standardized strictly on the training fold, saved in `scaler.npz`):
1. **Per-asset raw numeric features** + **LLM-adjusted features** (raw + $\Delta$) + `news_shock`, `news_catalyst`, `news_available`, and per-asset `article_digest` summary (mean sentiment, event-type one-hot/counts over the last 5 days).
2. **Broadcast day-level context:** all 5 active vote models' OOF (in training) or live (at inference) market votes (`mlp`, `cnn1`, `transformer`, `cnn2`, `polymarket` — both `equity` and `crypto` votes + availability mask), market vector features, **filtered HMM regime probabilities** (`calm`, `normal`, `stress`) + **macro quadrant** one-hot.
3. **Portfolio state:** asset $i$'s **current portfolio weight** `w_i` (0.0 in pure OOF training when no live book exists, or simulated/lagged weight; live inference passes the executor's reconciled current weight), plus an asset-class embedding (`equity`, `etf`, `crypto`).

### 3.3 Architecture & Loss (Q2, Q4, Q6)
- Linear input projection `in_dim → d = 256` (+ LayerNorm).
- **12 bidirectional transformer encoder blocks:**
  - Pre-LayerNorm → Multi-head self-attention (`8` heads, `d_head = 32`, `F.scaled_dot_product_attention`, `is_causal=False`, padded-asset key mask) **across the day's ~130 asset tokens**.
  - Pre-LayerNorm → 4d (`1024`) **ReLU** FFN (`Kaiming-normal` fan_in init; PyTorch default on attention projections), dropout `0.1`.
- **Shared scalar head:** `LayerNorm(256) → Linear(256, 1)` producing raw score `s_i` per asset token.
- **Target & Loss:** Huber/MSE regression on the triple-barrier excess-return target (`labels.meta_target` = excess return / $\sigma\sqrt{h}$, strictly `< holdout.start` and `known_at <= asof`), or rank-weighted Huber; **isotonic calibration** fit on the held-out `cal` slice (rows with `label != 0`, `y = (label == +1)` per D-059) maps `s → c = calibrated P(up | barrier hit)` in `[0, 1]`.

### 3.4 Stacking Rules & Experiments (Q7)
- **Hard rule:** Every vote feature during training MUST come from `model_votes` with `kind = 'oof'` generated strictly inside walk-forward folds with purge + embargo. In-sample votes are forbidden.
- **EXP-002 (ablation):** drop each vote model (`mlp`, `cnn1`, `transformer`, `cnn2`, `polymarket`) in turn; retain only vote models that lower meta OOS log loss.
- **EXP-003 (compact inputs):** compare meta trained on votes + regime only vs the full input set.

---

## 4. Phase 10b — Market Transformer (`market_transformer` slot)

### 4.1 Contract & Placement (Q8)
- **Slot:** `market_transformer`, `gpu: 0` (RTX 5070, 12 GB), `seeds: 1`, `calibration: none`.
- **Role:** Called by the executor (`execution/orders.py` / `execution/cycle.py`) for each proposed order `(asset_id, side, qty)` already approved by the rules engine. Outputs the **limit price** `last_price * (1 + pred_pct_move)` for the target fill-rate quantile (e.g. `q70`), replacing the static `q70` ATR rule once promoted via **EXP-009**.
- Never creates, cancels, or resizes orders; the rules engine remains the sole order generator.

### 4.2 Inputs & Crypto L2 Recorder (Q9)
Per evaluated order `(asset, side)` at decision/placement time:
1. **Asset & market context:** raw numeric features, LLM-adjusted features ($\Delta$), recent LLM digest words/events, recent intraday/daily OHLCV bars, order `side` embedding (`buy`/`sell`), and normalized order size (`notional / ADV`).
2. **Microstructure / order book:**
   - **Equities/ETFs:** free Alpaca IEX top-of-book quote (`bid`, `ask`, `spread_bps`, `bid_size`, `ask_size`, `quote_imbalance = (bid_sz - ask_sz) / (bid_sz + ask_sz)`).
   - **Crypto:** top-of-book quote + **L2 orderbook depth features** (multi-level bid/ask depth, weighted mid, book slope, depth imbalance at top 5/10 levels) once recorded history exists (`l2_available = 0/1`).
- **Lightweight Crypto L2 Collector (`collect/crypto_l2.py`):** subscribes/snapshots Alpaca's free crypto L2 orderbook for the active crypto pool on a fixed cadence (config key `collect.crypto_l2.every_min`), writing append-only snapshots into `raw_crypto_l2` with `released_at = snapshot_ts`.

### 4.3 Architecture, Outputs & Loss (Q10, Q11)
- **6 transformer layers, 16 heads, `d = 512`** (`d_head = 32`, ~19M params), pre-LayerNorm, ReLU FFN (Kaiming-normal init; PyTorch default on attention projections), `F.scaled_dot_product_attention`.
- **Heads:**
  - **Quantile price head:** `Linear(512, len(quantiles))` predicting `% move` quantiles `q10, q20, ..., q90` (`9` outputs) from last price to the next session's favorable extreme (`(low - ref) / ref` for buys, `(high - ref) / ref` for sells), trained with **pinball (quantile) loss** + monotonic non-crossing penalty (or sorted quantiles at inference).
  - **Auxiliary `buy/sell` head:** `Linear(512, 2)` trained with cross-entropy as a directional sanity check (logged alongside the limit price; never overrides the rules engine's side).

### 4.4 Training Data & Promotion Gate (Q12, EXP-009)
- **Stage 1 (historical bars, 2016–pre-holdout):** train on historical bars back to 2016 using next-session favorable extreme `% move` targets (strictly walk-forward `< holdout.start`).
- **Stage 2 (paper fills fine-tuning):** once **$\ge 300$ paper fills** accumulate, incorporate measured execution outcomes (noting **D-011**: paper fills have no slippage model and ~10% random partials, so live fills are optimistic and must be cross-checked against historical bar-touch fills).
- **Promotion gate (`EXP-009`):** activate over the `q70` rule **only if** fill rate stays within **$\pm 5\%$** of target **and** measured slippage (bps) is strictly lower than `q70`.

---

## 5. DB (Migration 017)
- `raw_crypto_l2` (`asset_id bigint REFERENCES assets, ts timestamptz, bids jsonb, asks jsonb, spread_bps double precision, imbalance double precision, released_at timestamptz NOT NULL, ingested_at timestamptz NOT NULL DEFAULT now(), PRIMARY KEY (asset_id, ts)`) — append-only with `qt_block_mutation` triggers, TimescaleDB hypertable with compression.
- `meta_scores` and `model_registry` (already in migration 013) store 10a outputs unchanged.

---

## 6. Config (`configs/models.yaml` + `configs/collect.yaml`)
- **`configs/models.yaml` (`meta:` and `market_transformer:` blocks):**
  - `meta`: `layers: 12`, `heads: 8`, `d: 256`, `activation: relu`, `huber_delta: 0.5`, `include_regime: true`, `include_portfolio_weight: true`, `screened_only_equities: true`, `crypto_bypass_screen: true`.
  - `market_transformer`: `layers: 6`, `heads: 16`, `d: 512`, `activation: relu`, `quantiles: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]`, `target_quantile: 0.7`, `aux_side_weight: 0.1`, `min_paper_fills: 300`, `fill_rate_tol: 0.05`.
- **`configs/collect.yaml` (`crypto_l2:` block):**
  - `enabled: true`, `every_min: 15`, `depth_levels: 10`, `symbols: [BTC, ETH, SOL]` (or active crypto pool).

---

## 7. Module layout
`collect/crypto_l2.py` · `models/meta/{__init__,data,model,job}.py` · `models/market_transformer/{__init__,data,model,job}.py` · `db/migrations/017_crypto_l2.sql` · `tests/test_meta_*.py` · `tests/test_market_transformer_*.py`.

---

## 8. Tests & Acceptance Criteria
- **10a Meta Learner:**
  - Cross-asset self-attention invariance to asset permutation; variable asset count (equities + ETFs + crypto); padded-asset mask test (changing padded rows produces zero change in valid asset scores).
  - Strict OOF stacking leak test: fails if any in-sample or future `model_votes` row enters training.
  - Isotonic calibration `s → c` stays monotonic in `[0, 1]` and matches `meta_scores` contract bit-for-bit with `slots.run_chain`.
  - **Exit gate:** beats both **EXP-001b** (Sharpe `0.69` after 1× costs) and the **best single Phase 9 vote model** OOS; **EXP-002** & **EXP-003** logged.
- **10b Market Transformer:**
  - Shapes & pinball loss check on `(q10..q90)` quantiles + auxiliary `buy/sell` CE head; limit price sanity (never crosses negative/zero price; falls back cleanly to `q70` on failure/NO TRADE).
  - Crypto L2 append-only trigger & PIT `released_at <= T` test.
  - **Exit gate (`EXP-009`):** replaces `q70` only when fill rate is within $\pm 5\%$ of target and measured slippage is strictly lower.

---

## 9. Build order
1. **Migration 017 + `collect/crypto_l2.py`:** start lightweight crypto L2 recording early (optional during Phase 9 so depth history accrues).
2. **10a Meta Learner (`models/meta/`):** OOF dataset builder, 12L cross-asset transformer, isotonic calibration, walk-forward eval + **EXP-002** / **EXP-003**, wire into `slots.run_chain` replacing `stub_meta@1`.
3. **10b Market Transformer (`models/market_transformer/`):** bar-based quantile dataset + 6L/16H/512d model, executor integration replacing `q70`, **EXP-009** evaluation & promotion gate.
4. **Verify pass + Phase 10 exit gate:** full `pytest` + `ruff`, paper cycle running with real models across every active slot.
