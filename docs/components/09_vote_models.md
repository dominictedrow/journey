# Component 09: Vote models (9a MLP + CNN #1, 9b Transformer + CNN #2, 9c transforms, 9d Polymarket)

> Build spec from `docs/interrogation/09_vote_models.md` (Q1–Q16 + 9d Q1–Q6, answered by Dom 2026-12-03) and D-083.
> Sources: `docs/spec/model_descriptions_v1.md` (MLP, CNN #1, Transformer, CNN #2, data transforms), `docs/components/07_model_scaffolding.md` (D-068), `docs/plan/MODEL_PLAN.md` §6.
> Where this doc and `model_descriptions_v1.md` disagree, Phase 7 (D-068), this doc, and D-083 win.
> **Nothing here is built before the Phase 8 exit gate passes** (except probing/documentation).

## 1. Purpose
Replace the five vote stubs (`mlp`, `cnn1`, `cnn2`, `transformer`, `polymarket`) from Phase 7 with trained models running on the shared trainer (`models/train/`).
Every vote model conforms to the Phase 7 market-level contract (`D-068`):
- Outputs **two market-level 3-class softmax votes per run**: `equity` (`SPY` vs cash) and `crypto` (`BTC/USD` vs cash), written to `model_votes` (`kind = 'live'` or `'oof'`), with passed-on vote $v = P(\text{up}) / (P(\text{up}) + P(\text{down}))$ (`0.5` if denominator $\le 0$).
- Trains on walk-forward folds with purge + embargo (never random splits, strictly `< holdout.start` under D-063), 3 seeds averaged, early stopping on validation log loss, and temperature calibration on the held-out `cal` slice.

## 2. Answers that refine the spec (D-083)
| Topic | Spec said | Now |
|---|---|---|
| Vote outputs (D-068) | Per asset or "bullish/bearish" | Market-level 3-class softmax for `equity` (`SPY`) and `crypto` (`BTC/USD`); **sigmoid** on the vote head is replaced by 3-class softmax + CE |
| 9a MLP inputs (Q1–Q2) | Flattened numeric + embedding dim 256, 6 layers | Raw flat input vector over 5 trading days (all raw z-scored + LLM-adjusted features + `news_shock`, `news_available`, market flag; no token projection layer; ~720k floats, streamed in micro-batches from the fp16 memmap); `Linear(in_dim, 256) → 6 × (Linear 256 → LayerNorm → tanh → dropout)`, Xavier-normal, no skip connections |
| 9a CNN #1 (Q3–Q6) | "Price data from LLM", unspecified conv activation | **(B)** Every LLM-adjusted numeric feature across tracked assets + market rows × 64 days; `4 × (3×3 conv → LayerNorm → GELU → 2×2 pool)` `[32, 64, 128, 256]`; Xavier-normal; **SPP (`1×1, 2×2, 4×4`) baseline** (`global pooling` in EXP-013); feature-family row order + 2D conv baseline (`1D`/correlation clustering in EXP-005) |
| 9b Transformer (Q7–Q9) | Unclear word count, sigmoid activation | 64-day numeric series projected via small **1D conv** + **ALL** day `article_digest` word output (all closed-vocab keywords emitted that day + event type, sentiment, mentioned tickers — no top-K truncation) + type/market embeddings; **GELU** in FFN blocks; 8L × 4H (`d=256`), SDPA Flash/math, Kaiming FFN + default attn init, standard residual (`attn_residuals: true` in EXP-012) |
| 9b CNN #2 (Q10–Q12) | Stocks × keyword pairs, 5 channels, stocks only | PIT closed-vocab n-grams / keyword pairs from articles + LLM digests (bounded top-K columns); **5 channels** (`count`, `sentiment-weighted count`, `TF-IDF`, `max |sentiment|`, `recency`); **5-day rolling window**; `4 × (3×3 conv → LayerNorm → GELU → 2×2 pool)` + **SPP (`1×1, 2×2, 4×4`)**; **crypto block appended below equity sectors** with market flag so `cnn2` outputs both `equity` and `crypto` votes |
| 9c Data transforms (Q15–Q16) | Ranked wishlist | Run **all** tiers (including color-splotch canvas and frequency sonification) in ranked order as pre-registered EXPs in `features/transforms.py` (new feature versions, train-fold fit, no-lookahead test each) |
| 9d Polymarket (Q1–Q6) | Political prediction-market charts | Fixed curated macro/policy buckets (`elections`, `fed_policy`, `tariffs_trade`, `fiscal_shutdown`); bucket-continuous $\Delta p$ rolling across expiries; 5-day window of `[p, Δp_1d, Δp_5d, Δp_20d, log_vol, available]` concatenated with **all** numeric features into a **9a MLP clone**; collector starts at start of Phase 9; 6+ month PIT history gate |

---

## 3. Phase 9a — Numeric Vote Models (`mlp`, `cnn1`)
Train immediately on 10+ years of history (`Δ = 0` and `news_available = 0` prior to live filtered news). Shared slot defaults (`configs/models.yaml`): `gpu: 1` (RTX 5060, 8 GB VRAM) for `mlp` and `cnn1`, `seeds: 3`, `calibration: temperature`, `val_frac: 0.15`, `cal_frac: 0.10`.

### 3.1 `mlp` (`models/votes/mlp.py`)
- **Inputs (Q1):** Last `window_days: 5` trading days concatenated flat per `(day, market)`:
  - All tracked asset features + market vector: both raw and LLM-adjusted (`feature_version + 1000`, defaulting to raw with `Δ = 0` before news exists) plus `news_shock`, `news_catalyst`, `news_available`, and a 1-hot / scalar `market` flag (`equity = 0`, `crypto = 1`).
  - Missing values (`NaN`) replaced with `0.0` *after* fold-local standardization + concatenated validity mask (or standardized `0` post-z-score) so dead/unlisted assets stay deterministic without leaking future entries.
  - Because `in_dim` reaches ~720k floats, training matrices stay on disk as a shared `float16` memmap (`models/train/memmap.py`) and stream micro-batches directly so CPU RSS remains strictly `< resources.ram_cap_gb` (4 GB) and AdamW + weights (~3 GB) fit comfortably inside the RTX 5060's 8 GB VRAM.
- **Architecture (Q2):**
  - Input projection `Linear(in_dim, 256) → LayerNorm → tanh → dropout`.
  - **6 hidden blocks** of `Linear(256, 256) → LayerNorm → tanh → dropout` (no residual skip connections).
  - Initialization: `xavier_normal_` (`gain = tanh` for linear layers, zero bias).
  - Output head: `Linear(256, 3)` trained with cross-entropy on the 3-class `market_cash` label (`-1, 0, +1`), temperature-calibrated on `cal`.

### 3.2 `cnn1` (`models/votes/cnn1.py`)
- **Inputs (Q3):** 2D table of shape `(C=1 + 1, H=N_rows, W=64)` (adjusted numeric value channel + validity/mask channel, plus market flag conditioned via FiLM or extra channel/head conditioning) over the last `64` trading days:
  - Rows (`H`): every LLM-adjusted asset feature row ordered by **feature family** (returns, vol, trend, liquidity, market-link, mean-reversion, fundamentals, cross-section, news shock/catalyst) plus market vector rows.
  - Pre-news history uses raw values (`Δ = 0`, `news_available = 0`).
- **Architecture (Q4–Q6):**
  - **4 conv blocks** (`channels = [32, 64, 128, 256]`): `Conv2d(k=3, padding=1) → LayerNorm → GELU → MaxPool2d(2)`.
  - Note: apply `LayerNorm` cleanly over channel/spatial dimensions via channel-last permute or `GroupNorm(1, C)`-equivalent spatial LayerNorm `(C, H, W)` normalized over `[C]` per location so variable spatial sizes in the conv stack work cleanly.
  - Initialization: `xavier_normal_`.
  - **Spatial Pyramid Pooling (Q5):** levels `[1, 2, 4]` (`AdaptiveMaxPool2d(lvl)` flattened and concatenated) → `Linear(..., 256) → GELU → dropout → Linear(256, 3)`. Global pooling ablation is **EXP-013**.
  - Correlation-clustered row order + 1D-over-time conv variant stays **EXP-005**.

---

## 4. Phase 9b — News-Aware Vote Models (`transformer`, `cnn2`)
Gated on **6+ months of live filtered news** (`article_digest` + adjusted features); **only folds with `news_available = 1` count** for fitting/evaluating `transformer` and `cnn2`. Until then, `stub_transformer@1` and `stub_cnn2@1` stay active.

### 4.1 `transformer` (`models/votes/transformer.py`)
- **Placement:** `gpu: 0` (RTX 5070, 12 GB), `seeds: 3`, `calibration: temperature`.
- **Inputs (Q7):** Variable-length token sequence `[<cls>, numeric_series_tokens..., digest_word_tokens..., market_flag_token]`:
  - **Numeric tokens:** Each 64-day series `(raw, adjusted)` for market features + benchmark/universe features projected via a shared/per-feature **small 1D conv** (`Conv1d(2, d, kernel_size=5)` + adaptive pool → `d = 256`) + feature identity embedding + type embedding (`0 = numeric`).
  - **Word tokens:** **ALL** word output from that day's `article_digest` rows (no artificial top-K cap): every closed-vocab keyword emitted in the day's kept digests (with embedding from the shared vocab table), enriched by the emitting article's event-type embedding, quantized sentiment embedding, and mentioned-ticker indicator + type embedding (`1 = keyword`).
- **Architecture (Q8–Q9):**
  - 8 decoder/encoder transformer blocks, `d = 256`, `heads = 4` (`d_head = 64`), pre-LayerNorm, `F.scaled_dot_product_attention` (Flash on CUDA, math path on MPS).
  - FFN: 4d (`1024`) with **GELU** activation (Q8: "sigmoid" referred to output layer; Phase 7 locks 3-class softmax head).
  - Init: Kaiming normal (`fan_in`) on FFN/MLP linear layers; PyTorch default on QKV/output attention projections.
  - Residuals: standard by default; `attn_residuals: true` turns on Attention Residuals (**EXP-012**).
  - Readout from `<cls>` token → `LayerNorm → Linear(256, 3)`.

### 4.2 `cnn2` (`models/votes/cnn2.py`)
- **Placement:** `gpu: 0` (RTX 5070, 12 GB), `seeds: 3`, `calibration: temperature`.
- **Table layout (Q10, Q12):** Tensor `(C=5, H=N_assets, W=M_cols)` over a **5-day rolling window** (`asof - 5d .. asof`):
  - **Rows (`H`):** Equity universe sorted by GICS sector (`assets.gics_sector, ticker`), followed by a **crypto block** appended below the equity sectors + market-flag channel/indicator (`market` ∈ `{equity, crypto}`) so `cnn2` outputs both `equity` and `crypto` votes (Q12).
  - **Columns (`W`):** Bounded PIT closed-vocab n-grams / keyword pairs built strictly on the training fold from kept articles + `article_digest.keywords` (top-$M$ terms/pairs by train-fold chi² / frequency, frozen per version as a closed vocab artifact).
  - **5 channels:** `[article_count, sentiment_weighted_count, tfidf_sum, max_abs_sentiment, recency_weighted_count]`.
- **Architecture (Q11):**
  - Same stack as `cnn1`: `4 × (3×3 conv → LayerNorm → GELU → 2×2 pool)`, `channels = [32, 64, 128, 256]`, Xavier-normal init, **SPP (`1×1, 2×2, 4×4`)** pooling into a 3-class market-level softmax vote head (global pooling in **EXP-013**).

---

## 5. Phase 9c — Data Transform Experiments (`EXP-018`+)
Every transform from Dom's wishlist (`model_descriptions_v1.md`) runs as a pre-registered experiment in `src/qt/features/transforms.py` (using the Phase 7 transform hook), compared on OOS IC and meta log loss against the z-score baseline with deflated Sharpe / multiple-testing checks (`EXPERIMENTS.md`).
- **Rule (Q16):** Each transform writes to a **new feature version**, fits any parameters strictly on the **training fold only**, carries a **no-lookahead unit test**, and never touches raw tables.
- **Execution order (Q15 — run all four tiers):**
  1. **Tier 1 (Test first):** Quantile / rank-gauss + multi-frequency periodic encodings (`sin/cos(kπ·x)` half-circle / multi-freq, avoiding 0th=100th wrap-around); ratio & macro-anchor scaling (SPX/NDX, GDP-anchored with ALFRED vintages); soft per-regime normalization using filtered HMM probabilities; OHLC chart images as an extra visual view.
  2. **Tier 2 (Cheap look):** Gramian Angular Fields (GAF) / Markov Transition Fields (MTF) / recurrence plots; return STFT/CWT spectrograms.
  3. **Tier 3 (Falsification):** Fibonacci retracement levels compared directly against equally spaced placebo levels.
  4. **Tier 4 (Completeness check):** Color-splotch canvas fed to a visual encoder; frequency sonification fed to a pretrained audio encoder; plus Phase 9c text transforms from `08_news_models.md` §5 (Spanish back-translation via `opus-mt`, Mandarin, shuffled word order, letters-only).

---

## 6. Phase 9d — Polymarket Collector & Vote Model (`polymarket`)

### 6.1 Verified Free Data Source (`docs/plan/API_REGISTRY.md`)
Probed live on **2026-12-03**:
- **Gamma API (`https://gamma-api.polymarket.com/markets`):** free, no auth, returns both open (`closed=false`) and resolved (`closed=true`) markets with `createdAt`, `endDate`, `closedTime`, `volumeNum`, `volume24hr`, `clobTokenIds`, and event metadata.
- **CLOB Prices History (`https://clob.polymarket.com/prices-history?market=<yes_token_id>&interval=max&fidelity=1440`):** free, no auth, returns historical Unix-timestamped daily probability ticks `[{'t': unix_s, 'p': float}, ...]` even for **2024 resolved markets** (e.g., 2024 US Presidential Election markets return 307 daily ticks back to `2024-01-05 UTC`).

### 6.2 Collector & Macro Buckets (`collect/polymarket.py`)
- **Fixed curated buckets (Q1):** `elections`, `fed_policy`, `tariffs_trade`, `fiscal_shutdown` (rules/keywords/tags configured in `configs/collect.yaml` under `polymarket:`).
- **Bucket-continuous series (Q1, Q6):**
  - At decision time `T`, each bucket selects the active contract with **`created_at <= T < resolved_at`** and nearest expiry (ties broken by highest volume known at `T`).
  - Raw ticks carry `released_at = to_utc(tick_ts)` in append-only `raw_polymarket_ticks`. Never interpolate or fabricate ticks if a resolved market has missing history.
  - Derived bucket features (computed cleanly at `T` from ticks with `released_at <= T`): `poly_<bucket>_prob` (latest level $p \in [0, 1]$), `poly_<bucket>_dp_1d`, `poly_<bucket>_dp_5d`, `poly_<bucket>_dp_20d` (summed daily continuous $\Delta p$ strictly within the same contract on each step so contract rolls never create artificial jumps), `poly_<bucket>_log_vol`, and `poly_available` (`0/1`).
- **Collection timing & gate (Q5):** Start the collector (daily job + historical backfill) at the **start of Phase 9**. Keep `stub_polymarket@1` until **6+ months** of PIT bucket coverage accrue (if historical resolved backfill covers 6+ months cleanly without gaps, train right away after audit).

### 6.3 Model (`models/votes/polymarket.py`)
- **Placement & Contract (Q2, Q4):** Exact **9a MLP clone** on the shared trainer (`gpu: 1`, `seeds: 3`, `calibration: temperature`), outputting market-level `equity` and `crypto` 3-class votes into `model_votes`.
- **Inputs (Q3–Q4):** Concatenates the 5-day window of all Polymarket bucket features (`prob`, `dp_1d/5d/20d`, `log_vol`, `available`) directly with **all** numeric features (raw + LLM-adjusted + market flag) into the flat input vector.

---

## 7. DB (Migration 016)
- `polymarket_markets` (`market_id text PRIMARY KEY, question text, bucket text, yes_token_id text, created_at timestamptz, end_date timestamptz, resolved_at timestamptz, metadata jsonb`) — append-only or upsert metadata without mutating historical ticks.
- `raw_polymarket_ticks` (`yes_token_id text, ts timestamptz, prob double precision, volume double precision, released_at timestamptz, ingested_at timestamptz DEFAULT now(), PRIMARY KEY (yes_token_id, ts)`) — append-only with `qt_block_mutation` triggers, compressed hypertable like other raw series.
- `model_votes` and `model_registry` (already in migration 013) store all five vote slots unchanged.

---

## 8. Config (`configs/models.yaml` + `configs/collect.yaml`)
Additions for Phase 9:
- **`configs/models.yaml` (`votes:` block):**
  - `mlp`: `window_days: 5`, `hidden: 256`, `layers: 6`, `activation: tanh`, `init: xavier_normal`, `skip_connections: false`, `micro_batch: 16`.
  - `cnn1`: `window_days: 64`, `channels: [32, 64, 128, 256]`, `kernel: 3`, `pool: 2`, `activation: gelu`, `init: xavier_normal`, `spp_levels: [1, 2, 4]`, `use_spp: true`, `row_order: family`, `conv_dim: 2`.
  - `transformer`: `window_days: 64`, `layers: 8`, `heads: 4`, `d: 256`, `activation: gelu`, `conv_kernel: 5`, `attn_residuals: false`, `min_news_months: 6`.
  - `cnn2`: `window_days: 5`, `channels: [32, 64, 128, 256]`, `kernel: 3`, `pool: 2`, `activation: gelu`, `init: xavier_normal`, `spp_levels: [1, 2, 4]`, `use_spp: true`, `vocab_top_k: 500`, `include_crypto_rows: true`, `min_news_months: 6`.
  - `polymarket`: `window_days: 5`, `hidden: 256`, `layers: 6`, `activation: tanh`, `init: xavier_normal`, `min_months: 6`.
- **`configs/collect.yaml` (`polymarket:` block):**
  - `gamma_url`, `clob_url`, `buckets` mapping (`elections`, `fed_policy`, `tariffs_trade`, `fiscal_shutdown` with tag/keyword rules), `fidelity_min: 1440`, `min_volume_usd`.

---

## 9. Module layout
`collect/polymarket.py` · `features/transforms.py` (Phase 9c EXPs) · `features/polymarket.py` · `models/votes/{__init__,data,mlp,cnn1,transformer,cnn2,polymarket,job}.py` · `db/migrations/016_polymarket.sql` · `tests/test_vote_*.py`.

---

## 10. Tests & Acceptance Criteria
- **Shared contracts:**
  - All 5 models output `(equity, crypto)` 3-class calibrated probabilities summing to `1.0`, write `model_votes`, register cleanly with exact feature pins, and drop into `slots.run_chain`.
  - Out-of-fold predictions (`kind = 'oof'`) generated strictly per walk-forward fold (purge + embargo) with zero future leakage for Phase 10 Meta Learner training.
- **Model-specific unit tests:**
  - `mlp`: `in_dim → 256 → 6 × 256`, no skip connections, Xavier init check, fp16 memmap micro-batch forward + backward inside RAM guard.
  - `cnn1`: `(features × 64)` layout, `4 × (conv → LayerNorm → GELU → pool)` + SPP `(1, 2, 4)` output shapes & `global pooling` switch (`EXP-013`).
  - `transformer`: 1D conv projection + **all** day `article_digest` word tokens (variable length, no top-K truncation), GELU FFN, `attn_residuals` flag parity.
  - `cnn2`: sector-sorted equities + appended crypto block × PIT closed-vocab keyword pairs × 5 channels over 5 days; leak test proving vocab/columns see only train-fold articles.
  - `polymarket`: continuous $\Delta p$ test across a synthetic contract expiry roll (zero jump at roll boundary); strict `created_at <= T < resolved_at` PIT filter; no interpolation over missing ticks; append-only triggers on `raw_polymarket_ticks`.
  - `transforms`: per-transform no-lookahead test (`released_at > T` or test-fold mutation leaves train fit unchanged).

---

## 11. Build order & Exit Gate
1. **Migration 016 + Polymarket collector (`collect/polymarket.py`):** start daily + backfill ingestion immediately so history checks cleanly.
2. **9a (`mlp` + `cnn1`) + OOF harness:** build shared OOF vote writer + memmap dataset builder, train & evaluate `mlp` and `cnn1` on 10+ years, log OOS IC vs EXP-001b (`RETAIN` only if OOS IC beats bar).
3. **9d (`polymarket`):** inspect backfilled coverage; if $\ge 6$ months clean PIT history exists, train & log OOS IC; else leave `stub_polymarket@1` active while collector accrues history.
4. **9b (`transformer` + `cnn2`):** build & test architectures + synthetic/short-window smoke tests now; activate full live training once 6+ months of filtered news accrue.
5. **9c (data-transform EXPs):** implement & pre-register Tier 1–4 transforms in `EXPERIMENTS.md` in ranked order, run deflated Sharpe / OOS IC comparisons, keep only winners.
6. **Exit gate:** Every kept Phase 9 model beats EXP-001b OOS IC on walk-forward folds, writes clean OOF + live `model_votes`, and runs end-to-end inside `slots.run_chain` on paper.
