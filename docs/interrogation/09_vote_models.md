# Questioning: Phase 9 · Vote models (9a MLP + CNN #1, 9b Transformer + CNN #2, 9c transform experiments)

> Ask Dom **one question at a time**. Record each answer under the question as `**A:**`. When every question is answered, write `docs/components/09_vote_models.md`, covering interfaces, config keys, tests and acceptance criteria.
> Sources: `docs/spec/model_descriptions_v1.md` (Transformer, MLP, CNN #1, CNN #2, data transforms), spec "Model contracts", `docs/plan/MODEL_PLAN.md` §6.
> The vote format (3-class vs binary) and every "General" rule are settled once in Phase 7 and apply here.

## 9a · MLP
1. **Inputs:** "all number related data from the LLM and not" = raw z-scored features **and** LLM-adjusted features (raw + Δ), for the last 5 trading days, flattened, plus an asset-class flag. One model for stocks and crypto, as in the spec?
   **A:** Yes — flatten all raw z-scored features and LLM-adjusted features (raw + Δ, plus `news_shock`, `news_available`, and equity/crypto market flag) over the last 5 trading days directly into one raw flat input vector (no token projection/embedding step; ~720k floats), using one shared model for both equity and crypto. Stream micro-batches from the fp16 memmap so CPU RAM stays inside `ram_cap_gb` (~3 GB VRAM for weights/AdamW on `cuda:1`).
2. **Shape:** "embed dim 256, 6 layers" read as an input projection to 256, then 6 hidden layers of width 256. Each layer is Linear → LayerNorm → tanh → dropout, with Xavier-normal init, then the vote head. Correct?
   **A:** Yes — `Linear(in_dim, 256) → LayerNorm → tanh → dropout` followed by 6 hidden layers of width 256 (`Linear → LayerNorm → tanh → dropout` each), Xavier-normal init, no skip connections, then the 3-class vote head.

## 9a · CNN #1
3. **Inputs:** "all of the price data from the LLM" means which? (A) only the LLM-adjusted **price** features (returns, vol, trend), or (B) every adjusted numeric feature? The table is features on rows × days on columns. How many days (spec: 64)?
   **A:** (B) Every LLM-adjusted numeric feature (price, fundamentals, cross-section, market vector, plus `news_shock` and `news_available`) across all tracked assets + market rows × **64 days** on columns, with a market flag — one shared model for equity and crypto (sticking with spec).
4. **Blocks:** 4 × (conv → activation → pool). The conv-layer activation isn't specified (sigmoid is only on the vote head). ReLU? Kernel sizes? Where does LayerNorm go (after each conv, or before the head)?
   **A:** **GELU** activation, 3×3 conv (padding 1) + 2×2 pool across `[32, 64, 128, 256]` channels, with **LayerNorm after each conv** (`conv → LayerNorm → GELU → pool`). Xavier-normal init.
5. **Spatial pyramid pooling:** research says SPP's purpose is variable input sizes, and this table has a fixed size, so it adds little over global pooling. Keep SPP as written (with levels 1×1, 2×2, 4×4?), or make it an EXP against global pooling?
   **A:** (A) Keep **SPP (`1×1, 2×2, 4×4`)** as the baseline per spec, and test global pooling as **EXP-013**.
6. **Row order and 2D vs 1D:** keep EXP-005 (feature-family order vs correlation clustering; 2D convs vs 1D over time)?
   **A:** Yes — baseline uses 2D `3×3` convolutions with rows ordered by feature family; correlation-clustered row order and 1D-over-time fallback stay queued as **EXP-005**.

## 9b · Transformer
7. **Inputs:** "number related data including the raw data collection and the LLM output for words and numbers" means raw features, adjusted features, and keyword tokens from the closed n-gram vocabulary (LLM keywords). Use the spec's token design: one token per feature, made by projecting its 64-day series, plus keyword tokens and a type embedding? How many keyword tokens per asset-day (top-K)? Linear projection or a small 1D conv for each series?
   **A:** Yes — one token per feature (from its **64-day raw + LLM-adjusted series** via a small **1D conv** projection to `d = 256`, covering market + benchmark + cross-sectional features) **plus ALL LLM word output** from the day's `article_digest` rows (no top-K cutoff: all closed-vocab keywords emitted that day plus each digest's event type, sentiment, and mentioned tickers) **+** token-type and market embeddings.
8. **"Sigmoid activation function":** do you mean (A) sigmoid inside the FFN blocks in place of GELU, or (B) sigmoid only on the vote output?
   **A:** (B) — **GELU** inside the FFN blocks, with Phase 7's 3-class softmax on the vote head.
9. **Size + attention:** 8 layers, 4 heads (head dim 64), d = 256. Flash attention through `F.scaled_dot_product_attention` on CUDA (SDPA's math path on MPS). Attention residual as decided in Phase 8 Q12. OK?
   **A:** Yes — 8 layers, 4 heads (`d_head = 64`), `d = 256`, SDPA (Flash on CUDA, math on MPS), Kaiming-normal FFN + default attention init, standard residuals by default (`attn_residuals: true` behind the EXP-012 flag).

## 9b · CNN #2
10. **Table:** stocks on rows (sorted by sector so neighbours are related) × **keyword pairs** on columns. Are "keyword pairs" the 2-grams of the closed vocabulary, or pairs of keywords that co-occur in the same article? What goes in each cell: count, sentiment-weighted count, tf-idf? One channel or several (the spec had 5)? One day, or a window of days?
    **A:** Closed-vocab n-grams / keyword pairs built point-in-time on the training fold from the articles and LLM digest outputs (bounded top-K columns); **5 channels** (`count`, `sentiment-weighted count`, `TF-IDF`, `max |sentiment|`, `recency weight`); over a **5-day rolling window**.
11. **Blocks / SPP / LayerNorm:** the same questions as CNN #1 (Q4, Q5). It stays fully convolutional over rows, so each stock gets its own vote. Correct?
    **A:** Matches CNN #1: `4 × (3×3 conv → LayerNorm → GELU → 2×2 pool)`, Xavier-normal init, and **SPP (`1×1, 2×2, 4×4`)** pooling into a **market-level** 3-class softmax vote head per Phase 7 (D-068) rather than per-stock votes (global pooling in EXP-013).
12. **Crypto:** CNN #2 covers stocks only, per your table. Do coins get a vote from it, or does the meta learner see "missing" for them?
    **A:** (B) Append the tracked **crypto rows as a block below the equity sectors** (with a market flag) so `cnn2` produces both `equity` and `crypto` votes from the same `(assets × keyword-pairs)` table.

## Shared
13. **Training start:** MLP and CNN #1 train now on 10+ years with Δ = 0 and `news_available = 0`. Transformer and CNN #2 wait for 6+ months of filtered news. Only news-available folds count for them. Confirm.
    **A:** Confirmed — 9a (MLP + CNN #1) trains now on 10+ years of history (with Δ = 0, `news_available = 0`), while 9b (Transformer + CNN #2) waits for 6+ months of live filtered news (only news-available folds count).
14. **Keep rule:** keep each model only if its out-of-sample IC beats the baseline (EXP-001), and the EXP-002 ablation still decides what the meta learner keeps. Confirm.
    **A:** Confirmed — keep each vote model only if OOS IC beats **EXP-001b**, and **EXP-002** ablation governs what the Meta Learner keeps.

## 9d · Polymarket vote model (added by Dom, S13, D-057)
Dom: add a vote model to the tree that ingests political Polymarket charts (market-implied probability
over time) alongside the other numeric data, and votes like the other models. Questions for the Phase 9
session:
1. Which markets: a fixed list (elections, Fed/policy, tariffs, shutdowns), a tag filter (`politics`), or
   markets chosen by volume? How are expiring markets rolled into a continuous series?
   **A:** (B) Fixed curated macro/policy buckets (elections, Fed/FOMC, tariffs/trade, fiscal/shutdowns, configured in YAML); each bucket tracks the nearest active contract by expiry and rolls continuously via day-over-day $\Delta p$ to avoid contract-switch jumps.
2. Mapping to assets: one market-level vote for all assets, per sector, or per asset via an exposure map?
   **A:** Follows the Phase 7 vote contract (D-068): outputs market-level `equity` (SPY) and `crypto` (BTC) 3-class votes into `model_votes`, leaving per-asset/sector weighting to the Meta Learner in Phase 10.
3. Inputs: probability level, changes over 1/5/20 days, volume, plus which numeric features?
   **A:** Per macro bucket: probability `p`, continuous `1/5/20`-day probability changes, log volume, and availability/staleness flag over a 5-day window, paired with **(B) all numeric features** (market + cross-section + all tracked assets, raw + LLM-adjusted) plus a market flag.
4. Architecture: an MLP/CNN on the shared trainer like 9a, or its own?
   **A:** (B) Exact **9a MLP clone** on the shared trainer (`Linear(in_dim, 256) → 6 × (256 → LayerNorm → tanh → dropout)`, Xavier-normal, 3 seeds, temperature calibration on `gpu: 1`), concatenating the Polymarket bucket features directly into the flat vector.
5. History: when must the collector start so that enough history exists by Phase 9 (cf. 9b's 6+ months
   of news)? Recommend adding the collector in Phase 7 (pipeline completion) if the API can't backfill.
   **A:** (A) Start the Polymarket collector at the start of Phase 9 (probing Gamma/CLOB history depth first) and gate `polymarket` training on **6+ months of coverage** (matching 9b). Keep `stub_polymarket@1` until then if backfill is shorter.
6. PIT: a probability's `released_at` is its timestamp. Can resolved markets be backfilled honestly?
   **A:** Yes — every CLOB price tick gets `released_at = tick_ts`, contracts enter a macro bucket at `T` only when `created_at <= T < resolved_at` (no hindsight), and if older resolved markets have pruned/missing ticks on the API, ingest only markets with real timestamped ticks (never interpolate or reconstruct missing history).

 (your list, run on the 9a/9b models)
15. **Which to run, and in what order?** Research ranking:
   - **Test first:** quantile/rank-gauss and multi-frequency periodic encodings (the defensible form of your circle idea; a full circle makes the 0th and 100th percentiles neighbours); ratio and anchor scaling (S&P vs NQ, GDP-anchored, vintage-correct); soft per-regime normalization; OHLC chart images (Jiang, Kelly & Xiu 2023) as an extra view.
   - **Cheap look:** GAF/MTF/recurrence images; spectrograms of returns.
   - **Fibonacci:** only as a falsification test against equally spaced placebo levels.
   - **Likely dead ends:** colour-splotch canvas (no locality); sonification into a pretrained audio encoder.
   Run all of them as pre-registered EXPs, or drop the dead ends?
   **A:** Run **all** of them (all four tiers, including color-splotch canvas and frequency sonification) as pre-registered EXPs, in the research-ranked order.
16. **"At data collection time":** each transform is computed in the feature layer as a new feature version, fit on the training fold only, and never written into raw tables. OK?
    **A:** Confirmed — each transform lives in the feature layer (`qt/features/transforms.py`) as a new feature version, fit on the training fold only with a no-lookahead test, never written into raw tables.
