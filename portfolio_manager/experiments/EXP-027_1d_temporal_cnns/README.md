# EXP-027 — 1D Temporal Residual CNNs (`vote_cnn1@6`, `vote_cnn2@5/@6`) & 4-Vote `meta_learner@8`

**Date:** 2026-12-13  
**Decision:** `D-095`  
**Holdout guard:** Strictly pre-holdout (`< 2025-12-01`, 20 walk-forward folds, `n = 3,028` for votes; 19 non-empty post-2021 folds, `n = 790,621` tokens for meta).

## 1. Root Causes Diagnosed

### Why `vote_cnn1@5` failed (`-0.0411` IC)
1. **40.6% constant rows:** `410 / 1,010` rows were `xs_rank` and `xs_sector_rank` cross-sectional averages (mathematically constant ~0.5 across every day), polluting `GroupNorm(1, C)`.
2. **Arbitrary vertical 2D convs:** `3×3` convolutions convolved across alphabetically sorted unrelated features.
3. **SPP head parameter trap:** `5.51M / 7.07M` (`78%`) parameters sat in a single `Linear(10752, 512)` SPP head over ~1,000 samples/fold.
4. **Per-lag pixel scaling & constant LR:** `(1, H, 32)` scaling + constant `lr=1e-3` caused rapid memorization.

### Why `vote_cnn2@4` had 0% equity density (`-0.0509` IC)
1. **Empty digest tickers:** `articles` already had `100%` tickers (`72,320/72,320` `edgar_8k`, `50,159/50,159` `crypto_archive`), but `llm_news@2`'s `article_digest.tickers` had `0 / 64,646` tickers for `edgar_8k`.
2. **Boilerplate keywords:** Digest keywords were dominated by 38 SEC cover-page phrases (`"the exchange act"`, `"1934"`, `"of the"`) and 63 English stopwords.

## 2. Changes Implemented
- **`vote_cnn1` (`cnn1.py`, `job.py`, `config.py`, `models.yaml`):**
  - Added `temporal_1d: true` (`conv_dim: 1`) 1D Temporal Residual CNN (`1×1` feature-mixing stem + 4 dilated `_TemporalResBlock1d` stages `[128, 256, 256, 512]` with dilations `[1, 2, 1, 1]` + global `avg+max` pool, ~2.82M params).
  - Added `drop_constant_families: [xs_rank, xs_sector_rank]`, `scaler_mode: per_row` (Welford `(1, H, 1)`), and per-step linear warmup + cosine LR decay (`warmup_frac: 0.1`, `lr: 3e-4`, `dropout: 0.3`, `weight_decay: 5e-2`).
- **`vote_cnn2` (`news_keywords.py`, `cnn2.py`, `job.py`, `config.py`, `models.yaml`):**
  - Merged `articles.tickers ∪ article_digest.tickers` and built deterministic `extract_article_keywords` (strips SEC 8-K cover pages/signatures + stopwords; emits 8-K item codes, `event_*` tags, financial/crypto unigrams + bigrams).
  - Raised 2D equity grid density from `0.0000%` to `0.7479%` and crypto density `46×` (`0.84% → 7.27%`).
  - Added `Cnn2Temporal1dDataset` (`3*K` daily keyword channels + sector stats + `adj_market` context, `W=16`) and 1D Temporal Residual CNN mode (`vote_cnn2@6`).
  - Fixed Docker `/dev/shm` `DiskFull` during dual-GPU `_load_raw_digests` via `SET max_parallel_workers_per_gather = 0` + Python sort.
- **`meta_learner` (`models.yaml`):**
  - Updated `drop_vote_slots: [cnn2]` to include `vote_cnn1@6` alongside `vote_mlp@4`, `vote_polymarket@4`, and `vote_transformer@4` (`meta_learner@8`).

## 3. Results

### Vote Models (20 folds, `n = 3,028`, `labels.version = 2`, prior LL `1.0751` / eq `1.0833`)

| Model | Architecture | Overall IC | Equity IC | Crypto IC | Log Loss | Eq LL | ECE | Dir Acc | Runtime |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `vote_cnn1@5` (baseline) | 2D Split + SPP | `-0.0411` | `-0.0823` | `-0.0099` | `1.0938` | — | — | — | — |
| **`vote_cnn1@6`** | **1D Temporal ResNet** | **`+0.0360`** | **`+0.0376`** | **`+0.0387`** | `1.0765` | **`1.0778`** | `0.0284` (`0.0143` eq) | `52.1%` (`53.8%` eq) | `30m 06s` (5070) |
| `vote_cnn2@4` (baseline) | 2D (0% eq density) | `-0.0509` | — | — | — | — | — | — | — |
| `vote_cnn2@5` | 2D Split, clean kw | `-0.0441` | `-0.0337` | `-0.0476` | `1.0980` | — | `0.0501` (`0.0134` eq) | — | `2h 50m` (dual GPU) |
| `vote_cnn2@6` | 1D Temporal ResNet | `-0.0345` | `-0.0276` | `-0.0424` | `1.0941` | `1.0876` | `0.0227` (eq) | `49.5%` (cr) | `28m 12s` (5070) |

### Meta Learner (19 non-empty folds, `n = 790,621` tokens, `--compact`)

| Model | Vote Slots Included | Spearman IC | Log Loss | Brier | Huber Loss | Runtime |
|---|---|---:|---:|---:|---:|---:|
| **`meta_learner@7`** (active) | `mlp@4`, `polymarket@4`, `transformer@4` | **`+0.0102`** | `0.7077` | `0.2553` | **`0.2846`** | — |
| `meta_learner@8` (registered) | `mlp@4`, `polymarket@4`, `transformer@4`, `cnn1@6` | `+0.0005` | **`0.7042`** | **`0.2546`** | `0.2864` | `12m 34s` (5070) |

## 4. Verdict
- **RETAIN & ACTIVATE `vote_cnn1@6`:** Activated off `stub_cnn1@1` (bringing live trained models to **8 / 10**, with **4 / 5 vote slots positive IC**).
- **KEEP `stub_cnn2@1`:** Controlled A/B with the exact same 1D Temporal ResNet shows sparse per-keyword 8-K count channels add noise at index level (`-0.0345` vs `+0.0360`), while `vote_transformer@4` already captures market-level news (`+0.0859` eq IC).
- **KEEP `meta_learner@7` active (pending Dom's call):** `@8` improves calibrated log loss (`0.7042` vs `0.7077`) and Brier (`0.2546` vs `0.2553`), but drops cross-sectional Spearman IC (`+0.0005` vs `+0.0102`).
