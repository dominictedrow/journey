# EXP-024 — Full-System Upgrade: Stage A vs. Stage B Benchmark (D-093)

- **Date:** 2026-12-10
- **Hardware:** Windows · 32 GB RAM · `cuda:0` RTX 5070 (12 GB, 48 SMs) + `cuda:1` RTX 5060 (8 GB, 30 SMs)
- **Holdout Guard:** Strictly pre-holdout (`released_at < 2025-12-01` and `known_at < 2025-12-01`); sealed holdout untouched.

## Summary of Architectural Upgrades (Stage B)
1. **Dual-GPU Windows Infrastructure (B1):** `PinnedStagingPool` + async copy streams (`comm.py`), atomic NTFS/POSIX `FoldWorkQueue` (`--gpus 0,1` in `votes/job.py` and `meta/job.py`), `ArticleParallelExperts`, `AsymmetricColumnParallelLinear`.
2. **2-Expert Article-Level MoE `llm_news@2` (B2):** 1-pass text-only `DigestExpert` pair — Stock/EDGAR/Macro expert on `cuda:0` (`53,274` train / `9,417` val, `best_val=2.6312`, `sent_acc=23.8%`, `ev_acc=100.0%`) and Crypto expert on `cuda:1` (`29,779` train / `5,271` val, `best_val=3.5850`, `sent_acc=20.9%`, `ev_acc=78.9%`). Dual-GPU backfilled **114,805** pre-holdout `article_digest` rows in 7m 37s.
3. **Standalone `delta_mlp@1` Slot (B3):** Decoupled per-asset factorized MLP between `llm` and `VOTE_SLOTS` in `slots.py:run_chain` (`98,876` train / `15,761` val, `best_val_loss=0.018847`). Backfilled `data/vote_panel/` (`adj_asset.npy`, `adj_market.npy`, `news_meta.npy`) across **3,622** days (**2,808** with news, **114,805** articles) in 6m 23s.
4. **`vote_cnn1` 2× Scale + Loss Fix (B4):** `channels: [64, 128, 256, 512]` (7.06M params), `silu` activation, `sqrt_balanced` class weighting, `focal_gamma: 1.5`, `directional_loss_weight: 0.25`, `micro_batch: 32`. Set `compile: "off"` for variable-shape `transformer`/`cnn2` to avoid PyTorch Inductor bugs.

## Complete Stage A vs. Stage B Scorecard (Pre-Holdout `< 2025-12-01`)

| Slot | Stage A Baseline | Stage B Upgrade | Delta / Verdict |
|---|---|---|---|
| `llm_news` | `@1` (EDGAR 2-pass) | **`@2` (2-expert MoE)** | Dedicated Crypto expert (`20.9%` 21-bin sent acc vs 4.8% random), 1-pass text-only |
| `delta_mlp` | *(none)* | **`@1` (`val=0.018847`)** | Populated 2,808 news days of real `adj_*` into `vote_panel` |
| `vote_mlp` | `@2`: LL `0.6588`, Brier `0.3581`, ECE `0.0735`, dir `53.1%`, IC `+0.0384` (eq `+0.0171`, cr `+0.0475`) | **`@3`**: LL `0.6918`, Brier `0.3802`, ECE `0.0742`, dir **`55.4%`** (eq **`65.2%`**), IC **`+0.0495`** (eq **`+0.0855`**, cr `+0.0279`) | **+29% overall IC, 5× equity IC, 65.2% eq dir acc** |
| `vote_polymarket` | `@2`: LL `0.7329`, Brier `0.4060`, ECE `0.1152`, dir `51.7%`, IC `+0.0437` (eq `+0.0184`, cr `+0.0496`) | **`@3`**: LL `0.7361`, Brier `0.4063`, ECE `0.1211`, dir **`53.9%`** (cr `56.0%`), IC **`+0.0771`** (eq **`+0.0492`**, cr **`+0.0950`**) | **+76% overall IC, 2.7× eq IC, ~2× cr IC** |
| `vote_cnn1` | `@2`: LL `0.7861`, Brier `0.4288`, ECE `0.1243`, dir `46.9%`, IC `-0.0451` (eq `-0.0615`, cr `-0.0277`) | **`@3`**: LL **`0.6914`**, Brier **`0.3604`**, ECE **`0.0699`**, dir `43.0%`, IC **`-0.0343`** (eq `-0.0875`, cr **`+0.0009`**) | **−0.0947 LL, −0.0684 Brier, −44% ECE** |
| `vote_transformer` | `@1`: LL `0.5876`, Brier `0.2969`, ECE `0.0260`, dir `44.8%`, IC `-0.0709` (93m, 1 GPU) | **`@2`**: LL **`0.5860`**, Brier `0.2969`, ECE **`0.0237`** (eq `0.0103`), dir `44.8%` (eq `52.0%`), IC **`-0.0581`** (63m, 2 GPUs) | **Best LL/ECE/IC + 1.5× faster** |
| `vote_cnn2` | **`@1`**: LL `0.5906`, Brier `0.3017`, ECE `0.0235`, dir **`55.6%`**, IC **`-0.0160`** | `@2`: LL `0.5907`, Brier `0.3021`, ECE `0.0271` (eq `0.0107`), dir `52.7%`, IC `-0.0339` | Roughly flat; `@1` slightly stronger on IC/dir acc |
| `meta_learner` | `@4`: Huber `0.2846`, IC `-0.0056`, LL `0.8516`, Brier `0.2872` (7m 34s, 1 GPU) | **`@5`**: Huber **`0.2838`**, IC **`-0.0052`**, LL **`0.7644`**, Brier **`0.2753`** (6m 18s, 2 GPUs) | **Improved on all 4 metrics (−0.0872 LL!)** |
| `market_transformer` | `@3`: pinball **`0.0044`**, fill **`70.7%`** (target `70% ± 5%`), slip **`-53.5 bps`** vs `q70` `-121.6 bps` | *(unchanged)* | Ready once `min_paper_fills: 300` accrues |
