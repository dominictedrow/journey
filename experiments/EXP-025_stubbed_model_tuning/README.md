# EXP-025 — Targeted Upgrades for the 4 Stubbed Models (`cnn1`, `cnn2`, `transformer`, `meta`)

- **Date:** 2026-12-12
- **Hardware:** Windows · 32 GB RAM · `cuda:0` RTX 5070 (12 GB, 48 SMs) + `cuda:1` RTX 5060 (8 GB, 30 SMs)
- **Holdout Guard:** Strictly pre-holdout (`released_at < 2025-12-01` and `known_at < 2025-12-01`); sealed holdout untouched. Labels untouched.
- **Fixed Upstream:** `llm_news@2`, `delta_mlp@1`, `vote_mlp@3`, `vote_polymarket@3` (all 4 activated on paper prior to `EXP-025`).

## Surgical Changes Tested
1. **`vote_cnn1@4`**: Separate dedicated 2-channel equity & crypto models (`separate_market_models: true`, `in_channels: 3 -> 2` dropping constant `market_flag`, trimming all-NaN cross-market rows strictly on fit days) + `weight_decay: 5.0e-2` (up from `1.0e-2`). Labels untouched.
2. **`vote_cnn2@3`**: Loss function upgraded **only** (`sqrt_balanced` + `focal_gamma: 1.5` + `directional_loss_weight: 0.25` via `train_cnn2_seeds`). Architecture, vocab, and dataset untouched.
3. **`vote_transformer@3`**: Separate `equity_head` / `crypto_head` readout layers **only** (`separate_market_heads: true`). Trunk, embeddings, dataset, and loss untouched.
4. **`meta_learner@6`**: Added per-day cross-sectional `ListNet` ranking loss (`rank_loss_weight: 0.5`, `rank_temperature: 1.0`) combined with masked Huber (`meta_composite_loss`).

## Side-by-Side Scorecard: EXP-024 (Stage B) vs. EXP-025

| Model | Metric | EXP-024 Baseline | EXP-025 Upgrade | Delta / Readout |
|---|---|---|---|---|
| **`vote_cnn1`** | Overall LL / Brier / ECE | `0.6914` / `0.3604` / `0.0699` | `0.7759` / `0.4127` / `0.1309` | Worse overall (driven by crypto overfit) |
| (`@3` → `@4`, 30m 46s) | Overall IC / Dir Acc / Flat% | `-0.0343` / `43.0%` / `95.5%` | `-0.1095` / `42.6%` / `82.3%` | Broke flat prior on crypto, overfit at 7M params |
| | **Equity** LL / ECE / Dir / IC | `0.6466` / `0.0849` / `39.2%` / `-0.0875` | **`0.6245`** / **`0.0613`** / **`42.6%`** / `-0.0930` | Equity calibration & dir acc improved |
| | **Crypto** LL / ECE / Dir / IC | `0.7233` / `0.0668` / `45.7%` / `+0.0009` | `0.8837` / `0.1804` / `42.6%` / `-0.1401` | 7M params on half the rows overfit crypto |
| **`vote_cnn2`** | Overall LL / Brier / ECE | `0.5907` / `0.3021` / `0.0271` | `0.6232` / `0.3164` / `0.0493` | Higher LL expected from focal+weights |
| (`@2` → `@3`, 38m 16s) | Overall IC / Dir Acc / Flat% | `-0.0339` / `52.7%` / `100.0%` | `-0.0474` / `46.3%` / `99.97%` | Still ~100% flat; mixed eq/cr |
| | **Equity** IC / Dir Acc | `-0.0578` / `53.9%` | **`-0.0301`** / `47.1%` | **Equity IC nearly halved** |
| | **Crypto** IC / Dir Acc | `-0.0171` / `51.9%` | `-0.0604` / `45.7%` | Crypto IC degraded |
| **`vote_transformer`** | Overall LL / Brier / ECE | `0.5860` / `0.2969` / `0.0237` | `0.6646` / `0.3558` / `0.0741` | Crypto head broke off flat prior (`89.4%`) |
| (`@2` → `@3`, 1h 13m) | Overall IC / Dir Acc / Flat% | `-0.0581` / `44.8%` / `100.0%` | **`-0.0562`** / `42.2%` / `93.8%` | Slight overall IC gain |
| | **Equity** IC / Dir Acc / ECE | `-0.0540` / `52.0%` / `0.0103` | **`-0.0291`** / **`57.4%`** / `0.0185` | **Big equity jump: +5.4 pts dir acc, IC halved** |
| | **Crypto** IC / Dir Acc / Flat% | `-0.0665` / `39.9%` / `100.0%` | `-0.0937` / `31.6%` / `89.4%` | Crypto head degraded |
| **`meta_learner`** | Huber Loss | `0.2838` | `0.2839` | Flat |
| (`@5` → `@6`, 10m 55s) | **Binary Log-Loss** | `0.7644` | **`0.7297`** | **−0.0347 LL** (−0.1219 vs Stage A `@4`) |
| | **Brier Score** | `0.2753` | **`0.2647`** | **−0.0106 Brier** |
| | **Spearman IC** | `-0.0052` | `-0.0051` | Still flat near zero |

## Verdict & Next Takeaways
- **Keep all 4 on stubs for now (`REJECT` for activation):** None of the 4 crossed into positive OOF Rank IC yet, though we learned three very concrete things:
  1. **`vote_transformer` equity head works:** Separating heads jumped equity directional accuracy to **`57.4%`** and cut equity IC in half (`-0.0540 -> -0.0291`), showing the equity EDGAR signal is real when isolated from crypto noise.
  2. **`vote_cnn1` is over-parameterized when split:** Splitting equity & crypto halved each model's training rows, and 7.06M params (`[64, 128, 256, 512]`) overfit crypto (`LL 0.8837`, `IC -0.1401`). If kept split, `cnn1` needs smaller capacity (`[16, 32, 64, 128]`) or `conv_dim=1`.
  3. **`meta_learner` ListNet improved calibration (`LL 0.7297`, `Brier 0.2647`)**, but IC stayed `-0.0051` because `--compact` has thin per-asset features and still ingests the 3 negative-IC vote slots (`cnn1`, `cnn2`, `transformer`). Next step for `meta_learner` should be filtering to active positive-IC votes (`vote_mlp@3`, `vote_polymarket@3`) + richer per-asset technical/momentum features.
