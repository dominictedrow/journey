# Session 27 Handoff — Full-System Upgrade Stage A & Stage B (2026-12-10)

## Summary
Completed both **Stage A (Unblock & Baseline, committed `e23874a`)** and **Stage B (Dual-GPU Infrastructure, 2-Expert MoE LLM, Standalone `delta_mlp`, 2× `vote_cnn1` + Loss Fix, and Full Dual-GPU Retrain)** on Windows with 32 GB RAM and dual GPUs (`cuda:0` RTX 5070 12 GB + `cuda:1` RTX 5060 8 GB).

## What Changed in Stage B (D-093, EXP-024)
- **B1 — Dual-GPU Training Infrastructure:**
  - `configs/models.yaml` & `src/qt/common/config.py`: `resources.pin_memory_mb: 64 -> 512`, `resources.devices: [0, 1]`.
  - `src/qt/models/train/comm.py`: `PinnedStagingPool`, async CUDA copy streams, autograd-safe `transfer_tensor`.
  - `src/qt/models/train/parallel.py`: `FoldWorkQueue` (atomic NTFS/POSIX file claims + stale-PID recovery), `ArticleParallelExperts`, `AsymmetricColumnParallelLinear`, upgraded `Pipeline` with CPU single-device export.
  - `src/qt/models/votes/job.py` & `src/qt/models/meta/job.py`: `--gpus 0,1` + `--fold-worker` dynamic multi-GPU fold scheduling (`--llm-version` & `adj_asset_mtime_ns` cache-busting).
- **B2 — 2-Expert Article-Level MoE `llm_news@2`:**
  - `src/qt/models/llm/passes.py`, `train.py`, `infer.py`, `job.py`: 1-pass text-only `DigestExpert` & `MoENewsLLM` (`stock_expert.pt` on `cuda:0` + `crypto_expert.pt` on `cuda:1`, deterministic domain routing).
  - Trained `llm_news@2` in 47m 15s (Stock: `val=2.6312`, `sent_acc=23.8%`, `ev_acc=100%`; Crypto: `val=3.5850`, `sent_acc=20.9%`, `ev_acc=78.9%`).
  - Dual-GPU backfilled **114,805** pre-holdout `article_digest` rows in 7m 37s.
- **B3 — Standalone `delta_mlp` Slot:**
  - Added `"delta_mlp"` to `SLOT_NAMES`, `DeltaMlpCfg`, `src/qt/models/delta_mlp/{__init__,model,data,job}.py`, and wired into `src/qt/models/slots.py:run_chain` between `llm` and `VOTE_SLOTS`.
  - Trained `delta_mlp@1` (`best_val_loss=0.018847`, 98,876 train / 15,761 val) and backfilled `data/vote_panel/` (`adj_asset.npy`, `adj_market.npy`, `news_meta.npy`) across 3,622 days (2,808 news days, 114,805 articles) in 6m 23s.
- **B4 — `vote_cnn1` 2× Scale + Activation & Loss Fix:**
  - `configs/models.yaml`, `src/qt/models/votes/cnn1.py`: `channels: [64, 128, 256, 512]`, `micro_batch: 32`, `silu`/`mish`, `sqrt_balanced` class weighting, `focal_gamma: 1.5`, `directional_loss_weight: 0.25`.
  - Set `compile: "off"` for variable-shape `transformer` and `cnn2` to prevent PyTorch Inductor crashes/recompiles.

## Stage A vs. Stage B Scorecard (Pre-Holdout `< 2025-12-01`)
| Slot | Stage A | Stage B | Key Delta |
|---|---|---|---|
| `llm_news` | `@1` (EDGAR 2-pass) | `@2` (2-expert MoE) | Dedicated Crypto expert (`20.9%` 21-bin sent acc), 1-pass text-only |
| `delta_mlp` | *(none)* | `@1` (`val=0.0188`) | Populated 2,808 news days of `adj_*` in `vote_panel` |
| `vote_mlp` | `@2`: IC `+0.0384` (eq `+0.0171`), dir `53.1%` | `@3`: IC **`+0.0495`** (eq **`+0.0855`**), dir **`55.4%`** (eq **`65.2%`**) | **+29% overall IC, 5× equity IC** |
| `vote_polymarket` | `@2`: IC `+0.0437` (eq `+0.0184`, cr `+0.0496`), dir `51.7%` | `@3`: IC **`+0.0771`** (eq **`+0.0492`**, cr **`+0.0950`**), dir **`53.9%`** | **+76% overall IC, 2.7× eq IC, ~2× cr IC** |
| `vote_cnn1` | `@2`: LL `0.7861`, Brier `0.4288`, ECE `0.1243`, IC `-0.0451` | `@3`: LL **`0.6914`**, Brier **`0.3604`**, ECE **`0.0699`**, IC **`-0.0343`** (cr `+0.0009`) | **−0.0947 LL, −0.0684 Brier, ECE cut nearly in half** |
| `vote_transformer` | `@1`: LL `0.5876`, ECE `0.0260`, IC `-0.0709` (93m) | `@2`: LL **`0.5860`**, ECE **`0.0237`**, IC **`-0.0581`** (63m dual-GPU) | **Improved LL/ECE/IC + 1.5× faster** |
| `vote_cnn2` | `@1`: LL `0.5906`, ECE `0.0235`, dir `55.6%`, IC `-0.0160` | `@2`: LL `0.5907`, ECE `0.0271` (eq `0.0107`), dir `52.7%`, IC `-0.0339` | Roughly flat; `@1` slightly better on IC/dir acc |
| `meta_learner` | `@4`: Huber `0.2846`, IC `-0.0056`, LL `0.8516`, Brier `0.2872` | `@5`: Huber **`0.2838`**, IC **`-0.0052`**, LL **`0.7644`**, Brier **`0.2753`** (6m18s) | **Improved on all 4 metrics (−0.0872 LL!)** |

## Verification
- `pytest tests/test_config.py tests/models/ -q`: 75+ passing (including live dual-GPU CUDA parity tests).
- `ruff check .`: All checks passed!
- Active slots untouched (no auto-activation). Ready for Dom's commit & promotion review.
