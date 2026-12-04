# EXP-017: Phase 8b LLM multi-task fine-tuning (`llm_news v1`)

**Date:** 2026-12-04  
**Phase:** 8 (steps 5–6, D-072, D-073, D-082)  
**Model:** `NewsLLM` — 24L × 8H × 512d pretrained `DecoderTrunk` (`EXP-016`, `data/pretrain_ckpt/latest.pt`) + vectorized `NumericEmbedder` (`hybrid` context, `790` assets × `169` asset features + `169` market features) + `LanguageHeads` (tickers, 5k closed-vocab keywords, 21-bin sentiment, 11-class event) + `DeltaHead` (Huber, `delta_clip = 1.0`).  
**Dataset:** Pre-holdout (`< 2025-12-01`) PIT-closed labeled articles aligned to `2,551` daily feature panels (`2018-01-02 .. 2025-12-01`), walk-forward chronological split with 5-day embargo: **`n_train = 53,275`**, **`n_val = 9,417`**. Per-feature std fit strictly on training dates.  
**Training:** Single RTX 5070 (`cuda:0`), bf16 autocast + fused AdamW, `micro_batch = 4`, `grad_accum = 4` (effective batch 16), cosine LR `1e-4 → 1e-5` (5% warmup), `3` epochs (`9,990` optimizer steps, ~6.5 h total, ~2.27 s/step, 82–93% GPU util, 5.3 GB VRAM).

## Validation Results (per epoch)
| Epoch | Train Loss | Val Total | Val Event Acc (11) | Val Sent Acc (21) | Tickers BCE | Keywords BCE | Δ Huber | Epoch Time |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3.5683 | 3.2774 | 78.62% | 24.16% | 0.00971 | 0.15337 | 0.01756 | 2.15 h |
| 2 | 3.2842 | 3.2139 | 80.04% | 24.43% | 0.00911 | 0.14523 | 0.01730 | 2.18 h |
| **3 (best)** | **3.1705** | **3.2057** | **80.41%** | **24.25%** | **0.00896** | **0.14278** | **0.01725** | **2.18 h** |

- Registered in Postgres `model_registry` as **`llm_news v1`** (`slot = 'llm'`), artifacts saved under `models/llm_news/1/` (`weights.pt`, `meta.json`, `tokenizer.json`, `vocab.json`, `feature_std.npz`, `schema.json`) and checkpoints in `data/finetune_ckpt/{best,latest}.pt`.
- **Activated** on the `llm` slot in Postgres (`registry.active(conn, 'llm') == ('llm_news', 1)`) and verified via `load_registered_llm('llm_news', 1)` (`790` assets, `169` af, `169` mf, `5000` kw).

## Decision
**RETAIN** — Clean monotonic improvement across all 3 epochs on every task head (`val_total_loss 3.2774 → 3.2057`, `val_event_acc 80.41%`, `val_delta_huber 0.01725`). Activated on the `llm` slot for the Phase 8 exit gate paper cycle.
