# EXP-016: Phase 8b LLM pretraining (24L × 8H × 512d, ~92M params)

**Date:** 2026-12-03  
**Phase:** 8 (step 4, D-072(e), D-082)  
**Model:** `DecoderTrunk` — 24 layers, 8 heads, `d = 512`, ReLU 4d FFN (Kaiming normal), RoPE, pre-norm, tied 32k byte-level BPE embeddings (`std = 0.02`), SDPA causal attention, gradient checkpointing.  
**Corpus:** `data/pretrain_corpus/` — **1,300,000,000 tokens** (`300M` pre-cutoff `<= 2025-12-01` DB/EDGAR 8-K + `1,000M` `HuggingFaceFW/fineweb-edu` `sample-10BT`), 25 train shards (`1.25B`) + 1 val shard (`50M`), `tokenizer_sha = 8c5afb8a51ffb095`.  
**Training:** Single RTX 5070 (`cuda:0`), bf16 autocast + fused AdamW, `ctx = 2048`, `micro_batch = 4`, `grad_accum = 16` (`131,072` tokens/step), cosine LR `3e-4 → 3e-5` (200-step warmup), `9,919` steps (~14 h wall time, ~5.0 s/step).

## Results
| Milestone | Step | Tokens Seen | Train Loss | Val Loss |
| :--- | ---: | ---: | ---: | ---: |
| Start | 1 | 131,072 | 10.4378 | — |
| Eval 1 | 250 | 32,768,000 | 5.9457 | 6.1522 |
| Eval 4 | 1,000 | 131,072,000 | 4.5510 | 4.8042 |
| Eval 10 | 2,500 | 327,680,000 | 3.8176 | 3.9552 |
| Eval 20 | 5,000 | 655,360,000 | 3.4588 | 3.5892 |
| Eval 30 | 7,500 | 983,040,000 | 3.1632 | 3.3899 |
| **Best val** | **9,000** | **1,179,648,000** | **3.1580** | **3.3859** |
| **Final** | **9,919** | **1,300,103,168** | **3.1928** | **3.3861** |

- Final validation perplexity: **~29.5** ($e^{3.3861}$).
- Artifacts: `data/pretrain_ckpt/latest.pt`, `data/pretrain_ckpt/history.jsonl`.

## Decision
**RETAIN** — Clean convergence with zero instabilities; serves as the pretrained backbone for Phase 8 step 5 fine-tuning.
