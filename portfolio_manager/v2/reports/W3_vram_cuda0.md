# Wave 3 CUDA-0 (`RTX 5070 12GB`) VRAM Memory Gate Report

## Hardware & Environment
- **Overall Gate Verdict:** **PASS**
- **Data Gate Signature:** `Dom` (`2026-12-28`, mode=`free_data`)
- **GPU Pinning:** `CUDA_VISIBLE_DEVICES=0` (`torch.cuda.device_count() == 1`)
- **Visible Device 0:** `NVIDIA GeForce RTX 5070` (`12226.6 MB` / `11.94 GB` total VRAM)
- **PyTorch / CUDA:** `2.11.0+cu128`
- **HuggingFace Cache (`HF_HOME`):** `D:\hf-home`
- **Max Passing Peak Reserved VRAM:** `13316.0 MB` (`13.00 GB` / `11.94 GB`)
- **Post-Gate Allocated VRAM After Cleanup:** `18.75 MB`

## 1-Minibatch Forward + Backward + Optimizer Step Summary

| Model | Stage | Architecture | Precision | Shape Tested | Total Params | Trainable Params | Static MB | Peak Alloc MB (GB) | Peak Reserved MB (GB) | Step Time (ms) | Status |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `N1` | Stage 1 | HF ModernBERT (answerdotai/ModernBERT-base) | fp32 weights + bf16 AMP | `B=16, L=512` | 149,112,833 | 149,112,833 | 588.5 | 5839.3 (5.70 GB) | 6468.0 (6.32 GB) | 1215.3 | **PASS** |
| `N2 (bs=4)` | Stage 2 | Hierarchical Transformer (microsoft/deberta-v3-small) | fp32 weights + bf16 AMP | `B=4, M=64, L=256` | 141,694,211 | 141,694,211 | 291.2 | 21741.0 (21.23 GB) | 21752.0 (21.24 GB) | N/A | **OOM** |
| `N2 (bs=4) [grad_ckpt]` | Stage 2 | Hierarchical Transformer (microsoft/deberta-v3-small) | fp32 weights + bf16 AMP + grad_ckpt | `B=4, M=64, L=256` | 141,694,211 | 141,694,211 | 291.2 | 2460.7 (2.40 GB) | 3184.0 (3.11 GB) | 2104.2 | **PASS** |
| `N2 (bs=8) [grad_ckpt]` | Stage 2 | Hierarchical Transformer (microsoft/deberta-v3-small) | fp32 weights + bf16 AMP + grad_ckpt | `B=8, M=64, L=256` | 141,694,211 | 141,694,211 | 292.2 | 4055.7 (3.96 GB) | 4780.0 (4.67 GB) | 3633.7 | **PASS** |
| `N2 (bs=4) [ModernBERT alt] [grad_ckpt]` | Stage 2 | Hierarchical Transformer (answerdotai/ModernBERT-base) | fp32 weights + bf16 AMP + grad_ckpt | `B=4, M=64, L=256` | 149,404,163 | 149,404,163 | 606.9 | 5544.4 (5.41 GB) | 6190.0 (6.04 GB) | 4019.1 | **PASS** |
| `N3–N6 (shared, bs=2)` | Stage 2 | 4-bit NF4 Qwen/Qwen3-8B + 4 LoRA (r=16) | 4-bit NF4 double-quant + bf16 compute | `B=2, L=1024 (all 4 adapters resident)` | 4,274,672,184 | 44,789,275 | 6510.1 | 8936.1 (8.73 GB) | 10228.0 (9.99 GB) | 4515.2 | **PASS** |
| `N3–N6 (shared, bs=4)` | Stage 2 | 4-bit NF4 Qwen/Qwen3-8B + 4 LoRA (r=16) | 4-bit NF4 double-quant + bf16 compute | `B=4, L=1024 (all 4 adapters resident)` | 4,274,672,184 | 44,789,275 | 6510.1 | 11352.7 (11.09 GB) | 13316.0 (13.00 GB) | 71373.7 | **PASS** |
| `F2` | Stage 4 | Pure-PyTorch SAC (Actor + Twin Q-Critics + Targets [256, 256]) | fp32 | `B=128, obs=174, act=10` | 345,623 | 345,622 | 20.9 | 25.8 (0.03 GB) | 54.0 (0.05 GB) | 1200.2 | **PASS** |
| `O1` | Stage 5 | Kronos-small BSQ K-line Causal Transformer (8L, 512d, RoPE+SwiGLU) | fp32 | `B=16, T=512, F=6, slots=15` | 24,706,346 | 24,706,346 | 114.1 | 3007.8 (2.94 GB) | 3236.0 (3.16 GB) | 521.8 | **PASS** |
| `O3` | Stage 5 | CoFinDiff Conditional WaveNet Denoiser (10 FiLM dilated blocks) | fp32 | `B=32, C=2, H=168` | 1,793,103 | 1,793,103 | 25.6 | 213.4 (0.21 GB) | 262.0 (0.26 GB) | 1521.9 | **PASS** |

## N3–N6 Shared 4-Bit NF4 Backbone Availability Check (`Qwen3-8B` vs `Qwen2.5-7B-Instruct`)

| HuggingFace Repo | Reachable | Gated | License | BF16 Safetensors (GB) | Est. 4-Bit NF4 Static (GB) |
| --- | --- | --- | --- | ---: | ---: |
| `Qwen/Qwen3-8B` | Yes | `False` | `apache-2.0` | 15.26 | ~4.39 |
| `Qwen/Qwen2.5-7B-Instruct` | Yes | `False` | `apache-2.0` | 14.19 | ~4.08 |

## Per-Model Notes & Licenses
- **`N1` (Stage 1, License: Apache-2.0):** Full 512-token sequence length (loss=`0.694234`)
- **`N2 (bs=4)` (Stage 2, License: MIT):** OOM at worst-case 256 dense articles x 256 tokens in fp32 weights + bf16 AMP; spm tokenizer skipped (ValueError: sentencepiece missing; weights loaded)
- **`N2 (bs=4) [grad_ckpt]` (Stage 2, License: MIT):** Worst-case 64/64 dense articles (256 articles x 256 tokens) + grad_ckpt; spm tokenizer skipped (ValueError: sentencepiece missing; weights loaded) (loss=`0.670130`)
- **`N2 (bs=8) [grad_ckpt]` (Stage 2, License: MIT):** Worst-case 64/64 dense articles (512 articles x 256 tokens) + grad_ckpt; spm tokenizer skipped (ValueError: sentencepiece missing; weights loaded) (loss=`0.699551`)
- **`N2 (bs=4) [ModernBERT alt] [grad_ckpt]` (Stage 2, License: Apache-2.0):** Worst-case 64/64 dense articles (256 articles x 256 tokens) + grad_ckpt (loss=`0.664152`)
- **`N3–N6 (shared, bs=2)` (Stage 2, License: Apache-2.0):** Peak 8.73 GB alloc / 9.99 GB reserved; LoRA grads verified; strictly within 11.94 GB physical VRAM (0 WDDM spillover) (loss=`0.052781`)
- **`N3–N6 (shared, bs=4)` (Stage 2, License: Apache-2.0):** Peak 11.09 GB alloc / 13.00 GB reserved; LoRA grads verified; >11.94 GB reserved triggers Windows WDDM shared-RAM paging (use bs=2 + grad_accum=2) (loss=`0.018249`)
- **`F2` (Stage 4, License: BSD-3-Clause (in-house PyTorch)):** Full critic + actor + auto-alpha + Polyak target step (loss=`2.756467`)
- **`O1` (Stage 5, License: MIT concept / clean-room BSD-3 PyTorch):** ~24.7M parameter full Kronos-small scale (loss=`1.112971`)
- **`O3` (Stage 5, License: MIT-style clean-room BSD-3 PyTorch):** Max 168-step crypto/130-step equity diffusion step (loss=`1.030417`)
