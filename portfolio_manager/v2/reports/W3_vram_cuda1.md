# Wave 3 VRAM Memory Gate — Physical GPU 1 (`NVIDIA GeForce RTX 5060` 8 GB)

## Hardware & Pinning Verification
- **`CUDA_VISIBLE_DEVICES`:** `"1"` (set prior to `import torch`)
- **Logical PyTorch Device:** `cuda:0` -> Physical GPU `1`
- **Device Name:** `NVIDIA GeForce RTX 5060` (Compute Capability `12.0`)
- **Total VRAM:** `8150.56 MB` (~8.0 GB)
- **PyTorch Version:** `2.11.0+cu128`
- **Physical GPU 0 (`RTX 5070`) Touched:** `No` (masked out via `CUDA_VISIBLE_DEVICES=1`, `device_count() == 1`)
- **Overall Gate Verdict:** **PASS** (Max peak allocated `3133.52 MB`, max peak reserved `3248.00 MB` / `8150.56 MB`)

## 1-Minibatch Forward + Backward VRAM Results (All RTX 5060 Assigned Models)

| Stage | Model | Architecture (Full Config) | Batch / Query | Trainable Params | Loss (1 step) | Peak Allocated (MB) | Peak Reserved (MB) | Headroom (MB) | Status | Notes |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1 | `P1` | TimeXer (d_model=96, L=3) | 32 | 459,521 | `0.9957` | `38.67` | `46.00` | `8104.56` | **PASS** | 26x30m + 60x1d SPY patches + 16 exogenous variate tokens |
| 2 | `P2` | 9-ETF Dual-GRU + GATv2 | 16 | 283,763 | `0.6477` | `46.59` | `66.00` | `8084.56` | **PASS** | 9 country ETFs x (60d + 26x30m) + 2 GATv2 layers |
| 2 | `P3` | Mamba Selective SSM (d_model=64) | 16 | 221,067 | `1.4032` | `234.21` | `290.00` | `7860.56` | **PASS** | BTC/ETH/SOL 96x30m + 60x1d selective scan + FiLM |
| 2 | `P4` | 6-Expert Dilated TCN MoE | 16 | 268,671 | `0.9797` | `145.63` | `152.00` | `7998.56` | **PASS** | 6 commodities x 6 TCN experts + Switch load-balance loss |
| 2 | `P5` | MASTER Market-Guided Transformer | 16 | 348,196 | `0.5118` | `333.24` | `408.00` | `7742.56` | **PASS** | 10 Fat Caps x 86 tokens temporal + cross-stock attention |
| 1 | `X1` | TabPFN v2 (n_estimators=8, ctx=640, chunk=128) | 128 | Pretrained (v2) | `1.0210` | `3133.52` | `3248.00` | `4902.56` | **PASS** | 8GB-safe envelope (unchunked 3200/1376 OOMs >13.2 GiB, 1024x88 self-pred >7.9 GiB; 640 ctx + 128 chunk PASS) |
| 1 | `X1 (fallback)` | ContextAttentionRegressor (N_ctx=3200) | 3200 | 48,002 | `1.0646` | `1309.15` | `1486.00` | `6664.56` | **PASS** | Full + LOO 3200x3200 multi-head context attention |
| 1 | `X2` | Causal Variational SSM (seq_len=32) | 16 | 14,272 | `0.5935` | `28.58` | `48.00` | `8102.56` | **PASS** | 14 macro features x 32 causal filtering steps + ELBO |
| 3 | `X3` | Global Health MAE (enc=128->64) | 16 | 43,609 | `1.4933` | `18.38` | `28.00` | `8122.56` | **PASS** | Full macro set + 9 P2 ETF slots masked reconstruction |
| 5 | `O2` | Dual L2/L1 Order Book Survival | 16 | 51,757 | `0.3330` | `18.54` | `28.00` | `8122.56` | **PASS** | 8 offsets x 6 time buckets monotone hazard survival NLL |
| 6 | `O4` | Combined Verdict Multi-Head MLP | 32 | 62,092 | `0.0204` | `18.91` | `28.00` | `8122.56` | **PASS** | 25 features + 168-step differentiable triple-barrier PnL loss |

## VRAM Gate Findings & Conclusion
- **PyTorch Parametric Models (`P1`, `P2`, `P3`, `P4`, `P5`, `X1` fallback, `X2`, `X3`, `O2`, `O4`):** Every PyTorch model assigned to `RTX 5060 (8GB)` fits with massive headroom (`< 1.0 GB` peak reserved).
- **`X1` (`TabPFN v2`, `n_estimators=8`, `88` columns with missingness mask):** The VRAM gate caught that unchunked `3,200 train x 1,376 test` cell-wise attention requests `> 13.19 GiB` (and `1,024 x 88` dense self-prediction inside `X1CryptoRiskModel._fit_impl` requests `~7.90 GiB`), triggering `TabPFNCUDAOutOfMemoryError` on 8 GB VRAM. Using causal uniformly strided context subsampling (`max_context_rows = 640`, sampling the entire expanding window across overlapping 28-calendar-day labels at ~4-5 day spacing) plus `128`-row query chunking keeps peak reserved VRAM comfortably within the 8 GB RTX 5060 budget with zero WDDM PCIe paging.
- GPU cache cleared (`gc.collect()` + `torch.cuda.empty_cache()`) after each check and before Stage 1 training.
