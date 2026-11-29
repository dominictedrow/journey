# torch.compile probe (Phase 7 step 0, S18, 2026-11-29)

Script: `scripts/probe_torch_compile.py`. Toy MLP (64→128→3, dropout 0.1), `torch.compile` (Inductor),
bf16 autocast, fused AdamW, clip 1.0, 20 steps per GPU.

| | |
|---|---|
| Env | conda `ai`, Python 3.14.8, torch 2.11.0+cu128 (now in the env, D-069), triton-windows 3.7.1.post27 |
| cuda:0 RTX 5070 sm_120 | OK, loss 1.1279 → 0.9153, 11.6 s incl. first compile |
| cuda:1 RTX 5060 sm_120 | OK, loss 1.1279 → 0.9153, 1.6 s (Inductor cache warm) |
| Warnings | "Not enough SMs to use max_autotune_gemm mode": harmless, only affects `mode="max-autotune"` |

**Result:** `compile: auto` stays the default (compile on CUDA, with eager as the fallback if compile raises).
First compile costs about 10 s per process, so it stays out of the default test run.

Install notes:
- The user-site torch was removed. pip couldn't delete the temp folder
  `%APPDATA%\Python\Python314\site-packages\~orch`, which is safe to delete by hand.
- The base miniconda Python (3.14.7) shares that user site, so it no longer sees torch.
- torch's deps (sympy, networkx, …) are still in the user site.
