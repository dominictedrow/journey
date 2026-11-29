# Questioning: Phase 7 · Pipeline completion + shared model framework

> Ask Dom **one question at a time**. Record each answer under the question as `**A:**`. When every question is answered, write `docs/components/07_model_scaffolding.md`, covering interfaces, config keys, tests and acceptance criteria.
> Sources: `docs/spec/model_descriptions_v1.md` ("General" section), `docs/plan/MODEL_PLAN.md`, spec "Model contracts" and "Validation".
> This phase builds **no real model**. It finishes the pipeline structure: every model slot is wired end to end with a stub, and one shared training framework applies the "General" rules to every model built in Phases 8–10.
> Research notes are in `docs/plan/MODEL_PLAN.md` §6. Each question says which note applies.

## Pipeline structure
1. **"Pipeline structure complete":** does it mean Phases 4–6 are done *and* the full daily cycle (collect → features → every model slot → rules → executor) runs on paper with **stub models**? Stubs: the baseline momentum vote for each vote model, Δ = 0 for the LLM, "keep all" for the SVM, the baseline score for the meta learner, and the q70 rule for the Market Transformer. Real models then replace stubs one at a time.
   **A (Dom, 2026-11-29):** Everything but the models is built and ready. Every slot is wired end to end with a stub; Phases 8–10 only swap stubs for real models.
2. **News pipeline plumbing (from old Phase 8):** exact dedup, 64-bit SimHash near-dedup (Hamming ≤ 3 over 30 days) and the ~150-article quota are pipeline structure, not models, so they move into this phase. Confirm.
   **A (Dom, 2026-11-29):** Confirmed: exact dedup, SimHash near-dedup and the quota move into Phase 7.
3. **The vote format, which every model shares:** your description says each model "only outputs a vote on bullish or bearish". The spec says P(up), P(flat), P(down), and the triple-barrier labels have a 0 class. Pick one:
   - (A) a 3-class softmax, with the vote derived as P(up) / (P(up) + P(down)) (research's pick);
   - (B) a binary sigmoid, with 0-labels dropped from training;
   - (C) a binary sigmoid, with 0-labels as a soft 0.5 target.
   Also confirm the vote is **per asset**, not one market-wide vote (spec gap #2).
   **A (Dom, 2026-11-29):** (A), a 3-class softmax; vote = P(up) / (P(up) + P(down)). Not per asset (Dom): "the voting models just take in information and then vote". Clarified: **vote models output no per-asset values**; each takes in information and emits one market-level 3-class vote. **Only the meta learner outputs per-asset results** (it combines the votes with per-asset inputs). Dom: the meta learner outputs bullish/bearish **for each screened stock** (the weekly screen, `universe_weekly`; matches model_descriptions_v1 "screened afterward on the screened list"). Detail is for Phase 10 Q1. Vote target (Dom): **(B) two votes per model**, an equity-market vote trained on SPY's 5-day triple-barrier label and a crypto-market vote trained on BTC's; each is a 3-class softmax.
4. **Hardware timing:** ~~real training needs the RTX 5070 … is the 16 GB the Windows PC?~~ *Resolved by events:* Phase 12 is done, and D-060 records the PC as RTX 5070 (12 GB) + RTX 5060 (8 GB) with about 16 GB of RAM. Nothing left to ask; skip.

## The "General" rules (one shared framework, `src/qt/models/train/`)
5. **"All operations fused":** `torch.compile` on CUDA (it needs `triton-windows` on Windows), fused Adam (`fused=True`), and SDPA for attention. Eager mode on MPS. OK?
   **A (Dom, 2026-11-29):** OK: `torch.compile` on CUDA (adds `triton-windows`), fused Adam, SDPA; eager on MPS.
6. **Mixed precision:** bf16 autocast on the 5070 (no GradScaler needed). The project rule is fp32 on MPS. Keep that rule, or allow MPS autocast for experiments?
   **A (Dom, 2026-11-29):** The Mac is not used for training, so keep the rule (fp32 on MPS, no switch). bf16 autocast on CUDA.
7. **Optimizer + L2:** you listed "Adam" and "L2 regularization" separately. Do you want (A) Adam with a true L2 penalty (the `weight_decay` argument of `torch.optim.Adam`, which is coupled), or (B) AdamW (decoupled weight decay), which is the modern default? The defaults would be lr and weight decay in config, per model.
   **A (Dom, 2026-11-29):** (B) AdamW; lr and weight decay in config per model.
8. **TP / PP / EP (rewritten for two GPUs, D-060):** the 5070 is on PCIe x16 and the 5060 on x4, with no NVLink, and this Windows torch has no NCCL (gloo only). Proposal: **PP** and **EP** are built into the trainer as single-process multi-device options (stages or experts on `cuda:0`/`cuda:1`, split by VRAM 12:8), each with a parity test against the single-device run and a throughput EXP. **TP** is an EXP only, since a per-layer all-reduce over x4 through host RAM likely costs more than it saves at 25–50M params. Which models should be PP or EP candidates (e.g. the 16-layer LLM for PP, its 2 experts for EP)? Or should every model default to one GPU, with PP/EP used only when a model doesn't fit?
   **A (Dom, 2026-11-29):** (B) named candidates: the LLM, the Market Transformer (Dom's "price transformer") and the meta learner ("should be a bigger model"). Others default to one GPU.
9. **Z-score on every number:** Phase 3 already stores a rolling 252-day z-score (winsorized ±4) for every time-series feature, plus cross-sectional ranks for stocks. Should models read those, or should the framework also z-score every model input with statistics fit **on the training fold only**? Does this include model outputs passed to other models (votes, LLM Δ) and regression targets (Market Transformer price)?
   **A (Dom, 2026-11-29):** (A) the framework standardizes every model input on the training fold only, including votes and LLM Δ passed on. Market Transformer price: predict the % move from the last price, converted back to a price (proposed default; Dom didn't object).
10. **Gradient clipping:** clip the global norm at 1.0 by default (config per model). OK?
   **A (Dom, 2026-11-29):** OK: clip at 1.0 by default, per model in config.
11. **Dropout on every model:** the default rate is 0.1, set per model in config. OK?
   **A (Dom, 2026-11-29):** OK: dropout 0.1 by default, per model in config.
12. **Data augmentation + temporal augmentation:** which methods are allowed? Research says the label-safe set is small noise (jitter), mixup with mixed labels, and block bootstrap, all on training rows only, with triple-barrier labels recomputed on any changed price path. Time warping breaks the 5-day label. Pick the set, or have it be a per-model EXP.
   **A (Dom, 2026-11-29):** Block bootstrap and mixup (no jitter, no time warping). Training rows only; labels recomputed on any changed price path. Default: built into the framework, switched on per model through an EXP (Dom may override to always-on).
13. **Speculative decoding:** it only applies where a model *generates tokens* (needs a small draft model plus the LLM). The vote models, meta learner and Market Transformer do one forward pass, so it can't apply to them. Confirm it belongs only to the LLM (Phase 8b).
   **A (Dom, 2026-11-29):** Confirmed: LLM only (Phase 8b).
14. **Memory / custom kernels:** standard tools are gradient checkpointing, fused cross-entropy (e.g. Liger kernels), memory-mapped Parquet/Arrow loading with float16 storage, and small batches with gradient accumulation. Which ones are mandatory everywhere, and which are only used when a model doesn't fit? *(D-060: RAM, not VRAM, is now the binding limit, because two jobs share about 16 GB. See Q21.)*
   **A (Dom, 2026-11-29):** Mandatory everywhere: memory-mapped float16 storage and small batches with gradient accumulation. Only when a model doesn't fit (config switch): gradient checkpointing, fused cross-entropy (Liger).
15. **Batching:** a shared `DataLoader` over the walk-forward folds (batch size and accumulation steps in config, one asset-day per sample unless the model says otherwise). OK?
   **A (Dom, 2026-11-29):** OK, revised for Q3: vote models = one trading day per sample (market-level inputs, SPY + BTC labels); meta learner = one screened stock-day; LLM and Market Transformer define their own sample in Phases 8/10. Shuffle within a training fold only.

## Shared conventions (carried over from the old Phase 7 file)
16. **Training budget:** max epochs, early stopping on the walk-forward validation fold (patience in config), and seeds: one seed or a 3-seed ensemble?
   **A (Dom, 2026-11-29):** Early stopping on validation-fold log loss (max epochs + patience in config). 3-seed ensemble for the vote models and meta learner; 1 seed for the LLM and Market Transformer (seed count in config).
17. **Calibration:** isotonic regression on a held-out fold for every vote, or sigmoid (Platt) when the fold has fewer than about 1,000 points?
   **A (Dom, 2026-11-29):** Temperature scaling for the vote models (market-level, a few hundred held-out days); isotonic for the meta learner (stock-days). Method switchable per model in config.
18. **Model registry:** versions saved to `models/<name>/<version>/` with config, metrics, git SHA and pinned `(feature, version)` set. OK?
   **A (Dom, 2026-11-29):** OK. Weights + config + metrics + git SHA + pinned feature set per version; the live cycle loads the version marked active; `models/` stays gitignored.
19. **Transform registry:** your "data transforms at collection time" experiments are stored as **new feature versions** (raw tables stay append-only), fitted on the training fold only, and each gets a no-lookahead test. The framework only builds the hook here, and the experiments run in Phase 9c. OK?
   **A (Dom, 2026-11-29):** OK. New feature versions only, fit on the training fold, a no-lookahead test each; Phase 7 builds the hook, 9c runs the EXPs.

## Two GPUs, scarce RAM (added 2026-11-29, D-060)
20. **Job placement:** the default is two independent jobs at once, one per GPU (`CUDA_VISIBLE_DEVICES`), with no cross-GPU communication. The 5060 has 8 GB and a narrower link, so the bigger job goes on the 5070. Should placement be (A) fixed per model in config, (B) a small queue that hands the next job to whichever GPU frees up first (checking VRAM fit), or (C) manual for now? And what runs in parallel: different models, folds of one model, or seeds?
   **A (Dom, 2026-11-29):** "All of that looks good, I just want you to separate the models so they run faster." (A) fixed GPU per model in config with a VRAM-fit check, placement chosen to keep both GPUs busy; different models and seeds run side by side. The PP/EP models take both GPUs while they train. If a GPU sits idle often, upgrade to the (B) queue.
21. **RAM budget and loading:** about 16 GB is shared by both jobs, the Docker DB and the scheduler's 1–2 GB build subprocesses. Proposal: (1) export the training matrix once to an on-disk float16 memmap that both jobs map, so the OS keeps one shared copy, not one per process; (2) load per-fold windows, not the full history; (3) keep pinned staging buffers small and `num_workers` low (each worker is a process); (4) set a RAM budget in config that a job checks before it starts, and refuses to start if the budget would be exceeded; (5) keep training out of the 18:00–19:45 ET window when `features_daily`/`labels_daily` run. Which of these do you want, and what RAM cap per job?
   **A (Dom, 2026-11-29):** All five, cap 4 GB per training job (config). Dom doubles the RAM to ~32 GB on 2026-12-10: raise the cap in config then (no code change).
22. **Distributed backend:** native Windows torch has only gloo, so DDP/FSDP/TP would stage through the CPU and eat RAM. Options: (A) stay single-process for PP/EP and skip `torch.distributed` (the proposal); (B) train under WSL2 to get NCCL. WSL2 also takes its own slice of RAM. Which one?
   **A (Dom, 2026-11-29):** (A) single-process PP/EP, no `torch.distributed`, native Windows.
