# Component 07: Pipeline completion + shared model framework

> Build spec from `docs/interrogation/07_model_scaffolding.md` (Q1–Q22, answered by Dom 2026-11-29) and D-068.
> Sources: `docs/spec/model_descriptions_v1.md` ("General"), `docs/plan/MODEL_PLAN.md` §6, spec "Model contracts".
> **No real model is built in this phase.** Where this doc and the spec disagree, this doc and D-068 win.

## 1. Purpose
Everything but the models is built and ready (Q1). Every model slot is wired end to end with a **stub**, the full
daily cycle runs on paper through those stubs, and one shared trainer applies the "General" rules to every model
that Phases 8–10 build. Those phases only swap a stub for a real model.

## 2. Answers that change the spec (D-068)
| Topic | Spec said | Now |
|---|---|---|
| Vote models' output (Q3, gap #2) | Per asset P(up/flat/down) | **Two market-level votes per model:** an equity vote (SPY) and a crypto vote (BTC). Each is a 3-class softmax; the passed-on vote is P(up) / (P(up) + P(down)). Vote models output **nothing per asset** |
| Meta learner (Q3) | Per asset s, c | Unchanged in kind: **the only model with per-asset output**, bullish/bearish for each stock on the weekly screened list (`universe_weekly`). Details are Phase 10 Q1 |
| Vote labels (Q3) | Per-asset excess-return labels | New **market labels**: SPY vs cash (5 XNYS sessions) and BTC vs cash (7 calendar days), same triple-barrier rule (±1.5σ√h). The current SPY label is SPY vs SPY (always 0), so it can't be used |
| Calibration (Q17) | Isotonic for every probability | Temperature scaling for the vote models (a few hundred held-out days); isotonic for the meta learner |
| Price transformer slot | Execution slot + limit quantiles | The **Market Transformer** (model_descriptions_v1). Its price head predicts the **% move from the last price**, not a raw price (Q9) |
| News dedup + quota (Q2) | Phase 8 | Phase 7. Exact + SimHash dedup already exist (`collect/news/dedup.py`); only the quota is new |

## 3. Model slots and their stubs
Each slot has a fixed output contract, a stub and a table. The stubs are honest no-ops, so the cycle runs with
the same behavior as today (the momentum baseline decides) until a real model replaces a stub.

| Slot | Output contract | Stub | Writes |
|---|---|---|---|
| SVM (8a) | P(relevant) per article | 1.0 for every article ("keep all") | `article_relevance` |
| LLM (8b) | Per article: tickers, keywords, sentiment, event type. Per feature: Δ, clipped ±1.0 | Δ = 0 for every feature; `news_available` from the data | adjusted feature version (= raw) |
| Vote models ×4 + Polymarket (9) | Per run: `equity` and `crypto` votes, each P(up), P(flat), P(down) | The training-fold class frequencies of each market label (a constant prior) | `model_votes` |
| Meta learner (10a) | Per screened stock (and held crypto): score s, conviction c = calibrated P(up) | Passes the momentum baseline's live score and c through unchanged | `meta_scores` |
| Market Transformer (10b) | Per order: % move → limit price, side | The q70 rule the executor uses today | nothing new (the executor reads it) |

The rules engine reads `meta_scores` in place of calling the baseline directly. With the stub, the values are
identical, so a test pins that the decisions match EXP-001's live path bit for bit.

## 4. Daily cycle wiring
`features_daily` 18:00 → `labels_daily` 19:30 (unchanged) and, in `rules_daily` 18:30 before the decision:
news quota → SVM slot → LLM slot (adjusted features) → vote slots → meta slot → rules → proposals.
- Each slot runs from the model registry's **active** version. Today that is the stub for every slot.
- A slot that fails or is stale counts as a stale critical feed, so the result is **NO TRADE** (hard rule).
- Each output row carries `run_id`, `asof`, model name and version.

## 5. News quota (Q2)
Daily cap of `news.quota_per_day` (150) articles going to the LLM slot. Duplicates (exact or `near_dup_of`) are
dropped first. Then keep the highest SVM P(relevant), ties broken by the earliest `released_at`. The quota reads only
rows with `released_at <= T`.

## 6. Shared trainer (`src/qt/models/train/`)
One framework for every model. Each number below is a per-model config value with this default.

| Area | Rule |
|---|---|
| Devices (Q5, Q6) | cuda, then mps, then cpu. CUDA: `torch.compile` (needs `triton-windows`), bf16 autocast, no GradScaler. MPS: eager, fp32 (the Mac doesn't train) |
| Ops (Q5) | Fused AdamW (`fused=True`); SDPA for attention |
| Optimizer (Q7) | AdamW; `lr`, `weight_decay` per model |
| Regularization (Q10, Q11) | Global-norm gradient clip 1.0; dropout 0.1 |
| Standardization (Q9) | Every model input is standardized with mean/std fit on the **training fold only** (votes and LLM Δ passed to other models included). The scaler is saved with the model |
| Augmentation (Q12) | Block bootstrap and mixup only, training rows only. A changed price path gets its labels recomputed. Built in, off by default, switched on per model through an EXP. No jitter, no time warping |
| Batching (Q15) | Shared loader over the walk-forward folds. Sample = one trading day (vote models), one screened stock-day (meta), model-defined (LLM, Market Transformer). Shuffle within a training fold only |
| Training budget (Q16) | `max_epochs` + early stopping on validation-fold log loss (`patience`). Seeds: 3 for vote models and meta, 1 for LLM and Market Transformer; the seeds are averaged |
| Calibration (Q17) | `temperature` (votes) or `isotonic` (meta) on a held-out fold after the validation fold |
| Splits | Walk-forward with purge and embargo from `validation/` (Phase 4). Never random. The meta learner trains on out-of-fold votes only |

### Two GPUs (Q8, Q20, Q22)
- **Placement:** fixed per model in config (`gpu: 0|1`), checked against free VRAM at start. Placement is chosen so
  both GPUs stay busy: different models and seeds run side by side as independent processes (`CUDA_VISIBLE_DEVICES`).
  Upgrade path: a small queue, if a GPU sits idle often.
- **PP / EP:** single-process (no `torch.distributed`, native Windows), stages or experts placed on `cuda:0`/`cuda:1`,
  split 12:8 by VRAM. Candidates: **the LLM, the meta learner and the Market Transformer** (`split: none|pp|ep`).
  Such a job takes both GPUs. Each split has a parity test against the one-device run.
- **TP:** an EXP only, never a default.

### Memory (Q14, Q21)
- **Always:** the training matrix is exported once to an on-disk float16 memmap, and both jobs map that one shared
  copy. Load per-fold windows only. Use small batches with gradient accumulation, low `num_workers`, small pinned buffers.
- **Only when a model doesn't fit (config switch):** gradient checkpointing, fused cross-entropy (Liger).
- **RAM guard:** a job checks `ram_cap_gb` (4 per job) against free RAM before it starts, and refuses to start if
  over. No training starts in the 18:00–19:45 ET build window. Dom doubles the RAM to ~32 GB on 2026-12-10, and then the
  cap rises in config only.

## 7. Registry and transform hook (Q18, Q19)
- `models/<name>/<version>/`: weights, the exact config, metrics, git SHA, the pinned `(feature, version)` set and
  the input scaler. `models/` stays gitignored. The `model_registry` table records the versions and which one is
  **active** per slot. The live cycle loads only the active version and refuses a feature set that doesn't match its pins.
- Transform hook: a transform produces a **new feature version** (raw tables untouched), fit on the training fold
  only, with a no-lookahead test each. Phase 7 builds the hook and one identity transform; Phase 9c runs the EXPs.

## 8. DB (migration 013)
- `model_registry` (name, version, slot, created_at, git_sha, config jsonb, metrics jsonb, pins jsonb, active)
- `model_votes` (run_id, asof, model, version, market ∈ {equity, crypto}, p_up, p_flat, p_down, vote), append-only
- `meta_scores` (run_id, asof, asset_id, model, version, score, conviction), append-only
- `article_relevance` (article_id, model, version, p_relevant, scored_at), append-only
- Market labels: rows in `labels` under a new label version with `benchmark = cash` for SPY (and BTC as today)

## 9. Config (`configs/models.yaml`, new)
`defaults:` lr, weight_decay, grad_clip 1.0, dropout 0.1, max_epochs, patience, seeds, calibration, augmentation
{bootstrap: false, mixup: false}, gpu, split none, checkpointing false, fused_ce false. `models:` per-slot overrides
(seeds 3 for vote and meta; split pp/ep candidates for llm, meta, market_transformer). `resources:` ram_cap_gb 4,
train_blackout_et ["18:00", "19:45"], num_workers. `news:` quota_per_day 150.

## 10. Module layout
`models/train/` (device, trainer, loader, scaler, augment, calibrate, split, memmap, resources) ·
`models/registry.py` · `models/slots.py` (slot contracts + stubs) · `models/<slot>/` keeps its stub until its phase ·
`news/quota.py` · `labels/` market-label version · `features/transforms.py` (the hook).

## 11. Tests
- One per stub (its output shape and values), plus the slot chain run on the test DB.
- **The decisions match EXP-001's path with every stub in place** (the meta stub passes through).
- A stale or failed slot leads to NO TRADE.
- Trainer: a toy model trains on CPU (and on CUDA/MPS when present) with identical config. The scaler is fit on the train fold only (a leak test fails when it's fit on everything). Early stopping, seeds and calibration have unit tests.
- PP and EP parity tests against the one-device run (skipped without 2 GPUs).
- RAM guard refuses to start over the cap. Augmentation stays on training rows only, and labels are recomputed.
- Market labels: hand-computed SPY-vs-cash and BTC labels, plus their no-lookahead test.
- Registry: an active version round-trips, and a pin mismatch is refused. Quota: cap, dedup first, PIT.

## 12. Exit gate (MASTER_PLAN Phase 7)
The full daily cycle runs on paper with stubs in every slot. The shared trainer trains a toy model on CPU, MPS and
CUDA code paths with the same config, runs two toy jobs at once (one per GPU) within the RAM budget, and passes a PP
parity test split across both GPUs (D-060).

## 13. Build order (plan and agent structure per AGENTIC_WORKFLOW)
1. Migration 013, `configs/models.yaml` + config classes, market labels.
2. Registry + slot contracts + stubs + news quota; wire the chain into `rules_daily` (rules read `meta_scores`).
3. Shared trainer core (device, loader, scaler, trainer, early stopping, seeds, calibration).
4. Augmentation, memmap, RAM guard, GPU placement, PP/EP + parity tests, transform hook.
5. Verify pass, then the exit gate.
