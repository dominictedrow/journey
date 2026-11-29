# Phase 8 build plan (news models: 8a tokenizer + SVM, 8b LLM)

> Written by the main agent (Opus) in S20, 2026-11-29, from `docs/components/08_news_models.md` (D-071) and a
> scan of the Phase 7 code and the live DB. Subagents are disabled, so Main does every step.
> **Status: approved by Dom 2026-11-29 (D-072), all five decisions as recommended.** No code until the Phase 7 gate (step G,
> the first 18:30 run through the stubs) has passed.

## What the scan found
1. **There is almost no news history.**
   - `articles` holds 197 rows, all from 11-28 and 11-29 (5 feeds, about 100 a day).
   - Neither the SVM label (next-session excess return) nor the LLM fine-tune has anything to train on yet.
     At the current rate it takes about a month to reach about 2–3k labeled articles.
   - EDGAR is the only deep, free, point-in-time text source we already have. `collect/edgar.py` already reads
     `submissions/` with true acceptance times. 8-K text has exact `released_at`, the issuer by CIK, and item
     codes that map onto our event types. Decision (a).
2. **Three LLM heads have no training target.**
   - Δ (Huber): the spec says what Δ is used for, not what it's fit to. Decision (b).
   - Sentiment and event type: nothing labels them. Tickers come from `news/tag.py`, and keywords come from the
     closed vocab (present or not), so those two are fine. Decision (c).
3. **The shared trainer is 3-class only.** `train_one` hard-codes `cross_entropy` with `UP = 2`.
   - The SVM needs a `loss` argument: MSE on the sigmoid, binary.
   - The LLM doesn't fit the `(x: ndarray, y)` shape at all. It gets its own loop in `models/llm/train.py`,
     which reuses the Phase 7 pieces (`device`, `resources`, `memmap`, seeds, AdamW fused, clipping, autocast)
     but not `train_one`.
4. **Compute.**
   - Pretraining is about 6 × 67M × 1.3B ≈ 5e17 FLOPs. That is roughly **4–12 h on the 5070 alone**, not
     multi-day. So it doesn't need both GPUs or the PP split, and the 5060 stays free for the vote jobs.
     Decision (e).
   - The fine-tune at 72k context is the real cost. One price pass is about 2e14 FLOPs forward (attention
     dominates: 72k² × d × L), about 6e14 with backward, so about 10–15 s per article on the 5070.
     3k articles × 3 epochs comes to about 30–40 h, close to the 48 h cap. A timing probe in step 0 settles
     full vs hybrid **before** the long runs, not after.
5. **Nothing in the daily path generates text.** Every LLM output is a classification or regression head. The
   paged KV cache (§6.7) only serves generation, so it has no caller until EXP-006. Decision (d).
6. **Legacy tables.** `llm_outputs` (002) already has `keywords / sentiment / event_type`, but it has no
   model/version or tickers, and it isn't append-only. It's left unused, as `article_scores` was in Phase 7.
   `article_digest` is new (migration 015).
7. **Dependencies.** `tokenizers` isn't installed (new: Apache-2.0, D entry). `pyarrow`, `datasets`,
   `huggingface_hub`, `sklearn` and `trafilatura` are installed already. FineWeb-Edu is a free download from the
   HF hub (ODC-By), and it gets an `API_REGISTRY.md` row. Disk has 285 GB free; the shards need about 3 GB
   (uint16 tokens).
8. **`news_available`** isn't a feature yet. It goes into the news-adjusted feature version (step 6), as
   1 when the asset had ≥ 1 kept article in the window, else 0.

## Decisions for Dom
- **(a) News history.** My recommendation: add **EDGAR 8-K text** as a 6th source, `edgar_8k`, used for
  training only.
  - Fetch the primary document of every 8-K for tracked CIKs from about 2018 into `articles`. That's
    append-only, `released_at` = acceptance time, and tickers come from the CIK.
  - The SVM one-hot grows from 5 to 6 feeds.
  - The live slot activates only once `svm.min_labeled` (2,000) labeled RSS articles exist. Until then the
    stubs stay active, and the trained models are registered but not activated.
  - The alternative is RSS only and waiting about a month. In that case the Phase 8 exit gate ("the paper cycle
    runs with the real SVM and LLM") waits as well.
- **(b) The Δ target.** For each (asset, feature): (value at the next session's 18:00 grid − today's value) ÷
  that feature's train-fold std, clipped to ±1. It is known only after the next close (the same PIT rule as the
  SVM label). In words, the head predicts how much today's news moves each standardized feature. OK?
- **(c) Weak labels for sentiment and event.**
  - Sentiment = the mentioned asset's next-session excess return ÷ its σ, clipped to ±1, then binned into 21.
    It's market-implied, so no lexicon license is needed.
  - Event = the 8-K item code for `edgar_8k` (2.02 → earnings, 1.01/2.01 → M&A, 5.02 → management change,
    1.03 → bankruptcy, …). For RSS it's the `other` class unless a keyword rule from config matches.
  - Both are mapped in config. OK?
- **(d) Paged KV cache** moves to EXP-006 (it has no caller in the daily path). The §11 bit-for-bit test moves
  with it. OK?
- **(e) Pretrain on the 5070 alone**, with resume checkpoints, the RAM guard and the 18:00–19:45 blackout.
  OK?

Once approved, these go in DECISIONS as D-072, together with the `tokenizers` dependency.

## Steps
| # | Step | Files | Done when |
|---|---|---|---|
| 0 | **Probes.** (i) LLM timing: a random-weight 16 × 512 trunk, a full 72k price pass at micro-batch 1 with checkpointing, bf16 SDPA on the 5070: peak VRAM + s/article → projected fine-tune hours vs `max_finetune_hours`. The result sets `llm.context`. (ii) 8-K fetch: 20 filings through `trafilatura`, check text quality + the rate limit | `scripts/probe_llm_context.py`, `docs/research/llm_context_probe.md` | Report written; `context` default set |
| 1 | **Foundations.** Migration 015 (`article_digest`, insert-only + triggers) + migration test; `ModelsCfg` `svm:` / `tokenizer:` / `llm:` blocks (§9 + `min_labeled`, label maps from (c)); `models/tokenizer.py` (byte-level BPE 32k, trained only on rows ≤ cutoff, saved with the registry version) + the `tokenizers` dependency | `db/migrations/015_news_models.sql`, `common/config.py`, `configs/models.yaml`, `models/tokenizer.py`, `pyproject.toml`, tests | Leak test: one injected post-cutoff article changes nothing |
| 1b | **8-K backfill** (if (a) = yes): a `collect/edgar_8k.py` collector + backfill, append-only into `articles` | `collect/edgar_8k.py`, `tests/test_edgar_8k.py` | Backfill done; no duplicate `url_hash` |
| — | Dom's check of step 1, commit | | |
| 2 | **8a SVM.** `svm/label.py` (1.5σ excess vs SPY, `known_at` = the next close), `svm/vocab.py` (1–3-grams, chi² top 5k on the train fold only, weekly, closed), `svm/model.py` (2 × 256 ReLU, Kaiming, sigmoid + MSE), a `loss` hook in `train_one`, `svm/job.py` (weekly fit → register; daily score → `article_relevance`); `run_chain` calls the active SVM rather than `svm_stub` | `models/svm/*`, `models/train/trainer.py`, `models/slots.py`, tests | Validation log loss + AUC logged; keep rule on a hand case; label unknown before the close; the stub path is unchanged while nothing is activated |
| — | Dom's check of step 2, commit | | |
| 3 | **8b model.** Trunk port from nano-gpt_manual (`origin/manual-models`): pre-norm, tied embeddings, ReLU FFN 4d, Kaiming on the FFN, SDPA causal, `attn_residuals` flag (off). `numeric.py` (value × feature-name emb × asset emb → d; hybrid summary token). `passes.py` (language pass with numbers masked; price pass with the pooled language prefix). `heads.py` + losses (§6.3) | `models/llm/{trunk,numeric,passes,heads}.py`, `tests/test_llm_*.py` | Tiny config: shapes for both passes; changing the numbers doesn't change the language output; hybrid = full head shapes; trains on CPU, and on CUDA under `gpu` |
| — | Dom's check of step 3, commit | | |
| 4 | **Pretraining.** `scripts/build_pretrain_corpus.py` (FineWeb-Edu sample + EDGAR 10-K/10-Q/8-K text + news ≤ cutoff → tokenizer → uint16 memmap shards through `memmap.py`); `llm/train.py` (LM loop, resume, `resources` guard); launch the run | `scripts/build_pretrain_corpus.py`, `models/llm/train.py`, `API_REGISTRY.md` | Corpus ≈ 1.3B tokens; the run finishes; val loss curve in the EXP folder (EXP-008) |
| 5 | **Fine-tune.** Language heads + the Δ head on labeled articles (walk-forward, purge/embargo, closed labels only), at the `context` set in step 0. The trigger to switch to hybrid stays live (OOM, or projected hours > 48) → logged + a D entry | `models/llm/train.py`, `models/llm/data.py` | Validation metrics per head logged; registered |
| 6 | **Into the cycle.** `llm/infer.py`: kept articles → `article_digest` + Δ; news_shock = ‖Δ‖₂; apply Δ only to the top 20%; the catalyst flag (top 5%, 5 days); the risk event when one article > 25% of the day's \|Δ\|; HTML/hidden-text strip + source caps; adjusted values + `news_available` → `features` under the news-adjusted version; `run_chain` calls the active LLM rather than `llm_stub` | `models/llm/infer.py`, `models/slots.py`, tests | §11 tests: clip ±1, Δ = 0 outside the top 20%, news_shock, the 25% risk event, keywords inside the vocab, no-lookahead on the adjusted version |
| — | Dom's check of steps 4–6, commit | | |
| V | **Verify.** Full `pytest` (incl. `gpu`) + `ruff`; Main's own review of the money paths (the adjusted features feed the votes and the rules) and the hard rules (PIT, append-only, config numbers, no random splits, cross-platform) | | Clean |
| G | **Exit gate.** Activate the SVM + LLM; one 18:30 paper cycle runs on them (`article_relevance`, `article_digest`, adjusted features, `runs.model_versions`). Report → handoff | | MASTER_PLAN Phase 8 gate met |
| S | Dom scores; push on his OK | | |

Every step ends with `pytest` + `ruff` clean. Main commits after each check, staged by name.
EXPs queued (unchanged from §13): hinge SVM head, EXP-006 paged KV cache, EXP-007 size sweep, Attention
Residuals on/off, GELU/SwiGLU, learned-router MoE, Phase 9c text transforms.
