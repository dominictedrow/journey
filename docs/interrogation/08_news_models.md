# Questioning: Phase 8 · News models (8a tokenizer + SVM, 8b LLM)

> Ask Dom **one question at a time**. Record each answer under the question as `**A:**`. When every question is answered, write `docs/components/08_news_models.md`, covering interfaces, config keys, tests and acceptance criteria.
> Sources: `docs/spec/model_descriptions_v1.md` (Tokenizer, SVM, LLM), spec "News intake and filtering" and "LLM design", `docs/plan/MODEL_PLAN.md` §6.
> Dedup, SimHash and the quota were moved to Phase 7 (pipeline structure).

## 8a · Tokenizer
1. **Tokenizer:** your description has the heading but nothing under it. Pick one:
   - (A) train our own BPE on our corpus (finance + general);
   - (B) reuse GPT-2's BPE;
   - (C) character-level.
   Is it shared by the SVM, the LLM and the keyword vocabulary? And what vocab size?

   **A (Dom, 2026-11-29):** (A) our own BPE, trained on the corpus up to the training cutoff (point in time). One tokenizer, shared by the SVM and the LLM. Vocab **32k**: a bigger vocab now captures more terms up front, so drift in what words matter needs fewer retrains later. Character-level (C) is rejected: about 4× the sequence length is too much compute.

## 8a · SVM (relevance classifier)
2. **What kind of model?** The description (Kaiming normal init, ReLU, MSE loss) describes a small neural net, not a classic SVM. Classic SVMs have no init or activation and use a hinge loss. Pick one:
   - (A) a classic LinearSVC (squared hinge) on TF-IDF n-grams, ignoring init, ReLU and MSE;
   - (B) a neural net with ReLU hidden layers and Kaiming init, using an **SVM head** (hinge or squared-hinge loss, as in Tang 2013);
   - (C) exactly as written: a neural net with ReLU, Kaiming and **MSE** on a 0/1 target. Research: it works, but it trains worse than BCE or hinge.
   For (B) or (C): how many layers and how wide?

   **A (Dom, 2026-11-29):** (C), as written: a ReLU net with Kaiming normal init and MSE on the 0/1 target. Keep (B), the hinge-loss SVM head, as a later candidate (an EXP against C). Size: 2 hidden × 256 by default, in config (`configs/models.yaml`), pending Dom's confirmation.
3. **"N-gram made from all training":** rebuilt each week from every article released up to that week (point in time), with 1–3-grams, TF-IDF and chi² top 5,000, as in the spec. Confirm. Never from articles after the training cutoff.

   **A (Dom, 2026-11-29):** confirmed. Weekly point-in-time rebuild, word 1–3-grams, TF-IDF, chi² top 5,000. These are the SVM's input features. The 32k BPE (Q1) is the LLM's tokenizer and is shared with the SVM for any subword use. The keyword n-grams are word-level and kept separate.
4. **Labels:** keep the spec's automatic label, where "relevant" = an asset it mentions had a next-day excess return beyond 2× its daily vol?

   **A (Dom, 2026-11-29):** keep the rule but use **1.5×** daily vol: 2× leaves too few positives. The threshold lives in config. Excess is vs SPY; the label is known only after the next day closes (point in time). Articles that mention no tracked asset are unlabeled and left out of training.
5. **"Append a valid / non-valid tag" to each article:** `articles` is a raw table and append-only, so the tag goes in a new table, `article_relevance(article_id, svm_version, prob, tag)`, without editing the article row. Keep the spec's keep rule (P ≥ 0.5, always keep the top 20)?

   **A (Dom, 2026-11-29):** confirmed. Tags go to `article_relevance` (made in Phase 7), one row per article per SVM version, insert-only. Keep rule: P ≥ 0.5, plus the day's top 20 by P always kept. Both numbers in config.
6. **Source type** as an input feature (one-hot of the 5 feeds)? Confirm.

   **A (Dom, 2026-11-29):** yes, a one-hot of the 5 feeds next to the n-grams. A feed change already means a retrain (the n-gram rebuild).

## 8b · LLM
7. **"Literally all of the data from the data collection pipeline":** every article in the day's pool plus the full numeric snapshot. Numbers enter as one token per feature through a learned projection (spec), not as text. Which assets go in each pass: the asset the article mentions, the ~80 screened names, or every asset? What context length?

   **A (Dom, 2026-11-29):** **every asset**, one token per feature, with a **longer context (~8k tokens or more)**. Dom accepted about 8× the attention cost of a 1k context. The exact length follows from (assets × features + article tokens) and goes in config. The build must use flash/SDPA attention and gradient checkpointing to fit the 16 GB GPUs.

   **Revised (Dom, 2026-11-29), after the live DB was sized:** about 560 assets × about 129 features + 169 market features ≈ **72k numeric tokens**, not about 8k. Dom chose to **run the full ~72k context first**. **Fallback: the hybrid.** The mentioned asset(s) keep one token per feature. Every other asset gets one learned summary token, and the 169 market features stay one token each, for about 2–3k tokens. The switch happens if the full context fails (OOM at micro-batch 1 with checkpointing) or its projected fine-tune time exceeds a config cap. It is one config key. Pretraining is text-only at a normal context and is not affected.
8. **The 2-expert MoE:** your text reads as two experts:
   - (1) a **language** expert that outputs the passage digestion (tickers, keywords, sentiment, event type);
   - (2) a **price-modification** expert that outputs Δ per feature and also reads expert (1)'s output.
   Since (2) consumes (1)'s output, this is a two-stage model, not a classic learned-router MoE. Pick one:
   - (A) a shared trunk with two expert heads and a fixed route by task;
   - (B) a learned top-1 router over 2 expert FFNs in every layer, plus the two-stage output;
   - (C) two separate stacked models.

   **A (Dom, 2026-11-29):** (A): one shared trunk with a language head and a Δ head, fixed task routing. The Δ head reads the language head's output, so language runs first and price second. The learned-router MoE (B) is a later EXP candidate.
9. **"Number data zeroed when articles are passed":** in the language pass the numeric tokens are zeroed (masked), and in the price pass both are present. Is that the meaning?

   **A (Dom, 2026-11-29):** yes. Language pass: numeric tokens masked, text only. Price pass: text and numbers, plus the language head's output. Two trunk passes per article; the language pass is short (no numeric tokens).
10. **Size:** 16 layers, 8 heads, d = 256 is about 12.6M parameters in the blocks plus the embeddings. That's ~25M with a 50k vocab, well under the spec's 50–125M. Accept it? This closes the carried "LLM size" question, and EXP-007 becomes a sweep around it.

   **A (Dom, 2026-11-29):** widen: **16 layers, 8 heads, d = 512**, about 67M parameters (~50M blocks + ~16M tied 32k embeddings), inside the spec's 50–125M. This closes the carried "LLM size" question. EXP-007 sweeps around d = 512. About 3–4× the step compute of d = 256 at the ~8k context; fit by bf16, SDPA/flash and gradient checkpointing.
11. **PagedAttention:** it manages the KV cache during **generation** (block tables, as in vLLM), and training uses ordinary causal attention (SDPA/flash). Proposal: build a paged KV cache for inference, which is also the frame for the KV-cache experiment EXP-006. OK?

   **A (Dom, 2026-11-29):** OK. Training uses SDPA/flash causal attention. Inference uses our own paged KV cache (block table) for generating the digestion output, and that cache is the base for EXP-006. Expect a modest gain (long prefill, short generation).
12. **"Attention Residual":** see research note §6.2. Do you mean (A) the standard residual connection around each attention block, or (B) the published *Attention Residuals* method, where each layer attends over earlier layers' outputs in place of a plain residual add? If (B), is the plan baseline first, then (B) as an EXP?

   **A (Dom, 2026-11-29):** (B), the published *Attention Residuals* method. Order (default, Dom didn't object): standard-residual baseline first, then (B) as an EXP, kept if it beats the baseline on validation. The switch is a config flag.
13. **Loss:** cross-entropy fits next-token pretraining and the classification heads (tickers, event type). Sentiment (−1..1) and Δ are numbers. Should they be (A) binned and trained with CE, or (B) regression (MSE/Huber) heads?

   **A (Dom, 2026-11-29):** mixed. CE for next-token, tickers and event type. **Sentiment binned + CE** (bin count in config, default 21). **Δ by a Huber regression head** (δ in config), clipped to ±1.0.
14. **Init:** Kaiming for the MLP/FFN parts, PyTorch default for attention. Is this as written, and which Kaiming mode (fan_in, ReLU gain)? Note the FFN activation isn't specified: GELU?

   **A (Dom, 2026-11-29):** **ReLU** FFN activation, with Kaiming normal (fan_in, ReLU gain) on the FFN layers and PyTorch's default init for attention and embeddings. The activation is a config key, so GELU/SwiGLU can be tried later as an EXP.
15. **Pretraining corpus:** which general English set (e.g. a FineWeb-Edu sample), which finance text (SEC filings, our archive), how many tokens? Reuse your nano-gpt_manual code on `manual-models` as the base?

   **A (Dom, 2026-11-29):** ~1.3B tokens (~20 per parameter): ~1B FineWeb-Edu sample + ~300M EDGAR filing text (10-K/10-Q/8-K) + our news archive before the training cutoff. Base the trunk and loop on nano-gpt_manual (`manual-models`), adapted to the shared trainer and the 32k BPE. Pretraining is a one-off multi-day job on both GPUs.
16. **Outputs carried over from the spec:** Δ clipped to ±1.0 and applied only to the top 20% by news_shock. How is news_shock defined (max |sentiment| × relevance, or the norm of Δ)? Keep the event taxonomy (earnings, guidance, M&A, regulation, protocol upgrade) or add types? Keep the injection defenses as written?

   **A (Dom, 2026-11-29), news_shock:** (B), the norm of the asset's Δ vector. Δ applies to the day's top 20% by it, and a "fresh catalyst" is the top 5%.
   **A (Dom, 2026-11-29), events:** all of them: earnings, guidance, M&A, regulation, protocol upgrade, management change, legal/litigation, macro/Fed, analyst rating, bankruptcy/delisting, plus "other". The list lives in config.
   **A (Dom, 2026-11-29), defenses:** keep all five as written (strip HTML/hidden text; source whitelist + per-source caps; clip Δ; a risk event if one article drives > 25% of the day's |Δ|; closed n-gram vocab).
17. **Speculative decoding:** it needs a small draft model (e.g. a 2–4 layer copy) and only speeds up generation. Make it an EXP after the LLM works?

   **A (Dom, 2026-11-29):** **dropped**. Not built and no EXP, unless LLM runtime becomes a problem (e.g. the nightly news pass misses its slot).
18. **Text transforms (your list):** random word order, letters only, Spanish or Mandarin translation. Are these augmentations for the SVM and LLM training sets (training fold only, a separate feature version), run as EXPs in Phase 9c? Research ranks back-translation (Spanish first) as the only one likely to help. Free local translators exist (opus-mt, NLLB-600M (non-commercial license), M2M100).

   **A (Dom, 2026-11-29):** agreed. All four run as pre-registered Phase 9c EXPs, as training-fold-only augmentations in their own feature version. Spanish back-translation goes first, using opus-mt (permissive license). NLLB is avoided because of its non-commercial license. Random word order and letters only are expected to hurt (they lose word order and numbers), but still run as EXPs.
