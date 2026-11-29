# Phase 8 step 0: LLM context and 8-K fetch probes (S20, 2026-11-29)

Script: `scripts/probe_llm_context.py` (`timing`, `edgar`). Env: conda `ai`, torch 2.11+cu128, RTX 5070 (12 GB).

## (i) LLM timing: one fine-tune step at micro-batch 1
Setup: a random 16 × 512 trunk (8 heads, ReLU FFN 4d, pre-norm, 67.1M params, vocab 32k), bf16 autocast, gradient
checkpointing per block, fused AdamW. Each step is a language pass (512 text tokens) followed by a price pass
(pooled prefix + text + numeric tokens), with Huber loss on a per-token Δ head. Timings are the mean of 3 steps
after one warm-up step.

| Layout | Tokens | SDPA kernel | s / article | Peak VRAM | 3k × 3 epochs |
|---|---|---|---|---|---|
| hybrid | 3,514 | mem-efficient | 0.19 | 1.11 GiB | 0.5 h |
| **full** | 72,923 (560 × 129 + 169 + text) | mem-efficient | **15.69** | 4.84 GiB | **39.2 h** |

- **The Windows torch build has no flash attention** ("Torch was not compiled with flash attention"). The
  memory-efficient kernel runs instead. VRAM is not the limit: the full layout fits at 40% of the card. Compute is
  the limit (attention is O(T²)).
- The full layout fits the 48 h cap **only for about 3k articles** (the RSS-only case the plan's numbers assumed).

## (ii) 8-K fetch through the shared HttpClient (8 req/s limiter)
- 20 primary documents from 5 large caps in 2.8 s (7.2/s, including the submissions calls). No errors.
- trafilatura returns 1.3–10k characters for every filing (0 empty).
- **Hidden inline-XBRL header leaks into the text**, for example `false000032019300003201932026-11-02…us-gaap:CommonStockMember`.
  The collector has to drop `ix:header` / `display:none` before extraction. This is the §6.6 hidden-text rule.
- **Earnings 8-Ks (item 2.02) are mostly a cover page.** The press release is in **Exhibit 99.1**. The collector
  should fetch EX-99.x from the filing index and append it to the article text.
- Volume: 15 large caps average **9.2 8-Ks per company-year** over 2018–2025. That is a floor, because the
  `recent` page caps at 1,000 filings. For about 500 equities × 8 years that comes to **≈ 37k 8-Ks**.
  At 8 req/s, with about 1.5 requests per filing for the exhibits, the backfill takes **about 2–3 h**.

## Projection with the D-072 training set (8-Ks + RSS)
| Layout | 37k articles × 3 epochs | 37k × 1 epoch |
|---|---|---|
| full | ≈ 484 h | ≈ 161 h |
| hybrid | ≈ 5.9 h | ≈ 2 h |

**Under §6.2's rule (projected hours > `max_finetune_hours`), the full layout is over the cap by about 10×, so
the default is `llm.context: hybrid`.** Dom approved the switch (D-073), and step 1 sets it in `configs/models.yaml`.
