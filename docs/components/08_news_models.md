# Component 08: News models (8a tokenizer + SVM, 8b LLM)

> Build spec from `docs/interrogation/08_news_models.md` (Q1–Q18, answered by Dom 2026-11-29) and D-071.
> Sources: `docs/spec/model_descriptions_v1.md` (Tokenizer, SVM, LLM), spec "News intake and filtering" and
> "LLM design", `docs/plan/MODEL_PLAN.md` §6. Where this doc and the spec disagree, this doc and D-071 win.
> **Nothing here is built before the Phase 7 gate passes** (the paper cycle through stubs, step G).

## 1. Purpose
Replace the two news stubs from Phase 7. The SVM scores every article's relevance into `article_relevance`.
The LLM digests the kept articles and outputs a per-feature Δ, which produces the news-adjusted feature version
that the vote models read. Everything trains on the shared trainer (`models/train/`).

## 2. Answers that change the spec (D-071)
| Topic | Spec / description said | Now |
|---|---|---|
| Tokenizer (Q1) | heading only | Our own **BPE, 32k vocab**, trained point-in-time on the corpus; shared by the SVM and the LLM. Not character-level |
| SVM model (Q2) | "SVM" + Kaiming + ReLU + MSE | As written: a **ReLU net, Kaiming normal, MSE on 0/1**, 2 × 256 hidden (config). A hinge-loss head is a later EXP |
| Relevance label (Q4) | next-day excess return > 2σ | **> 1.5σ** daily vol, excess vs SPY |
| LLM input (Q7) | "literally all of the data" | **Every asset, one token per feature (~72k numeric tokens)**. Fallback: the hybrid (§6.2), one config key |
| MoE (Q8) | 2-expert MoE | **One shared trunk + a language head + a Δ head**, fixed task routing; Δ reads the language output |
| Size (Q10) | d = 256 | **16 layers, 8 heads, d = 512, about 67M** (closes "LLM size") |
| Attention residual (Q12) | "Attention Residual" | The published *Attention Residuals* method, behind a flag: baseline first, then an EXP |
| Losses (Q13) | cross-entropy | CE for tokens, tickers and event; **sentiment binned + CE**; **Δ Huber** |
| Activation (Q14) | unspecified | **ReLU** (config key) |
| news_shock (Q16) | undefined | **‖Δ‖** of the asset's Δ vector |
| Events (Q16) | 5 types | 11 types (§6.5) |
| Speculative decoding (Q17) | in the list | **Dropped** unless LLM runtime becomes a problem |

## 3. Tokenizer (Q1)
- Byte-level BPE, 32,000 tokens + special tokens (`<pad> <bos> <eos> <num> <mask> <sep>`).
- Trained once per model version on the pretraining corpus (§7). Every article in it has `released_at` ≤ the
  training cutoff. The tokenizer file is saved as a model artifact with the registry version.
- Library: HF `tokenizers` (Apache-2.0, free; a new dependency, so it gets a DECISIONS entry at build time).

## 4. SVM relevance classifier (8a, Q2–Q6)
- **Input:**
  - TF-IDF over the week's closed n-gram vocab (§4.1),
  - plus a one-hot of the 5 news feeds (Q6),
  - plus BPE-token counts if they help (an EXP, off by default).
- **Model:**
  - Linear → ReLU → Linear → ReLU → Linear → sigmoid. Hidden 256, 2 layers, dropout from the defaults.
  - Kaiming normal (fan_in) on the linear layers. MSE loss on the 0/1 label.
  - Trained on the shared trainer: walk-forward, fit/val/cal split, early stopping, seeds.
- **4.1 Vocab (Q3):**
  - Rebuilt weekly from articles released up to that week (point-in-time).
  - Word 1–3-grams; keep the chi² top 5,000 against the label.
  - Versioned and stored as an artifact. It is a **closed** vocab: nothing outside it becomes a feature.
- **4.2 Label (Q4):**
  - An article is relevant if any tracked asset it mentions has a next-session excess return (vs SPY) with
    |r| > `label_sigma` (1.5) × its daily vol.
  - The label is known only after that session's close, so training uses only closed labels.
  - Articles with no tracked asset are unlabeled and excluded.
- **4.3 Output (Q5):**
  - `p_relevant` goes to `article_relevance` (Phase 7, insert-only, one row per article × model × version).
  - Keep set: `p ≥ keep_p` (0.5) plus the day's top `keep_top` (20) by p. It is derived at read time, so no tag
    column is needed.

## 5. Text transforms (Q18)
These are Phase 9c EXPs, not part of the 8a/8b baseline. Training fold only, in their own feature version.
Order: Spanish back-translation (opus-mt) first, then Mandarin, random word order and letters only. NLLB is not
used (non-commercial license).

## 6. LLM (8b)
### 6.1 Architecture (Q8, Q10, Q12, Q14)
- Decoder-only trunk based on Dom's nano-gpt_manual (`origin/manual-models`: `fundamentals/nano-gpt_manual/{prepare,train}.py`).
  16 layers, 8 heads, d = 512, FFN 4d with ReLU. Pre-norm, tied input/output embeddings.
- Init: Kaiming normal (fan_in, ReLU gain) on the FFN layers; PyTorch default for attention and embeddings.
- Residual: standard by default. `attn_residuals: true` switches on the *Attention Residuals* method (an EXP).
- Attention: SDPA/flash causal attention for training. bf16 on CUDA (fp32 on MPS), gradient checkpointing.

### 6.2 Input layout (Q7, Q9)
- Sequence: `<bos>` article BPE tokens `<sep>` numeric tokens.
- **Numeric token** = a learned projection of (value, feature-name embedding, asset embedding) → d.
  One token per (asset, feature) for every asset and every feature (~560 × 129), plus the 169 market
  features: **~72k tokens** (`llm.context: full`).
- **Hybrid fallback** (`llm.context: hybrid`):
  - The mentioned asset(s) keep one token per feature.
  - Every other asset is one summary token (a learned projection of its feature vector).
  - Market features stay one token each. About 2–3k tokens.
  - Switch when the full context OOMs at micro-batch 1 with checkpointing, or when the projected fine-tune time
    exceeds `llm.max_finetune_hours`. The switch is logged and gets a DECISIONS entry.
- **Two passes per article (Q9):**
  - Language pass: the numeric tokens are masked (zeroed, attention-masked out), so it is short.
  - Price pass: text and numbers, plus the language head's pooled output as a prefix token.

### 6.3 Heads and losses (Q13)
| Head | Pass | Output | Loss |
|---|---|---|---|
| LM | pretraining | next token | CE |
| tickers | language | multi-label over tracked assets | BCE |
| keywords | language | multi-label over the closed n-gram vocab (§4.1) | BCE |
| sentiment | language | `sentiment_bins` (21) over −1..1 | CE |
| event type | language | 11 classes (§6.5) | CE |
| Δ | price | per (asset, feature), from each numeric token (hybrid: the summary token → all 129) | Huber (`huber_delta`), clipped ±1.0 |

### 6.4 Δ application (spec, Q16)
- **news_shock** = ‖Δ‖₂ of the asset's Δ vector that day.
- Δ is applied only to assets in the day's top `delta_top_frac` (20%) by news_shock; otherwise Δ = 0.
- A "fresh catalyst" for the rules engine is an event in the last 5 days with news_shock in the top 5%.
- The adjusted values go to their own feature version, so raw rows are never touched.
- Before news history exists: Δ = 0 with `news_available` = 0.

### 6.5 Events
earnings, guidance, M&A, regulation, protocol upgrade, management change, legal/litigation, macro/Fed,
analyst rating, bankruptcy/delisting, other (the list is in config).

### 6.6 Injection defenses (spec, kept)
- Strip HTML and hidden text.
- Source whitelist and per-source caps.
- Clip Δ.
- A risk event when one article drives > `risk_article_share` (25%) of the day's total |Δ|.
- Keyword output only from the closed n-gram vocab. Article text is data, never instructions.

### 6.7 Inference KV cache (Q11)
- Our own paged KV cache (fixed blocks + block table) for generation. It is the base for EXP-006.
- Speculative decoding: dropped (Q17).

## 7. Pretraining (Q15)
- About 1.3B tokens:
  - about 1B FineWeb-Edu sample,
  - about 300M of EDGAR 10-K/10-Q/8-K text,
  - plus our news archive up to the training cutoff.
- Text only, context `pretrain_ctx` (2,048).
- It's a one-off multi-day job across both GPUs. It respects the RAM guard and the 18:00–19:45 training blackout.
  Checkpoints let it resume.
- The corpus build is a script that writes memmapped token shards. It needs no paid source.

## 8. DB (migration 015)
- `article_digest(article_id, model, version, tickers text[], keywords text[], sentiment, event_type,
  scored_at)`. Insert-only, with the mutation triggers.
- Δ rows go to `features` under the news-adjusted feature version (existing table, a new version).
- Risk events use the existing alert/risk-event path.

## 9. Config (`configs/models.yaml`, `news:` + `llm:` + `svm:` blocks)
- `svm:` hidden 256, layers 2, label_sigma 1.5, keep_p 0.5, keep_top 20, ngram {n: [1, 3], top_k 5000,
  rebuild: weekly}.
- `tokenizer:` vocab 32000.
- `llm:` layers 16, heads 8, d 512, activation relu, attn_residuals false, context full|hybrid,
  max_finetune_hours 48, pretrain_ctx 2048, pretrain_tokens 1.3e9, sentiment_bins 21, huber_delta, delta_clip 1.0,
  delta_top_frac 0.2, catalyst_top_frac 0.05, risk_article_share 0.25, events [...].

## 10. Module layout
`models/tokenizer.py` · `models/svm/` (vocab, label, model, job) · `models/llm/` (trunk, numeric embed, heads,
passes, kv_cache, pretrain corpus + job, infer) · `scripts/build_pretrain_corpus.py`.

## 11. Tests
- **Point-in-time:**
  - The tokenizer, the vocab and the labels use no row with `released_at` > the cutoff (a leak test fails when one
    is injected).
  - The label is unknown before the next close.
- **SVM:**
  - The keep rule (threshold plus top 20) on a hand case.
  - The one-hot covers the 5 feeds.
  - Rows are insert-only into `article_relevance`.
  - Validation log loss / AUC are logged.
- **LLM:**
  - Shapes for both passes.
  - Masking: the language-pass output doesn't change when the numbers change.
  - Δ is clipped to ±1.0; Δ = 0 outside the top 20%; news_shock = ‖Δ‖.
  - A risk event fires above the 25% share.
  - Keywords never leave the closed vocab.
  - Hybrid and full layouts produce the same head shapes.
  - Paged KV cache matches the naive cache bit for bit (greedy decode).
- A tiny-config LLM trains on CPU and CUDA with the same config (shared-trainer path).

## 12. Exit gate (MASTER_PLAN Phase 8)
SVM and LLM validation metrics logged; the Δ clip and risk-event tests pass; both stubs replaced, and the paper
cycle runs with the real SVM and LLM.

## 13. Build order
1. Migration 015, config blocks, tokenizer (the `tokenizers` dependency, D entry).
2. 8a: n-gram vocab + label + SVM + job; replace the SVM stub; metrics logged.
3. 8b: trunk port from nano-gpt_manual, numeric embedding, the two passes, heads + losses (tiny-config tests).
4. Pretraining corpus script + pretrain job (multi-day run).
5. Fine-tune on the full 72k context; fall back to the hybrid per §6.2 if needed.
6. Δ application, news_shock, defenses, paged KV cache; replace the LLM stub.
7. Verify pass (pytest + ruff + money-path/hard-rule review), then the exit gate.
EXPs queued: hinge SVM head, EXP-006 KV cache, EXP-007 size sweep around d = 512, Attention Residuals on/off,
GELU/SwiGLU, learned-router MoE, Phase 9c text transforms.
