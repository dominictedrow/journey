# Research: Scientific Paper to Content Agent

Checked on 2026-12-31. Items marked **UNVERIFIED** were not confirmed against a primary source or were not tested. Package versions come from the PyPI JSON API (https://pypi.org/pypi/<name>/json); nothing was installed or run.

## 0. Bottom line

- Plain Python pipeline, no LangGraph.
- Permissively licensed ingestion (`pypdfium2`), one canonical path: PDF (also for arXiv links). arXiv HTML is a stretch parser.
- Grounding by **sentence ID + verbatim quote, verified in our own code**. It works identically on the CLI and API backends.
- Deterministic number/unit check first, then one small local verifier, then at most one repair round, then drop the sentence.
- API-key backend is the default for public users. The `claude -p` backend is opt-in, local, personal use.
- Repo licence MIT or Apache-2.0 is possible only if PyMuPDF is kept out.

## Recommended stack

Python **3.12** (satisfies every pin below; `pint` 0.26 needs >=3.12, many others >=3.11).

Core:

| Package | Version | Licence | Use |
|---|---|---|---|
| `anthropic` | 2.25.0 | Apache-2.0 | API backend (depends on `httpx2`) |
| `pydantic` | 2.14.4 | MIT | schemas, validation of both backends |
| `pypdfium2` | 5.16.1 | BSD-3 / Apache-2.0 | text, char boxes, page rendering |
| `rapidfuzz` | 4.0.1 | MIT | fuzzy quote alignment |
| `streamlit` | 1.69.0 | Apache-2.0 | UI |

Optional extras:

| Extra | Packages | Use |
|---|---|---|
| `verify` | `torch==2.16.0`, `transformers==5.27.1` | local verifier |
| `html` | `lxml==6.2.1` | arXiv HTML parser |
| `dev` | `pytest==9.2.0`, `ruff==0.17.8` | tests, lint |
| `viewer` | `streamlit-pdf-viewer==0.0.30` (Apache-2.0) | only if page images are not enough |

Use the standard library for the CLI (`argparse`), downloads (`urllib`), subprocess and X character counting. That avoids `typer`, which shipped four releases on 2026-12-30/31.

```
pip install anthropic==2.25.0 pydantic==2.14.4 pypdfium2==5.16.1 rapidfuzz==4.0.1 streamlit==1.69.0
pip install torch==2.16.0 transformers==5.27.1        # extra: verify
pip install lxml==6.2.1 pytest==9.2.0 ruff==0.17.8    # extras: html, dev
```

Verifier model: `lytang/MiniCheck-Flan-T5-Large` (MIT), loaded with plain `transformers`. Light alternative: `vectara/hallucination_evaluation_model` (Apache-2.0).

Environment note: use a dedicated conda env (for example `ceo_stim`, 3.12) instead of a shared one, so the other projects' pins cannot collide.

## Do not use

| Item | Reason |
|---|---|
| `pip install minicheck` | The PyPI package named `minicheck` is an unrelated explicit-state model checker. The research code installs from GitHub only (https://github.com/Liyan06/MiniCheck), and it is not needed. |
| `pymupdf`, `pymupdf4llm`, `pymupdf-layout` in a permissive repo | AGPL-3.0 or commercial (see 1.2). |
| `marker-pdf` / `surya-ocr` | Pins `anthropic<1` and `rapidfuzz<4`, both incompatible with the stack. Model weights are OpenRAIL-M with revenue limits. Heavy. |
| `docling` as a default on 8 GB | Reported peak about 6 GB (see 1.1). Fine as an opt-in later. |
| GROBID | Java/Docker service; too much setup for this MVP. Windows support "not currently guaranteed". |
| `pdftext` alongside `pypdfium2==5.16.1` | pdftext 0.7.1 pins `pypdfium2==5.10.1`. |
| `claude --bare` for the subscription backend | Bare mode does not read the claude.ai login. |
| LangGraph | Linear pipeline with one bounded retry does not need a graph runtime. |
| `twitter-text-parser` | Last release 2023-05; write the ~40-line counter from X's v3 config. |
| `yzha/AlignScore` | 2 to 4.9 GB checkpoints, lower accuracy than MiniCheck. |
| `PatronusAI/glider`, `bespokelabs/Bespoke-MiniCheck-7B` | Non-commercial (CC BY-NC) and large. Bespoke licence as reported by a secondary tracker; the HF API returned none. |
| SciFact data in released model weights or in the repo | CC BY-NC 2.0 on Hugging Face. |
| Scraping arXiv `/src` or `/e-print` | Disallowed in https://arxiv.org/robots.txt. |

---

## 1. PDF and arXiv ingestion

### 1.1 Options

| Option | Licence | Two-column | Equations | Figures/captions | 8 GB | Verdict |
|---|---|---|---|---|---|---|
| `pypdfium2` | BSD/Apache | Follows content-stream order; usually right for LaTeX PDFs (**UNVERIFIED**, test it) | Garbled glyph runs | Caption text only | Very light | **Default** |
| `pypdf` 7.4.2 | BSD-3 | Similar, weaker positions | Poor | Caption text only | Very light | No char boxes as convenient; skip |
| `pymupdf` 2.3 + `pymupdf4llm` | AGPL/commercial | Layout model, good | Limited | Captions, image extraction | Light (ONNX, CPU) | Best quality/weight, licence problem |
| `docling` 2.159.2 | MIT code; models have own licences | Good layout | Optional formula model | Good | Heavy | Opt-in later |
| `marker-pdf` 2.2.1 | Apache code, OpenRAIL-M weights | Good | Good | Good | Heavy | Conflicts, skip |
| GROBID | Apache-2.0 | Excellent structure, gives PDF coordinates | Weak (**UNVERIFIED**) | Caption structure | JVM service | Skip |
| arXiv HTML (LaTeXML) | paper's licence | Not an issue | TeX in MathML `alttext` | `ltx_caption` elements | Trivial | **Stretch**; best for equations |
| arXiv LaTeX source | paper's licence | n/a | Exact | Exact | Trivial | Robots disallows `/src`, `/e-print`; macro expansion is fragile |

Quality cells are a design judgement, not a benchmark I ran (**UNVERIFIED**). Sources:
- Docling technical report: about 6.16 GB peak RSS on 225 pages with the native backend, about 2.42 GB with the pypdfium backend (older version): https://arxiv.org/html/2408.09869v5
- One project reports >6 GB for one page of a JBIG2 scan on 8 GB: https://github.com/saibal-roy/docling-batch-extract
- Docling licence note: https://github.com/docling-project/docling
- marker/surya licences: https://pypi.org/project/marker-pdf/ , https://pypi.org/project/surya-ocr/ (weights: modified OpenRAIL-M, free for research, personal use and startups under $5M)
- GROBID: https://github.com/grobidOrg/grobid
- arXiv HTML is "experimental" and not every paper converts: https://info.arxiv.org/about/accessible_HTML.html

HTML pages for five CC BY demo candidates returned 200 on 2026-12-31. They have no page numbers, so HTML grounding anchors must be block IDs (for example `S3.p2`). Design the anchor as `(block_id, start, end, page | None)` from the start.

Scanned PDFs: out of scope. Detect near-empty text and say so.

### 1.2 PyMuPDF and the AGPL

- PyMuPDF is dual licensed AGPL-3.0 / Artifex commercial: https://pypi.org/project/pymupdf/
- Since 2026-08-10 (PyMuPDF4LLM 1.28.2) the layout component is AGPL too (previously PolyForm Noncommercial): https://pymupdf.io/blog/open-source-all-the-way-down-pymupdf4llm-goes-fully-agpl . In 2.x the code reportedly ships inside the `pymupdf` wheel; `pymupdf4llm==2.3` pins `pymupdf==2.3`.
- GNU FAQ for GPL libraries: the module may be under a compatible licence, but "the work as a whole must be licensed under the GPL": https://www.gnu.org/licenses/gpl-faq.html#IfLibraryIsGPL . AGPL adds section 13: users interacting with a modified version over a network must be offered the source: https://www.gnu.org/licenses/agpl-3.0.html
- Practical meaning: a public repo that imports PyMuPDF should be distributed as AGPL-3.0 as a combined work; a hosted paid version must publish its source or buy a commercial licence. Keeping it out keeps every option open. This is not legal advice.

### 1.3 arXiv rules

- API terms (https://info.arxiv.org/help/api/tou.html): at most one request every three seconds, one connection, across all your machines. Metadata is CC0. E-prints may be used for personal or research purposes; do not store and serve them from your own servers unless the licence permits; redistribution needs the copyright holder's permission; do not imply arXiv endorsement.
- robots.txt asks `Crawl-delay: 15` for `/abs`, `/pdf`, `/html`: https://arxiv.org/robots.txt . For programmatic bulk use arXiv points to `export.arxiv.org`: https://info.arxiv.org/help/bulk_data.html
- 2026 reports of 429s even under 3 s exist (secondary): back off and cache.
- Licences (https://info.arxiv.org/help/license/index.html): CC BY, CC BY-SA, CC BY-NC-SA, CC BY-NC-ND, CC0, and the default non-exclusive licence, which limits third-party reuse.
- **Licence detection:** OAI-PMH returns a `<license>` element (verified): `https://oaipmh.arxiv.org/oai?verb=GetRecord&identifier=oai:arXiv.org:<id>&metadataPrefix=arXiv`. The Atom query API response did not contain it.
- Product policy: write summaries in our own words for any paper; keep quoted spans short; show verbatim figures only for CC BY / CC0 (and note third-party material inside figures); always attribute and link to the abstract page. Never commit non-CC PDFs or extracted text to the repo.

## 2. Grounding

### 2.1 Pattern

1. Extract text per page with a char-index map. Normalise a copy (NFKC for ligatures, de-hyphenate line breaks, collapse whitespace, unify quotes and dashes) and keep `norm_index -> raw_index`.
2. Split into sentences with stable IDs (`p3.s12`).
3. LLM returns, per claim: `claim`, `sentence_ids`, `quote` (verbatim).
4. Code verifies: exact find of the normalised quote near the given IDs; else `rapidfuzz.fuzz.partial_ratio_alignment` with a high threshold (start at 92, tune on the benchmark) **and** every number in the quote must match exactly. Fail means the claim is discarded.
5. Writer sees only verified claims with IDs `C1..Cn`; every output sentence must list claim IDs. Code rejects unknown IDs and uncited factual sentences.
6. Store `(page, char_start, char_end, bboxes)`.

Never trust a model-supplied offset or page number.

### 2.2 Anthropic Citations API

https://platform.claude.com/docs/en/build-with-claude/citations
- PDFs are chunked into sentences; citations give **page numbers only** (`page_location`). Plain text gives character offsets; custom content gives block indices. Images in PDFs cannot be cited.
- **Incompatible with structured outputs** (400 error).
- `cited_text` does not count toward output tokens.
- API only: it gives nothing to the CLI backend.

Decision: not in the MVP. Optional later: send our sentences as custom content blocks so block index equals sentence ID.

### 2.3 Highlighting in Streamlit

- Simplest and most robust: render the cited page with `pypdfium2` to an image, draw translucent rectangles from the char boxes, show with `st.image` beside the post. No extra component.
- Interactive option: `streamlit-pdf-viewer` supports `annotations` and `scroll_to_annotation`: https://github.com/lfoppiano/streamlit-pdf-viewer . Its origin is top-left, PDF's is bottom-left, so flip y.
- Mapping between PDFium's text-string indices and char-box indices can differ where PDFium inserts generated characters (**UNVERIFIED**): write a test that round-trips a quote to boxes before building the UI.

## 3. Faithfulness checking

### 3.1 Small verifiers

LLM-AggreFact balanced accuracy, no per-dataset threshold tuning (https://arxiv.org/html/2404.10774): MiniCheck-FT5 74.7, MiniCheck-RoBERTa 72.7, MiniCheck-DeBERTa 72.6, AlignScore 70.4, GPT-4 75.3, Claude 3 Opus 74.1. These are 2024 baselines, and the benchmark is not specific to scientific papers.

| HF id | Licence | Weights on disk | Notes |
|---|---|---|---|
| `lytang/MiniCheck-Flan-T5-Large` | MIT | 3.13 GB (fp32) | **Default.** Run sentence by sentence; load fp16 on MPS |
| `lytang/MiniCheck-RoBERTa-Large` | MIT | 1.42 GB | 512-token context |
| `vectara/hallucination_evaluation_model` (HHEM-2.1-Open) | Apache-2.0 | 0.44 GB | Card: <600 MB RAM, about 1.5 s per 2k tokens on x86 CPU; needs `trust_remote_code=True` (pin `revision=`); code notes transformers>=5 support |
| `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` | MIT | 0.87 GB | Generic NLI |
| `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` | MIT | 0.37 GB | Generic NLI |
| `tasksource/ModernBERT-base-nli` / `-large-nli` | Apache-2.0 | 0.60 / 1.58 GB | Long context |
| `KRLabsOrg/lettucedect-large-modernbert-en-v1` | MIT | 1.58 GB | Token/span level, RAG-trained |
| `KRLabsOrg/lettucedect-v2-qwen-2b` | Apache-2.0 | about 2B params | Newer (mid-2026), span detector; card shows vLLM serving, not Mac-friendly |
| `ibm-granite/granite-guardian-4.1-8b` | Apache-2.0 | about 17 GB | Too big for 8 GB Mac |

Sizes/licences from the HF API (for example https://huggingface.co/api/models/lytang/MiniCheck-Flan-T5-Large). HHEM card: https://huggingface.co/vectara/hallucination_evaluation_model (RAGTruth-Summ balanced accuracy 64.4, RAGTruth-QA 74.3). Scores across these cards use different metrics and are not comparable.

MiniCheck Flan-T5 usage, from https://github.com/Liyan06/MiniCheck/blob/main/minicheck/inference.py: input `"predict: " + document + tokenizer.eos_token + claim`, `max_length=2048`, decoder input id 0, softmax over logits at token ids `[3, 209]`; index 1 is P(supported). The document is the cited sentences plus one neighbour on each side, not the whole paper.

Treat the threshold as a tunable: calibrate on the benchmark in section 8.

### 3.2 Deterministic numeric checks

For each output sentence, against its cited spans:
- Extract numbers with sign, percent, multiplier ("3x", "threefold"), units, ranges, p-values, `k/M/B` suffixes. Normalise thousands separators and scientific notation.
- Every output number must occur in the evidence, or be an allowed rounding (state the rule, for example same value at the output's precision).
- Distinguish **percent from percentage points**; relative from absolute change.
- Flag derived numbers ("2x faster" computed by the model): reject unless literally present.
- Also check: comparison direction words (higher/lower, outperforms), negation flips, hedge loss ("may", "suggests" becoming "proves"), causal upgrades ("associated with" to "causes"), and names of datasets/models not in the source.

Start with regex and a small unit table. `pint` or `quantulum3` only if the benchmark shows a need.

### 3.3 LLM critic loops

- Critical survey (TACL 2024): no convincing evidence that self-correction from the model's own prompted feedback works in general tasks; it works with reliable **external** feedback, in verifiable sub-tasks, or after large fine-tuning. https://arxiv.org/html/2406.01297v3
- So the critic gets external signals (quote mismatch, number mismatch, low verifier score) and fixes only flagged sentences. An LLM judge, if used, runs in a fresh context with only claim + evidence.
- Bounds: max 1 repair round; then drop the sentence; fixed call budget per paper; repaired text is re-checked by the same deterministic gates.

## 4. Claude CLI headless backend

Local CLI seen: `claude` 2.1.358.

### 4.1 Flags

Docs: https://code.claude.com/docs/en/headless , https://code.claude.com/docs/en/cli-reference

- `-p`; `--output-format json` (check `is_error`; `result`, `total_cost_usd` which is a client-side estimate).
- `--json-schema '<schema>'` puts output in `structured_output`; the field is absent if no valid output, so check it. `format` is not enforced.
- `--tools ""` disables built-in tools; add `--disallowedTools "mcp__*"` and `--strict-mcp-config` for MCP; `--disable-slash-commands`.
- `--system-prompt` / `--system-prompt-file` replace the whole system prompt.
- `--model` (alias or full id), `--fallback-model`, `--effort low|medium|high|xhigh|max`.
- `--max-turns` (print mode, no default limit), `--max-budget-usd` (can overshoot).
- `--no-session-persistence` (some session files are still written).
- `--safe-mode`: disables CLAUDE.md, skills, plugins, hooks, MCP and other customisations while "auth ... work[s] normally". **Important**: without it a developer's personal global instruction file is loaded into generation and can leak personal details into posts.
- `--bare`: skips the same discovery but **never reads OAuth/keychain**; auth is only `ANTHROPIC_API_KEY` or `apiKeyHelper`. The docs say `--bare` "will become the default for `-p` in a future release", which could break this backend. Watch the changelog.
- Stdin is capped at 10 MB. SIGTERM exits 143 with no result recorded.

Suggested invocation (**UNVERIFIED as a combination**; smoke-test it, especially `--json-schema` with `--tools ""` and any `--max-turns` value, since structured output may need more than one turn):

```python
env = {k: v for k, v in os.environ.items()
       if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}
cmd = ["claude", "-p", "--safe-mode",
       "--tools", "", "--strict-mcp-config", "--disallowedTools", "mcp__*",
       "--disable-slash-commands", "--no-session-persistence",
       "--system-prompt", SYSTEM, "--model", model,
       "--output-format", "json", "--json-schema", json.dumps(schema)]
proc = subprocess.run(cmd, input=prompt, capture_output=True, text=True,
                      env=env, cwd=empty_tmpdir, timeout=300)  # no shell=True
```

Handle: non-zero exit, `TimeoutExpired`, non-JSON stdout, `is_error`, missing `structured_output`, usage-limit errors. Validate with Pydantic regardless. Paper text goes through stdin, never argv. Without the env scrub, `-p` **always** uses `ANTHROPIC_API_KEY` when set (https://code.claude.com/docs/en/authentication).

### 4.2 Terms

Quotes from https://code.claude.com/docs/en/legal-and-compliance :
- "Advertised usage limits for Pro, Max, and Ultra plans assume ordinary, individual usage of Claude Code and the Agent SDK."
- "**OAuth authentication** is intended exclusively for purchasers of Claude Free, Pro, Max, Ultra, Team, and Enterprise subscription plans and is designed to support ordinary use of Claude Code and other native Anthropic applications."
- "**Developers** building products or services that interact with Claude's capabilities, including those using the Agent SDK, should use API key authentication through Claude Console or a supported cloud provider. Anthropic does not permit third-party developers to offer Claude.ai login into their own applications, or to route requests through Free, Pro, Max, or Ultra plan credentials on behalf of their users. Moreover, developers may not collect, store, or intermediate Claude.ai credentials or session tokens"
- "Nor does it prevent an end user from signing in to the unmodified Claude Code binary with their own Claude subscription"

Consumer Terms (https://www.anthropic.com/legal/consumer-terms, effective 2025-10-08) prohibit accessing the services by automated means "Except when you are accessing our Services via an Anthropic API Key or where we otherwise explicitly permit it", and say "You also may not make your Account available to anyone else." `claude -p` scripting is documented, and the help centre says Agent SDK and `claude -p` usage still "draw from your subscription limits" (an announced June 2026 split was paused): https://support.claude.com/en/articles/15036540-use-the-claude-agent-sdk-with-your-claude-plan

Reading (not legal advice):
- OK: the repo owner running the tool locally on their own login.
- Not OK: hosting a demo or service that uses that login; accepting others' tokens or `setup-token` output.
- Grey: publishing a CLI backend that shells out to each user's own unmodified `claude`. Make it opt-in, label it "local personal use", default public users to the API key, and do not use Anthropic/Claude names or logos in the product name.

Also: Max and Ultra plans include monthly API credits ($100 / $200, no rollover, claimable via a linked Console organisation), usable for the API backend but not for Claude Code: https://platform.claude.com/docs/en/about-claude/api-credits-for-subscribers . If the developer is on one of these plans, a free-to-them API key is possible.

## 5. Anthropic API backend

Models and USD per million tokens (https://platform.claude.com/docs/en/about-claude/pricing):

| Model id | Input | 5m cache write | Cache read | Output |
|---|---|---|---|---|
| `claude-opus-5-6` | 4.00 | 5.00 | 0.20 | 20.00 |
| `claude-sonnet-5-6` | 2.00 | 2.50 | 0.10 | 10.00 |
| `claude-haiku-5-5` (prompts <=100k) | 0.10 | 0.125 | 0.01 | 0.50 |

Batch API: 50% off. Default to `claude-opus-5-6`, expose `--model`; Sonnet and Haiku are cheaper choices to justify with the benchmark.

API notes:
- Structured output: `output_config.format` or `client.messages.parse(output_format=PydanticModel)`. String-length constraints are not enforced, so check lengths in code. Check `stop_reason` (`refusal`, `max_tokens`, `schema_enforcement_failed`) before parsing. https://platform.claude.com/docs/en/build-with-claude/structured-outputs
- On 5.6 models thinking cannot be disabled; control with `output_config.effort` (default `medium`). Do not send `temperature`/`top_p`/`top_k` or assistant prefill; forced `tool_choice` returns 400.
- Consider server-side `fallbacks="default"` with beta `server-side-fallback-2026-07-01` for refusals.
- Prompt caching: put the sentence-numbered paper first with `cache_control: {"type": "ephemeral"}`, per-step instructions after. Changing `output_config.format` invalidates the cache for the thread, so verify with `usage.cache_read_input_tokens`; one shared schema across steps helps.
- PDF input: up to 600 pages and 128 MB; per page about 1,500-3,000 text tokens plus up to 1,568 image tokens. https://platform.claude.com/docs/en/build-with-claude/pdf-support . Send extracted text, not the PDF (cheaper, offsets match, no invisible-layer surprises).
- Auth for local development: `ant auth login` (Console account) or `ANTHROPIC_API_KEY`.

**Cost estimate per 15-page paper** (assumption, not measured: about 48k input and 10k output tokens over 4 calls, no caching, thinking included in output):

| Model | Estimate |
|---|---|
| Opus 5.6 | about $0.39 |
| Sonnet 5.6 | about $0.20 |
| Haiku 5.5 | about $0.01 |

Log real `usage` and replace these numbers in the README.

## 6. Prompt injection from PDFs

Threat is real: 18 arXiv manuscripts with hidden reviewer prompts (https://arxiv.org/abs/2507.06185); white and tiny text survives common parsers (https://arxiv.org/pdf/2509.10248). OWASP notes there may be no fool-proof prevention: https://genai.owasp.org/llmrisk/llm01-prompt-injection/

Defences, in order of value:
1. No tools for the model, ever (`--tools ""`; no API tools). Nothing auto-posts.
2. Put paper text in delimited data blocks, stated as untrusted; instructions in the system prompt.
3. Schema-constrained output plus the grounding gates: an injected "praise this paper" has no supporting claim unless the hidden sentence is cited.
4. Hidden-text filter: drop or flag characters with invisible render mode, near-zero font size, white fill on white, zero opacity, or boxes outside the page (PDFium raw API: `FPDFText_GetFontSize`, `FPDFText_GetFillColor`, text render mode). Exact calls **UNVERIFIED**. Also check HTML for hidden or white styling.
5. Flag instruction-like sentences ("ignore previous instructions", "as an AI", "give a positive review") and exclude them from citable evidence; show a warning.
6. Output filter: no URLs, @handles or hashtags that are not from our own template or present in metadata.
7. UI: never put paper or model text into `unsafe_allow_html`.
8. Human review before export. Ship 3 attack PDFs as tests.

## 7. Platform rules

### X
- 280 weighted characters; URL = 23; each emoji = 2 (including ZWJ sequences); CJK and most other non-Latin = 2; NFC normalise first. https://docs.x.com/fundamentals/counting-characters
- Exact weights (https://github.com/twitter/twitter-text/blob/master/config/v3.json): weight 1 for code points 0-4351, 8192-8205, 8208-8223, 8242-8247; everything else 2; emoji parsing on.
- Include numbering ("3/8") and links in the count. Target <=270 for margin. Greek letters fall inside 0-4351; many math symbols count 2.
- Ignore Premium long posts; keep 280.
- API posting (not in MVP): pay per use, $0.015 per post, **$0.200 per post containing a URL** (https://docs.x.com/x-api/getting-started/pricing). Writers must follow the Automation Rules (https://docs.x.com/developer-terms/policy). The rules page itself returned 403: its AI-content specifics are **UNVERIFIED**.

### LinkedIn
- 3,000 characters per post: https://www.linkedin.com/help/linkedin/answer/a528176
- "See more" fold at about 140 (mobile) / 210 (desktop) characters is third-party and **UNVERIFIED**; put the hook first.
- Plain text. No Markdown. Avoid Unicode fake bold (accessibility, and it counts oddly).

### Export
- Formats for MVP: Markdown, plain text per post, JSON with citations.
- Typefully API v2: `POST /v2/social-sets/{id}/drafts`, Bearer key, `platforms.x.posts[].text` and `platforms.linkedin` (field details partly **UNVERIFIED**): https://typefully.com/docs/api.md . Stretch: create drafts only, never publish. A paste-friendly text file is enough for MVP (auto-split behaviour on paste **UNVERIFIED**).
- Buffer: current public API not verified (**UNVERIFIED**). Skip.

## 8. Evaluation

### 8.1 Benchmark (reproducible, free to redistribute)
- **Corpus:** 10 CC BY arXiv papers, pinned by versioned id and SHA-256; a fetch script downloads them.
- **Gold claims:** 10-15 key claims per paper, hand-written with sentence IDs (coverage).
- **Verifier set:** about 200 (claim, evidence, label) items: supported paraphrases plus deterministic perturbations (number change, percent/point swap, negation, direction flip, entity swap, hedge removal, unsupported addition). Hand-check them.
- **Injection set:** 3 PDFs with white, tiny and off-page instructions.
- **Cache** LLM outputs so scoring re-runs without calls.

### 8.2 Metrics
| Metric | Definition | Suggested bar |
|---|---|---|
| Citation validity | cited quotes located in the source | 100% (hard gate) |
| Claim precision | output claims a human marks fully supported / all output claims | >=95% |
| Numeric accuracy | output numbers matching evidence / all output numbers | 100% |
| Coverage | gold key claims present / gold claims | >=60% |
| Uncited rate | factual sentences without claim id | 0 |
| Verifier P/R/F1, balanced accuracy | on the perturbation set | report |
| Drop rate, repair rate, cost, latency | per paper | report |

Compare: (a) single-prompt baseline, (b) + grounding gates, (c) + numeric check, (d) + verifier and repair. That ablation table is the README's strongest evidence. Targets are proposals.

### 8.3 Datasets
| Dataset | Licence | Use |
|---|---|---|
| SciFact (`allenai/scifact`, `allenai/scifact_entailment`) | CC BY-NC 2.0 (HF metadata) | Local evaluation only; do not redistribute or ship weights trained on it |
| SciClaimHunt | CC BY 4.0 per the paper (https://arxiv.org/pdf/2502.10003); canonical download location **UNVERIFIED** (only a third-party HF copy found) | Train/eval |
| QASA (https://github.com/lgresearch/QASA) | MIT at repo level | Paper QA; check underlying paper text rights |
| SciFact-Open (https://github.com/dwadden/scifact-open) | **UNVERIFIED** | Skip |
| Qasper (`allenai/qasper`) | CC BY 4.0 | QA with evidence spans |
| `lytang/C2D-and-D2C-MiniCheck` | MIT (HF); generated with GPT-4 | Training reference |

These test claim verification, not social-post faithfulness, so keep the own benchmark as the headline.

## 9. Optional training on RTX 5070 (12 GB) / 5060 (8 GB)

- **Base:** `answerdotai/ModernBERT-base` (150M, Apache-2.0) first, then `-large` (396M). Binary supported / unsupported, max length 1024-2048, initialised optionally from `tasksource/ModernBERT-*-nli`.
- **Data:** SciClaimHunt + own deterministic perturbations of CC BY paper sentences; split by paper to avoid leakage. Avoid SciFact (NC). Think twice before training on Claude outputs: Anthropic's terms restrict using outputs to train competing models (https://www.anthropic.com/legal/commercial-terms; clause not re-read today, **UNVERIFIED**); deterministic perturbations avoid the question.
- **Batch sizes (estimates, UNVERIFIED):** 12 GB: base 16-32 at 1024 tokens, large 8-16; 8 GB: base 8-16, large 4-8. Use bf16, gradient accumulation to an effective 32, gradient checkpointing for large, lr 2e-5 to 5e-5, 3 epochs.
- **Two cards:** memory is not pooled. Run one job per card with `CUDA_VISIBLE_DEVICES=0` / `1` (hyperparameter sweep), not distributed training.
- **Windows:** RTX 50 (Blackwell) needs CUDA >= 12.8 wheels, first shipped in PyTorch 2.7 (https://pytorch.org/blog/pytorch-2-7/). `torch 2.16.0+cu132` has a cp312 win_amd64 wheel (checked in the index):
  `pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cu132`
  Do **not** use `cu126` wheels (no Blackwell support), and do not rely on a plain `pip install torch` on Windows (it may give a CPU build). Minimum NVIDIA driver for cu132 is **UNVERIFIED**: update the driver, then assert `torch.cuda.is_available()` and run a tensor op on both cards.
- Keep `torch.compile` off at first on Windows. Flash-attention is not needed; SDPA is fine.
- Success bar: beat MiniCheck on the own science perturbation set, **and** report on a held-out human-labelled set, since a model can learn the perturbation artefacts.

## 10. Competitors and positioning

| Type | Examples | Note |
|---|---|---|
| Research assistants | SciSpace (about $12-20/month), Elicit (free; Pro about $49), Paperpal (about $10-12) | Third-party price figures, **UNVERIFIED**; I found no thread generation in them |
| Social writing tools | Typefully (about $99/year Creator), Tweet Hunter | Generic writing, no source grounding (**UNVERIFIED**) |
| Paper/content converters | ResearchToContent AI (https://res2content.site/), https://github.com/dblalock/paper-threader, HF space `traviszane/research-to-x-thread-generator` | Closest; none seen advertising span-verified claims |
| General chatbots | Claude, ChatGPT | The real baseline: free-form, unverifiable |

Differentiators:
1. **Every sentence clickable to a highlighted span on the page**; anything unsupported is removed, and the UI shows what was removed and why.
2. **Numbers are checked by code**, not by a model (percent vs points, rounding, direction).
3. **Published faithfulness benchmark and ablation** in the repo, including failures.
4. **Exportable evidence sheet** (claim, quote, page) that a co-author or comms office can audit.
5. **Licence and injection awareness**: shows the paper's licence, only reuses figures when allowed, flags hidden text.

Monetisation (untested hypothesis): sell to research labs, university comms offices and science-marketing teams that fear misquoting: hosted version with BYO key or per-paper credits, team review queue, evidence-sheet export, house style. A permissive OSS core with a hosted tier is possible only without AGPL dependencies and with API-key billing (never a subscription login). Validate with 5 conversations before building billing.

## 11. Architecture, risks, cuts

### Pipeline (plain Python)
```
ingest (arXiv id/URL or file; cache; licence)
 -> extract (pypdfium2; char map; hidden-text filter; drop references)
 -> sentences with IDs
 -> LLM 1: claims {text, sentence_ids, quote, type}
 -> verify quotes (code)
 -> LLM 2: thread + LinkedIn + summary from verified claims only, each sentence with claim ids
 -> gates: ids valid, numbers, lengths, local verifier
 -> LLM 3: repair flagged sentences (once); re-gate; drop
 -> render (UI highlight) / export (md, json, txt)
```
Interfaces: `Backend.generate(system, prompt, schema) -> dict` with `ClaudeCLI`, `AnthropicAPI`, `Fake` (recorded outputs, so tests and CI need no login or key); `Parser.parse(path) -> Document`; `Verifier.score(evidence, claim) -> float`. Do not add an `OpenAI` backend until asked.

Keep the Streamlit and CLI layers thin over one `run()` function. Run the verifier after the LLM stages and load it lazily to stay within 8 GB.

### Top risks
1. Extraction errors (two-column order, hyphenation, math, tables) break quote matching. Mitigate with normalisation tests on real papers in the first session.
2. Verified quote, wrong claim (overgeneralisation, lost hedges). Quote matching proves existence, not entailment.
3. Verifier weak on scientific text and numbers; false drops make output thin.
4. CLI backend fragility (flag changes, `--bare` default, usage limits) and terms ambiguity for public users.
5. 8 GB RAM with browser + Streamlit + a 770M model.
6. Licence slip: AGPL dependency or committing a non-CC paper.
7. Injection through visible but adversarial text.

### Cut first (in this order)
Training; Typefully API; interactive PDF viewer; arXiv HTML parser; figure handling; tone controls; other LLM providers; the LLM repair loop (just drop); the local verifier (keep deterministic gates). **Never cut:** quote verification, number check, highlight of evidence, one real example in the README.

### Demo papers (all CC BY 4.0, confirmed on each abstract page and HTML page)
| arXiv | Title | Why |
|---|---|---|
| https://arxiv.org/abs/2412.13663 | Smarter, Better, Faster, Longer (ModernBERT) | Many numbers, equations, tables |
| https://arxiv.org/abs/2501.17887 | Docling: An Efficient Open-Source Toolkit for AI-driven Document Conversion | Short, readable |
| https://arxiv.org/abs/2310.06825 | Mistral 7B | Short, well known, benchmark claims |
| https://arxiv.org/abs/2502.17125 | LettuceDetect | On topic (hallucination detection) |
| https://arxiv.org/abs/2401.04088 | Mixtral of Experts | Numbers-heavy backup |

Attribute each (authors, title, link, CC BY 4.0, "summarised/adapted") in the README. These are CS papers; add one non-CS CC BY paper to the benchmark for breadth.

## Open items (UNVERIFIED)
- No packages installed, no code or `claude -p` calls run; the flag combination and dependency resolution on macOS arm64 need a smoke test.
- Extraction quality of pypdfium2 on two-column papers; PDFium index-to-box mapping; hidden-text API calls.
- MiniCheck behaviour on transformers 5 and MPS; its memory on 8 GB.
- Windows driver minimum, VRAM and batch estimates.
- X Automation Rules text; LinkedIn fold; Typefully payload details; Buffer.
- Competitor prices and features (secondary sources); monetisation demand.
- Token and cost estimates.
