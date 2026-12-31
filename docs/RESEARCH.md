# Research: AI Provenance / Watermark Checker + API

Checked 2026-12-31. Tags: **UNVERIFIED** = not confirmed; **secondary** = news or blog source; **estimate** = engineering judgement, not measured. Nothing was installed or run: versions come from PyPI / PyTorch index metadata, and model sizes and licences from the Hugging Face API.

## Recommended stack

Python 3.12. MVP = C2PA + metadata + open watermark decoders + one light text detector + one light image detector + rule-based fusion.

### Core pins (macOS arm64)
```
c2pa-python==0.39.2
torch==2.16.0
torchvision==0.29.2
transformers==5.27.1
tokenizers==0.23.3          # transformers 5.27.1 needs >=0.23.1,<0.24; do NOT take 1.0.1
huggingface_hub==2.9.0
safetensors==0.8.0
accelerate==1.16.0
sentencepiece==0.2.3        # DeBERTa tokenizer
protobuf==7.37.1
numpy==2.5.5                # 2.6.0 is only days old
scipy==1.18.1
scikit-learn==1.10.0
pandas==3.1.2
datasets==5.2.0
pillow==13.0.0
defusedxml==0.7.1           # Pillow getxmp()
invisible-watermark==0.2.0  # SD / SDXL / FLUX.1 DWT-DCT decoding
opencv-python==4.14.0.94    # held on 4.x; OpenCV 5 with imwatermark is untested
fastapi==0.170.9
uvicorn==0.58.0
python-multipart==0.0.37
pydantic==2.14.4
streamlit==1.69.0
httpx==0.29.0
pytest==9.2.0
```
Optional (phase 2): `trustmark==0.9.2` (sdist only; pulls `lightning`, see Do not use; pin `lightning==2.6.6`, its cleanliness **UNVERIFIED**, check OSV first).

The set has not been resolved by pip. Run `pip install --dry-run` first. PyPI pages: `https://pypi.org/project/<name>/<version>/`.

### Windows training box
```
pip install torch==2.16.0 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu132
```
- The cu132 index has torch 2.16.0 for cp312 win_amd64; its newest torchvision there is 0.29.1 (requires torch>=2.14). https://download.pytorch.org/whl/cu132/torch/ and /torchvision/
- 2.16 stable CUDA is 13.2; 13.4/13.5 experimental: https://github.com/pytorch/pytorch/blob/main/RELEASE.md
- RTX 50 (sm_120) needs CUDA >=12.8 builds, so cu132 qualifies. CUDA 13.x reportedly needs driver R580+ (**secondary**; confirm with `nvidia-smi`). Issue: https://github.com/pytorch/pytorch/issues/159207
- cu126 / cu128 top out at older torch (2.14.1 / 2.11.0).

### Default models
| Role | HF id | Licence | Weights |
|---|---|---|---|
| Text, primary | `desklib/ai-text-detector-v1.01` | MIT | 1.74 GB (fp32) |
| Text, light / tests | `Oxidane/tmr-ai-text-detector` | MIT | 499 MB |
| Text, zero-shot (optional) | `HuggingFaceTB/SmolLM2-360M` + `-Instruct` | Apache-2.0 | 724 MB each |
| Image, primary | `buildborderless/CommunityForensics-DeepfakeDet-ViT` (or `OwensLab/commfor-model-384`) | MIT | 87 MB |
| Image, optional 2nd | `wiltodelta/ai-image-detector` (ONNX + npz; needs `onnxruntime==1.32.0`) | Apache-2.0 | ~61 MB head + ViT |

## Do not use
| Item | Reason |
|---|---|
| `synthid-text` (PyPI 0.2.1) | Pins torch==2.4.0, transformers==4.43.3, numpy==1.26.0, jax[cuda]. Use the transformers built-in classes. |
| `markllm` (PyPI 0.1.5) | Pins openai==0.28, Pillow==9.4.0. Read the repo for reference only. |
| `videoseal` (PyPI 1.0.1) in the main env | Pins timm==0.9.16, large dependency list. If Pixel Seal is wanted, isolate it in a separate env. |
| `lightning` 2.6.2 / 2.6.3 | Malicious releases, credential stealer (MAL-2026-3201): https://osv.dev/vulnerability/MAL-2026-3201 |
| `tokenizers` 1.x, `numpy` 2.6.0 | Conflicts with transformers 5.27.1 / too new. |
| `pyiqa` | PolyForm Noncommercial. |
| `pillow` < 13.0.0 | Reported critical 2026 CVEs (**secondary**): https://thehackernews.com/2026/10/critical-flaw-in-pythons-popular-pillow.html |
| `Organika/sdxl-detector` | CC-BY-NC-3.0; 28% false positives on camera photos in a third-party test. |
| `Ateeqq/ai-vs-human-image-detector`, `prithivMLmods/*`, `umm-maybe/AI-image-detector`, `dima806/*` | Very high false-positive or very low recall in a third-party test (45.5%, 92-99%, 27%, 48% precision): https://huggingface.co/blog/wiltodelta/ai-image-detector-false-positives-benchmark . Test author also ships a competing model. |
| `Bombek1/ai-image-detector-siglip-dinov2` | 2 GB pickle `.pt`; trained on non-commercial data. |
| `openai-community/roberta-base-openai-detector`, `Hello-SimpleAI/chatgpt-detector-roberta` | Old generators (GPT-2 / early ChatGPT era); second has no licence on its card. |
| Falcon-7B Binoculars, gpt-neo-2.7B Fast-DetectGPT defaults | Do not fit 8 GB unified memory (**estimate**; falcon-7b is ~14 GB of weights). |
| `facebookresearch/stable_signature` as a general detector | CC-BY-NC, and only detects its own fine-tuned decoders' keys. |

---

## 1. C2PA

**Library.** `c2pa-python` 0.39.2 (2026-12-18), MIT OR Apache-2.0, Python >=3.10, wheel `py3-none-macosx_10_9_universal2` (covers arm64). https://pypi.org/project/c2pa-python/ , https://github.com/contentauth/c2pa-python

**API** (checked in the v0.39.2 source: https://github.com/contentauth/c2pa-python/blob/v0.39.2/src/c2pa/c2pa.py): `Reader(path_or_mime, stream, context=ctx)`, `Reader.try_create`, `json()`, `detailed_json()`, `get_active_manifest()`, `get_manifest(label)`, `get_validation_state()`, `get_validation_results()`, `is_embedded()`, `get_remote_url()`, `get_supported_mime_types()`; exceptions such as `C2paError.ManifestNotFound`.

**Trust config** (https://github.com/contentauth/c2pa-python/blob/main/docs/context-settings.md):
```python
ctx = Context.from_dict({
  "verify": {"verify_trust": True, "remote_manifest_fetch": False},  # fetch defaults to True: SSRF risk
  "trust":  {"trust_anchors": open("C2PA-TRUST-LIST.pem").read()},
})
```
`user_anchors` adds a root (for our own test CA); `trust_anchors` replaces the built-ins.

**Trust lists** (https://opensource.contentauthenticity.org/docs/conformance/trust-lists/):
- Official: https://github.com/c2pa-org/conformance-public/blob/main/trust-list/C2PA-TRUST-LIST.pem (TSA list beside it).
- Legacy interim list, frozen 2026-01-01, still valid for old content: `allowed.pem`, `anchors.pem` in https://github.com/contentauth/verify-site/tree/main/static/trust
- Report which list matched ("official" vs "legacy"). Different public verifiers use different lists, so they can disagree.
- Three states must stay separate: invalid (hash/signature mismatch), valid but untrusted signer, trusted.

**Who attaches credentials.**
- OpenAI images: C2PA + SynthID. https://openai.com/research/verify/
- Claude-generated image files (PNG, JPG, SVG): C2PA. https://www.anthropic.com/news/claude-text-watermark
- Google Pixel 10 camera: signs photos, Assurance Level 2. https://blog.google/security/pixel-android-trusted-images-c2pa-content-credentials/
- Adobe Firefly, Google image models: widely reported (**secondary**).
- Samsung Galaxy S25: only generative-AI edits/creations (**secondary**). Leica M11-P and several Sony/Canon bodies (**secondary**; Nikon status conflicting).
- Apple iPhone camera: uses its own "Apple Reference Image", reportedly not C2PA: https://support.apple.com/en-au/128064 , https://petapixel.com/2026/10/12/apple-content-authenticity-and-the-war-to-prove-whats-real/
- Midjourney: sources conflict (**UNVERIFIED**).
- Authoritative product list: https://spec.c2pa.org/conformance-explorer/

**What strips it.** Screenshots, non-C2PA-aware re-encoding, metadata strippers, many social uploads (https://openai.com/research/verify/). Per-platform behaviour (Instagram, X, WhatsApp, LinkedIn) is **UNVERIFIED**: sources disagree. IPTC reports uneven platform disclosure: https://iptc.org/news/ai-disclosure-on-social-media-a-work-in-progress/ . Absence of C2PA means nothing.

**AI-generated vs edited.** Read `digitalSourceType` in `c2pa.actions` / `c2pa.actions.v2` assertions, in the active manifest **and ingredient manifests**. Prefix `http://cv.iptc.org/newscodes/digitalsourcetype/` (vocabulary: https://cv.iptc.org/newscodes/digitalsourcetype/):

| term | our label |
|---|---|
| `trainedAlgorithmicMedia` | AI-generated |
| `compositeWithTrainedAlgorithmicMedia` | AI-edited |
| `compositeSynthetic` | composite including generative AI |
| `algorithmicMedia`, `algorithmicallyEnhanced`, `dataDrivenMedia` | algorithmic, not necessarily generative AI |
| `digitalCapture`, `computationalCapture`, `negativeFilm`, `positiveFilm`, `print` | captured / digitised |
| `humanEdits`, `digitalCreation`, `composite`, `compositeCapture`, `screenCapture`, `virtualRecording` | other |

`minorHumanEdits`, `digitalArt`, `softwareImage` are retired but may appear in old files. C2PA-specific extra values (e.g. `trainedAlgorithmicData`) should be handled as "unknown term" until checked against the spec (**UNVERIFIED**): https://spec.c2pa.org/specifications/specifications/2.4/specs/C2PA_Specification.html

**Test files.**
- https://github.com/c2pa-org/public-testfiles (CC BY-SA 4.0; positive and negative cases; attribute if vendored).
- c2pa-rs fixtures (`C.jpg`, `CA.jpg`, `XCA.jpg` tampered, `E-sig-CA.jpg`, `CIE-sig-CA.jpg`, `no_manifest.jpg`, `cloud.jpg`): https://github.com/contentauth/c2pa-rs/tree/main/sdk/tests/fixtures (repo is MIT/Apache; licence of individual photos **UNVERIFIED**). Test-signed files will show as untrusted unless the test root is in `user_anchors`.
- Own fixtures: sign our own photos with `Builder` and a test certificate. Safest for a public repo.

## 2. Other hard evidence for images

**Metadata** (declared, unsigned, trivially forged; rank below C2PA and watermarks):
- IPTC `Iptc4xmpExt:DigitalSourceType` in XMP (same vocabulary as above). Read with Pillow `getxmp()` + defusedxml.
- EXIF `Software`, `Make`, `Model`, `UserComment`. Camera EXIF is not proof of capture.
- AUTOMATIC1111: PNG text `parameters` (JPEG/WEBP: EXIF UserComment). https://github.com/AUTOMATIC1111/stable-diffusion-webui/blob/master/modules/images.py
- ComfyUI: PNG text `prompt` and `workflow` (JSON). https://github.com/comfyanonymous/ComfyUI/blob/master/nodes.py
- InvokeAI `invokeai_metadata`; NovelAI `Software`/`Comment` plus alpha-channel "stealth" data: **UNVERIFIED**, confirm with real samples.

**Invisible watermarks we can actually check**
| Source | How | Notes |
|---|---|---|
| SD 1.x reference script | `imwatermark` `dwtDct`, bytes `StableDiffusionV1` | https://github.com/CompVis/stable-diffusion/blob/main/scripts/txt2img.py |
| SDXL (diffusers) | `dwtDct`, 48 bits `0b101100111110110010010000011110111011000110011110`; skipped below 256 px | https://github.com/huggingface/diffusers/blob/main/src/diffusers/pipelines/stable_diffusion_xl/watermark.py |
| FLUX.1 reference code | `dwtDct`, message `0b001010101111111010000111100111001111010100101110` (decodes as 46 bits since `bin()` drops leading zeros) | https://github.com/black-forest-labs/flux/blob/main/src/flux/util.py |
| FLUX.2 reference code | also uses invisible-watermark; confirm its bits | https://github.com/black-forest-labs/flux2/blob/main/src/flux2/watermark.py |
| TrustMark | `TrustMark(model_type='Q').decode(img)` returns (secret, present, schema); MIT code and weights | https://github.com/adobe/trustmark |
| Watermark Anything | MIT weights `wam_mit.pth` (COCO weights are NC) | https://github.com/facebookresearch/watermark-anything |
| Pixel Seal / VideoSeal / ChunkySeal | `videoseal.load("pixelseal")`, 256 bits, MIT | https://github.com/facebookresearch/videoseal |

Caveats:
- `dwtDct` survives JPEG/noise but **not resize or crop**: https://github.com/ShieldMnt/invisible-watermark . ComfyUI and many UIs do not embed it, so a miss means nothing.
- Match by Hamming distance with a threshold set on real negatives. For 48 random bits, P(>=40 matching) is about 2e-6, but natural images are not random bit sources, so measure it.
- TrustMark / WAM / Seal decoders only find marks made by those systems. A decode is evidence only if the payload maps to a known issuer. Seal-family detection without a known message needs a calibrated threshold (**UNVERIFIED** how well presence is separable per model).
- Demo plan: embed our own marks, then show survival under JPEG / resize / crop.

**SynthID** (third parties cannot decode it locally):
- SynthID Detector web portal (sign-in): images, video, audio; now also reads C2PA; covers Google and partners. https://blog.google/innovation-and-ai/technology/ai/new-updates-to-synthid-detector/
- Google Cloud Verify AI API: GA for JPEG/PNG/WebP but **allowlist** access. https://docs.cloud.google.com/gemini-enterprise-agent-platform/release-notes
- OpenAI verify: C2PA + SynthID for OpenAI images, plus an API; text verification only for qualifying organisations. https://openai.com/research/verify/
- Claude text watermark: SynthID-Text variant, detection API in private preview, secret key. https://www.anthropic.com/news/claude-text-watermark
- In our report: "SynthID: not checkable by this tool", with links. Never infer it.

## 3. Text watermarks and hidden characters

- **KGW / greenlist** (https://arxiv.org/abs/2301.10226): detection needs the hashing key, config, tokenizer/vocab size; not the LLM weights. In transformers: `WatermarkingConfig` + `WatermarkDetector`. The detector docstring says the **device used at generation must match** (torch RNG differs across CPU/MPS/CUDA). https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/generation/watermarking.py
- **SynthID-Text** (https://www.nature.com/articles/s41586-024-08025-4): needs keys + tokenizer. transformers 5.27.1 has `SynthIDTextWatermarkingConfig`, `SynthIDTextWatermarkLogitsProcessor`, `SynthIDTextWatermarkDetector`, `BayesianDetectorModel` (needs training per key). The reference repo also has a training-free p-value detector and says it is not for production: https://github.com/google-deepmind/synthid-text . For the MVP, a mean g-value score thresholded on our own negatives is enough (exact processor method signature **UNVERIFIED**; check source).
- **MarkLLM** (Apache-2.0, many schemes): https://github.com/THU-BPM/MarkLLM . Reference only.
- **With no key:** you cannot honestly detect any keyed watermark. Output must say "not testable", never "no watermark".
- **Demo:** generate with SmolLM2-360M-Instruct using our own public demo key, detect, then show paraphrase/edit degrading the score. Label it "our demo watermark only; does not detect ChatGPT, Claude or Gemini".
- **Hidden characters** (no key needed): zero-width U+200B-200D, U+2060, U+FEFF; bidi controls U+202A-202E, U+2066-2069; tag block U+E0000-E007F; variation selectors; U+202F / U+00A0; mixed-script homoglyphs (https://www.unicode.org/reports/tr39/). Report as an anomaly, **not** AI proof: emoji ZWJ sequences, many scripts, and copy/paste produce them legitimately. RAID uses homoglyph and zero-width attacks, so normalise text before the ML detector and report what was removed.

## 4. Pretrained detectors

### Text
| Model | Size | Reported | Caveats |
|---|---|---|---|
| `desklib/ai-text-detector-v1.01` (DeBERTa-v3-large, MIT) | 1.74 GB | Card says it led RAID at submission time | Custom model class (copy code into repo and review; check it under transformers 5, **UNVERIFIED**); English; 768-token default. https://huggingface.co/desklib/ai-text-detector-v1.01 |
| `Oxidane/tmr-ai-text-detector` (RoBERTa-base, MIT) | 499 MB | RAID TPR 95.8% @5% FPR, 90.2% @1% | Trained on RAID; worse on short/casual/out-of-domain. https://huggingface.co/Oxidane/tmr-ai-text-detector |
| `fakespot-ai/roberta-base-ai-text-detection-v1` (Apache-2.0) | 499 MB | not checked | https://huggingface.co/fakespot-ai/roberta-base-ai-text-detection-v1 |
| `SuperAnnotate/ai-detector` | 1.42 GB | not checked | Custom "saipl" licence; read before use. |
| `yaful/MAGE` detector (Apache-2.0) | 595 MB | not checked | pickle `.bin`. |
| Binoculars (BSD-3) | pair of LMs | paper: >90% TPR at 0.01% FPR with Falcon-7B pair | https://arxiv.org/abs/2401.12070 , https://github.com/ahans30/Binoculars . Threshold is specific to the Falcon pair; smaller pairs need recalibration. |
| Fast-DetectGPT (MIT) | 1-2 LMs | strong with larger models | https://github.com/baoguangsheng/fast-detect-gpt . Small-model numbers not published there. |

Leaderboard: https://raid-bench.xyz (current ordering **UNVERIFIED**). RAID-trained models' RAID scores say little about generalisation.

Memory (**estimate**): desklib fp32 needs about 2-2.5 GB resident; keep one large model loaded at a time; SmolLM2 pair fp16 about 1.5-2 GB. All fit 8 GB, not all at once with a browser open. Lazy-load.

Failure modes:
- Non-native writers: 61% of TOEFL essays flagged by GPT detectors (older detectors): https://arxiv.org/abs/2304.02819
- Paraphrase: DIPPER drops DetectGPT from 70.3% to 4.6% at 1% FPR: https://arxiv.org/abs/2303.13408
- Unseen models, sampling changes, homoglyph/whitespace attacks: https://arxiv.org/abs/2405.07940
- Short text: unreliable; abstain below a minimum (start ~100 words, then tune; **estimate**).
- Also code, formulaic/legal text, quotations, translated or AI-polished human text.

### Image
| Model | Size | Third-party result (578 images, 200 real traps) | Caveats |
|---|---|---|---|
| CommunityForensics ViT (`buildborderless/...`, MIT) | 87 MB | 0.5% FPR, 50% native recall (OwensLab original: 0% / 55%) | Needs transformers>=5.4; copies downloaded before 2026-07-22 were broken; card calls it experimental. Preprocess: shortest edge 440, center-crop 384, CLIP norm. https://huggingface.co/buildborderless/CommunityForensics-DeepfakeDet-ViT |
| `wiltodelta/ai-image-detector` (Apache-2.0) | ~61 MB head | author: 0% FPR, 85% recall (96% native) | Self-benchmarked, few downloads; 17.5% recall on social/news set. https://huggingface.co/wiltodelta/ai-image-detector |
| `abacusai/smaug-ai-image-detector` (Apache-2.0) | 878 MB | 3.5% FPR (12% on UI), 82% native recall; ~29 s/image CPU | Custom code; vendor AUC 0.97-0.99. Too slow as default. https://huggingface.co/abacusai/smaug-ai-image-detector |
| `haywoodsloan/ai-image-detector-deploy` (Apache-2.0) | 781 MB | 6% FPR (16% UI), 91% recall | |

Source for third-party column: https://huggingface.co/blog/wiltodelta/ai-image-detector-false-positives-benchmark . Further reading: https://arxiv.org/pdf/2611.30236 (AIGI-26, 26 recent generators), https://arxiv.org/abs/2411.04125 .

Failure modes: unseen generators; JPEG/resize/screenshot; small local inpainting; screenshots, diagrams, scanned documents as false positives; adversarial edits. JPEG and size bias in training data: https://arxiv.org/abs/2403.17608 . Detectors with low FPR miss a lot, so "low score" must not be reported as "real".

## 5. Datasets

### Text
| Id | Size (repo) | Licence | Use / subset |
|---|---|---|---|
| `liamdugan/raid` | 16.7 GB | MIT | `train_none.csv` (~800 MB) sample by domain x model; `extra` for unseen domains. https://github.com/liamdugan/raid |
| `yaful/MAGE` | 554 MB | Apache-2.0 | cross-domain test set; good held-out eval. https://huggingface.co/datasets/yaful/MAGE |
| `Hello-SimpleAI/HC3` | 147 MB | CC-BY-SA-4.0 | old ChatGPT; baseline only. |
| `dmitva/human_ai_generated_text` | 3.9 GB | CC-BY-4.0 | student essays; quality **UNVERIFIED**. |
| `artem9k/ai-text-detection-pile` | 2 GB | MIT | old, source provenance weak; avoid for eval. |
| Liang TOEFL essays | ~100s of rows | **UNVERIFIED** | non-native false-positive probe. https://github.com/Weixin-Liang/ChatGPT-Detector-Bias |

Plus our own 30-50 modern-model samples and 2026-era human text (with consent).

### Image
| Id | Size (repo) | Licence | Use |
|---|---|---|---|
| `OwensLab/CommunityForensics` | 1.08 TB | CC-BY-4.0 | training (stream a sample) |
| `OwensLab/CommunityForensics-Small` | 260 GB | CC-BY-NC-SA-4.0 | NC only |
| `OwensLab/CommunityForensics-Eval` | 206 GB | CC-BY-NC-SA-4.0 | eval sample |
| `ComplexDataLab/OpenFake` | 4 TB | CC-BY-NC-4.0 | modern generators, stream small eval |
| `nebula/GenImage-arrow` | 655 GB | CC-BY-NC-SA-4.0 | older; known bias |
| `TheKernel01/AIGIBench` | 61 GB | CC-BY-NC-SA-4.0 | robustness eval |
| CIFAKE | 50 MB | none stated | 32x32; do not use for claims |

NC data: fine for local evaluation; do not redistribute, and label any model trained on it non-commercial. MVP eval set: ~500 real + ~500 generated, stratified, with real negatives including screenshots, diagrams, scans, phone photos.

### Leakage traps
- Models trained on RAID (TMR; desklib is a RAID leaderboard entry, its training data is **UNVERIFIED**) or CommunityForensics (our image default) must not be judged on those sets.
- Split by source document / prompt id (RAID and MAGE share prompts across generators).
- Never let format, size or JPEG quality correlate with label: re-encode both classes with the same pipeline and randomised quality.
- Hold out whole generators and whole domains.
- Dedupe (hash / perceptual hash) across splits. Calibration set separate from test set.
- Strip metadata before evaluating pixel models.

## 6. Fusion and calibration

**Do not average hard and soft scores.** Use a tiered decision:

1. **Cryptographic:** trusted C2PA with valid binding. Verdict from `digitalSourceType`. ML scores shown but cannot override; show conflicts.
2. **Keyed watermark hit** from a known issuer/key above its FPR threshold.
3. **Declared metadata** (IPTC/XMP, SD text chunks, untrusted-signer C2PA): "declares AI generation". Positive declarations are informative; "camera" claims are weak because forging them is the attack.
4. **ML detectors:** calibrate each (temperature/Platt, https://arxiv.org/abs/1706.04599 ; isotonic only with >1000 samples), then combine with a small logistic regression.
5. **Abstain:** short text, unsupported format/language, detectors disagree, score between thresholds, or out-of-distribution. Optional split-conformal thresholds (see https://arxiv.org/pdf/2505.05084 ).

Verdicts: `AI_GENERATED_VERIFIED`, `AI_EDITED_VERIFIED`, `CREDENTIALED_CAPTURE`, `AI_DECLARED` (unsigned), `LIKELY_AI` (statistical), `INCONCLUSIVE`, `TAMPERED_CREDENTIAL` (an integrity flag, not by itself "AI"). Do not ship "HUMAN" or "REAL". Show each piece of evidence with its tier and a "what this does not prove" line. A valid signature proves who signed, not that the scene is true.

**Metrics:** TPR at 1% and 5% FPR (primary); AUROC (secondary); ECE with reliability diagram, plus Brier; abstention rate and selective accuracy; per-slice FPR (non-native, short, screenshots, JPEG q50, resized); unseen-generator TPR. Sample size: zero false positives in 300 negatives only bounds FPR below ~1% (95%, rule of three); 0.1% claims need ~3000. Probabilities are calibrated to our class mix; state that prior in the report.

## 7. Training recipe (all batch sizes and times are estimates, not benchmarked)

The cards are independent: run one job per card (`CUDA_VISIBLE_DEVICES=0` / `1`): text on the 5070, image on the 5060. No DDP across mismatched cards.

**Text**
- Backbone: `microsoft/deberta-v3-base` (MIT) first; `answerdotai/ModernBERT-base` (Apache-2.0) as the faster, long-context alternative; `deberta-v3-large` only on the 5070.
- max_len 512; AMP **bf16** (DeBERTa has known fp16 instability, **UNVERIFIED** here); AdamW 2e-5, warmup, 2-3 epochs.
- 12 GB: base batch 32 (large batch 8-12 with gradient checkpointing). 8 GB: base batch 16.
- Data: 100k-500k balanced rows from RAID (with attack augmentation) + MAGE/HC3, leave-one-generator-out. Hours, not days.
- Add hard negatives (non-native, formal, short).
- `ModernBERT` on Windows: use `attn_implementation="sdpa"`; avoid flash-attn builds.

**Image**
- Option A (fast): freeze `facebook/dinov2-with-registers-base` (Apache-2.0), train a linear/MLP probe. Also feasible on the Mac for a few thousand images.
- Option B: finetune ViT-S/16 384 from `OwensLab/commfor-model-384` or `timm/vit_small_patch16_384.augreg_in21k_ft_in1k`. 12 GB: batch 96-128; 8 GB: 48-64. bf16/fp16 AMP.
- `facebook/dinov3-*` is manually gated with a custom licence; `timm/convnextv2_*fcmae*` is CC-BY-NC.
- Scale: 100k-300k images, many generators rather than many images per generator. Augment: random JPEG/WebP quality, resize, crop, blur, screenshot simulation. Prefer native crops over downscaling.
- Windows DataLoader: guard with `if __name__ == "__main__"`.
- Download time and disk will likely dominate. Check free disk first.

Ship training code with a `--smoke` mode that runs on MPS/CPU so it is testable before the box is free.

## 8. Competitors and differentiation

Existing: Google SynthID Detector and Verify AI (links above), OpenAI verify, Claude file checker https://claude.com/check-files , Content Credentials Verify https://contentcredentials.org/verify ; commercial classifiers (Hive, GPTZero, Sightengine, AI or Not; current features **UNVERIFIED**); open: https://github.com/lynote-ai/ai-image-detector , https://github.com/houtini-ai/ai-detect , https://github.com/wasitaigenerated/ai-image-detection-benchmark .

Note: "C2PA + detector in one call" already exists (Verify AI). Differentiate on:
1. **Evidence ledger:** every check listed with tier, result (hit / miss / not testable), and what a miss means. Machine-readable JSON.
2. **Local and private:** open source, offline, no uploads to third parties; vendor-neutral across C2PA, SD metadata and open watermarks.
3. **Abstention with published error rates:** TPR@FPR and per-slice false positives in the README, including where it fails.
4. **Robustness lab:** button that JPEG-compresses / resizes / screenshots / edits the input and shows which evidence survives.
5. **Trust transparency:** which trust list matched, signer chain, ingredient history timeline.

EU context: the Code of Practice on AI content transparency (published 2026-06-10) asks for layered marking and detection: https://digital-strategy.ec.europa.eu/en/policies/code-practice-ai-generated-content . Do not claim compliance. Article 50 dates differ between sources (**UNVERIFIED**).

## 9. Upload API security

- Cap body size before multipart parsing (middleware checking length while streaming; proxy limit if deployed). `UploadFile` spools to disk.
- `python-multipart` >=0.0.27 fixes a header DoS; CVE-2026-24486 path traversal fixed in 0.0.22: https://nvd.nist.gov/vuln/detail/CVE-2026-24486
- Never use client filenames for paths. Temp files with random names, delete after.
- Allowlist by magic bytes; `Image.open(..., formats=["JPEG","PNG","WEBP"])`. No EPS/PSD/PDF/SVG (EPS can invoke Ghostscript).
- Set `Image.MAX_IMAGE_PIXELS` (e.g. 40 MP), turn `DecompressionBombWarning` into an error, check dimensions and frame count before decode; keep PNG text-chunk limits.
- XMP/XML: defusedxml. Escape metadata before rendering in Streamlit (no `unsafe_allow_html`); EXIF/prompts are attacker-controlled.
- **C2PA: set `remote_manifest_fetch: False`** (SSRF). Whether trust/OCSP checks make other network calls: **UNVERIFIED**, test offline.
- Parsers are native code (c2pa-rs, libjpeg...): timeouts, concurrency limit, ideally a worker process.
- Models: pin HF `revision=` commit SHAs; safetensors only; no `trust_remote_code`; `np.load(allow_pickle=False)`; `torch.load` on untrusted files is unsafe even with `weights_only=True` on old versions: https://osv.dev/GHSA-53q9-r3pm-6pq6 , https://osv.dev/GHSA-63cw-57p8-fm3p
- Bind to 127.0.0.1 by default; API key + rate limit if exposed; do not log content.
- Public repo: no weights, no private signing keys (test keys included only if clearly public samples), no NC data, no personal photos with GPS.

## 10. Risks and cut order

Top risks:
1. False accusations. Mitigation: abstain, thresholds at 1% FPR, plain-language limits.
2. Weak generalisation to current generators; low-FPR image models miss about half.
3. Dependency friction (transformers 5 with custom model classes; brand-new releases; invisible-watermark unmaintained since 2023).
4. 8 GB memory when text, image and UI run together. Lazy-load, one worker.
5. Evaluation leakage producing inflated README numbers.
6. Licence contamination (NC data/models) in a public repo.
7. Fast-moving facts (SynthID access, trust list, vendor behaviour).

Cut order (first cut first): browser extension and API-key billing; own-model training beyond smoke tests; Pixel Seal / WAM; TrustMark; zero-shot LM detector; SynthID-Text demo (keep KGW); second image detector; batch endpoint.
Never cut: C2PA with trust states, metadata parsing, one text + one image detector, evidence-tiered report with INCONCLUSIVE, upload limits, honest eval table.

Suggested build order: report schema and fusion rules with tests -> C2PA -> metadata -> FastAPI -> Streamlit -> dwtDct decoders -> detectors -> eval harness and calibration -> watermark demo -> training scripts.
