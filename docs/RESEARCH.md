# Equation Discovery: research report

Date of research: 2026-12-31. Items marked **UNVERIFIED** were not confirmed from a primary source. Nothing here was executed against PySR, Julia or a GPU. Claims about PySR internals come from reading the 2.7.3 wheel and the backend source.

## 0. Bottom line

- Primary engine: PySR 2.7.3, run in a **separate worker process**, never inside the Streamlit script thread and never in a process that imports torch.
- Neural model: a small NeSymReS-style set-to-sequence transformer (about 10M parameters, placeholder constants, BFGS). It is a learning and portfolio component. Do **not** expect it to beat PySR or the published Flash-ANSR models.
- Hybrid: PySR has a native `guesses=` argument. Feed it neural proposals.
- Seeding PySR from a neural model is **not new** (Flash-ANSR already ships a PySR hybrid). Differentiate on validation, units, extrapolation, uncertainty and honest ablations.
- **Security:** PySR guess strings are evaluated as Julia code. Never pass user text into them.

---

## 1. PySR

### Versions and requirements
| Item | Value | Source |
|---|---|---|
| PySR | 2.7.3 (uploaded 2026-11-23 UTC), Apache-2.0, Python >=3.10 | https://pypi.org/project/pysr/ , https://github.com/astroautomata/PySR/blob/master/CHANGELOG.md |
| juliacall | pinned by PySR to `>=0.9.36,<0.9.37`. Latest juliacall is 0.9.38, so do not upgrade it | https://pypi.org/pypi/pysr/json |
| juliapkg | 0.1.28, Python >=3.11 | https://pypi.org/project/juliapkg/ |
| Backend | SymbolicRegression.jl `~2.7.2` | `pysr/juliapkg.json` inside the wheel |
| Julia compat | `=1.10.0, 1.10.3` (1.10.0 exactly, or 1.10.3 and later 1.x) | same file |
| Latest Julia | 1.13.6 | https://julialang-s3.julialang.org/bin/versions.json |
| Other deps | numpy <3, pandas <4, scikit-learn <2, sympy >=1.14,<2, click, typing-extensions | https://pypi.org/pypi/pysr/json |

### How Julia gets installed
juliapkg looks for Julia in this order: `-X juliapkg-exe`, `PYTHON_JULIAPKG_EXE`, a compatible `julia` on PATH, `juliaup`, else it downloads one into the Julia project. In a conda env the project is `<env>/julia_env`. `PYTHON_JULIAPKG_OFFLINE=yes` blocks downloads. https://github.com/JuliaPy/pyjuliapkg

- With no Julia present, expect the newest compatible release (likely 1.13.x). **UNVERIFIED** (inferred from the compat rule).
- "Julia dependencies will be installed at first import." https://github.com/astroautomata/PySR
- Download size of Julia itself: about 226 MB (macOS arm64 tar.gz), 295 MB (Windows x64 zip). https://julialang-s3.julialang.org/bin/versions.json
- Total disk after package install and precompile: budget 2 to 3 GB. **UNVERIFIED**.
- First-run time (download + precompile): budget 5 to 15 minutes, and tens of seconds of compile latency on the first `fit` of every new process. **UNVERIFIED**. Measure it in session 1.
- PySR sets `precompile_float64: false`, so keep `precision=32` (default). Using 64 adds compile latency (inferred from `juliapkg.json`).

### macOS arm64 and Windows gotchas
- `torch` imported before `juliacall` can cause `malloc: Heap corruption detected`. The documented fix is to import juliacall first. https://juliapy.github.io/PythonCall.jl/stable/faq/
- Juliacall-first segfaults have also been reported (libgomp): https://github.com/JuliaPy/PythonCall.jl/issues/435 . **Process isolation is the robust fix.**
- If `juliacall` is already imported before PySR, you must set `PYTHON_JULIACALL_HANDLE_SIGNALS=yes` or risk segfaults with multithreading (`pysr/julia_import.py`).
- Linux `GLIBCXX_... not found` crash is possible (not our targets). https://github.com/astroautomata/PySR
- Windows: an open report of `EXCEPTION_ACCESS_VIOLATION` during garbage collection (https://github.com/astroautomata/PySR/issues/661) and of early exit via `q` not working (https://github.com/astroautomata/PySR/issues/1101). Also open: a `lock.pid` file killing jobs (https://github.com/astroautomata/PySR/issues/1034).
- Julia 1.12 shipped an old bundled liblzma that shadowed the one used by some Python packages (https://github.com/JuliaPy/PythonCall.jl/issues/735). If odd crashes appear, check the Julia version first.
- Project folder is on an external volume that creates `._*` AppleDouble files. Add `._*` to `.gitignore` and to pytest ignore rules. Keep the Julia depot on the internal disk.

### Running under Streamlit
Streamlit runs scripts in a non-main thread. Python signal handlers only work on the main thread, and PySR arms its graceful SIGINT stop only when on the main thread with `PYTHON_JULIACALL_HANDLE_SIGNALS=yes` (`pysr/interrupt.py`).

Recommended architecture:
1. `worker.py`: a long-lived subprocess started with `subprocess.Popen` (argument list, no shell). It imports PySR once and takes JSON jobs. It never imports torch. This pays the Julia startup cost once.
2. The job runs `fit` with `progress=False`, `input_stream="devnull"`, `output_directory=<runs>`, `run_id=<uuid>`, `timeout_in_seconds=<cap>`; stdout goes to a log file.
3. The UI polls `<runs>/<run_id>/hall_of_fame.csv` using `st.fragment(run_every=2)` (https://docs.streamlit.io/develop/api-reference/execution-flow/st.fragment).
4. File format is `Complexity,Loss,Equation`. The backend writes the file, then a `.bak` copy. Writes are not atomic, so tolerate parse errors and fall back to `.bak` or the last good frame (backend `src/SearchUtils.jl`, `save_to_file`, https://github.com/MilesCranmer/SymbolicRegression.jl).
5. Cancel and progress, cross-platform: run the search in short chunks with `warm_start=True` and check a cancel flag between chunks. This gives iteration-level progress. Hard cancel = kill the worker and restart it; the hall-of-fame file keeps partial results. Ctrl-C/SIGINT returns partial results on a main thread, but sending it to a Windows subprocess is awkward.
6. One concurrent job. Set `PYTHON_JULIACALL_THREADS` to 4 on the 8 GB Mac (PySR will warn that it is not `auto`).

### Determinism
Requires `parallelism="serial"`, `deterministic=True`, and `random_state=<int>`. PySR raises or warns otherwise (`pysr/sr.py`). Use this for tests; use multithreading in the app.

### Key parameters (from `pysr/sr.py` 2.7.3, docs at https://pysr.ai/api/)
| Parameter | Recommendation |
|---|---|
| `binary_operators` / `unary_operators` | `+ - * /`; add `square, sqrt, exp, log, sin, cos` per preset. Fewer is faster and more interpretable |
| `maxsize`, `maxdepth` | 25 to 30, depth unset |
| `constraints` | e.g. `{"^": (-1, 1)}`: max complexity per argument |
| `nested_constraints` | e.g. `{"sin": {"sin": 0, "cos": 0}, "exp": {"exp": 0}}` |
| `X_units`, `y_units` (passed to `fit`) | e.g. `["m", "m/s^2"]`, `"s"`. Set `dimensionless_constants_only=True` when constants like 2*pi are expected; `dimensional_constraint_penalty` defaults to 1000 |
| `expression_spec=TemplateExpressionSpec(expressions=[..], variable_names=[..], combine="...", parameters={..})` | Known structure. `combine` is Julia code: developer presets only. Open precision bug: https://github.com/astroautomata/PySR/issues/1141 |
| `denoise` | Gaussian process with 50 optimizer restarts (`pysr/denoising.py`). Cubic in rows: enable only for about 500 rows or fewer |
| `weights`, `elementwise_loss` | Use for known noise or robust loss (`HuberLoss(d)`). Loss strings are Julia code |
| `model_selection` | `"best"` (highest score among losses within 1.5x of the best), `"accuracy"`, `"score"`. Show the whole front; do not hide it behind one pick |
| `batching` / `batch_size` | `"auto"` |
| `early_stop_condition`, `timeout_in_seconds`, `niterations`, `populations` | For demos on the laptop: populations 15 to 31, hard timeout 60 to 180 s |
| `select_k_features` | For many columns |

Model selection by training loss is known to be imperfectly aligned with actual recovery (https://arxiv.org/abs/2612.00395). Add held-out and extrapolation error.

### torch + juliacall in one process
Do not do it. Keep three separate processes: UI, PySR worker, neural inference. Do not call `model.pytorch()`. If ever unavoidable: import `pysr` first, then torch. Separately, avoid mixing conda-installed numpy/scipy with pip torch (duplicate OpenMP runtimes, `OMP: Error #15`): install the Python stack with pip only inside the env. The OpenMP part is general knowledge, not re-verified here.

---

## 2. Alternatives (baselines / no-Julia fallback)

| Tool | State (2026-12-31) | Wheels / install | Licence | Verdict |
|---|---|---|---|---|
| gplearn 0.4.3 (2026-01) | repo pushed 2026-08 | pure Python, needs scikit-learn >=1.8 | BSD-3 | **Use** as the no-Julia fallback. Weak at recovery, no constant optimisation. https://github.com/trevorstephens/gplearn |
| PySINDy 2.1.0 (2026-01) | active | pure Python | MIT (LICENSE file) | Use only for a dynamics tab (ODE from time series). Different problem. https://github.com/dynamicslab/pysindy |
| PyOperon 0.6.2 (2026-10) | active | cp312 wheels for macOS arm64 and Linux x86_64; **no Windows wheel** in this release | MIT | Optional strong baseline on Mac only. https://github.com/heal-research/pyoperon |
| PhySO 1.1.11 (2025-08) | pushed 2026-02 | pure Python, torch | MIT | Units-aware RL; optional comparison. https://github.com/WassimTenachi/PhySO |
| DSO / uDSR | original repo needs tensorflow 1.14 and numpy <=1.19; a torch port is linked from its README | not on PyPI as a usable package | BSD-3 | Skip. https://github.com/dso-org/deep-symbolic-optimization |
| Flash-ANSR | very active (pushed 2026-12-30) | `flash-ansr==0.19.1 simplipy==0.14.8` for published weights, Python >=3.12 | MIT (code and checked weights) | Best pretrained neural baseline. Use a separate env (conflicts, see section 11). https://github.com/psaegert/flash-ansr |

PyPI packages named `operon` (0.1.8, GPL, 2018) and `dso` (0.0.5, 2020) look unrelated. Do not install them.

---

## 3. Neural symbolic regression

| Model | Architecture | Params | Training data / compute | Constants | Code licence / weights |
|---|---|---|---|---|---|
| NeSymReS (2021) https://arxiv.org/abs/2106.06427 | Set Transformer encoder (5 ISAB, d=512, 8 heads, 50 inducing) + 5-layer decoder; 16-bit IEEE multi-hot inputs | about 26M (paper inconsistent: decoder 13M vs 15M) | about 225M distinct equations seen; 1.5M steps, batch 150, one RTX 2080, 33 days; 3 variables | placeholders, BFGS, 4 restarts | MIT; 10M and 100M checkpoints: https://huggingface.co/TommasoBendinelli/NeuralSymbolicRegressionThatScales |
| E2E, Kamienny et al. (2022) https://arxiv.org/abs/2204.10532 | point embedder + 4 encoder / 16 decoder layers, d=512 | about 86M | about 150M examples (derived); 32 GPUs, about 25 h (derived) | predicted as sign/mantissa/exponent tokens, then BFGS init | Apache-2.0 (majority of repo), archived; `model1.pt` (375 MB) still downloadable from the URL in `Example.ipynb`: https://github.com/facebookresearch/symbolicregression |
| SymFormer (2022) https://arxiv.org/abs/2205.15764 | 4-layer induced-set encoder d=384 + 4-layer decoder d=512, symbol head + constant regression head | about 95M | 130M univariate / 100M bivariate; 8x A100, about 33 h | joint prediction, then gradient descent | checkpoints linked, but repo has **no licence**: https://github.com/vastlik/symformer |
| TPSR (2023) https://arxiv.org/abs/2303.06833 | MCTS planning on top of frozen E2E | backbone only | no extra training; 4x RTX 8000 for evaluation | via refinement | MIT, needs E2E weights: https://github.com/deep-symbolic-mathematics/TPSR |
| ODEFormer (2023) https://arxiv.org/abs/2310.05573 | 4 encoder / 16 decoder layers, d=512 | about 86M | about 50M ODE systems; one A100, about 3 days | tokenised numbers | MIT; weights via Google Drive. ODE discovery only: https://github.com/sdascoli/odeformer |
| Flash-ANSR (ICML 2026) https://arxiv.org/abs/2602.08885 | Set Transformer variant (128 inducing / seed points) + decoder with RoPE; 32-bit IEEE multi-hot; SimpliPy simplification; up to 1024 points | 3.5M / 23.7M / 123.6M (1B in paper) | 1.5M steps, batch 128, generated on the fly; GPU and wall time **UNVERIFIED** | placeholders, Levenberg-Marquardt, 8 restarts | MIT, weights on Hugging Face |
| Shorter-formulae (2026-10) https://arxiv.org/abs/2610.03947 | formula transformer trained on simplified, canonically ordered targets + noise fine-tune | **UNVERIFIED** | **UNVERIFIED** | **UNVERIFIED** | MIT tag, weights: https://huggingface.co/ShwayW/shorter-formulae |
| Latent Equation Embedding (2026-05) https://arxiv.org/abs/2605.27245 | iterative latent refinement | **UNVERIFIED** | **UNVERIFIED** | **UNVERIFIED** | no code link found |

Flash-ANSR reports on FastSRB (115 expressions): 120M model about 58% numeric recovery vs PySR 50%, parity around 10 s inference; NeSymReS about 10%, E2E under 2.5%. These are the authors' numbers, not independently checked.

### Recommended design (one)
**NeSymReS-style set-to-sequence transformer with Flash-ANSR's two data lessons (32-bit IEEE inputs, aggressive simplification), about 10M parameters.** All sizes and throughput below are design estimates, **UNVERIFIED** until benchmarked.

- **Inputs:** up to 6 variables + y. Each float32 expanded to 32 IEEE-754 bits, so 7 x 32 = 224 features per point, zero-padded for unused variables. 16 to 256 points per sample.
- **Encoder:** linear projection, 3 ISAB blocks (d=256, 8 heads, 64 inducing points, FFN 2x), PMA with 32 seeds. Permutation invariant, linear in number of points.
- **Decoder:** 6 layers, d=256, 8 heads, FFN 4x, pre-norm, cross-attention to the 32 seeds. Max length 48 tokens. Use `torch.nn.functional.scaled_dot_product_attention`.
- **Tokenizer:** prefix notation, about 40 tokens: `<pad> <bos> <eos> <C>`, `x1..x6`, `add sub mul div pow`, `neg inv sqrt square cube exp log sin cos tanh abs`, integers -5..5, `pi`.
- **Constants:** one `<C>` placeholder; no numeric prediction. Fit by multi-start BFGS (`scipy.optimize`), 4 to 8 restarts, per candidate, in a process pool.
- **Generator:** Lample-Charton unary-binary trees (https://arxiv.org/abs/1912.01412); 1 to 12 operators, weighted toward `+ - * /` and toward small trees; insert `<C>` as affine factors; constants drawn from a mixed range (uniform in [-5, 5] plus log-uniform magnitudes 1e-2 to 1e2). Variable ranges: per variable pick low/high from a mix of positive-only log-uniform [1e-1, 1e2] and symmetric [-10, 10] (physics data is often positive).
- **Filtering:** reject NaN/inf/complex, |y| > 1e7, near-constant y, fewer than 16 valid points after 3 resamples, unused variables, and trivially reducible trees.
- **Simplify and dedupe:** canonicalise with SimpliPy 0.16.3 (MIT, https://github.com/psaegert/simplipy) or a small own rule set. Do not call `sympy.simplify` in the training loop (slow, can hang). Dedupe key = hash of the values of the skeleton on a fixed probe grid with fixed constants.
- **Leakage control:** compute the same hash for every Feynman / SRSD / demo target and drop matches from training. Report that you did.
- **Pipeline:** pre-generate a pool of 2 to 5M unique skeletons as shards; sample constants and points on the fly on CPU workers.
- **Training:** batch 256, AdamW, lr 3e-4 with warmup + cosine, bf16 autocast (`torch.amp.autocast("cuda", dtype=torch.bfloat16)`), grad clip 1.0, checkpoint and resume every 15 minutes, save `safetensors`. Start without `torch.compile` (Windows toolchain and Triton issues on sm_120 are reported: https://discuss.pytorch.org/t/rtx-5070-ti-blackwell-pytorch-nightly-triton-still-getting-sm-120-is-not-defined-for-option-gpu-name-error/220460).
- **Volume / time:** target 600k to 1M steps (about 150 to 250M examples). That needs 3 to 8 steps/s for 1 to 3 days. **Gate:** run a 1000-step benchmark first. If data-limited, grow the pre-generated pool or cut points to 128.
- **Data is the likely bottleneck**, not the GPU: 256 x 5 = 1280 samples/s. Windows DataLoader uses `spawn`, so generator objects must be picklable and the entry point guarded by `if __name__ == "__main__"`.
- **Decoding:** temperature sampling (256 to 1024 draws) plus beam 32 as an option; deduplicate; constrain to valid prefix arity and to variables present in the data; refine with BFGS; rank by held-out error plus a length penalty.
- **Second card (8 GB RTX 5060):** not pooled, so no naive DDP (the slower card and 8 GB would cap it). Use `CUDA_VISIBLE_DEVICES` for a separate job: (1) periodic recovery evaluation of the latest checkpoint while training continues, then (2) one ablation (noise augmentation on vs off, or 16 vs 32-bit inputs) on a smaller model. Both jobs compete for CPU: give the ablation pre-generated data.
- **On the Mac:** `tiny` config (d=64, 2 layers), a few hundred steps, overfit-one-batch test, tokenizer round-trip, generator invariants, BFGS recovery of known constants. CPU for tests; MPS optional.

---

## 4. Hybrid: neural proposals into PySR

PySR **does** support starting guesses:

```python
PySRRegressor(
    guesses=["x0 * x1 + 2.0", "sin(x0) / x1"],   # also [[..],[..]] for multi-output
    fraction_replaced_guesses=0.001,             # default; try 0.01 to 0.05 and ablate
)
# TemplateExpressionSpec form: guesses=[{"f": "#1 + #2", "p": [5.0, 10.0]}]
```
Sources: `pysr/sr.py` 2.7.3; https://pysr.ai/api/ ; the `guesses=` loop example in `docs/src/examples/instrumentation.md` at https://github.com/astroautomata/PySR

Backend behaviour (`src/SearchUtils.jl`, `parse_guesses`): each guess is parsed with the configured operators and variable names, its constants are optimised, and a warning is issued if it exceeds `maxsize`.

Integration steps: neural decode -> BFGS -> top 10 to 20 distinct -> emit infix using **only the job's operator set** and the sanitised variable names -> `guesses`. Map `square(x)`, `pow`, and unary minus explicitly and unit-test that each token round-trips into a real PySR run.

**Security, important:** guess strings are Julia syntax, and the parser calls `Core.eval` on call heads and constant sub-expressions (`DynamicExpressions.jl/src/Parse.jl`, https://github.com/SymbolicML/DynamicExpressions.jl). Treat `guesses`, `elementwise_loss`, `loss_function*`, `combine`, `early_stop_condition` strings, custom operator definitions and `input_stream` as **code**. Generate them only from our own token trees. No free-text box for any of them in the app.

Ablation to publish: PySR alone vs PySR + neural guesses vs neural alone, equal wall clock, several seeds, recovery-vs-time curve. A null result is acceptable and honest.

---

## 5. Benchmarks and evaluation

| Set | Where | Licence | Notes |
|---|---|---|---|
| SRBench 2025 | https://github.com/cavalab/srbench (branch `srbench_2025`) | GPL-3.0 | 25 methods, 24 PMLB datasets plus first-principles problems, 30 runs each. Use as reference; **do not vendor its code** |
| PMLB (includes Feynman and black-box sets) | https://github.com/EpistasisLab/penn-ml-benchmarks | MIT (**UNVERIFIED** in this pass) | |
| AI-Feynman | https://space.mit.edu/home/tegmark/aifeynman.html , code https://github.com/SJ001/AI-Feynman | code MIT; data licence **UNVERIFIED** | Heavily memorised by LLMs |
| SRSD-Feynman easy/medium/hard | https://huggingface.co/datasets/yoshitomo-matsubara/srsd-feynman_easy (and siblings) | CC-BY-4.0 (checked for `easy`) | Realistic sampling ranges. https://github.com/omron-sinicx/srsd-benchmark |
| LLM-SRBench | https://huggingface.co/datasets/nnheui/llm-srbench , https://github.com/deep-symbolic-mathematics/llm-srbench | **no licence stated**; gated (auto) | LSR-Transform (111 problems) and synthetic domains. Download at run time, do not redistribute. https://arxiv.org/abs/2504.10415 |
| FastSRB (115 expressions) | used by https://arxiv.org/abs/2602.08885 | **UNVERIFIED** | |

**Metrics:** R2 on held-out in-range points **and** on extrapolation ranges; accuracy at tolerance (fraction within 5% relative error); numeric recovery (near-zero error on fresh points); symbolic recovery; complexity (PySR node count) ; wall time; recovery rate over seeds.

**SymPy equivalence pitfalls**
- SRBench-style symbolic solution: difference from truth is a constant, or ratio is a non-zero constant (https://arxiv.org/abs/2107.14351).
- `simplify` has no time bound: run in a child process with a hard timeout (e.g. 10 s) and record "unknown", not "false".
- Fitted constants (6.2831 vs 2*pi) need rounding / constant matching with stated tolerance.
- Domain assumptions matter: declare `positive=True` / `real=True` symbols only when the sampled ranges justify it (`sqrt(x**2)` vs `x`).
- PySR's protected operators have domain behaviour that SymPy export may not mirror. Always confirm numerically on the raw data.
- Report numeric and symbolic recovery separately.

**Leakage:** split by canonical skeleton hash, never by instance. Feynman skeletons appear naturally in random generators, so decontaminate.

---

## 6. LLM-hybrid methods

- LLM-SR (program search with an LLM): https://arxiv.org/abs/2404.18400 , MIT code https://github.com/deep-symbolic-mathematics/LLM-SR . The authors show signs of Feynman recitation by LLMs.
- LaSR (LLM-learned concept library on SymbolicRegression.jl): https://arxiv.org/abs/2409.09359 , https://github.com/trishullab/LibraryAugmentedSymbolicRegression.jl
- On LLM-SRBench, best reported symbolic accuracy for LLM-based methods is about 31% (https://arxiv.org/abs/2504.10415).

**Is cheap plausibility ranking worth it?** Yes, but only as a late, optional, off-by-default feature. No study validating this exact feature was found (**UNVERIFIED** value). Order of work: (1) deterministic checks (units, finite on domain, limiting behaviour, monotonicity, symmetry, extrapolation error); (2) optional LLM commentary on the top 5 front entries, behind a swappable provider interface. Rules: it never changes numeric scores, is labelled as opinion, sends only expressions and user-chosen variable descriptions (no raw data), and variable names are treated as untrusted prompt-injection input. Do not build a LLM-SR/LaSR loop in this sprint.

---

## 7. Demos

Ranges are suggestions. "Speed" is an expectation from expression size; nothing was run (**UNVERIFIED**). Add Gaussian noise as a fraction of std(y): 0, 1%, 5%. Use 200 to 500 points, fixed seed.

| # | Demo | Formula | Sampling | Operators | Expected on laptop |
|---|---|---|---|---|---|
| 1 | Pendulum period (units demo) | T = 2*pi*sqrt(L/g) | L in [0.1, 3] m, g in [1.6, 25] | `* / sqrt` | seconds |
| 2 | Kinetic energy | E = 0.5*m*v^2 | m [0.1, 10], v [0, 20] | `* square` | seconds |
| 3 | Inverse-square law | F = q1*q2/r^2 | q [1, 5], r [0.5, 5] | `* / square` | seconds |
| 4 | Kepler third law (G=1) | T = 2*pi*sqrt(a^3/M) | a [0.5, 5], M [0.5, 5] | `* / sqrt cube` | under a minute |
| 5 | Projectile range | R = v^2*sin(2*theta)/9.81 | v [5, 30], theta [0.1, 1.47] | `* / square sin` | about a minute |
| 6 | Relativistic momentum | p = m*v/sqrt(1-v^2) | m [0.5, 3], v [0.05, 0.95] | `- * / sqrt square` | 1 to 3 minutes |
| 7 | Damped oscillator | x = exp(-0.3*t)*cos(3*t) | t [0, 10], 400 pts | `* exp cos` | 1 to 5 minutes, seed sensitive |
| 8 | Planck shape (stretch) | B = x^3/(exp(x)-1) | x [0.1, 10] | `- / cube exp` | minutes, may return approximations |

README hero demos: 1, 4, 6. Ship precomputed result bundles so the app demos instantly without Julia.

---

## 8. Safety

- **No `sympify`, `parse_expr`, `eval`, or `exec` on user text.** SymPy documents that `parse_expr` uses `eval` and must not receive unsanitised input: https://docs.sympy.org/latest/modules/parsing.html (`sympify` of a string goes through the same parser; general knowledge).
- User expression parser: length cap (e.g. 500 chars), `ast.parse(mode="eval")`, walk with a whitelist (BinOp + - * / **, UnaryOp -, Call to listed functions by bare name, known variable names, numeric constants), depth and node caps, bounded exponents (block `9**9**9`), then build SymPy objects node by node or evaluate with our own NumPy interpreter.
- **Julia strings are code** (section 4).
- **CSV:** cap upload size (`server.maxUploadSize`), rows (e.g. 50k, subsample), columns (e.g. 10 features); `pandas.read_csv` only; require numeric and finite; reject constant target; map headers to `x0..xN` internally and keep originals only as escaped display labels (never into Julia, LaTeX or file paths); neutralise cells starting `= + - @` in any exported text.
- **Arrays:** `np.load(..., allow_pickle=False)`.
- **Pickle:** never load user checkpoints (`PySRRegressor.from_file` uses `checkpoint.pkl`); `torch.load(weights_only=True)` or safetensors.
- **Resources:** one job at a time, hard wall-clock timeout plus parent-side kill, `maxsize` cap, UUID run directories, cleanup.
- Exported Python must be generated from our AST, not by concatenating user text.
- If ever hosted publicly, run the worker in a container without secrets. Do not host it in this sprint.

---

## 9. Competitors and differentiation

Existing: PySR itself; Flash-ANSR (neural + PySR hybrid); SR Studio, a new local web UI over PySR with CSV upload and Pareto front (https://github.com/ashokmedasani/symbolic_regression); a browser-only CSV-to-Pareto tool (https://github.com/migueltorrescosta/tools/issues/18); a PySR Streamlit app for finance factors (https://community.portfolio123.com/t/symbolic-regression-for-feature-generation-free-streamlit-app-made-for-p123/76450); rEGGression for exploring fronts (https://arxiv.org/abs/2501.17859); HeuristicLab (desktop); TuringBot and Eureqa (commercial / historical, current state **UNVERIFIED**). **"Upload CSV, run PySR, plot Pareto" alone is not differentiated.**

Differentiators, in priority order:
1. **Trust report per equation:** interpolation vs extrapolation error on a held-out slab, residual plots, constant confidence intervals by bootstrap, stability (how often the same skeleton appears across seeds).
2. **Units-first workflow:** units in the upload form, dimensional consistency badge per equation, with a before/after demo.
3. **Proposer ablation inside the app:** overlay fronts of PySR, neural, and hybrid with provenance per point and recovery-vs-time.
4. **"Which experiment next?":** where the top two candidates disagree most within allowed ranges.
5. **Reproducible run bundle:** data hash, config, seed, versions, front, LaTeX and safe Python export.

---

## 10. PyTorch / CUDA on 50-series, risks, cuts

- RTX 50-series (Blackwell, `sm_120`) is supported in CUDA 12.8+ builds since PyTorch 2.7 (forum: https://discuss.pytorch.org/t/pytorch-support-for-sm120/216099).
- Current stable is 2.16.0. Windows cp312 wheels exist at `whl/cu132` (checked index) and `cu134`: https://download.pytorch.org/whl/cu132/torch/ , https://pytorch.org/get-started/locally/
- Install on Windows: `pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cu132`. A plain PyPI install may give a CPU-only build; verify with `torch.cuda.is_available()` and `"sm_120" in torch.cuda.get_arch_list()`.
- Minimum NVIDIA driver for cu132: **UNVERIFIED**; update the driver first. Fallback if the driver cannot run cu132: `torch==2.14.1` from `whl/cu130`. Do not use `cu126` builds: `sm_120` needs CUDA 12.8 or newer.

### Top risks
1. Neural training underdelivers (data throughput, weak recovery). Mitigate: benchmark gate, honest ablation, tiny model first.
2. Julia install / precompile friction or crashes (especially Windows). Mitigate: worker isolation, gplearn fallback, precomputed demo bundles.
3. 8 GB RAM on the Mac: Julia + Streamlit + browser + torch is tight. Mitigate: one job, 4 threads, smoke training not concurrent with searches.
4. Code execution through expression strings. Mitigate: section 8 with tests.
5. Very new releases (torch 2.16.0, scikit-learn 1.10, numpy 2.6). Mitigate: the pins below.
6. Guess-seeding gives no measurable gain.
7. Unattended Windows training dies (sleep, updates, OOM). Mitigate: resume from checkpoint, disable sleep.

### Cut order (first cut first)
LLM ranking -> "which experiment next" -> PySINDy tab -> PyOperon baseline -> second-card ablation -> LLM-SRBench/SRBench runs (keep SRSD-easy + demos) -> TemplateExpressionSpec UI -> neural integration in the UI (keep code, tests and training script).
Never cut: PySR worker, Pareto plot, safe parsing, 3 demos, tests, README.

---

## 11. Recommended stack

Python 3.12. A dedicated env is advisable if the shared one cannot take these pins. A pip dry run (no install) resolved this full set for both `macosx_14_0_arm64` and `win_amd64` on cp312. Resolution is not a runtime test.

```
pysr==2.7.3
juliacall==0.9.36        # PySR requires <0.9.37
juliapkg==0.1.28
torch==2.16.0            # Windows: from https://download.pytorch.org/whl/cu132
numpy==2.5.5
scipy==1.18.1
pandas==3.0.6
scikit-learn==1.9.1      # 1.10.0 postdates PySR 2.7.3; compatibility untested
sympy==1.14.0
simplipy==0.16.3
safetensors==0.8.0
streamlit==1.69.0
plotly==7.3.0
pyyaml==6.0.5
tqdm==4.70.2
pytest==9.2.0
gplearn==0.4.3           # fallback engine
pysindy==2.1.0           # optional dynamics tab
```
Julia: let juliapkg install it (or set `PYTHON_JULIAPKG_EXE`). Note the exact version used in the README and commit no `julia_env` directory.

**Conflicts**
- PySR 2.7.3 vs juliacall >=0.9.37: incompatible.
- Flash-ANSR 0.19.1 (needed for published weights) pins `simplipy<0.15`, `symbolic-data<0.19`, and its `[pysr]` extra pins `pysr==2.4.0`; it also pulls `wandb`. Conflicts with this stack: use a **separate env** if benchmarking it.
- torch and juliacall in one process: avoid.
- PyOperon has no Windows wheel.

## 12. Do not use

| Item | Reason |
|---|---|
| `sympify` / `parse_expr` / `eval` on user input | code execution |
| Free-text custom operators, losses, templates, guesses in the UI | Julia code execution |
| PySR inside the Streamlit script thread | signals and thread issues, no clean cancel |
| torch + PySR in one process | documented heap corruption / segfaults |
| Naive DDP across 5070 + 5060 | unequal cards, 8 GB cap, little gain |
| Training an E2E/ODEFormer-size (86M) or SymFormer-size model | data and compute exceed the window |
| SymFormer code/weights | no licence |
| Original DSO (TensorFlow 1.14) | unbuildable on current Python |
| Vendoring SRBench code | GPL-3.0 |
| Redistributing LLM-SRBench data | no stated licence, gated |
| PyPI `operon`, `dso` | stale or unrelated packages |
| `sympy.simplify` in the training loop | slow, unbounded |
| `denoise=True` on large data | cubic cost |
| Loading third-party `.pkl` checkpoints | arbitrary code execution |

## 13. Still unverified
First-run time and disk use; which Julia version juliapkg picks; PySR runtime behaviour under this worker design (including `warm_start` chunking) on macOS and Windows; demo recovery times; neural model size/throughput/quality; cu132 driver minimum; Windows `torch.compile`; scikit-learn 1.10 and numpy 2.6 compatibility; PMLB and AI-Feynman data licences; TuringBot/Eureqa status; value of LLM plausibility ranking.
