# Upstream `google-research/ple` — Repository Summary

Concise (≤ 10-line) summaries of each upstream documentation file, compiled during Phase 0.

---

## 1. `README.md`
- PLE is an 85-task benchmark (29 public dev, 56 hidden test) across structural (10), civil (18), electrical (27), and mechanical (30) engineering.
- Deliverables (calc packages, memos, spreadsheets, DXF/IFC models, code) are graded `0` to `1` via `checks`, `rubric`, or `checks-judge`.
- An entry is a GitHub commit with `submission.yaml`, WebSocket `serve.py`, and unpacked `artifacts/` from the 29 dev tasks.
- Dev tasks live in gated Hugging Face dataset `google/physical-engineerings-last-exam` (`HF_TOKEN` required on first download).
- Local workflow uses Docker + `uv` + `harbor==0.20.0 --with websockets`, `kit/model_proxy` (or local endpoint), `python -m kit check`, and `eval/run.py`.

## 2. `docs/rules.md`
- **Scoring (`tests/paper_score.py` design tasks):** $s = 0.4 p + 0.6 G O'$ per item (`p` = constraint pass rate, `G = 1` iff **all** hard safety/feasibility constraints pass, `O'` = normalized objective gain over naive baseline).
- Run score = mean across all tasks; missing/unmeasured tasks score `0`. Pre-crash/pre-timeout deliverables already written in the task container are still graded.
- Harnesses that fail before producing any model output retry up to 3 attempts; resource exhaustion or `400` bad requests count as the harness's final outcome.
- **Fair play:** Never hard-code answers, branch on task IDs, read graders/reference files, read own `artifacts/`, or bypass the egress proxy (no web search or provider-hosted tools).
- Exported `artifacts/` must come unaltered from `eval/run.py` running the exact submitted harness and `model_api`.

## 3. `kit/README.md` & `docs/protocol.md`
- **Build container:** `debian:bookworm` + `uv` + Node 22 (30 min max, internet allowed during `install` only). Must install into `/opt/harness` (`uv venv --python 3.12 /opt/harness/venv`, NOT `python3 -m venv`). Bundle ≤ 2 GiB packed / 8 GiB unpacked; repo + `.git` ≤ 1 GiB.
- **Serve container:** `linux/amd64`, unprivileged `uid 1000`, read-only rootfs, **2 CPUs, 4 GB RAM, 512 PIDs**, 1 GB `/tmp` + 1 GB `$HOME`, must bind `0.0.0.0:$PORT` in ≤ 120 s. Egress proxy drops connections idle > 30 min.
- **Protocol v1:** JSON over WebSocket (≤ 16 MiB frames, `ping_interval=None`, ≤ 8 concurrent requests): `exec` (fresh `bash -c` per call, 100 KB output cap), `read_file`/`write_file` (≤ 10 MB per call, `append: true` for larger), `http` (Streamable HTTP to task MCP servers), plus `log`, `usage`, `done`, `error`.
- **Formats graders extract directly:** `.txt`, `.md`, `.csv`, `.json`, `.yaml`, `.py`, `.html`, `.xml`, `.docx`, `.xlsx`, `.pptx`, `.pdf` (avoid `.odt`/`.ods`).

## 4. `docs/models.md` & `docs/local-models.md`
- **11 sponsored `google-cloud/<id>` models:** `gemini-4-argon`, `gemini-4-carbon`, `gemini-4-neon`, `gemini-4-hydrogen`, `gemini-3.8-flash`, `gemini-3.1-pro-preview`, `claude-opus-5-5`, `gpt-oss-120b`, `glm-5.2`, `gemma-4-26b`, `llama-4-maverick`.
- Gateway defaults to max reasoning (`max` on Claude/GLM, `high` on Gemini/gpt-oss). Provider-hosted tools (search, code interpreter, URL fetch) return HTTP `400`.
- Model quirks: Claude requires explicit `cache_control` breakpoints and rejects `temperature`/`top_p`/forced `tool_choice`; Gemini 4 Argon rejects `thinkingBudget` (use `reasoning_effort: high`) and requires round-tripping thought signatures.
- Local GPU serving uses `openai-compatible/<model>` + vLLM/SGLang/llama.cpp/Ollama behind a Caddy auth gate (`--model-base-url http://<host>:8090/v1`, local runs only).

## 5. `eval/README.md` & `docs/artifacts.md`
- **Host sizing:** Task containers take 2–4 CPUs and 4–12 GB RAM *plus* 2 CPUs and 4.25 GB for serve+egress (up to **6 CPUs & 16.25 GB RAM** per slot). 12 rubric tasks build ~17 GB MCP "world" Docker images. Timed verifiers lose points under Apple Silicon `linux/amd64` emulation.
- **Windows WSL2 rule:** Must clone & run inside native WSL2 Linux filesystem (`~/`, never `/mnt/c`), keep `core.symlinks=true`, and enforce LF line endings (`* text=auto eol=lf`).
- **Judge priority:** (1) `JUDGE_BASE_URL` + `JUDGE_API_KEY` + `JUDGE_MODEL` (default `claude-opus-5-5`), (2) `MODEL_PROXY_URL` (`<model>-judge`), or (3) entry's own local model. `--regrade` replays judge failures cheaply.
- **Artifacts limits:** Unpacked `artifacts/` ≤ 512 MiB & ≤ 10,000 files total; ≤ 256 MiB & ≤ 2,000 files per task; ≤ 95 MiB per file; no LFS, no symlinks; verified by `kit artifacts` and `eval/run.py --artifacts`.

## 6. `eval/dev_set.yaml` (29 Dev Tasks)
- **Discipline split:** 4 Structural, 9 Civil, 9 Electrical, 7 Mechanical (all `time_limit_min: 360`).
- **Grading split:** 12 `checks`, 14 `rubric` (all `final_message: true`, 12 with `/app/tools/.apps_data/` MCP world apps), 3 `checks-judge` (`eor-review-corrections`, `foundation-strategy`, `lv-cable-sizing`).
- **Deliverable shapes:** `.py` scripts (`data-hall-mep-routing*`), `.ifc` (`data-center-site-model`), `submission.zip` packages (12 tasks — note duplicate `/filesystem/filesystem/...` fallback paths on 4 tasks!), and workspace `/app/files/` or MCP `/app/tools/.apps_data/` states.

## 7. `sample_submissions/`
- **`minimal` (< 250 LOC, `gemini-3.8-flash`):** Single tool loop (`bash`, `read_file`, `write_file`), wrap-up 4 min before deadline, context middle-clipping; omits MCP tools & streaming.
- **`plan-verify` (`claude-opus-5-5`):** Splits `minimal` into Planner (10% time) → Worker (65%) → fresh-context Verifier + up to 2 fix rounds; also omits MCP tools.
- **`custom-openai` (`gpt-oss-120b`) & `local-model`:** Full Python reference harness on `taskbridge.py` adding `edit_file`, smart MCP discovery (`mcp_find`/`mcp_call` when >128 tools or >40 KB schema), streaming, token-threshold compaction into notes, and provider field preservation.
- **Agent adapters:** `hermes-opus`, `pi-opus`, `agy-gemini` (Antigravity CLI 1.4.10), plus `node-protocol` (JS).
