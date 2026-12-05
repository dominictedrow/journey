# Windows + WSL2 Migration Guide

Why we migrate heavy Docker runs to the Windows box:
- `ple/eval/README.md` specifies **≥ 6 CPUs and 16.25 GB RAM** per parallel task slot, ~17 GB Docker images for the 12 MCP world-environment rubric tasks, and native `linux/amd64` execution (timed verifiers lose points under Apple Silicon `linux/amd64` emulation, and the M3 MacBook has 8 GB RAM / 23 GB free on `/`).
- Our Windows machine has native `x86_64` + **RTX 5070 (12 GB) + RTX 5060 (8 GB)** (20 GB total VRAM for local model testing) + 16 GB RAM (upgradeable / configurable WSL2 swap).

---

## Critical WSL2 Rules (from `ple/eval/README.md`)

1. **Everything MUST live inside the native WSL2 Linux filesystem (`~/...`), NEVER under `/mnt/c/...`.**
   - `/mnt/c` breaks `core.symlinks` (`kit check` refuses `core.symlinks=false`), causes CRLF line-ending bugs in container bash scripts, and kills Docker bind-mount I/O speed.
2. Keep `.gitattributes` (`* text=auto eol=lf`) intact and verify `git config core.symlinks` is `true`.

---

## 5-Minute WSL2 Bootstrap

Open an Ubuntu WSL2 terminal (`cd ~`) and run:

```bash
# 1. Create workspace inside Linux home directory (NOT /mnt/c)
mkdir -p ~/ple-workspace && cd ~/ple-workspace

# 2. Clone upstream PLE kit/evaluator (keep untouched)
git clone https://github.com/google-research/ple.git ple

# 3. Clone our harness branch directly from dominictedrow/journey
git clone -b vibe/ple https://github.com/dominictedrow/journey.git ple-harness
git -C ple-harness config core.autocrlf input
git -C ple-harness config core.symlinks true

# 4. Install uv + Harbor 0.20.0 (with websockets)
curl -LsSf https://astral.sh/uv/install.sh | sh
uv tool install harbor==0.20.0 --with websockets

# 5. (Optional) Create matching conda/uv Python 3.12 dev env for local pytest & parser scripts
uv venv --python 3.12 ple-harness/.venv
uv pip install --python ple-harness/.venv/bin/python -r ple-harness/requirements.txt pyyaml tiktoken pint pytest ezdxf openpyxl pdfplumber pymupdf python-docx

# 6. Create ple/local.env (gitignored inside ple/, NEVER inside ple-harness/)
cat << 'EOF' > ple/local.env
HF_TOKEN=<your_huggingface_read_token>
# Option A: Google Cloud Vertex proxy (kit/model_proxy/start.sh)
# MODEL_PROXY_URL=http://localhost:4000
# MODEL_PROXY_KEY=<random_hex>
# Option B: Local vLLM / llama.cpp behind Caddy gate on port 8090
# MODEL_API_KEY=<random_hex>
# JUDGE_BASE_URL=...
# JUDGE_API_KEY=...
# JUDGE_MODEL=...
EOF

# 7. Validate submission structure (no Docker needed)
cd ~/ple-workspace/ple
uv run python -m kit validate ../ple-harness
```

---

## Syncing Work Between Mac and Windows

Because `ple-harness/` tracks `origin/vibe/ple` on `https://github.com/dominictedrow/journey.git`:
- **On Mac (after docs/code/recon updates):**
  ```bash
  git -C ple-harness status
  git -C ple-harness push origin vibe/ple
  ```
- **On Windows WSL2:**
  ```bash
  git -C ~/ple-workspace/ple-harness pull --ff-only origin vibe/ple
  ```
