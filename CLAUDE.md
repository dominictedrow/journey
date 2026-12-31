# CLAUDE.md: equation_discovery

This is a symbolic regression tool that recovers readable equations from data (PySR plus our own neural model). It lives on branch `vibe/equation_discovery` of the public `journey` repo.

## Start of every session
1. Read `START_HERE.md`: current checkpoint and next exact task.
2. Read the newest file in `docs/handoffs/`.
3. Read this session's section in `docs/PLAN.md`. Open `docs/RESEARCH.md` only for the part you need.
4. Tell Dom in two or three lines where we are and what you are about to do, then start. Don't wait for approval.

## End of every session (also when context or usage is running low)
1. Fast tests and `ruff check` pass, or the failure is written down.
2. Write `docs/handoffs/YYYY-MM-DD_sNN_<topic>.md` from the template.
3. Update `START_HERE.md`: new checkpoint on top, tick the session, set the next exact task.
4. Record design changes in `DECISIONS.md` (append-only).
5. Secret-scan the diff, commit files by name, push this branch.

Commit after each working piece, not only at the end. Usage can run out mid-session, and uncommitted work without a handoff is what gets lost.

## Subagents
- Dom explicitly asked for 1-2 subagents in most sessions. `docs/PLAN.md` names them and the files each one owns. Never more than 2 at once.
- Write the shared interfaces (`schemas`, function signatures) yourself first. Then hand out parts that don't overlap.
- Builders are `general-purpose` agents, not `master` or `slave`. A builder's prompt contains its files, the interface, the tests it must pass, and "don't touch git or other files, don't spawn agents".
- Audits use `code-reviewer`. Check each finding against the code before fixing it.
- Subagents never commit or push. You do.

## Environment
- Conda env `ceo_stim` (Python 3.12), shared with the two sibling projects. Never use `ai`, never create a venv.
- Run things as `conda run --no-capture-output -n ceo_stim <command>`.
- Installing: add to `pyproject.toml`, then `python scripts/heavy.py pip install ...`, then `pip check`. Never change the installed version of torch, numpy, pandas, transformers or streamlit; the siblings depend on them. If a package demands that, pick another package.
- The Mac is an M3 with 8 GB of RAM. Load one model at a time and free it afterwards. Run model loads, smoke training and slow tests through `scripts/heavy.py`, which queues across projects.
- Ports: Streamlit 8502, API 8002.
- The drive is FAT: no symlinks, 4 GB file limit, and stray `._*` files. Leave Hugging Face caches in the home folder.

## Tests
- `pytest -m "not slow and not network"` is the fast suite. Keep it under a minute, with no model downloads.
- Mark model-loading or long tests `slow` and anything online `network`. Run them before closing a session that touched that code.
- Never weaken a test to make it pass. Report real numbers, including bad ones.

## Training
Real training happens later on a Windows box: RTX 5070 (12 GB) and RTX 5060 (8 GB). They are two separate cards, not 20 GB of pooled memory. Size each model for one card. Code must be device-agnostic (cuda, mps, cpu), use `pathlib`, guard entry points with `if __name__ == "__main__"`, and resume from checkpoints. `TRAINING.md` must always hold the one command to run after `git pull`.

## Git
- Remote `origin` is `github.com/dominictedrow/journey`. Dom gave standing permission to push `vibe/equation_discovery` at the end of each session.
- Never push any other branch, never force-push, never touch `main`.
- The repo is public. Stage by name (never `git add -A` or `.`), and check for keys, `.env` content, personal files and unlicensed data first.
