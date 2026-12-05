# ple: Agent Harness on Physical-Engineering's Last Exam (Kaggle 2026–2027)

> **Part of [journey](https://github.com/dominictedrow/journey)**, Dom's ML and software portfolio.
>
> **How this was built: 🤖 vibe coded.** AI coding agents (Antigravity / Gemini & Claude Code) wrote the code. I picked the goal, made the design calls, and steered and tested the work.
>
> **When:** 2026-12 → 2027-01 · **Branch:** `vibe/ple` · [All vibe projects](https://github.com/dominictedrow/journey/tree/vibe-projects)

Competition entry and research workspace for Google's **Physical-Engineering's Last Exam (PLE)** agent harness benchmark (85 real-world structural, civil, electrical, and mechanical engineering tasks).

## Start Here

| Path | Purpose |
|---|---|
| [`GEMINI.md`](GEMINI.md) / [`CLAUDE.md`](CLAUDE.md) | Hard rules (fair play, paid API gate, decision sovereignty), container contract, and architecture thesis |
| [`BUILD_PLAN.md`](BUILD_PLAN.md) | End-to-end phased plan (Phase 0 Setup → Phase 1 Recon → Phase 2 Harness v1 → Phase 3 Ablations → Phase 4 Submission) |
| [`WINDOWS_MIGRATION.md`](WINDOWS_MIGRATION.md) | Exact WSL2 setup commands to continue seamlessly on the Windows RTX 5070 + RTX 5060 box |
| [`PLE_FINDINGS.md`](PLE_FINDINGS.md) | Competition rules, scoring formula ($s = 0.4p + 0.6GO'$), literature evidence, and full idea log |
| [`PLE_BASELINE_SPEC.md`](PLE_BASELINE_SPEC.md) | Baseline Recon Sprint specification (Tracks A–E) |
| [`notes/`](notes/) | `DECISION_LOG.md`, `IDEA_LOG.md`, `EXPERIMENTS.md`, `QUESTIONS.md`, `repo_summary.md` |
| [`recon/`](recon/) | 29-task census, parser benchmarks, baseline scores, failure breakdown, and `GAP_REPORT.md` |
| [`tools/parsers/`](tools/parsers/) | Compact file-family dumpers (DXF, IFC, PDF, XLSX, Email/Docx) |
| [`writeup/`](writeup/) | Stage 1 2,000-word Kaggle Writeup outline and figures |
| `submission.yaml`, `serve.py`, `taskbridge.py` | Root entry files validated by `python -m kit check` |

## License

Apache License 2.0 — see [`LICENSE`](LICENSE).
