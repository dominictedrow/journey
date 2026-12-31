# Decisions

Append-only. To change a decision, add a new row that names the old one.

| ID | Date | Decision | Decided by |
|---|---|---|---|
| D-001 | 2026-12-31 | Swappable LLM backends, Claude CLI first for local development. | Dom |
| D-002 | 2026-12-31 | Public users default to an API key. The CLI backend is local and personal only. | Claude (Anthropic terms, see RESEARCH.md section 4.2) |
| D-003 | 2026-12-31 | pypdfium2 instead of PyMuPDF, to avoid the AGPL licence. | Claude (research) |
| D-004 | 2026-12-31 | One shared conda env, `ceo_stim`. The `ai` env is never touched. | Dom |
| D-005 | 2026-12-31 | Streamlit UI. One Claude window per project, 1-2 subagents per session. | Dom |
| D-006 | 2026-12-31 | Push this branch at the end of each session. Never `main`, never force-push. | Dom |
