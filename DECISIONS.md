# Decisions

Append-only. To change a decision, add a new row that names the old one.

| ID | Date | Decision | Decided by |
|---|---|---|---|
| D-001 | 2026-12-31 | PySR plus our own neural model that proposes equations. | Dom |
| D-002 | 2026-12-31 | UI, PySR worker and neural inference are separate processes. torch and Julia never share one. | Claude (research) |
| D-003 | 2026-12-31 | Strings passed to PySR are treated as code. No free-text operators, losses or guesses. | Claude (research) |
| D-004 | 2026-12-31 | One shared conda env, `ceo_stim`. The `ai` env is never touched. | Dom |
| D-005 | 2026-12-31 | Streamlit UI. One Claude window per project, 1-2 subagents per session. | Dom |
| D-006 | 2026-12-31 | Push this branch at the end of each session. Never `main`, never force-push. | Dom |
