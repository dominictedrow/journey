# Decisions

Append-only. To change a decision, add a new row that names the old one.

| ID | Date | Decision | Decided by |
|---|---|---|---|
| D-001 | 2026-12-31 | Tiered evidence, never averaged. A trusted C2PA signature beats any ML score. | Dom (evidence-first), Claude (rules) |
| D-002 | 2026-12-31 | Pretrained detectors now; our own training later on the Windows box. | Dom |
| D-003 | 2026-12-31 | No "human" or "real" verdict. SynthID is shown as not checkable. | Claude (research) |
| D-004 | 2026-12-31 | One shared conda env, `ceo_stim`. The `ai` env is never touched. | Dom |
| D-005 | 2026-12-31 | Streamlit UI. One Claude window per project, 1-2 subagents per session. | Dom |
| D-006 | 2026-12-31 | Push this branch at the end of each session. Never `main`, never force-push. | Dom |
