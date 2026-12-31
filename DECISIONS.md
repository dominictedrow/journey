# Decisions

Append-only. To change a decision, add a new row that names the old one.

| ID | Date | Decision | Decided by |
|---|---|---|---|
| D-001 | 2026-12-31 | The contribution is measurement validity, not accuracy. The classifier only has to be representative of what people build, not good. | Dom, Claude (research) |
| D-002 | 2026-12-31 | SCIN only. It is the single public derm dataset with four skin-tone labels on the same images, and the only one with no non-commercial clause. | Claude (licence read), Dom |
| D-003 | 2026-12-31 | Bin the scales before measuring model performance (FST I-II / III-IV / V-VI; Monk 1-3 / 4-6 / 7-10). Dermatologist FST VI is 69 cases and Monk 8-10 is 17 for India raters. Pre-register the bins so they cannot look chosen after seeing results. | Claude (computed counts) |
| D-004 | 2026-12-31 | Bootstrap confidence intervals on every reported gap, and publish the interval width next to the point estimate. No bare point estimates. | Claude |
| D-005 | 2026-12-31 | No efficacy, diagnosis or clinical claim of any kind. This is a study of labels, not a medical tool. | Dom, Claude |
| D-006 | 2026-12-31 | Report the negative result if the fairness verdict turns out stable across labels. The question is worth answering either way. | Dom |
| D-007 | 2026-12-31 | Pivoted here from an image-to-compound formulation generator. SCIN's condition labels are too thin for the seven-condition scope (seborrheic dermatitis 28 cases, rosacea 34, acne 64) and it has no atopic dermatitis label; the formulary research was also blocked by safeguards. | Dom |
| D-008 | 2026-12-31 | One shared conda env, `ceo_stim`. The `ai` env is never touched. | Dom |
| D-009 | 2026-12-31 | Streamlit UI. One Claude window per project, 1-2 subagents per session. | Dom |
| D-010 | 2026-12-31 | Push this branch at the end of each session. Never `main`, never force-push. | Dom |
