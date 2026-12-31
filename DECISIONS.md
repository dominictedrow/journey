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
| D-011 | 2026-12-31 | S01 prior-art gate: **passed, with the contribution restated.** Monk annotator-geography variation is already published (Schumann et al., NeurIPS 2023; RESEARCH §9.1), so §2's US/India 4x split is demoted to a domain-specific quantification at scale, cited to them. The headline contribution is now the untaken question: whether the *fairness verdict* moves with the stratifying label (§9.2). Frame it against the proxy-error fairness literature, which runs this analysis under assumed error rates for want of ground truth, where SCIN supplies four real simultaneous measurements. | Claude (searches + full paper read), reported to Dom |
| D-012 | 2026-12-31 | Dermatologist Fitzpatrick (RESEARCH §8.2): the primary value is `fst_derm_modal` = the mode over whichever of raters 1-3 are present, with no-mode and tie cases resolved to the median rounded **toward the darker type**. One rater means it equals rater 1, so there is no sample loss versus a rater-1-only label (4,302 vs 577 cases). Darker tie-breaking is deliberately the direction that *shrinks* the self-report-vs-dermatologist gap this repo reports, so the rule cannot be accused of manufacturing the headline. `fst_derm_1` is kept so the rater-1 table in §2 stays reproducible. | Claude |
| D-013 | 2026-12-31 | Missingness is three-valued and never silently merged: an empty cell is `missing`, self-reported `NONE_IDENTIFIED` (328 cases) is `declined`, and a Monk label with a gradability flag of false is `ungradable`. All three become NA for analysis, but the counts are reported separately in every table, because collapsing them is exactly how a denominator quietly changes between tables (the S05 audit hunts for this). | Claude |

