# Decisions

Append-only. To change a decision, add a new row that names the old one.

| ID | Date | Decision | Decided by |
|---|---|---|---|
| D-001 | 2026-12-31 | The question is "do exogenous data add skill over persistence, scored without leakage?" — not "does a fancy model beat a boosted tree". The latter is the expected answer from the forecasting literature and is a weak headline. Every experiment runs in an exogenous-only and an exogenous-plus-lags variant so the cost of the constraint is visible. | Claude (research), Dom |
| D-002 | 2026-12-31 | Weekly `n_total` is the primary target; `capacity` (modelled tonnes) is secondary. Tonnage depends on crew-typed draft and has no chokepoint-level validation. | Claude (research) |
| D-003 | 2026-12-31 | Build Panama first, then treat the other chokepoints as the generalisation test. ACP draft restrictions are announced weeks ahead and are genuinely exogenous, so it is the one place exogenous-only forecasting has a plausible edge. | Claude (research), Dom |
| D-004 | 2026-12-31 | Snapshot PortWatch weekly into `data/snapshots/YYYY-MM-DD/`. History is restated in method batches and there is no official vintage archive. | Claude (research) |
| D-005 | 2026-12-31 | Open-Meteo for weather and waves, not ERA5, unless a specific need appears. No key, CC BY 4.0, enough for point covariates. | Claude (research) |
| D-006 | 2026-12-31 | Every covariate is keyed by publication date, not reference period. A monthly index for September is not known in September. | Claude (research) |
| D-007 | 2026-12-31 | Hormuz after 2026-03-01 is excluded from headline scoring and reported separately. GPS jamming makes the AIS-derived truth unreliable there and the residual error is unquantified. | Claude (research) |
| D-008 | 2026-12-31 | No third-party data is committed to this public repo. Everything is fetched at run time. FRED is not used at all: its terms ban storing, caching and archiving. Baltic Dry and Freightos are excluded (no legitimate free feed). | Claude (licence read) |
| D-009 | 2026-12-31 | Report the negative result plainly if exogenous data add no skill. The 4-week-mean baseline already reaches 4-8% WAPE, so that is the likely outcome and it is still worth publishing. | Dom |
| D-010 | 2026-12-31 | One shared conda env, `ceo_stim`. The `ai` env is never touched. | Dom |
| D-011 | 2026-12-31 | Streamlit UI. One Claude window per project, 1-2 subagents per session. | Dom |
| D-012 | 2026-12-31 | Push this branch at the end of each session. Never `main`, never force-push. | Dom |
