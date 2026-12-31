# START HERE

> Read this first every session, then the newest file in `docs/handoffs/`, then this
> session's section in `docs/PLAN.md`. Merge `docs/ideas/inbox/` into `docs/IDEAS.md` before
> anything else.

**Project:** Can economic and environmental data **alone** forecast maritime chokepoint
throughput 2-4 weeks ahead, scored against AIS-derived truth? No shipping telemetry as a
predictor. The honest answer may be no, and that is a publishable result.

---

## CURRENT CHECKPOINT: v0.2 / 2026-12-31 (S00b, expanded plan)

| | |
|---|---|
| **Done** | Four parallel research passes; plan expanded to ten sessions; fleet model adopted; pre-registration committed; idea scout built but not activated |
| **App state** | Still no application code. S01 writes the first line of it |
| **Tests** | Package import test only. `ruff` clean |
| **Last handoff** | [S00b](docs/handoffs/2026-12-31_s00b_expanded_plan.md) |
| **Windows box** | Not needed before S10, which is gated and may never run |

### The bar to beat
A trailing 4-week mean of PortWatch gets **4-8% WAPE** at 2-4 weeks on the major chokepoints.
Malacca 3.9%, Bab el-Mandeb 4.2%, Suez 4.5%, Panama 4.9%. That is the number to beat, and it
uses telemetry this project is not allowed to use as input. Beating it by less than
**10% relative** is not an improvement anyone would act on — see `PREREGISTRATION.md`.

### Next exact task
Start **S01**. Write `src/chokepoint/portwatch.py` and `src/chokepoint/fetch.py`: page the
`Daily_Chokepoints_Data` FeatureServer (loop on `exceededTransferLimit`, never assume a page
size), fetch through `pooch` with the hash taken over the **canonicalised** frame, write a dated
snapshot to `data/snapshots/` plus a committed `data/MANIFEST.json`, and return a tidy daily
frame. Then reproduce the RESEARCH §6 baseline table as a test against a pinned snapshot.
No subagents in S01 — it is the shared interface.

### Open questions for Dom
- Project name is still provisional.
- The idea scout is **built but not running**. Activating it is one `launchctl bootstrap`
  command, in the comment at the top of `scripts/com.chokepoint.scout.plist`.
- `connect-chrome` was blocked by auto mode during research, so MARAD advisories, UKMTO
  incidents and the SCA statistics endpoint are unverified (RESEARCH §12).
- Heavy PortWatch pulls may need an email to `copyright@imf.org`, and the showcase pass
  suggests `IMF-PortWatch@IMF.ORG` as well; see `docs/RESEARCH.md` §1 and §9.1.

---

## Session map
- [ ] S01 PortWatch loader, snapshots, manifest, reproduce the naive baselines
- [ ] S02 Baseline suite, rolling-origin harness, results schema
- [ ] S03 Covariate fetchers (5-6 builders)
- [ ] S04 Announcement parsers: ACP advisories and SCA circulars
- [ ] S05 Panama models, oracle and placebos
- [ ] S06 Audit round 1 (three reviewers)
- [ ] S07 Generalise, and the Panama-vs-Suez comparison
- [ ] S08 Showcase hardening
- [ ] S09 Streamlit app and write-up
- [ ] S10 GPU arm — gated, optional, needs a new decision row

## Prior checkpoints
- **v0 / 2026-12-31 (S00, research and planning).** Scope chosen, data sources verified live,
  naive baselines measured, repo scaffolded. Handoff:
  [S00](docs/handoffs/2026-12-31_s00_planning.md).
