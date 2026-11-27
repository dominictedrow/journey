# START HERE

> Read this first every session, then read the newest handoff in `docs/handoffs/`.

---

## CURRENT CHECKPOINT: v18 / 2026-11-26 (Session 09, Windows setup)

| | |
|---|---|
| **Phase** | Phase 3 exit gate still 6/7 (unchanged). This session moved dev to Windows, the new home (D-047) |
| **Last session** | S09 ([handoff](docs/handoffs/2026-11-26_s09_windows_setup.md)) |
| **Git** | Pushed through `44373fc`; `8cba67b`, `0cb9bed` (docs) committed, not pushed; Phase 4 build uncommitted |
| **Env** | Windows, conda `ai` (Python 3.14, pin `>=3.13,<3.15`, D-048), no venv. Docker DB + backup up, migrations 010 |
| **Tests** | 804 passed on Windows (762 + 42 Phase 4), ruff clean |
| **Service** | Still `com.qt.scheduler` on the Mac. Windows scheduler not built (Phase 12) |
| **Data** | Windows DB empty. Mac DB has `features` 2016-01-01 → 2026-11-26 |

### Next exact task
1. ~~Copy API keys into the Windows `.env`~~ done S09, 762 passed. ntfy push verified.
2. ~~Mac gate runs~~ moot under D-049 (the gates restart on Windows). The Mac DB went down 11-27 00:49 ET:
   restart Docker on the Mac or uninstall its service early (Dom's call).
3. **Next session: build `docs/components/12_windows_migration.md`** (Phase 12 questioning done, D-049).
   Order: code changes + Windows `install_scheduler` (§5–6) → data backfill (§7) → `verify_setup.py` (§9)
   → retire the Mac service (§10) → `WINDOWS_SETUP.md`. The gates restart counting on Windows after switchover.
   Before it: Dom turns on Docker "start at sign-in" and sets AC sleep/hibernate to never (§8).

4. **Phase 4 DB-free parts built early (D-051)**: labels, splits, holdout, metrics, costs, backtest, harness.
   Gate items 3/4/5/8 pass. Left for after the Windows data rebuild: migration 011 `labels`, backfill,
   `labels_daily`, a sample run on real data (spec §14).

### Open questions for Dom
- [x] Phase 4 spec (default) items: all 7 accepted (D-051).
- [x] Python pin widened to `<3.15`, re-locked (D-048).
- [x] Data: rebuild on Windows. Scheduler: build it. Both in a separate session.
- [ ] Carried from S08: duplicate `D-041` note; LLM size, shares, same-session rule, starting NAV, crypto volume source, short-history threshold

---

## Prior checkpoints
### v17 / 2026-11-27 (Session 08, Phase 3 exit gate check)
- Exit gate 6/7; alert mute D-046 `c67453b`; scheduler PID 89957. [Handoff](docs/handoffs/2026-11-27_s08_exit_gate_check.md)

### v16 / 2026-11-26 (Session 07, Phase 3 build step 5c)
- Survivorship (D-043, migration 010), rebuild verified, fundamentals v2 (D-045), `build --only`. Pushed through `c3ac2fa`. [Handoff](docs/handoffs/2026-11-26_s07_survivorship_step5c.md)
### v15 / 2026-11-26 (Session 05, Phase 3 build step 5b)
- Build/matrix/jobs, migration 009, D-042; inflation v2 (D-041). `d8c37b4`/`70b05bf`/`153e9ad` on origin.
### v14 / 2026-11-26 (Session 05, Phase 3 build step 5a)
- Regime (quadrant, HMM, stress), normalization, masks, staleness (D-040). Pushed as `8bab645`/`97ba2f2`.
### v13 / 2026-11-26 (Session 04, Phase 3 build step 4b)
- Event clock + crypto structure (D-039), SoSoValue envelope fix. Pushed as `89f522d`/`6cbfad0`.
### v12 / 2026-11-26 (Session 04, Phase 3 build step 4a)
- 57 market features (`features/market.py`), ALFRED fixes, D-038. Pushed as `509f639`.
### v11 / 2026-11-26 (Session 04, Phase 3 build step 3)
- Fundamentals, ranks, composites, EDGAR top-up + predecessor CIKs, D-037. Pushed as `32ad4b8`.
### v10 / 2026-11-26 (Session 04, Phase 3 build step 2)
- 35 per-asset price features, per-feature readiness, D-036. Pushed as `498b7f2`.
### v9 / 2026-11-26 (Session 04, Phase 3 questioning + build step 1)
- Q1–Q9 answered, spec `docs/components/03_features.md`, D-033 to D-035: top-up, migration 008, registry/inputs/adjust, identity overrides. [Handoff](docs/handoffs/2026-11-26_s04_features_questioning.md)
### v8 / 2026-11-26 (Session 03e, Phase 2 build step 5)
- Phase 2 build complete (5 of 5): yfinance, corp actions, EDGAR facts, earnings, Congress, crypto structure, SoSoValue collector (D-031, D-032). `32c5117`/`e147c04` pushed, `308483b` not. [Handoff](docs/handoffs/2026-11-26_s03e_collectors_build_rest.md)
### v7 / 2026-11-26 (Session 03d, Phase 2 build step 4)
- Alpaca bars/assets, S&P 500 membership as securities, aliases, migration 007, D-030. Committed as `eca541a`, pushed. [Handoff](docs/handoffs/2026-11-26_s03d_collectors_build_prices.md)
### v6 / 2026-11-25 (Session 03c, Phase 2 build step 3)
- FRED/ALFRED all vintages (186k rows), HY archive, migration 006, D-029. Committed as `ba2804b`. [Handoff](docs/handoffs/2026-11-25_s03c_collectors_build_fred.md)
### v5 / 2026-11-25 (Session 03b, Phase 2 build step 2)
- News loop, Fed RSS, scheduler, launchd service (paper). Committed as `434e551`. [Handoff](docs/handoffs/2026-11-25_s03b_collectors_build_news_scheduler.md)
### v4 / 2026-11-25 (Session 03, Phase 2 build step 1)
- Migration 005, `collect/{pit,http,base}.py`, `db/pit.py`, PIT + no-lookahead tests. Committed as `34fbe52`. [Handoff](docs/handoffs/2026-11-25_s03_collectors_build_foundations.md)
### v3 / 2026-11-25 (Session 02, Phase 2 questioning)
- Phase 1 closed (pushes confirmed). Phase 2 questioning done, spec `docs/components/02_collectors.md`, D-021 to D-026. [Handoff](docs/handoffs/2026-11-25_s02_collectors_questioning.md)
### v2 / 2026-11-25 (Session 01, build)
- Phase 1 built: config, run_id, logging, ntfy alerts, calendar, migrations 001–004, backup job. 55 tests green. Committed in S02 as `9788e9c`.

### v1 / 2026-11-25 (Session 01, questioning)
- Phase 1 questioning done and the build spec written (D-012 to D-018). Commit `5e6985a`.

### v0 / 2026-11-25 (Session 00)
- Phase 0 (Framework) done: repo, docs, folder tree and branch.
- Next task was the Phase 1 questioning, which was completed in S01.
- [Handoff](docs/handoffs/2026-11-25_s00_framework.md)
