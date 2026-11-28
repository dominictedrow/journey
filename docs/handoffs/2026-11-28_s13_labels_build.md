# Handoff: S13 · 2026-11-28 · Phase 4 labels build + feed catch-up

**Phase:** 4 (labels + validation), step (b) build
**Session goal:** Dom: skip the Phase 12 leftovers (gates 1, 5) and build. Also clear the stale-feed alerts.
**Outcome:** ✅ done (gate 7 is waiting on 3 unattended sessions)

## What was done
- **Stale-feed alerts:** a gap, not a bug. Every daily feed last ran 11-27 07:0xZ. The Windows scheduler
  started 11-28 06:36Z, so it missed Friday's half-day stock_daily (18:30Z) and Saturday's crypto_daily
  (00:15Z). Catch-up only covers the current day, and Saturday has no session. I ran stock_daily and
  crypto_daily once by hand: all 14 collectors `ok` (`logs/catchup_win_20261128.log`).
- Migration 011: `labels` + `label_registry` (D-056). Applied, and the re-run was a no-op.
- `qt/labels/build.py`: backfill/daily CLI, decision-slot mapping, a registry that pins the config.
- `labels_daily` job (19:30 ET) in the scheduler; `JobRunner._run_build` takes a `module`.
- Full backfill: 1,748,941 rows (equity 1.68M / 720 assets, etf 56k / 21, crypto 36k / 33), about 2.5 min.
- Gate 6 sample: `scripts/validation_sample.py` → `reports/validation/20261128T0924Z-validation-bc10/`.
  Momentum (`mom_12_1`) stand-in: crypto IC +0.023 (t 1.24), equity +0.011 (0.93), etf +0.028 (1.50).
  All drop. The equity/etf decile backtest has Sharpe ~0.59 at 1× costs; crypto is negative with a 92% MDD.
- Scheduler restarted 09:25Z with `labels_daily` loaded.

## Files touched
| File | Change |
|---|---|
| `src/qt/db/migrations/011_labels.sql` | new |
| `src/qt/labels/build.py` | new |
| `scripts/validation_sample.py` | new (gate 6) |
| `tests/test_labels_build.py` | new (3 tests) |
| `configs/labels.yaml`, `src/qt/common/config.py` | `version`, `daily_et`, `daily_lookback_days` |
| `src/qt/orchestrator/jobs.py`, `scheduler.py` | `labels_daily` |
| `tests/test_scheduler.py`, `test_migrate.py`, `test_backup.py` | labels job / hypertable |
| `DECISIONS.md` (D-056), `docs/components/04_labels_validation.md` §15 | docs |

## Tests
- `python -m pytest`: 817 passed (816 + the fixed backup test); `ruff check .` clean.

## Decisions made (also in DECISIONS.md)
- D-056: labels storage, the decision_at slot rule, the registry pin, the daily job.

## Experiments (also in EXPERIMENTS.md)
- None. The gate-6 run is a harness check. EXP-001 stays the Phase 5 baseline.

## State of the system
- DB: migrations through 011; labels through decision 2026-11-21 (crypto) / 11-19 (stocks)
- Scheduler running? yes, Windows, PID 17340 since 09:25Z, 13 jobs including labels_daily
- Git: `manual-transformer` at `cd01e0d`; S10–S13 uncommitted, not pushed

## Blockers / surprises
- About 84% of labels are 0 (neither barrier hit). That is what ±1.5σ√h on daily closes gives; Dom may
  want a lower m once models train (it needs a version bump).
- Delisting returns aren't appended to delisted names' paths yet (D-056 item 6).
- Phase 12 gates 1 (sign-out) and 5 (Mac retire) were skipped at Dom's call, not passed.

## Next exact task
1. Gate 7: confirm `labels_daily` ran `ok` on 11-30, 12-01 and 12-02 (`runs` stage `labels_daily`). Phase 4 then closes.
2. Phase 5 rules-engine build from `docs/components/05_rules_engine.md`, then EXP-001.

## Questions to ask Dom next session
- Commit S10–S13 work?
- Keep m = 1.5 (84% zeros) or revisit when the first model trains?
