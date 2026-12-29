# Handoff: S41 · 2026-12-28 · Unified `v1` + `day_trader` RTH Live Paper Scheduler

**Phase:** Live Paper Operations (`portfolio_manager/v1` + `day_trader` Unified Single-Container Supervision), step (b) build & live restart
**Session goal:** Build the live RTH `day_trader` session daemon (`models/exp032/` risk-averse PPO checkpoint, sub-second IEX L1 tick & `1m` bar capture into `qt_db`, isolated `PA3A19AIG` `$1,000` paper account routing, hard `15:55 ET` / `12:55 ET` flatten) and supervise it as an isolated child subprocess inside `portfolio_manager/v1`'s APScheduler (`\quant_trader\scheduler`) so both pipelines run together on a single TimescaleDB container (`qt_db`).
**Outcome:** ✅ done

## What was done
- **Live RTH `day_trader` Session Daemon (`day_trader/src/dt/orchestrator/live_session.py` + `day_trader/scripts/run_live_paper.py`):**
  - Implemented `LiveRthSessionDaemon` using `load_settings(prefer_local_env=True)` so `day_trader/.env` (`PA3A19AIG`, `$1,000`) always overrides any ambient environment keys, paired with `verify_isolated_paper_account()` enforcing `PAPER_SIM_ONLY`, `https://paper-api.alpaca.markets`, `PK*` key prefix, `PA*` account prefix, and explicit rejection of `PA3BKC*` (`v1`) and `PA3BRJ*` (`v2`).
  - Added background reconnectable asyncio IEX L1 WebSocket streaming (`wss://stream.data.alpaca.markets/v2/iex` via `IexL1StreamParser`) flushing classified sub-second quotes and Lee-Ready trades into append-only `dt.raw_l1_ticks`, plus minute-close polling of real-time IEX `1m` bars (`feed="iex"`), `>=16m` delayed SIP `1m` bars (`feed="sip"`), and Yahoo `1m` futures/VIX bars into `dt.raw_equity_1m` and `dt.raw_futures_1m`.
  - Wired read-only PIT queries (`pm_bridge` into `public.*` with `released_at <= T`), `models/exp032/` checkpoint auto-loading on `cpu` (keeping `cuda:0` and `cuda:1` 100% free), 48-dim `ScodFeedGate` Mahalanobis OOD feature auto-attachment in `DayTraderEnsemble.step_1m_candle_close`, true `SPY`-scale `execution_market_price` (`~$585–$605`) vs `10x` ES-normalized `BookSnapshotContract`, append-only audit logging to `dt.paper_orders` / `dt.paper_fills`, hard `15:55 ET` (`12:55 ET` early-close) + shutdown `enforce_broker_flatten` on `PA3A19AIG`, and immediate clean exit outside RTH (`0 MB` overnight footprint).
- **Isolated Subprocess Supervision in `portfolio_manager/v1` (`jobs.py`, `scheduler.py`, `controls.py`, `collect.yaml`):**
  - Added `"day_trader"` to `MANAGED_COMPONENTS` (`public.pipeline_controls`) so `day_trader` can be toggled on/off anytime via `is_component_enabled(conn, "day_trader")` without touching `v1`.
  - Added `DayTraderRthCfg` (`collect.yaml` / `config.py`) and `JobRunner.day_trader_rth()` / `stop_day_trader()`, spawning `pythonw.exe scripts/run_live_paper.py --live-rth --device cpu --checkpoint-dir models/exp032` with `cwd = MONOREPO_ROOT / "day_trader"`, `build_isolated_day_trader_env()` (stripping all `ALPACA_*`, `APCA_*`, `QT_PROFILE`, `QT_HOME`), daily log capture (`day_trader/logs/live_rth_YYYYMMDD.log`), crash reaping/respawning during RTH, and top-level exception isolation (`"error_isolated"`).
  - Gracefully stopped and restarted `\quant_trader\scheduler` (`Running`, PID `41260`, fresh `heartbeat.json`) against healthy `qt_db` (`:54320`) and `qt_db_backup` (`:54321`).

## Files touched
| File | Change |
|---|---|
| `day_trader/configs/data.yaml` | Added `live_session` config block (`09:25` warmup, `models/exp032`, `cpu` device, `PA3BKC`/`PA3BRJ` forbidden prefixes) |
| `day_trader/src/dt/common/config.py` | Added `LiveSessionCfg` on `DataFileCfg` and `prefer_local_env: bool = False` in `load_settings` |
| `day_trader/src/dt/collect/alpaca_sip_iex.py` | Allowed real-time closed `1m` bars (`bar_close <= now_utc`) for `feed="iex"` while preserving `now_utc - 16m` guard for `feed="sip"` |
| `day_trader/src/dt/execution/executor.py` | Recorded `client_order_id` and `broker_action` on `ExecutionAuditRecord` |
| `day_trader/src/dt/orchestrator/cycle.py` | Added cross-asset kwargs, `execution_market_price`/`execution_spread_ticks`, and 48-dim `ScodFeedGate` feature auto-wiring |
| `day_trader/src/dt/orchestrator/live_session.py` | Created `LiveRthSessionDaemon`, append-only DB writers, RTH window guard, and `verify_isolated_paper_account` |
| `day_trader/scripts/run_live_paper.py` | Added `--verify-account`, `--live-rth`, `--checkpoint-dir`, `--device`, `--max-cycles`, `--no-ws`, and `SPY`-scale dry-run |
| `day_trader/tests/test_live_session.py` | Created 6 offline unit/integration tests covering env override, account guard, IEX vs SIP clamp, append-only SQL, `EXP-032` checkpoint, and `15:55 ET` flatten |
| `portfolio_manager/v1/configs/collect.yaml` | Added `day_trader_rth` supervisor settings |
| `portfolio_manager/v1/src/qt/common/config.py` | Added `DayTraderRthCfg` on `CollectCfg` |
| `portfolio_manager/v1/src/qt/orchestrator/controls.py` | Added `"day_trader"` to `MANAGED_COMPONENTS` |
| `portfolio_manager/v1/src/qt/orchestrator/jobs.py` | Added `build_isolated_day_trader_env`, `is_day_trader_rth_window`, `JobRunner.day_trader_rth`, and `JobRunner.stop_day_trader` |
| `portfolio_manager/v1/src/qt/orchestrator/scheduler.py` | Scheduled `day_trader_rth`, added to `_LOW_PRIORITY_JOBS`, and wired `runner.stop_day_trader()` in `finally:` |
| `portfolio_manager/v1/tests/test_scheduler.py` | Updated expected scheduler jobs set and added `test_day_trader_rth_disabled_skips_job` |
| `portfolio_manager/v1/tests/test_day_trader_supervisor.py` | Created unit tests for env stripping, RTH/early-close/holiday windows, spawn/respawn/toggle/post-RTH shutdown, and exception isolation |
| `DECISIONS.md`, `START_HERE.md` | Appended `D-106` and updated checkpoint to `v47` |

## Tests
- Command: `python -m ruff check day_trader portfolio_manager\v1` -> **All checks passed! (0 errors)**
- Command: `python -m pytest day_trader\tests -q` -> **69 passed**
- Command: `python -m pytest tests\test_scheduler.py tests\test_day_trader_supervisor.py tests\test_dashboard_controls.py tests\test_dashboard_api.py tests\test_config.py tests\test_config_execution.py tests\test_crossplatform.py tests\test_runs.py tests\test_alerts.py tests\test_calendar.py tests\test_verify_setup.py -q` (in `portfolio_manager\v1`) -> **99 passed**
- Live account & dry-run smoke:
  - `python day_trader\scripts\run_live_paper.py --verify-account` -> `{"account_number": "PA3A19AIG", "buying_power": 1000.0, "equity": 1000.0, "execution_mode": "PAPER_SIM_ONLY", "status": "ACTIVE"}`
  - `python day_trader\scripts\run_live_paper.py --dry-run --device cpu` -> `[day_trader] mode=PAPER_SIM_ONLY device=cpu ckpt=True pm_bridge=True px=$605.48 raw=HOLD exec=HOLD qty=0 equity=$1000.00`
  - `pythonw.exe scripts/run_live_paper.py --live-rth --device cpu --checkpoint-dir models/exp032` -> `rc=0`, `{"account_number": null, "cycles_run": 0, "status": "outside_rth_window"}`

## Decisions made (also in DECISIONS.md)
- **D-106:** Unified Single-Container / Single-Scheduler Live RTH Supervision (`portfolio_manager/v1` + `day_trader` `EXP-032` Daemon).

## Experiments (also in EXPERIMENTS.md)
- None (production paper-daemon & scheduler integration using `EXP-032` `models/exp032/` checkpoint).

## State of the system
- DB: `qt_db` (`:54320`, `public` mig `018`, `dt` mig `001`) and `qt_db_backup` (`:54321`) **Up (healthy)**.
- Scheduler running? **Yes** (`\quant_trader\scheduler` `Running`, PID `41260`, supervising both `v1` on `PA3BKC...` and `day_trader` RTH on `PA3A19AIG`).
- Git: branch `vibe/quant_trader`, `EXP-032` pushed at `1b29420`; S41 changes clean & ready to commit on Dom's OK.

## Blockers / surprises
- `\quant_trader\scheduler` runs via `pythonw.exe`; verified directly that `subprocess.Popen([pythonw.exe, ...], stdout=log_fh, stderr=subprocess.STDOUT)` writes clean JSON/logs to `log_fh` with `rc=0` and zero console popups.

## Next exact task
1. Commit and push S41 (`D-106`) on Dom's approval.
2. When Dom replies `"OK to train"`, sign `portfolio_manager/v2/reports/data_gate.json` (`13/13 PASS`) and launch Wave 3 dual-GPU training across `cuda:0` + `cuda:1`.

## Questions to ask Dom next session
- Ready to commit and push the S41 unified scheduler & live RTH `day_trader` daemon changes?
- Ready to sign `v2`'s `data_gate.json` (`"OK to train"`) and kick off `portfolio_manager/v2` Wave 3 dual-GPU training?
