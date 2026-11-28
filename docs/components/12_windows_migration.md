# Component 12: Windows migration (build spec)

> Built from `docs/interrogation/12_windows_migration.md` (Q1–Q6 answered S09).
> Where this disagrees with the Phase 12 section of `docs/plan/MASTER_PLAN.md`, this doc and
> DECISIONS win (see §3).

## 1. Purpose
Windows becomes the only home for quant_trader: development, the unattended scheduler, the database
and (later) GPU training. The Mac's service is retired as soon as the Windows scheduler works.

## 2. Scope
In scope (the "scheduler + data" session):
- Windows branch of `scripts/install_scheduler.py` (Task Scheduler).
- `--profile` flag on `qt.orchestrator.scheduler`.
- Console-less logging safety (`pythonw.exe`).
- Fresh data backfill on Windows (no Mac restore).
- `scripts/verify_setup.py`.
- `docs/setup/WINDOWS_SETUP.md` (the from-scratch recipe, written last, from what actually worked).
- Retiring the Mac service.

Out of scope: auto-login, wake timers (Q6), WSL2 (Q3), an external dead-man's switch (would need a new
service: Dom's approval plus a DECISIONS entry).

## 3. Decisions and master-plan overrides
| Topic | Master plan said | Now | Source |
|---|---|---|---|
| Location | `quant_trader` clone | `C:\Users\blazi\AI_projects\Vibe_models\quant_pipeline` | Q1 |
| Python env | uv venv `%USERPROFILE%\.venvs\quant_trader`, Py 3.13 | conda `ai`, Py 3.14, no venv | D-047, D-048 |
| torch | install from `cu130` index | existing `torch 2.11.0+cu128` in `ai`; `sm_120` is in the arch list (checked S09) | S09 |
| Database | Docker Desktop, WSL2 | same (already running, migrations at 010) | Q2 |
| Data/models | restore Mac dump, copy `data/` `models/` | nothing moves: fresh backfill; `models/` is empty anyway | Q4 |
| Mac afterwards | open | switch over immediately; Mac service uninstalled | Q5 |
| Uptime | Task Scheduler at boot, wake timers | always on, no sleep; start **at logon**; no auto-login | Q6 |
| Training | native | native Windows | Q3 |

Consequence of Q5: the open unattended-run gates (Phase 3 criterion 7, 0/3; Phase 2's 5 days) restart
counting on Windows from the first unattended day after switchover.

## 4. Hardware (Q1, detected S09)
Windows 11 Home 10.0.26300 desktop · i5-14400F (10c/16t) · 16 GB RAM · RTX 5070 12 GB (driver 610.88)
· C: 930 GB NTFS (297 GB free) · D: 1.86 TB NTFS (empty). The repo, `logs/` and the conda env are on C:.
NTFS means no exFAT/AppleDouble workarounds are needed here (they stay harmless for the Mac).

## 5. Scheduler service (`scripts/install_scheduler.py`, Windows branch)
Same CLI as macOS: `install` (default, replaces an existing task), `--dry-run` (print the task XML),
`--uninstall`, `--status`.

- **Mechanism:** register a task from XML with `schtasks /Create /XML <file> /TN <name> /F`. The XML is
  built in Python (`xml.etree`), never by string-splicing user values. `--status` uses
  `schtasks /Query /TN <name> /V /FO LIST` and prints Status, Last Run Time, Last Result.
- **Task name:** `\quant_trader\scheduler` (a folder keeps it apart from other tasks).
- **Trigger:** `LogonTrigger` for the current user, `Delay PT2M`, so Docker Desktop (also started at
  sign-in) has time to bring the DB up. The pools already pre-ping and reconnect.
- **Action:** `<conda ai>\pythonw.exe -m qt.orchestrator.scheduler --profile paper`, working directory
  the repo root. The Python path comes from `sys.executable` of the interpreter running the installer
  (swapped `python.exe` → `pythonw.exe` in the same folder). That replaces `venv_python()` on Windows,
  and it fails clearly if `pythonw.exe` is missing.
- **Settings:** `MultipleInstancesPolicy IgnoreNew` (never two schedulers); `RestartOnFailure` every
  1 min, count 999 (the KeepAlive equivalent); `ExecutionTimeLimit PT0S` (no limit);
  `DisallowStartIfOnBatteries false`, `StopIfGoingOnBatteries false`; `StartWhenAvailable true`;
  `LogonType InteractiveToken` (runs only while Dom is signed in, which is Q6, and needs no stored
  password); run level `LeastPrivilege`.
- **Environment:** Task Scheduler can't set per-task env vars, so nothing depends on them. The profile
  comes from `--profile` (§6), and paths come from `paths.py` (repo-relative). `PYTHONUNBUFFERED` is
  moot because there's no console.
- **No `caffeinate`:** the PC is kept awake by its power plan (§8), not by the process.

## 6. Code changes
1. `qt/orchestrator/scheduler.py` `main(argv)`: parse `--profile {dev,paper,backtest}` and pass it
   to `config.load(profile=...)`. Default unchanged (env/`QT_PROFILE`). This keeps the paper profile
   independent of whatever `.env`'s `QT_PROFILE` says.
2. `qt/common/logging.py`: only add the console `StreamHandler` when `sys.stderr` is not None
   (under `pythonw.exe` it's None). The file log and alerts are unchanged.
3. `scripts/install_scheduler.py`: the Windows branch from §5. Remove `NotImplementedError` for `nt`.
   macOS code stays as is (used once more to uninstall the Mac service).

## 7. Data rebuild (Q4)
Run on Windows, against the empty DB, in the order the collectors and features already define:
collector backfills (Phase 2 runbook: Alpaca bars and assets, S&P membership, FRED/ALFRED, HY archive,
yfinance, corporate actions, EDGAR facts, earnings, Congress, crypto, SoSoValue, news/Fed RSS), then
`scripts/map_delisted_ciks.py` (survivorship), then the HMM fits (`build --refit-hmm`), then the
full-history feature build (`features` from 2016-01-01). The HMMs must come first, or `hmm_p_*` are
NaN (D-054). Loop the budgeted earnings backfill (`--source earnings`) until its cursor reaches tomorrow. Each step's report goes to `reports/` as on the Mac. Long steps run in
the background and are checked, not polled.
Check: the row counts and date ranges match the Mac's S08 state where they're comparable (`features`
2016-01-01 → latest, 350 registry rows, survivorship ≥ 80%). The earnings features are non-NaN on
Windows (the D-047 regression).

## 8. Power and OS setup (Q6; documented in WINDOWS_SETUP.md, checked by verify_setup)
- AC sleep and hibernate off: `powercfg /change standby-timeout-ac 0` and
  `powercfg /change hibernate-timeout-ac 0`. The monitor timeout is left alone.
- Docker Desktop: "Start Docker Desktop when you sign in" on. Containers are already `restart: unless-stopped`.
- `git config core.longpaths true` (currently unset).
- Optional: a Windows Defender exclusion for the repo `data/` folder and the Docker volume path.
  Dom's call, not automated.
- After a reboot or power cut, nothing runs until Dom signs in. The next daily summary's heartbeat
  gaps (`jobs.heartbeat_gaps`) make the outage visible after the fact.

## 9. `scripts/verify_setup.py`
Read-only. Prints one PASS/WARN/FAIL line per check and exits non-zero on any FAIL. It never prints
secret values.
| Check | FAIL / WARN rule |
|---|---|
| Python ≥ 3.13 and `qt` imports from this repo | FAIL |
| `.env` keys the code reads are set; Alpaca key starts `PK` | FAIL (FINNHUB may be blank: WARN) |
| `DATABASE_URL`s are blank or use 127.0.0.1 | WARN (the 5 s `localhost` trap, D-047) |
| primary and backup reachable in < 1 s; migrations at head | FAIL |
| CUDA available, `sm_120` in the arch list | WARN (training only) |
| scheduled task exists and is Running | FAIL after install, WARN before |
| AC standby/hibernate timeout = 0 (`powercfg /q`) | WARN |
| feed freshness: latest `runs` per stage within its expected gap | WARN |
| dry run: `build_scheduler` with a fake runner, so every job is registered with a next fire time | FAIL |

## 10. Mac retirement (Q5)
Do this only once the Windows task is Running and has done at least one `ok` news run:
1. On the Mac: `uv run python scripts/install_scheduler.py --uninstall`, then `--status` shows not loaded.
2. Optional: `docker compose stop` on the Mac. Volumes are kept until Dom says otherwise; nothing on
   the Mac is deleted.
3. Record the switchover date in START_HERE. The gate counters restart from the next unattended day.

## 11. Tests
- `install_scheduler`: the XML for the Windows branch parses, and has the logon trigger with a 2-min
  delay, `IgnoreNew`, restart-on-failure, no time limit, `pythonw.exe` with `--profile paper` and the
  repo as working dir. `schtasks` is mocked, so no task is registered in tests.
- `scheduler.main --profile paper` loads the paper profile even when `QT_PROFILE=dev`.
- `logging.setup` with `sys.stderr = None` adds no console handler and doesn't raise.
- `verify_setup`: each check against fakes (missing key, non-PK key, `localhost` URL, DB down).
- Full suite stays green (762 + new) on Windows; ruff clean.

## 12. Acceptance criteria (exit gate)
1. `install_scheduler.py` installs, `--status` shows Running, and a sign-out/sign-in restarts it on its
   own (checked once by Dom).
2. Killing the `pythonw.exe` process brings it back within ~1 min (restart on failure).
3. Data rebuilt; the §7 checks pass, including non-NaN earnings features.
4. `verify_setup.py` passes with no FAIL.
5. Mac service uninstalled (§10).
6. `docs/setup/WINDOWS_SETUP.md` written from the steps that actually ran.
7. Tests and ruff green.
The open Phase 2 and Phase 3 unattended gates then run on Windows. They're tracked in their own phases,
not here.

## 13. Config
Every number lives in config (hard rule). New keys in `configs/app.yaml`, read by the installer:
```yaml
service:
  windows:
    task_name: "\\quant_trader\\scheduler"
    logon_delay_min: 2        # Docker Desktop needs time to bring the DB up after sign-in
    restart_interval_min: 1
    restart_count: 999
```
§5 uses these instead of literals. The schedule times stay in `configs/collect.yaml` / `features.yaml`.
