# Windows Setup

Steps that actually ran on the Windows home in S09–S12 (D-047, D-049, D-054). Run them in order.

## 1. Environment
- Use the conda env `ai` (Python 3.14), not a venv. Python is `C:\Users\blazi\miniconda3\envs\ai\python.exe`.
- `pip install --no-deps -e .` (pin `>=3.13,<3.15`, D-048).
- PyTorch 2.11+cu128 already has `sm_120` (RTX 5070). Check `torch.cuda.get_arch_list()`. No cu130 is needed.
- `git config core.longpaths true`.
- `.env`: copy the keys from `.env.example`. The Alpaca key must start with `PK`. Leave `DATABASE_URL`s blank
  or use `127.0.0.1`: `localhost` costs 5 s per connect on Windows (D-047).

## 2. Power and Docker (§8)
- `powercfg /change standby-timeout-ac 0` and `powercfg /change hibernate-timeout-ac 0`.
- `docker compose up -d` (TimescaleDB + backup, named volume, `restart: unless-stopped`).
  Docker "start at sign-in" isn't needed while the PC stays on (D-053).
- `python -m qt.db.migrate`.

## 3. Data rebuild (§7, D-054)
Run long steps as one-off Task Scheduler tasks, not as Claude Code background shells. Its memory-pressure
reaper killed builds twice on the 16 GB box.
1. `python -m qt.collect.backfill --all --report`
2. Loop `python -m qt.collect.backfill --source earnings` until its cursor reaches tomorrow (7 runs).
   Congress finishes over the daily runs.
3. `python scripts/map_delisted_ciks.py` (survivorship, ≥ 80% CIK coverage).
4. `python -m qt.features.build --refit-hmm` **before** the full build, or `hmm_p_*` stay NaN.
5. `python -m qt.features.build --since 2016-01-01`
6. Check: `features` 2016-01-01 → latest, and `earn_surprise_last` mostly non-NaN (S12: 88%).
   Each build logs ERROR `features_duplicate_market_rows` if a duplicate market key exists.

## 4. Scheduler service (§5)
- `python scripts/install_scheduler.py` registers `\quant_trader\scheduler` (logon + 2 min, repeating
  every minute with `IgnoreNew` as the watchdog, `pythonw.exe -m qt.orchestrator.scheduler --profile paper`)
  and starts it.
- `python scripts/install_scheduler.py --status` should show Running. `--uninstall` removes it.
- Kill test: end the `pythonw.exe` process. It should be back within about a minute.

## 5. Verify
- `python scripts/verify_setup.py` exits 0 with no FAIL. A blank FINNHUB key is a WARN. Feed freshness
  WARNs clear after the first scheduled runs.

## Gotchas
- TimescaleDB forbids ALTER on chunks, so a delete from append-only `features` needs
  `SET LOCAL session_replication_role = replica` (D-054 (6)). Dom approves every delete.
- `torch.compile` needs `triton-windows` (unofficial). It's optional.
