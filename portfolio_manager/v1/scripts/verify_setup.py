"""Read-only setup check (component doc 12 section 9). One PASS/WARN/FAIL line per check.

Exits non-zero on any FAIL. Never prints secret values.

    python scripts/verify_setup.py
"""

from __future__ import annotations

import subprocess
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
Result = tuple[str, str]  # (PASS|WARN|FAIL, message)

# Keys the collectors need. FINNHUB is optional (blank is a WARN).
REQUIRED_KEYS = (
    "postgres_password", "alpaca_api_key_id", "alpaca_api_secret_key", "fred_api_key",
    "congress_api_key", "coingecko_demo_api_key", "sosovalue_api_key", "sec_edgar_user_agent",
    "ntfy_topic",
)  # fmt: skip


def check_python() -> Result:
    import qt

    here = Path(qt.__file__).resolve().is_relative_to(REPO)
    ok = sys.version_info >= (3, 13) and here
    return (
        "PASS" if ok else "FAIL",
        f"python {sys.version.split()[0]}, qt from {'this repo' if here else qt.__file__}",
    )


def check_keys(settings) -> Result:
    s = settings.secrets
    missing = [k.upper() for k in REQUIRED_KEYS if not s.has(k)]
    if missing:
        return "FAIL", f"missing in .env: {', '.join(missing)}"
    if not s.alpaca_api_key_id.get_secret_value().startswith("PK"):  # config also refuses this
        return "FAIL", "ALPACA_API_KEY_ID is not a paper key (PK...)"
    if not s.has("finnhub_api_key"):
        return "WARN", "required keys set; FINNHUB_API_KEY blank (optional)"
    return "PASS", "all keys set; Alpaca key is a paper key"


def check_db_urls(settings) -> Result:
    bad = [
        name
        for name in ("database_url", "backup_database_url")
        if settings.secrets.has(name)
        and "localhost" in getattr(settings.secrets, name).get_secret_value()
    ]
    if bad:
        return (
            "WARN",
            f"{', '.join(n.upper() for n in bad)} use localhost (5 s wait, D-047); use 127.0.0.1",
        )
    return "PASS", "DB URLs blank or not localhost"


def check_db(settings, connect: Callable | None = None) -> Result:
    from qt.db.conn import connect as dbconnect
    from qt.db.migrate import discover

    connect = connect or dbconnect
    head = max(m.version for m in discover())
    out = []
    limit = settings.config.db.connect_timeout_s
    for target in ("primary", "backup"):
        t0 = time.monotonic()
        try:
            with connect(settings, target) as c:
                v = c.execute("SELECT max(version) FROM schema_migrations").fetchone()[0]
        except Exception as e:  # noqa: BLE001
            return "FAIL", f"{target} unreachable: {type(e).__name__}"
        ms = (time.monotonic() - t0) * 1000
        if v != head:
            return "FAIL", f"{target} at migration {v}, head is {head}"
        if ms > 1000:
            return "FAIL", f"{target} took {ms:.0f} ms to connect (limit 1000; timeout {limit}s)"
        out.append(f"{target} {ms:.0f} ms")
    return "PASS", f"{', '.join(out)}; migrations at {head}"


def check_cuda() -> Result:
    try:
        import torch
    except ImportError:
        return "WARN", "torch not installed (training only)"
    if not torch.cuda.is_available():
        return "WARN", "CUDA not available (training only)"
    arch = torch.cuda.get_arch_list()
    ok = "sm_120" in arch
    return (
        "PASS" if ok else "WARN"
    ), f"{torch.cuda.get_device_name(0)}, sm_120 {'in' if ok else 'NOT in'} arch list"


def check_task(settings, run: Callable = subprocess.run) -> Result:
    name = settings.config.app.service.windows.task_name
    r = run(
        ["schtasks", "/Query", "/TN", name, "/FO", "LIST"],
        capture_output=True,
        text=True,
        check=False,
    )
    if r.returncode != 0:
        return "WARN", f"{name} not installed (run scripts/install_scheduler.py)"
    status = next(
        (
            ln.split(":", 1)[1].strip()
            for ln in r.stdout.splitlines()
            if ln.strip().startswith("Status:")
        ),
        "?",
    )
    return ("PASS" if status == "Running" else "FAIL"), f"{name} {status}"


def check_power(run: Callable = subprocess.run) -> Result:
    bad = []
    for setting in ("STANDBYIDLE", "HIBERNATEIDLE"):
        r = run(
            ["powercfg", "/q", "SCHEME_CURRENT", "SUB_SLEEP", setting],
            capture_output=True,
            text=True,
            check=False,
        )
        ac = [ln for ln in r.stdout.splitlines() if "Current AC Power Setting Index" in ln]
        if not ac or int(ac[0].rsplit(":", 1)[1].strip(), 16) != 0:
            bad.append(setting)
    return (
        ("WARN", f"AC timeout not 0: {', '.join(bad)}")
        if bad
        else ("PASS", "AC sleep/hibernate off")
    )


def check_freshness(settings, cal, connect: Callable | None = None) -> Result:
    from qt.collect.base import freshness
    from qt.db.conn import connect as dbconnect
    from qt.orchestrator.jobs import known_collectors

    connect = connect or dbconnect
    try:
        with connect(settings) as c:
            rep = freshness(
                c, settings.config.collect.freshness, known_collectors(), datetime.now(UTC), cal
            )
    except Exception as e:  # noqa: BLE001
        return "WARN", f"freshness not checked: {type(e).__name__}"
    stale = sorted(f.collector for f in rep if f.stale or f.last_status is None)
    return (
        ("WARN", f"stale or never run: {', '.join(stale)}")
        if stale
        else ("PASS", f"{len(rep)} feeds fresh")
    )


def check_dry_run(settings, cal) -> Result:
    from apscheduler.schedulers.background import BackgroundScheduler

    from qt.orchestrator.jobs import JobRunner
    from qt.orchestrator.scheduler import build_scheduler

    now = datetime.now(UTC)
    runner = JobRunner(settings, connect=lambda: None, http=None, cal=cal)
    jobs = build_scheduler(settings, runner, cal, BackgroundScheduler(), now).get_jobs()
    # stock_daily is a one-off DateTrigger that's absent on non-sessions; replan re-adds it
    dead = [j.id for j in jobs if j.trigger.get_next_fire_time(None, now) is None]
    if not jobs or dead:
        return "FAIL", f"jobs without a next fire time: {dead or 'no jobs'}"
    return "PASS", f"{len(jobs)} jobs scheduled"


def main() -> int:
    from qt.common import config
    from qt.common.calendar import TradingCalendar

    settings = config.load(profile="paper")
    cal = TradingCalendar(settings.config.calendar)
    checks: list[tuple[str, Callable[[], Result]]] = [
        ("python", check_python),
        ("env keys", lambda: check_keys(settings)),
        ("db urls", lambda: check_db_urls(settings)),
        ("database", lambda: check_db(settings)),
        ("cuda", check_cuda),
        ("power", check_power),
        ("task", lambda: check_task(settings)),
        ("freshness", lambda: check_freshness(settings, cal)),
        ("dry run", lambda: check_dry_run(settings, cal)),
    ]
    fails = 0
    for name, fn in checks:
        try:
            status, msg = fn()
        except Exception as e:  # noqa: BLE001
            status, msg = "FAIL", f"check crashed: {type(e).__name__}: {e}"
        fails += status == "FAIL"
        print(f"{status:<4}  {name:<10} {msg}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
