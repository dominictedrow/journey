"""The collector service: one long-running APScheduler 3.x process (component doc section 7).

    QT_PROFILE=paper uv run python -m qt.orchestrator.scheduler

- timezone America/New_York; in-memory job store (collectors resume from ``collector_state``)
- ``coalesce=True``, ``max_instances=1``, ``misfire_grace_time`` from config
- a missed, erroring or overlapping job logs ERROR, which pushes a critical alert (D-016)
- ``stock_daily`` can't be a cron (close + 30 differs on early-close days), so it re-plans each
  morning for that day's session; on startup after today's decision time it catches up at once
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from datetime import UTC, date, datetime, timedelta
from typing import Any

from apscheduler.events import EVENT_JOB_ERROR, EVENT_JOB_MAX_INSTANCES, EVENT_JOB_MISSED
from apscheduler.schedulers.base import BaseScheduler
from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.date import DateTrigger
from apscheduler.triggers.interval import IntervalTrigger

from qt.collect.pit import parse_hhmm
from qt.common.calendar import ET, TradingCalendar
from qt.common.config import Settings
from qt.common.paths import repo_path
from qt.orchestrator.controls import ack_command, poll_pending_command
from qt.orchestrator.jobs import JobRunner, heartbeat

log = logging.getLogger("qt.scheduler")


def stock_daily_time(cal: TradingCalendar, d: date) -> datetime | None:
    """UTC run time of ``stock_daily`` on ET date ``d`` (decision time), or None if no session."""
    return cal.decision_time(d) if cal.is_session(d) else None


def plan_stock_daily(
    sched: BaseScheduler,
    runner: JobRunner,
    cal: TradingCalendar,
    now: datetime | None = None,
    catch_up: bool = False,
) -> datetime | None:
    """Schedule today's ``stock_daily``. Returns its UTC run time, or None (no session/passed)."""
    now = now or datetime.now(UTC)
    d = now.astimezone(ET).date()
    t = stock_daily_time(cal, d)
    if t is None:
        log.info("stock_daily_no_session", extra={"date": d.isoformat()})
        return None
    if t <= now:
        if not catch_up:
            return None
        t = now  # started late today: run now (collectors are idempotent)
    sched.add_job(
        runner.run_job, DateTrigger(t), args=["stock_daily"], id="stock_daily",
        name="stock_daily", replace_existing=True,
    )  # fmt: skip
    log.info("stock_daily_planned", extra={"at": t.isoformat()})
    return t


def sweep_time(cal: TradingCalendar, d: date, hhmm: str) -> datetime | None:
    """UTC time of ``exec_sweep`` on ET date ``d``: the configured slot, or close - (60 - slot
    minutes) on an early close (15:30 vs a 16:00 close -> 12:30 vs a 13:00 close)."""
    if not cal.is_session(d):
        return None
    t = parse_hhmm(hhmm)
    slot = datetime(d.year, d.month, d.day, t.hour, t.minute, tzinfo=ET).astimezone(UTC)
    normal = datetime(d.year, d.month, d.day, 16, 0, tzinfo=ET).astimezone(UTC)
    return min(slot, cal.session_close(d) - (normal - slot))


def plan_exec_sweep(
    sched: BaseScheduler, runner: JobRunner, cal: TradingCalendar, now: datetime | None = None,
) -> datetime | None:  # fmt: skip
    """Schedule today's ``exec_sweep`` and its watchdog (like stock_daily, it moves on early
    closes). A sweep slot already passed today is not caught up: the watchdog reports it."""
    ec = runner.settings.config.execution
    now = now or datetime.now(UTC)
    t = sweep_time(cal, now.astimezone(ET).date(), ec.schedule_et.sweep)
    if t is None:
        return None
    w = t + timedelta(minutes=ec.late_after_min)
    if t > now:
        sched.add_job(runner.exec, DateTrigger(t), args=["exec_sweep"], id="exec_sweep",
                      name="exec_sweep", replace_existing=True)  # fmt: skip
    if w > now:
        sched.add_job(runner.watchdog, DateTrigger(w), args=["exec_sweep"],
                      id="exec_sweep_watch", name="exec_sweep_watch",
                      replace_existing=True)  # fmt: skip
    return t if t > now else None


def _cron_et(hhmm: str, **kw: Any) -> CronTrigger:
    t = parse_hhmm(hhmm)
    return CronTrigger(hour=t.hour, minute=t.minute, timezone=ET, **kw)


def build_scheduler(
    settings: Settings,
    runner: JobRunner,
    cal: TradingCalendar,
    scheduler: BaseScheduler | None = None,
    now: datetime | None = None,
) -> BaseScheduler:
    sc = settings.config.collect.schedule
    now = now or datetime.now(UTC)
    sched = scheduler or BlockingScheduler()
    sched.configure(
        timezone=ET,
        job_defaults={
            "coalesce": True,
            "max_instances": 1,
            "misfire_grace_time": sc.misfire_grace_s,
        },
    )
    run_dir = repo_path(sc.run_dir)
    crypto = parse_hhmm(sc.crypto_utc)

    def add(func, trigger, job_id, args=(), first=None, **extra):
        kw: dict[str, Any] = {"next_run_time": first} if first is not None else {}
        kw.update(extra)
        sched.add_job(func, trigger, args=list(args), id=job_id, name=job_id,
                      replace_existing=True, **kw)  # fmt: skip

    add(runner.run_job, IntervalTrigger(minutes=sc.news_every_min), "news_loop",
        ["news_loop"], first=now)  # fmt: skip
    add(runner.run_job, IntervalTrigger(minutes=sc.news_every_min), "fed_rss",
        ["fed_rss"], first=now)  # fmt: skip
    l2 = settings.config.collect.crypto_l2
    if l2.enabled:
        add(runner.run_job, IntervalTrigger(minutes=l2.every_min), "crypto_l2",
            ["crypto_l2"], first=now)  # fmt: skip
    dt_rth = settings.config.collect.day_trader_rth
    if dt_rth.enabled:
        add(runner.day_trader_rth, IntervalTrigger(minutes=dt_rth.check_every_min),
            "day_trader_rth", first=now)  # fmt: skip
    add(
        heartbeat,
        IntervalTrigger(minutes=sc.heartbeat_min),
        "heartbeat",
        [run_dir],
        first=now,
        kwargs={"retention_days": settings.config.app.logging.retention_days},
    )
    add(runner.check_freshness, IntervalTrigger(minutes=sc.freshness_check_min), "freshness",
        first=now + timedelta(minutes=sc.freshness_check_min))  # fmt: skip
    daily_grace = max(7200, sc.replan_misfire_grace_s)
    add(runner.run_job, CronTrigger(hour=crypto.hour, minute=crypto.minute, timezone=UTC),
        "crypto_daily", ["crypto_daily"], misfire_grace_time=daily_grace)  # fmt: skip
    add(runner.run_job, _cron_et(sc.congress_et), "congress_daily", ["congress_daily"],
        misfire_grace_time=daily_grace)  # fmt: skip
    add(runner.run_session_job, _cron_et(sc.earnings_et), "earnings_daily", ["earnings_daily"],
        misfire_grace_time=daily_grace)  # fmt: skip
    add(runner.run_job, _cron_et(sc.weekly.time_et, day_of_week=sc.weekly.day), "weekly",
        ["weekly"])  # fmt: skip
    add(runner.backup, _cron_et(settings.config.backup.evening_time_et), "backup",
        misfire_grace_time=daily_grace)  # fmt: skip
    add(runner.daily_summary, _cron_et(sc.summary_et), "daily_summary",
        misfire_grace_time=daily_grace)  # fmt: skip
    add(
        plan_stock_daily,
        _cron_et(sc.replan_et),
        "stock_daily_replan",
        [sched, runner, cal],
        kwargs={"catch_up": True},
        misfire_grace_time=sc.replan_misfire_grace_s,
    )
    fb, hm = settings.config.features.build, settings.config.features.regime.hmm
    add(runner.features_daily, _cron_et(fb.run_et), "features_daily",
        misfire_grace_time=daily_grace)  # fmt: skip
    add(runner.labels_daily, _cron_et(settings.config.labels.daily_et), "labels_daily",
        misfire_grace_time=daily_grace)  # fmt: skip
    # first <weekday> of the month: APScheduler ANDs day and day_of_week
    add(runner.hmm_refit, _cron_et(hm.refit_et, day="1-7", day_of_week=hm.refit_weekday),
        "hmm_refit")  # fmt: skip
    plan_stock_daily(sched, runner, cal, now=now, catch_up=True)

    # Phase 6 executor (06_executor.md section 3); each job skips non-sessions itself
    es, late = settings.config.execution.schedule_et, settings.config.execution.late_after_min
    add(runner.exec, _cron_et(es.rules), "rules_daily", ["rules_daily"])
    for job, hhmm in (("exec_preopen", es.preopen), ("exec_place", es.place)):
        add(runner.exec, _cron_et(hhmm, day_of_week="mon-fri"), job, [job])
        w = (datetime.combine(date(2000, 1, 1), parse_hhmm(hhmm)) + timedelta(minutes=late))
        add(runner.watchdog, _cron_et(f"{w:%H:%M}", day_of_week="mon-fri"), f"{job}_watch",
            [job])  # fmt: skip
    add(runner.exec, IntervalTrigger(minutes=es.fills_every_min), "exec_fills", ["exec_fills"])
    add(runner.exec, IntervalTrigger(minutes=es.crypto_every_min), "exec_crypto", ["exec_crypto"])
    add(runner.crypto_watchdog,
        IntervalTrigger(minutes=settings.config.execution.crypto_watchdog_min),
        "exec_crypto_watch")  # fmt: skip
    add(
        plan_exec_sweep,
        _cron_et(sc.replan_et),
        "exec_sweep_replan",
        [sched, runner, cal],
        misfire_grace_time=sc.replan_misfire_grace_s,
    )
    plan_exec_sweep(sched, runner, cal, now=now)
    wk = settings.config.execution.report.weekly
    add(runner.slippage_weekly, _cron_et(wk.time_et, day_of_week=wk.day), "slippage_weekly")

    started_at = datetime.now(UTC)

    def _poll_commands() -> None:
        try:
            with runner.connect() as conn:
                while True:
                    cmd = poll_pending_command(conn)
                    if cmd is None:
                        return
                    ack_command(conn, cmd.id)
                    log.warning(
                        "scheduler_command_received",
                        extra={"command": cmd.command, "id": cmd.id},
                    )
                    if cmd.command == "stop_scheduler":
                        if cmd.issued_at is not None and cmd.issued_at < started_at:
                            log.info(
                                "scheduler_ignoring_stale_stop",
                                extra={"id": cmd.id, "issued_at": cmd.issued_at.isoformat()},
                            )
                            continue
                        # Spawn off-thread so wait=True doesn't deadlock joining our own worker.
                        threading.Thread(
                            target=sched.shutdown,
                            kwargs={"wait": True},
                            name="scheduler-stop",
                        ).start()
                        return
        except Exception:
            log.debug("command_poll_failed", exc_info=True)

    poll_s = settings.config.dashboard.command_poll_s
    add(_poll_commands, IntervalTrigger(seconds=poll_s), "dashboard_commands")

    sched.add_listener(_on_event, EVENT_JOB_ERROR | EVENT_JOB_MISSED | EVENT_JOB_MAX_INSTANCES)
    return sched


_LOW_PRIORITY_JOBS = frozenset({"dashboard_commands", "day_trader_rth"})


def _on_event(event: Any) -> None:
    job = getattr(event, "job_id", "?")
    if event.code == EVENT_JOB_ERROR:
        exc = event.exception
        if getattr(exc, "_qt_run_logged", False):
            log.warning("job_error: %s: %r", job, exc, extra={"job": job})
        else:
            log.error(
                "job_error: %s: %s\n%r",
                job,
                type(exc).__name__,
                exc,
                exc_info=exc,
                extra={"job": job},
            )
    elif event.code == EVENT_JOB_MISSED:
        sched_at = getattr(event, "scheduled_run_time", None)
        emit = log.warning if job in _LOW_PRIORITY_JOBS else log.error
        emit(
            "job_missed: %s\nscheduled=%s",
            job,
            sched_at,
            extra={"job": job, "scheduled_run_time": str(sched_at)},
        )
    else:
        emit = log.warning if job in _LOW_PRIORITY_JOBS else log.error
        emit(
            "job_overlap: %s still running; this run was skipped",
            job,
            extra={"job": job},
        )


def _pooled_connect(
    pool: Any,
    *,
    retries: int = 3,
    backoff_s: float = 0.5,
    sleep: Callable[[float], None] = time.sleep,
) -> Callable[[], AbstractContextManager[Any]]:
    """Wrap ``pool.connection()`` with short backoff retry for transient connect hiccups."""
    import psycopg
    from psycopg_pool import PoolTimeout

    transient = (psycopg.OperationalError, PoolTimeout)

    @contextmanager
    def _acquire() -> Iterator[Any]:
        attempt = 0
        while True:
            cm = pool.connection()
            try:
                conn = cm.__enter__()
                break
            except transient as e:
                attempt += 1
                if attempt > retries:
                    raise
                delay = backoff_s * (2 ** (attempt - 1))
                log.warning(
                    "db_connect_retry",
                    extra={
                        "attempt": attempt,
                        "max_retries": retries,
                        "delay_s": delay,
                        "err": str(e),
                    },
                )
                sleep(delay)
        try:
            yield conn
        except BaseException:
            if not cm.__exit__(*sys.exc_info()):
                raise
        else:
            cm.__exit__(None, None, None)

    return _acquire


def sweep_orphaned_runs(connect: Callable[[], Any], *, min_age_min: int = 1) -> int:
    """Mark leftover ``status='running'`` rows from a prior scheduler crash as failed."""
    with connect() as conn:
        cur = conn.execute(
            "UPDATE runs "
            "SET status = 'failed', finished_at = now(), error = 'scheduler_restart_orphan' "
            "WHERE status = 'running' AND started_at < now() - make_interval(mins => %s)",
            (min_age_min,),
        )
        swept = int(cur.rowcount or 0)
    if swept:
        log.warning("orphaned_runs_swept", extra={"count": swept})
    return swept


def main(
    argv: list[str] | None = None,
    *,
    connect: Callable[[], Any] | None = None,
) -> int:
    from qt.collect.http import HttpClient
    from qt.common import alerts, config
    from qt.common import logging as qtlog
    from qt.db import conn as dbconn

    ap = argparse.ArgumentParser(description="Run the qt collector scheduler.")
    ap.add_argument("--profile", choices=config.PROFILES, default=None,
                    help="config profile (default: QT_PROFILE env, then the default profile)")
    settings = config.load(profile=ap.parse_args(argv).profile)
    pool = None
    if connect is None:
        pool = dbconn.make_pool(settings)
        connect = _pooled_connect(pool)
    http: HttpClient | None = None
    runner: JobRunner | None = None
    try:
        qtlog.setup(settings, connect=connect)
        if settings.profile != "paper":
            log.warning("scheduler_not_paper_profile", extra={"profile": settings.profile})
        try:
            sweep_orphaned_runs(connect)
        except Exception:
            log.debug("orphan_sweep_failed", exc_info=True)
        cal = TradingCalendar(settings.config.calendar)
        http = HttpClient(settings.config.collect.http)
        runner = JobRunner(settings, connect, http, cal)
        sched = build_scheduler(settings, runner, cal)

        def stop(signum: int, _frame: Any) -> None:
            log.info("scheduler_stopping", extra={"signal": signum})
            sched.shutdown(wait=True)

        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        log.info("scheduler_started", extra={"jobs": sorted(j.id for j in sched.get_jobs())})
        sched.start()
    finally:
        if runner is not None:
            try:
                runner.stop_day_trader()
            except Exception:
                log.debug("day_trader_stop_on_exit_failed", exc_info=True)
        if http is not None:
            http.close()
        a = alerts.get()
        if a is not None:
            a.flush()
        if pool is not None:
            pool.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
