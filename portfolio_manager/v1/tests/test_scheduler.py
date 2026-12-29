"""Scheduler plan: triggers, stock_daily on early closes/holidays, heartbeat gaps."""

import json
from datetime import UTC, date, datetime, timedelta

import pytest
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.date import DateTrigger
from apscheduler.triggers.interval import IntervalTrigger

from qt.common import config
from qt.common.calendar import ET, TradingCalendar
from qt.orchestrator import jobs
from qt.orchestrator.jobs import JobRunner, heartbeat, heartbeat_gaps
from qt.orchestrator.scheduler import build_scheduler, plan_stock_daily, stock_daily_time


@pytest.fixture(scope="module")
def cal(settings):
    return TradingCalendar(settings.config.calendar)


def utc(*a):
    return datetime(*a, tzinfo=UTC)


def test_stock_daily_time(cal):
    assert stock_daily_time(cal, date(2026, 11, 24)) == utc(2026, 11, 24, 21, 30)  # 16:30 ET
    assert stock_daily_time(cal, date(2026, 11, 27)) == utc(2026, 11, 27, 18, 30)  # 13:30 ET
    assert stock_daily_time(cal, date(2026, 11, 26)) is None  # Thanksgiving
    assert stock_daily_time(cal, date(2026, 11, 28)) is None  # Saturday
    assert stock_daily_time(cal, date(2026, 11, 29)) is None  # Sunday


def _runner(settings, cal):
    return JobRunner(settings, connect=lambda: None, http=None, cal=cal)


def test_build_scheduler_jobs(settings, cal):
    now = utc(2026, 11, 24, 15, 0)  # 10:00 ET on a session
    sched = build_scheduler(settings, _runner(settings, cal), cal, BackgroundScheduler(), now)
    js = {j.id: j for j in sched.get_jobs()}
    assert set(js) == {
        "news_loop", "fed_rss", "crypto_l2", "day_trader_rth", "heartbeat", "freshness",
        "crypto_daily", "congress_daily", "earnings_daily", "weekly", "backup", "daily_summary",
        "stock_daily_replan", "stock_daily", "features_daily", "hmm_refit", "labels_daily",
        "rules_daily", "exec_preopen", "exec_preopen_watch", "exec_place", "exec_place_watch",
        "exec_fills", "exec_crypto", "exec_crypto_watch", "exec_sweep_replan", "exec_sweep",
        "exec_sweep_watch", "slippage_weekly", "dashboard_commands",
    }  # fmt: skip
    sc = settings.config.collect.schedule
    l2 = settings.config.collect.crypto_l2
    dt_rth = settings.config.collect.day_trader_rth
    assert isinstance(js["news_loop"].trigger, IntervalTrigger)
    assert js["news_loop"].trigger.interval == timedelta(minutes=sc.news_every_min)
    assert js["news_loop"].next_run_time == now  # runs immediately at startup
    assert isinstance(js["fed_rss"].trigger, IntervalTrigger)
    assert js["fed_rss"].trigger.interval == timedelta(minutes=sc.news_every_min)
    assert js["fed_rss"].next_run_time == now
    assert isinstance(js["crypto_l2"].trigger, IntervalTrigger)
    assert js["crypto_l2"].trigger.interval == timedelta(minutes=l2.every_min)
    assert js["crypto_l2"].next_run_time == now
    assert isinstance(js["day_trader_rth"].trigger, IntervalTrigger)
    assert js["day_trader_rth"].trigger.interval == timedelta(minutes=dt_rth.check_every_min)
    assert js["day_trader_rth"].next_run_time == now
    assert js["heartbeat"].kwargs == {"retention_days": settings.config.app.logging.retention_days}
    assert js["stock_daily_replan"].misfire_grace_time == sc.replan_misfire_grace_s
    assert js["stock_daily_replan"].kwargs == {"catch_up": True}
    assert js["exec_sweep_replan"].misfire_grace_time == sc.replan_misfire_grace_s
    assert isinstance(js["stock_daily"].trigger, DateTrigger)
    assert js["stock_daily"].trigger.run_date == utc(2026, 11, 24, 21, 30)

    def fire(job_id, after):
        return js[job_id].trigger.get_next_fire_time(None, after)

    assert isinstance(js["crypto_daily"].trigger, CronTrigger)
    assert fire("crypto_daily", now) == utc(2026, 11, 25, 0, 15)
    assert fire("congress_daily", now).astimezone(ET).strftime("%H:%M") == "06:00"
    assert fire("backup", now).astimezone(ET).strftime("%H:%M") == "21:00"
    assert fire("daily_summary", now).astimezone(ET).strftime("%H:%M") == "21:30"
    w = fire("weekly", now).astimezone(ET)
    assert (w.strftime("%a %H:%M"), w.date()) == ("Sun 18:00", date(2026, 11, 29))
    # Phase 3: features at 18:00 ET every day; HMM refit on the first Sunday of the month
    f = fire("features_daily", now).astimezone(ET)
    assert (f.strftime("%H:%M"), f.date()) == ("18:00", date(2026, 11, 24))
    sat = fire("features_daily", utc(2026, 11, 28, 12, 0)).astimezone(ET)
    assert sat.date() == date(2026, 11, 28)  # weekends too (crypto)
    lab = fire("labels_daily", now).astimezone(ET)
    assert (lab.strftime("%H:%M"), lab.date()) == ("19:30", date(2026, 11, 24))  # after features
    h = fire("hmm_refit", now).astimezone(ET)
    assert (h.strftime("%a %H:%M"), h.date()) == ("Sun 06:00", date(2026, 12, 6))
    h2 = fire("hmm_refit", h + timedelta(hours=1)).astimezone(ET)
    assert h2.date() == date(2027, 1, 3)
    # Phase 6 executor slots (ET), weekdays for the 09:00/09:45 jobs and their watchdogs
    def et(job_id, after=now):
        return fire(job_id, after).astimezone(ET).strftime("%a %H:%M")

    assert et("rules_daily") == "Tue 18:30"
    assert et("exec_preopen") == "Wed 09:00" and et("exec_preopen_watch") == "Wed 09:15"
    assert et("exec_place") == "Wed 09:45" and et("exec_place_watch") == "Tue 10:00"
    assert et("exec_preopen", utc(2026, 11, 28, 12)) == "Mon 09:00"  # skips the weekend
    assert et("slippage_weekly") == "Sun 18:00"
    assert js["exec_sweep"].trigger.run_date == utc(2026, 11, 24, 20, 30)  # 15:30 ET
    assert js["exec_sweep_watch"].trigger.run_date == utc(2026, 11, 24, 20, 45)
    # jobs pick these up when the scheduler starts (pending jobs don't carry them yet)
    assert sched._job_defaults == {
        "coalesce": True, "max_instances": 1, "misfire_grace_time": sc.misfire_grace_s,
    }  # fmt: skip


def test_plan_early_close_holiday_and_catch_up(settings, cal):
    r = _runner(settings, cal)
    s = BackgroundScheduler(timezone=ET)
    assert plan_stock_daily(s, r, cal, now=utc(2026, 11, 27, 11, 0)) == utc(2026, 11, 27, 18, 30)
    assert plan_stock_daily(s, r, cal, now=utc(2026, 11, 26, 11, 0)) is None  # holiday
    late = utc(2026, 11, 24, 23, 0)  # 18:00 ET, after the 16:30 decision time
    assert plan_stock_daily(s, r, cal, now=late) is None
    assert plan_stock_daily(s, r, cal, now=late, catch_up=True) == late


def test_sweep_moves_on_early_close_and_skips_holiday(settings, cal):
    from qt.orchestrator.scheduler import plan_exec_sweep, sweep_time

    assert sweep_time(cal, date(2026, 11, 24), "15:30") == utc(2026, 11, 24, 20, 30)
    assert sweep_time(cal, date(2026, 11, 27), "15:30") == utc(2026, 11, 27, 17, 30)  # 12:30 ET
    assert sweep_time(cal, date(2026, 11, 26), "15:30") is None  # Thanksgiving
    s = BackgroundScheduler(timezone=ET)
    r = _runner(settings, cal)
    assert plan_exec_sweep(s, r, cal, now=utc(2026, 11, 24, 22)) is None  # passed: no catch-up
    assert {j.id for j in s.get_jobs()} == set()


def test_exec_job_dispatch(settings, cal, monkeypatch):
    from qt.execution import cycle

    r = _runner(settings, cal)
    r._broker = object()
    seen = []
    monkeypatch.setattr(cycle, "exec_place", lambda s, c, b, now: seen.append(b) or "ok")
    assert r.exec("exec_place") == "ok" and seen == [r._broker]


def test_session_job_skips_holiday(settings, cal, monkeypatch):
    r = _runner(settings, cal)
    called = []
    monkeypatch.setattr(r, "run_job", lambda job: called.append(job) or ["ran"])
    assert r.run_session_job("earnings_daily", now=utc(2026, 11, 26, 12)) == []
    assert r.run_session_job("earnings_daily", now=utc(2026, 11, 25, 12)) == ["ran"]


def test_known_collectors_fit_stage_limit():
    names = jobs.known_collectors()
    assert names == [
        "news", "fed_rss", "crypto_l2",
        "alpaca_assets", "bars_equity", "succ_bars", "corp_actions", "yfinance", "fred",
        "hy_archive",
        "crypto_assets", "bars_crypto", "funding", "crypto_oi", "coingecko", "defillama",
        "sosovalue",
        "congress", "polymarket", "earnings",
        "membership", "aliases", "edgar_facts", "edgar_8k", "fomc_cal", "cpi_cal",
    ]  # fmt: skip
    assert [c.name for c in jobs.JOB_COLLECTORS["news_loop"]()] == ["news"]
    assert [c.name for c in jobs.JOB_COLLECTORS["fed_rss"]()] == ["fed_rss"]
    assert [c.name for c in jobs.JOB_COLLECTORS["crypto_l2"]()] == ["crypto_l2"]
    cfg = config.load(profile="dev").config.collect.freshness.collectors
    assert set(names) <= set(cfg)  # every collector has an explicit freshness rule
    assert all(len(f"collect_{n}") <= 21 for n in names)


def test_heartbeat_and_gaps(tmp_path):
    t = utc(2026, 11, 25, 15, 0)
    for m in (0, 5, 10, 40, 45):  # 30-minute gap between 10 and 40
        heartbeat(tmp_path, t + timedelta(minutes=m))
    rec = json.loads((tmp_path / "heartbeat.json").read_text())
    assert rec["ts"] == (t + timedelta(minutes=45)).isoformat()
    assert heartbeat_gaps(tmp_path, date(2026, 11, 25), 15) == [
        ("2026-11-25 15:10", "2026-11-25 15:40", 30)
    ]
    assert heartbeat_gaps(tmp_path, date(2026, 11, 26), 15) == []


def test_session_paced_freshness_ignores_weekends_and_holidays(settings, cal):
    from qt.collect.base import stale_after
    from qt.common.config import FreshnessRule

    rule = FreshnessRule(critical=True, max_hours=6, session_paced=True)
    wed = utc(2026, 11, 25, 21, 35)  # ran 16:35 ET Wed; Thu is Thanksgiving
    # next due: Fri 11-27 13:30 ET (early close + 30) -> stale 6 h later
    assert stale_after(wed, rule, cal) == utc(2026, 11, 27, 18, 30) + timedelta(hours=6)
    fri = utc(2026, 11, 27, 18, 31)
    assert stale_after(fri, rule, cal) == utc(2026, 11, 30, 21, 30) + timedelta(hours=6)  # Mon
    morning = utc(2026, 11, 24, 14, 0)  # last ok before today's decision time: due today
    assert stale_after(morning, rule, cal) == utc(2026, 11, 24, 21, 30) + timedelta(hours=6)
    plain = FreshnessRule(critical=True, max_hours=2)
    assert stale_after(wed, plain, None) == wed + timedelta(hours=2)


# ---------------------------------------------------------------- features_daily gate
def test_features_daily_gate(settings, cal, monkeypatch):
    from qt.common import alerts

    r = _runner(settings, cal)
    calls, sent, runs = [], [], []
    monkeypatch.setattr(r, "_run_build", lambda args, job: calls.append(args) or "ok")
    monkeypatch.setattr(alerts, "alert", lambda *a, **k: sent.append(a) or True)

    import contextlib

    from qt.common import runs as runs_mod

    @contextlib.contextmanager
    def fake_ctx(stage, s, connect):
        run = runs_mod.Run("20261124T2300Z-features-abcd", stage, s)
        yield run
        runs.append((run.status, run.note))

    monkeypatch.setattr(runs_mod, "run_context", fake_ctx)
    monkeypatch.setattr(r, "stale_gate_feeds", lambda now=None: ["bars_equity"])
    assert r.features_daily() == "stale_inputs"
    assert calls == [] and runs == [("stale_inputs", "stale: bars_equity")]
    assert sent and sent[0][0] == "warn"
    monkeypatch.setattr(r, "stale_gate_feeds", lambda now=None: [])
    assert r.features_daily() == "ok" and calls == [["--daily"]]
    assert r.hmm_refit() == "ok" and calls[-1] == ["--refit-hmm"]


def test_stale_gate_only_checks_feature_feeds(settings, cal):
    gate = settings.config.features.build.gate_feeds
    assert "news" not in gate and {"bars_equity", "fred"} <= set(gate)


def test_main_profile_flag_beats_env(monkeypatch):
    from qt.common import config
    from qt.orchestrator import scheduler

    seen = {}

    def fake_load(profile=None):
        seen["profile"] = profile
        raise SystemExit(0)

    monkeypatch.setenv("QT_PROFILE", "dev")
    monkeypatch.setattr(config, "load", fake_load)
    with pytest.raises(SystemExit):
        scheduler.main(["--profile", "paper"])
    assert seen["profile"] == "paper"


def test_crypto_l2_disabled_skips_job(settings, cal):
    l2_off = settings.config.collect.crypto_l2.model_copy(update={"enabled": False})
    collect_off = settings.config.collect.model_copy(update={"crypto_l2": l2_off})
    cfg_off = settings.config.model_copy(update={"collect": collect_off})
    s_off = type(settings)(
        profile=settings.profile, config=cfg_off, secrets=settings.secrets,
        config_hash=settings.config_hash,
    )
    sched = build_scheduler(
        s_off, _runner(s_off, cal), cal, BackgroundScheduler(), utc(2026, 11, 24, 15, 0)
    )
    ids = {j.id for j in sched.get_jobs()}
    assert "crypto_l2" not in ids
    assert {"news_loop", "fed_rss"} <= ids


def test_day_trader_rth_disabled_skips_job(settings, cal):
    dt_off = settings.config.collect.day_trader_rth.model_copy(update={"enabled": False})
    collect_off = settings.config.collect.model_copy(update={"day_trader_rth": dt_off})
    cfg_off = settings.config.model_copy(update={"collect": collect_off})
    s_off = type(settings)(
        profile=settings.profile, config=cfg_off, secrets=settings.secrets,
        config_hash=settings.config_hash,
    )
    sched = build_scheduler(
        s_off, _runner(s_off, cal), cal, BackgroundScheduler(), utc(2026, 11, 24, 15, 0)
    )
    ids = {j.id for j in sched.get_jobs()}
    assert "day_trader_rth" not in ids
    assert {"news_loop", "fed_rss"} <= ids


def test_pooled_connect_retries_transient_and_propagates_body_errors():
    from contextlib import contextmanager

    import psycopg
    from psycopg_pool import PoolTimeout

    from qt.orchestrator.scheduler import _pooled_connect

    class FakePool:
        def __init__(self, failures):
            self.failures = list(failures)
            self.entered = 0
            self.exited = 0

        @contextmanager
        def connection(self):
            self.entered += 1
            if self.failures:
                raise self.failures.pop(0)
            try:
                yield "conn"
            finally:
                self.exited += 1

    slept = []
    pool = FakePool([psycopg.OperationalError("wake"), PoolTimeout("busy")])
    connect = _pooled_connect(pool, retries=3, backoff_s=0.5, sleep=slept.append)
    with connect() as c:
        assert c == "conn"
    assert slept == [0.5, 1.0]
    assert pool.entered == 3 and pool.exited == 1

    # Exhausting retries raises the transient error
    pool2 = FakePool([PoolTimeout("1"), PoolTimeout("2")])
    connect2 = _pooled_connect(pool2, retries=1, backoff_s=0.1, sleep=lambda _: None)
    with pytest.raises(PoolTimeout):
        with connect2():
            pass
    assert pool2.entered == 2

    # Body errors are NOT retried as connect errors, and connection exits cleanly
    pool3 = FakePool([])
    connect3 = _pooled_connect(pool3, retries=3, backoff_s=0.1, sleep=lambda _: None)
    with pytest.raises(psycopg.OperationalError, match="query_boom"):
        with connect3():
            raise psycopg.OperationalError("query_boom")
    assert pool3.entered == 1 and pool3.exited == 1


def test_main_uses_pool_and_closes_on_exit(settings, monkeypatch):
    from qt.common import alerts, config
    from qt.common import logging as qtlog
    from qt.db import conn as dbconn
    from qt.orchestrator import scheduler

    closed = []

    class FakePool:
        def connection(self):
            raise AssertionError("not called")

        def close(self):
            closed.append(True)

    class FakeSched:
        def get_jobs(self):
            return []

        def start(self):
            raise RuntimeError("stop")

        def shutdown(self, wait=False):
            pass

    monkeypatch.setattr(config, "load", lambda profile=None: settings)
    monkeypatch.setattr(dbconn, "make_pool", lambda s: FakePool())
    monkeypatch.setattr(qtlog, "setup", lambda s, connect=None: None)
    monkeypatch.setattr(scheduler, "build_scheduler", lambda s, r, c: FakeSched())
    monkeypatch.setattr(alerts, "get", lambda: None)

    with pytest.raises(RuntimeError, match="stop"):
        scheduler.main([])
    assert closed == [True]

    # Backwards compatibility: custom connect factory bypasses make_pool
    monkeypatch.setattr(
        dbconn, "make_pool", lambda s: (_ for _ in ()).throw(AssertionError("should not pool"))
    )
    with pytest.raises(RuntimeError, match="stop"):
        scheduler.main([], connect=lambda: None)


def test_on_event_coalesces_missed_and_avoids_double_alert(settings, caplog):
    import logging
    from types import SimpleNamespace

    from apscheduler.events import EVENT_JOB_ERROR, EVENT_JOB_MISSED

    from qt.common.alerts import Alerter, AlertHandler
    from qt.orchestrator.scheduler import _on_event

    pushed = []

    def fake_post(url, json, timeout):
        pushed.append((json["title"], json["message"]))
        return SimpleNamespace(status_code=200)

    cfg = settings.config.app.alerts.model_copy(
        update={"enabled": True, "coalesce_window_s": 300, "os_fallback": False}
    )
    alerter = Alerter(cfg, topic="test-topic", http_post=fake_post, clock=lambda: 100.0)
    handler = AlertHandler(alerter)
    sched_log = logging.getLogger("qt.scheduler")
    sched_log.addHandler(handler)
    try:
        # Two missed events with different timestamps must coalesce into ONE push
        _on_event(
            SimpleNamespace(
                code=EVENT_JOB_MISSED, job_id="news_loop", scheduled_run_time=utc(2026, 11, 24, 15)
            )
        )
        _on_event(
            SimpleNamespace(
                code=EVENT_JOB_MISSED,
                job_id="news_loop",
                scheduled_run_time=utc(2026, 11, 24, 15, 15),
            )
        )
        assert len(pushed) == 1
        assert "2026-11-24" not in pushed[0][0]  # title/key has no dynamic timestamp
        assert "2026-11-24" in pushed[0][1]  # body preserves scheduled_run_time

        # Exception already logged by run_context/_run_build -> WARNING only, no push
        already = RuntimeError("boom")
        already._qt_run_logged = True  # type: ignore[attr-defined]
        with caplog.at_level(logging.WARNING, logger="qt.scheduler"):
            _on_event(
                SimpleNamespace(
                    code=EVENT_JOB_ERROR, job_id="features_daily", exception=already
                )
            )
        assert len(pushed) == 1
        assert any(
            r.levelno == logging.WARNING and "features_daily" in r.getMessage()
            for r in caplog.records
        )

        # Unmarked exception -> ERROR and ONE push
        _on_event(
            SimpleNamespace(code=EVENT_JOB_ERROR, job_id="heartbeat", exception=ValueError("bad"))
        )
        assert len(pushed) == 2
        assert "job_error: heartbeat: ValueError" in pushed[1][0]
    finally:
        sched_log.removeHandler(handler)


def test_run_build_marks_exception_as_already_logged(settings, cal, monkeypatch):
    import subprocess
    from types import SimpleNamespace

    r = _runner(settings, cal)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(returncode=1, stdout="", stderr="child failed"),
    )
    with pytest.raises(RuntimeError, match="features_daily failed") as excinfo:
        r._run_build(["--daily"], "features_daily")
    assert getattr(excinfo.value, "_qt_run_logged", False) is True


def test_heartbeat_prunes_old_logs_on_rollover(tmp_path):
    today = utc(2026, 11, 25, 15, 0)  # 10:00 ET on 2026-11-25
    old = tmp_path / "heartbeat_20261110.jsonl"
    edge = tmp_path / "heartbeat_20261115.jsonl"  # exactly 10 days old -> kept
    recent = tmp_path / "heartbeat_20261124.jsonl"
    other = tmp_path / "heartbeat_notes.jsonl"  # non-date filename -> ignored
    for p in (old, edge, recent, other):
        p.write_text("{}\n", encoding="utf-8")

    heartbeat(tmp_path, today, retention_days=10)
    assert not old.exists()
    assert edge.exists() and recent.exists() and other.exists()
    assert (tmp_path / "heartbeat_20261125.jsonl").exists()

    # Second beat same day does not re-prune (only runs on rollover)
    stale_again = tmp_path / "heartbeat_20261101.jsonl"
    stale_again.write_text("{}\n", encoding="utf-8")
    heartbeat(tmp_path, today + timedelta(minutes=5), retention_days=10)
    assert stale_again.exists()

    # Next day's first beat triggers rollover and prunes it
    heartbeat(tmp_path, today + timedelta(days=1), retention_days=10)
    assert not stale_again.exists()


def test_on_event_downgrades_dashboard_commands_overlap_and_missed(settings, caplog):
    import logging
    from types import SimpleNamespace

    from apscheduler.events import EVENT_JOB_MAX_INSTANCES, EVENT_JOB_MISSED

    from qt.common.alerts import Alerter, AlertHandler
    from qt.orchestrator.scheduler import _on_event

    pushed = []
    cfg = settings.config.app.alerts.model_copy(
        update={"enabled": True, "coalesce_window_s": 300, "os_fallback": False}
    )
    def fake_post(url, json, timeout):
        pushed.append(json)
        return SimpleNamespace(status_code=200)

    alerter = Alerter(cfg, topic="test-topic", http_post=fake_post, clock=lambda: 100.0)
    handler = AlertHandler(alerter)
    sched_log = logging.getLogger("qt.scheduler")
    sched_log.addHandler(handler)
    try:
        with caplog.at_level(logging.WARNING, logger="qt.scheduler"):
            _on_event(SimpleNamespace(code=EVENT_JOB_MAX_INSTANCES, job_id="dashboard_commands"))
            _on_event(
                SimpleNamespace(
                    code=EVENT_JOB_MISSED,
                    job_id="dashboard_commands",
                    scheduled_run_time=utc(2026, 12, 13, 1, 0),
                )
            )
        assert pushed == []
        assert any(
            r.levelno == logging.WARNING and "job_overlap: dashboard_commands" in r.getMessage()
            for r in caplog.records
        )
        assert any(
            r.levelno == logging.WARNING and "job_missed: dashboard_commands" in r.getMessage()
            for r in caplog.records
        )

        # Normal jobs still escalate overlap to ERROR and push
        _on_event(SimpleNamespace(code=EVENT_JOB_MAX_INSTANCES, job_id="exec_crypto"))
        assert len(pushed) == 1
    finally:
        sched_log.removeHandler(handler)
