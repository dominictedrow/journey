"""Targeted unit tests for Wave 2 JobRunner.exec() broker wiring."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace

import pytest

from qt.common import config
from qt.common.calendar import TradingCalendar
from qt.go_live import switch as go_live_switch
from qt.go_live.switch import LiveSwitchError
from qt.orchestrator.jobs import JobRunner


def test_job_runner_exec_uses_make_broker_and_caches_instance(monkeypatch) -> None:
    from qt.execution import cycle

    s = config.load(profile="paper")
    cal = TradingCalendar(s.config.calendar)
    sentinel_conn = object()
    sentinel_http = object()
    sentinel_broker = object()
    connect_calls = 0
    make_broker_calls: list[tuple[object, object, object]] = []
    dispatched: list[tuple[str, object]] = []

    @contextmanager
    def fake_connect():
        nonlocal connect_calls
        connect_calls += 1
        yield sentinel_conn

    def fake_make_broker(settings, http, conn=None):
        make_broker_calls.append((settings, http, conn))
        return sentinel_broker

    monkeypatch.setattr(go_live_switch, "make_broker", fake_make_broker)
    monkeypatch.setattr(
        cycle, "exec_place", lambda st, cn, b, now: dispatched.append(("exec_place", b)) or "ok"
    )
    monkeypatch.setattr(
        cycle,
        "run_rules_daily",
        lambda st, cn, b, now: dispatched.append(("rules_daily", b)) or "ok",
    )

    runner = JobRunner(s, connect=fake_connect, http=sentinel_http, cal=cal)  # type: ignore[arg-type]
    assert runner.exec("exec_place") == "ok"
    assert runner.exec("rules_daily") == "ok"

    assert connect_calls == 1
    assert make_broker_calls == [(s, sentinel_http, sentinel_conn)]
    assert runner._broker is sentinel_broker
    assert dispatched == [("exec_place", sentinel_broker), ("rules_daily", sentinel_broker)]


def test_job_runner_exec_respects_pre_injected_broker(monkeypatch) -> None:
    from qt.execution import cycle

    s = config.load(profile="paper")
    cal = TradingCalendar(s.config.calendar)
    injected = object()
    seen: list[object] = []

    def boom_connect():
        raise AssertionError("connect() must not be called when _broker is pre-injected")

    monkeypatch.setattr(
        go_live_switch,
        "make_broker",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("make_broker must not be called")),
    )
    monkeypatch.setattr(cycle, "exec_place", lambda st, cn, b, now: seen.append(b) or "ok")

    runner = JobRunner(s, connect=boom_connect, http=None, cal=cal, _broker=injected)  # type: ignore[arg-type]
    assert runner.exec("exec_place") == "ok"
    assert seen == [injected]


def test_job_runner_exec_propagates_live_switch_guard_error() -> None:
    s_paper = config.load(profile="paper")
    s_live_off = replace(
        s_paper,
        profile="live",
        config=s_paper.config.model_copy(
            update={"go_live": s_paper.config.go_live.model_copy(update={"enabled": False})}
        ),
    )
    cal = TradingCalendar(s_live_off.config.calendar)

    @contextmanager
    def fake_connect():
        yield object()

    runner = JobRunner(s_live_off, connect=fake_connect, http=None, cal=cal)  # type: ignore[arg-type]
    with pytest.raises(LiveSwitchError, match="go_live.enabled is false"):
        runner.exec("exec_place")
    assert runner._broker is None


def test_job_runner_exec_live_rechecks_live_status_when_broker_cached(monkeypatch) -> None:
    from types import SimpleNamespace

    from qt.execution import cycle
    from qt.go_live import state as go_live_state

    s_paper = config.load(profile="paper")
    s_live = replace(
        s_paper,
        profile="live",
        config=s_paper.config.model_copy(
            update={"go_live": s_paper.config.go_live.model_copy(update={"enabled": True})}
        ),
    )
    cal = TradingCalendar(s_live.config.calendar)
    sentinel_broker = object()
    live_enabled = [True]
    make_broker_calls = 0
    live_status_calls = 0
    dispatched: list[object] = []

    @contextmanager
    def fake_connect():
        yield object()

    def fake_make_broker(settings, http, conn=None):
        nonlocal make_broker_calls
        make_broker_calls += 1
        return sentinel_broker

    def fake_live_status(conn):
        nonlocal live_status_calls
        live_status_calls += 1
        return SimpleNamespace(enabled=live_enabled[0])

    monkeypatch.setattr(go_live_switch, "make_broker", fake_make_broker)
    monkeypatch.setattr(go_live_state, "live_status", fake_live_status)
    monkeypatch.setattr(
        cycle, "exec_place", lambda st, cn, b, now: dispatched.append(b) or "ok"
    )

    runner = JobRunner(s_live, connect=fake_connect, http=None, cal=cal)  # type: ignore[arg-type]
    # 1st call: creates and caches broker via make_broker
    assert runner.exec("exec_place") == "ok"
    assert make_broker_calls == 1
    assert runner._broker is sentinel_broker

    # 2nd call: broker cached, live_status re-checked and still enabled
    assert runner.exec("exec_place") == "ok"
    assert make_broker_calls == 1
    assert live_status_calls == 1
    assert len(dispatched) == 2

    # 3rd call: live switch disabled in DB -> clears cached broker and raises LiveSwitchError
    live_enabled[0] = False
    with pytest.raises(LiveSwitchError, match="live_enabled"):
        runner.exec("exec_place")
    assert live_status_calls == 2
    assert runner._broker is None
    assert len(dispatched) == 2
