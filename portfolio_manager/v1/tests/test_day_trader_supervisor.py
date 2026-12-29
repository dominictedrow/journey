"""Unit tests for isolated day_trader RTH subprocess supervision in portfolio_manager/v1."""

from __future__ import annotations

import logging
import subprocess
import sys
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from apscheduler.events import EVENT_JOB_MAX_INSTANCES, EVENT_JOB_MISSED

from qt.common.calendar import ET, TradingCalendar
from qt.orchestrator import controls, jobs, scheduler
from qt.orchestrator.jobs import (
    JobRunner,
    build_isolated_day_trader_env,
    is_day_trader_rth_window,
)


@pytest.fixture(scope="module")
def cal(settings):
    return TradingCalendar(settings.config.calendar)


def et_to_utc(year: int, month: int, day: int, hour: int, minute: int) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=ET).astimezone(UTC)


class _FakeProc:
    def __init__(self, pid: int = 4321, *, hang_on_terminate: bool = False) -> None:
        self.pid = pid
        self.returncode: int | None = None
        self.terminated = 0
        self.killed = 0
        self.waits: list[float | None] = []
        self._hang_on_terminate = hang_on_terminate

    def poll(self) -> int | None:
        return self.returncode

    def terminate(self) -> None:
        self.terminated += 1
        if not self._hang_on_terminate:
            self.returncode = 0

    def kill(self) -> None:
        self.killed += 1
        self.returncode = -9

    def wait(self, timeout: float | None = None) -> int:
        self.waits.append(timeout)
        if self.returncode is None:
            raise subprocess.TimeoutExpired(cmd="day_trader", timeout=timeout or 0)
        return self.returncode


def _make_runner(settings, cal, *, enabled_in_db: bool = True) -> JobRunner:
    class _Cursor:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql, params=None):
            pass

        def fetchall(self):
            return [] if enabled_in_db else [("day_trader", False)]

    class _Conn:
        def cursor(self):
            return _Cursor()

        def rollback(self):
            pass

    @contextmanager
    def connect():
        yield _Conn()

    return JobRunner(settings=settings, connect=connect, http=None, cal=cal)  # type: ignore[arg-type]


def test_day_trader_in_managed_components():
    assert "day_trader" in controls.MANAGED_COMPONENTS


def test_build_isolated_day_trader_env_strips_v1_keys():
    raw = {
        "PATH": r"C:\Windows\System32",
        "SYSTEMROOT": r"C:\Windows",
        "TEMP": r"C:\Temp",
        "ALPACA_API_KEY_ID": "PK_V1_DO_NOT_LEAK",
        "ALPACA_API_SECRET_KEY": "secret1",
        "ALPACA_SECRET_KEY": "secret2",
        "ALPACA_PAPER": "true",
        "ALPACA_BASE_URL": "https://paper-api.alpaca.markets",
        "ALPACA_CUSTOM_EXTRA": "also_strip",
        "APCA_API_KEY_ID": "PK_V1_APCA",
        "APCA_API_SECRET_KEY": "secret3",
        "APCA_API_BASE_URL": "https://paper-api.alpaca.markets",
        "APCA_DATA_URL": "https://data.alpaca.markets",
        "QT_PROFILE": "paper",
        "QT_HOME": r"C:\repo\portfolio_manager\v1",
    }
    clean = build_isolated_day_trader_env(raw)
    assert clean["PATH"] == r"C:\Windows\System32"
    assert clean["SYSTEMROOT"] == r"C:\Windows"
    assert clean["TEMP"] == r"C:\Temp"
    assert clean["PYTHONUNBUFFERED"] == "1"
    for k in clean:
        assert not k.upper().startswith(("ALPACA_", "APCA_"))
    assert "QT_PROFILE" not in clean
    assert "QT_HOME" not in clean


def test_is_day_trader_rth_window_sessions_early_close_holidays(cal):
    # Normal session: Tuesday 2026-11-24 (09:30..16:00 ET -> window 09:25..16:02 ET)
    assert not is_day_trader_rth_window(cal, et_to_utc(2026, 11, 24, 9, 24), "09:25", 2)
    assert is_day_trader_rth_window(cal, et_to_utc(2026, 11, 24, 9, 25), "09:25", 2)
    assert is_day_trader_rth_window(cal, et_to_utc(2026, 11, 24, 12, 0), "09:25", 2)
    assert is_day_trader_rth_window(cal, et_to_utc(2026, 11, 24, 16, 2), "09:25", 2)
    assert not is_day_trader_rth_window(cal, et_to_utc(2026, 11, 24, 16, 3), "09:25", 2)
    assert not is_day_trader_rth_window(cal, et_to_utc(2026, 11, 24, 2, 0), "09:25", 2)

    # Early-close session: Friday 2026-11-27 (09:30..13:00 ET -> window 09:25..13:02 ET)
    assert is_day_trader_rth_window(cal, et_to_utc(2026, 11, 27, 9, 25), "09:25", 2)
    assert is_day_trader_rth_window(cal, et_to_utc(2026, 11, 27, 13, 2), "09:25", 2)
    assert not is_day_trader_rth_window(cal, et_to_utc(2026, 11, 27, 13, 3), "09:25", 2)
    assert not is_day_trader_rth_window(cal, et_to_utc(2026, 11, 27, 14, 0), "09:25", 2)

    # Holiday (Thanksgiving 2026-11-26) and weekend (Saturday 2026-11-28)
    assert not is_day_trader_rth_window(cal, et_to_utc(2026, 11, 26, 11, 0), "09:25", 2)
    assert not is_day_trader_rth_window(cal, et_to_utc(2026, 11, 28, 11, 0), "09:25", 2)


def test_day_trader_rth_lifecycle_spawn_respawn_and_post_rth_stop(
    settings, cal, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    dt_dir = tmp_path / "day_trader"
    script = dt_dir / "scripts" / "run_live_paper.py"
    script.parent.mkdir(parents=True)
    script.write_text("# stub\n", encoding="utf-8")

    monkeypatch.setattr(jobs, "MONOREPO_ROOT", tmp_path)
    monkeypatch.setenv("ALPACA_API_KEY_ID", "PK_V1_KEY")
    monkeypatch.setenv("APCA_API_SECRET_KEY", "V1_SECRET")
    monkeypatch.setenv("QT_PROFILE", "paper")
    monkeypatch.setenv("QT_HOME", str(tmp_path / "v1"))

    spawned: list[tuple[list[str], dict[str, Any], _FakeProc]] = []

    def fake_popen(cmd, **kwargs):
        proc = _FakeProc(pid=1000 + len(spawned))
        spawned.append((list(cmd), kwargs, proc))
        return proc

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    runner = _make_runner(settings, cal, enabled_in_db=True)

    # Outside RTH before open -> no spawn
    assert runner.day_trader_rth(now=et_to_utc(2026, 11, 24, 9, 0)) == "outside_rth"
    assert spawned == []

    # Warmup start (09:25 ET) -> spawns child in isolated cwd + stripped env
    rth_now = et_to_utc(2026, 11, 24, 9, 25)
    assert runner.day_trader_rth(now=rth_now) == "spawned"
    assert len(spawned) == 1
    cmd, kwargs, proc1 = spawned[0]
    dt_cfg = settings.config.collect.day_trader_rth
    assert cmd == [
        sys.executable,
        "scripts/run_live_paper.py",
        "--live-rth",
        "--device",
        dt_cfg.device,
        "--checkpoint-dir",
        dt_cfg.checkpoint_dir,
    ]
    assert kwargs["cwd"] == dt_dir
    assert kwargs["stderr"] == subprocess.STDOUT
    for forbidden in ("ALPACA_API_KEY_ID", "APCA_API_SECRET_KEY", "QT_PROFILE", "QT_HOME"):
        assert forbidden not in kwargs["env"]
    assert kwargs["env"]["PYTHONUNBUFFERED"] == "1"
    assert (dt_dir / "logs" / "live_rth_20261124.log").exists()

    # Next tick while alive -> already_running
    assert runner.day_trader_rth(now=rth_now + timedelta(minutes=1)) == "already_running"
    assert len(spawned) == 1

    # Child crashes mid-RTH -> reaped and respawned on next tick
    proc1.returncode = 1
    assert runner.day_trader_rth(now=rth_now + timedelta(minutes=2)) == "spawned"
    assert len(spawned) == 2
    proc2 = spawned[1][2]

    # Post-RTH tick while child is still lingering -> cleanly terminated
    post_rth = et_to_utc(2026, 11, 24, 16, 5)
    assert runner.day_trader_rth(now=post_rth) == "stopped_post_rth"
    assert proc2.terminated == 1
    assert runner._dt_proc is None
    assert runner._dt_log_handle is None

    # Subsequent post-RTH tick -> outside_rth
    assert runner.day_trader_rth(now=post_rth + timedelta(minutes=1)) == "outside_rth"


def test_day_trader_rth_stops_child_when_toggled_off(
    settings, cal, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    dt_dir = tmp_path / "day_trader"
    script = dt_dir / "scripts" / "run_live_paper.py"
    script.parent.mkdir(parents=True)
    script.write_text("# stub\n", encoding="utf-8")
    monkeypatch.setattr(jobs, "MONOREPO_ROOT", tmp_path)

    procs: list[_FakeProc] = []

    def fake_popen(cmd, **kwargs):
        proc = _FakeProc(pid=2000 + len(procs))
        procs.append(proc)
        return proc

    monkeypatch.setattr(subprocess, "Popen", fake_popen)

    enabled_flag = {"on": True}

    class _Cursor:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql, params=None):
            pass

        def fetchall(self):
            return [] if enabled_flag["on"] else [("day_trader", False)]

    class _Conn:
        def cursor(self):
            return _Cursor()

        def rollback(self):
            pass

    @contextmanager
    def connect():
        yield _Conn()

    runner = JobRunner(settings=settings, connect=connect, http=None, cal=cal)  # type: ignore[arg-type]
    rth_now = et_to_utc(2026, 11, 24, 10, 0)
    assert runner.day_trader_rth(now=rth_now) == "spawned"
    assert len(procs) == 1 and procs[0].poll() is None

    # Disable via pipeline_controls during RTH -> stops active child immediately
    enabled_flag["on"] = False
    assert runner.day_trader_rth(now=rth_now + timedelta(minutes=1)) == "skipped_maintenance"
    assert procs[0].terminated == 1
    assert runner._dt_proc is None

    # Config-disabled also stops any active child and returns disabled_config
    enabled_flag["on"] = True
    assert runner.day_trader_rth(now=rth_now + timedelta(minutes=2)) == "spawned"
    dt_off = settings.config.collect.day_trader_rth.model_copy(update={"enabled": False})
    collect_off = settings.config.collect.model_copy(update={"day_trader_rth": dt_off})
    cfg_off = settings.config.model_copy(update={"collect": collect_off})
    runner.settings = type(settings)(
        profile=settings.profile,
        config=cfg_off,
        secrets=settings.secrets,
        config_hash=settings.config_hash,
    )
    assert runner.day_trader_rth(now=rth_now + timedelta(minutes=3)) == "disabled_config"
    assert procs[1].terminated == 1
    assert runner._dt_proc is None


def test_day_trader_missing_script_kill_timeout_and_error_isolation(
    settings, cal, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(jobs, "MONOREPO_ROOT", tmp_path)
    runner = _make_runner(settings, cal, enabled_in_db=True)
    rth_now = et_to_utc(2026, 11, 24, 10, 0)

    # Missing script returns missing_script without raising
    assert runner.day_trader_rth(now=rth_now) == "missing_script"
    assert runner.stop_day_trader() == "not_running"

    # Create script, test Popen failure is isolated (never raises out to crash v1)
    script = tmp_path / "day_trader" / "scripts" / "run_live_paper.py"
    script.parent.mkdir(parents=True)
    script.write_text("# stub\n", encoding="utf-8")

    def boom_popen(*args, **kwargs):
        raise OSError("spawn boom")

    monkeypatch.setattr(subprocess, "Popen", boom_popen)
    assert runner.day_trader_rth(now=rth_now) == "error_isolated"
    assert runner._dt_proc is None
    assert runner._dt_log_handle is None

    # Hang on terminate escalates to kill() after stop_timeout_s
    hung = _FakeProc(pid=9999, hang_on_terminate=True)
    runner._dt_proc = hung
    assert runner.stop_day_trader() == "stopped"
    assert hung.terminated == 1
    assert hung.killed == 1
    assert runner._dt_proc is None


def test_day_trader_rth_low_priority_event_and_main_shutdown_cleanup(
    settings, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    from qt.common import alerts, config
    from qt.common import logging as qtlog

    # Overlap/miss on day_trader_rth logs WARNING, not ERROR
    with caplog.at_level(logging.WARNING, logger="qt.scheduler"):
        scheduler._on_event(SimpleNamespace(code=EVENT_JOB_MAX_INSTANCES, job_id="day_trader_rth"))
        scheduler._on_event(
            SimpleNamespace(
                code=EVENT_JOB_MISSED,
                job_id="day_trader_rth",
                scheduled_run_time=et_to_utc(2026, 11, 24, 10, 0),
            )
        )
    assert all(r.levelno == logging.WARNING for r in caplog.records)

    # scheduler.main always calls runner.stop_day_trader() in finally
    stopped: list[bool] = []
    monkeypatch.setattr(config, "load", lambda profile=None: settings)
    monkeypatch.setattr(qtlog, "setup", lambda s, connect=None: None)
    monkeypatch.setattr(alerts, "get", lambda: None)
    monkeypatch.setattr(
        JobRunner, "stop_day_trader", lambda self: stopped.append(True) or "stopped"
    )

    class _StopSched:
        def get_jobs(self):
            return []

        def start(self):
            raise RuntimeError("exit_loop")

        def shutdown(self, wait=False):
            pass

    monkeypatch.setattr(scheduler, "build_scheduler", lambda s, r, c: _StopSched())
    with pytest.raises(RuntimeError, match="exit_loop"):
        scheduler.main([], connect=lambda: None)
    assert stopped == [True]
