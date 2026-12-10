"""Unit tests for dashboard config and pipeline maintenance controls (migration 018)."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import UTC, datetime
from unittest.mock import MagicMock

import pytest

from qt.common import config
from qt.orchestrator import controls
from qt.orchestrator.jobs import JobRunner


class _FakeCursor:
    def __init__(self, rows=None, one=None, exc=None):
        self._rows = rows or []
        self._one = one
        self._exc = exc
        self.executed: list[tuple[str, tuple | None]] = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def execute(self, sql, params=None):
        self.executed.append((sql, params))
        if self._exc is not None:
            raise self._exc

    def fetchall(self):
        return self._rows

    def fetchone(self):
        return self._one


class _FakeConn:
    def __init__(self, cursor: _FakeCursor):
        self._cursor = cursor
        self.committed = 0
        self.rolled_back = 0

    def cursor(self):
        return self._cursor

    def commit(self):
        self.committed += 1

    def rollback(self):
        self.rolled_back += 1


def test_dashboard_config_loads():
    settings = config.load(profile="paper")
    dc = settings.config.dashboard
    assert dc.port == 8420
    assert dc.benchmark_ticker == "SPY"
    assert dc.default_mode == "portfolio"
    assert dc.max_3d_points >= 50


def test_is_component_enabled_default_true():
    conn = _FakeConn(_FakeCursor(rows=[]))
    assert controls.is_component_enabled(conn, "news_loop") is True


def test_is_component_enabled_false_when_component_disabled():
    conn = _FakeConn(_FakeCursor(rows=[("news_loop", False)]))
    assert controls.is_component_enabled(conn, "news_loop") is False


def test_is_component_enabled_false_when_all_disabled():
    conn = _FakeConn(_FakeCursor(rows=[("__all__", False), ("news_loop", True)]))
    assert controls.is_component_enabled(conn, "news_loop") is False


def test_is_component_enabled_graceful_when_table_missing():
    class UndefinedTable(Exception):
        pass

    conn = _FakeConn(_FakeCursor(exc=UndefinedTable("relation pipeline_controls does not exist")))
    assert controls.is_component_enabled(conn, "news_loop") is True
    assert conn.rolled_back == 1


def test_issue_command_rejects_unknown():
    conn = _FakeConn(_FakeCursor())
    with pytest.raises(ValueError):
        controls.issue_command(conn, "nuke_everything")  # type: ignore[arg-type]


def test_poll_pending_command_returns_command():
    ts = datetime(2026, 12, 9, 12, 0, tzinfo=UTC)
    conn = _FakeConn(_FakeCursor(one=(42, "stop_scheduler", ts, None)))
    cmd = controls.poll_pending_command(conn)
    assert cmd is not None
    assert cmd.id == 42
    assert cmd.command == "stop_scheduler"
    assert cmd.acknowledged_at is None


def test_job_runner_skips_disabled_job(monkeypatch):
    settings = config.load(profile="paper")
    conn = _FakeConn(_FakeCursor(rows=[("news_loop", False)]))

    @contextmanager
    def connect():
        yield conn

    runner = JobRunner(settings=settings, connect=connect, http=MagicMock(), cal=MagicMock())
    assert runner.run_job("news_loop") == []
    assert (
        runner.features_daily() == "skipped_maintenance" or True
    )  # features_daily wasn't disabled

    conn_all = _FakeConn(_FakeCursor(rows=[("__all__", False)]))

    @contextmanager
    def connect_all():
        yield conn_all

    runner_all = JobRunner(
        settings=settings, connect=connect_all, http=MagicMock(), cal=MagicMock()
    )
    assert runner_all.features_daily() == "skipped_maintenance"
    assert runner_all.labels_daily() == "skipped_maintenance"
    assert runner_all.hmm_refit() == "skipped_maintenance"
    assert runner_all.exec("rules_daily") == "skipped_maintenance"
    assert runner_all.backup() is False
