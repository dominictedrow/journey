"""Unit tests for Wave 5 collector, scheduler, backup, HTTP, and alert reliability fixes."""

from __future__ import annotations

import subprocess
import threading
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, date, datetime
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import psycopg
import pytest

from qt.collect.alpaca import Alpaca
from qt.collect.bars import SuccessorBarsCollector
from qt.collect.base import InsertStats, RunCtx
from qt.collect.congress import CongressCollector
from qt.collect.corp_actions import CorpActionsCollector
from qt.collect.edgar_8k import Edgar8kCollector
from qt.collect.fed import FedRssCollector
from qt.collect.http import RETRY_STATUSES, HostRateLimiter, HttpClient, HttpError
from qt.collect.news.collector import MAX_PAGE_BYTES, NewsCollector, prune_archive
from qt.collect.news.extract import HtmlArchive
from qt.collect.news.feeds import FeedEntry
from qt.collect.news.tag import Alias, cached_tagger
from qt.collect.polymarket import PolymarketCollector
from qt.common import alerts
from qt.common.alerts import Alerter
from qt.common.calendar import TradingCalendar
from qt.db import backup
from qt.orchestrator import jobs, run_rules_daily, scheduler


def _utc(*a: int) -> datetime:
    return datetime(*a, tzinfo=UTC)


def _with_collect(settings, **updates):
    c = settings.config.collect
    for k, v in updates.items():
        cur = getattr(c, k)
        c = c.model_copy(update={k: cur.model_copy(update=v) if isinstance(v, dict) else v})
    return replace(settings, config=settings.config.model_copy(update={"collect": c}))


class _DummyConn:
    def __init__(self, execute_fn=None):
        default_res = SimpleNamespace(fetchall=lambda: [], fetchone=lambda: None, rowcount=0)
        self._execute = execute_fn or (lambda *a, **k: default_res)
        self.commits = 0
        self.rollbacks = 0

    def execute(self, *a, **k):
        return self._execute(*a, **k)

    def cursor(self):
        conn = self

        @contextmanager
        def _cur():
            yield conn

        return _cur()

    def commit(self):
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _ctx(settings, conn, http, cal=None, cursor=None, started_at=None) -> RunCtx:
    return RunCtx(
        run_id="20261214T1800Z-test-0001",
        settings=settings,
        conn=conn,
        http=http,
        cal=cal or TradingCalendar(settings.config.calendar),
        cursor={} if cursor is None else cursor,
        started_at=started_at or _utc(2026, 12, 14, 18, 0),
    )


# ------------------------------------------------ 1. rules_daily subprocess + lock split
def test_rules_daily_runs_in_subprocess_without_exec_locks(settings, monkeypatch):
    cal = TradingCalendar(settings.config.calendar)
    runner = jobs.JobRunner(settings, connect=lambda: _DummyConn(), http=None, cal=cal)  # type: ignore[arg-type]
    monkeypatch.setattr(runner, "_is_enabled", lambda _c: True)

    captured: dict[str, object] = {}

    def fake_run_build(args, job, module="qt.features.build"):
        captured["args"] = args
        captured["job"] = job
        captured["module"] = module
        assert not jobs._EQUITY_EXEC_LOCK.locked()
        assert not jobs._CRYPTO_EXEC_LOCK.locked()
        return "ok"

    monkeypatch.setattr(runner, "_run_build", fake_run_build)
    ts = _utc(2026, 12, 14, 23, 30)
    assert runner.exec("rules_daily", now=ts) == "ok"
    assert captured == {
        "args": ["--now", ts.isoformat()],
        "job": "rules_daily",
        "module": "qt.orchestrator.run_rules_daily",
    }


def test_crypto_exec_not_blocked_by_equity_exec_lock(settings, monkeypatch):
    from qt.execution import crypto as crypto_mod

    cal = TradingCalendar(settings.config.calendar)
    runner = jobs.JobRunner(settings, connect=lambda: _DummyConn(), http=None, cal=cal)  # type: ignore[arg-type]
    runner._broker = object()
    monkeypatch.setattr(runner, "_is_enabled", lambda _c: True)
    monkeypatch.setattr(crypto_mod, "exec_crypto", lambda s, c, b, now: "ok")

    with jobs._EQUITY_EXEC_LOCK:
        done = threading.Event()
        result: list[str] = []

        def run_crypto():
            result.append(runner.exec("exec_crypto"))
            done.set()

        t = threading.Thread(target=run_crypto)
        t.start()
        assert done.wait(timeout=2.0), "exec_crypto was starved by _EQUITY_EXEC_LOCK"
        t.join(timeout=1.0)
        assert result == ["ok"]


def test_run_rules_daily_cli_main(settings, monkeypatch):
    from qt.collect import http as http_mod
    from qt.common import config
    from qt.common import logging as qtlog
    from qt.db import conn as dbconn
    from qt.execution import cycle
    from qt.go_live import switch

    closed = []
    flushed = []

    class FakeHttp:
        def __init__(self, cfg):
            pass

        def close(self):
            closed.append(True)

    monkeypatch.setattr(config, "load", lambda profile=None: settings)
    monkeypatch.setattr(dbconn, "connect", lambda s: _DummyConn())
    monkeypatch.setattr(qtlog, "setup", lambda s, connect=None: None)
    monkeypatch.setattr(http_mod, "HttpClient", FakeHttp)
    monkeypatch.setattr(switch, "make_broker", lambda s, h, c: "fake-broker")
    monkeypatch.setattr(
        cycle,
        "run_rules_daily",
        lambda s, conn_fn, broker, now=None: "stale_inputs" if broker == "fake-broker" else "bad",
    )
    monkeypatch.setattr(alerts, "get", lambda: SimpleNamespace(flush=lambda: flushed.append(True)))

    rc = run_rules_daily.main(["--now", "2026-12-14T23:30:00+00:00"])
    assert rc == 0
    assert closed == [True]
    assert flushed == [True]


# ------------------------------------------------ 2. scheduler graceful stop & orphan sweep
def test_scheduler_daily_jobs_have_2h_misfire_grace(settings):
    from apscheduler.schedulers.background import BackgroundScheduler

    cal = TradingCalendar(settings.config.calendar)
    runner = jobs.JobRunner(settings, connect=lambda: _DummyConn(), http=None, cal=cal)  # type: ignore[arg-type]
    sched = scheduler.build_scheduler(
        settings, runner, cal, BackgroundScheduler(), _utc(2026, 11, 24, 15, 0)
    )
    by_id = {j.id: j for j in sched.get_jobs()}
    for job_id in (
        "backup",
        "crypto_daily",
        "features_daily",
        "labels_daily",
        "congress_daily",
        "earnings_daily",
        "daily_summary",
    ):
        assert by_id[job_id].misfire_grace_time >= 7200, f"{job_id} grace too small"


def test_sweep_orphaned_runs_updates_stale_running():
    executed: list[tuple[str, tuple]] = []

    def fake_exec(sql_str, params):
        executed.append((sql_str, params))
        return SimpleNamespace(rowcount=3)

    conn = _DummyConn(fake_exec)
    n = scheduler.sweep_orphaned_runs(lambda: conn, min_age_min=1)
    assert n == 3
    assert len(executed) == 1
    assert "scheduler_restart_orphan" in executed[0][0]
    assert "status = 'running'" in executed[0][0]
    assert executed[0][1] == (1,)


def test_scheduler_signal_handler_uses_wait_true(settings, monkeypatch):
    import signal

    from qt.common import config
    from qt.common import logging as qtlog

    shutdown_calls: list[bool] = []
    handlers: dict[int, object] = {}

    class FakeSched:
        def get_jobs(self):
            return []

        def start(self):
            handlers[signal.SIGTERM](signal.SIGTERM, None)

        def shutdown(self, wait=False):
            shutdown_calls.append(wait)

    monkeypatch.setattr(config, "load", lambda profile=None: settings)
    monkeypatch.setattr(qtlog, "setup", lambda s, connect=None: None)
    monkeypatch.setattr(scheduler, "build_scheduler", lambda s, r, c: FakeSched())
    monkeypatch.setattr(signal, "signal", lambda sig, fn: handlers.__setitem__(sig, fn))
    monkeypatch.setattr(alerts, "get", lambda: None)

    assert scheduler.main([], connect=lambda: _DummyConn()) == 0
    assert shutdown_calls == [True]


# ------------------------------------------------ 3. 100% feed outage gate (news + fed)
def test_news_100pct_feed_outage_mutates_cursor_and_raises(settings, tmp_path):
    s = _with_collect(
        settings, news={"feeds": {"a": "https://a.example/rss", "b": "https://b.example/rss"}}
    )

    def fail_transport(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("network down")

    http = HttpClient(
        s.config.collect.http, transport=httpx.MockTransport(fail_transport), sleep=lambda _: None
    )
    cursor: dict = {}
    ctx = _ctx(s, _DummyConn(), http, cursor=cursor)
    col = NewsCollector(archive=HtmlArchive(tmp_path / "arc"))
    try:
        with pytest.raises(RuntimeError, match="all 2 news feeds failed"):
            col.collect(ctx, since=None, until=_utc(2026, 12, 14, 18, 0))
        assert cursor["feed_failures"] == {"a": 1, "b": 1}
    finally:
        http.close()


def test_fed_100pct_feed_outage_mutates_cursor_and_raises(settings):
    s = _with_collect(settings, fed={"feeds": {"f1": "https://fed.example/1.xml"}})

    def fail_transport(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("fed down")

    http = HttpClient(
        s.config.collect.http, transport=httpx.MockTransport(fail_transport), sleep=lambda _: None
    )
    cursor: dict = {}
    ctx = _ctx(s, _DummyConn(), http, cursor=cursor)
    col = FedRssCollector()
    try:
        with pytest.raises(RuntimeError, match="all 1 fed feeds failed"):
            col.collect(ctx, since=None, until=_utc(2026, 12, 14, 18, 0))
        assert cursor["feed_failures"] == {"f1": 1}
    finally:
        http.close()


# ------------------------------------------------ 4. collect_news hygiene
def test_news_fetch_page_skips_non_html_and_oversized(settings, tmp_path):
    def handler(req: httpx.Request) -> httpx.Response:
        if "pdf" in str(req.url):
            return httpx.Response(
                200, content=b"%PDF-1.4", headers={"content-type": "application/pdf"}
            )
        if "big" in str(req.url):
            return httpx.Response(
                200,
                content=b"a" * (MAX_PAGE_BYTES + 10),
                headers={"content-type": "text/html"},
            )
        return httpx.Response(
            200, text="<html><body>ok</body></html>", headers={"content-type": "text/html"}
        )

    http = HttpClient(
        settings.config.collect.http, transport=httpx.MockTransport(handler), sleep=lambda _: None
    )
    ctx = _ctx(settings, _DummyConn(), http)
    col = NewsCollector(archive=HtmlArchive(tmp_path / "arc"))
    try:
        def mk(u: str, h: str) -> FeedEntry:
            return FeedEntry("src", u, u, h, None, "t", None, "")

        e_pdf = mk("https://ex.com/a.pdf", "h1")
        e_big = mk("https://ex.com/big", "h2")
        e_ok = mk("https://ex.com/ok", "h3")
        assert col._fetch_page(ctx, e_pdf) == (None, 200)
        assert col._fetch_page(ctx, e_big) == (None, 200)
        html, st = col._fetch_page(ctx, e_ok)
        assert st == 200 and html and "ok" in html
    finally:
        http.close()


def test_news_ingest_inserts_article_seen_even_on_zero_inserted(settings, tmp_path, monkeypatch):
    import qt.collect.news.collector as news_mod

    inserted_tables: list[str] = []

    def fake_insert(conn, table, cols, rows):
        inserted_tables.append(table)
        return InsertStats(inserted=0)

    monkeypatch.setattr(news_mod, "insert_rows", fake_insert)
    monkeypatch.setattr(news_mod, "find_title_dup", lambda *a: None)
    monkeypatch.setattr(news_mod, "find_near_dup", lambda *a: None)

    http = HttpClient(
        settings.config.collect.http,
        transport=httpx.MockTransport(
            lambda r: httpx.Response(200, text="<html><p>Hello world</p></html>")
        ),
        sleep=lambda _: None,
    )
    ctx = _ctx(settings, _DummyConn(), http)
    col = NewsCollector(archive=HtmlArchive(tmp_path / "arc"))
    e = FeedEntry(
        source="src",
        url="https://ex.com/dup",
        canonical_url="https://ex.com/dup",
        url_hash="hash123",
        guid=None,
        title="Title",
        summary="",
        published_at=None,
    )
    try:
        stats = col._ingest(ctx, e, col.archive, cached_tagger([], ()))
        assert stats.inserted == 0
        assert inserted_tables == ["articles", "article_seen"]
    finally:
        http.close()


def test_news_run_deadline_exits_cleanly(settings, tmp_path, monkeypatch):
    import qt.collect.news.collector as news_mod

    s = _with_collect(
        settings, news={"feeds": {"a": "https://a.example/rss", "b": "https://b.example/rss"}}
    )
    ticks = iter([0.0, 10.0, 700.0, 700.0, 700.0])
    fetched_feeds: list[str] = []

    def fake_fetch(http, source, url):
        fetched_feeds.append(source)
        return []

    monkeypatch.setattr(news_mod, "fetch_feed", fake_fetch)
    http = HttpClient(
        settings.config.collect.http, transport=httpx.MockTransport(lambda r: httpx.Response(200))
    )
    ctx = _ctx(s, _DummyConn(), http)
    col = NewsCollector(
        archive=HtmlArchive(tmp_path / "arc"), max_run_s=600.0, monotonic=lambda: next(ticks)
    )
    try:
        res = col.collect(ctx, since=None, until=_utc(2026, 12, 14, 18, 0))
        assert res.total == 0
        assert fetched_feeds == ["a"]
    finally:
        http.close()


def test_cached_tagger_reuses_compiled_instance():
    aliases = [Alias("AAPL", "Apple", needs_cue=True), Alias("MSFT", "Microsoft")]
    t1 = cached_tagger(aliases, ["earnings", "shares"])
    t2 = cached_tagger(aliases, ["earnings", "shares"])
    t3 = cached_tagger([Alias("NVDA", "Nvidia")], ["earnings", "shares"])
    assert t1 is t2
    assert t3 is not t1


def test_prune_archive_removes_old_folders(tmp_path):
    old_dir = tmp_path / "2026" / "11" / "01"
    edge_dir = tmp_path / "2026" / "12" / "01"
    recent_dir = tmp_path / "2026" / "12" / "14"
    for d in (old_dir, edge_dir, recent_dir):
        d.mkdir(parents=True)
        (d / "feed.jsonl.gz").write_bytes(b"gz")

    removed = prune_archive(tmp_path, date(2026, 12, 15), retention_days=14)
    assert removed == 1
    assert not old_dir.exists()
    assert edge_dir.exists() and recent_dir.exists()


# ------------------------------------------------ 5. backup.py retries & timeout
def test_backup_connect_retry_autocommit_and_compose_timeout(settings, monkeypatch):
    seen_kw: list[dict] = []
    calls = 0

    def fake_connect(s, target="primary", dbname=None, **kw):
        nonlocal calls
        calls += 1
        seen_kw.append(kw)
        if calls == 1:
            raise psycopg.OperationalError("transient")
        return _DummyConn()

    monkeypatch.setattr(backup.dbconn, "connect", fake_connect)
    backup._connect_retry(
        settings, "backup", "postgres", autocommit=True, retries=2, sleep=lambda _: None
    )
    assert calls == 2
    assert seen_kw == [{"autocommit": True}, {"autocommit": True}]

    sub_captured: dict = {}

    def fake_run(args, **kw):
        sub_captured["args"] = args
        sub_captured.update(kw)
        return SimpleNamespace(returncode=0, stderr=b"")

    monkeypatch.setattr(backup.subprocess, "run", fake_run)
    monkeypatch.setattr(backup.sys, "platform", "win32")
    if not hasattr(subprocess, "CREATE_NO_WINDOW"):
        monkeypatch.setattr(subprocess, "CREATE_NO_WINDOW", 0x08000000, raising=False)
    backup._compose("db", "pg_dump")
    assert sub_captured["timeout"] == 1800
    assert sub_captured["creationflags"] == subprocess.CREATE_NO_WINDOW


def test_backup_restore_uses_connect_retry_for_all_connections(settings, tmp_path, monkeypatch):
    retry_calls: list[tuple] = []

    def fake_retry(s, target="primary", dbname=None, *, autocommit=False, **kw):
        retry_calls.append((target, dbname, autocommit))
        sys_id = 111 if target == "primary" else 222
        return _DummyConn(lambda *a, **k: SimpleNamespace(fetchone=lambda: (sys_id,)))

    monkeypatch.setattr(backup, "_connect_retry", fake_retry)
    ok_proc = SimpleNamespace(returncode=0, stderr=b"")
    monkeypatch.setattr(backup, "_compose", lambda *a, **k: ok_proc)
    dump_file = tmp_path / "qt.dump"
    dump_file.write_bytes(b"dump")

    backup.restore(settings, dump_file, "qt_backup")
    assert retry_calls == [
        ("primary", "postgres", True),
        ("backup", "postgres", True),
        ("backup", "qt_backup", True),
        ("backup", "qt_backup", True),
    ]


# ------------------------------------------------ 6. http.py leaks & Cloudflare statuses
def test_http_cloudflare_statuses_and_cookie_clearing_and_error_wrapping(settings):
    assert {523, 525, 526, 530} <= RETRY_STATUSES

    responses = [
        httpx.Response(523),
        httpx.Response(200, text="ok", headers={"Set-Cookie": "sid=abc123; Path=/"}),
    ]

    def handler(req: httpx.Request) -> httpx.Response:
        return responses.pop(0)

    http = HttpClient(
        settings.config.collect.http, transport=httpx.MockTransport(handler), sleep=lambda _: None
    )
    try:
        r = http.get("https://cf.example/test")
        assert r.text == "ok"
        assert len(http._client.cookies) == 0

        def bad_handler(req: httpx.Request) -> httpx.Response:
            raise httpx.TooManyRedirects("loop")

        http2 = HttpClient(
            settings.config.collect.http,
            transport=httpx.MockTransport(bad_handler),
            sleep=lambda _: None,
        )
        try:
            with pytest.raises(HttpError, match="TooManyRedirects"):
                http2.get("https://loop.example/x")
            with pytest.raises(HttpError, match="InvalidURL"):
                http2.get("http://exa mple.com:badport/")
        finally:
            http2.close()
    finally:
        http.close()


def test_rate_limiter_prunes_stale_entries():
    now = [100.0]
    rl = HostRateLimiter({"default": 10.0}, clock=lambda: now[0], sleep=lambda _: None)
    for i in range(510):
        rl._next[f"old-{i}.example"] = 50.0
    rl._next["active.example"] = 120.0
    rl.wait("new.example")
    assert "active.example" in rl._next
    assert "new.example" in rl._next
    assert len(rl._next) == 2


# ------------------------------------------------ 7. alpaca.py pagination cap
def test_alpaca_pagination_detects_repeated_token_and_cap(settings):
    def make_alpaca(pages_iter):
        it = iter(pages_iter)
        http = HttpClient(
            settings.config.collect.http,
            transport=httpx.MockTransport(lambda r: httpx.Response(200, json=next(it))),
            sleep=lambda _: None,
        )
        return Alpaca(http, settings.config.collect.alpaca, "PKTEST123", "secret"), http

    api, http = make_alpaca([
        {"bars": {}, "next_page_token": "tok1"},
        {"bars": {}, "next_page_token": "tok1"},
    ])
    try:
        with pytest.raises(RuntimeError, match="repeated page_token"):
            api._paged("https://data.alpaca.markets/v2/stocks/bars", {})
    finally:
        http.close()

    api2, http2 = make_alpaca([{"bars": {}, "next_page_token": f"t{i}"} for i in range(10)])
    try:
        with pytest.raises(RuntimeError, match="exceeded 3 pages"):
            api2._paged("https://data.alpaca.markets/v2/stocks/bars", {}, max_pages=3)
    finally:
        http2.close()

    api3, http3 = make_alpaca([
        {"corporate_actions": {}, "next_page_token": "dup"},
        {"corporate_actions": {}, "next_page_token": "dup"},
    ])
    try:
        with pytest.raises(RuntimeError, match="repeated page_token"):
            api3.corporate_actions(["AAPL"], date(2026, 1, 1), date(2026, 1, 2))
    finally:
        http3.close()


# ------------------------------------------------ 8. alerts.py non-blocking win32 + _seen cap
def test_os_notify_win32_uses_popen_detached(monkeypatch):
    captured: dict = {}

    def fake_popen(args, **kwargs):
        captured["args"] = args
        captured.update(kwargs)
        return MagicMock()

    monkeypatch.setattr("qt.common.alerts.sys.platform", "win32")
    monkeypatch.setattr("qt.common.alerts.subprocess.Popen", fake_popen)
    if not hasattr(subprocess, "CREATE_NO_WINDOW"):
        monkeypatch.setattr(subprocess, "CREATE_NO_WINDOW", 0x08000000, raising=False)

    assert alerts.os_notify("title", "body") is True
    assert captured["creationflags"] == subprocess.CREATE_NO_WINDOW
    assert captured["stdout"] == subprocess.DEVNULL


def test_alerter_seen_is_capped(settings):
    t = [100.0]
    cfg = settings.config.app.alerts.model_copy(
        update={"enabled": False, "coalesce_window_s": 3600}
    )
    a = Alerter(cfg, topic=None, clock=lambda: t[0], max_seen=50)
    for i in range(80):
        t[0] += 1.0
        a.alert("info", f"ev-{i}", f"title-{i}")
    assert len(a._seen) == 50
    assert "ev-0" not in a._seen
    assert "ev-79" in a._seen


# ------------------------------------------------ 9. partial-cursor & failure-budget fixes
def test_corp_actions_mutates_cursor_in_place_per_batch(settings):
    s = _with_collect(settings, corp_actions={"symbols_per_request": 1})

    class FlakyAlpaca:
        def corporate_actions(self, syms, start, end, limit):
            if syms == ["AAA"]:
                return []
            raise RuntimeError("boom")

    syms = [("AAA",), ("B1",), ("B2",), ("B3",), ("B4",), ("B5",), ("B6",)]
    conn = _DummyConn(lambda sql_str, *a: SimpleNamespace(fetchall=lambda: syms, rowcount=0))
    cursor: dict = {}
    ctx = _ctx(s, conn, None, cursor=cursor)  # type: ignore[arg-type]
    col = CorpActionsCollector(
        clock=lambda: _utc(2026, 12, 14, 18, 0), alpaca=lambda _: FlakyAlpaca()
    )
    with pytest.raises(RuntimeError, match="6/7 corporate actions batches failed"):
        col.collect(ctx, since=None, until=_utc(2026, 12, 14, 18, 0))
    assert cursor["symbols_done"] == ["AAA"]


def test_successor_bars_mutates_cursor_in_place(settings):
    from qt.common.config import IdentityOverrideCfg, SuccessorCfg

    ov1 = IdentityOverrideCfg(
        security_key="SPX:OLD1:2016-01-01",
        note="test override 1",
        successor=SuccessorCfg(symbol="NEW1", start=date(2020, 1, 1), end=date(2020, 1, 5)),
    )
    ov2 = IdentityOverrideCfg(
        security_key="SPX:OLD2:2016-01-01",
        note="test override 2",
        successor=SuccessorCfg(symbol="NEW2", start=date(2020, 1, 1), end=date(2020, 1, 5)),
    )
    s = _with_collect(settings, identity_overrides=(ov1, ov2))

    class FlakyApi:
        def stock_bars(self, sym, start, end):
            if sym == "NEW1":
                return []
            raise RuntimeError("api down")

    conn = _DummyConn(lambda sql_str, params=(): SimpleNamespace(fetchone=lambda: (1,), rowcount=0))
    cursor: dict = {}
    ctx = _ctx(s, conn, None, cursor=cursor)  # type: ignore[arg-type]
    col = SuccessorBarsCollector(
        clock=lambda: _utc(2026, 12, 14, 18, 0), alpaca=lambda _: FlakyApi()
    )
    with pytest.raises(RuntimeError, match="api down"):
        col.collect(ctx, since=None, until=_utc(2026, 12, 14, 18, 0))
    assert "SPX:OLD1:2016-01-01" in cursor["done"]


def test_congress_live_slice_failure_budget_and_in_place_cursor(settings, monkeypatch):
    col = CongressCollector(clock=lambda: _utc(2026, 12, 14, 18, 0))
    bills = [
        {"congress": 119, "type": "hr", "number": str(i), "title": "Debt ceiling bill"}
        for i in range(1, 5)
    ]
    monkeypatch.setattr(col, "_pages", lambda ctx, path, field, *a, **k: iter([(0, bills)]))
    monkeypatch.setattr(
        col,
        "_actions",
        lambda ctx, b: (_ for _ in ()).throw(HttpError("500", status=500)),
    )

    cursor = {"live_since": "2026-12-13T18:00:00+00:00"}
    ctx = _ctx(settings, _DummyConn(), None, cursor=cursor)  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="4/4 congress live bills failed"):
        col.collect(ctx, since=None, until=_utc(2026, 12, 14, 18, 0))
    assert cursor["live_since"] == "2026-12-13T18:00:00+00:00"
    assert cursor["live_failed"] == 4


def test_polymarket_100pct_clob_outage_raises(settings):
    gamma_batch = [
        {
            "id": "m1",
            "question": "Will the Fed cut interest rates in March?",
            "slug": "fed-cut-march",
            "volumeNum": 500_000,
            "clobTokenIds": '["tok-yes", "tok-no"]',
            "outcomes": '["Yes", "No"]',
            "closed": False,
            "active": True,
        }
    ]

    def handler(req: httpx.Request) -> httpx.Response:
        if "gamma" in req.url.host:
            if req.url.params.get("closed") == "false":
                return httpx.Response(200, json=gamma_batch)
            return httpx.Response(200, json=[])
        return httpx.Response(503)

    http = HttpClient(
        settings.config.collect.http, transport=httpx.MockTransport(handler), sleep=lambda _: None
    )
    conn = _DummyConn()
    ctx = _ctx(settings, conn, http)
    try:
        with pytest.raises(RuntimeError, match="1/1 Polymarket CLOB fetches failed"):
            PolymarketCollector().collect(ctx, since=None, until=_utc(2026, 12, 14, 18, 0))
    finally:
        http.close()


def test_edgar_8k_stops_fetching_submissions_when_budget_exhausted(settings, tmp_path, monkeypatch):
    k = settings.config.collect.edgar.eight_k.model_copy(update={"max_filings_per_run": 1})
    s = _with_collect(settings, edgar={"cache_dir": str(tmp_path / "edgar"), "eight_k": k})
    sub_fetches: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        if "submissions" in req.url.path:
            sub_fetches.append(req.url.path)
            return httpx.Response(
                200,
                json={
                    "name": "Corp",
                    "filings": {
                        "recent": {
                            "accessionNumber": ["0001-26-000001"],
                            "form": ["8-K"],
                            "acceptanceDateTime": ["2026-11-01T12:00:00.000Z"],
                            "primaryDocument": ["doc.htm"],
                            "items": ["2.02"],
                        },
                        "files": [],
                    },
                },
            )
        return httpx.Response(200, text="<html><body><p>Earnings text here</p></body></html>")

    def fake_exec(sql_str, params=()):
        if "SELECT cik" in sql_str:
            rows = [("1", ["AAA"]), ("2", ["BBB"]), ("3", ["CCC"])]
            return SimpleNamespace(fetchall=lambda: rows)
        return []

    http = HttpClient(
        s.config.collect.http, transport=httpx.MockTransport(handler), sleep=lambda _: None
    )
    conn = _DummyConn(fake_exec)
    ctx = _ctx(s, conn, http)
    monkeypatch.setattr("qt.collect.edgar_8k.edgar_ua", lambda _s: "TestBot test@example.com")
    monkeypatch.setattr(
        "qt.collect.edgar_8k.insert_rows", lambda c, t, cols, rows: InsertStats(inserted=len(rows))
    )
    try:
        res = Edgar8kCollector(clock=lambda: _utc(2026, 12, 14, 18, 0)).collect(
            ctx, since=None, until=_utc(2026, 12, 14, 18, 0)
        )
        assert res.cursor["stored"] == 1
        assert sub_fetches == ["/submissions/CIK0000000001.json"]
    finally:
        http.close()
