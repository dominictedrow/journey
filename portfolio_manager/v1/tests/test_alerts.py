import logging
import subprocess
import threading

import httpx
import pytest

from qt.common import alerts
from qt.common import logging as qtlog
from qt.common.alerts import Alerter


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


@pytest.fixture
def cfg(settings):
    return settings.config.app.alerts.model_copy(update={"enabled": True})


def make(cfg, status=200, raise_exc=None):
    posts, notes, sunk = [], [], []

    def post(url, json, timeout):
        if raise_exc:
            raise raise_exc
        posts.append(json)
        return httpx.Response(status)

    def note(title, body):
        notes.append(title)
        return True

    clock = Clock()
    a = Alerter(
        cfg, "topic-x", http_post=post, os_notify=note, sink=lambda *r: sunk.append(r), clock=clock
    )
    return a, posts, notes, sunk, clock


def test_log_error_pushes_exactly_once(settings, cfg, tmp_path):
    a, posts, *_ = make(cfg)
    qtlog.setup(settings, log_dir=tmp_path, alerter=a, console=False)
    logging.getLogger("qt.unit").error("feed_failed: fred 500")
    logging.getLogger("qt.unit").warning("just_a_warning")
    assert len(posts) == 1
    assert posts[0]["priority"] == cfg.priority.critical
    assert "feed_failed" in posts[0]["title"] and posts[0]["topic"] == "topic-x"


def test_muted_library_error_is_logged_not_pushed(settings, cfg, tmp_path):
    a, posts, *_ = make(cfg)
    qtlog.setup(settings, log_dir=tmp_path, alerter=a, console=False)
    logging.getLogger("yfinance").error("$AABA: possibly delisted; no timezone found")
    logging.getLogger("yfinance").error("$WYND: possibly delisted; no timezone found")
    assert posts == []
    logged = "".join(p.read_text() for p in tmp_path.glob("*.jsonl"))
    assert "$AABA: possibly delisted" in logged


def test_mute_is_narrow(settings, cfg, tmp_path):
    a, posts, *_ = make(cfg.model_copy(update={"qt_only_loggers": False}))
    qtlog.setup(settings, log_dir=tmp_path, alerter=a, console=False)
    logging.getLogger("yfinance").error("$SPY: possibly delisted; no timezone found")
    logging.getLogger("qt.collect.yfinance").error("$AABA: other failure")
    logging.getLogger("other").error("$AABA: possibly delisted")
    assert len(posts) == 3


def test_qt_only_loggers_filters_third_party_error_but_not_critical(settings, cfg, tmp_path):
    a, posts, *_ = make(cfg.model_copy(update={"qt_only_loggers": True}))
    qtlog.setup(settings, log_dir=tmp_path, alerter=a, console=False)
    logging.getLogger("yfinance").error("third_party_err")
    logging.getLogger("urllib3").error("pool_err")
    assert posts == []
    logged = "".join(p.read_text() for p in tmp_path.glob("*.jsonl"))
    assert "third_party_err" in logged and "pool_err" in logged
    logging.getLogger("other").critical("third_party_crit")
    logging.getLogger("qt").error("root_qt_err")
    logging.getLogger("qt.unit").error("child_qt_err")
    assert len(posts) == 3


def test_alert_handler_stable_event_key_coalesces_dynamic_args(settings, cfg, tmp_path):
    a, posts, *_ = make(cfg)
    qtlog.setup(settings, log_dir=tmp_path, alerter=a, console=False)
    log = logging.getLogger("qt.unit")
    # Distinct feeds/collectors on line 1 must NOT coalesce into a single alert.
    log.error("feed_failed: %s\nstatus=%s", "fred", 500)
    log.error("feed_failed: %s\nstatus=%s", "sec", 500)
    assert len(posts) == 2

    # Same first line with different dynamic details on line 2+ MUST coalesce.
    log.error("feed_failed: %s\nstatus=%s", "fred", 502)
    assert len(posts) == 2

    for msg in ("first", "second"):
        try:
            raise ValueError(msg)
        except ValueError:
            log.error("run_failed: %s", msg, exc_info=True)
    assert len(posts) == 3

    # Non-string record.msg must not crash event key construction.
    log.error({"non_str_msg": 1})
    assert len(posts) == 4


def test_identical_alerts_coalesce_then_follow_up(cfg):
    a, posts, *_rest, clock = make(cfg)
    for _ in range(5):
        a.alert("critical", "e", "boom")
    assert len(posts) == 1
    clock.t += cfg.coalesce_window_s + 1
    a.alert("critical", "e", "boom")
    assert len(posts) == 2
    assert "+4 suppressed" in posts[1]["title"]


def test_same_event_varying_titles_coalesce(cfg):
    a, posts, *_rest, clock = make(cfg)
    a.alert("critical", "feed_err", "err at 10:01")
    a.alert("critical", "feed_err", "err at 10:02")
    assert len(posts) == 1
    clock.t += cfg.coalesce_window_s + 1
    a.alert("critical", "feed_err", "err at 11:02")
    assert len(posts) == 2
    assert "err at 11:02 (+1 suppressed)" in posts[1]["title"]


def test_flush_sends_pending_follow_ups(cfg):
    a, posts, *_ = make(cfg)
    a.alert("critical", "e", "boom")
    a.alert("critical", "e", "boom")
    a.flush()
    assert len(posts) == 2 and "x1 more" in posts[1]["title"]


def test_different_alerts_not_coalesced(cfg):
    a, posts, *_ = make(cfg)
    a.alert("info", "trade:SPY", "BUY SPY")
    a.alert("info", "trade:QQQ", "BUY QQQ")
    assert len(posts) == 2 and posts[0]["priority"] == cfg.priority.info


def test_deliver_releases_lock_before_http_post(cfg):
    lock_free_during_post: list[bool] = []
    alerter_ref: list[Alerter] = []

    def post(url, json, timeout):
        # Check from another thread so RLock reentrancy on the same thread doesn't mask holding it.
        acquired = []

        def probe():
            got = alerter_ref[0]._lock.acquire(blocking=False)
            if got:
                alerter_ref[0]._lock.release()
            acquired.append(got)

        t = threading.Thread(target=probe)
        t.start()
        t.join(timeout=2)
        lock_free_during_post.append(bool(acquired and acquired[0]))
        return httpx.Response(200)

    clock = Clock()
    a = Alerter(cfg, "topic-x", http_post=post, clock=clock)
    alerter_ref.append(a)
    a.alert("critical", "e", "first")
    a.alert("critical", "e", "suppressed")
    a.flush()
    assert lock_free_during_post == [True, True]


def test_os_notify_win32_passes_create_no_window(monkeypatch):
    captured: dict[str, object] = {}

    def fake_popen(*args, **kwargs):
        captured.update(kwargs)

    monkeypatch.setattr("qt.common.alerts.sys.platform", "win32")
    monkeypatch.setattr("qt.common.alerts.subprocess.Popen", fake_popen)
    if not hasattr(subprocess, "CREATE_NO_WINDOW"):
        monkeypatch.setattr(subprocess, "CREATE_NO_WINDOW", 0x08000000, raising=False)
    assert alerts.os_notify("title", "body") is True
    assert captured["creationflags"] == subprocess.CREATE_NO_WINDOW


@pytest.mark.parametrize("kw", [{"status": 500}, {"raise_exc": httpx.ConnectError("down")}])
def test_ntfy_down_falls_back_and_never_raises(cfg, kw):
    a, posts, notes, sunk, _ = make(cfg, **kw)
    assert a.alert("critical", "e", "boom") is False
    assert notes == ["boom"]
    assert sunk[-1][-1] is False  # recorded delivered=false


def test_disabled_sends_nothing_but_records(cfg):
    a, posts, notes, sunk, _ = make(cfg.model_copy(update={"enabled": False}))
    a.alert("critical", "e", "boom")
    assert posts == [] and notes == [] and len(sunk) == 1


def test_sink_failure_does_not_raise(cfg):
    a, posts, *_ = make(cfg)
    a.sink = lambda *r: 1 / 0
    assert a.alert("critical", "e", "boom") is True


def test_module_alert_without_install_is_safe():
    alerts.install(None)
    assert alerts.alert("info", "e", "t") is False
