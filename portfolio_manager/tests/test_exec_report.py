"""Weekly slippage report (Phase 6 step 4a). Week ending Sunday 2026-03-08 (ISO 2026-W10)."""

from __future__ import annotations

import uuid
from datetime import UTC, date, datetime

import pytest

from qt.common import alerts
from qt.db.conn import connect as db_connect
from qt.execution import report

WEEK_END = date(2026, 3, 8)
IN_WEEK = datetime(2026, 3, 3, 15, 0, tzinfo=UTC)
BEFORE = datetime(2026, 3, 1, 4, 0, tzinfo=UTC)  # Sat 23:00 ET, last week


@pytest.fixture
def rep(settings, db, db_conn, tmp_path, monkeypatch):
    monkeypatch.setattr(report, "repo_path", lambda rel: tmp_path / rel)
    got = []
    monkeypatch.setattr(alerts, "alert", lambda sev, ev, t, b="": got.append((sev, ev)) or True)
    conn = db_conn
    ids: dict[str, int] = {}

    def order(ticker, cls, kind, slip, arr=None, filled=True, at=IN_WEEK, accepted=True,
              partial=False):
        if ticker not in ids:
            ids[ticker] = conn.execute(
                "INSERT INTO assets (ticker, asset_class) VALUES (%s, %s) RETURNING asset_id",
                (ticker, cls)).fetchone()[0]  # fmt: skip
        conn.execute(
            "INSERT INTO orders (alpaca_id, asset_id, side, qty, submitted_at, status, kind, "
            "filled_at, slippage_bps, slippage_arrival_bps, client_order_id, filled_qty) "
            "VALUES (%s, %s, 'buy', 1, %s, %s, %s, %s, %s, %s, %s, %s)",
            (str(uuid.uuid4()) if accepted else None, ids[ticker], at,
             "filled" if filled else "accepted", kind, at if filled else None, slip, arr,
             str(uuid.uuid4()), 1 if filled else 0.5 if partial else 0))  # fmt: skip

    class R:
        pass

    r = R()
    r.alerts, r.order, r.conn, r.tmp = got, order, conn, tmp_path
    r.run = lambda: report.write_slippage_report(
        settings, lambda: db_connect(settings, "primary", db), WEEK_END)
    r.settings, r.db = settings, db
    return r


@pytest.mark.db
def test_tables_worst_recon_and_alert(rep):
    for i, s in enumerate((10, 20, 30, 40, 50)):  # mean 30 vs modeled 10 -> alert
        rep.order(f"E{i}", "equity", "entry", s, arr=s / 2)
    rep.order("EU", "equity", "entry", None, filled=False)  # submitted, never filled
    rep.order("EJ", "equity", "entry", None, filled=False, accepted=False)  # rejected: excluded
    rep.order("OLD", "equity", "entry", 999, at=BEFORE)  # outside the week
    rep.order("EX", "equity", "stop", 5)
    for i in range(2):  # crypto: huge slippage but < min_fills
        rep.order(f"C{i}", "crypto", "exit", 100)
    for i in range(5):  # etf: 12 bps vs 10 modeled -> excess 2, no alert
        rep.order(f"F{i}", "etf", "entry", 12)
    rep.conn.execute("INSERT INTO risk_events (ts, type) VALUES (%s, 'reconcile_diff')", (IN_WEEK,))
    rep.conn.execute("INSERT INTO risk_events (ts, type) VALUES (%s, 'reconcile_diff')", (BEFORE,))
    rep.conn.execute("INSERT INTO risk_events (ts, type) VALUES (%s, 'other')", (IN_WEEK,))

    path = rep.run()
    assert path == rep.tmp / "reports/slippage/2026-W10.md"
    txt = path.read_text(encoding="utf-8")
    assert "\r" not in txt
    assert "| equity | entry | 6 | 83% | 30.0 | 46.0 | 15.0 | 23.0 | 10.0 |" in txt
    assert "| crypto | exit | 2 | 100% | 100.0 | 100.0 |" in txt
    assert "Entry fill rate: 91% (11 entries)" in txt  # 10 of 11
    assert "Stop orders filled: 1" in txt
    order_ = [txt.index(f"| C{i} ") for i in range(2)] + [txt.index("| E4 "), txt.index("| E3 ")]
    assert order_ == sorted(order_)  # worst first: 100, 100, 50, 40
    assert "1 reconcile_diff event(s)" in txt
    assert rep.alerts == [("warn", "slippage_high")]  # equity only


@pytest.mark.db
def test_partial_fill_then_cancelled_counts_as_filled(rep):
    rep.order("P", "equity", "entry", 30, filled=False, partial=True)  # 0.5 filled, cancelled
    rep.order("U", "equity", "entry", None, filled=False)
    txt = rep.run().read_text(encoding="utf-8")
    assert "| equity | entry | 2 | 50% | 30.0 |" in txt and "No fills this week." not in txt


@pytest.mark.db
def test_no_alert_below_min_fills_or_threshold(rep):
    for i in range(4):  # 4 < min_fills 5
        rep.order(f"E{i}", "equity", "entry", 80)
    for i in range(5):  # excess 20 - 10 = 10, not > 10
        rep.order(f"F{i}", "etf", "entry", 20)
    rep.run()
    assert rep.alerts == []


@pytest.mark.db
def test_empty_week_writes_file(rep):
    txt = rep.run().read_text(encoding="utf-8")
    assert "No fills this week." in txt and "0 reconcile_diff event(s)" in txt
    assert rep.alerts == []


@pytest.mark.db
def test_slippage_weekly_job(rep):
    now = datetime(2026, 3, 8, 23, 0, tzinfo=UTC)  # Sunday 18:00 ET
    connect = lambda: db_connect(rep.settings, "primary", rep.db)  # noqa: E731
    assert report.slippage_weekly(rep.settings, connect, now=now) == "ok"
    assert (rep.tmp / "reports/slippage/2026-W10.md").exists()
