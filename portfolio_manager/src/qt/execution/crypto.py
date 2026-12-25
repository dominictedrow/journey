"""Crypto checker (D-067): while XNYS is closed, every few minutes re-check crypto stops and
cancel stale crypto entries. While XNYS is open, exec_fills already covers crypto."""

from __future__ import annotations

import logging
import time
from datetime import UTC, datetime, timedelta

from qt.common import alerts
from qt.common.calendar import ET, TradingCalendar
from qt.common.runs import run_context
from qt.execution import book as bk
from qt.execution import cycle
from qt.go_live.state import is_halted

log = logging.getLogger(__name__)


def exec_crypto(settings, connect, broker, now: datetime | None = None,
                sleep=time.sleep) -> str:  # fmt: skip
    cfg = settings.config
    now = now or datetime.now(UTC)
    if TradingCalendar(cfg.calendar).is_open_at(now):
        return "skipped"
    session, ec = now.astimezone(ET).date(), cfg.execution
    with run_context("exec_crypto", settings, connect) as run, connect() as conn:
        cycle._verify_broker(broker, settings)
        if is_halted(conn):
            log.warning("exec_crypto_skipped_halted", extra={"session": session.isoformat()})
            run.status = "halted"
            return run.status
        marks = bk.load_marks(conn)
        positions, qty = cycle._sync(conn, broker, cfg, session, run.run_id, marks)
        # crypto only: never arm or touch equity stops while the market is closed
        pos = {a: p for a, p in positions.items() if p.asset_class == "crypto"}
        cycle.arm_stops(conn, broker, cfg, session, pos, {a: qty[a] for a in pos if a in qty},
                        marks, run.run_id, sleep=sleep, now=now)
        open_orders = broker.open_orders()
        if not open_orders:
            return run.status
        assets = cycle._assets(conn)
        mine = {str(r[0]): r[1:] for r in conn.execute(
            "SELECT alpaca_id, asset_id, kind, side FROM orders "
            "WHERE alpaca_id IS NOT NULL AND ("
            "status <> ALL(%s) OR submitted_at >= now() - interval '7 days')",
            (list(cycle._FINAL),),
        )}
        old = now - timedelta(hours=ec.crypto_entry_cancel_hours)
        ids = []
        for o in open_orders:
            hit = mine.get(str(o["id"]))
            if hit and hit[1] != "stop" and hit[2] == "buy" and assets[hit[0]][1] == "crypto" \
                    and cycle._ts(o["submitted_at"]) <= old:
                ids.append(str(o["id"]))
        for oid in ids:
            broker.cancel(oid)
        if ids:
            cycle._await_cancel(broker, ids, sleep, ec.cancel_wait_tries, ec.cancel_wait_pause_sec)
            cycle.apply_fills(conn, broker, cfg, session, run.run_id, marks)  # raced the cancel
        return run.status


def crypto_watchdog(connect, cal: TradingCalendar, minutes: int,
                    now: datetime | None = None) -> bool:
    """True (and a critical alert) when XNYS is closed and exec_crypto has no ok run in the
    last ``minutes``."""
    now = now or datetime.now(UTC)
    if cal.is_open_at(now):
        return False
    d = now.astimezone(ET).date()
    if not (cal.is_session(d) and cal.session_close(d) <= now):
        d = cal.previous_session(d)
    if now - cal.session_close(d) < timedelta(minutes=minutes):
        return False  # exec_crypto writes no runs while XNYS is open; give it one window
    with connect() as conn:
        ok = conn.execute(
            "SELECT 1 FROM runs WHERE stage = 'exec_crypto' AND status = 'ok' "
            "AND started_at >= %s LIMIT 1", (now - timedelta(minutes=minutes),)).fetchone()
    if ok is None:
        alerts.alert("critical", "exec_crypto_missed", "exec_crypto missed",
                     f"exec_crypto has not finished ok in the last {minutes} min")  # fmt: skip
    return ok is None
