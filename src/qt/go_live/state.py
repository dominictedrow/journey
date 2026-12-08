"""Event-sourced kill-switch and live-activation state on append-only ``risk_events`` (D-091)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

import psycopg
from psycopg.types.json import Jsonb

KILL_TRIGGERED = "kill_switch_triggered"
KILL_RESUMED = "kill_switch_resumed"
LIVE_ENABLED = "live_enabled"
LIVE_DISABLED = "live_disabled"


@dataclass(frozen=True)
class HaltStatus:
    halted: bool
    reason: str | None = None
    at: datetime | None = None
    event_id: int | None = None
    details: dict[str, Any] | None = None


@dataclass(frozen=True)
class LiveStatus:
    enabled: bool
    broker: str | None = None
    capital_usd: float | None = None
    at: datetime | None = None
    overridden: bool = False
    event_id: int | None = None


def halt_status(conn: psycopg.Connection) -> HaltStatus:
    row = conn.execute(
        "SELECT id, ts, type, details FROM risk_events "
        "WHERE type IN (%s, %s) ORDER BY id DESC LIMIT 1",
        (KILL_TRIGGERED, KILL_RESUMED),
    ).fetchone()
    if row is None:
        return HaltStatus(halted=False)
    eid, ts, kind, details = row
    d = dict(details or {})
    return HaltStatus(
        halted=(kind == KILL_TRIGGERED),
        reason=d.get("reason"),
        at=ts,
        event_id=int(eid),
        details=d,
    )


def is_halted(conn: psycopg.Connection) -> bool:
    return halt_status(conn).halted


def record_halt(
    conn: psycopg.Connection,
    *,
    reason: str,
    profile: str,
    canceled: int = 0,
    flattened: int = 0,
    run_id: str | None = None,
) -> int:
    details = {
        "reason": reason,
        "profile": profile,
        "canceled_orders": int(canceled),
        "flattened_positions": int(flattened),
    }
    row = conn.execute(
        "INSERT INTO risk_events (type, details, run_id) VALUES (%s, %s, %s) RETURNING id",
        (KILL_TRIGGERED, Jsonb(details), run_id),
    ).fetchone()
    return int(row[0])


def record_resume(
    conn: psycopg.Connection,
    *,
    reason: str,
    profile: str,
    run_id: str | None = None,
) -> int:
    details = {"reason": reason, "profile": profile}
    row = conn.execute(
        "INSERT INTO risk_events (type, details, run_id) VALUES (%s, %s, %s) RETURNING id",
        (KILL_RESUMED, Jsonb(details), run_id),
    ).fetchone()
    return int(row[0])


def live_status(conn: psycopg.Connection) -> LiveStatus:
    row = conn.execute(
        "SELECT id, ts, type, details FROM risk_events "
        "WHERE type IN (%s, %s) ORDER BY id DESC LIMIT 1",
        (LIVE_ENABLED, LIVE_DISABLED),
    ).fetchone()
    if row is None:
        return LiveStatus(enabled=False)
    eid, ts, kind, details = row
    d = dict(details or {})
    if kind != LIVE_ENABLED:
        return LiveStatus(enabled=False, at=ts, event_id=int(eid))
    return LiveStatus(
        enabled=True,
        broker=d.get("broker"),
        capital_usd=float(d["capital_usd"]) if d.get("capital_usd") is not None else None,
        at=ts,
        overridden=bool(d.get("gate_overridden", False)),
        event_id=int(eid),
    )


def record_live_enable(
    conn: psycopg.Connection,
    *,
    broker: str,
    capital_usd: float,
    gate_passed: bool,
    override_reason: str | None = None,
) -> int:
    details = {
        "broker": broker,
        "capital_usd": float(capital_usd),
        "gate_passed": bool(gate_passed),
        "gate_overridden": bool(not gate_passed),
        "override_reason": override_reason,
    }
    row = conn.execute(
        "INSERT INTO risk_events (type, details) VALUES (%s, %s) RETURNING id",
        (LIVE_ENABLED, Jsonb(details)),
    ).fetchone()
    return int(row[0])


def record_live_disable(conn: psycopg.Connection, *, reason: str = "manual_disable") -> int:
    row = conn.execute(
        "INSERT INTO risk_events (type, details) VALUES (%s, %s) RETURNING id",
        (LIVE_DISABLED, Jsonb({"reason": reason})),
    ).fetchone()
    return int(row[0])
