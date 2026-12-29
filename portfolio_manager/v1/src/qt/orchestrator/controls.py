"""Dashboard maintenance toggles and scheduler command helpers.

Reads and writes ``pipeline_controls`` and ``pipeline_commands`` (migration 018).
All read helpers degrade gracefully (defaulting to enabled / no pending command) if
migration 018 has not been applied yet so existing tests and fresh DBs never crash.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

log = logging.getLogger("qt.orchestrator.controls")

CommandName = Literal["pause_all", "resume_all", "stop_scheduler"]
VALID_COMMANDS: frozenset[str] = frozenset({"pause_all", "resume_all", "stop_scheduler"})

# Canonical list of toggleable pipeline components (jobs + model slots).
MANAGED_COMPONENTS: tuple[str, ...] = (
    "news_loop",
    "fed_rss",
    "crypto_l2",
    "stock_daily",
    "crypto_daily",
    "congress_daily",
    "earnings_daily",
    "weekly",
    "features_daily",
    "labels_daily",
    "hmm_refit",
    "rules_daily",
    "exec_preopen",
    "exec_place",
    "exec_fills",
    "exec_sweep",
    "exec_crypto",
    "backup",
    "day_trader",
    "model:svm",
    "model:llm",
    "model:delta_mlp",
    "model:mlp",
    "model:cnn1",
    "model:cnn2",
    "model:transformer",
    "model:polymarket",
    "model:meta",
    "model:market_transformer",
)


@dataclass(frozen=True)
class ComponentControl:
    component: str
    enabled: bool
    reason: str | None
    updated_at: datetime | None


@dataclass(frozen=True)
class PipelineCommand:
    id: int
    command: str
    issued_at: datetime
    acknowledged_at: datetime | None


def _is_missing_table(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "undefinedtable" in type(exc).__name__.lower() or (
        "pipeline_controls" in msg and "does not exist" in msg
    ) or (
        "pipeline_commands" in msg and "does not exist" in msg
    )


def is_component_enabled(conn: Any, component: str) -> bool:
    """Return False if either ``__all__`` or ``component`` is disabled in ``pipeline_controls``."""
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT component, enabled
                FROM pipeline_controls
                WHERE component IN (%s, '__all__')
                """,
                (component,),
            )
            rows = cur.fetchall()
    except Exception as exc:
        if _is_missing_table(exc):
            conn.rollback()
            return True
        raise
    for _comp, enabled in rows:
        if not enabled:
            return False
    return True


def list_controls(conn: Any) -> list[ComponentControl]:
    """Return control rows for every managed component (plus ``__all__`` if set)."""
    stored: dict[str, tuple[bool, str | None, datetime | None]] = {}
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT component, enabled, reason, updated_at
                FROM pipeline_controls
                ORDER BY component
                """
            )
            for comp, enabled, reason, updated_at in cur.fetchall():
                stored[comp] = (bool(enabled), reason, updated_at)
    except Exception as exc:
        if _is_missing_table(exc):
            conn.rollback()
        else:
            raise

    ordered: list[str] = ["__all__", *MANAGED_COMPONENTS]
    extras = sorted(k for k in stored if k not in ordered)
    out: list[ComponentControl] = []
    for comp in (*ordered, *extras):
        if comp in stored:
            enabled, reason, updated_at = stored[comp]
            out.append(ComponentControl(comp, enabled, reason, updated_at))
        else:
            out.append(ComponentControl(comp, True, None, None))
    return out


def set_component_enabled(
    conn: Any,
    component: str,
    enabled: bool,
    reason: str | None = None,
) -> ComponentControl:
    """Upsert the enabled state of ``component`` in ``pipeline_controls``."""
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO pipeline_controls (component, enabled, reason, updated_at)
            VALUES (%s, %s, %s, now())
            ON CONFLICT (component)
            DO UPDATE SET enabled = EXCLUDED.enabled,
                          reason = EXCLUDED.reason,
                          updated_at = now()
            RETURNING component, enabled, reason, updated_at
            """,
            (component, enabled, reason),
        )
        row = cur.fetchone()
    conn.commit()
    log.info(
        "pipeline_control_updated",
        extra={"component": component, "enabled": enabled, "reason": reason},
    )
    return ComponentControl(row[0], bool(row[1]), row[2], row[3])


def issue_command(conn: Any, command: CommandName) -> PipelineCommand:
    """Enqueue a scheduler control command (and apply pause_all/resume_all state immediately)."""
    if command not in VALID_COMMANDS:
        raise ValueError(f"unsupported command: {command!r}")
    if command == "pause_all":
        set_component_enabled(conn, "__all__", False, reason="paused via dashboard")
    elif command == "resume_all":
        set_component_enabled(conn, "__all__", True, reason="resumed via dashboard")

    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO pipeline_commands (command)
            VALUES (%s)
            RETURNING id, command, issued_at, acknowledged_at
            """,
            (command,),
        )
        row = cur.fetchone()
    conn.commit()
    log.warning("pipeline_command_issued", extra={"command": command, "id": row[0]})
    return PipelineCommand(int(row[0]), row[1], row[2], row[3])


def poll_pending_command(conn: Any) -> PipelineCommand | None:
    """Return the oldest unacknowledged command, or None."""
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, command, issued_at, acknowledged_at
                FROM pipeline_commands
                WHERE acknowledged_at IS NULL
                ORDER BY issued_at ASC, id ASC
                LIMIT 1
                """
            )
            row = cur.fetchone()
    except Exception as exc:
        if _is_missing_table(exc):
            conn.rollback()
            return None
        raise
    if row is None:
        return None
    return PipelineCommand(int(row[0]), row[1], row[2], row[3])


def ack_command(conn: Any, command_id: int) -> None:
    """Mark a command as acknowledged."""
    with conn.cursor() as cur:
        cur.execute(
            "UPDATE pipeline_commands SET acknowledged_at = now() WHERE id = %s",
            (command_id,),
        )
    conn.commit()
