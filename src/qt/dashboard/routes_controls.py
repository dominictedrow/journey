"""Maintenance control and scheduler command API routes."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from qt.dashboard.db import get_state, to_iso
from qt.orchestrator import controls

router = APIRouter(prefix="/api/controls", tags=["controls"])


class ToggleBody(BaseModel):
    enabled: bool
    reason: str | None = None


class CommandBody(BaseModel):
    command: controls.CommandName


@router.get("")
def list_controls(request: Request) -> dict:
    st = get_state(request)
    with st.connect() as conn:
        items = controls.list_controls(conn)
        pending = controls.poll_pending_command(conn)
    return {
        "controls": [
            {
                "component": c.component,
                "enabled": c.enabled,
                "reason": c.reason,
                "updated_at": to_iso(c.updated_at),
            }
            for c in items
        ],
        "paused_all": any(c.component == "__all__" and not c.enabled for c in items),
        "pending_command": (
            {
                "id": pending.id,
                "command": pending.command,
                "issued_at": to_iso(pending.issued_at),
            }
            if pending is not None
            else None
        ),
    }


@router.post("/command")
def send_command(body: CommandBody, request: Request) -> dict:
    st = get_state(request)
    try:
        with st.connect() as conn:
            cmd = controls.issue_command(conn, body.command)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "id": cmd.id,
        "command": cmd.command,
        "issued_at": to_iso(cmd.issued_at),
        "acknowledged_at": to_iso(cmd.acknowledged_at),
    }


@router.post("/{component:path}")
def set_control(component: str, body: ToggleBody, request: Request) -> dict:
    st = get_state(request)
    with st.connect() as conn:
        updated = controls.set_component_enabled(conn, component, body.enabled, body.reason)
    return {
        "component": updated.component,
        "enabled": updated.enabled,
        "reason": updated.reason,
        "updated_at": to_iso(updated.updated_at),
    }
