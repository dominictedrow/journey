"""WebSocket live log stream (/ws/logs) tailing logs/qt_YYYYMMDD.jsonl."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from qt.common.paths import repo_path

router = APIRouter()

_BACKLOG_READ_BYTES = 262_144  # 256 KB tail read on connect to avoid blocking the event loop


def _latest_log_file(log_dir: Path) -> Path | None:
    if not log_dir.exists():
        return None
    files = sorted(log_dir.glob("qt_*.jsonl"))
    return files[-1] if files else None


def _parse_line(line: str) -> dict[str, Any] | None:
    s = line.strip()
    if not s:
        return None
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else {"msg": str(obj), "level": "INFO"}
    except json.JSONDecodeError:
        return {"msg": s, "level": "INFO"}


def _read_complete_lines(path: Path, offset: int) -> tuple[list[dict[str, Any]], int]:
    """Read only complete newline-terminated lines from ``offset`` onward."""
    try:
        size = path.stat().st_size
    except OSError:
        return [], offset
    if size < offset:
        offset = 0
    if size == offset:
        return [], offset
    try:
        with path.open("rb") as fh:
            fh.seek(offset)
            chunk = fh.read()
    except OSError:
        return [], offset

    last_nl = chunk.rfind(b"\n")
    if last_nl == -1:
        # Writer is mid-line; wait until newline lands
        return [], offset

    complete = chunk[: last_nl + 1]
    new_offset = offset + len(complete)
    lines = complete.decode("utf-8", errors="replace").splitlines()
    batch = [rec for ln in lines if (rec := _parse_line(ln)) is not None]
    return batch, new_offset


def _read_tail_backlog(path: Path, tail_n: int) -> tuple[list[dict[str, Any]], int]:
    try:
        size = path.stat().st_size
        start = max(0, size - _BACKLOG_READ_BYTES)
        with path.open("rb") as fh:
            fh.seek(start)
            raw = fh.read()
    except OSError:
        return [], 0

    last_nl = raw.rfind(b"\n")
    if last_nl == -1:
        return [], start
    complete = raw[: last_nl + 1]
    # If we started mid-file, drop the first partial line
    if start > 0:
        first_nl = complete.find(b"\n")
        if first_nl != -1:
            complete = complete[first_nl + 1 :]
    lines = complete.decode("utf-8", errors="replace").splitlines()[-tail_n:]
    batch = [rec for ln in lines if (rec := _parse_line(ln)) is not None]
    return batch, start + last_nl + 1


@router.websocket("/ws/logs")
async def ws_logs(websocket: WebSocket) -> None:
    await websocket.accept()
    st = websocket.app.state.dashboard
    dc = st.settings.config.dashboard
    log_dir = repo_path(st.settings.config.app.logging.dir)
    poll_s = dc.ws_poll_ms / 1000.0
    tail_n = dc.log_tail_lines

    current_file = _latest_log_file(log_dir)
    offset = 0

    try:
        if current_file is not None and current_file.exists():
            batch, offset = await asyncio.to_thread(_read_tail_backlog, current_file, tail_n)
            await websocket.send_json({"type": "backlog", "entries": batch})
        else:
            await websocket.send_json({"type": "backlog", "entries": []})

        while True:
            await asyncio.sleep(poll_s)
            latest = _latest_log_file(log_dir)
            if latest is None:
                continue

            if current_file is not None and latest != current_file:
                # Drain any final lines from the previous UTC day's log before rolling over
                tail_batch, _ = await asyncio.to_thread(_read_complete_lines, current_file, offset)
                if tail_batch:
                    await websocket.send_json({"type": "append", "entries": tail_batch})
                current_file = latest
                offset = 0
            elif current_file is None:
                current_file = latest
                offset = 0

            batch, offset = await asyncio.to_thread(_read_complete_lines, current_file, offset)
            if batch:
                await websocket.send_json({"type": "append", "entries": batch})
    except WebSocketDisconnect:
        return
    except Exception:
        return
