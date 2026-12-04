"""Phase 9 vote models package and live slot runner registry (D-083, D-085)."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime

import psycopg

from qt.common.config import Settings

# Signature: runner(conn, settings, model_name, version, run_id, asof) -> int (rows written)
VoteRunner = Callable[[psycopg.Connection, Settings, str, int, str, datetime], int]

_RUNNERS: dict[str, VoteRunner] = {}


def register_vote_runner(slot: str, fn: VoteRunner) -> None:
    """Register the live ``score_day`` runner for one of the 5 vote slots."""
    _RUNNERS[slot] = fn


def get_vote_runner(slot: str) -> VoteRunner | None:
    return _RUNNERS.get(slot)


def score_vote_slot(
    conn: psycopg.Connection,
    settings: Settings,
    slot: str,
    model: str,
    version: int,
    run_id: str,
    asof: datetime,
) -> int:
    """Dispatch a non-stub active vote slot to its registered live runner."""
    runner = _RUNNERS.get(slot)
    if runner is None:
        # Lazy-load standard Phase 9 vote job runners if present.
        try:
            from qt.models.votes import job as _job  # noqa: F401
        except ImportError:
            pass
        runner = _RUNNERS.get(slot)
    if runner is None:
        raise NotImplementedError(
            f"vote slot {slot!r}: active model {model}@{version} has no runner yet"
        )
    return runner(conn, settings, model, version, run_id, asof)


def clear_vote_runners() -> None:
    """Test helper: clear registered runners."""
    _RUNNERS.clear()


__all__ = [
    "VoteRunner",
    "clear_vote_runners",
    "get_vote_runner",
    "register_vote_runner",
    "score_vote_slot",
]
