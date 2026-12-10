"""Database & state helpers for the FastAPI dashboard backend."""

from __future__ import annotations

import math
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from typing import Any

from fastapi import Request

from qt.common.config import Settings


@dataclass
class DashboardState:
    settings: Settings
    connect: Callable[[], AbstractContextManager[Any]]


def get_state(request: Request) -> DashboardState:
    return request.app.state.dashboard


def to_float(v: Any, default: float = 0.0) -> float:
    if v is None:
        return default
    try:
        val = float(v) if not isinstance(v, Decimal) else float(v)
    except (TypeError, ValueError):
        return default
    return val if math.isfinite(val) else default


def to_iso(v: Any) -> str | None:
    if v is None:
        return None
    if isinstance(v, (datetime, date)):
        return v.isoformat()
    return str(v)


def role_label(tier: Any, asset_class: str | None) -> str:
    """Human-readable portfolio role from DB tier / asset_class."""
    t = str(tier or "").strip().lower()
    ac = str(asset_class or "").strip().lower()
    if t in ("1", "tier1", "core", "t1"):
        return "Core (Tier 1)"
    if t in ("2", "tier2", "swing", "t2"):
        return "Swing (Tier 2)"
    if t in ("3", "tier3", "tactical", "t3", "crypto"):
        return "Tactical (Tier 3)"
    if ac == "crypto":
        return "Crypto Sleeve"
    if ac == "etf":
        return "ETF Hedge / Core"
    return t.title() if t else "Unassigned"
