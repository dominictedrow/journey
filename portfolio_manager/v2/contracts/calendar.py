"""XNYS trading-day calendar helpers for strict purge/embargo and holiday-aware exit logic."""

from __future__ import annotations

from functools import lru_cache

import exchange_calendars as xcals
import pandas as pd


@lru_cache(maxsize=1)
def get_xnys() -> xcals.ExchangeCalendar:
    return xcals.get_calendar("XNYS")


def count_xnys_sessions_between(
    start_utc: pd.Timestamp,
    end_utc: pd.Timestamp,
) -> int:
    """Count strict XNYS trading sessions strictly after start_utc's session up to end_utc's date.

    Specifically: if a label starts on session ``s_0`` and spans ``N`` trading days, its label
    window includes sessions ``s_1 .. s_N``; the earliest leak-free subsequent session is strictly
    AFTER ``s_N`` (so at least ``N`` XNYS sessions occur strictly between ``start_utc`` and ``end_utc``,
    or ``end_date > s_N``).
    """
    if end_utc <= start_utc:
        return 0
    cal = get_xnys()
    s_day = start_utc.tz_convert("America/New_York").normalize().tz_localize(None)
    e_day = end_utc.tz_convert("America/New_York").normalize().tz_localize(None)
    if e_day <= s_day:
        return 0
    sessions = cal.sessions_in_range(s_day, e_day)
    # Exclude start_day itself and end_day itself so N trading days of label (s_1..s_N) are strictly before end_day
    strict = sessions[(sessions > s_day) & (sessions < e_day)]
    # If start_utc is after market close and end_utc is on a trading day, counting sessions in (s_day, e_day]
    # minus 1 (for end_day) gives exact strict intervening sessions; if end_day is a trading session and
    # label_end_day <= strict[-1], then len(strict) >= N guarantees s_N < e_day.
    return int(len(strict))


def add_xnys_sessions(ts_utc: pd.Timestamp, n_sessions: int) -> pd.Timestamp:
    """Advance a UTC timestamp by exactly ``n_sessions`` XNYS trading sessions (UTC)."""
    cal = get_xnys()
    ny_day = ts_utc.tz_convert("America/New_York").normalize().tz_localize(None)
    all_sessions = cal.sessions
    pos = int(all_sessions.searchsorted(ny_day, side="right"))
    target_idx = min(pos + max(n_sessions, 0) - 1, len(all_sessions) - 1) if n_sessions > 0 else max(pos - 1, 0)
    target_session = all_sessions[target_idx]
    close_utc = cal.session_close(target_session).tz_convert("UTC")
    return pd.Timestamp(close_utc)


def subtract_xnys_sessions(ts_utc: pd.Timestamp, n_sessions: int) -> pd.Timestamp:
    """Step backward by ``n_sessions`` full XNYS trading sessions from a UTC timestamp."""
    cal = get_xnys()
    ny_day = ts_utc.tz_convert("America/New_York").normalize().tz_localize(None)
    all_sessions = cal.sessions
    pos = int(all_sessions.searchsorted(ny_day, side="left"))
    target_idx = max(pos - max(n_sessions, 0) - 1, 0)
    target_session = all_sessions[target_idx]
    close_utc = cal.session_close(target_session).tz_convert("UTC")
    return pd.Timestamp(close_utc)
