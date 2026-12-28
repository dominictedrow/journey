"""UTC storage + America/New_York XNYS session & flat-by-close calendar helpers."""

from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta
from functools import lru_cache
from zoneinfo import ZoneInfo

import exchange_calendars as xcals
import pandas as pd

ET = ZoneInfo("America/New_York")


@lru_cache(maxsize=4)
def _get_cached_xcal(exchange: str) -> xcals.ExchangeCalendar:
    return xcals.get_calendar(exchange)


def _parse_hhmm(hhmm: str) -> time:
    parts = [int(x) for x in hhmm.split(":")]
    return time(parts[0], parts[1], parts[2] if len(parts) > 2 else 0)


class IntradaySessionCalendar:
    """XNYS-backed 1-minute RTH decision clock with early-close (13:00 -> 12:55 ET) awareness."""

    def __init__(
        self,
        exchange: str = "XNYS",
        flat_by_et: str = "15:55",
        early_flat_by_et: str = "12:55",
        moc_cutoff_et: str = "15:50",
    ) -> None:
        self.cal = _get_cached_xcal(exchange)
        self.flat_by_time = _parse_hhmm(flat_by_et)
        self.early_flat_by_time = _parse_hhmm(early_flat_by_et)
        self.moc_cutoff_time = _parse_hhmm(moc_cutoff_et)

    def is_session(self, d: date) -> bool:
        ts = pd.Timestamp(d)
        return bool(self.cal.is_session(ts))

    def session_open_close_utc(self, d: date) -> tuple[datetime, datetime]:
        ts = pd.Timestamp(d)
        if not self.cal.is_session(ts):
            raise ValueError(f"{d} is not an XNYS trading session")
        open_ts = self.cal.session_open(ts).to_pydatetime().astimezone(UTC)
        close_ts = self.cal.session_close(ts).to_pydatetime().astimezone(UTC)
        return open_ts, close_ts

    def is_early_close(self, d: date) -> bool:
        _, close_utc = self.session_open_close_utc(d)
        close_et = close_utc.astimezone(ET)
        return close_et.hour < 16

    def flat_by_utc(self, d: date) -> datetime:
        """Hard flat-by-close deadline in UTC (15:55 ET normal, 12:55 ET early-close)."""
        _, close_utc = self.session_open_close_utc(d)
        close_et = close_utc.astimezone(ET)
        target_t = self.early_flat_by_time if close_et.hour < 16 else self.flat_by_time
        dt_et = datetime.combine(d, target_t, tzinfo=ET)
        return dt_et.astimezone(UTC)

    def moc_cutoff_utc(self, d: date) -> datetime:
        _, close_utc = self.session_open_close_utc(d)
        close_et = close_utc.astimezone(ET)
        if close_et.hour < 16:
            return (close_et - timedelta(minutes=10)).astimezone(UTC)
        return datetime.combine(d, self.moc_cutoff_time, tzinfo=ET).astimezone(UTC)

    def session_1m_closes_utc(self, d: date) -> list[datetime]:
        """All 1-minute physical candle close timestamps in UTC (09:31..16:00 ET or 13:00 ET)."""
        open_utc, close_utc = self.session_open_close_utc(d)
        cur = open_utc + timedelta(minutes=1)
        out: list[datetime] = []
        while cur <= close_utc:
            out.append(cur)
            cur += timedelta(minutes=1)
        return out

    def minutes_to_flat(self, ts_utc: datetime) -> float:
        ts_et = ts_utc.astimezone(ET)
        d = ts_et.date()
        if not self.is_session(d):
            return 0.0
        fb_utc = self.flat_by_utc(d)
        return max(0.0, (fb_utc - ts_utc.astimezone(UTC)).total_seconds() / 60.0)
