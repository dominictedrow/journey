"""Event clock (component doc 03 section 5.3): days to the next FOMC decision and CPI release, and
the next earnings-heavy week (Phase 3 step 4b, D-039).

Features are functions of a :class:`qt.features.market.MarketState` whose ``events`` field holds
an :class:`EventInputs`. Everything is cut at T inside the feature:

- FOMC / CPI: each year's schedule is its newest snapshot released by T
  (``qt.collect.calendars``), so a moved or cancelled date is seen only from when it was known.
  The next event is the first whose release instant (14:00 / 08:30 ET) is after T; days are
  calendar days from T's New York date.
- Earnings: the newest observation per (asset, quarter) released by T, PIT members at T, and only
  report dates up to ``T + earnings_visible_days`` (the backfill's horizon, so training and live
  see the same thing). Decision times are after the close, so the current week is the week of
  the next XNYS session.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from qt.common.config import MarketCfg
from qt.features import registry
from qt.features.inputs import ET
from qt.features.market import MarketState

G_EVENTS = "event_clock"
FOMC = "fomc_calendar"
CPI = "cpi_calendar"
EARNINGS = "earnings_calendar"

_EMPTY_MEMBERS: frozenset[int] = frozenset()


def _build_membership_index(
    membership: pd.DataFrame | None,
) -> tuple[np.ndarray, list[frozenset[int]]]:
    """Pre-index membership snapshots by sorted ``released_at`` ns for O(log K) PIT lookup."""
    if membership is None or membership.empty:
        return np.empty(0, dtype=np.int64), []
    rel_ns = pd.to_datetime(membership["released_at"], utc=True).dt.as_unit("ns").astype("int64")
    snap_ns = pd.to_datetime(membership["snapshot_at"], utc=True).dt.as_unit("ns").astype("int64")
    aids = membership["asset_id"].to_numpy()
    order = np.argsort(rel_ns.to_numpy(), kind="mergesort")
    r_arr = rel_ns.to_numpy()[order]
    s_arr = snap_ns.to_numpy()[order]
    a_arr = aids[order]

    by_snap: dict[int, set[int]] = {}
    max_snap = np.iinfo(np.int64).min
    out_ns: list[int] = []
    out_sets: list[frozenset[int]] = []
    n = len(r_arr)
    i = 0
    while i < n:
        cur_rel = int(r_arr[i])
        while i < n and int(r_arr[i]) == cur_rel:
            sn = int(s_arr[i])
            if sn > max_snap:
                max_snap = sn
            bucket = by_snap.setdefault(sn, set())
            aid = a_arr[i]
            if pd.notna(aid):
                bucket.add(int(aid))
            i += 1
        snap_set = frozenset(by_snap[max_snap])
        if not out_sets or snap_set != out_sets[-1]:
            out_ns.append(cur_rel)
            out_sets.append(snap_set)
    return np.asarray(out_ns, dtype=np.int64), out_sets


def _to_ordinal(d: Any) -> int:
    if d is None or pd.isna(d):
        return -1
    if isinstance(d, datetime):
        return d.date().toordinal()
    if isinstance(d, date):
        return d.toordinal()
    return pd.Timestamp(d).date().toordinal()


@dataclass
class EventInputs:
    fomc: pd.DataFrame  # inputs.load_schedules: year, dates, released_at
    cpi: pd.DataFrame
    earnings: pd.DataFrame | None = None  # inputs.load_earnings rows
    membership: pd.DataFrame | None = None  # inputs.load_membership rows
    _mem_rel_ns: np.ndarray = field(init=False, repr=False)
    _mem_sets: list[frozenset[int]] = field(init=False, repr=False)
    _earn_rel_ns: np.ndarray = field(init=False, repr=False)
    _earn_aid: np.ndarray = field(init=False, repr=False)
    _earn_qkey: np.ndarray = field(init=False, repr=False)
    _earn_rep_ord: np.ndarray = field(init=False, repr=False)
    _earn_cursor: int = field(default=0, init=False, repr=False)
    _earn_last_ns: int = field(default=-1, init=False, repr=False)
    _earn_latest: dict[tuple[int, Any], int] = field(default_factory=dict, init=False, repr=False)
    _earn_by_day: dict[int, dict[int, int]] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        self._mem_rel_ns, self._mem_sets = _build_membership_index(self.membership)
        if self.earnings is None or self.earnings.empty:
            self._earn_rel_ns = np.empty(0, dtype=np.int64)
            self._earn_aid = np.empty(0, dtype=np.int64)
            self._earn_qkey = np.empty(0, dtype=object)
            self._earn_rep_ord = np.empty(0, dtype=np.int64)
            return
        rel_ns = (
            pd.to_datetime(self.earnings["released_at"], utc=True)
            .dt.as_unit("ns")
            .astype("int64")
            .to_numpy()
        )
        order = np.argsort(rel_ns, kind="mergesort")
        self._earn_rel_ns = rel_ns[order]
        self._earn_aid = self.earnings["asset_id"].to_numpy(dtype=np.int64)[order]
        self._earn_qkey = self.earnings["quarter_key"].to_numpy()[order]
        raw_rep = self.earnings["report_date"].to_numpy()[order]
        self._earn_rep_ord = np.fromiter((_to_ordinal(d) for d in raw_rep), dtype=np.int64,
                                         count=len(raw_rep))  # fmt: skip

    def members_at_ns(self, asof_ns: int) -> frozenset[int]:
        i = int(np.searchsorted(self._mem_rel_ns, asof_ns, side="right")) - 1
        return self._mem_sets[i] if i >= 0 else _EMPTY_MEMBERS

    def earnings_by_day(self, asof_ns: int) -> dict[int, dict[int, int]]:
        """Return ``{report_date_ordinal: {asset_id: count}}`` as known at ``asof_ns``."""
        if asof_ns < self._earn_last_ns:
            self._earn_cursor = 0
            self._earn_latest.clear()
            self._earn_by_day.clear()
        end = int(np.searchsorted(self._earn_rel_ns, asof_ns, side="right"))
        if end > self._earn_cursor:
            latest = self._earn_latest
            by_day = self._earn_by_day
            aids = self._earn_aid
            qkeys = self._earn_qkey
            reps = self._earn_rep_ord
            for i in range(self._earn_cursor, end):
                aid = int(aids[i])
                key = (aid, qkeys[i])
                new_ord = int(reps[i])
                old_ord = latest.get(key)
                if old_ord is not None and old_ord >= 0:
                    day_map = by_day.get(old_ord)
                    if day_map is not None:
                        cnt = day_map.get(aid, 0) - 1
                        if cnt <= 0:
                            day_map.pop(aid, None)
                            if not day_map:
                                by_day.pop(old_ord, None)
                        else:
                            day_map[aid] = cnt
                latest[key] = new_ord
                if new_ord >= 0:
                    day_map = by_day.setdefault(new_ord, {})
                    day_map[aid] = day_map.get(aid, 0) + 1
            self._earn_cursor = end
        self._earn_last_ns = asof_ns
        return self._earn_by_day


def schedule_at(df: pd.DataFrame | None, asof: pd.Timestamp) -> list[date]:
    """Union of each year's newest snapshot released by ``asof``."""
    if df is None or df.empty:
        return []
    k = df[df["released_at"] <= asof].sort_values("released_at", kind="stable")
    out: set[date] = set()
    for ds in k.groupby("year", sort=False)["dates"].last():
        out.update(ds)
    return sorted(out)


def _at_et(d: date, hhmm: str) -> pd.Timestamp:
    h, m = (int(x) for x in hhmm.split(":")[:2])
    return pd.Timestamp(datetime(d.year, d.month, d.day, h, m, tzinfo=ET))


def days_to_next(m: MarketState, df: pd.DataFrame | None, hhmm: str) -> float:
    today = m.asof.tz_convert(ET).date()
    for d in schedule_at(df, m.asof):
        if _at_et(d, hhmm) > m.asof:
            return float((d - today).days)
    return math.nan


def _week_start(d: np.datetime64) -> date:
    x = pd.Timestamp(d).date()
    return x - timedelta(days=x.weekday())


def earnings_weeks(m: MarketState) -> dict[str, float]:
    """``sessions``: XNYS sessions from the next session to the first session of the first
    earnings-heavy week (0 = the current week); ``share``: share of members reporting this week."""
    key = ("earn_weeks",)
    if key in m._cache:
        return m._cache[key]
    out = {"sessions": math.nan, "share": math.nan}
    m._cache[key] = out
    ev = m.events
    if ev is None or ev.earnings is None or ev.membership is None or ev.earnings.empty:
        return out
    members = ev.members_at_ns(m.asof_ns)
    if not members:
        return out
    c = m.cfg.events
    today = m.asof.tz_convert(ET).date()
    horizon = today + timedelta(days=c.earnings_visible_days)
    nxt = m.sessions[m.sessions > np.datetime64(today, "D")]
    if not len(nxt):
        return out
    by_day = ev.earnings_by_day(m.asof_ns)
    anchor = _week_start(nxt[0])
    mon_ord = anchor.toordinal()
    horizon_ord = horizon.toordinal()
    n = len(members)
    w = 0
    while mon_ord <= horizon_ord:
        end_ord = min(mon_ord + 6, horizon_ord)
        reporting: set[int] = set()
        for d_ord in range(mon_ord, end_ord + 1):
            day_map = by_day.get(d_ord)
            if day_map is not None:
                for aid in day_map:
                    if aid in members:
                        reporting.add(aid)
        share = len(reporting) / n
        if w == 0:
            out["share"] = float(share)
        if share >= c.earnings_heavy_share:
            first = int(
                np.searchsorted(nxt, np.datetime64(date.fromordinal(mon_ord), "D"), side="left")
            )
            out["sessions"] = float(first)
            break
        mon_ord += 7
        w += 1
    return out


def register(cfg: MarketCfg) -> list[registry.FeatureSpec]:
    """Register the event-clock features (idempotent). Returns the specs."""
    c = cfg.events
    keys: list[tuple[str, int]] = []

    def reg(name, formula, sources, fn):
        registry.feature(name, 1, kind="market", group=G_EVENTS, formula=formula,
                         sources=tuple(sources))(fn)  # fmt: skip
        keys.append((name, 1))

    def ev(m, name):
        return getattr(m.events, name) if m.events is not None else None

    reg("fomc_days_next", f"calendar days to the next scheduled FOMC decision day "
        f"(statement {c.fomc_statement_et} ET after T)", [FOMC],
        lambda m: days_to_next(m, ev(m, "fomc"), c.fomc_statement_et))  # fmt: skip
    reg("cpi_days_next", f"calendar days to the next CPI release ({c.cpi_release_et} ET after T)",
        [CPI], lambda m: days_to_next(m, ev(m, "cpi"), c.cpi_release_et))  # fmt: skip
    reg("earn_heavy_sessions_next",
        f"sessions from the next session to the first week where >= "
        f"{c.earnings_heavy_share:.0%} of members report (0 = this week; report dates up to "
        f"T + {c.earnings_visible_days} d)", [EARNINGS, "membership"],
        lambda m: earnings_weeks(m)["sessions"])  # fmt: skip
    reg("earn_week_share", f"share of members reporting in the next session's week (report dates "
        f"up to T + {c.earnings_visible_days} d)", [EARNINGS, "membership"],
        lambda m: earnings_weeks(m)["share"])  # fmt: skip
    return [registry.get(*k) for k in keys]
