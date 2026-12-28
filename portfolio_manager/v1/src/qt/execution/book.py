"""Live book and engine-state persistence (06_executor.md section 6).

``engine_state`` is append-only; ``positions`` is a state table whose every change also appends a
``risk_events`` ``position_change`` row.
"""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

import psycopg
from psycopg.types.json import Jsonb

from qt.common.calendar import TradingCalendar
from qt.rules.types import Book, EngineState, Mode, Position


def state_to_json(state: EngineState) -> dict:
    d = asdict(state)
    d["mode"] = state.mode.value
    d["mode_since"] = state.mode_since.isoformat() if state.mode_since else None
    d["last_cycle"] = state.last_cycle.isoformat() if state.last_cycle else None
    d["anchor_fail_weeks"] = {str(k): v for k, v in state.anchor_fail_weeks.items()}
    d["anchors"] = list(state.anchors)
    return d


def state_from_json(d: dict) -> EngineState:
    def _d(v):
        return date.fromisoformat(v) if v else None

    return EngineState(
        mode=Mode(d["mode"]),
        mode_since=_d(d.get("mode_since")),
        risk_off_calm_days=int(d.get("risk_off_calm_days", 0)),
        opportunity_day=int(d.get("opportunity_day", 0)),
        anchor_fail_weeks={int(k): int(v) for k, v in d.get("anchor_fail_weeks", {}).items()},
        anchors=tuple(int(a) for a in d.get("anchors", ())),
        supports_read=d.get("supports_read"),
        supports_set=d.get("supports_set"),
        exits_only_next=bool(d.get("exits_only_next", False)),
        manual_reset_required=bool(d.get("manual_reset_required", False)),
        last_cycle=_d(d.get("last_cycle")),
    )


def save_state(
    conn: psycopg.Connection, session: date, run_id: str, state: EngineState,
    bought: frozenset[int], marks: dict | None = None,
) -> None:
    """``marks`` (the executor's snapshot of the run: prior close, ATR, stress) rides along in the
    same jsonb under the key ``_marks``; state_from_json ignores it."""
    js = state_to_json(state)
    if marks is not None:
        js["_marks"] = marks
    conn.execute(
        "INSERT INTO engine_state (session, run_id, state, bought_this_session) "
        "VALUES (%s, %s, %s, %s)",
        (session, run_id, Jsonb(js), sorted(bought)),
    )  # fmt: skip


def load_marks(conn: psycopg.Connection) -> dict:
    """``_marks`` of the newest engine_state row: {"px": {aid: [close, atr]}, "stress": x,
    "session": iso}. Empty when no live run has written one."""
    row = conn.execute(
        "SELECT state->'_marks' FROM engine_state ORDER BY session DESC, id DESC LIMIT 1"
    ).fetchone()
    js = row[0] if row else None
    if isinstance(js, str):
        js = json.loads(js)
    return js or {}


def load_state(
    conn: psycopg.Connection, session: date | None = None
) -> tuple[EngineState, frozenset[int], date | None]:
    """Newest state row; ``bought`` is only returned when the stored session == ``session``."""
    row = conn.execute(
        "SELECT session, state, bought_this_session FROM engine_state "
        "ORDER BY session DESC, id DESC LIMIT 1"
    ).fetchone()
    if row is None:
        return EngineState(), frozenset(), None
    stored, js, bought = row
    if isinstance(js, str):
        js = json.loads(js)
    return state_from_json(js), frozenset(bought) if stored == session else frozenset(), stored


# ------------------------------------------------------------------ positions
_COLS = (
    "asset_id, ticker, asset_class, tier, qty, entry_date, entry_price, entry_atr, peak_price, "
    "sessions_held, days_held, partial_taken, low_c_runs"
)


def _num(x) -> Decimal:
    return Decimal(str(x))


def _flt(x) -> float:
    return float("nan") if x is None else float(x)


def load_exact(conn) -> dict[int, tuple[Position, Decimal]]:
    """Positions with their exact stored qty."""
    out = {}
    for r in conn.execute(f"SELECT {_COLS} FROM positions"):
        out[r[0]] = (
            Position(
                asset_id=r[0], ticker=r[1], asset_class=r[2], tier=r[3], qty=float(r[4]),
                entry_date=r[5], entry_price=_flt(r[6]), entry_atr=_flt(r[7]),
                peak_price=_flt(r[8]), sessions_held=r[9], days_held=r[10],
                partial_taken=r[11], low_c_runs=r[12],
            ),
            Decimal(r[4]),
        )  # fmt: skip
    return out


def load_positions(conn: psycopg.Connection) -> dict[int, Position]:
    return {a: p for a, (p, _) in load_exact(conn).items()}


def _pos_json(p: Position | None, qty: Decimal | None) -> dict | None:
    if p is None:
        return None
    d = asdict(p)
    d["entry_date"] = p.entry_date.isoformat()
    d["qty"] = str(qty)
    return {k: None if v != v else v for k, v in d.items()}  # NaN is not valid jsonb


def pos_from_json(d: dict) -> Position:
    """Inverse of ``_pos_json`` (the rules_daily pre-run snapshot, D-067)."""
    return Position(
        asset_id=int(d["asset_id"]), ticker=d["ticker"], asset_class=d["asset_class"],
        tier=d["tier"], qty=float(d["qty"]), entry_date=date.fromisoformat(d["entry_date"]),
        entry_price=_flt(d["entry_price"]), entry_atr=_flt(d["entry_atr"]),
        peak_price=_flt(d["peak_price"]), sessions_held=d["sessions_held"],
        days_held=d["days_held"], partial_taken=d["partial_taken"], low_c_runs=d["low_c_runs"],
    )  # fmt: skip


def _event(conn, run_id, reason, aid, before, after) -> None:
    conn.execute(
        "INSERT INTO risk_events (type, details, run_id) VALUES ('position_change', %s, %s)",
        (Jsonb({"asset_id": aid, "reason": reason, "before": before, "after": after}), run_id),
    )


def save_positions(
    conn: psycopg.Connection,
    positions: dict[int, Position],
    qty_override: dict[int, Decimal] | None,
    run_id: str,
    reason: str,
) -> None:
    """Make the table equal ``positions``; one ``position_change`` event per changed/deleted row."""
    ov = qty_override or {}
    before = load_exact(conn)
    for aid, p in positions.items():
        q = ov.get(aid, _num(p.qty))
        b = before.get(aid)
        if b is not None and _pos_json(*b) == _pos_json(p, q):
            continue
        opened = datetime(p.entry_date.year, p.entry_date.month, p.entry_date.day, tzinfo=UTC)
        conn.execute(
            """INSERT INTO positions (asset_id, qty, avg_cost, opened_at, peak_price, ticker,
                    asset_class, tier, entry_price, entry_atr, entry_date, sessions_held, days_held,
                    partial_taken, low_c_runs)
                VALUES (%(aid)s, %(q)s, %(ep)s, %(op)s, %(pk)s, %(tk)s, %(ac)s, %(tier)s, %(ep)s,
                    %(atr)s, %(ed)s, %(sh)s, %(dh)s, %(pt)s, %(lc)s)
                ON CONFLICT (asset_id) DO UPDATE SET qty = EXCLUDED.qty,
                    avg_cost = EXCLUDED.avg_cost, peak_price = EXCLUDED.peak_price,
                    ticker = EXCLUDED.ticker, asset_class = EXCLUDED.asset_class,
                    tier = EXCLUDED.tier, entry_price = EXCLUDED.entry_price,
                    entry_atr = EXCLUDED.entry_atr, entry_date = EXCLUDED.entry_date,
                    sessions_held = EXCLUDED.sessions_held, days_held = EXCLUDED.days_held,
                    partial_taken = EXCLUDED.partial_taken, low_c_runs = EXCLUDED.low_c_runs,
                    updated_at = now()""",
            dict(aid=aid, q=q, ep=_num(p.entry_price), op=opened, pk=_num(p.peak_price),
                 tk=p.ticker, ac=p.asset_class, tier=p.tier, atr=_num(p.entry_atr),
                 ed=p.entry_date, sh=p.sessions_held, dh=p.days_held, pt=p.partial_taken,
                 lc=p.low_c_runs),
        )  # fmt: skip
        _event(conn, run_id, reason, aid, _pos_json(*b) if b else None, _pos_json(p, q))
    for aid, b in before.items():
        if aid not in positions:
            conn.execute("DELETE FROM positions WHERE asset_id = %s", (aid,))
            _event(conn, run_id, reason, aid, _pos_json(*b), None)


def advance_sessions(
    positions: dict[int, Position], last_session: date | None, session: date, cal: TradingCalendar
) -> dict[int, Position]:
    """Mirror run_backtest: sessions_held += XNYS sessions in (last_session, session]."""
    if last_session is None or session <= last_session:
        return dict(positions)
    n = len(cal.sessions(last_session + timedelta(days=1), session))
    days = (session - last_session).days
    return {a: replace(p, sessions_held=p.sessions_held + n, days_held=p.days_held + days)
            for a, p in positions.items()}  # fmt: skip


def load_book(
    conn: psycopg.Connection,
    cash: float,
    positions: dict[int, Position],
    nav_now: float,
    session: date,
    *,
    epoch_start: date | None = None,
) -> Book:
    if epoch_start is not None and session >= epoch_start:
        peak = conn.execute(
            "SELECT max(nav) FROM portfolio_daily WHERE date >= %s AND date <= %s",
            (epoch_start, session),
        ).fetchone()[0]
        prev = conn.execute(
            "SELECT nav FROM portfolio_daily WHERE date < %s AND date >= %s "
            "ORDER BY date DESC LIMIT 1",
            (session, epoch_start),
        ).fetchone()
    else:
        peak = conn.execute("SELECT max(nav) FROM portfolio_daily").fetchone()[0]
        prev = conn.execute(
            "SELECT nav FROM portfolio_daily WHERE date < %s ORDER BY date DESC LIMIT 1", (session,)
        ).fetchone()
    return Book(
        cash=cash,
        positions=dict(positions),
        peak_nav=max(float(peak), nav_now) if peak is not None else nav_now,
        prev_nav=float(prev[0]) if prev else nav_now,
    )
