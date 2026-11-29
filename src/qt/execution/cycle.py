"""The live daily paper cycle (06_executor.md section 3).

``rules_daily`` (18:30 ET): reconcile with Alpaca, build the live EngineInput, run the rules
engine, write ``proposed_orders`` and the new engine state. The executor jobs (09:00 / 09:45 /
15:30 / fills) follow in step 3b, after the paper order probe.
"""

from __future__ import annotations

import logging
import math
from dataclasses import replace
from datetime import UTC, date, datetime
from decimal import Decimal

import pandas as pd
from psycopg.types.json import Jsonb

from qt.collect.base import freshness
from qt.common.calendar import ET, TradingCalendar
from qt.common.config import Settings
from qt.common.runs import run_context
from qt.execution import book as bk
from qt.execution.reconcile import reconcile
from qt.rules import baseline
from qt.rules.engine import run_cycle
from qt.rules.inputs import InputBuilder
from qt.rules.types import CycleResult, Position

log = logging.getLogger(__name__)

UNKNOWN = "unknown"


def stale_critical(
    conn, settings: Settings, now: datetime, cal: TradingCalendar
) -> tuple[str, ...]:
    """Critical feeds that are stale now; a never-run critical feed counts as stale (NO TRADE)."""
    fc = settings.config.collect.freshness
    names = [n for n in fc.collectors if fc.rule(n).critical]
    return tuple(sorted(f.collector for f in freshness(conn, fc, names, now, cal) if f.stale))


def _row(frame: dict[str, pd.DataFrame] | pd.DataFrame, d: pd.Timestamp) -> pd.Series:
    return frame.loc[d] if d in frame.index else pd.Series(dtype=float)


def atr_now(builder: InputBuilder, session: date) -> dict[int, float]:
    """Today's ATR in dollars (atr_14_pct x close) per asset, finite values only."""
    d = pd.Timestamp(session)
    a = (_row(builder.feat["atr_14_pct"], d) * _row(builder.px, d)).dropna()
    return {int(k): float(v) for k, v in a.items() if math.isfinite(v)}


def _finite(x: float | None) -> float | None:
    """jsonb has no NaN: a missing number (e.g. no c for a core sleeve) is stored as null."""
    return None if x is None or not math.isfinite(x) else float(x)


def write_proposals(conn, run_id: str, res: CycleResult) -> int:
    """One proposed_orders row per engine order; any older still-'proposed' rows are superseded."""
    conn.execute(
        "UPDATE proposed_orders SET status = 'superseded' WHERE status = 'proposed' "
        "AND run_id <> %s",
        (run_id,),
    )
    for o in res.orders:
        checks = dict(o.rule_checks)
        checks.update(ticker=o.ticker, priority=o.priority, c=_finite(o.c),
                      current_weight=_finite(o.current_weight))  # fmt: skip
        conn.execute(
            "INSERT INTO proposed_orders (run_id, asset_id, side, target_w, delta_notional, tier, "
            "reason_code, rule_checks) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
            (run_id, o.asset_id, o.side, o.target_weight, Decimal(str(o.notional)),
             res.log.get("tiers", {}).get(o.asset_id), o.reason.value, Jsonb(checks)),
        )  # fmt: skip
    return len(res.orders)


def run_rules_daily(settings: Settings, connect, broker, now: datetime | None = None) -> str:
    """The 18:30 ET live decision. Returns the run status ('ok', 'skipped', 'stale_inputs')."""
    cfg = settings.config
    cal = TradingCalendar(cfg.calendar)
    now = now or datetime.now(UTC)
    session = now.astimezone(ET).date()
    if not cal.is_session(session):
        return "skipped"
    with run_context("rules_daily", settings, connect) as run, connect() as conn:
        broker.verify_paper()
        acct, bpos = broker.account(), broker.positions()
        builder = InputBuilder(conn, cfg, session, session, live=True)  # reads only (D-063)
        t = builder._t(session)
        atr = atr_now(builder, session)

        state, bought, last = bk.load_state(conn, session)
        held = bk.advance_sessions(bk.load_positions(conn), last, session, cal)
        synced, qty, diff = reconcile(conn, bpos, held, session=session, run_id=run.run_id,
                                      atr_now=atr, tol=cfg.execution.qty_tolerance)  # fmt: skip

        # ponytail: an Alpaca-only ('unknown' tier) position stays outside the engine: its value
        # counts as cash and its stop protects it until Dom assigns a tier by hand.
        px = _row(builder.px, pd.Timestamp(session))
        unknown = {a: p for a, p in synced.items() if p.tier == UNKNOWN}
        unknown_mv = sum(float(qty[a]) * float(px.get(a, p.entry_price))
                         for a, p in unknown.items())  # fmt: skip
        engine_pos = {a: replace(p, qty=float(qty[a])) for a, p in synced.items()
                      if p.tier != UNKNOWN}  # fmt: skip
        cash = float(acct["cash"]) + unknown_mv
        book = bk.load_book(conn, cash, engine_pos, float(acct["equity"]), session)

        panel = baseline.load_panel(conn, cfg.rules, cfg.validation.holdout.start)
        fits = baseline.fit_live_c(panel, cfg.validation.holdout.start, t.to_pydatetime(),
                                   cfg.rules.baseline.min_train_rows)  # fmt: skip
        scores = baseline.live_scores(conn, t.to_pydatetime(), fits)

        stale = stale_critical(conn, settings, now, cal)
        if scores.empty:  # features_daily hasn't written today's rows: NO TRADE
            stale += ("features",)
        inp = replace(builder.build(session, book, state, bought, scores), stale_feeds=stale)
        res = run_cycle(inp, cfg.rules)

        n = write_proposals(conn, run.run_id, res)
        bk.save_state(conn, session, run.run_id, res.state, bought)
        after: dict[int, Position] = {**res.positions, **unknown}
        bk.save_positions(conn, after, qty, run.run_id, "rules_daily")
        log.info("rules_daily_done", extra={"session": session.isoformat(), "orders": n,
                                            "mode": res.mode.value, "stale": list(stale),
                                            "reconcile_empty": diff.empty})  # fmt: skip
        if stale:
            run.status = "stale_inputs"
        return run.status
