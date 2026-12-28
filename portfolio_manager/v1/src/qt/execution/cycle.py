"""The live daily paper cycle (06_executor.md section 3).

``rules_daily`` (18:30 ET): reconcile with Alpaca, build the live EngineInput, run the rules
engine, write ``proposed_orders`` and the new engine state (+ the ``_marks`` price snapshot).
``exec_preopen`` (09:00) re-arms the DAY stops, ``exec_place`` (09:45) prices and submits the
proposals, ``exec_fills`` (every few minutes in the session) books fills and arms stops,
``exec_sweep`` (15:30, earlier on early closes) cancels entries, converts exits and writes
``portfolio_daily``. Every exec job books new fills, then reconciles (Alpaca wins), then acts.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

import pandas as pd
from psycopg.types.json import Jsonb

from qt.collect.base import freshness
from qt.common import alerts
from qt.common.calendar import ET, TradingCalendar
from qt.common.config import Settings
from qt.common.runs import run_context
from qt.execution import book as bk
from qt.execution.broker import BrokerReject
from qt.execution.pricing import (
    Reject,
    anchor_ref_price,
    marketable_limit,
    price_order,
    round_price,
)
from qt.execution.reconcile import norm, reconcile
from qt.execution.stops import is_protected, rearm_plan
from qt.go_live.state import is_halted
from qt.models import slots
from qt.rules import baseline
from qt.rules.engine import run_cycle
from qt.rules.inputs import InputBuilder
from qt.rules.reasons import Reason
from qt.rules.types import CycleResult, Position, ProposedOrder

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


def _verify_broker(broker, settings: Settings) -> dict:
    """Verify the broker matches the profile's trading mode ('live' vs 'paper')."""
    mode = "live" if settings.profile == "live" else "paper"
    verify_mode = getattr(broker, "verify_mode", None)
    if callable(verify_mode):
        return verify_mode(mode)
    if mode == "live":
        raise RuntimeError("broker does not implement verify_mode('live')")
    return broker.verify_paper()


def _needs_baseline_scores(conn) -> bool:
    """True only when the meta slot is unset or running its stub (needs baseline s/c)."""
    from qt.models import registry

    active_meta = registry.active(conn, "meta")
    return active_meta is None or active_meta[0] == slots.stub_name("meta")


def _broker_prices(bpos: list[dict]) -> dict[str, float]:
    out: dict[str, float] = {}
    for bp in bpos:
        raw_cp = bp.get("current_price")
        if raw_cp in (None, ""):
            continue
        try:
            cp = float(raw_cp)
        except (TypeError, ValueError):
            continue
        if math.isfinite(cp) and cp > 0:
            out[norm(str(bp["symbol"]))] = cp
    return out


def _finite_pos_price(val: object) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) and f > 0 else None


def run_rules_daily(settings: Settings, connect, broker, now: datetime | None = None) -> str:
    """The 18:30 ET live decision. Returns the run status ('ok', 'skipped', 'stale_inputs')."""
    cfg = settings.config
    cal = TradingCalendar(cfg.calendar)
    now = now or datetime.now(UTC)
    session = now.astimezone(ET).date()
    if not cal.is_session(session):
        return "skipped"
    with run_context("rules_daily", settings, connect) as run, connect() as conn:
        _verify_broker(broker, settings)
        state, bought, last = bk.load_state(conn, session)
        pre = {"state": bk.state_to_json(state), "bought": sorted(bought),
               "last": last.isoformat() if last else None,
               "pos": {str(a): bk._pos_json(p, q) for a, (p, q) in bk.load_exact(conn).items()}}
        res, stale, diff = _decide_and_save(conn, settings, cal, session, now, run.run_id, broker,
                                            pre)  # fmt: skip
        log.info("rules_daily_done", extra={"session": session.isoformat(),
                                            "orders": len(res.orders), "mode": res.mode.value,
                                            "stale": list(stale),
                                            "reconcile_empty": diff.empty})  # fmt: skip
        if stale:
            run.status = "stale_inputs"
        return run.status


def _slot_scores(conn, settings: Settings, run_id: str, t: datetime, scores: pd.DataFrame,
                 rerun: bool) -> tuple[pd.DataFrame, tuple[str, ...]]:  # fmt: skip
    """The model slots' (s, c) for the engine (Phase 7, doc 07 §4). 18:30 runs the slot chain
    once and stores it; the 09:00 re-run reads those stored scores back and writes nothing.
    A failed slot, or no stored scores at 09:00, is a stale critical feed: NO TRADE."""
    try:
        if rerun:
            from qt.models import registry

            active_meta = registry.active(conn, "meta") or (
                slots.stub_name("meta"),
                slots.STUB_VERSION,
            )
            got = slots.load_meta_scores_asof(conn, t, active_meta[0], active_meta[1])
            if got.empty:
                raise RuntimeError("no stored meta_scores for this decision time")
            return got, ()
        with conn.transaction():  # a failing slot rolls back its own rows
            return slots.run_chain(conn, settings, run_id, t, scores), ()
    except Exception as e:  # noqa: BLE001
        log.exception("slot_chain_failed")
        alerts.alert("critical", "slot_failed", "Model slot failed", f"NO TRADE: {e}")
        return scores.iloc[0:0], ("slot:chain",)


def _decide(conn, settings: Settings, cal: TradingCalendar, session: date, now: datetime,
            run_id: str, broker, pre: dict, stress: float | None = None):  # fmt: skip
    """The rules decision for ``session`` from the pre-run snapshot ``pre`` (engine state,
    bought, last session, stored positions); ``stress`` overrides the regime stress score (the
    09:00 re-run, D-067). Writes nothing but reconcile's own events."""
    cfg = settings.config
    acct, bpos = broker.account(), broker.positions()
    builder = InputBuilder(conn, cfg, session, session, live=True)  # reads only (D-063)
    t = builder._t(session)
    atr = atr_now(builder, session)

    state, bought = bk.state_from_json(pre["state"]), frozenset(pre["bought"])
    last = date.fromisoformat(pre["last"]) if pre["last"] else None
    raw = {int(a): bk.pos_from_json(j) for a, j in pre["pos"].items()}
    held = bk.advance_sessions(raw, last, session, cal)
    synced, qty, diff = reconcile(conn, bpos, held, session=session, run_id=run_id,
                                  atr_now=atr, tol=cfg.execution.qty_tolerance)  # fmt: skip

    # ponytail: an Alpaca-only ('unknown' tier) position stays outside the engine: its value
    # counts as cash and its stop protects it until Dom assigns a tier by hand.
    px = _row(builder.px, pd.Timestamp(session)).copy()
    broker_px = _broker_prices(bpos)
    for a, p in synced.items():
        if _finite_pos_price(px.get(a)) is None:
            fb = broker_px.get(norm(p.ticker))
            if fb is None:
                fb = _finite_pos_price(p.entry_price)
            if fb is not None:
                px.loc[a] = fb
    unknown = {a: p for a, p in synced.items() if p.tier == UNKNOWN}
    unknown_mv = sum(
        float(qty[a]) * (_finite_pos_price(px.get(a)) or float(p.entry_price))
        for a, p in unknown.items()
    )
    engine_pos = {a: replace(p, qty=float(qty[a])) for a, p in synced.items()
                  if p.tier != UNKNOWN}  # fmt: skip
    cash = float(acct["cash"]) + unknown_mv
    book = bk.load_book(
        conn, cash, engine_pos, float(acct["equity"]), session, epoch_start=cfg.rules.epoch_start
    )

    if _needs_baseline_scores(conn):
        panel = baseline.load_panel(conn, cfg.rules, cfg.validation.holdout.start)
        fits = baseline.fit_live_c(panel, cfg.validation.holdout.start, t.to_pydatetime(),
                                   cfg.rules.baseline.min_train_rows)  # fmt: skip
        scores = baseline.live_scores(conn, t.to_pydatetime(), fits)
    else:
        scores = pd.DataFrame(
            {"s": pd.Series(dtype=float), "c": pd.Series(dtype=float)},
            index=pd.Index([], name="asset_id", dtype="int64"),
        )
    scores, slot_stale = _slot_scores(conn, settings, run_id, t.to_pydatetime(), scores,
                                      rerun=stress is not None)  # fmt: skip

    stale = stale_critical(conn, settings, now, cal) + slot_stale
    if scores.empty:  # features_daily hasn't written today's rows: NO TRADE
        stale += ("features",)
    built = builder.build(session, book, state, bought, scores)
    if synced and not built.candidates.empty and "price" in built.candidates.columns:
        cands = built.candidates.copy()
        changed = False
        for a in synced:
            if a in cands.index and _finite_pos_price(cands.at[a, "price"]) is None:
                fb = _finite_pos_price(px.get(a))
                if fb is not None:
                    cands.at[a, "price"] = fb
                    changed = True
        if changed:
            built = replace(built, candidates=cands)
    stale = tuple(dict.fromkeys((*stale, *built.stale_feeds)))
    inp = replace(built, stale_feeds=stale)
    if stress is not None:
        inp = replace(inp, regime=replace(inp.regime, stress_score=stress))
    res = run_cycle(inp, cfg.rules)
    return inp, res, synced, qty, unknown, px, atr, stale, diff, bought


def _save_decision(conn, session, now, run_id, pre, inp, res, synced, qty, unknown, px, atr,
                   bought) -> None:  # fmt: skip
    write_proposals(conn, run_id, res)
    ids = set(synced) | {o.asset_id for o in res.orders}
    marks = {"session": session.isoformat(), "stress": _finite(inp.regime.stress_score),
             "mode": res.mode.value, "at": now.isoformat(), "pre": pre,
             "px": {str(a): [_finite(float(px.get(a, math.nan))), _finite(atr.get(a))]
                    for a in ids}}  # fmt: skip
    bk.save_state(conn, session, run_id, res.state, bought, marks)
    after: dict[int, Position] = {**res.positions, **unknown}
    bk.save_positions(conn, after, qty, run_id, "rules_daily")


def _decide_and_save(conn, settings, cal, session, now, run_id, broker, pre, stress=None):
    inp, res, synced, qty, unknown, px, atr, stale, diff, bought = _decide(
        conn, settings, cal, session, now, run_id, broker, pre, stress)  # fmt: skip
    _save_decision(conn, session, now, run_id, pre, inp, res, synced, qty, unknown, px, atr,
                   bought)  # fmt: skip
    return res, stale, diff


# ====================================================================== executor jobs (step 3b)
_FINAL = ("filled", "canceled", "expired", "rejected", "replaced", "done_for_day", "stopped")
_ALERTED: set[tuple[date, int]] = set()  # one unarmed-stop alert per asset per session


def _cid_kind(cid: str | None) -> str | None:
    """Our client ids: qt-<proposed_id>-<kind>-<n>, qt-stop-<aid>-<date>-<n>, qt-gap/fstop-..."""
    parts = (cid or "").split("-")
    if len(parts) < 3 or parts[0] != "qt":
        return None
    return {"stop": "stop", "gap": "exit", "fstop": "exit"}.get(parts[1], parts[2])


def _await_cancel(broker, ids: list[str], sleep, tries: int, pause: float) -> bool:
    """Alpaca cancels asynchronously and keeps the qty reserved until then: wait for it."""
    want = set(ids)
    for _ in range(tries):
        if not want & {str(o["id"]) for o in broker.open_orders()}:
            return True
        sleep(pause)
    log.warning("cancel_not_confirmed", extra={"ids": sorted(want)})
    return False


def _quote_ok(q, now: datetime, ec, cls: str) -> bool:
    """A usable quote: positive, uncrossed and (equities) fresh. Crypto trades round the clock
    but thin books go quiet, so only equities are age-checked; a quote with no ``t`` skips it."""
    if q is None or q["bid"] <= 0 or q["ask"] <= 0 or q["bid"] > q["ask"]:
        return False
    t = q.get("t")
    return not (cls != "crypto" and t and (now - t).total_seconds() > ec.max_quote_age_sec)


def _dec(x) -> Decimal | None:
    return None if x in (None, "") else Decimal(str(x))


def _bps(side: str, px: Decimal, ref) -> float | None:
    if ref is None or Decimal(ref) == 0:
        return None
    s = 1 if side == "buy" else -1
    return float(s * (px - Decimal(ref)) / Decimal(ref) * 10_000)


def _assets(conn) -> dict[int, tuple[str, str]]:
    return {a: (t, c) for a, t, c in conn.execute(
        "SELECT asset_id, ticker, asset_class FROM assets")}  # fmt: skip


def _submit(conn, broker, *, asset_id: int, proposed_id: int | None, kind: str, decision,
            arrival, run_id: str, **order) -> dict | None:  # fmt: skip
    """Submit and record in ``orders``. A 4xx reject is recorded and returns None (no retry);
    5xx/timeouts were already retried by HttpClient and the by-client-id lookup."""
    cid = order["client_order_id"]
    if is_halted(conn):
        log.warning("execution_skipped_halted", extra={"cid": cid, "kind": kind})
        return None
    try:
        o = broker.submit(**order)
    except BrokerReject as e:
        conn.execute(
            """INSERT INTO orders (proposed_id, asset_id, side, qty, status, client_order_id, kind,
                   order_type, tif, stop_price, limit_price, reject_reason, run_id)
               VALUES (%s, %s, %s, %s, 'rejected', %s, %s, %s, %s, %s, %s, %s, %s)
               ON CONFLICT (client_order_id) DO NOTHING""",
            (proposed_id, asset_id, order["side"], order["qty"], cid, kind, order["type"],
             order["tif"], order.get("stop_price"), order.get("limit_price"),
             (e.body or str(e))[:2000], run_id),
        )  # fmt: skip
        log.warning("order_rejected", extra={"cid": cid, "status": e.status, "body": e.body})
        conn.commit()
        return None
    if o.get("status") in ("rejected", "canceled", "expired"):  # a dead order behind a reused id
        log.warning("order_dead_on_submit", extra={"cid": cid, "status": o.get("status")})
        return None
    conn.execute(
        """INSERT INTO orders (alpaca_id, proposed_id, asset_id, side, qty, limit_price, stop_price,
               submitted_at, status, client_order_id, kind, order_type, tif, decision_price,
               arrival_price, run_id)
           VALUES (%s, %s, %s, %s, %s, %s, %s, now(), %s, %s, %s, %s, %s, %s, %s, %s)
           ON CONFLICT (client_order_id) DO NOTHING""",
        (o["id"], proposed_id, asset_id, o["side"], _dec(o["qty"]), _dec(o.get("limit_price")),
         _dec(o.get("stop_price")), o["status"], cid, kind, o["type"], o["time_in_force"],
         decision, arrival, run_id),
    )  # fmt: skip
    conn.commit()  # the broker has it now: never let a later error roll the record back
    return o


def apply_fills(conn, broker, cfg, session: date, run_id: str, marks: dict) -> int:
    """Book new FILL activities of our orders into ``fills`` and ``positions`` (entry fields
    like the backtest: a new buy opens at the fill price with the proposal's tier and the run's
    ATR; an add averages the entry), then refresh our open orders. Returns the new fill count.
    Fills of orders we didn't place are left to reconcile."""
    last = conn.execute("SELECT max(ts) FROM fills").fetchone()[0]
    ec = cfg.execution
    since = (last - timedelta(minutes=ec.fill_overlap_min) if last
             else datetime.now(UTC) - timedelta(days=ec.first_fill_lookback_days))  # fmt: skip
    raw_fills = broker.fills(since)
    n = 0
    if raw_fills:
        ours = {str(r[0]): r[1:] for r in conn.execute(
            "SELECT alpaca_id, order_id, asset_id, proposed_id FROM orders "
            "WHERE alpaca_id IS NOT NULL AND ("
            "status <> ALL(%s) OR submitted_at >= now() - interval '7 days')",
            (list(_FINAL),),
        )}
        exact = bk.load_exact(conn)
        pos = {a: p for a, (p, _) in exact.items()}
        qty = {a: q for a, (_, q) in exact.items()}
        assets, px = _assets(conn), marks.get("px", {})
        for f in raw_fills:
            hit = ours.get(str(f.get("order_id")))
            if hit is None:
                continue
            order_id, aid, pid = hit
            q, price = Decimal(str(f["qty"])), Decimal(str(f["price"]))
            new = conn.execute(
                "INSERT INTO fills (alpaca_activity_id, order_id, asset_id, ts, side, qty, price) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s) ON CONFLICT (alpaca_activity_id) DO NOTHING "
                "RETURNING id",
                (f["id"], order_id, aid, f["transaction_time"], f["side"], q, price),
            ).fetchone()  # fmt: skip
            if new is None:
                continue
            n += 1
            old = pos.get(aid)
            if f["side"] == "buy" and old is None:
                row = conn.execute("SELECT tier FROM proposed_orders WHERE proposed_id = %s",
                                   (pid,)).fetchone()  # fmt: skip
                atr = (px.get(str(aid)) or [None, None])[1]
                t, c = assets[aid]
                pos[aid] = Position(aid, t, c, (row and row[0]) or UNKNOWN, float(q), session,
                                    float(price), math.nan if atr is None else float(atr),
                                    float(price))  # fmt: skip
                qty[aid] = q
            elif f["side"] == "buy":
                if old.tier == UNKNOWN and pid is not None:
                    row = conn.execute(
                        "SELECT tier FROM proposed_orders WHERE proposed_id = %s", (pid,)
                    ).fetchone()
                    if row and row[0]:
                        old = replace(old, tier=row[0])
                tot = qty[aid] + q
                ep = (Decimal(str(old.entry_price)) * qty[aid] + price * q) / tot
                pos[aid], qty[aid] = replace(old, qty=float(tot), entry_price=float(ep)), tot
            elif old is not None:
                left = qty[aid] - q
                if left <= 0:
                    del pos[aid], qty[aid]
                else:
                    pos[aid], qty[aid] = replace(old, qty=float(left)), left
        if n:
            bk.save_positions(conn, pos, qty, run_id, "fill")
    _refresh_orders(conn, broker)
    conn.commit()
    return n


def _refresh_orders(conn, broker) -> None:
    rows = conn.execute(
        "SELECT order_id, client_order_id, side, decision_price, arrival_price, submitted_at "
        "FROM orders WHERE alpaca_id IS NOT NULL AND status <> ALL(%s)",
        (list(_FINAL),),
    ).fetchall()  # fmt: skip
    if not rows:
        return
    by_cid: dict[str, dict] = {}
    orders_fn = getattr(broker, "orders", None)
    if callable(orders_fn):
        ts_vals = [r[5] for r in rows if r[5] is not None]
        after = (min(ts_vals) - timedelta(minutes=5)) if ts_vals else None
        for o in orders_fn(after, status="all"):
            c = o.get("client_order_id")
            if c:
                by_cid[str(c)] = o
    for oid, cid, side, dec, arr, _ in rows:
        o = by_cid.get(cid)
        if o is None:
            o = broker.order_by_client_id(cid)
        if o is None:
            continue
        avg = _dec(o.get("filled_avg_price"))
        conn.execute(
            "UPDATE orders SET status = %s, filled_qty = %s, avg_fill = %s, filled_at = %s, "
            "slippage_bps = %s, slippage_arrival_bps = %s, updated_at = now() WHERE order_id = %s",
            (o["status"], _dec(o.get("filled_qty")) or 0, avg, o.get("filled_at"),
             avg and _bps(side, avg, dec), avg and _bps(side, avg, arr), oid),
        )  # fmt: skip


def _sync(conn, broker, cfg, session: date, run_id: str, marks: dict):
    """Fills first (so our own new positions aren't 'unknown'), then reconcile: Alpaca wins."""
    apply_fills(conn, broker, cfg, session, run_id, marks)
    atr = {int(a): v[1] for a, v in marks.get("px", {}).items() if v[1] is not None}
    synced, qty, diff = reconcile(conn, broker.positions(), bk.load_positions(conn),
                                  session=session, run_id=run_id, atr_now=atr,
                                  tol=cfg.execution.qty_tolerance)  # fmt: skip
    if not diff.empty:
        bk.save_positions(conn, synced, qty, run_id, "reconcile")
    return synced, qty


def arm_stops(conn, broker, cfg, session: date, positions: dict[int, Position],
              qty: dict[int, Decimal], marks: dict, run_id: str,
              sleep=time.sleep, now: datetime | None = None) -> list[int]:  # fmt: skip
    """Cancel/keep/submit so each non-protected held position has one live stop at its (never
    lowered) level. A stop at or above the bid (a gap) goes out as an urgent marketable sell
    instead. A crypto stop_limit that triggered (bid below its stop) but didn't fill is
    cancelled and goes the same way. An open qt- sell leaves the stop on the shares it isn't
    selling; an open qt- buy on a held name has no stop (Alpaca's wash-trade rule) and is
    cancelled after ``entry_max_open_min`` so the stop comes back (D-067). Returns the assets
    left without a stop (alerted critical, once per asset per session)."""
    ec = cfg.execution
    if is_halted(conn):
        log.warning("arm_stops_skipped_halted", extra={"session": session.isoformat()})
        return []
    now = now or datetime.now(UTC)
    held = set(positions)
    stop_held_syms = {
        norm(p.ticker) for p in positions.values() if not is_protected(p, cfg.rules)
    }
    cutoff = now - timedelta(minutes=ec.entry_max_open_min)
    stale = [str(o["id"]) for o in broker.open_orders()
             if o.get("side") == "buy" and _cid_kind(o.get("client_order_id")) not in (None, "stop")
             and norm(str(o.get("symbol", ""))) in stop_held_syms and o.get("submitted_at")
             and _ts(o["submitted_at"]) <= cutoff]  # fmt: skip
    if stale:
        log.warning("held_buy_timeout", extra={"ids": stale})
        for oid in stale:
            broker.cancel(oid)
        _await_cancel(broker, stale, sleep, ec.cancel_wait_tries, ec.cancel_wait_pause_sec)
        synced, q2 = _sync(conn, broker, cfg, session, run_id, marks)  # fills that raced it
        positions = {a: p for a, p in synced.items() if a in held}
        qty = {a: q for a, q in q2.items() if a in positions}
    syms = {a: p.ticker for a, p in positions.items()}
    by_sym = {norm(t): a for a, t in syms.items()}
    open_orders = broker.open_orders()
    crypto = sorted(t for a, t in syms.items() if positions[a].asset_class == "crypto")
    cq = {norm(s): q for s, q in broker.latest_quotes(crypto).items()} if crypto else {}
    hit = [o for o in open_orders
           if _cid_kind(o.get("client_order_id")) == "stop" and o.get("type") == "stop_limit"
           and (b := (cq.get(norm(str(o.get("symbol", "")))) or {}).get("bid")) and b > 0
           and Decimal(str(o["stop_price"])) > b]  # fmt: skip
    if hit:
        log.warning("crypto_stop_triggered_unfilled", extra={"ids": [o["id"] for o in hit]})
        for o in hit:
            broker.cancel(str(o["id"]))
        _await_cancel(broker, [str(o["id"]) for o in hit], sleep, ec.cancel_wait_tries,
                      ec.cancel_wait_pause_sec)  # fmt: skip
        open_orders = broker.open_orders()
    used = {
        c.replace("qt-gap-", "qt-stop-")
        for (c,) in conn.execute(
            "SELECT client_order_id FROM orders WHERE client_order_id LIKE %s "
            "OR client_order_id LIKE %s OR client_order_id LIKE %s",
            (
                f"qt-stop-%-{session:%Y%m%d}-%",
                f"qt-gap-%-{session:%Y%m%d}-%",
                f"qt-fstop-%-{session:%Y%m%d}-%",
            ),
        )
    }
    sells: dict[int, Decimal] = {}
    buys: set[int] = set()
    for o in open_orders:
        a = by_sym.get(norm(str(o.get("symbol", ""))))
        if a is None or _cid_kind(o.get("client_order_id")) in (None, "stop"):
            continue
        if o.get("side") == "sell":
            left = Decimal(str(o.get("qty") or 0)) - Decimal(str(o.get("filled_qty") or 0))
            sells[a] = sells.get(a, Decimal(0)) + left
        else:
            buys.add(a)
    prev = {a: float(v) for a, v in conn.execute(
        "SELECT asset_id, stop_price FROM positions WHERE stop_price IS NOT NULL")}  # fmt: skip
    inc = {}
    for a, p in positions.items():
        if p.asset_class == "crypto" and (v := _dec(broker.asset(syms[a]).get("price_increment"))):
            inc[a] = v
    atr = {int(a): v[1] for a, v in marks.get("px", {}).items() if v[1] is not None}
    plan = rearm_plan(positions, qty, syms, open_orders, prev, cfg.rules, ec, atr, session,
                      sells_pending=sells, buys_pending=buys, increments=inc,
                      used_cids=used)  # fmt: skip
    stuck_syms: set[str] = set()
    for oid in plan.cancels:
        broker.cancel(oid)
    if plan.cancels:  # the qty stays reserved until the cancel completes: a moved stop needs it
        if not _await_cancel(broker, list(plan.cancels), sleep, ec.cancel_wait_tries,
                             ec.cancel_wait_pause_sec):
            cancel_set = set(plan.cancels)
            stuck_syms = {norm(str(o.get("symbol", ""))) for o in broker.open_orders()
                          if str(o["id"]) in cancel_set}  # fmt: skip
    quote_syms = sorted({*(s.symbol for s in plan.submits), *(p.symbol for p in plan.polled)})
    quotes = broker.latest_quotes(quote_syms) if quote_syms else {}
    unarmed = list(plan.unprotected)
    for s in plan.submits:
        if norm(s.symbol) in stuck_syms:
            log.warning("stop_submit_skipped_cancel_unconfirmed", extra={"symbol": s.symbol})
            unarmed.append(s.asset_id)
            continue
        q = quotes.get(s.symbol)
        q_ok = _quote_ok(q, now, ec, s.asset_class)
        bid = q.get("bid") if q_ok and q else None
        common = dict(asset_id=s.asset_id, proposed_id=None, run_id=run_id, symbol=s.symbol,
                      side="sell", qty=s.qty, tif=s.tif)  # fmt: skip
        if bid and bid > 0 and s.stop_price >= bid:  # gapped through the stop: out at the open
            lim = round_price(marketable_limit("sell", bid, bid, ec.marketable_pct), "sell_limit",
                              s.asset_class, inc.get(s.asset_id))  # fmt: skip
            log.warning("stop_gapped", extra={"symbol": s.symbol, "stop": str(s.stop_price),
                                              "bid": str(bid)})  # fmt: skip
            gap_o = _submit(conn, broker, **common, kind="exit", decision=s.stop_price,
                            arrival=bid, type="limit", limit_price=lim,
                            client_order_id=s.client_order_id.replace("qt-stop-", "qt-gap-"))
            if gap_o is None:
                unarmed.append(s.asset_id)
            continue
        o = _submit(conn, broker, **common, kind="stop", decision=s.stop_price, arrival=bid,
                    type=s.order_type, stop_price=s.stop_price, limit_price=s.limit_price,
                    client_order_id=s.client_order_id)  # fmt: skip
        if o is None:
            unarmed.append(s.asset_id)
        else:
            conn.execute("UPDATE positions SET stop_price = %s WHERE asset_id = %s",
                         (s.stop_price, s.asset_id))  # fmt: skip
    for p in plan.polled:
        conn.execute(
            "UPDATE positions SET stop_price = %s WHERE asset_id = %s",
            (p.stop_price, p.asset_id),
        )
        q = quotes.get(p.symbol)
        q_ok = _quote_ok(q, now, ec, p.asset_class)
        bid = q.get("bid") if q_ok and q else None
        if bid and bid > 0 and p.stop_price >= bid:
            lim = round_price(
                marketable_limit("sell", bid, bid, ec.marketable_pct),
                "sell_limit",
                p.asset_class,
            )
            log.warning(
                "fractional_stop_triggered",
                extra={
                    "symbol": p.symbol,
                    "qty": str(p.qty),
                    "stop": str(p.stop_price),
                    "bid": str(bid),
                },
            )
            fo = _submit(
                conn,
                broker,
                asset_id=p.asset_id,
                proposed_id=None,
                run_id=run_id,
                symbol=p.symbol,
                side="sell",
                qty=p.qty,
                tif="day",
                kind="exit",
                decision=p.stop_price,
                arrival=bid,
                type="limit",
                limit_price=lim,
                client_order_id=p.client_order_id,
            )
            if fo is None:
                unarmed.append(p.asset_id)
    for a in unarmed:
        if (session, a) not in _ALERTED:
            _ALERTED.add((session, a))
            alerts.alert("critical", f"stop_unarmed:{syms[a]}", f"No stop on {syms[a]}",
                         f"{syms[a]} is held with no live broker stop")  # fmt: skip
    return unarmed


def _run_exec(stage: str, settings: Settings, connect, broker, now: datetime | None, body) -> str:
    cfg = settings.config
    cal = TradingCalendar(cfg.calendar)
    now = now or datetime.now(UTC)
    session = now.astimezone(ET).date()
    if not cal.is_session(session):
        return "skipped"
    with run_context(stage, settings, connect) as run, connect() as conn:
        _verify_broker(broker, settings)
        marks = bk.load_marks(conn)
        positions, qty = _sync(conn, broker, cfg, session, run.run_id, marks)
        res = body(conn, cfg, cal, session, now, run.run_id, marks, positions, qty)
        if isinstance(res, str):
            run.status = res
        return run.status


def exec_preopen(settings: Settings, connect, broker, now: datetime | None = None,
                 http=None) -> str:  # fmt: skip
    """09:00: re-arm the DAY stops (crypto stop_limits move), then the live-stress re-run."""

    def body(conn, cfg, cal, session, now, run_id, marks, positions, qty):
        arm_stops(conn, broker, cfg, session, positions, qty, marks, run_id, now=now)
        preopen_rerun(conn, settings, cal, session, now, run_id, broker, marks,
                      http if http is not None else getattr(broker, "http", None))  # fmt: skip

    return _run_exec("exec_preopen", settings, connect, broker, now, body)


class _Discard(Exception):
    """Rolls the re-run's savepoint back: the live mode equals the 18:30 mode."""


def preopen_rerun(conn, settings: Settings, cal: TradingCalendar, session: date, now: datetime,
                  run_id: str, broker, marks: dict, http) -> str:  # fmt: skip
    """D-067: redo the 18:30 decision from its pre-run snapshot with the live pre-open stress
    (live ^VIX, everything else as stored). Kept only when the mode changes; then the new
    proposals supersede the old and the state/positions are the re-run's (counters counted
    once). Any missing piece leaves the 18:30 proposals as they are. Returns what happened."""
    from qt.execution.live_stress import fetch_live_vix, live_stress_score

    ec, cfg = settings.config.execution, settings.config
    prev = cal.previous_session(session)
    pre, then = marks.get("pre"), marks.get("stress")
    if now >= cal.session_open(session):  # exec_place may have sent the 18:30 orders
        log.warning("preopen_rerun_skip", extra={"why": "past the open"})
        return "too_late"
    if not pre or marks.get("session") != prev.isoformat() or then is None or http is None:
        log.warning("preopen_rerun_skip", extra={"why": "no 18:30 snapshot"})
        return "no_snapshot"
    got = fetch_live_vix(http, ec.preopen_vix.url, cfg.features.market.tickers["vix"], now,
                         ec.preopen_vix.max_age_min)  # fmt: skip
    if got is None:
        alerts.alert("warn", "preopen_vix_missing", "No pre-open VIX",
                     "live stress unavailable; the 18:30 proposals stand")  # fmt: skip
        return "no_vix"
    live = live_stress_score(conn, settings, prev, got[0])
    if not math.isfinite(live):
        log.warning("preopen_rerun_skip", extra={"why": "live stress NaN"})
        return "no_stress"
    # ponytail: a fill booked since 18:30 (overnight crypto) would be lost from the snapshot,
    # so then the re-run is not attempted; a positions-merge lifts this if it bites.
    if conn.execute("SELECT 1 FROM fills WHERE ts > %s LIMIT 1", (marks["at"],)).fetchone():
        alerts.alert("warn", "preopen_rerun_blocked", "Stress re-run skipped",
                     f"fills since 18:30; stress {then:.2f} -> {live:.2f} not acted on")
        return "fills_since"
    try:
        with conn.transaction():
            inp, res, synced, qty, unknown, px, atr, stale, _, bought = _decide(
                conn, settings, cal, prev, now, run_id, broker, pre, stress=live)  # fmt: skip
            if stale or res.mode.value == marks.get("mode"):
                raise _Discard
            _save_decision(conn, prev, now, run_id, pre, inp, res, synced, qty, unknown, px, atr,
                           bought)  # fmt: skip
    except _Discard:
        log.info("preopen_rerun_same", extra={"stress": [then, live], "stale": list(stale)})
        return "same_mode"
    alerts.alert("critical", "stress_rerun", "Mode changed pre-open",
                 f"stress {then:.2f} -> {live:.2f}: {marks.get('mode')} -> {res.mode.value}; "
                 f"{len(res.orders)} new proposals replace the 18:30 ones")  # fmt: skip
    return "rerun"


def _proposals(conn, cal: TradingCalendar, session: date) -> list[tuple]:
    """'proposed' rows from the previous session's rules run; anything older is skipped."""
    prev = cal.previous_session(session)
    cutoff = datetime(prev.year, prev.month, prev.day, tzinfo=ET)
    conn.execute("UPDATE proposed_orders SET status = 'skipped' WHERE status = 'proposed' "
                 "AND created_at < %s", (cutoff,))  # fmt: skip
    return conn.execute(
        """SELECT p.proposed_id, p.asset_id, p.side, p.target_w, p.delta_notional, p.reason_code,
                  p.rule_checks, a.ticker, a.asset_class, p.tier
           FROM proposed_orders p JOIN assets a USING (asset_id) WHERE p.status = 'proposed'
           ORDER BY p.side <> 'sell', (p.rule_checks->>'priority')::int NULLS LAST,
                    p.proposed_id"""
    ).fetchall()  # fmt: skip


def _set_prop(conn, pid: int, status: str, note: str | None = None) -> None:
    conn.execute(
        "UPDATE proposed_orders SET status = %s, rule_checks = rule_checks || %s "
        "WHERE proposed_id = %s",
        (status, Jsonb({"exec": note} if note else {}), pid),
    )


def exec_place(settings: Settings, connect, broker, now: datetime | None = None,
               sleep=time.sleep) -> str:  # fmt: skip
    """09:45: price and submit every live proposal, sells first. A held symbol's stop is
    cancelled first (Alpaca reserves the qty for it, and a buy above our own stop is a wash
    trade); exec_fills / the sweep re-arm it once the order is done."""

    def body(conn, cfg, cal, session, now, run_id, marks, positions, qty):
        if is_halted(conn):
            log.warning("exec_place_skipped_halted", extra={"session": session.isoformat()})
            return "halted"
        ec, acct = cfg.execution, broker.account()
        nav, rows = Decimal(str(acct["equity"])), _proposals(conn, cal, session)
        quotes = broker.latest_quotes(sorted({r[7] for r in rows})) if rows else {}
        open_now = broker.open_orders()
        for pid, aid, side, tw, notional, code, checks, sym, cls, prop_tier in rows:
            mk, q = marks.get("px", {}).get(str(aid)), quotes.get(sym)
            if not mk or mk[0] is None or mk[1] is None or q is None:
                _set_prop(conn, pid, "rejected", "no price/ATR/quote")
                continue
            if not _quote_ok(q, now, ec, cls):  # zero/crossed/stale: never price off it
                _set_prop(conn, pid, "rejected", "bad quote (zero, crossed or stale)")
                continue
            if side == "sell" and not qty.get(aid):  # never open a short
                _set_prop(conn, pid, "rejected",
                          f"{Reason.BLOCK_SANITY.value}: sell of an asset not held")
                continue
            info = broker.asset(sym) if cls == "crypto" else {}
            o = ProposedOrder(aid, sym, side, float(checks.get("current_weight") or 0.0),
                              float(tw or 0.0), float(notional), Reason(code),
                              int(checks.get("priority") or 5))  # fmt: skip
            eff_tier = prop_tier or (positions[aid].tier if aid in positions else None)
            bid, ask = q["bid"], q["ask"]
            mid_last = (bid + ask) / 2
            prior_close = Decimal(str(mk[0]))
            atr_dec = Decimal(str(mk[1]))
            ref_price = anchor_ref_price(side, cls, prior_close, mid_last)
            held_stop_add = (
                side == "buy"
                and aid in positions
                and not is_protected(positions[aid], cfg.rules)
            )
            mt_target_q = ec.held_add_target_quantile if held_stop_add else None

            def _mt_limit(
                _order=o,
                _aid=aid,
                _side=side,
                _ref=ref_price,
                _cls=cls,
                _notional=notional,
                _atr=atr_dec,
                _q=q,
                _tq=mt_target_q,
            ) -> Decimal | None:
                from qt.models.market_transformer.job import limit_price_for_order

                val = limit_price_for_order(
                    conn,
                    settings,
                    _aid,
                    _side,
                    float(_ref),
                    asof=now,
                    notional=float(_notional),
                    atr=float(_atr),
                    asset_class=_cls,
                    quote=_q,
                    target_quantile=_tq,
                )
                return None if val is None else Decimal(str(val))

            priced = price_order(
                o, symbol=sym, asset_class=cls, prior_close=prior_close,
                atr=atr_dec, bid=bid, ask=ask, last=mid_last, nav=nav,
                held_qty=qty.get(aid), cfg=ec, tier=eff_tier,
                price_increment=_dec(info.get("price_increment")),
                min_trade_increment=_dec(info.get("min_trade_increment")),
                limit_price_fn=_mt_limit,
            )  # fmt: skip
            if isinstance(priced, Reject):
                _set_prop(conn, pid, "rejected", f"{priced.reason.value}: {priced.detail}")
                continue
            if aid in positions:  # free the reserved qty / avoid the wash-trade 403
                mine = [str(x["id"]) for x in open_now
                        if norm(str(x.get("symbol", ""))) == norm(sym)
                        and _cid_kind(x.get("client_order_id")) == "stop"]  # fmt: skip
                for oid in mine:
                    broker.cancel(oid)
                if mine and not _await_cancel(broker, mine, sleep, ec.cancel_wait_tries,
                                              ec.cancel_wait_pause_sec):
                    log.warning("place_skip_cancel_unconfirmed",
                                extra={"symbol": sym, "ids": mine})
                    _set_prop(conn, pid, "rejected", "stop cancel did not confirm")
                    continue
            kind = "partial" if o.reason == Reason.STOP_PARTIAL else priced.kind
            sent = _submit(conn, broker, asset_id=aid, proposed_id=pid, kind=kind,
                           decision=priced.decision_price, arrival=(bid + ask) / 2, run_id=run_id,
                           symbol=sym, side=side, qty=priced.qty, type="limit", tif=priced.tif,
                           limit_price=priced.limit_price,
                           client_order_id=f"qt-{pid}-{kind}-0")  # fmt: skip
            _set_prop(conn, pid, "submitted" if sent else "rejected")
        pos, qn = _sync(conn, broker, cfg, session, run_id, marks)  # instant fills (crypto)
        arm_stops(conn, broker, cfg, session, pos, qn, marks, run_id, now=now)

    from qt.models.market_transformer.job import clear_artifact_cache

    try:
        return _run_exec("exec_place", settings, connect, broker, now, body)
    finally:
        clear_artifact_cache()


def exec_fills(settings: Settings, connect, broker, now: datetime | None = None) -> str:
    """Every few minutes while XNYS is open: the job prelude books fills; then arm stops."""
    now = now or datetime.now(UTC)
    if not TradingCalendar(settings.config.calendar).is_open_at(now):
        return "skipped"

    def body(conn, cfg, cal, session, now, run_id, marks, positions, qty):
        arm_stops(conn, broker, cfg, session, positions, qty, marks, run_id, now=now)

    return _run_exec("exec_fills", settings, connect, broker, now, body)


def _ts(s) -> datetime:
    return pd.Timestamp(s).to_pydatetime()


def exec_sweep(settings: Settings, connect, broker, now: datetime | None = None,
               sleep=time.sleep) -> str:  # fmt: skip
    """15:30 (close - 30 min on early closes): cancel unfilled equity entries (never chased) and
    crypto entries older than ``crypto_entry_cancel_hours``; turn unfilled equity exits into
    marketable limits; re-arm stops; write portfolio_daily. Stops are only touched by arm_stops."""

    def body(conn, cfg, cal, session, now, run_id, marks, positions, qty):
        if is_halted(conn):
            log.warning("exec_sweep_skipped_halted", extra={"session": session.isoformat()})
            return "halted"
        ec = cfg.execution
        open_orders = broker.open_orders()
        mine = (
            {str(r[0]): r[1:] for r in conn.execute(
                "SELECT alpaca_id, asset_id, proposed_id, kind, side, decision_price FROM orders "
                "WHERE alpaca_id IS NOT NULL AND ("
                "status <> ALL(%s) OR submitted_at >= now() - interval '7 days')",
                (list(_FINAL),),
            )}
            if open_orders
            else {}
        )
        assets = _assets(conn)
        old = now - timedelta(hours=ec.crypto_entry_cancel_hours)
        cancel, convert = [], []
        for o in open_orders:
            hit = mine.get(str(o["id"]))
            if hit is None:
                continue
            aid, pid, kind, side, dec = hit
            if kind == "stop":
                continue
            if assets[aid][1] == "crypto":  # GTC: any crypto order past its 24 h goes
                if _ts(o["submitted_at"]) <= old:
                    cancel.append(str(o["id"]))
            elif kind == "entry":
                cancel.append(str(o["id"]))
            elif kind in ("exit", "partial"):
                convert.append((o, aid, pid, side, dec))
        stuck_ids: set[str] = set()
        ids = cancel + [str(c[0]["id"]) for c in convert]
        for oid in ids:
            broker.cancel(oid)
        if ids and not _await_cancel(broker, ids, sleep, ec.cancel_wait_tries,
                                     ec.cancel_wait_pause_sec):
            id_set = set(ids)
            stuck_ids = {str(o["id"]) for o in broker.open_orders() if str(o["id"]) in id_set}
        apply_fills(conn, broker, cfg, session, run_id, marks)  # fills that raced the cancel
        syms = sorted({assets[c[1]][0] for c in convert})
        quotes = broker.latest_quotes(syms) if syms else {}
        for o, aid, pid, side, dec in convert:
            if str(o["id"]) in stuck_ids:
                log.warning(
                    "sweep_skip_cancel_unconfirmed",
                    extra={"symbol": assets[aid][0], "order_id": str(o["id"])},
                )
                continue
            sym = assets[aid][0]
            done = conn.execute("SELECT filled_qty FROM orders WHERE alpaca_id = %s",
                                (o["id"],)).fetchone()  # fmt: skip
            left = Decimal(str(o["qty"])) - (done[0] if done else Decimal(0))
            q = quotes.get(sym)
            if left <= 0 or not _quote_ok(q, now, ec, "equity"):
                log.warning("sweep_skip", extra={"symbol": sym, "left": str(left)})
                continue
            lim = round_price(marketable_limit(side, q["bid"], q["ask"], ec.marketable_pct),
                              f"{side}_limit", "equity")  # fmt: skip
            _submit(conn, broker, asset_id=aid, proposed_id=pid, kind="sweep", decision=dec,
                    arrival=(q["bid"] + q["ask"]) / 2, run_id=run_id, symbol=sym, side=side,
                    qty=left, type="limit", tif="day", limit_price=lim,
                    client_order_id=f"qt-{pid}-sweep-0" if pid
                    else f"{o['client_order_id']}-sweep")  # fmt: skip
        pos, qn = _sync(conn, broker, cfg, session, run_id, marks)
        arm_stops(conn, broker, cfg, session, pos, qn, marks, run_id, now=now)
        write_portfolio_daily(
            conn, broker, session, pos, run_id, epoch_start=cfg.rules.epoch_start
        )

    return _run_exec("exec_sweep", settings, connect, broker, now, body)


def write_portfolio_daily(
    conn,
    broker,
    session: date,
    positions: dict[int, Position],
    run_id: str,
    *,
    epoch_start: date | None = None,
) -> None:
    """NAV, cash, sleeve weights (Alpaca market values by tier), mode and drawdown, for today."""
    acct = broker.account()
    nav, cash = Decimal(str(acct["equity"])), Decimal(str(acct["cash"]))
    tier = {norm(p.ticker): p.tier for p in positions.values()}
    sleeves: dict[str, float] = {}
    for bp in broker.positions():
        t = tier.get(norm(bp["symbol"]), UNKNOWN)
        sleeves[t] = sleeves.get(t, 0.0) + float(Decimal(str(bp["market_value"])) / nav)
    if epoch_start is not None and session >= epoch_start:
        peak = conn.execute(
            "SELECT max(nav) FROM portfolio_daily WHERE date < %s AND date >= %s",
            (session, epoch_start),
        ).fetchone()[0]
    else:
        peak = conn.execute(
            "SELECT max(nav) FROM portfolio_daily WHERE date < %s",
            (session,),
        ).fetchone()[0]
    peak = max(Decimal(peak), nav) if peak is not None else nav
    st = conn.execute("SELECT state->>'mode' FROM engine_state ORDER BY session DESC, id DESC "
                      "LIMIT 1").fetchone()  # fmt: skip
    conn.execute(
        """INSERT INTO portfolio_daily (date, nav, cash, sleeve_weights, mode, drawdown, run_id)
           VALUES (%s, %s, %s, %s, %s, %s, %s)
           ON CONFLICT (date) DO UPDATE SET nav = EXCLUDED.nav, cash = EXCLUDED.cash,
               sleeve_weights = EXCLUDED.sleeve_weights, mode = EXCLUDED.mode,
               drawdown = EXCLUDED.drawdown, run_id = EXCLUDED.run_id""",
        (session, nav, cash, Jsonb(sleeves), st[0] if st else None,
         float(1 - nav / peak) if peak > 0 else 0.0, run_id),
    )  # fmt: skip


def missed_job(connect, cal: TradingCalendar, stage: str, now: datetime | None = None) -> bool:
    """Watchdog: True (and a critical alert) when ``stage`` has no 'ok' run today on a session."""
    now = now or datetime.now(UTC)
    d = now.astimezone(ET).date()
    if not cal.is_session(d):
        return False
    with connect() as conn:
        ok = conn.execute(
            "SELECT 1 FROM runs WHERE stage = %s AND status = 'ok' AND started_at >= %s LIMIT 1",
            (stage, datetime(d.year, d.month, d.day, tzinfo=ET)),
        ).fetchone()  # fmt: skip
    if ok is None:
        alerts.alert("critical", f"exec_missed:{stage}", f"{stage} missed",
                     f"{stage} has not finished ok today ({d})")  # fmt: skip
    return ok is None
