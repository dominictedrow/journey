"""Reconcile the DB positions with Alpaca's (06_executor.md section 6). Alpaca wins."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field, replace
from datetime import date
from decimal import Decimal

import psycopg
from psycopg.types.json import Jsonb

from qt.common import alerts
from qt.rules.types import Position

log = logging.getLogger("qt.execution.reconcile")


@dataclass
class Diff:
    added: list[int] = field(default_factory=list)  # Alpaca has it, the DB did not
    removed: list[int] = field(default_factory=list)  # the DB had it, Alpaca does not
    changed: list[tuple[int, Decimal, Decimal]] = field(default_factory=list)  # (aid, db, alpaca)
    unknown_symbols: list[str] = field(default_factory=list)

    @property
    def empty(self) -> bool:
        return not (self.added or self.removed or self.changed or self.unknown_symbols)


def norm(sym: str) -> str:
    """Alpaca returns crypto as BTCUSD, the DB has BTC/USD: compare without the slash."""
    return sym.replace("/", "").upper()


def _recent_order_tier(conn: psycopg.Connection, asset_id: int) -> str | None:
    """If we submitted a non-dead buy order for asset_id in the last 24h, inherit its tier.

    Prevents the Alpaca instant-fill race where /v2/positions already reflects a fill
    before /v2/account/activities/FILL publishes it.
    """
    row = conn.execute(
        """SELECT po.tier
           FROM orders o
           JOIN proposed_orders po ON po.proposed_id = o.proposed_id
           WHERE o.asset_id = %s
             AND o.side = 'buy'
             AND po.tier IS NOT NULL
             AND o.status NOT IN ('rejected', 'canceled', 'expired')
             AND o.submitted_at >= now() - interval '24 hours'
           ORDER BY o.submitted_at DESC, o.order_id DESC
           LIMIT 1""",
        (asset_id,),
    ).fetchone()
    return str(row[0]) if row and row[0] else None


def reconcile(
    conn: psycopg.Connection,
    broker_positions: list[dict],
    db_positions: dict[int, Position],
    *,
    session: date,
    run_id: str,
    atr_now: dict[int, float],
    tol: float,
) -> tuple[dict[int, Position], dict[int, Decimal], Diff]:
    # ponytail: on a reused ticker the tradable/newest asset row wins; fine for the live universe
    ids = {
        norm(t): (a, t, c)
        for a, t, c in conn.execute(
            "SELECT asset_id, ticker, asset_class FROM assets ORDER BY alpaca_tradable, asset_id"
        )
    }
    diff, synced, qty = Diff(), {}, {}
    for bp in broker_positions:
        q = Decimal(str(bp["qty"]))
        if q == 0:
            continue
        hit = ids.get(norm(bp["symbol"]))
        if hit is None:
            diff.unknown_symbols.append(bp["symbol"])
            alerts.alert("critical", "reconcile_unknown_symbol",
                         f"Alpaca holds {bp['symbol']}, not in assets", f"qty {q}")  # fmt: skip
            continue
        aid, ticker, cls = hit
        old = db_positions.get(aid)
        if old is None:
            px = float(bp["avg_entry_price"])
            inferred_tier = _recent_order_tier(conn, aid)
            tier = inferred_tier or "unknown"
            synced[aid] = Position(
                asset_id=aid, ticker=ticker, asset_class=cls, tier=tier, qty=float(q),
                entry_date=session, entry_price=px, entry_atr=atr_now.get(aid, math.nan),
                peak_price=px,
            )  # fmt: skip
            diff.added.append(aid)
            if inferred_tier is not None:
                log.info(
                    "reconcile_inherited_tier",
                    extra={"asset_id": aid, "ticker": ticker, "tier": inferred_tier, "qty": str(q)},
                )
            else:
                alerts.alert("critical", "reconcile_unknown_position", f"Unknown position {ticker}",
                             f"Alpaca holds {q} {ticker}; the DB had none")  # fmt: skip
        else:
            dq = Decimal(str(old.qty))
            if abs(dq - q) > Decimal(str(tol)):
                diff.changed.append((aid, dq, q))
                synced[aid] = replace(old, qty=float(q))
            else:
                synced[aid], q = old, dq
        qty[aid] = q
    diff.removed = [a for a in db_positions if a not in synced]
    if not diff.empty:
        details = {
            "db": {p.ticker: str(Decimal(str(p.qty))) for p in db_positions.values()},
            "alpaca": {bp["symbol"]: str(bp["qty"]) for bp in broker_positions},
            "diff": {"added": diff.added, "removed": diff.removed,
                     "changed": [[a, str(x), str(y)] for a, x, y in diff.changed],
                     "unknown_symbols": diff.unknown_symbols},
        }  # fmt: skip
        conn.execute(
            "INSERT INTO risk_events (type, details, run_id) VALUES ('reconcile_diff', %s, %s)",
            (Jsonb(details), run_id),
        )
        log.warning("reconcile diff: %s", details["diff"])
    return synced, qty, diff
