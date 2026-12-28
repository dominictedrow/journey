"""Broker stop levels and the daily re-arm plan (docs/components/06_executor.md section 5)."""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal

from qt.common.config import ExecutionCfg, RulesCfg
from qt.execution.pricing import round_price
from qt.rules.types import Position

log = logging.getLogger(__name__)

_STOP_TYPES = {"stop", "stop_limit", "trailing_stop"}


def is_protected(pos: Position, cfg: RulesCfg) -> bool:
    """True for tiers with no broker stop (e.g. ``anchors``, ``defensive``, ``crypto_core``)."""
    return pos.tier != "unknown" and cfg.exits.get(pos.tier) is None


_protected = is_protected


def stop_level(pos: Position, cfg: RulesCfg, unknown_stop_atr: float) -> float | None:
    """Price at/below which check_exit returns STOP_HARD or STOP_TRAIL: the max of every active
    stop line. None for protected tiers or when ATR/peak are unusable. Unrounded."""
    atr, entry, peak = pos.entry_atr, pos.entry_price, pos.peak_price
    if pos.tier == "unknown":
        lines = [entry - unknown_stop_atr * atr]
    else:
        row = cfg.exits.get(pos.tier)
        if row is None:
            return None
        lines = []
        if row.stop_atr is not None:
            lines.append(entry - row.stop_atr * atr)
        if row.trail_from_peak_pct is not None:
            lines.append(peak * (1 - row.trail_from_peak_pct))
        if row.trail_atr is not None:
            if row.partial_at_atr is not None:
                armed = pos.partial_taken
            else:
                armed = peak >= entry + (row.trail_after_gain_atr or 0.0) * atr
            if armed:
                lines.append(peak - row.trail_atr * atr)
    lines = [x for x in lines if math.isfinite(x)]
    return max(lines) if lines else None


def ratchet(prev: float | None, new: float | None) -> float | None:
    """A stop is never lowered."""
    if new is None:
        return None
    return new if prev is None else max(prev, new)


@dataclass(frozen=True)
class StopIntent:
    asset_id: int
    symbol: str
    asset_class: str
    qty: Decimal
    order_type: str  # "stop" (equity/etf, tif "day") | "stop_limit" (crypto, tif "gtc")
    tif: str
    stop_price: Decimal  # on the tick
    limit_price: Decimal | None
    client_order_id: str


@dataclass(frozen=True)
class PolledStopIntent:
    """Fractional equity shares covered by 5-minute intraday quote polling in ``arm_stops``."""

    asset_id: int
    symbol: str
    asset_class: str
    qty: Decimal
    stop_price: Decimal
    client_order_id: str


@dataclass(frozen=True)
class RearmPlan:
    cancels: list[str]  # broker order ids
    submits: list[StopIntent]
    unprotected: list[int]  # should have a stop but cannot get one
    foreign: list[str] = field(default_factory=list)  # non-qt- stop orders, untouched
    polled: list[PolledStopIntent] = field(default_factory=list)  # 5m polled fractional stops


def _norm(sym: str) -> str:
    return sym.replace("/", "").upper()


def rearm_plan(
    positions: dict[int, Position],
    qty: dict[int, Decimal],
    symbols: dict[int, str],
    open_orders: list[dict],
    prev_stops: dict[int, float],
    cfg: RulesCfg,
    exec_cfg: ExecutionCfg,
    atr_now: dict[int, float],
    session: date,
    sells_pending: dict[int, Decimal] | None = None,  # asset -> open qty of our qt- sells
    buys_pending: Iterable[int] = frozenset(),  # assets with a resting qt- buy
    increments: dict[int, Decimal] | None = None,  # crypto price_increment per asset
    used_cids: Iterable[str] = (),  # ids already spent today (Alpaca won't reuse a dead one)
) -> RearmPlan:
    sells = sells_pending or {}
    buys = set(buys_pending)
    used = {str(o.get("client_order_id") or "") for o in open_orders} | set(used_cids)
    cancels: list[str] = []
    submits: list[StopIntent] = []
    unprotected: list[int] = []
    foreign: list[str] = []
    polled: list[PolledStopIntent] = []

    for aid, pos in positions.items():
        sym = symbols[aid]
        stops = [
            o for o in open_orders
            if _norm(str(o.get("symbol", ""))) == _norm(sym)
            and o.get("side") == "sell" and o.get("type") in _STOP_TYPES
        ]  # fmt: skip
        mine = [o for o in stops if str(o.get("client_order_id") or "").startswith("qt-")]
        for o in stops:
            if o not in mine:
                foreign.append(str(o["id"]))
                log.warning("foreign stop order %s on held %s left untouched", o["id"], sym)
        if _protected(pos, cfg):
            continue  # nothing armed, nothing to cancel
        q = qty.get(aid, Decimal(0))
        if q <= 0:
            cancels += [str(o["id"]) for o in mine]
            continue
        if aid in buys:  # wash-trade rule: no stop beside a resting buy; the cycle bounds this
            cancels += [str(o["id"]) for o in mine]
            continue
        q -= sells.get(aid, Decimal(0))  # the pending sell holds its qty; stop the rest
        if q <= 0:  # the sell is the protection
            cancels += [str(o["id"]) for o in mine]
            continue
        atr = pos.entry_atr
        level = stop_level(pos, cfg, exec_cfg.unknown_position_stop_atr)
        target = ratchet(prev_stops.get(aid), level)
        if target is None or not (math.isfinite(atr) and atr > 0):
            cancels += [str(o["id"]) for o in mine]
            unprotected.append(aid)
            continue
        crypto = pos.asset_class == "crypto"
        inc = (increments or {}).get(aid)
        if crypto and inc is None:
            cancels += [str(o["id"]) for o in mine]
            unprotected.append(aid)
            continue
        stop_px = round_price(Decimal(str(target)), "sell_stop", pos.asset_class, inc)
        if not crypto:
            whole = Decimal(int(math.floor(q)))
            frac = q - whole
            if exec_cfg.fractional_equities:
                if frac > 0:
                    fn = 0
                    while (fcid := f"qt-fstop-{aid}-{session:%Y%m%d}-{fn}") in used:
                        fn += 1
                    used.add(fcid)
                    polled.append(
                        PolledStopIntent(aid, sym, pos.asset_class, frac, stop_px, fcid)
                    )
                if whole < 1:
                    cancels += [str(o["id"]) for o in mine]
                    continue
                q = whole
            else:
                if whole < 1:
                    log.warning(
                        "equity_stop_skipped_subshare",
                        extra={"symbol": sym, "qty": str(q)},
                    )
                    cancels += [str(o["id"]) for o in mine]
                    unprotected.append(aid)
                    continue
                q = whole
        limit = None
        if crypto:
            a = atr_now.get(aid)
            a = a if a is not None and math.isfinite(a) and a > 0 else atr
            raw = stop_px - Decimal(str(exec_cfg.crypto_stop_limit_atr * a))
            limit = round_price(raw, "stop_limit_limit", "crypto", inc) if raw > 0 else None
            if limit is None or limit <= 0:
                cancels += [str(o["id"]) for o in mine]
                unprotected.append(aid)
                continue
        otype = "stop_limit" if crypto else "stop"
        keep = next(
            (
                o for o in mine
                if o.get("type") == otype and Decimal(str(o.get("qty"))) == q
                and o.get("stop_price") is not None and Decimal(str(o["stop_price"])) == stop_px
            ),
            None,
        )  # fmt: skip
        if keep is not None:  # already armed at this level: no churn
            cancels += [str(o["id"]) for o in mine if o is not keep]
            continue
        cancels += [str(o["id"]) for o in mine]
        n = 0
        while (cid := f"qt-stop-{aid}-{session:%Y%m%d}-{n}") in used:
            n += 1
        used.add(cid)
        submits.append(
            StopIntent(
                aid, sym, pos.asset_class, q, otype, "gtc" if crypto else "day",
                stop_px, limit, cid,
            )
        )  # fmt: skip
    return RearmPlan(cancels, submits, unprotected, foreign, polled)
