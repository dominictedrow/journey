"""Order pricing (06_executor.md section 4). Pure functions, all money in Decimal.

Rounding direction rule: never pay more or receive less than intended, and never put a protective
stop below its computed level. So buy limits and crypto stop-limit limit prices round DOWN; sell
limits and sell stops round UP.
"""
from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from decimal import ROUND_DOWN, ROUND_UP, Decimal, InvalidOperation

from qt.common.config import ExecutionCfg
from qt.rules.reasons import Reason
from qt.rules.types import ProposedOrder

log = logging.getLogger(__name__)

URGENT: frozenset[Reason] = frozenset({
    Reason.STOP_HARD, Reason.STOP_TRAIL, Reason.RISK_BREAKER_DD10,
    Reason.RISK_BREAKER_DD20, Reason.RISK_OFF, Reason.RISK_VOL_TARGET,
})

PROTECTED_TIERS: frozenset[str] = frozenset({"anchors", "supports", "crypto_core"})

_ROUNDING = {
    "buy_limit": ROUND_DOWN,
    "stop_limit_limit": ROUND_DOWN,
    "sell_limit": ROUND_UP,
    "sell_stop": ROUND_UP,
}


def _d(x) -> Decimal:
    return x if isinstance(x, Decimal) else Decimal(str(x))


def _valid_override(raw_override: Decimal | float | None) -> Decimal | None:
    if raw_override is None or isinstance(raw_override, bool):
        return None
    try:
        d = _d(raw_override)
    except (InvalidOperation, ValueError, TypeError):
        return None
    if not d.is_finite() or d <= 0:
        return None
    return d


def tick(price: Decimal, asset_class: str, price_increment: Decimal | None = None) -> Decimal:
    if asset_class == "crypto":
        if price_increment is None:
            raise ValueError("crypto requires price_increment")
        return price_increment
    return Decimal("0.01") if price >= 1 else Decimal("0.0001")


def round_price(price: Decimal, role: str, asset_class: str,
                price_increment: Decimal | None = None) -> Decimal:
    """Quantize to the tick. role: buy_limit | sell_limit | sell_stop | stop_limit_limit."""
    step = tick(price, asset_class, price_increment)
    return ((price / step).to_integral_value(_ROUNDING[role]) * step).quantize(step)


def anchor_ref_price(
    side: str, asset_class: str, prior_close: Decimal, last: Decimal
) -> Decimal:
    """Anchor limit pricing to live ``last`` (mid) when ``prior_close`` is stale.

    - Crypto trades 24/7, so yesterday's UTC close can be many hours old -> always use ``last``.
    - Equities/ETFs: on a gap-up buy (``last > prior_close``), anchor to ``last`` so the buy
      limit is never further below live mid than the predicted offset; on a gap-down buy keep
      ``prior_close`` (preserving favorable dip fills). Symmetrically for sells, anchor to
      ``min(prior_close, last)`` on gap-downs.
    """
    if asset_class == "crypto":
        return last
    if side == "buy":
        return max(prior_close, last)
    return min(prior_close, last)


def entry_limit(side: str, prior_close: Decimal, atr: Decimal, k) -> Decimal:
    off = _d(k) * atr
    p = prior_close - off if side == "buy" else prior_close + off
    if p <= 0:
        raise ValueError(f"entry limit {p} <= 0")
    return p


def marketable_limit(side: str, bid: Decimal, ask: Decimal, pct) -> Decimal:
    pct = _d(pct)
    return ask * (1 + pct) if side == "buy" else bid * (1 - pct)


def qty_for(notional: Decimal, price: Decimal, decimals: int,
            min_trade_increment: Decimal | None = None) -> Decimal:
    q = (notional / price).quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_DOWN)
    if min_trade_increment:
        q = (q / min_trade_increment).to_integral_value(ROUND_DOWN) * min_trade_increment
    return q


@dataclass(frozen=True)
class PricedOrder:
    symbol: str
    side: str
    qty: Decimal
    order_type: str  # "limit"
    tif: str  # "day" | "gtc"
    limit_price: Decimal
    kind: str  # "entry" | "exit"
    urgent: bool
    decision_price: Decimal


@dataclass(frozen=True)
class Reject:
    reason: Reason
    detail: str


def price_order(o: ProposedOrder, *, symbol: str, asset_class: str, prior_close: Decimal,
                atr: Decimal, bid: Decimal, ask: Decimal, last: Decimal, nav: Decimal,
                held_qty: Decimal | None, cfg: ExecutionCfg,
                tier: str | None = None,
                price_increment: Decimal | None = None,
                min_trade_increment: Decimal | None = None,
                limit_price_override: Decimal | float | None = None,
                limit_price_fn: Callable[[], Decimal | float | None] | None = None,
                ) -> PricedOrder | Reject:
    notional = _d(o.notional)
    if notional < _d(cfg.min_notional_usd):
        return Reject(Reason.BLOCK_MIN_TRADE, f"notional {notional} below minimum")
    max_order_notional = _d(cfg.max_order_nav_frac) * nav
    if notional > max_order_notional:
        return Reject(Reason.BLOCK_SANITY, f"notional {notional} above NAV cap")
    urgent = o.reason in URGENT
    if urgent:
        raw = marketable_limit(o.side, bid, ask, cfg.marketable_pct)
    else:
        override = _valid_override(limit_price_override)
        if override is None and limit_price_fn is not None:
            try:
                override = _valid_override(limit_price_fn())
            except Exception:
                log.warning("limit_price_fn_failed", extra={"symbol": symbol}, exc_info=True)
                override = None
        ref = anchor_ref_price(o.side, asset_class, prior_close, last)
        raw = (override if override is not None
               else entry_limit(o.side, ref, atr, cfg.entry_limit_atr))
    limit = round_price(raw, f"{o.side}_limit", asset_class, price_increment)
    if limit <= 0 or abs(limit - last) / last > _d(cfg.max_limit_dev_from_last):
        return Reject(Reason.BLOCK_SANITY, f"limit {limit} too far from last {last}")
    step = min_trade_increment if asset_class == "crypto" else None
    raw_qty = qty_for(notional, limit, cfg.qty_decimals, step)
    qty = raw_qty
    resolved_tier = tier if tier is not None else getattr(o, "tier", None)
    if resolved_tier is None and isinstance(getattr(o, "rule_checks", None), dict):
        resolved_tier = o.rule_checks.get("tier")
    if asset_class != "crypto":
        if qty >= 1:
            qty = qty.to_integral_value(rounding=ROUND_DOWN)
        elif cfg.fractional_equities:
            if o.side == "buy" and qty * limit < _d(cfg.min_notional_usd):
                return Reject(Reason.BLOCK_MIN_TRADE, f"order value {qty * limit} below minimum")
        elif o.side == "buy" and resolved_tier not in PROTECTED_TIERS:
            if qty >= Decimal("0.5") and Decimal(1) * limit <= max_order_notional:
                qty = Decimal(1)
            else:
                qty = Decimal(0)
                return Reject(Reason.BLOCK_MIN_TRADE, "stop-bearing equity < 1 whole share")
    if (
        o.side == "sell"
        and held_qty is not None
        and (o.target_weight <= 1e-12 or raw_qty >= held_qty or qty >= held_qty)
    ):
        qty = held_qty
    if qty <= 0:
        return Reject(Reason.BLOCK_MIN_TRADE, "quantity rounds to zero")
    return PricedOrder(symbol, o.side, qty, "limit", "gtc" if asset_class == "crypto" else "day",
                       limit, "entry" if o.side == "buy" else "exit", urgent, prior_close)
