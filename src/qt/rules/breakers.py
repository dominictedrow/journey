"""Circuit breakers (spec "Circuit breakers"). Worker W1."""

from __future__ import annotations

from dataclasses import dataclass, replace

import pandas as pd

from qt.common.config import RulesCfg
from qt.rules.reasons import Reason
from qt.rules.types import EngineInput, EngineState, ProposedOrder

_EPS = 1e-12  # float tolerance so a drop of exactly the threshold fires


@dataclass(frozen=True)
class BreakerDecision:
    skip_cycle: bool  # a critical feed is stale -> NO TRADE (BLOCK_STALE_FEED)
    exits_only: bool  # the previous cycle's NAV fell >= daily_loss: no entries or adds this cycle
    stops_only: bool  # drawdown >= dd_stops_only (or a pending manual reset): only stop exits
    active_scale: float  # 1.0, or dd_scale_factor once the drawdown >= dd_scale
    # breakers that fired: RISK_BREAKER_DD10, RISK_BREAKER_DD20, BLOCK_STALE_FEED
    reasons: tuple[Reason, ...]
    state: EngineState  # exits_only_next and manual_reset_required updated


def check_breakers(inp: EngineInput, cfg: RulesCfg) -> BreakerDecision:
    """From inp.book (nav at inp.prices, prev_nav, peak_nav), inp.state and inp.stale_feeds.

    - Daily loss: nav <= prev_nav * (1 - daily_loss) sets state.exits_only_next; the NEXT cycle runs
      exits_only (and clears the flag). prev_nav <= 0 means no history: never fires.
    - Drawdown from max(peak_nav, nav): >= dd_scale -> active_scale = dd_scale_factor
      (RISK_BREAKER_DD10);
      >= dd_stops_only -> stops_only and manual_reset_required (RISK_BREAKER_DD20). The reset is
      manual:
      once set it stays set regardless of later NAV.
    - Any stale feed -> skip_cycle (BLOCK_STALE_FEED); nothing else matters that cycle.
    """
    b, st = cfg.breakers, inp.state
    if inp.stale_feeds:
        # ponytail: a skipped cycle leaves the carried flags untouched (no clearing, no new fires)
        return BreakerDecision(
            True, st.exits_only_next, st.manual_reset_required, 1.0, (Reason.BLOCK_STALE_FEED,), st
        )
    nav = inp.book.nav(inp.prices)
    prev = inp.book.prev_nav
    fired_today = prev > 0 and (prev - nav) / prev >= b.daily_loss - _EPS
    peak = max(inp.book.peak_nav, nav)
    dd = (peak - nav) / peak if peak > 0 else 0.0
    stops_only = st.manual_reset_required or dd >= b.dd_stops_only - _EPS
    scale_on = dd >= b.dd_scale - _EPS
    reasons: list[Reason] = []
    if scale_on:
        reasons.append(Reason.RISK_BREAKER_DD10)
    if stops_only:
        reasons.append(Reason.RISK_BREAKER_DD20)
    return BreakerDecision(
        skip_cycle=False,
        exits_only=st.exits_only_next,
        stops_only=stops_only,
        active_scale=b.dd_scale_factor if scale_on else 1.0,
        reasons=tuple(reasons),
        state=replace(st, exits_only_next=fired_today, manual_reset_required=stops_only),
    )


def disagreement_scale(candidates: pd.DataFrame, cfg: RulesCfg) -> pd.Series:
    """Per asset_id entry scale: disagree_scale where p_up_std > disagree_max_std, else 1.0.
    Missing column or NaN -> 1.0 (the baseline has no base models)."""
    ones = pd.Series(1.0, index=candidates.index)
    if "p_up_std" not in candidates:
        return ones
    b = cfg.breakers
    return ones.mask(candidates["p_up_std"] > b.disagree_max_std, b.disagree_scale)


def order_sanity(
    order: ProposedOrder, nav: float, last_price: float, limit_price: float | None, cfg: RulesCfg
) -> Reason | None:
    """BLOCK_SANITY if order.notional > max_order * nav, or a limit price is given and
    |limit_price / last_price - 1| > max_limit_dev; else None."""
    b = cfg.breakers
    if order.notional > b.max_order * nav:
        return Reason.BLOCK_SANITY
    if limit_price is not None and abs(limit_price / last_price - 1.0) > b.max_limit_dev + _EPS:
        return Reason.BLOCK_SANITY
    return None
