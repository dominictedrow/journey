"""One rules-engine cycle: the spec's 10 order-generation steps (component doc §4, §6, §7).

``run_cycle(inp, cfg)`` is pure: same input, same orders (the replay test relies on it). Each target
weight carries the reason of the last step that set it; the final diff becomes orders.
"""

from __future__ import annotations

import math
from dataclasses import replace

import pandas as pd

from qt.common.config import ACTIVE_TIERS, CORE_TIERS, RulesCfg
from qt.rules import breakers, constraints, exits, modes, sizing, tiers
from qt.rules.reasons import Reason
from qt.rules.types import (
    Blocked,
    CycleResult,
    EngineInput,
    Mode,
    ProposedOrder,
)

EQUITY_ACTIVE = ("leaders", "standards", "satellites")
FORCED_TRIM_ORDER = ("standards", "satellites", "leaders")  # day-10 trims (§6.3)


def _priority(reason: Reason) -> int:
    """§6.5 classes: 1 breaker/risk-off exits, 2 stops, 3 day-10 trims, 4 rebalances/exits,
    5 entries."""
    if reason.value.startswith("RISK_BREAKER") or reason is Reason.RISK_OFF:
        return 1
    if reason.family == "STOP":
        return 2
    if reason is Reason.OPP_FORCED_DAY10:
        return 3
    if reason.family == "ENTRY":
        return 5
    return 4


class _Targets:
    """Target weight + reason per asset_id. Starts at the current book (hold = no order)."""

    def __init__(self, current: pd.Series) -> None:
        self.w: dict[int, float] = {int(a): float(v) for a, v in current.items()}
        self.why: dict[int, Reason] = {}
        self.locked: set[int] = set()  # exits: later steps can't raise these again

    def set(self, aid: int, w: float, why: Reason, lock: bool = False) -> None:
        if aid in self.locked:
            return
        self.w[aid] = max(0.0, float(w))
        self.why[aid] = why
        if lock:
            self.locked.add(aid)

    def series(self) -> pd.Series:
        return pd.Series(self.w, dtype=float)


def run_cycle(inp: EngineInput, cfg: RulesCfg) -> CycleResult:
    cands, prices = inp.candidates, inp.prices
    orig_positions = dict(inp.book.positions)
    log: dict = {"session": inp.session.isoformat(), "monday": inp.is_monday_cycle}
    blocked: list[Blocked] = []
    current = inp.book.weights(prices)
    nav = inp.book.nav(prices)

    # --- breakers first: a stale critical feed means NO TRADE (default to no trade)
    br = breakers.check_breakers(inp, cfg)
    state = br.state
    log["breakers"] = [r.value for r in br.reasons]
    if br.skip_cycle:
        blocked.append(Blocked(-1, Reason.BLOCK_STALE_FEED, ",".join(inp.stale_feeds)))
        return CycleResult([], blocked, state.mode, current, replace(state, last_cycle=inp.session),
                           dict(inp.book.positions), log)  # fmt: skip

    # --- step 2: cash mode
    md = modes.set_mode(replace(inp, state=state), cfg)
    state = md.state
    log["mode"] = md.mode.value

    # --- step 6 (state part): advance positions, collect exit signals
    positions, signals = exits.exits(replace(inp, state=state), cfg)
    inp = replace(inp, book=replace(inp.book, positions=positions), state=state)

    # --- step 3: tiers (weekly eligibility, supports cadence, today's c and s)
    anchors, state = tiers.select_anchors(inp, cfg)
    inp = replace(inp, state=state)
    sup = tiers.supports(inp, cfg)
    state = sup.state
    inp = replace(inp, state=state)
    tier_of = tiers.map_tiers(inp, anchors, cfg)
    held_tier = pd.Series({a: p.tier for a, p in positions.items()}, dtype=object)
    log["anchors"] = list(anchors)

    by_ticker = {t: int(a) for a, t in cands["ticker"].items()}
    t = _Targets(current)
    # step 6 (orders part) applied first and locked: an exit signal (stop, time, signal) beats every
    # later step, so a stopped name is sold as a stop, never re-sized or switched out
    for sig in signals:
        cur = float(current.get(sig.asset_id, 0.0))
        t.set(sig.asset_id, cur * (1.0 - sig.fraction), sig.reason, lock=True)

    # --- step 4a (part 1): core rule weights, new core entries, and dropped core exits
    sup_ids = {slot: by_ticker[tk] for slot, tk in sup.tickers.items() if tk in by_ticker}
    core_ids = {tk: by_ticker[tk] for tk in cfg.crypto_core_weights if tk in by_ticker}
    core = sizing.core_weights(anchors, sup_ids, core_ids, cfg)
    core_eff: dict[int, float] = {}
    for aid, w in core.items():
        aid = int(aid)
        cur = float(current.get(aid, 0.0))
        slot = next((s for s, i in sup_ids.items() if i == aid), None)
        if slot is not None and not sup.buy_allowed.get(slot, True) and w > cur:
            w = cur  # commodity "bought low" gate: the slot's budget waits in cash
        if aid in core_ids.values():
            if "p_sma200" in cands.columns and aid in cands.index:
                p_sma = cands.at[aid, "p_sma200"]
                if pd.notna(p_sma) and math.isfinite(float(p_sma)) and float(p_sma) < 1.0:
                    w = float(w) * cfg.crypto_core_below_sma200_scale
            w = float(w) * md.crypto_core_scale
        core_eff[aid] = float(w)
        if cur == 0.0 and w > 0:
            t.set(aid, w, Reason.ENTRY_CORE)
    # held core names that are no longer core (anchor dropped, support switched)
    for aid, p in positions.items():
        if p.tier in CORE_TIERS and aid not in core.index:
            why = Reason.EXIT_SUPPORT_SWITCH if p.tier == "supports" else Reason.EXIT_ELIGIBILITY
            t.set(aid, 0.0, why, lock=True)

    # --- step 4b: active tiers by the sizing formula
    scale_eq = md.active_equity_scale * br.active_scale
    scale_cr = md.crypto_risk_scale * br.active_scale
    disagree = breakers.disagreement_scale(cands, cfg)
    # a held active name that became an Anchor/Support is core now: sized once, by the core rule
    held_active = {a for a, p in positions.items() if p.tier in ACTIVE_TIERS
                   and a not in core.index}  # fmt: skip
    for tier in ACTIVE_TIERS:
        scale = scale_cr if tier == "crypto_risk" else scale_eq
        if tier == "asymmetric" and md.mode is Mode.RISK_OFF:
            scale = 0.0
        held = [a for a in held_active if positions[a].tier == tier and a not in t.locked]
        new = [int(a) for a in tier_of.index[tier_of == tier] if int(a) not in positions]
        held_c = cands["c"].reindex(held)  # NaN-c holdings still occupy their slot
        new_c = cands["c"].reindex(new).dropna()
        entries, swaps = constraints.switching_hurdle(new_c, held_c, cfg.tiers[tier].slots, cfg)
        for _new_id, old_id in swaps:
            t.set(old_id, 0.0, Reason.EXIT_SIGNAL, lock=True)
        # entries fill free slots; swaps bring their own new names (the two lists are disjoint)
        members = [a for a in held if a not in t.locked] + list(entries) + [n for n, _ in swaps]
        if not members:
            continue
        c_m, sig_m = cands["c"].reindex(members), cands["sigma_63d"].reindex(members)
        w = sizing.active_weights(tier, c_m, sig_m, cfg, scale)
        w_raw = w if scale >= 1.0 else sizing.active_weights(tier, c_m, sig_m, cfg, 1.0)
        cap = cfg.sizing.max_slot_multiple * cfg.tiers[tier].slot_weight
        swapped_in = {n for n, _ in swaps}
        for aid in members:
            wi, wu = float(w.get(aid, 0.0)), float(w_raw.get(aid, 0.0))
            if aid in positions:
                cur = float(current.get(aid, 0.0))
                if wu <= 0.0:  # no edge (c <= 0.5 or NaN): hold, never add. Only exits.py sells it
                    wu, wi = min(cur, cap), min(cur, cap * scale)
                # a risk label only when the scale (not c) is what cut the name
                risk = wi < cur - 1e-12 and wu >= cur - 1e-9  # unscaled would not have cut it
                t.set(aid, wi, _reduction_reason(md.mode, br) if risk else Reason.REBAL_SIZING)
            else:
                ds = float(disagree.get(aid, 1.0))  # the scale lives in the weight, not the reason
                why = (
                    Reason.ENTRY_SWITCH
                    if aid in swapped_in
                    else (Reason.ENTRY_ASYM if tier == "asymmetric" else Reason.ENTRY_TIER)
                )
                t.set(aid, wi * ds, why)

    # Opportunity mode: the extra cash (target - floor) goes only to the qualifying candidates,
    # on day 1
    if md.mode is Mode.OPPORTUNITY and state.opportunity_day == 1 and md.opportunity_ids:
        extra = (md.cash_target - md.cash_floor) / len(md.opportunity_ids)
        for aid in md.opportunity_ids:
            t.set(aid, t.w.get(aid, 0.0) + extra, Reason.ENTRY_OPPORTUNITY)

    # --- step 4a (part 2): held core band / effective sleeve drift / risk-off crypto_core cut
    sleeve_of = {
        "equity": ("anchors", "supports", *EQUITY_ACTIVE),
        "crypto": ("crypto_core", "crypto_risk"),
    }
    pre_core = t.series()
    eff_targets = pre_core.copy()
    for aid, w in core_eff.items():
        if aid not in t.locked:
            eff_targets.loc[aid] = w
    eff_tier_map = pd.concat([tier_of, held_tier[~held_tier.index.isin(tier_of.index)]])
    for aid in core.index:
        eff_tier_map.loc[aid] = _core_tier(int(aid), anchors, sup_ids, core_ids)
    for aid in md.opportunity_ids:
        if aid not in eff_tier_map.index or pd.isna(eff_tier_map.get(aid)):
            crypto = cands.loc[aid, "asset_class"] == "crypto"
            eff_tier_map.loc[aid] = "crypto_risk" if crypto else "standards"
    drift = _sleeve_drift(pre_core, eff_targets, eff_tier_map, cfg, sleeve_of)
    for aid, w in core_eff.items():
        cur = float(current.get(aid, 0.0))
        if cur == 0.0:
            continue
        sleeve = "crypto" if aid in core_ids.values() else "equity"
        band = max(cfg.bands.core_rel * w, cfg.bands.core_abs)
        risk_cut = (
            aid in core_ids.values()
            and md.mode is Mode.RISK_OFF
            and md.crypto_core_scale < 1.0
            and cur - w > band
        )
        if risk_cut:
            t.set(aid, w, Reason.RISK_OFF)
        elif abs(cur - w) > band and inp.is_monday_cycle:
            t.set(aid, w, Reason.REBAL_CORE_BAND)
        elif drift[sleeve] and abs(cur - w) > 1e-12:
            t.set(aid, w, Reason.REBAL_SLEEVE)

    # --- step 5: vol target on active tiers + crypto risk (core never scaled)
    tgt = t.series()
    k, sigma_p = sizing.vol_target_k(tgt[tgt > 0], inp.returns, cfg)
    log["vol_target"] = {"k": k, "sigma_p": sigma_p}
    if k < 1.0:
        for aid in list(t.w):
            tier = _tier(aid, positions, tier_of)
            if tier in ACTIVE_TIERS and t.w[aid] > 0 and aid not in core.index:
                nw = t.w[aid] * k
                cut = aid in positions and nw < float(current.get(aid, 0.0)) - 1e-12
                t.set(
                    aid, nw, Reason.RISK_VOL_TARGET if cut else t.why.get(aid, Reason.REBAL_SIZING)
                )

    # risk-off: crypto risk and asymmetric to 0 already via scale; tag the cuts
    # --- Opportunity payback (§6.3)
    if md.mode is Mode.OPPORTUNITY and state.opportunity_day > 1:
        _opportunity_payback(t, inp, md, positions, tier_of, current, state.opportunity_day, cfg)

    # --- breaker gates on buys
    if br.exits_only or br.stops_only:
        for aid in list(t.w):
            cur = float(current.get(aid, 0.0))
            why = t.why.get(aid)
            buy = t.w[aid] > cur + 1e-12
            not_stop = why is None or why.family != "STOP"
            if buy or (br.stops_only and not_stop and t.w[aid] < cur):
                t.w[aid] = cur
                t.why.pop(aid, None)

    # --- step 7: hard constraints
    all_tiers = eff_tier_map
    log["tiers"] = {int(a): str(x) for a, x in all_tiers.dropna().items()}  # backtest: new pos tier
    tgt, blk = constraints.apply_constraints(t.series(), all_tiers, inp, cfg)
    blocked += blk
    for aid, w in tgt.items():
        if abs(w - t.w.get(int(aid), 0.0)) > 1e-12:
            t.w[int(aid)] = float(w)  # clipped: keep the original reason, the BLOCK is logged

    # --- step 8: diff, minimum trade
    tgt = t.series()
    delta = tgt.sub(current.reindex(tgt.index).fillna(0.0), fill_value=0.0)
    delta, blk = constraints.min_trade(delta, tgt, cfg)
    blocked += blk

    # --- orders: same-session rule, sanity, priority, cap, cash floor
    orders: list[ProposedOrder] = []
    for aid, d in delta.items():
        aid = int(aid)
        if abs(d) <= 1e-12:
            continue
        why = t.why.get(aid, Reason.REBAL_SIZING)
        side = "buy" if d > 0 else "sell"
        if side == "sell" and why.family == "ENTRY":
            why = Reason.REBAL_SIZING  # a net reduction never carries an entry reason
        if side == "sell" and cfg.block_same_session_round_trip and \
                aid in inp.bought_this_session and not why.is_risk_exit:  # fmt: skip
            blocked.append(Blocked(aid, Reason.BLOCK_SAME_SESSION))
            continue
        cur = float(current.get(aid, 0.0))
        o = ProposedOrder(
            asset_id=aid, ticker=str(cands["ticker"].get(aid, positions[aid].ticker
                                                     if aid in positions else "?")),
            side=side, current_weight=cur, target_weight=cur + float(d),
            notional=abs(float(d)) * nav, reason=why, priority=_priority(why),
            c=float(cands["c"].get(aid)) if aid in cands.index else None,
        )  # fmt: skip
        # fat-finger guard: a buy above max_order x NAV is clipped (the rest comes on later cycles).
        # Sells (risk exits and full exits above all) are never clipped or rejected.
        top = cfg.breakers.max_order * nav
        if side == "buy" and o.notional > top + 1e-9:
            o = replace(o, target_weight=cur + cfg.breakers.max_order, notional=top)
            blocked.append(Blocked(aid, Reason.BLOCK_SANITY, f"clipped to {top:.2f}"))
        orders.append(o)
    orders.sort(key=_order_key)
    kept, cut = orders[: cfg.order_cap], orders[cfg.order_cap :]
    blocked += [Blocked(o.asset_id, Reason.BLOCK_ORDER_CAP, o.reason.value) for o in cut]

    # --- step 10: post-trade book must keep cash >= the mode's floor; drop buys from the back
    kept.sort(key=lambda o: (o.side != "sell", _order_key(o)))
    # the asymmetric slot may dip below the mode's floor, but never below opportunity.cash_floor
    hard_floor = min(md.cash_floor, cfg.modes.opportunity.cash_floor)

    def short() -> bool:
        cash = _cash_after(kept, current)
        asym = sum(o.delta_weight for o in kept if o.reason is Reason.ENTRY_ASYM)
        return cash + asym < md.cash_floor - 1e-9 or cash < hard_floor - 1e-9

    while short():
        buys = [o for o in kept if o.side == "buy"]
        if not buys:
            break
        drop = buys[-1]
        kept.remove(drop)
        blocked.append(Blocked(drop.asset_id, Reason.BLOCK_CASH_FLOOR, drop.reason.value))

    # partial_taken only for partials that really go out (the cap may cut them; retry next cycle)
    sold_partial = {o.asset_id for o in kept if o.reason is Reason.STOP_PARTIAL}
    for aid, p in positions.items():
        if p.partial_taken and aid not in sold_partial and aid in orig_positions:
            positions[aid] = replace(p, partial_taken=orig_positions[aid].partial_taken)

    final = current.copy()
    for o in kept:
        final.loc[o.asset_id] = o.target_weight
    log.update(n_orders=len(kept), n_blocked=len(blocked))
    return CycleResult(kept, blocked, md.mode, final[final > 1e-12], replace(state,
                       last_cycle=inp.session), positions, log)  # fmt: skip


# ---------------------------------------------------------------- helpers
def _order_key(o: ProposedOrder) -> tuple:
    if o.priority in (1, 2):
        return (o.priority, -o.current_weight, o.asset_id)
    if o.priority == 5:
        c = 0.0 if o.c is None or o.c != o.c else o.c  # NaN would make the sort input-ordered
        return (o.priority, -c, -o.target_weight, o.asset_id)
    return (o.priority, -abs(o.delta_weight), o.asset_id)


def _cash_after(orders: list[ProposedOrder], current: pd.Series) -> float:
    w = current.copy()
    for o in orders:
        w.loc[o.asset_id] = o.target_weight
    return 1.0 - float(w.sum())


def _reduction_reason(mode: Mode, br) -> Reason:
    if mode is Mode.RISK_OFF:
        return Reason.RISK_OFF
    if br.active_scale < 1.0:
        return Reason.RISK_BREAKER_DD10
    return Reason.REBAL_SIZING


def _tier(aid: int, positions, tier_of: pd.Series) -> str | None:
    if aid in positions:
        return positions[aid].tier
    return tier_of.get(aid)


def _core_tier(aid: int, anchors, sup_ids, core_ids) -> str:
    if aid in anchors:
        return "anchors"
    if aid in sup_ids.values():
        return "supports"
    return "crypto_core"


def _sleeve_drift(
    current_weights: pd.Series,
    target_weights: pd.Series,
    tier_map: pd.Series,
    cfg: RulesCfg,
    sleeve_of: dict[str, tuple[str, ...]],
) -> dict[str, bool]:
    """True per sleeve when its weight drifted more than bands.sleeve_drift from this cycle's
    effective target sleeve weight (so unallocated active budget in cash is not sleeve drift)."""
    out: dict[str, bool] = {}
    for sleeve, tier_names in sleeve_of.items():
        ids = tier_map.index[tier_map.isin(tier_names)]
        cur_w = float(current_weights.reindex(ids).fillna(0.0).sum())
        tgt_w = float(target_weights.reindex(ids).fillna(0.0).sum())
        out[sleeve] = abs(cur_w - tgt_w) > cfg.bands.sleeve_drift[sleeve]
    return out


def _opportunity_payback(t: _Targets, inp: EngineInput, md, positions, tier_of, current: pd.Series,
                         day: int, cfg: RulesCfg) -> None:  # fmt: skip
    """§6.3: while cash owes the gap, hold back new entries (OPP_NATURAL), trim strength, and on the
    last day force-trim the lowest-c active names (standards, satellites, then leaders)."""
    cands = inp.candidates

    def gap() -> float:
        return md.cash_target - (1.0 - sum(t.w.values()))

    if gap() <= 1e-12:
        return
    for aid in [
        a
        for a in t.w
        if a not in positions and t.w[a] > 0 and _tier(a, positions, tier_of) in ACTIVE_TIERS
    ]:  # no redeployment (not core)
        t.set(aid, 0.0, Reason.OPP_NATURAL)
    active = [a for a, p in positions.items() if p.tier in EQUITY_ACTIVE + ("crypto_risk",)
              and a not in t.locked and t.w.get(a, 0) > 0]  # fmt: skip

    def strong(a: int) -> bool:
        p, px = positions[a], float(cands["price"].get(a, 0.0))
        return bool(cands.get("close_high_n", pd.Series(dtype=bool)).get(a, False)) or \
            px >= p.entry_price * (1 + cfg.opportunity.strength_gain_pct)  # fmt: skip

    def _finite_c(a: int) -> float:
        raw = cands["c"].get(a, 0.0)
        try:
            v = float(raw)
        except (TypeError, ValueError):
            return 0.0
        return v if v == v else 0.0

    by_c = sorted(active, key=lambda a: (_finite_c(a), a))
    for aid in [a for a in by_c if strong(a)]:
        g = gap()
        if g <= 1e-12:
            return
        cut = min(g, t.w[aid])
        t.set(aid, t.w[aid] - cut, Reason.OPP_STRENGTH_TRIM)
    if day >= cfg.opportunity.restore_days:
        order = sorted(active, key=lambda a: (FORCED_TRIM_ORDER.index(positions[a].tier)
                                              if positions[a].tier in FORCED_TRIM_ORDER else 0,
                                              _finite_c(a), a))  # fmt: skip
        for aid in order:
            g = gap()
            if g <= 1e-12:
                return
            cut = min(g, t.w[aid])
            t.set(aid, t.w[aid] - cut, Reason.OPP_FORCED_DAY10)
