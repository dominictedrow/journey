"""Weekly eligibility, tier mapping and the Supports regime cadence (spec "Tier map", "Tier
eligibility"; component doc §6.1, §6.2). Worker W2."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date, timedelta

import pandas as pd

from qt.common.config import RulesCfg
from qt.rules.reasons import Reason
from qt.rules.types import EngineInput, EngineState

TIER_PRIORITY = ("anchors", "leaders", "standards", "satellites")  # highest tier wins
_ACTIVE = ("leaders", "standards", "satellites", "asymmetric", "crypto_risk")
_EPS = 1e-9  # float tolerance on rank comparisons


def s_percentile(candidates: pd.DataFrame) -> pd.Series:
    """Percentile rank of s in (0, 1] within each asset class (1 = best). NaN s -> NaN.
    "s in the top X%" means inin_top(s_percentile, X)."""
    return candidates.groupby("asset_class")["s"].rank(pct=True)


def in_top(pct: pd.Series, fraction: float) -> pd.Series:
    """Top `fraction` by percentile rank: strictly above 1 - fraction, so the top 10% of 10 names
    is 1 name and of 20 names is 2 (`>=` would let the next name in at exactly 0.9)."""
    return pct > 1 - fraction + _EPS


def _col(df: pd.DataFrame, name: str) -> pd.Series:
    """A candidate column, or all-NaN when the optional column is absent."""
    return df[name] if name in df.columns else pd.Series(float("nan"), index=df.index)


def anchor_eligible(candidates: pd.DataFrame, cfg: RulesCfg) -> pd.Series:
    """bool per asset_id: every Anchor criterion holds (equities only; missing data -> False)."""
    a = cfg.eligibility.anchors
    c = candidates
    lo, hi = a.beta_range
    ok = (
        (c["asset_class"] == "equity")
        & (_col(c, "market_cap_usd") >= a.min_market_cap_usd)
        & (_col(c, "vol_252d") <= a.max_vol_252d)
        & (_col(c, "beta_252d") >= lo)
        & (_col(c, "beta_252d") <= hi)
        & (_col(c, "fcf_pos_quarters") >= a.fcf_positive_quarters)
        & (_col(c, "fcf_margin") >= a.min_fcf_margin)
        & (_col(c, "net_debt_ebitda") <= a.max_net_debt_ebitda)
        & (_col(c, "quality_rank") >= a.min_quality_rank)
    )
    return ok.fillna(False).astype(bool)


def _min_history(df: pd.DataFrame, cfg: RulesCfg) -> pd.Series:
    mh = cfg.eligibility.min_history_days
    need = df["asset_class"].map(lambda k: mh["crypto" if k == "crypto" else "equity"])
    return df["history_days"] >= need


def select_anchors(inp: EngineInput, cfg: RulesCfg) -> tuple[tuple[int, ...], EngineState]:
    """Monday cycles (or non-Monday backfill when st.anchors is empty): update anchor_fail_weeks for
    the
    incumbents (inp.state.anchors), drop an incumbent once it has failed replace_after_fail_weeks
    weeks
    running, then fill free slots with the top eligible names by quality_rank + low_vol_rank. Fewer
    eligible names than slots leaves slots empty (cash). Returns (anchors, updated state)."""
    st = inp.state
    if not inp.is_monday_cycle and len(st.anchors) > 0:
        return st.anchors, st
    cand = inp.candidates
    elig = anchor_eligible(cand, cfg)
    limit = cfg.eligibility.anchors.replace_after_fail_weeks
    fails: dict[int, int] = {}
    kept: list[int] = []
    for a in st.anchors:
        if a in elig.index and elig[a]:
            kept.append(a)
            continue
        n = st.anchor_fail_weeks.get(a, 0) + 1
        if n < limit:
            kept.append(a)
            fails[a] = n
    free = cfg.tiers["anchors"].slots - len(kept)
    if free > 0:
        tradable = cand["tradable"].fillna(False).astype(bool)
        pool = cand[elig & tradable & _min_history(cand, cfg) & ~cand.index.isin(kept)]
        score = (_col(pool, "quality_rank") + _col(pool, "low_vol_rank")).dropna()
        kept += [int(a) for a in score.sort_values(ascending=False, kind="stable").index[:free]]
    anchors = tuple(kept)
    return anchors, replace(st, anchors=anchors, anchor_fail_weeks=fails)


def _qualifies(df: pd.DataFrame, cfg: RulesCfg) -> dict[str, pd.Series]:
    """bool Series per non-anchor tier (criteria only; no history or held logic)."""
    el = cfg.eligibility
    pct = s_percentile(df)
    equity = df["asset_class"] == "equity"
    crypto = df["asset_class"] == "crypto"
    out = {
        "leaders": equity
        & (df["c"] >= el.leaders.min_c)
        & in_top(pct, el.leaders.s_top_fraction)
        & (_col(df, "momentum_rank") >= el.leaders.min_momentum_rank)
        & (_col(df, "quality_rank") >= el.leaders.min_quality_rank),
        "standards": equity
        & (df["c"] >= el.standards.min_c)
        & in_top(pct, el.standards.s_top_fraction),
        "satellites": equity
        & (df["c"] >= el.satellites.min_c)
        & in_top(pct, el.satellites.s_top_fraction)
        & (_col(df, "value_rank") >= el.satellites.min_value_rank),
        "crypto_risk": crypto
        & (df["c"] >= el.crypto_risk.min_c)
        & (df["adv_usd"] >= el.crypto_risk.min_adv_30d_usd),
    }
    asy = el.asymmetric
    reward = _col(df, "p_up") * _col(df, "upper_barrier")
    risk = _col(df, "p_down") * _col(df, "lower_barrier")
    sig = df["sigma_63d"]
    # the sqrt(h) of the 1-week expected move cancels in the ratio to the universe median
    out["asymmetric"] = (
        (equity | crypto)
        & (df["c"] >= asy.min_c)
        & in_top(pct, asy.s_top_fraction)
        & (risk > 0)
        & (reward / risk >= asy.min_reward_risk)
        & _move_ok(sig, asy.min_move_vs_median)
        & (_col(df, "catalyst_days_ago") <= asy.catalyst_days)
        & (_col(df, "news_shock_pct") >= asy.min_news_shock_pct)
        & (~crypto | (df["adv_usd"] >= el.crypto_risk.min_adv_30d_usd))
    )
    return {k: v.fillna(False).astype(bool) for k, v in out.items()}


def _move_ok(sig: pd.Series, min_ratio: float) -> pd.Series:
    """sig / median(sig) >= min_ratio; a zero or NaN median means no usable universe move: False."""
    med = sig.median()
    if not med > 0:
        return pd.Series(False, index=sig.index)
    return sig / med >= min_ratio


def map_tiers(inp: EngineInput, anchors: tuple[int, ...], cfg: RulesCfg) -> pd.Series:
    """asset_id -> tier for the given anchors plus every candidate that qualifies for leaders,
    standards, satellites, crypto_risk or the asymmetric slot. Highest tier wins (TIER_PRIORITY);
    one
    tier per ticker. Held active names keep their current tier (inp.book.positions[...].tier). NEW
    entries need history_days >= eligibility.min_history_days for their class (§6.1). Untradable
    names
    and ETFs/crypto core tickers never get an active tier. Crypto risk also needs adv_usd >=
    min_adv_30d_usd. The asymmetric slot takes at most one name meeting every condition in
    eligibility.asymmetric (needs the optional asymmetric columns; missing -> never). Candidates are
    not capped to the slot count here (the engine ranks by c within each tier)."""
    df = inp.candidates
    q = _qualifies(df, cfg)
    hist = _min_history(df, cfg)
    held = inp.book.positions
    usable = (
        df["tradable"].fillna(False).astype(bool)
        & (df["asset_class"] != "etf")
        & ~df["ticker"].isin(cfg.crypto_core_weights)
    )
    tiers: dict[int, str] = {}
    for a in df.index[usable]:
        a = int(a)
        if a in anchors:
            tiers[a] = "anchors"
        elif a in held and held[a].tier in _ACTIVE:
            tiers[a] = held[a].tier
        else:
            for t in (*TIER_PRIORITY[1:], "crypto_risk"):
                if q[t][a] and hist[a]:
                    tiers[a] = t
                    break
    # asymmetric: at most one name. A held one stays; else the best new qualifier (highest c).
    if "asymmetric" not in tiers.values():
        pool = df[usable & q["asymmetric"] & hist & ~df.index.isin(list(anchors) + list(held))]
        if len(pool):
            best = pool.sort_values(["c", "s"], ascending=False, kind="stable").index[0]
            tiers[int(best)] = "asymmetric"
    return pd.Series(tiers, dtype=object)


def is_regime_week(monday: date, cfg: RulesCfg) -> bool:
    """((monday - cadence_anchor).days // 7) % regime_read_every_weeks == 0."""
    s = cfg.supports
    return ((monday - s.cadence_anchor).days // 7) % s.regime_read_every_weeks == 0


def is_act_week(monday: date, cfg: RulesCfg) -> bool:
    """The week act_lag_weeks after a regime week."""
    s = cfg.supports
    weeks = (monday - s.cadence_anchor).days // 7
    return (weeks - s.act_lag_weeks) % s.regime_read_every_weeks == 0


@dataclass(frozen=True)
class SupportsDecision:
    tickers: dict[str, str]  # slot (bond, commodity, broad) -> ticker it should hold now
    buy_allowed: dict[str, bool]  # commodity "bought low" gate; bond/broad always True
    # (slot, old ticker, new ticker) -> EXIT_SUPPORT_SWITCH
    switches: tuple[tuple[str, str, str], ...]
    reasons: tuple[Reason, ...]
    state: EngineState  # supports_read / supports_set updated


def _supports_for(quadrant: str | None, stress: bool, cfg: RulesCfg) -> dict[str, str]:
    s = cfg.supports
    bond = s.bond["hmm_stress"] if stress else s.bond.get(quadrant, s.bond["default"])
    return {
        "bond": bond,
        "commodity": s.commodity.get(quadrant, s.commodity["default"]),
        "broad": s.broad,
    }


def supports(inp: EngineInput, cfg: RulesCfg) -> SupportsDecision:
    """§6.2. Weeks are ISO weeks of inp.session, keyed by that week's Monday date; only Monday
    cycles
    (inp.is_monday_cycle, which already handles a holiday Monday) act. A regime-week cycle stores
    regime.quadrant in supports_read. An act-week cycle switches bond and commodity if supports_read
    differs from supports_set, and checks the TLT-in-HMM-stress override (hmm_stress >=
    supports.hmm_stress_threshold). supports_set None (first run) sets directly from the quadrant.
    The
    commodity gate: buy/add only when p_sma200 <= commodity_buy_max_p_sma200 or mr_z <=
    commodity_buy_max_mr_z, checked every Monday cycle."""
    sc = cfg.supports
    state = inp.state
    monday = inp.session - timedelta(days=inp.session.weekday())
    act = False
    stress = False
    if inp.is_monday_cycle:
        if is_regime_week(monday, cfg):
            state = replace(state, supports_read=inp.regime.quadrant)
        if state.supports_set is None:  # first run: set directly from the quadrant
            state = replace(
                state, supports_set=inp.regime.quadrant, supports_read=inp.regime.quadrant
            )
        elif is_act_week(monday, cfg):
            act = True
            if state.supports_read is not None:
                state = replace(state, supports_set=state.supports_read)
            stress = inp.regime.hmm_stress >= sc.hmm_stress_threshold
    base = _supports_for(state.supports_set or inp.regime.quadrant, stress, cfg)
    tickers = dict(base)
    held = {p.ticker for p in inp.book.positions.values()}
    switches: list[tuple[str, str, str]] = []
    for slot in ("bond", "commodity"):
        cur = sorted({*getattr(sc, slot).values()} & held)
        if not cur:
            continue
        if act:
            if cur[0] != base[slot]:
                switches.append((slot, cur[0], base[slot]))
        else:
            tickers[slot] = cur[0]  # off act weeks Supports are long holds: keep what is held
    c = inp.candidates
    row = c[c["ticker"] == tickers["commodity"]]
    gate = False
    if len(row):
        p, z = row.iloc[0].get("p_sma200"), row.iloc[0].get("mr_z")
        gate = bool(
            (pd.notna(p) and p <= sc.commodity_buy_max_p_sma200)
            or (pd.notna(z) and z <= sc.commodity_buy_max_mr_z)
        )
    return SupportsDecision(
        tickers=tickers,
        buy_allowed={"bond": True, "commodity": gate, "broad": True},
        switches=tuple(switches),
        reasons=tuple(Reason.EXIT_SUPPORT_SWITCH for _ in switches),
        state=state,
    )
