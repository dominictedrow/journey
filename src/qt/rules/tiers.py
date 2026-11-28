"""Weekly eligibility, tier mapping and the Supports regime cadence (spec "Tier map", "Tier
eligibility"; component doc §6.1, §6.2). Worker W2."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd

from qt.common.config import RulesCfg
from qt.rules.reasons import Reason
from qt.rules.types import EngineInput, EngineState

TIER_PRIORITY = ("anchors", "leaders", "standards", "satellites")  # highest tier wins


def s_percentile(candidates: pd.DataFrame) -> pd.Series:
    """Percentile rank of s in (0, 1] within each asset class (1 = best). NaN s -> NaN.
    "s in the top X%" means s_percentile >= 1 - X."""
    raise NotImplementedError


def anchor_eligible(candidates: pd.DataFrame, cfg: RulesCfg) -> pd.Series:
    """bool per asset_id: every Anchor criterion holds (equities only; missing data -> False)."""
    raise NotImplementedError


def select_anchors(inp: EngineInput, cfg: RulesCfg) -> tuple[tuple[int, ...], EngineState]:
    """Monday cycles only (else return inp.state.anchors unchanged): update anchor_fail_weeks for
    the
    incumbents (inp.state.anchors), drop an incumbent once it has failed replace_after_fail_weeks
    weeks
    running, then fill free slots with the top eligible names by quality_rank + low_vol_rank. Fewer
    eligible names than slots leaves slots empty (cash). Returns (anchors, updated state)."""
    raise NotImplementedError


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
    raise NotImplementedError


def is_regime_week(monday: date, cfg: RulesCfg) -> bool:
    """((monday - cadence_anchor).days // 7) % regime_read_every_weeks == 0."""
    raise NotImplementedError


def is_act_week(monday: date, cfg: RulesCfg) -> bool:
    """The week act_lag_weeks after a regime week."""
    raise NotImplementedError


@dataclass(frozen=True)
class SupportsDecision:
    tickers: dict[str, str]  # slot (bond, commodity, broad) -> ticker it should hold now
    buy_allowed: dict[str, bool]  # commodity "bought low" gate; bond/broad always True
    # (slot, old ticker, new ticker) -> EXIT_SUPPORT_SWITCH
    switches: tuple[tuple[str, str, str], ...]
    reasons: tuple[Reason, ...]
    state: EngineState  # supports_read / supports_set updated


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
    raise NotImplementedError
