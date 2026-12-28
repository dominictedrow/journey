"""Cash mode state machine (spec "Top-level allocation and cash modes"; component doc §6.3). Worker
W1."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from qt.common.config import RulesCfg
from qt.rules.tiers import in_top, s_percentile
from qt.rules.types import EngineInput, EngineState, Mode


@dataclass(frozen=True)
class ModeDecision:
    mode: Mode
    # 0.15 normal, 0.25 risk-off; opportunity keeps 0.15 as the target to restore
    cash_target: float
    # minimum cash after trades this cycle (0.10 in opportunity, else = cash_target)
    cash_floor: float
    active_equity_scale: float  # 1.0, or risk_off.active_equity_scale
    crypto_risk_scale: float  # 1.0, or risk_off.crypto_risk_scale
    opportunity_ids: tuple[int, ...]  # candidates that qualify for Opportunity mode's extra cash
    state: EngineState  # updated mode, mode_since, risk_off_calm_days, opportunity_day
    crypto_core_scale: float = 1.0  # 1.0, or risk_off.crypto_core_scale


def opportunity_candidates(inp: EngineInput, cfg: RulesCfg) -> tuple[int, ...]:
    """asset_ids with c >= min_c and s in the top s_top_fraction of their asset class (tradable
    only),
    sorted by c descending (ties by asset_id)."""
    o = cfg.modes.opportunity
    df = inp.candidates
    # same "top X%" convention as the tier screen (tiers.s_percentile), so both agree on a name
    pct = s_percentile(df)
    ok = df["tradable"].astype(bool) & in_top(pct, o.s_top_fraction) & (df["c"] >= o.min_c)
    out = df[ok]
    if out.empty:
        return ()
    out = out.assign(_id=out.index).sort_values(["c", "_id"], ascending=[False, True])
    return tuple(int(i) for i in out.index)


def set_mode(inp: EngineInput, cfg: RulesCfg) -> ModeDecision:
    """Pick this cycle's mode from the previous state (inp.state) and today's regime (inp.regime).

    - Risk-off enters on HMM P(stress) > enter_hmm_stress or stress score > enter_stress_score. It
      exits
      only after P(stress) < exit_hmm_stress for exit_days consecutive cycles (risk_off_calm_days),
      and
      then goes to Normal. Risk-off beats Opportunity.
    - Opportunity enters from Normal with >= min_candidates opportunity_candidates, stress score <
      max_stress_score and P(stress) < max_hmm_stress. While in it, opportunity_day counts cycles
      1..restore_days. It ends (back to Normal) when cash >= normal.cash_target after day 1, or
      after the
      cycle where opportunity_day == restore_days (the engine force-trims that day).
    - cash_target is normal.cash_target in Normal and Opportunity, risk_off.cash_target in Risk-off;
      cash_floor is opportunity.cash_floor in Opportunity, else cash_target.
    """
    m = cfg.modes
    st = inp.state
    ro = m.risk_off
    hmm, score = inp.regime.hmm_stress, inp.regime.stress_score
    enter_stress = hmm > ro.enter_hmm_stress or score > ro.enter_stress_score
    nav = inp.book.nav(inp.prices)
    cash_frac = inp.book.cash / nav if nav > 0 else 0.0
    opp_ids: tuple[int, ...] = ()
    mode, since, calm, day = st.mode, st.mode_since, 0, 0

    def move(new: Mode) -> None:
        nonlocal mode, since, calm, day
        mode, since, calm, day = new, inp.session, 0, 0

    if st.mode is Mode.RISK_OFF:
        if enter_stress:
            calm = 0
        elif math.isnan(hmm):
            calm = st.risk_off_calm_days
        elif hmm < ro.exit_hmm_stress:
            calm = st.risk_off_calm_days + 1
        else:
            calm = 0
        if not math.isnan(hmm) and calm >= ro.exit_days:
            move(Mode.NORMAL)
    elif enter_stress:
        move(Mode.RISK_OFF)
    elif st.mode is Mode.OPPORTUNITY:
        day = st.opportunity_day + 1
        if st.opportunity_day >= cfg.opportunity.restore_days or (
            st.opportunity_day >= 1 and cash_frac >= m.normal.cash_target
        ):
            move(Mode.NORMAL)
    else:
        o = m.opportunity
        opp_ids = opportunity_candidates(inp, cfg)
        if (
            len(opp_ids) >= o.min_candidates
            and score < o.max_stress_score
            and hmm < o.max_hmm_stress
        ):
            move(Mode.OPPORTUNITY)
            day = 1
        else:
            opp_ids = ()
    if mode is Mode.OPPORTUNITY and not opp_ids:
        opp_ids = opportunity_candidates(inp, cfg)
    risk_off = mode is Mode.RISK_OFF
    target = ro.cash_target if risk_off else m.normal.cash_target
    floor = m.opportunity.cash_floor if mode is Mode.OPPORTUNITY else target
    return ModeDecision(
        mode=mode,
        cash_target=target,
        cash_floor=floor,
        active_equity_scale=ro.active_equity_scale if risk_off else 1.0,
        crypto_risk_scale=ro.crypto_risk_scale if risk_off else 1.0,
        opportunity_ids=opp_ids if mode is Mode.OPPORTUNITY else (),
        state=replace(
            st, mode=mode, mode_since=since, risk_off_calm_days=calm, opportunity_day=day
        ),
        crypto_core_scale=ro.crypto_core_scale if risk_off else 1.0,
    )
