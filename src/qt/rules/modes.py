"""Cash mode state machine (spec "Top-level allocation and cash modes"; component doc §6.3). Worker
W1."""

from __future__ import annotations

from dataclasses import dataclass

from qt.common.config import RulesCfg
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


def opportunity_candidates(inp: EngineInput, cfg: RulesCfg) -> tuple[int, ...]:
    """asset_ids with c >= min_c and s in the top s_top_fraction of their asset class (tradable
    only),
    sorted by c descending."""
    raise NotImplementedError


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
    raise NotImplementedError
