"""Stops, trailing stops, partials, time limits and signal exits (spec "Exits"). Worker W3."""

from __future__ import annotations

from dataclasses import dataclass

from qt.common.config import RulesCfg
from qt.rules.reasons import Reason
from qt.rules.types import EngineInput, Position


@dataclass(frozen=True)
class ExitSignal:
    asset_id: int
    reason: Reason  # STOP_HARD | STOP_TRAIL | STOP_PARTIAL | EXIT_TIME | EXIT_SIGNAL
    fraction: float  # of the position to sell: 1.0, or partial_fraction for STOP_PARTIAL


def update_position(pos: Position, price: float, c: float, cfg: RulesCfg) -> Position:
    """Advance per-position state with today's close and conviction: peak_price = max(peak, price);
    low_c_runs += 1 if c < the tier's exits[tier].signal_exit_c else reset to 0. Protected tiers are
    returned with only peak_price updated. sessions_held/days_held are advanced by the book."""
    raise NotImplementedError


def check_exit(pos: Position, price: float, cfg: RulesCfg) -> ExitSignal | None:
    """The tier's exit row (configs/rules.yaml exits), evaluated after update_position:
    - leaders: STOP_TRAIL at price <= peak * (1 - trail_from_peak_pct); EXIT_SIGNAL after
      signal_exit_runs runs.
    - standards: STOP_HARD at entry - stop_atr*entry_atr; once peak >= entry +
      trail_after_gain_atr*ATR,
      STOP_TRAIL at peak - trail_atr*ATR; EXIT_TIME at time_limit_sessions; signal exits only after
      min_hold_sessions.
    - satellites / asymmetric: STOP_HARD at entry - stop_atr*ATR; STOP_PARTIAL (fraction
      partial_fraction) once at entry + partial_at_atr*ATR; after the partial, STOP_TRAIL at peak -
      trail_atr*ATR; EXIT_TIME at time_limit_sessions (satellites) / time_limit_days (asymmetric).
    - crypto_risk: STOP_HARD at entry - stop_atr*ATR; EXIT_TIME at time_limit_days.
    ATR is pos.entry_atr. Protected tiers (anchors, supports, crypto_core) never exit here.
    Priority when several fire: stop (hard, trail) > partial > time > signal."""
    raise NotImplementedError


def exits(inp: EngineInput, cfg: RulesCfg) -> tuple[dict[int, Position], list[ExitSignal]]:
    """update_position + check_exit for every held position (price and c from inp.candidates; a held
    name missing from candidates keeps its state and gets no signal). Returns (updated positions,
    signals). A STOP_PARTIAL sets partial_taken on the returned position."""
    raise NotImplementedError
