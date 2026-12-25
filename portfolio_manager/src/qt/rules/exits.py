"""Stops, trailing stops, partials, time limits and signal exits (spec "Exits"). Worker W3."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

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
    peak = pos.peak_price if math.isnan(price) else max(pos.peak_price, price)
    row = cfg.exits.get(pos.tier)
    if row is None or math.isnan(c):  # protected tier, or no conviction today: runs unchanged
        return replace(pos, peak_price=peak)
    runs = pos.low_c_runs + 1 if c < row.signal_exit_c else 0
    return replace(pos, peak_price=peak, low_c_runs=runs)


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
    row = cfg.exits.get(pos.tier)
    if row is None or math.isnan(price):
        return None
    atr, entry, peak = pos.entry_atr, pos.entry_price, pos.peak_price

    def sig(reason: Reason, fraction: float = 1.0) -> ExitSignal:
        return ExitSignal(pos.asset_id, reason, fraction)

    # stops
    if row.stop_atr is not None and price <= entry - row.stop_atr * atr:
        return sig(Reason.STOP_HARD)
    if row.trail_from_peak_pct is not None and price <= peak * (1 - row.trail_from_peak_pct):
        return sig(Reason.STOP_TRAIL)
    if row.trail_atr is not None:
        if row.partial_at_atr is not None:  # satellites / asymmetric: trail starts after partial
            armed = pos.partial_taken
        else:  # standards: trail starts once the peak is trail_after_gain_atr above entry
            armed = peak >= entry + (row.trail_after_gain_atr or 0.0) * atr
        if armed and price <= peak - row.trail_atr * atr:
            return sig(Reason.STOP_TRAIL)
    # partial, once
    if (
        row.partial_at_atr is not None
        and not pos.partial_taken
        and price >= entry + row.partial_at_atr * atr
    ):
        return sig(Reason.STOP_PARTIAL, row.partial_fraction or 1.0)
    # time
    if row.time_limit_sessions is not None and pos.sessions_held >= row.time_limit_sessions:
        return sig(Reason.EXIT_TIME)
    if row.time_limit_days is not None and pos.days_held >= row.time_limit_days:
        return sig(Reason.EXIT_TIME)
    # signal
    if pos.sessions_held >= (row.min_hold_sessions or 0) and pos.low_c_runs >= row.signal_exit_runs:
        return sig(Reason.EXIT_SIGNAL)
    return None


def exits(inp: EngineInput, cfg: RulesCfg) -> tuple[dict[int, Position], list[ExitSignal]]:
    """update_position + check_exit for every held position (price and c from inp.candidates; a held
    name missing from candidates keeps its state and gets no signal). Returns (updated positions,
    signals). A STOP_PARTIAL sets partial_taken on the returned position."""
    out: dict[int, Position] = {}
    signals: list[ExitSignal] = []
    cand = inp.candidates
    for aid, pos in inp.book.positions.items():
        if aid not in cand.index:
            out[aid] = pos
            continue
        price, c = float(cand.at[aid, "price"]), float(cand.at[aid, "c"])
        pos = update_position(pos, price, c, cfg)
        sig = check_exit(pos, price, cfg)
        if sig is not None:
            signals.append(sig)
            if sig.reason is Reason.STOP_PARTIAL:
                pos = replace(pos, partial_taken=True)
        out[aid] = pos
    return out, signals
