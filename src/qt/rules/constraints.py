"""Hard constraints, minimum trade, switching hurdle and hysteresis (spec "Hard constraints").
Worker W3."""

from __future__ import annotations

import pandas as pd

from qt.common.config import RulesCfg
from qt.rules.types import Blocked, EngineInput

CRYPTO_MAJORS = ("BTC/USD", "ETH/USD", "SOL/USD")  # not "altcoins" for the single-altcoin cap


def apply_constraints(
    targets: pd.Series, tiers: pd.Series, inp: EngineInput, cfg: RulesCfg
) -> tuple[pd.Series, list[Blocked]]:
    """Clip or reject target weights (asset_id -> weight; tiers: asset_id -> tier). Clipped weight
    goes to cash. In this order:
    1. Single stock <= max_single_stock (clip, BLOCK_SINGLE_CAP); single altcoin <=
       max_single_altcoin.
    2. Sector: equities per GICS sector <= max_sector_of_equity_sleeve * allocation.equity (ETFs
       exempt); trim the lowest-c active names first, never protected tiers (BLOCK_SECTOR).
    3. Redundancy: a NEW entry (not held) with 63-day return corr > redundancy_max_corr to a holding
       or another new entry in the same tier is rejected; the higher-c name is kept
       (BLOCK_REDUNDANT).
    4. Liquidity: |target - current| * nav <= max_adv_fraction[class] * adv_usd (clip,
       BLOCK_LIQUIDITY).
    5. Earnings blackout: a NEW standards/satellites entry with earn_sessions_next <=
       earnings_blackout_sessions is rejected (BLOCK_EARNINGS).
    Current weights come from inp.book.weights(inp.prices). Every clip/reject logs a Blocked."""
    raise NotImplementedError


def min_trade(
    delta: pd.Series, targets: pd.Series, cfg: RulesCfg
) -> tuple[pd.Series, list[Blocked]]:
    """Zero out |delta| < min_trade (BLOCK_MIN_TRADE). A full exit (target 0) is never dropped."""
    raise NotImplementedError


def switching_hurdle(
    new_c: pd.Series, held_c: pd.Series, slots: int, cfg: RulesCfg
) -> tuple[list[int], list[tuple[int, int]]]:
    """One tier. new_c: candidates not held (asset_id -> c), held_c: current holdings. Free slots
    are
    filled by highest c. When the tier is full, a candidate replaces the worst-c holding only if
    c_new - c_worst >= switching_hurdle (repeat while it holds). Returns (entries, replacements as
    (new_id, replaced_id))."""
    raise NotImplementedError


def hysteresis_keep(c: pd.Series, low_c_runs: pd.Series, cfg: RulesCfg) -> pd.Series:
    """bool per held active asset_id: True unless c < hysteresis_exit_c on hysteresis_exit_runs
    consecutive runs (low_c_runs counts them). Names below their entry threshold but not yet out by
    hysteresis stay held."""
    raise NotImplementedError
