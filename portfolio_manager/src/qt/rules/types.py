"""Shared data contract of the rules engine (component doc §3–4). Every module reads these.

Conventions (all modules follow them):
- Weights are fractions of NAV. A target of 0.0 means "hold none".
- ``asset_id`` (int) is the key everywhere; tickers are only for fixed lists (Supports, crypto
  core).
- Candidate columns are listed in ``CANDIDATE_COLUMNS``. Optional columns may be missing or NaN; a
  rule
  that needs a missing value treats the asset as not qualifying (never as passing).
- Functions are pure: they return new objects (``dataclasses.replace``) instead of mutating inputs.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from datetime import date, datetime
from enum import StrEnum
from typing import Protocol

import pandas as pd

from qt.rules.reasons import Reason

log = logging.getLogger(__name__)


class Mode(StrEnum):
    NORMAL = "normal"
    OPPORTUNITY = "opportunity"
    RISK_OFF = "risk_off"


# Candidate frame: index = asset_id, one row per asset in the universe at T (held or not).
# name -> (dtype, required, meaning)
CANDIDATE_COLUMNS: dict[str, tuple[str, bool, str]] = {
    "ticker": ("str", True, "symbol, e.g. AAPL, SPY, BTC/USD"),
    "asset_class": ("str", True, "equity | etf | crypto"),
    "sector": ("str", False, "GICS sector (equities only)"),
    "tradable": ("bool", True, "Alpaca says tradable now"),
    "s": ("float", True, "score; higher is better"),
    "c": ("float", True, "calibrated conviction P(up) in [0, 1]"),
    "p_up_std": ("float", False, "std of base-model P(up); absent for the baseline"),
    "price": ("float", True, "last close known at T"),
    "atr": ("float", True, "14-day ATR in price units"),
    "sigma_63d": ("float", True, "63-day annualized vol"),
    "vol_252d": ("float", False, "252-day annualized vol"),
    "beta_252d": ("float", False, "252-day beta to SPY"),
    "history_days": ("float", True, "trading history length"),
    "adv_usd": ("float", True, "average daily dollar volume (20d equity/etf, 30d crypto)"),
    "market_cap_usd": ("float", False, "anchors"),
    "fcf_pos_quarters": ("float", False, "anchors: of the last 4 quarters, how many had FCF > 0"),
    "fcf_margin": ("float", False, "anchors"),
    "net_debt_ebitda": ("float", False, "anchors"),
    "quality_rank": ("float", False, "comp_quality, universe rank in [0, 1]"),
    "low_vol_rank": ("float", False, "comp_low_vol, universe rank in [0, 1]"),
    "value_rank": ("float", False, "comp_value, universe rank in [0, 1]"),
    "momentum_rank": ("float", False, "comp_momentum, universe rank in [0, 1]"),
    "earn_sessions_next": ("float", False, "sessions until the next earnings date"),
    "p_sma200": ("float", False, "price / SMA200 (Supports commodity 'bought low')"),
    "mr_z": ("float", False, "mean-reversion z (63d)"),
    "close_high_n": ("bool", False, "close is a strength_high_days-day high (opportunity trims)"),
    # asymmetric slot only (absent for the baseline: the slot never fires)
    "p_up": ("float", False, "averaged base-model P(up)"),
    "p_down": ("float", False, "averaged base-model P(down)"),
    "upper_barrier": ("float", False, "label upper barrier (return)"),
    "lower_barrier": ("float", False, "label lower barrier (positive return magnitude)"),
    "news_shock_pct": ("float", False, "news_shock percentile of the latest LLM event"),
    "catalyst_days_ago": ("float", False, "days since that event"),
}


@dataclass(frozen=True)
class Regime:
    quadrant: str | None  # goldilocks | reflation | stagflation | deflation
    hmm_stress: float  # HMM P(stress)
    stress_score: float


@dataclass(frozen=True)
class Position:
    asset_id: int
    ticker: str
    asset_class: str
    tier: str  # a rules.tiers key
    qty: float
    entry_date: date  # session of the entry fill
    entry_price: float
    entry_atr: float  # ATR at entry (stops are set from it)
    peak_price: float  # highest close since entry (trailing stops)
    sessions_held: int = 0  # XNYS sessions since entry (advanced by the book each session)
    days_held: int = 0  # calendar days since entry (crypto, asymmetric)
    partial_taken: bool = False  # satellites / asymmetric: half already sold at +3 ATR
    low_c_runs: int = 0  # consecutive runs with c below the tier's signal-exit / hysteresis bar


def _safe_price(pos: Position, prices: pd.Series) -> float:
    """Finite mark price for ``pos``: ``prices[pos.asset_id]``, else ``pos.entry_price``, else 0."""
    raw = prices.get(pos.asset_id, float("nan"))
    try:
        px = float(raw)
    except (TypeError, ValueError):
        px = float("nan")
    if math.isfinite(px):
        return px
    ep = float(pos.entry_price)
    if math.isfinite(ep):
        log.warning(
            "non_finite_mark_price",
            extra={"asset_id": pos.asset_id, "ticker": pos.ticker, "fallback": ep},
        )
        return ep
    log.warning(
        "non_finite_mark_and_entry_price",
        extra={"asset_id": pos.asset_id, "ticker": pos.ticker, "fallback": 0.0},
    )
    return 0.0


@dataclass(frozen=True)
class Book:
    cash: float  # dollars
    positions: dict[int, Position] = field(default_factory=dict)
    peak_nav: float = 0.0
    prev_nav: float = 0.0  # NAV at the previous cycle (daily-loss breaker)

    def position_value(self, pos: Position, prices: pd.Series) -> float:
        """Market value of ``pos`` using a finite price (falling back to entry_price, then 0.0)."""
        return pos.qty * _safe_price(pos, prices)

    def nav(self, prices: pd.Series) -> float:
        return self.cash + sum(self.position_value(p, prices) for p in self.positions.values())

    def weights(self, prices: pd.Series) -> pd.Series:
        """Current weight per held asset_id (fraction of NAV)."""
        mvs = {a: self.position_value(p, prices) for a, p in self.positions.items()}
        nav = self.cash + sum(mvs.values())
        if not math.isfinite(nav) or nav <= 0:
            return pd.Series({a: 0.0 for a in mvs}, dtype=float)
        return pd.Series({a: mv / nav for a, mv in mvs.items()}, dtype=float)


@dataclass(frozen=True)
class EngineState:
    """What the engine carries from one cycle to the next (stored in the cycle log)."""

    mode: Mode = Mode.NORMAL
    mode_since: date | None = None
    risk_off_calm_days: int = 0  # consecutive days with P(stress) < exit_hmm_stress
    opportunity_day: int = 0  # trading day within the Opportunity payback window (1..restore_days)
    anchor_fail_weeks: dict[int, int] = field(default_factory=dict)  # asset_id -> weeks failing
    anchors: tuple[int, ...] = ()  # current Anchor asset_ids
    supports_read: str | None = None  # quadrant stored on the last regime week (§6.2)
    supports_set: str | None = None  # quadrant the bond/commodity Supports are set for
    exits_only_next: bool = False  # set by the daily-loss breaker for the next cycle
    manual_reset_required: bool = False  # set by the 20% drawdown breaker
    last_cycle: date | None = None


@dataclass(frozen=True)
class EngineInput:
    asof: datetime  # decision time T (UTC)
    session: date  # XNYS session date of T
    # first session of the ISO week (a holiday Monday moves to the next session)
    is_monday_cycle: bool
    book: Book
    candidates: pd.DataFrame  # CANDIDATE_COLUMNS, index asset_id
    regime: Regime
    # daily simple returns, index dates (oldest first), columns asset_id; >= 63 rows
    returns: pd.DataFrame
    state: EngineState
    stale_feeds: tuple[str, ...] = ()  # critical feeds older than the breaker threshold
    bought_this_session: frozenset[int] = frozenset()  # asset_ids bought earlier in this session

    @property
    def prices(self) -> pd.Series:
        return self.candidates["price"]


@dataclass(frozen=True)
class ProposedOrder:
    asset_id: int
    ticker: str
    side: str  # buy | sell
    current_weight: float
    target_weight: float
    notional: float  # dollars, > 0
    reason: Reason
    priority: int  # §6.5 class: 1 breaker exits ... 5 new entries
    c: float | None = None
    rule_checks: dict = field(default_factory=dict)  # secondary BLOCK codes when clipped

    @property
    def delta_weight(self) -> float:
        return self.target_weight - self.current_weight


@dataclass(frozen=True)
class Blocked:
    asset_id: int
    reason: Reason
    detail: str = ""


@dataclass(frozen=True)
class CycleResult:
    orders: list[ProposedOrder]
    blocked: list[Blocked]
    mode: Mode
    targets: pd.Series  # final target weights, index asset_id
    state: EngineState  # state to carry into the next cycle
    positions: dict[int, Position]  # held positions with exit state advanced (peak, low_c_runs)
    log: dict  # everything else worth keeping (tiers, k, breaker flags, ...)


class ScoreSource(Protocol):
    def scores(self, asof: datetime) -> pd.DataFrame:
        """``asset_id``-indexed frame with ``s`` and ``c`` (and optionally ``p_up_std``) at T."""
        ...
