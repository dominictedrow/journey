"""Shared data contracts bridging upstream collectors/specialists and Graphormer/CBF-QP."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import IntEnum
from typing import Literal

import numpy as np

SPECIALIST_ORDER: tuple[str, ...] = (
    "mbo_fusion",
    "tlob",
    "deltalag",
    "fredformer",
    "sundial_flow",
    "cgcma",
    "macro_regime",
)


class OrderMode(IntEnum):
    """Full Order Ticket execution modes emitted by Grand Order Gen Graphormer."""

    HOLD = 0
    FLATTEN = 1
    PASSIVE_LONG = 2
    MARKETABLE_LONG = 3
    PASSIVE_SHORT = 4
    MARKETABLE_SHORT = 5


@dataclass(frozen=True)
class OrderTicket:
    """Action packet emitted by Graphormer and projected through the CBF-QP safety shield."""

    decision_ts_utc: datetime
    symbol: str
    mode: OrderMode
    contracts: int
    limit_offset_ticks: int
    bracket_idx: int
    stop_ticks: int
    target_ticks: int
    expected_edge_usd: float = 0.0
    cvar_95_usd: float = 0.0
    reason: str = "graphormer_policy"


@dataclass(frozen=True)
class PortfolioFeedbackState:
    """7-feature live feedback vector wired from Order Executor back into Graphormer & MacroHFT."""

    norm_position: float
    raw_contracts: int
    unrealized_pnl_bps: float
    working_order_flag: float
    working_order_age_bars: float
    daily_drawdown_pct: float
    time_to_1555_flat_norm: float
    spread_to_vol_ratio: float

    def to_vector(self) -> np.ndarray:
        return np.asarray(
            [
                self.norm_position,
                self.unrealized_pnl_bps,
                self.working_order_flag,
                self.working_order_age_bars,
                self.daily_drawdown_pct,
                self.time_to_1555_flat_norm,
                self.spread_to_vol_ratio,
            ],
            dtype=np.float32,
        )


@dataclass(frozen=True)
class BookSnapshotContract:
    """Unified Dual-Tier book contract (Tier B Databento L3 <-> Tier C Free L1 + VCRB/PoC)."""

    tier: Literal["databento_l3", "free_live_l1_vp"]
    as_of_utc: datetime
    mid_price: float
    micro_price: float
    spread_ticks: float
    event_types: np.ndarray  # (128,) int64 in 0..7
    event_cont: np.ndarray  # (128, 5) float32
    slow_stats: np.ndarray  # (12,) float32
    lob_seq: np.ndarray  # (128, 40) float32
    bid_walls: np.ndarray  # (5, 8) float32 for Graphormer live Bid wall nodes
    ask_walls: np.ndarray  # (5, 8) float32 for Graphormer live Ask wall nodes


@dataclass(frozen=True)
class SpecialistOutput:
    """Standardized 1-minute close prediction & latent emitted by each of the 7 specialists."""

    specialist_name: str
    decision_ts_utc: datetime
    scalars: dict[str, float] = field(default_factory=dict)
    scalar_vec: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    latent: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    is_oof: bool = True
