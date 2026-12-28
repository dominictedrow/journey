"""Deterministic transaction cost and short-borrow model for Portfolio Manager v2.

Accounting convention (all monetary values in USD, zero hidden cross-terms):
- Execution fill price embeds half-spread and slippage around the reference price:
    - Buy (open long / cover short):  fill = ref * (1 + (half_spread_bps + slippage_bps) / 10_000)
    - Sell (close long / open short): fill = ref * (1 - (half_spread_bps + slippage_bps) / 10_000)
- Spread cost and slippage cost are measured linearly on reference notional (qty * ref):
    - spread_cost   = qty * ref * (half_spread_bps / 10_000)
    - slippage_cost = qty * ref * (slippage_bps / 10_000)
  Therefore, for both buys and sells:
    qty * |fill - ref| == spread_cost + slippage_cost
- Commission is charged per side on reference notional plus optional per-share fee
  (and optional equity sell-side regulatory/SEC fee), floored at ``min_commission_per_order``.
- Short borrow cost is accrued per overnight calendar day held using entry reference notional:
    borrow_cost = qty * entry_ref * borrow_apr * (borrow_days / borrow_day_count)
  Equities count overnight calendar days in ``America/New_York`` (Friday->Monday = 3 nights,
  same-day intraday = 0 nights). Crypto cannot be shorted under trading rules, so borrow is 0.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pandas as pd

AssetClass = Literal["equity", "crypto"]
OrderSide = Literal["buy", "sell"]

_BPS_DIVISOR = 10_000.0


@dataclass(frozen=True)
class CostModelConfig:
    """Configurable per-side execution cost and short-borrow parameters."""

    # Equities (Alpaca defaults: $0 commission, modest half-spread & slippage, 0.50% ETB borrow)
    equity_half_spread_bps: float = 2.0
    equity_slippage_bps: float = 1.0
    equity_commission_per_share: float = 0.0
    equity_commission_bps: float = 0.0
    equity_sell_fee_bps: float = 0.0
    equity_short_borrow_apr: float = 0.005

    # Crypto (wider spreads/slippage + taker fee per side; long-only in trading rules)
    crypto_half_spread_bps: float = 10.0
    crypto_slippage_bps: float = 5.0
    crypto_commission_bps: float = 15.0

    # Shared
    min_commission_per_order: float = 0.0
    borrow_day_count: float = 365.0

    def __post_init__(self) -> None:
        non_negative_fields = (
            "equity_half_spread_bps",
            "equity_slippage_bps",
            "equity_commission_per_share",
            "equity_commission_bps",
            "equity_sell_fee_bps",
            "equity_short_borrow_apr",
            "crypto_half_spread_bps",
            "crypto_slippage_bps",
            "crypto_commission_bps",
            "min_commission_per_order",
        )
        for name in non_negative_fields:
            if getattr(self, name) < 0.0:
                raise ValueError(f"CostModelConfig.{name} must be >= 0, got {getattr(self, name)}")
        if self.borrow_day_count <= 0.0:
            raise ValueError(f"CostModelConfig.borrow_day_count must be > 0, got {self.borrow_day_count}")


@dataclass(frozen=True)
class ExecutionFill:
    """Detailed single-leg execution breakdown."""

    side: OrderSide
    ref_price: float
    fill_price: float
    quantity: float
    ref_notional: float
    fill_notional: float
    half_spread_bps: float
    slippage_bps: float
    spread_cost: float
    slippage_cost: float
    commission_cost: float

    @property
    def total_leg_cost(self) -> float:
        return self.spread_cost + self.slippage_cost + self.commission_cost


def ensure_utc_timestamp(ts: pd.Timestamp | str) -> pd.Timestamp:
    """Normalize a timestamp input to timezone-aware UTC."""
    stamp = pd.Timestamp(ts)
    if stamp.tzinfo is None:
        return stamp.tz_localize("UTC")
    return stamp.tz_convert("UTC")


def count_borrow_days(
    entry_time: pd.Timestamp,
    as_of_time: pd.Timestamp,
    asset_class: AssetClass = "equity",
) -> int:
    """Count overnight calendar days elapsed between entry_time and as_of_time.

    Uses ``America/New_York`` calendar dates for equities (matching broker overnight borrow
    settlement, e.g., Friday->Monday counts 3 nights and same-day round-trip counts 0) and
    UTC calendar dates for crypto.
    """
    entry_utc = ensure_utc_timestamp(entry_time)
    as_of_utc = ensure_utc_timestamp(as_of_time)
    if as_of_utc <= entry_utc:
        return 0
    tz = "America/New_York" if asset_class == "equity" else "UTC"
    d0 = entry_utc.tz_convert(tz).date()
    d1 = as_of_utc.tz_convert(tz).date()
    return max(0, int((d1 - d0).days))


class CostModel:
    """Deterministic bid-ask half-spread, slippage, commission, and short-borrow calculator."""

    def __init__(self, config: CostModelConfig | None = None) -> None:
        self.config = config if config is not None else CostModelConfig()

    def _rates(
        self,
        asset_class: AssetClass,
        half_spread_bps_override: float | None = None,
        slippage_bps_override: float | None = None,
    ) -> tuple[float, float, float, float, float]:
        cfg = self.config
        if asset_class == "equity":
            hs = cfg.equity_half_spread_bps if half_spread_bps_override is None else half_spread_bps_override
            sl = cfg.equity_slippage_bps if slippage_bps_override is None else slippage_bps_override
            comm_per_share = cfg.equity_commission_per_share
            comm_bps = cfg.equity_commission_bps
            sell_fee_bps = cfg.equity_sell_fee_bps
        elif asset_class == "crypto":
            hs = cfg.crypto_half_spread_bps if half_spread_bps_override is None else half_spread_bps_override
            sl = cfg.crypto_slippage_bps if slippage_bps_override is None else slippage_bps_override
            comm_per_share = 0.0
            comm_bps = cfg.crypto_commission_bps
            sell_fee_bps = 0.0
        else:
            raise ValueError(f"Unsupported asset_class: {asset_class!r}")
        if hs < 0.0 or sl < 0.0:
            raise ValueError(f"half_spread_bps ({hs}) and slippage_bps ({sl}) must be >= 0")
        return hs, sl, comm_per_share, comm_bps, sell_fee_bps

    def execute_leg(
        self,
        *,
        side: OrderSide,
        ref_price: float,
        quantity: float,
        asset_class: AssetClass,
        half_spread_bps_override: float | None = None,
        slippage_bps_override: float | None = None,
    ) -> ExecutionFill:
        """Compute adverse fill price and exact cost breakdown for one buy or sell leg."""
        if ref_price <= 0.0:
            raise ValueError(f"ref_price must be > 0, got {ref_price}")
        if quantity <= 0.0:
            raise ValueError(f"quantity must be > 0, got {quantity}")
        if side not in ("buy", "sell"):
            raise ValueError(f"Unsupported side: {side!r}")

        hs, sl, comm_per_share, comm_bps, sell_fee_bps = self._rates(
            asset_class,
            half_spread_bps_override=half_spread_bps_override,
            slippage_bps_override=slippage_bps_override,
        )
        total_impact_frac = (hs + sl) / _BPS_DIVISOR
        sign = 1.0 if side == "buy" else -1.0
        fill_price = ref_price * (1.0 + sign * total_impact_frac)
        if fill_price <= 0.0:
            raise ValueError(f"Adverse fill price became non-positive ({fill_price}) for ref_price={ref_price}")

        ref_notional = quantity * ref_price
        fill_notional = quantity * fill_price
        spread_cost = ref_notional * (hs / _BPS_DIVISOR)
        slippage_cost = ref_notional * (sl / _BPS_DIVISOR)

        raw_commission = quantity * comm_per_share + ref_notional * (comm_bps / _BPS_DIVISOR)
        if side == "sell" and sell_fee_bps > 0.0:
            raw_commission += ref_notional * (sell_fee_bps / _BPS_DIVISOR)
        commission_cost = max(self.config.min_commission_per_order, raw_commission)

        return ExecutionFill(
            side=side,
            ref_price=ref_price,
            fill_price=fill_price,
            quantity=quantity,
            ref_notional=ref_notional,
            fill_notional=fill_notional,
            half_spread_bps=hs,
            slippage_bps=sl,
            spread_cost=spread_cost,
            slippage_cost=slippage_cost,
            commission_cost=commission_cost,
        )

    def borrow_cost(
        self,
        *,
        entry_ref_notional: float,
        entry_time: pd.Timestamp,
        exit_time: pd.Timestamp,
        asset_class: AssetClass,
        borrow_apr_override: float | None = None,
    ) -> float:
        """Compute short borrow fee accrued over overnight calendar days held."""
        if asset_class != "equity" or entry_ref_notional <= 0.0:
            return 0.0
        apr = self.config.equity_short_borrow_apr if borrow_apr_override is None else borrow_apr_override
        if apr < 0.0:
            raise ValueError(f"borrow_apr must be >= 0, got {apr}")
        if apr == 0.0:
            return 0.0
        days = count_borrow_days(entry_time, exit_time, asset_class=asset_class)
        return entry_ref_notional * apr * (days / self.config.borrow_day_count)
