"""Closed set of reason codes (component doc §7, Q8). Every order and every block carries one."""

from __future__ import annotations

from enum import StrEnum


class Reason(StrEnum):
    # entries
    ENTRY_TIER = "ENTRY_TIER"
    ENTRY_SWITCH = "ENTRY_SWITCH"
    ENTRY_ASYM = "ENTRY_ASYM"
    ENTRY_OPPORTUNITY = "ENTRY_OPPORTUNITY"
    ENTRY_CORE = "ENTRY_CORE"
    # exits
    EXIT_SIGNAL = "EXIT_SIGNAL"
    EXIT_TIME = "EXIT_TIME"
    EXIT_ELIGIBILITY = "EXIT_ELIGIBILITY"
    EXIT_SUPPORT_SWITCH = "EXIT_SUPPORT_SWITCH"
    # stops
    STOP_HARD = "STOP_HARD"
    STOP_TRAIL = "STOP_TRAIL"
    STOP_PARTIAL = "STOP_PARTIAL"
    # risk
    RISK_BREAKER_DD10 = "RISK_BREAKER_DD10"
    RISK_BREAKER_DD20 = "RISK_BREAKER_DD20"
    RISK_OFF = "RISK_OFF"
    RISK_VOL_TARGET = "RISK_VOL_TARGET"
    RISK_DISAGREE = "RISK_DISAGREE"
    # rebalances
    REBAL_CORE_BAND = "REBAL_CORE_BAND"
    REBAL_SLEEVE = "REBAL_SLEEVE"
    REBAL_SIZING = "REBAL_SIZING"
    # opportunity payback
    OPP_STRENGTH_TRIM = "OPP_STRENGTH_TRIM"
    OPP_NATURAL = "OPP_NATURAL"
    OPP_FORCED_DAY10 = "OPP_FORCED_DAY10"
    # blocks: logged, never sent
    BLOCK_SINGLE_CAP = "BLOCK_SINGLE_CAP"
    BLOCK_SECTOR = "BLOCK_SECTOR"
    BLOCK_REDUNDANT = "BLOCK_REDUNDANT"
    BLOCK_LIQUIDITY = "BLOCK_LIQUIDITY"
    BLOCK_EARNINGS = "BLOCK_EARNINGS"
    BLOCK_MIN_TRADE = "BLOCK_MIN_TRADE"
    BLOCK_SAME_SESSION = "BLOCK_SAME_SESSION"
    BLOCK_ORDER_CAP = "BLOCK_ORDER_CAP"
    BLOCK_CASH_FLOOR = "BLOCK_CASH_FLOOR"
    BLOCK_STALE_FEED = "BLOCK_STALE_FEED"
    BLOCK_SANITY = "BLOCK_SANITY"

    @property
    def family(self) -> str:
        return self.value.split("_", 1)[0]

    @property
    def is_risk_exit(self) -> bool:
        """Exempt from the same-session round-trip block (§6.4)."""
        risk = self.value.startswith("RISK_BREAKER") or self is Reason.RISK_OFF
        return self.family == "STOP" or risk

    @property
    def is_block(self) -> bool:
        return self.family == "BLOCK"
