"""Queue-reactive ES/MES 1m futures environment with adverse selection & 15:55 ET flatten."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from dt.common.calendar import ET, IntradaySessionCalendar
from dt.common.config import ContractSpecCfg, RlTrainFileCfg, SimCfg
from dt.common.schemas import OrderMode, OrderTicket, PortfolioFeedbackState


@dataclass(frozen=True)
class SimBar:
    """Single 1-minute bar + top-of-book depth snapshot for queue-reactive simulation."""

    ts_utc: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    bid_price: float
    ask_price: float
    bid_wall_depth: float = 50.0
    ask_wall_depth: float = 50.0
    realized_vol_ticks: float = 4.0


@dataclass
class RestingOrder:
    """Working passive limit order tracked in the simulator queue."""

    side: int  # +1 long, -1 short
    contracts: int
    limit_price: float
    queue_ahead: float
    stop_ticks: int
    target_ticks: int
    age_bars: int = 0


@dataclass(frozen=True)
class SimStepResult:
    """Result returned by ``QueueReactiveFuturesEnv.step``."""

    bar: SimBar
    reward_usd: float
    done: bool
    feedback: PortfolioFeedbackState
    equity_usd: float
    realized_pnl_usd: float
    unrealized_pnl_usd: float
    fees_paid_usd: float
    adverse_selection_cost_usd: float
    fill_event: str | None
    forced_flat: bool


class QueueReactiveFuturesEnv:
    """Right-censored queue-reactive ES/MES simulator with wire latency and 15:55 ET flatten."""

    def __init__(
        self,
        bars: Sequence[SimBar],
        symbol: str = "MES",
        contract_spec: ContractSpecCfg | None = None,
        sim_cfg: SimCfg | None = None,
        max_contracts: int = 5,
        calendar: IntradaySessionCalendar | None = None,
    ) -> None:
        if len(bars) < 2:
            raise ValueError("QueueReactiveFuturesEnv requires at least 2 bars")
        self.bars = list(bars)
        self.symbol = symbol
        self.max_contracts = max(1, max_contracts)
        self.calendar = calendar or IntradaySessionCalendar()

        if contract_spec is None:
            if symbol == "ES":
                contract_spec = ContractSpecCfg(
                    point_value_usd=50.0,
                    tick_size=0.25,
                    tick_value_usd=12.50,
                    exchange_fee_per_side_usd=1.40,
                    initial_margin_usd=15000.0,
                )
            else:
                contract_spec = ContractSpecCfg(
                    point_value_usd=5.0,
                    tick_size=0.25,
                    tick_value_usd=1.25,
                    exchange_fee_per_side_usd=0.35,
                    initial_margin_usd=1500.0,
                )
        self.spec = contract_spec

        self.sim_cfg = sim_cfg or SimCfg(
            default_symbol="MES" if symbol != "ES" else "ES",
            initial_cash_usd=25000.0,
            wire_latency_bars=1,
            queue_ahead_fraction=0.65,
            adverse_selection_ticks=0.50,
            marketable_slippage_ticks=0.25,
        )

        # Runtime state initialized in reset()
        self.idx: int = 0
        self.cash_usd: float = self.sim_cfg.initial_cash_usd
        self.peak_equity_usd: float = self.sim_cfg.initial_cash_usd
        self.prev_equity_usd: float = self.sim_cfg.initial_cash_usd
        self.position: int = 0  # signed contracts
        self.avg_entry_price: float = 0.0
        self.stop_price: float | None = None
        self.target_price: float | None = None
        self.resting_order: RestingOrder | None = None
        self.realized_pnl_usd: float = 0.0
        self.total_fees_usd: float = 0.0
        self._wire_queue: deque[tuple[int, OrderTicket]] = deque()
        self.reset()

    @classmethod
    def from_rl_config(
        cls,
        bars: Sequence[SimBar],
        rl_cfg: RlTrainFileCfg,
        symbol: str | None = None,
        max_contracts: int = 5,
        calendar: IntradaySessionCalendar | None = None,
    ) -> QueueReactiveFuturesEnv:
        sym = symbol or rl_cfg.sim.default_symbol
        spec = rl_cfg.contracts[sym]
        return cls(
            bars=bars,
            symbol=sym,
            contract_spec=spec,
            sim_cfg=rl_cfg.sim,
            max_contracts=max_contracts,
            calendar=calendar,
        )

    def reset(self) -> PortfolioFeedbackState:
        """Reset simulator state to bar 0 and return initial ``PortfolioFeedbackState``."""
        self.idx = 0
        self.cash_usd = self.sim_cfg.initial_cash_usd
        self.peak_equity_usd = self.sim_cfg.initial_cash_usd
        self.prev_equity_usd = self.sim_cfg.initial_cash_usd
        self.position = 0
        self.avg_entry_price = 0.0
        self.stop_price = None
        self.target_price = None
        self.resting_order = None
        self.realized_pnl_usd = 0.0
        self.total_fees_usd = 0.0
        self._wire_queue.clear()
        return self._build_feedback(self.bars[0])

    def _unrealized_pnl(self, mark_price: float) -> float:
        if self.position == 0:
            return 0.0
        return (mark_price - self.avg_entry_price) * self.position * self.spec.point_value_usd

    def _equity(self, mark_price: float) -> float:
        return self.cash_usd + self._unrealized_pnl(mark_price)

    def _close_position(
        self,
        exit_price: float,
        contracts: int | None = None,
    ) -> tuple[float, float]:
        """Close ``contracts`` (or full position) at ``exit_price``; returns (pnl, fee)."""
        if self.position == 0:
            return 0.0, 0.0
        qty = abs(self.position) if contracts is None else min(abs(self.position), abs(contracts))
        side = 1 if self.position > 0 else -1
        gross_pnl = (exit_price - self.avg_entry_price) * side * qty * self.spec.point_value_usd
        fee = qty * self.spec.exchange_fee_per_side_usd
        self.cash_usd += gross_pnl - fee
        self.realized_pnl_usd += gross_pnl - fee
        self.total_fees_usd += fee
        remaining = abs(self.position) - qty
        self.position = side * remaining
        if self.position == 0:
            self.avg_entry_price = 0.0
            self.stop_price = None
            self.target_price = None
        return gross_pnl - fee, fee

    def _open_or_add_position(
        self,
        side: int,
        contracts: int,
        fill_price: float,
        stop_ticks: int,
        target_ticks: int,
    ) -> float:
        """Apply a fill of ``side * contracts`` at ``fill_price``; returns fee paid."""
        contracts = min(max(0, contracts), self.max_contracts)
        if contracts == 0:
            return 0.0

        fee_total = 0.0
        # If reversing existing position, close opposite side first
        if self.position != 0 and (self.position > 0) != (side > 0):
            _, close_fee = self._close_position(fill_price)
            fee_total += close_fee

        # Enforce max_contracts cap on resulting position
        avail = self.max_contracts - abs(self.position)
        add_qty = min(contracts, avail)
        if add_qty <= 0:
            return fee_total

        old_qty = abs(self.position)
        new_qty = old_qty + add_qty
        self.avg_entry_price = (
            (self.avg_entry_price * old_qty + fill_price * add_qty) / float(new_qty)
            if old_qty > 0
            else fill_price
        )
        self.position = side * new_qty
        fee = add_qty * self.spec.exchange_fee_per_side_usd
        self.cash_usd -= fee
        self.realized_pnl_usd -= fee
        self.total_fees_usd += fee
        fee_total += fee

        if side > 0:
            self.stop_price = self.avg_entry_price - stop_ticks * self.spec.tick_size
            self.target_price = self.avg_entry_price + target_ticks * self.spec.tick_size
        else:
            self.stop_price = self.avg_entry_price + stop_ticks * self.spec.tick_size
            self.target_price = self.avg_entry_price - target_ticks * self.spec.tick_size
        return fee_total

    def _is_at_or_after_flat_by(self, ts_utc: datetime) -> bool:
        ts_et = ts_utc.astimezone(ET)
        d = ts_et.date()
        if not self.calendar.is_session(d):
            return True
        return ts_utc >= self.calendar.flat_by_utc(d)

    def _check_intrabar_bracket(self, bar: SimBar) -> tuple[str | None, float]:
        """Conservative stop-first intrabar bracket check on an existing open position."""
        if self.position == 0 or self.stop_price is None or self.target_price is None:
            return None, 0.0
        slip = self.sim_cfg.marketable_slippage_ticks * self.spec.tick_size
        if self.position > 0:
            hit_stop = bar.low <= self.stop_price
            hit_target = bar.high >= self.target_price
            if hit_stop:
                _, fee = self._close_position(self.stop_price - slip)
                return "bracket_stop_long", fee
            if hit_target:
                _, fee = self._close_position(self.target_price)
                return "bracket_target_long", fee
        else:
            hit_stop = bar.high >= self.stop_price
            hit_target = bar.low <= self.target_price
            if hit_stop:
                _, fee = self._close_position(self.stop_price + slip)
                return "bracket_stop_short", fee
            if hit_target:
                _, fee = self._close_position(self.target_price)
                return "bracket_target_short", fee
        return None, 0.0

    def _process_resting_order(self, bar: SimBar) -> tuple[str | None, float, float]:
        """Right-censored queue-reactive passive fill evaluation.

        Returns ``(fill_event, fee_paid, adverse_selection_cost_usd)``.
        """
        order = self.resting_order
        if order is None:
            return None, 0.0, 0.0

        order.age_bars += 1
        tol = 1e-9
        adv_ticks = self.sim_cfg.adverse_selection_ticks
        adv_price_delta = adv_ticks * self.spec.tick_size

        if order.side > 0:
            # Passive long limit order
            swept_through = bar.low < order.limit_price - tol
            touched = abs(bar.low - order.limit_price) <= tol
            if swept_through:
                # Toxic sweep: fills with adverse selection markout
                effective_fill = order.limit_price + adv_price_delta
                adv_cost = order.contracts * adv_ticks * self.spec.tick_value_usd
                fee = self._open_or_add_position(
                    side=1,
                    contracts=order.contracts,
                    fill_price=effective_fill,
                    stop_ticks=order.stop_ticks,
                    target_ticks=order.target_ticks,
                )
                self.resting_order = None
                return "passive_long_swept_adverse", fee, adv_cost
            if touched:
                order.queue_ahead -= 0.5 * max(0.0, bar.volume)
                if order.queue_ahead <= 0.0:
                    fee = self._open_or_add_position(
                        side=1,
                        contracts=order.contracts,
                        fill_price=order.limit_price,
                        stop_ticks=order.stop_ticks,
                        target_ticks=order.target_ticks,
                    )
                    self.resting_order = None
                    return "passive_long_queue_filled", fee, 0.0
        else:
            # Passive short limit order
            swept_through = bar.high > order.limit_price + tol
            touched = abs(bar.high - order.limit_price) <= tol
            if swept_through:
                effective_fill = order.limit_price - adv_price_delta
                adv_cost = order.contracts * adv_ticks * self.spec.tick_value_usd
                fee = self._open_or_add_position(
                    side=-1,
                    contracts=order.contracts,
                    fill_price=effective_fill,
                    stop_ticks=order.stop_ticks,
                    target_ticks=order.target_ticks,
                )
                self.resting_order = None
                return "passive_short_swept_adverse", fee, adv_cost
            if touched:
                order.queue_ahead -= 0.5 * max(0.0, bar.volume)
                if order.queue_ahead <= 0.0:
                    fee = self._open_or_add_position(
                        side=-1,
                        contracts=order.contracts,
                        fill_price=order.limit_price,
                        stop_ticks=order.stop_ticks,
                        target_ticks=order.target_ticks,
                    )
                    self.resting_order = None
                    return "passive_short_queue_filled", fee, 0.0

        # Unfilled passive order pays ZERO fee
        return None, 0.0, 0.0

    def _activate_ticket(self, ticket: OrderTicket, bar: SimBar) -> tuple[str | None, float]:
        """Activate a ticket arriving from the wire onto ``bar``."""
        slip = self.sim_cfg.marketable_slippage_ticks * self.spec.tick_size
        mode = ticket.mode

        if mode == OrderMode.HOLD:
            return None, 0.0

        if mode == OrderMode.FLATTEN:
            self.resting_order = None
            if self.position > 0:
                _, fee = self._close_position(bar.bid_price - slip)
                return "flatten_long", fee
            if self.position < 0:
                _, fee = self._close_position(bar.ask_price + slip)
                return "flatten_short", fee
            return "flatten_noop", 0.0

        qty = min(max(0, ticket.contracts), self.max_contracts)
        if qty == 0:
            return None, 0.0

        if mode == OrderMode.MARKETABLE_LONG:
            self.resting_order = None
            fee = self._open_or_add_position(
                side=1,
                contracts=qty,
                fill_price=bar.ask_price + slip,
                stop_ticks=ticket.stop_ticks,
                target_ticks=ticket.target_ticks,
            )
            return "marketable_long_filled", fee

        if mode == OrderMode.MARKETABLE_SHORT:
            self.resting_order = None
            fee = self._open_or_add_position(
                side=-1,
                contracts=qty,
                fill_price=bar.bid_price - slip,
                stop_ticks=ticket.stop_ticks,
                target_ticks=ticket.target_ticks,
            )
            return "marketable_short_filled", fee

        if mode == OrderMode.PASSIVE_LONG:
            limit_px = bar.bid_price - ticket.limit_offset_ticks * self.spec.tick_size
            q_ahead = max(1.0, self.sim_cfg.queue_ahead_fraction * max(1.0, bar.bid_wall_depth))
            self.resting_order = RestingOrder(
                side=1,
                contracts=qty,
                limit_price=limit_px,
                queue_ahead=q_ahead,
                stop_ticks=ticket.stop_ticks,
                target_ticks=ticket.target_ticks,
                age_bars=0,
            )
            return None, 0.0

        if mode == OrderMode.PASSIVE_SHORT:
            limit_px = bar.ask_price + ticket.limit_offset_ticks * self.spec.tick_size
            q_ahead = max(1.0, self.sim_cfg.queue_ahead_fraction * max(1.0, bar.ask_wall_depth))
            self.resting_order = RestingOrder(
                side=-1,
                contracts=qty,
                limit_price=limit_px,
                queue_ahead=q_ahead,
                stop_ticks=ticket.stop_ticks,
                target_ticks=ticket.target_ticks,
                age_bars=0,
            )
            return None, 0.0

        return None, 0.0

    def _build_feedback(self, bar: SimBar) -> PortfolioFeedbackState:
        mark = 0.5 * (bar.bid_price + bar.ask_price)
        unrealized = self._unrealized_pnl(mark)
        notional = max(1.0, abs(self.position) * mark * self.spec.point_value_usd)
        unrealized_bps = (unrealized / notional) * 1e4 if self.position != 0 else 0.0

        eq = self._equity(mark)
        self.peak_equity_usd = max(self.peak_equity_usd, eq)
        dd_pct = max(0.0, (self.peak_equity_usd - eq) / self.sim_cfg.initial_cash_usd)

        mins_to_flat = self.calendar.minutes_to_flat(bar.ts_utc)
        time_norm = min(1.0, max(0.0, mins_to_flat / 385.0))

        spread_ticks = max(0.0, (bar.ask_price - bar.bid_price) / self.spec.tick_size)
        spread_vol = spread_ticks / max(bar.realized_vol_ticks, 1e-3)

        return PortfolioFeedbackState(
            norm_position=float(self.position) / float(self.max_contracts),
            raw_contracts=int(self.position),
            unrealized_pnl_bps=float(unrealized_bps),
            working_order_flag=1.0 if self.resting_order is not None else 0.0,
            working_order_age_bars=float(
                self.resting_order.age_bars if self.resting_order is not None else 0.0
            ),
            daily_drawdown_pct=float(dd_pct),
            time_to_1555_flat_norm=float(time_norm),
            spread_to_vol_ratio=float(spread_vol),
        )

    def step(self, ticket: OrderTicket) -> SimStepResult:
        """Advance simulator by 1 bar, applying wire latency, queue fills, brackets & 15:55 flat."""
        if self.idx >= len(self.bars) - 1:
            raise RuntimeError("Episode already finished; call reset() before stepping again")

        # Enqueue ticket with wire_latency_bars delay (wire_latency_bars=1 -> arrives at idx+1)
        arrive_idx = self.idx + max(1, self.sim_cfg.wire_latency_bars)
        self._wire_queue.append((arrive_idx, ticket))

        self.idx += 1
        bar = self.bars[self.idx]
        step_fees = 0.0
        adv_cost = 0.0
        fill_event: str | None = None
        forced_flat = False

        # 1. Hard 15:55 ET / 12:55 ET flat-by-close enforcement
        if self._is_at_or_after_flat_by(bar.ts_utc):
            forced_flat = True
            self.resting_order = None
            self._wire_queue.clear()
            if self.position != 0:
                slip = self.sim_cfg.marketable_slippage_ticks * self.spec.tick_size
                exit_px = (bar.bid_price - slip) if self.position > 0 else (bar.ask_price + slip)
                _, fee = self._close_position(exit_px)
                step_fees += fee
                fill_event = "forced_flat_1555"
        else:
            # 2. Check intrabar bracket on already-open position
            b_event, b_fee = self._check_intrabar_bracket(bar)
            step_fees += b_fee
            if b_event is not None:
                fill_event = b_event

            # 3. Activate any tickets arriving from the wire on this bar
            while self._wire_queue and self._wire_queue[0][0] <= self.idx:
                _, arriving = self._wire_queue.popleft()
                a_event, a_fee = self._activate_ticket(arriving, bar)
                step_fees += a_fee
                if a_event is not None:
                    fill_event = a_event

            # 4. Evaluate right-censored queue-reactive fill for any resting passive order
            if self.resting_order is not None:
                p_event, p_fee, p_adv = self._process_resting_order(bar)
                step_fees += p_fee
                adv_cost += p_adv
                if p_event is not None:
                    fill_event = p_event

        mark = 0.5 * (bar.bid_price + bar.ask_price)
        equity = self._equity(mark)
        reward = equity - self.prev_equity_usd
        self.prev_equity_usd = equity
        done = (self.idx >= len(self.bars) - 1) or forced_flat
        feedback = self._build_feedback(bar)

        return SimStepResult(
            bar=bar,
            reward_usd=float(reward),
            done=done,
            feedback=feedback,
            equity_usd=float(equity),
            realized_pnl_usd=float(self.realized_pnl_usd),
            unrealized_pnl_usd=float(self._unrealized_pnl(mark)),
            fees_paid_usd=float(step_fees),
            adverse_selection_cost_usd=float(adv_cost),
            fill_event=fill_event,
            forced_flat=forced_flat,
        )
