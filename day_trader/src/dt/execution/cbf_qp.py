"""Sub-millisecond white-box Control Barrier Function Quadratic Program (CBF-QP) shield."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from datetime import date, datetime

import numpy as np
from scipy.optimize import minimize

from dt.common.calendar import ET, IntradaySessionCalendar
from dt.common.config import CbfQpCfg, ContractSpecCfg
from dt.common.schemas import OrderMode, OrderTicket


@dataclass(frozen=True)
class CbfProjectionResult:
    """Output of projecting an ``OrderTicket`` through the white-box CBF-QP safety shield."""

    ticket: OrderTicket
    was_modified: bool
    barrier_h_usd: float
    max_allowed_contracts: int
    required_edge_usd: float
    solve_time_ms: float
    reason: str


class CbfQpSafetyShield:
    """Sub-millisecond NumPy/SciPy CBF-QP shield enforcing drawdown, no-trade band & 15:55 flat.

    Uses exact closed-form KKT projection on the hot path (typically ``< 0.05 ms``) with optional
    ``scipy.optimize.minimize(..., method="SLSQP")`` cross-verification.
    """

    def __init__(
        self,
        cfg: CbfQpCfg | None = None,
        contract_spec: ContractSpecCfg | None = None,
        calendar: IntradaySessionCalendar | None = None,
    ) -> None:
        self.cfg = cfg or CbfQpCfg(
            max_contracts=5,
            max_daily_loss_usd=500.0,
            soft_drawdown_start_frac=0.50,
            cbf_gamma=0.35,
            no_trade_band_min_edge_usd=2.50,
            ellipsoid_pos_weight=1.0,
            ellipsoid_churn_weight=1.5,
            flat_by_et="15:55",
            early_flat_by_et="12:55",
        )
        self.spec = contract_spec or ContractSpecCfg(
            point_value_usd=5.0,
            tick_size=0.25,
            tick_value_usd=1.25,
            exchange_fee_per_side_usd=0.35,
            initial_margin_usd=1500.0,
        )
        self.calendar = calendar or IntradaySessionCalendar(
            flat_by_et=self.cfg.flat_by_et,
            early_flat_by_et=self.cfg.early_flat_by_et,
        )
        # Cache session flat_by_utc per ET date so hot-path avoids repeated calendar queries
        self._flat_by_cache: dict[date, datetime | None] = {}

    def _flat_by_utc_cached(self, session_date: date) -> datetime | None:
        if session_date not in self._flat_by_cache:
            if self.calendar.is_session(session_date):
                self._flat_by_cache[session_date] = self.calendar.flat_by_utc(session_date)
            else:
                self._flat_by_cache[session_date] = None
        return self._flat_by_cache[session_date]

    def _desired_signed_position(self, ticket: OrderTicket, current_contracts: int) -> int:
        if ticket.mode == OrderMode.HOLD:
            return current_contracts
        if ticket.mode == OrderMode.FLATTEN:
            return 0
        qty = max(0, min(ticket.contracts, self.cfg.max_contracts))
        if ticket.mode in (OrderMode.PASSIVE_LONG, OrderMode.MARKETABLE_LONG):
            return qty
        if ticket.mode in (OrderMode.PASSIVE_SHORT, OrderMode.MARKETABLE_SHORT):
            return -qty
        return current_contracts

    @staticmethod
    def _solve_qp_kkt(
        q_des: float,
        q_cur: float,
        q_cap: float,
        w_pos: float,
        w_churn: float,
        verify_with_slsqp: bool = False,
    ) -> float:
        """Solve ``min_q 0.5*(w_pos*(q - q_des)^2 + w_churn*(q - q_cur)^2) s.t. |q| <= q_cap``.

        Note: Here we project toward ``q_des`` with exact KKT box constraint ``[-q_cap, +q_cap]``.
        When ``w_churn == 0`` this is pure Euclidean projection ``clip(q_des, -q_cap, q_cap)``.
        """
        denom = w_pos + w_churn
        q_unconstrained = (w_pos * q_des + w_churn * q_cur) / max(denom, 1e-12)
        q_kkt = float(np.clip(q_unconstrained, -q_cap, q_cap))

        if verify_with_slsqp:
            res = minimize(
                fun=lambda q: 0.5
                * (w_pos * (q[0] - q_des) ** 2 + w_churn * (q[0] - q_cur) ** 2),
                x0=np.asarray([q_kkt], dtype=np.float64),
                jac=lambda q: np.asarray(
                    [w_pos * (q[0] - q_des) + w_churn * (q[0] - q_cur)], dtype=np.float64
                ),
                bounds=[(-q_cap, q_cap)],
                method="SLSQP",
            )
            if res.success:
                return float(res.x[0])
        return q_kkt

    def compute_drawdown_cap(
        self,
        daily_pnl_usd: float,
        stop_ticks: int,
    ) -> tuple[float, float, int]:
        """Compute discrete-time CBF barrier ``h(x_t)`` and continuous/integer contract cap.

        Enforces discrete-time barrier ``h(x_{t+1}) >= (1 - gamma) * h(x_t)`` AND smooth
        linear drawdown tapering once loss exceeds ``soft_drawdown_start_frac * max_daily_loss``.
        """
        daily_loss = max(0.0, -daily_pnl_usd)
        l_max = self.cfg.max_daily_loss_usd
        h_t = l_max - daily_loss
        if h_t <= 0.0:
            return h_t, 0.0, 0

        # Worst-case 1-step risk per contract using bracket stop_ticks (min 4 ticks)
        risk_per_contract = max(4, stop_ticks) * self.spec.tick_value_usd + (
            2.0 * self.spec.exchange_fee_per_side_usd
        )
        # Discrete-time CBF condition: |q| * risk_per_contract <= gamma * h(x_t)
        cbf_cap = (self.cfg.cbf_gamma * h_t) / max(risk_per_contract, 1e-6)

        # Smooth soft-drawdown scaling after soft_drawdown_start_frac * max_daily_loss_usd
        dd_frac = daily_loss / l_max
        start_frac = self.cfg.soft_drawdown_start_frac
        if dd_frac > start_frac:
            scale = max(0.0, (1.0 - dd_frac) / (1.0 - start_frac))
            soft_cap = float(self.cfg.max_contracts) * scale
        else:
            soft_cap = float(self.cfg.max_contracts)

        cont_cap = min(float(self.cfg.max_contracts), soft_cap, cbf_cap)
        int_cap = int(math.floor(max(0.0, cont_cap) + 1e-9))
        return h_t, cont_cap, int_cap

    def required_no_trade_edge_usd(
        self,
        q_cur: int,
        q_target: int,
        spread_ticks: float,
        reference_price: float | None = None,
    ) -> float:
        """Ellipsoidal No-Trade Band edge threshold clearing round-trip friction + churn penalty."""
        delta_q = abs(q_target - q_cur)
        if delta_q == 0:
            return 0.0

        round_trip_friction = delta_q * (
            2.0 * self.spec.exchange_fee_per_side_usd
            + max(0.0, spread_ticks) * self.spec.tick_value_usd
        )
        # Ellipsoidal penalty grows with target size and turnover/reversal magnitude
        norm_pos = abs(q_target) / float(self.cfg.max_contracts)
        norm_churn = delta_q / float(self.cfg.max_contracts)
        ellipsoid_norm = math.sqrt(
            self.cfg.ellipsoid_pos_weight * (norm_pos**2)
            + self.cfg.ellipsoid_churn_weight * (norm_churn**2)
        )
        if (
            self.cfg.no_trade_band_min_edge_bps is not None
            and reference_price is not None
            and reference_price > 0.0
        ):
            active_notional_usd = (
                float(delta_q) * self.spec.point_value_usd * float(reference_price)
            )
            base_band_usd = active_notional_usd * (
                float(self.cfg.no_trade_band_min_edge_bps) * 1.0e-4
            )
        else:
            base_band_usd = self.cfg.no_trade_band_min_edge_usd
        band_margin = base_band_usd * max(1.0, ellipsoid_norm)
        return round_trip_friction + band_margin

    def project(
        self,
        ticket: OrderTicket,
        current_contracts: int,
        daily_pnl_usd: float,
        spread_ticks: float = 1.0,
        verify_with_slsqp: bool = False,
        reference_price: float | None = None,
    ) -> CbfProjectionResult:
        """Project ``OrderTicket`` onto the safe invariant set in sub-millisecond time."""
        t0 = time.perf_counter()
        ts_utc = ticket.decision_ts_utc
        ts_et = ts_utc.astimezone(ET)
        flat_by_utc = self._flat_by_utc_cached(ts_et.date())

        h_t, cont_cap, max_allowed = self.compute_drawdown_cap(
            daily_pnl_usd=daily_pnl_usd,
            stop_ticks=ticket.stop_ticks,
        )

        # 1. Hard Gate: At/after flat_by_utc (15:55 ET normal, 12:55 ET early-close) or non-session
        if flat_by_utc is None or ts_utc >= flat_by_utc:
            forced_mode = OrderMode.FLATTEN if current_contracts != 0 else OrderMode.HOLD
            safe_ticket = OrderTicket(
                decision_ts_utc=ts_utc,
                symbol=ticket.symbol,
                mode=forced_mode,
                contracts=0,
                limit_offset_ticks=0,
                bracket_idx=ticket.bracket_idx,
                stop_ticks=ticket.stop_ticks,
                target_ticks=ticket.target_ticks,
                expected_edge_usd=ticket.expected_edge_usd,
                cvar_95_usd=ticket.cvar_95_usd,
                reason="cbf_forced_flat_by_close",
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return CbfProjectionResult(
                ticket=safe_ticket,
                was_modified=(
                    safe_ticket.mode != ticket.mode or safe_ticket.contracts != ticket.contracts
                ),
                barrier_h_usd=h_t,
                max_allowed_contracts=0,
                required_edge_usd=0.0,
                solve_time_ms=dt_ms,
                reason="cbf_forced_flat_by_close",
            )

        # 2. Hard Gate: Max daily loss limit breached (h(x_t) <= 0)
        if h_t <= 0.0:
            forced_mode = OrderMode.FLATTEN if current_contracts != 0 else OrderMode.HOLD
            safe_ticket = OrderTicket(
                decision_ts_utc=ts_utc,
                symbol=ticket.symbol,
                mode=forced_mode,
                contracts=0,
                limit_offset_ticks=0,
                bracket_idx=ticket.bracket_idx,
                stop_ticks=ticket.stop_ticks,
                target_ticks=ticket.target_ticks,
                expected_edge_usd=ticket.expected_edge_usd,
                cvar_95_usd=ticket.cvar_95_usd,
                reason="cbf_max_daily_loss_breach",
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return CbfProjectionResult(
                ticket=safe_ticket,
                was_modified=(
                    safe_ticket.mode != ticket.mode or safe_ticket.contracts != ticket.contracts
                ),
                barrier_h_usd=h_t,
                max_allowed_contracts=0,
                required_edge_usd=0.0,
                solve_time_ms=dt_ms,
                reason="cbf_max_daily_loss_breach",
            )

        # 3. Allow explicit FLATTEN or HOLD immediately (risk-reducing / neutral)
        if ticket.mode in (OrderMode.HOLD, OrderMode.FLATTEN):
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return CbfProjectionResult(
                ticket=ticket,
                was_modified=False,
                barrier_h_usd=h_t,
                max_allowed_contracts=max_allowed,
                required_edge_usd=0.0,
                solve_time_ms=dt_ms,
                reason="pass_through_neutral_or_flatten",
            )

        # 4. Solve CBF-QP projection onto [-cont_cap, +cont_cap]
        q_des = float(self._desired_signed_position(ticket, current_contracts))
        q_star = self._solve_qp_kkt(
            q_des=q_des,
            q_cur=float(current_contracts),
            q_cap=cont_cap,
            w_pos=self.cfg.ellipsoid_pos_weight,
            w_churn=0.0,  # Churn suppression handled explicitly by ellipsoidal no-trade band
            verify_with_slsqp=verify_with_slsqp,
        )
        # Round conservatively toward zero so integer contracts strictly satisfy the barrier
        q_safe = int(math.copysign(math.floor(abs(q_star) + 1e-9), q_star)) if q_star != 0.0 else 0

        if q_safe == 0:
            forced_mode = OrderMode.FLATTEN if current_contracts != 0 else OrderMode.HOLD
            safe_ticket = OrderTicket(
                decision_ts_utc=ts_utc,
                symbol=ticket.symbol,
                mode=forced_mode,
                contracts=0,
                limit_offset_ticks=0,
                bracket_idx=ticket.bracket_idx,
                stop_ticks=ticket.stop_ticks,
                target_ticks=ticket.target_ticks,
                expected_edge_usd=ticket.expected_edge_usd,
                cvar_95_usd=ticket.cvar_95_usd,
                reason="cbf_drawdown_zero_cap",
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return CbfProjectionResult(
                ticket=safe_ticket,
                was_modified=True,
                barrier_h_usd=h_t,
                max_allowed_contracts=max_allowed,
                required_edge_usd=0.0,
                solve_time_ms=dt_ms,
                reason="cbf_drawdown_zero_cap",
            )

        # 5. Ellipsoidal No-Trade Band: suppress churn when expected edge < friction + band
        req_edge = self.required_no_trade_edge_usd(
            q_cur=current_contracts,
            q_target=q_safe,
            spread_ticks=spread_ticks,
            reference_price=reference_price,
        )
        if q_safe != current_contracts and ticket.expected_edge_usd < req_edge:
            safe_ticket = OrderTicket(
                decision_ts_utc=ts_utc,
                symbol=ticket.symbol,
                mode=OrderMode.HOLD,
                contracts=0,
                limit_offset_ticks=0,
                bracket_idx=ticket.bracket_idx,
                stop_ticks=ticket.stop_ticks,
                target_ticks=ticket.target_ticks,
                expected_edge_usd=ticket.expected_edge_usd,
                cvar_95_usd=ticket.cvar_95_usd,
                reason="cbf_no_trade_band_suppressed",
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return CbfProjectionResult(
                ticket=safe_ticket,
                was_modified=True,
                barrier_h_usd=h_t,
                max_allowed_contracts=max_allowed,
                required_edge_usd=req_edge,
                solve_time_ms=dt_ms,
                reason="cbf_no_trade_band_suppressed",
            )

        # 6. Emit projected safe ticket (preserving passive/marketable intent)
        safe_contracts = abs(q_safe)
        modified = safe_contracts != ticket.contracts
        reason = "cbf_drawdown_scaled" if modified else "cbf_approved"
        safe_ticket = OrderTicket(
            decision_ts_utc=ts_utc,
            symbol=ticket.symbol,
            mode=ticket.mode,
            contracts=safe_contracts,
            limit_offset_ticks=ticket.limit_offset_ticks,
            bracket_idx=ticket.bracket_idx,
            stop_ticks=ticket.stop_ticks,
            target_ticks=ticket.target_ticks,
            expected_edge_usd=ticket.expected_edge_usd,
            cvar_95_usd=ticket.cvar_95_usd,
            reason=reason,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return CbfProjectionResult(
            ticket=safe_ticket,
            was_modified=modified,
            barrier_h_usd=h_t,
            max_allowed_contracts=max_allowed,
            required_edge_usd=req_edge,
            solve_time_ms=dt_ms,
            reason=reason,
        )
