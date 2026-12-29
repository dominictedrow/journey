"""Hard paper-locked Order Executor wiring Graphormer -> SCOD -> CBF-QP -> Paper Ledger."""

from __future__ import annotations

from dataclasses import dataclass

from dt.common.calendar import IntradaySessionCalendar
from dt.common.config import (
    ALPACA_PAPER_BASE_URL,
    EXECUTION_MODE_LOCKED,
    ContractSpecCfg,
    DtSettings,
    PaperLockCfg,
)
from dt.common.schemas import OrderMode, OrderTicket, PortfolioFeedbackState
from dt.execution.alpaca_paper import AlpacaPaperExecutionClient, AlpacaPaperOrderPort
from dt.execution.cbf_qp import CbfProjectionResult, CbfQpSafetyShield
from dt.execution.scod_gate import FeedHealth, ScodFeedGate, ScodVerdict


def assert_paper_only_lock(
    execution_mode: str = EXECUTION_MODE_LOCKED,
    alpaca_url: str = ALPACA_PAPER_BASE_URL,
    api_key_id: str | None = None,
    account_id: str | None = None,
) -> None:
    """Hard paper-trading lock. Raises ``PermissionError`` on any live-trading attempt."""
    if execution_mode != EXECUTION_MODE_LOCKED:
        raise PermissionError(
            f"Live execution forbidden: execution_mode must be '{EXECUTION_MODE_LOCKED}', "
            f"got '{execution_mode}'"
        )
    if alpaca_url != ALPACA_PAPER_BASE_URL:
        raise PermissionError(
            f"Live execution forbidden: URL must equal '{ALPACA_PAPER_BASE_URL}', "
            f"got '{alpaca_url}'"
        )
    if api_key_id is not None and not api_key_id.startswith("PK"):
        raise PermissionError(
            "Live execution forbidden: Alpaca API key ID must start with paper prefix 'PK'"
        )
    if account_id is not None and not account_id.startswith("PA"):
        raise PermissionError(
            "Live execution forbidden: Alpaca account ID must start with paper prefix 'PA'"
        )


@dataclass(frozen=True)
class ExecutionAuditRecord:
    """Immutable audit trail record for every decision processed by ``PaperOrderExecutor``."""

    raw_ticket: OrderTicket
    executed_ticket: OrderTicket
    scod_verdict: ScodVerdict
    cbf_result: CbfProjectionResult
    execution_mode: str
    position_before: int
    position_after: int
    fill_price: float | None
    fee_usd: float
    realized_pnl_usd: float
    equity_usd: float
    broker_symbol: str | None = None
    broker_order_id: str | None = None
    client_order_id: str | None = None
    broker_action: str | None = None


class PaperOrderExecutor:
    """Paper-only executor routing tickets through SCOD gate, CBF-QP shield, and paper ledger."""

    def __init__(
        self,
        paper_lock: PaperLockCfg | None = None,
        scod_gate: ScodFeedGate | None = None,
        cbf_shield: CbfQpSafetyShield | None = None,
        contract_spec: ContractSpecCfg | None = None,
        calendar: IntradaySessionCalendar | None = None,
        initial_cash_usd: float = 1000.0,
        api_key_id: str | None = None,
        account_id: str | None = None,
        alpaca_broker: AlpacaPaperOrderPort | None = None,
    ) -> None:
        self.paper_lock = paper_lock or PaperLockCfg(
            execution_mode="PAPER_SIM_ONLY",
            alpaca_paper_url=ALPACA_PAPER_BASE_URL,
            required_key_prefix="PK",
            required_account_prefix="PA",
            default_contract="SPY",
            mirror_spy_shadow=True,
            route_alpaca_paper_orders=False,
            inverse_etf_symbol="SH",
        )
        self._api_key_id = api_key_id
        self._account_id = account_id
        self.alpaca_broker = alpaca_broker

        # Enforce hard paper-only lock at construction time
        assert_paper_only_lock(
            execution_mode=self.paper_lock.execution_mode,
            alpaca_url=self.paper_lock.alpaca_paper_url,
            api_key_id=self._api_key_id,
            account_id=self._account_id,
        )

        self.spec = contract_spec or ContractSpecCfg(
            unit_shares=0.30,
            point_value_usd=0.30,
            tick_size=0.01,
            tick_value_usd=0.003,
            exchange_fee_per_side_usd=0.002,
            initial_margin_usd=180.0,
        )
        self.calendar = calendar or IntradaySessionCalendar()
        self.scod_gate = scod_gate or ScodFeedGate()
        self.cbf_shield = cbf_shield or CbfQpSafetyShield(
            contract_spec=self.spec,
            calendar=self.calendar,
        )

        self.initial_cash_usd = initial_cash_usd
        self.cash_usd = initial_cash_usd
        self.peak_equity_usd = initial_cash_usd
        self.position_contracts: int = 0
        self.avg_entry_price: float = 0.0
        self.realized_pnl_usd: float = 0.0
        self.working_order: OrderTicket | None = None
        self.working_order_age_bars: int = 0
        self.audit_log: list[ExecutionAuditRecord] = []

    @classmethod
    def from_settings(
        cls,
        settings: DtSettings,
        api_key_id: str | None = None,
        account_id: str | None = None,
        *,
        connect_alpaca: bool = False,
        alpaca_broker: AlpacaPaperOrderPort | None = None,
    ) -> PaperOrderExecutor:
        """Instantiate ``PaperOrderExecutor`` strictly from ``DtSettings``."""
        sym = settings.risk_exec.paper_lock.default_contract
        spec = settings.rl_train.contracts[sym]
        cal = IntradaySessionCalendar(
            exchange=settings.data.calendar.exchange,
            flat_by_et=settings.risk_exec.cbf_qp.flat_by_et,
            early_flat_by_et=settings.risk_exec.cbf_qp.early_flat_by_et,
            moc_cutoff_et=settings.data.calendar.moc_cutoff_et,
        )
        secret_key = (
            api_key_id
            if api_key_id is not None
            else (
                settings.secrets.alpaca_api_key_id.get_secret_value()
                if settings.secrets.alpaca_api_key_id is not None
                else None
            )
        )
        broker = alpaca_broker
        if (
            broker is None
            and connect_alpaca
            and settings.risk_exec.paper_lock.route_alpaca_paper_orders
            and secret_key
            and settings.secrets.alpaca_api_secret_key is not None
        ):
            broker = AlpacaPaperExecutionClient(
                api_key_id=secret_key,
                api_secret_key=settings.secrets.alpaca_api_secret_key.get_secret_value(),
                base_url=settings.risk_exec.paper_lock.alpaca_paper_url,
            )
        return cls(
            paper_lock=settings.risk_exec.paper_lock,
            scod_gate=ScodFeedGate(settings.risk_exec.freshness),
            cbf_shield=CbfQpSafetyShield(
                cfg=settings.risk_exec.cbf_qp,
                contract_spec=spec,
                calendar=cal,
            ),
            contract_spec=spec,
            calendar=cal,
            initial_cash_usd=settings.rl_train.sim.initial_cash_usd,
            api_key_id=secret_key,
            account_id=account_id,
            alpaca_broker=broker,
        )

    def _unrealized_pnl(self, mark_price: float) -> float:
        if self.position_contracts == 0:
            return 0.0
        return (
            (mark_price - self.avg_entry_price)
            * self.position_contracts
            * self.spec.point_value_usd
        )

    def _equity(self, mark_price: float) -> float:
        return self.cash_usd + self._unrealized_pnl(mark_price)

    def _daily_pnl(self, mark_price: float) -> float:
        return self._equity(mark_price) - self.initial_cash_usd

    def _apply_paper_fill(
        self,
        ticket: OrderTicket,
        market_price: float,
        spread_ticks: float,
    ) -> tuple[float | None, float]:
        """Update internal paper ledger for the CBF-approved ticket."""
        half_spread = 0.5 * max(0.0, spread_ticks) * self.spec.tick_size
        mode = ticket.mode

        if mode == OrderMode.HOLD:
            if self.working_order is not None:
                self.working_order_age_bars += 1
            return None, 0.0

        if mode == OrderMode.FLATTEN:
            self.working_order = None
            self.working_order_age_bars = 0
            if self.position_contracts == 0:
                return None, 0.0
            side = 1 if self.position_contracts > 0 else -1
            qty = abs(self.position_contracts)
            exit_px = market_price - half_spread if side > 0 else market_price + half_spread
            gross = (exit_px - self.avg_entry_price) * side * qty * self.spec.point_value_usd
            fee = qty * self.spec.exchange_fee_per_side_usd
            self.cash_usd += gross - fee
            self.realized_pnl_usd += gross - fee
            self.position_contracts = 0
            self.avg_entry_price = 0.0
            return exit_px, fee

        if mode in (OrderMode.PASSIVE_LONG, OrderMode.PASSIVE_SHORT):
            self.working_order = ticket
            self.working_order_age_bars = 0
            return None, 0.0

        if mode in (OrderMode.MARKETABLE_LONG, OrderMode.MARKETABLE_SHORT):
            self.working_order = None
            self.working_order_age_bars = 0
            target_signed = (
                ticket.contracts if mode == OrderMode.MARKETABLE_LONG else -ticket.contracts
            )
            delta = target_signed - self.position_contracts
            if delta == 0:
                return None, 0.0
            trade_side = 1 if delta > 0 else -1
            fill_px = market_price + half_spread if trade_side > 0 else market_price - half_spread
            fee_total = 0.0

            # If crossing zero, close existing position first
            if self.position_contracts != 0 and (
                (self.position_contracts > 0 and target_signed <= 0)
                or (self.position_contracts < 0 and target_signed >= 0)
            ):
                old_side = 1 if self.position_contracts > 0 else -1
                old_qty = abs(self.position_contracts)
                gross = (
                    (fill_px - self.avg_entry_price)
                    * old_side
                    * old_qty
                    * self.spec.point_value_usd
                )
                close_fee = old_qty * self.spec.exchange_fee_per_side_usd
                self.cash_usd += gross - close_fee
                self.realized_pnl_usd += gross - close_fee
                fee_total += close_fee
                self.position_contracts = 0
                self.avg_entry_price = 0.0

            rem_qty = abs(target_signed - self.position_contracts)
            if rem_qty > 0:
                new_side = 1 if target_signed > 0 else -1
                if abs(target_signed) > abs(self.position_contracts):
                    old_qty = abs(self.position_contracts)
                    new_total = old_qty + rem_qty
                    self.avg_entry_price = (
                        (self.avg_entry_price * old_qty + fill_px * rem_qty) / float(new_total)
                        if old_qty > 0
                        else fill_px
                    )
                    open_fee = rem_qty * self.spec.exchange_fee_per_side_usd
                    self.cash_usd -= open_fee
                    self.realized_pnl_usd -= open_fee
                    fee_total += open_fee
                    self.position_contracts = new_side * new_total
                else:
                    # Reducing existing same-side position
                    old_side = 1 if self.position_contracts > 0 else -1
                    gross = (
                        (fill_px - self.avg_entry_price)
                        * old_side
                        * rem_qty
                        * self.spec.point_value_usd
                    )
                    red_fee = rem_qty * self.spec.exchange_fee_per_side_usd
                    self.cash_usd += gross - red_fee
                    self.realized_pnl_usd += gross - red_fee
                    fee_total += red_fee
                    self.position_contracts = target_signed
            return fill_px, fee_total

        return None, 0.0

    def process_ticket(
        self,
        ticket: OrderTicket,
        feed_health: FeedHealth,
        market_price: float,
        spread_ticks: float = 1.0,
        realized_vol_ticks: float = 4.0,
    ) -> tuple[ExecutionAuditRecord, PortfolioFeedbackState]:
        """Run ticket -> Paper Lock -> SCOD Gate -> CBF-QP -> Paper Ledger -> Feedback."""
        # Defense-in-depth hard paper lock on every execution call
        assert_paper_only_lock(
            execution_mode=self.paper_lock.execution_mode,
            alpaca_url=self.paper_lock.alpaca_paper_url,
            api_key_id=self._api_key_id,
            account_id=self._account_id,
        )

        pos_before = self.position_contracts
        verdict = self.scod_gate.check(feed_health)

        # Default to NO TRADE (HOLD) when SCOD/freshness fails, but NEVER block FLATTEN!
        gated_ticket = ticket
        if (not verdict.allow_new_risk) and ticket.mode not in (OrderMode.HOLD, OrderMode.FLATTEN):
            gated_ticket = OrderTicket(
                decision_ts_utc=ticket.decision_ts_utc,
                symbol=ticket.symbol,
                mode=OrderMode.HOLD,
                contracts=0,
                limit_offset_ticks=0,
                bracket_idx=ticket.bracket_idx,
                stop_ticks=ticket.stop_ticks,
                target_ticks=ticket.target_ticks,
                expected_edge_usd=ticket.expected_edge_usd,
                cvar_95_usd=ticket.cvar_95_usd,
                reason="scod_blocked_default_no_trade:" + ",".join(verdict.reasons),
            )

        daily_pnl = self._daily_pnl(market_price)
        cbf_res = self.cbf_shield.project(
            ticket=gated_ticket,
            current_contracts=self.position_contracts,
            daily_pnl_usd=daily_pnl,
            spread_ticks=spread_ticks,
            reference_price=market_price,
        )

        fill_px, fee = self._apply_paper_fill(
            ticket=cbf_res.ticket,
            market_price=market_price,
            spread_ticks=spread_ticks,
        )

        broker_sym: str | None = None
        broker_oid: str | None = None
        broker_cid: str | None = None
        broker_act: str | None = None
        if self.alpaca_broker is not None:
            target_units = self.position_contracts
            if cbf_res.ticket.mode == OrderMode.PASSIVE_LONG:
                target_units = cbf_res.ticket.contracts
            elif cbf_res.ticket.mode == OrderMode.PASSIVE_SHORT:
                target_units = -cbf_res.ticket.contracts
            route_out = self.alpaca_broker.sync_target_ticket(
                cbf_res.ticket,
                target_signed_units=target_units,
                unit_shares=self.spec.unit_shares,
                market_price=market_price,
                tick_size=self.spec.tick_size,
                inverse_etf_symbol=self.paper_lock.inverse_etf_symbol,
            )
            broker_sym = route_out.broker_symbol
            broker_oid = route_out.broker_order_id
            broker_cid = route_out.client_order_id
            broker_act = route_out.action

        eq = self._equity(market_price)
        self.peak_equity_usd = max(self.peak_equity_usd, eq)
        dd_pct = max(0.0, (self.peak_equity_usd - eq) / self.initial_cash_usd)

        unreal = self._unrealized_pnl(market_price)
        notional = max(1.0, abs(self.position_contracts) * market_price * self.spec.point_value_usd)
        unreal_bps = (unreal / notional) * 1e4 if self.position_contracts != 0 else 0.0

        mins_to_flat = self.calendar.minutes_to_flat(ticket.decision_ts_utc)
        time_norm = min(1.0, max(0.0, mins_to_flat / 385.0))
        spread_vol = max(0.0, spread_ticks) / max(realized_vol_ticks, 1e-3)

        feedback = PortfolioFeedbackState(
            norm_position=float(self.position_contracts) / float(self.cbf_shield.cfg.max_contracts),
            raw_contracts=int(self.position_contracts),
            unrealized_pnl_bps=float(unreal_bps),
            working_order_flag=1.0 if self.working_order is not None else 0.0,
            working_order_age_bars=float(self.working_order_age_bars),
            daily_drawdown_pct=float(dd_pct),
            time_to_1555_flat_norm=float(time_norm),
            spread_to_vol_ratio=float(spread_vol),
        )

        record = ExecutionAuditRecord(
            raw_ticket=ticket,
            executed_ticket=cbf_res.ticket,
            scod_verdict=verdict,
            cbf_result=cbf_res,
            execution_mode=EXECUTION_MODE_LOCKED,
            position_before=pos_before,
            position_after=self.position_contracts,
            fill_price=fill_px,
            fee_usd=float(fee),
            realized_pnl_usd=float(self.realized_pnl_usd),
            equity_usd=float(eq),
            broker_symbol=broker_sym,
            broker_order_id=broker_oid,
            client_order_id=broker_cid,
            broker_action=broker_act,
        )
        self.audit_log.append(record)
        return record, feedback
