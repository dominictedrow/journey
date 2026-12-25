"""Tests for sub-ms CBF-QP shield, early-close flatten, SCOD gate, and hard PAPER-ONLY lock."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pytest

from dt.common.calendar import ET, IntradaySessionCalendar
from dt.common.config import ALPACA_PAPER_BASE_URL, EXECUTION_MODE_LOCKED, load_settings
from dt.common.schemas import OrderMode, OrderTicket
from dt.execution import (
    CbfQpSafetyShield,
    FeedHealth,
    PaperOrderExecutor,
    ScodFeedGate,
    assert_paper_only_lock,
)


def _make_ticket(
    ts_et: datetime,
    mode: OrderMode = OrderMode.MARKETABLE_LONG,
    contracts: int = 5,
    expected_edge_usd: float = 40.0,
    stop_ticks: int = 4,
    target_ticks: int = 6,
) -> OrderTicket:
    return OrderTicket(
        decision_ts_utc=ts_et.astimezone(UTC),
        symbol="MES",
        mode=mode,
        contracts=contracts,
        limit_offset_ticks=0,
        bracket_idx=0,
        stop_ticks=stop_ticks,
        target_ticks=target_ticks,
        expected_edge_usd=expected_edge_usd,
        cvar_95_usd=-15.0,
    )


def test_cbf_qp_latency_drawdown_scaling_and_no_trade_band() -> None:
    settings = load_settings()
    shield = CbfQpSafetyShield(
        cfg=settings.risk_exec.cbf_qp,
        contract_spec=settings.rl_train.contracts["MES"],
        calendar=IntradaySessionCalendar(),
    )
    # Normal trading session mid-day: Tuesday 2026-03-10 11:00 ET
    ts_et = datetime(2026, 3, 10, 11, 0, tzinfo=ET)

    # Warm calendar cache once, then assert hot-path solve latency < 1.0 ms (target < 0.3 ms)
    ticket_full = _make_ticket(ts_et, contracts=5, expected_edge_usd=50.0)
    _ = shield.project(ticket_full, current_contracts=0, daily_pnl_usd=0.0)

    res_ok = shield.project(
        ticket_full,
        current_contracts=0,
        daily_pnl_usd=0.0,
        spread_ticks=1.0,
        verify_with_slsqp=False,
    )
    assert res_ok.solve_time_ms < 1.0
    assert res_ok.ticket.mode == OrderMode.MARKETABLE_LONG
    assert res_ok.ticket.contracts == 5

    # Cross-check closed-form KKT matches SLSQP solver
    res_slsqp = shield.project(
        ticket_full,
        current_contracts=0,
        daily_pnl_usd=-350.0,
        spread_ticks=1.0,
        verify_with_slsqp=True,
    )
    res_kkt = shield.project(
        ticket_full,
        current_contracts=0,
        daily_pnl_usd=-350.0,
        spread_ticks=1.0,
        verify_with_slsqp=False,
    )
    assert res_kkt.ticket.contracts == res_slsqp.ticket.contracts
    # At -$350 drawdown (> 50% of $500 max daily loss), contracts MUST scale down below 5
    assert 0 < res_kkt.ticket.contracts < 5
    assert res_kkt.was_modified is True

    # Max daily loss breach (-$505 >= $500) forces FLATTEN if holding, HOLD if flat
    res_breach = shield.project(ticket_full, current_contracts=2, daily_pnl_usd=-505.0)
    assert res_breach.ticket.mode == OrderMode.FLATTEN
    assert res_breach.ticket.contracts == 0

    # Ellipsoidal No-Trade Band suppresses low-edge churn below round-trip friction + min edge
    low_edge_ticket = _make_ticket(ts_et, contracts=2, expected_edge_usd=1.0)
    res_suppressed = shield.project(
        low_edge_ticket, current_contracts=0, daily_pnl_usd=0.0, spread_ticks=1.0
    )
    assert res_suppressed.ticket.mode == OrderMode.HOLD
    assert res_suppressed.ticket.contracts == 0
    assert res_suppressed.reason == "cbf_no_trade_band_suppressed"


def test_cbf_qp_1555_regular_and_1255_early_close_forced_flatten() -> None:
    settings = load_settings()
    cal = IntradaySessionCalendar()
    shield = CbfQpSafetyShield(
        cfg=settings.risk_exec.cbf_qp,
        contract_spec=settings.rl_train.contracts["MES"],
        calendar=cal,
    )

    # Regular session: 2026-03-10 at 15:55 ET -> forced FLATTEN
    reg_flat_et = datetime(2026, 3, 10, 15, 55, tzinfo=ET)
    res_reg = shield.project(
        _make_ticket(reg_flat_et, contracts=3), current_contracts=2, daily_pnl_usd=0.0
    )
    assert res_reg.ticket.mode == OrderMode.FLATTEN
    assert res_reg.reason == "cbf_forced_flat_by_close"

    # Early-close XNYS session: Black Friday 2026-11-27 closes at 13:00 ET -> flat_by 12:55 ET!
    early_date = datetime(2026, 11, 27, 12, 55, tzinfo=ET)
    assert cal.is_early_close(early_date.date()) is True

    # At 12:50 ET on early-close day: trading still permitted
    early_before = datetime(2026, 11, 27, 12, 50, tzinfo=ET)
    res_before = shield.project(
        _make_ticket(early_before, contracts=2, expected_edge_usd=40.0),
        current_contracts=0,
        daily_pnl_usd=0.0,
    )
    assert res_before.ticket.mode == OrderMode.MARKETABLE_LONG

    # At 12:55 ET on early-close day: forced FLATTEN!
    res_early = shield.project(
        _make_ticket(early_date, contracts=2, expected_edge_usd=40.0),
        current_contracts=2,
        daily_pnl_usd=0.0,
    )
    assert res_early.ticket.mode == OrderMode.FLATTEN
    assert res_early.reason == "cbf_forced_flat_by_close"


def test_scod_stale_and_ood_default_no_trade_while_permitting_flatten() -> None:
    settings = load_settings()
    gate = ScodFeedGate(settings.risk_exec.freshness)
    rng = np.random.default_rng(55)
    clean_train = rng.normal(loc=0.0, scale=1.0, size=(300, 10))
    gate.fit(clean_train, use_ledoit_wolf=True)

    # Clean in-distribution fresh feed -> allowed
    v_ok = gate.check(FeedHealth(quote_age_s=2.0, bar_age_s=10.0, feature_vector=np.zeros(10)))
    assert v_ok.allow_new_risk is True
    assert v_ok.allow_flatten is True

    # Stale quote feed (>30s) -> block new risk, still allow flatten
    v_stale = gate.check(FeedHealth(quote_age_s=45.0, bar_age_s=10.0, feature_vector=np.zeros(10)))
    assert v_stale.allow_new_risk is False
    assert v_stale.allow_flatten is True

    # SCOD Mahalanobis OOD breach -> block new risk, still allow flatten
    v_ood = gate.check(
        FeedHealth(quote_age_s=1.0, bar_age_s=5.0, feature_vector=np.full(10, 15.0))
    )
    assert v_ood.allow_new_risk is False
    assert v_ood.mahalanobis_dist > settings.risk_exec.freshness.scod_mahalanobis_max
    assert v_ood.allow_flatten is True

    # End-to-end PaperOrderExecutor: stale feed forces HOLD on new entry, still permits FLATTEN
    executor = PaperOrderExecutor.from_settings(
        settings, api_key_id="PKTEST12345", account_id="PA123456"
    )
    ts_et = datetime(2026, 3, 10, 11, 0, tzinfo=ET)
    # First open 2 long contracts on fresh feed
    rec_open, fb_open = executor.process_ticket(
        ticket=_make_ticket(
            ts_et, mode=OrderMode.MARKETABLE_LONG, contracts=2, expected_edge_usd=30.0
        ),
        feed_health=FeedHealth(quote_age_s=1.0, bar_age_s=5.0),
        market_price=5800.0,
    )
    assert fb_open.raw_contracts == 2
    assert rec_open.execution_mode == EXECUTION_MODE_LOCKED

    # Next: stale feed blocks adding more contracts (defaults to HOLD)
    rec_blocked, fb_blocked = executor.process_ticket(
        ticket=_make_ticket(
            ts_et, mode=OrderMode.MARKETABLE_LONG, contracts=4, expected_edge_usd=40.0
        ),
        feed_health=FeedHealth(quote_age_s=99.0, bar_age_s=5.0),
        market_price=5801.0,
    )
    assert rec_blocked.executed_ticket.mode == OrderMode.HOLD
    assert fb_blocked.raw_contracts == 2

    # Next: explicit FLATTEN MUST still execute even when feed is stale/missing!
    rec_flat, fb_flat = executor.process_ticket(
        ticket=_make_ticket(ts_et, mode=OrderMode.FLATTEN, contracts=0),
        feed_health=FeedHealth(quote_age_s=99.0, bar_age_s=200.0, critical_feed_missing=True),
        market_price=5801.0,
    )
    assert rec_flat.executed_ticket.mode == OrderMode.FLATTEN
    assert fb_flat.raw_contracts == 0


def test_hard_paper_only_lock_rejects_live_credentials_and_urls() -> None:
    # Valid paper credentials pass
    assert_paper_only_lock(
        execution_mode=EXECUTION_MODE_LOCKED,
        alpaca_url=ALPACA_PAPER_BASE_URL,
        api_key_id="PK123456789",
        account_id="PA987654321",
    )

    # Non-paper execution mode raises PermissionError
    with pytest.raises(PermissionError):
        assert_paper_only_lock(execution_mode="LIVE", alpaca_url=ALPACA_PAPER_BASE_URL)

    # Any non-paper URL raises PermissionError
    with pytest.raises(PermissionError):
        assert_paper_only_lock(
            execution_mode=EXECUTION_MODE_LOCKED,
            alpaca_url="https://api.alpaca.markets",
        )

    # Live key prefix ("AK...") raises PermissionError
    with pytest.raises(PermissionError):
        assert_paper_only_lock(
            execution_mode=EXECUTION_MODE_LOCKED,
            alpaca_url=ALPACA_PAPER_BASE_URL,
            api_key_id="AKLIVEKEY999",
            account_id="PA123456",
        )

    # Non-PA account prefix raises PermissionError
    with pytest.raises(PermissionError):
        assert_paper_only_lock(
            execution_mode=EXECUTION_MODE_LOCKED,
            alpaca_url=ALPACA_PAPER_BASE_URL,
            api_key_id="PKPAPERKEY999",
            account_id="LA123456",
        )

    # PaperOrderExecutor itself rejects non-PK / non-PA on construction
    settings = load_settings()
    with pytest.raises(PermissionError):
        PaperOrderExecutor.from_settings(settings, api_key_id="AKBAD", account_id="PA123")
    with pytest.raises(PermissionError):
        PaperOrderExecutor.from_settings(settings, api_key_id="PKGOOD", account_id="XX123")
