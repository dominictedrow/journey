"""Unit and hand-worked accounting tests for PortfolioSimulator and CostModel (Wave 1, S1)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from contracts.calendar import get_xnys
from src.backtest import (
    CostModel,
    CostModelConfig,
    PortfolioSimulator,
    SimulatorConfig,
    TradeOrder,
    TradingRules,
    bars_from_series_df,
    compute_day14_exit_time,
    compute_starting_exit_levels,
)
from tests.fake_data.loader import load_fake_tables

# Deterministic non-zero cost model used across the 10 hand-worked trades.
# Equity borrow APR 3.65% with 365-day basis => exactly $0.0001 per $1 notional per overnight day.
HAND_COSTS = CostModelConfig(
    equity_half_spread_bps=2.0,
    equity_slippage_bps=1.0,
    equity_commission_per_share=0.01,
    equity_commission_bps=0.0,
    equity_sell_fee_bps=0.0,
    equity_short_borrow_apr=0.0365,
    crypto_half_spread_bps=10.0,
    crypto_slippage_bps=5.0,
    crypto_commission_bps=15.0,
    min_commission_per_order=0.0,
    borrow_day_count=365.0,
)


def _make_bars(rows: list[tuple[str, str, float, float, float, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "asset_id": asset_id,
                "timestamp": pd.Timestamp(ts, tz="UTC"),
                "open": float(o),
                "high": float(h),
                "low": float(lo),
                "close": float(c),
            }
            for asset_id, ts, o, h, lo, c in rows
        ]
    )


def _xnys_daily_rows(
    asset_id: str,
    start_date: str,
    end_date: str,
    ohlc_fn,
) -> list[tuple[str, str, float, float, float, float]]:
    cal = get_xnys()
    sessions = cal.sessions_in_range(start_date, end_date)
    out = []
    for i, s in enumerate(sessions):
        close_utc = cal.session_close(s).tz_convert("UTC").isoformat()
        o, h, lo, c = ohlc_fn(i, s)
        out.append((asset_id, close_utc, o, h, lo, c))
    return out


def _sim(
    initial_equity: float = 100_000.0,
    cost_config: CostModelConfig = HAND_COSTS,
    **kwargs,
) -> PortfolioSimulator:
    return PortfolioSimulator(
        SimulatorConfig(
            initial_equity=initial_equity,
            rules=TradingRules.from_yaml(),
            cost_config=cost_config,
            **kwargs,
        )
    )


def _assert_accounting_invariant(res, initial_equity: float) -> None:
    realized_sum = sum(t.net_pnl for t in res.trades)
    assert len(res.open_positions) == 0
    assert math.isclose(res.metrics.final_equity - initial_equity, realized_sum, abs_tol=1e-8)
    assert math.isclose(res.metrics.total_net_pnl, res.metrics.total_gross_pnl - res.metrics.total_costs, abs_tol=1e-8)


# ---------------------------------------------------------------------------
# 10 HAND-WORKED TRADES (exact cent match, atol=0.01)
# ---------------------------------------------------------------------------


def test_hand_01_long_equity_take_profit() -> None:
    # Trade 1: Long 100 AAPL @ $100.00, TP=$110.00, SL=$95.00. Hits TP on Day 2 (H=111, L=98).
    # Entry fill: 100 * (1 + 0.0003) = $100.03; Exit fill: 110 * (1 - 0.0003) = $109.967
    # Gross P&L:  100 * (110 - 100) = +$1,000.00
    # Spread:     100*100*0.0002 + 100*110*0.0002 = 2.00 + 2.20 = $4.20
    # Slippage:   100*100*0.0001 + 100*110*0.0001 = 1.00 + 1.10 = $2.10
    # Commission: 100*0.01 + 100*0.01 = $2.00
    # Total cost: 4.20 + 2.10 + 2.00 = $8.30
    # Net P&L:    1000.00 - 8.30 = +$991.70  |  Final equity: $100,991.70
    bars = _make_bars(
        [
            ("AAPL", "2025-01-06T21:00:00Z", 100.0, 102.0, 99.0, 101.0),
            ("AAPL", "2025-01-07T21:00:00Z", 102.0, 105.0, 101.0, 104.0),
            ("AAPL", "2025-01-08T21:00:00Z", 104.0, 111.0, 98.0, 109.0),
        ]
    )
    order = TradeOrder(
        order_id="T01",
        asset_id="AAPL",
        asset_class="equity",
        direction="long",
        entry_time="2025-01-06T21:00:00Z",
        entry_price=100.0,
        quantity=100,
        take_profit=110.0,
        stop_loss=95.0,
    )
    res = _sim().run([order], bars)
    assert len(res.trades) == 1
    t = res.trades[0]
    assert t.exit_reason == "take_profit"
    assert not t.is_gap_fill
    assert np.isclose(t.entry_fill_price, 100.03, atol=1e-6)
    assert np.isclose(t.exit_fill_price, 109.967, atol=1e-6)
    assert np.isclose(t.gross_pnl, 1000.00, atol=0.01)
    assert np.isclose(t.spread_cost, 4.20, atol=0.01)
    assert np.isclose(t.slippage_cost, 2.10, atol=0.01)
    assert np.isclose(t.commission_cost, 2.00, atol=0.01)
    assert np.isclose(t.borrow_cost, 0.00, atol=0.01)
    assert np.isclose(t.total_cost, 8.30, atol=0.01)
    assert np.isclose(t.net_pnl, 991.70, atol=0.01)
    assert np.isclose(res.metrics.final_equity, 100_991.70, atol=0.01)
    _assert_accounting_invariant(res, 100_000.0)


def test_hand_02_long_equity_stop_loss_ambiguous_bar() -> None:
    # Trade 2: Long 50 MSFT @ $200.00, TP=$220.00, SL=$190.00.
    # Day 1 bar has O=200, H=221 (>= TP), L=189 (<= SL) -> conservative rule hits SL first @ $190.00.
    # Entry fill: 200 * 1.0003 = $200.06; Exit fill: 190 * 0.9997 = $189.943
    # Gross P&L:  50 * (190 - 200) = -$500.00
    # Spread:     50*200*0.0002 + 50*190*0.0002 = 2.00 + 1.90 = $3.90
    # Slippage:   50*200*0.0001 + 50*190*0.0001 = 1.00 + 0.95 = $1.95
    # Commission: 50*0.01 + 50*0.01 = $1.00
    # Total cost: $6.85
    # Net P&L:    -500.00 - 6.85 = -$506.85  |  Final equity: $99,493.15
    bars = _make_bars(
        [
            ("MSFT", "2025-01-06T21:00:00Z", 200.0, 203.0, 198.0, 200.0),
            ("MSFT", "2025-01-07T21:00:00Z", 200.0, 221.0, 189.0, 215.0),
        ]
    )
    order = TradeOrder(
        order_id="T02",
        asset_id="MSFT",
        asset_class="equity",
        direction="long",
        entry_time="2025-01-06T21:00:00Z",
        entry_price=200.0,
        quantity=50,
        take_profit=220.0,
        stop_loss=190.0,
    )
    res = _sim().run([order], bars)
    assert len(res.trades) == 1
    t = res.trades[0]
    assert t.exit_reason == "stop_loss"
    assert t.exit_detail == "ambiguous_bar_sl_first"
    assert not t.is_gap_fill
    assert np.isclose(t.gross_pnl, -500.00, atol=0.01)
    assert np.isclose(t.total_cost, 6.85, atol=0.01)
    assert np.isclose(t.net_pnl, -506.85, atol=0.01)
    assert np.isclose(res.metrics.final_equity, 99_493.15, atol=0.01)
    _assert_accounting_invariant(res, 100_000.0)


def test_hand_03_long_equity_overnight_gap_down_through_sl() -> None:
    # Trade 3: Long 40 NVDA @ $150.00, TP=$170.00, SL=$140.00.
    # Next bar opens at $130.00 (gaps $10 below SL!) -> MUST fill at $130.00, NOT $140.00.
    # Gross P&L:  40 * (130 - 150) = -$800.00
    # Spread:     40*150*0.0002 + 40*130*0.0002 = 1.20 + 1.04 = $2.24
    # Slippage:   40*150*0.0001 + 40*130*0.0001 = 0.60 + 0.52 = $1.12
    # Commission: 40*0.01 + 40*0.01 = $0.80
    # Total cost: $4.16
    # Net P&L:    -800.00 - 4.16 = -$804.16  |  Final equity: $99,195.84
    bars = _make_bars(
        [
            ("NVDA", "2025-01-06T21:00:00Z", 150.0, 152.0, 148.0, 150.0),
            ("NVDA", "2025-01-07T21:00:00Z", 130.0, 145.0, 128.0, 138.0),
        ]
    )
    order = TradeOrder(
        order_id="T03",
        asset_id="NVDA",
        asset_class="equity",
        direction="long",
        entry_time="2025-01-06T21:00:00Z",
        entry_price=150.0,
        quantity=40,
        take_profit=170.0,
        stop_loss=140.0,
    )
    res = _sim().run([order], bars)
    assert len(res.trades) == 1
    t = res.trades[0]
    assert t.exit_reason == "stop_loss"
    assert t.exit_detail == "gap_down_through_sl"
    assert t.is_gap_fill
    assert np.isclose(t.exit_ref_price, 130.00, atol=1e-6)
    assert np.isclose(t.gross_pnl, -800.00, atol=0.01)
    assert np.isclose(t.total_cost, 4.16, atol=0.01)
    assert np.isclose(t.net_pnl, -804.16, atol=0.01)
    assert np.isclose(res.metrics.final_equity, 99_195.84, atol=0.01)
    _assert_accounting_invariant(res, 100_000.0)


def test_hand_04_short_equity_take_profit() -> None:
    # Trade 4: Short 25 TSLA @ $100.00 ($2,500 <= 3% cap of $3,000), TP=$90.00, SL=$105.00.
    # Entered Mon 2025-01-06, exited Fri 2025-01-10 (4 calendar nights) at TP $90.00.
    # Gross P&L:  25 * (100 - 90) = +$250.00
    # Spread:     25*100*0.0002 + 25*90*0.0002 = 0.50 + 0.45 = $0.95
    # Slippage:   25*100*0.0001 + 25*90*0.0001 = 0.25 + 0.225 = $0.475
    # Commission: 25*0.01 + 25*0.01 = $0.50
    # Borrow:     2500 * 0.0365 * (4/365) = $1.00
    # Total cost: $2.925
    # Net P&L:    250.00 - 2.925 = +$247.075  |  Final equity: $100,247.075
    bars = _make_bars(
        [
            ("TSLA", "2025-01-06T21:00:00Z", 100.0, 101.0, 99.0, 100.0),
            ("TSLA", "2025-01-07T21:00:00Z", 99.0, 101.0, 97.0, 98.0),
            ("TSLA", "2025-01-08T21:00:00Z", 98.0, 99.0, 95.0, 96.0),
            ("TSLA", "2025-01-09T21:00:00Z", 96.0, 97.0, 93.0, 94.0),
            ("TSLA", "2025-01-10T21:00:00Z", 94.0, 96.0, 89.0, 91.0),
        ]
    )
    order = TradeOrder(
        order_id="T04",
        asset_id="TSLA",
        asset_class="equity",
        direction="short",
        entry_time="2025-01-06T21:00:00Z",
        entry_price=100.0,
        quantity=25,
        take_profit=90.0,
        stop_loss=105.0,
        is_easy_to_borrow=True,
    )
    res = _sim().run([order], bars)
    assert len(res.trades) == 1
    t = res.trades[0]
    assert t.exit_reason == "take_profit"
    assert t.borrow_days == 4
    assert np.isclose(t.entry_fill_price, 99.97, atol=1e-6)
    assert np.isclose(t.exit_fill_price, 90.027, atol=1e-6)
    assert np.isclose(t.gross_pnl, 250.00, atol=0.01)
    assert np.isclose(t.borrow_cost, 1.00, atol=0.01)
    assert np.isclose(t.total_cost, 2.925, atol=0.01)
    assert np.isclose(t.net_pnl, 247.075, atol=0.01)
    assert np.isclose(res.metrics.final_equity, 100_247.075, atol=0.01)
    _assert_accounting_invariant(res, 100_000.0)


def test_hand_05_short_equity_stop_loss_ambiguous_bar() -> None:
    # Trade 5: Short 20 AMZN @ $150.00 ($3,000 == exact 3% cap), TP=$135.00, SL=$158.00.
    # Entered Mon 2025-01-06, Mon 2025-01-13 (7 nights) hits BOTH H=160 and L=134 -> SL first @ $158.00.
    # Gross P&L:  20 * (150 - 158) = -$160.00
    # Spread:     20*150*0.0002 + 20*158*0.0002 = 0.60 + 0.632 = $1.232
    # Slippage:   20*150*0.0001 + 20*158*0.0001 = 0.30 + 0.316 = $0.616
    # Commission: 20*0.01 + 20*0.01 = $0.40
    # Borrow:     3000 * 0.0365 * (7/365) = $2.10
    # Total cost: $4.348
    # Net P&L:    -160.00 - 4.348 = -$164.348  |  Final equity: $99,835.652
    bars = _make_bars(
        [
            ("AMZN", "2025-01-06T21:00:00Z", 150.0, 151.0, 149.0, 150.0),
            ("AMZN", "2025-01-13T21:00:00Z", 150.0, 160.0, 134.0, 140.0),
        ]
    )
    order = TradeOrder(
        order_id="T05",
        asset_id="AMZN",
        asset_class="equity",
        direction="short",
        entry_time="2025-01-06T21:00:00Z",
        entry_price=150.0,
        quantity=20,
        take_profit=135.0,
        stop_loss=158.0,
        is_easy_to_borrow=True,
    )
    res = _sim().run([order], bars)
    assert len(res.trades) == 1
    t = res.trades[0]
    assert t.exit_reason == "stop_loss"
    assert t.exit_detail == "ambiguous_bar_sl_first"
    assert t.borrow_days == 7
    assert np.isclose(t.gross_pnl, -160.00, atol=0.01)
    assert np.isclose(t.borrow_cost, 2.10, atol=0.01)
    assert np.isclose(t.total_cost, 4.348, atol=0.01)
    assert np.isclose(t.net_pnl, -164.348, atol=0.01)
    assert np.isclose(res.metrics.final_equity, 99_835.652, atol=0.01)
    _assert_accounting_invariant(res, 100_000.0)


def test_hand_06_short_equity_overnight_gap_up_through_sl() -> None:
    # Trade 6: Short 20 META @ $120.00 ($2,400), TP=$105.00, SL=$128.00.
    # Entered Fri 2025-01-10, Mon 2025-01-13 (3 weekend nights) opens at $142.00 -> fills @ $142.00.
    # Gross P&L:  20 * (120 - 142) = -$440.00
    # Spread:     20*120*0.0002 + 20*142*0.0002 = 0.48 + 0.568 = $1.048
    # Slippage:   20*120*0.0001 + 20*142*0.0001 = 0.24 + 0.284 = $0.524
    # Commission: 20*0.01 + 20*0.01 = $0.40
    # Borrow:     2400 * 0.0365 * (3/365) = $0.72
    # Total cost: $2.692
    # Net P&L:    -440.00 - 2.692 = -$442.692  |  Final equity: $99,557.308
    bars = _make_bars(
        [
            ("META", "2025-01-10T21:00:00Z", 120.0, 121.0, 119.0, 120.0),
            ("META", "2025-01-13T21:00:00Z", 142.0, 145.0, 126.0, 135.0),
        ]
    )
    order = TradeOrder(
        order_id="T06",
        asset_id="META",
        asset_class="equity",
        direction="short",
        entry_time="2025-01-10T21:00:00Z",
        entry_price=120.0,
        quantity=20,
        take_profit=105.0,
        stop_loss=128.0,
        is_easy_to_borrow=True,
    )
    res = _sim().run([order], bars)
    assert len(res.trades) == 1
    t = res.trades[0]
    assert t.exit_reason == "stop_loss"
    assert t.exit_detail == "gap_up_through_sl"
    assert t.is_gap_fill
    assert t.borrow_days == 3
    assert np.isclose(t.exit_ref_price, 142.00, atol=1e-6)
    assert np.isclose(t.gross_pnl, -440.00, atol=0.01)
    assert np.isclose(t.borrow_cost, 0.72, atol=0.01)
    assert np.isclose(t.total_cost, 2.692, atol=0.01)
    assert np.isclose(t.net_pnl, -442.692, atol=0.01)
    assert np.isclose(res.metrics.final_equity, 99_557.308, atol=0.01)
    _assert_accounting_invariant(res, 100_000.0)


def test_hand_07_stock_day14_holiday_rollback() -> None:
    # Trade 7: Long 100 JPM @ $100.00 on Mon 2025-01-06. Wide TP=$130, SL=$80.
    # Day 14 is Mon 2025-01-20 (MLK Jr. Day, XNYS holiday) -> rolls back over weekend to Fri 2025-01-17!
    # Exits Fri 2025-01-17 close @ $104.50 (both TP and SL cancelled first!).
    # Gross P&L:  100 * (104.50 - 100.00) = +$450.00
    # Spread:     100*100*0.0002 + 100*104.50*0.0002 = 2.00 + 2.09 = $4.09
    # Slippage:   100*100*0.0001 + 100*104.50*0.0001 = 1.00 + 1.045 = $2.045
    # Commission: 100*0.01 + 100*0.01 = $2.00
    # Total cost: $8.135
    # Net P&L:    450.00 - 8.135 = +$441.865  |  Final equity: $100,441.865
    def _ohlc(_i, s):
        if s == pd.Timestamp("2025-01-17"):
            return (103.0, 105.0, 102.0, 104.5)
        if s >= pd.Timestamp("2025-01-21"):
            # Even if later bars soar past TP, trade MUST already be closed on Jan 17!
            return (120.0, 135.0, 118.0, 132.0)
        return (100.0, 102.0, 99.0, 101.0)

    bars = _make_bars(_xnys_daily_rows("JPM", "2025-01-06", "2025-01-24", _ohlc))
    order = TradeOrder(
        order_id="T07",
        asset_id="JPM",
        asset_class="equity",
        direction="long",
        entry_time="2025-01-06T21:00:00Z",
        entry_price=100.0,
        quantity=100,
        take_profit=130.0,
        stop_loss=80.0,
    )
    res = _sim().run([order], bars)
    assert len(res.trades) == 1
    t = res.trades[0]
    assert t.exit_reason == "day14_exit"
    assert t.exit_time == pd.Timestamp("2025-01-17T21:00:00Z")
    assert t.cancelled_leftover_exits == 2
    assert np.isclose(t.exit_ref_price, 104.50, atol=1e-6)
    assert np.isclose(t.gross_pnl, 450.00, atol=0.01)
    assert np.isclose(t.total_cost, 8.135, atol=0.01)
    assert np.isclose(t.net_pnl, 441.865, atol=0.01)
    assert np.isclose(res.metrics.final_equity, 100_441.865, atol=0.01)
    _assert_accounting_invariant(res, 100_000.0)


def test_hand_08_crypto_day14_exact_calendar_exit() -> None:
    # Trade 8: Long 0.1 BTC/USD @ $50,000 ($5,000) on Sat 2025-01-04T21:00Z.
    # Day 14 is Sat 2025-01-18T21:00Z (weekend; crypto MUST close on exact day 14, NO rollback!).
    # Exit close on Sat 2025-01-18: $52,000 ($5,200).
    # Gross P&L:  0.1 * (52000 - 50000) = +$200.00
    # Spread:     5000*0.0010 + 5200*0.0010 = 5.00 + 5.20 = $10.20
    # Slippage:   5000*0.0005 + 5200*0.0005 = 2.50 + 2.60 = $5.10
    # Commission: 5000*0.0015 + 5200*0.0015 = 7.50 + 7.80 = $15.30
    # Total cost: $30.60
    # Net P&L:    200.00 - 30.60 = +$169.40  |  Final equity: $100,169.40
    rows = []
    dates = pd.date_range("2025-01-04T21:00:00Z", "2025-01-20T21:00:00Z", freq="1D", tz="UTC")
    for ts in dates:
        if ts == pd.Timestamp("2025-01-17T21:00:00Z"):
            o, h, lo, c = 50_500.0, 51_000.0, 50_000.0, 50_800.0
        elif ts == pd.Timestamp("2025-01-18T21:00:00Z"):
            o, h, lo, c = 50_800.0, 52_500.0, 50_700.0, 52_000.0
        elif ts > pd.Timestamp("2025-01-18T21:00:00Z"):
            o, h, lo, c = 55_000.0, 68_000.0, 54_000.0, 67_000.0
        else:
            o, h, lo, c = 50_000.0, 51_000.0, 49_000.0, 50_200.0
        rows.append(("BTC/USD", ts.isoformat(), o, h, lo, c))

    order = TradeOrder(
        order_id="T08",
        asset_id="BTC/USD",
        asset_class="crypto",
        direction="long",
        entry_time="2025-01-04T21:00:00Z",
        entry_price=50_000.0,
        quantity=0.1,
        take_profit=65_000.0,
        stop_loss=40_000.0,
    )
    res = _sim().run([order], _make_bars(rows))
    assert len(res.trades) == 1
    t = res.trades[0]
    assert t.exit_reason == "day14_exit"
    assert t.exit_time == pd.Timestamp("2025-01-18T21:00:00Z")
    assert t.cancelled_leftover_exits == 2
    assert np.isclose(t.entry_fill_price, 50_075.00, atol=1e-6)
    assert np.isclose(t.exit_fill_price, 51_922.00, atol=1e-6)
    assert np.isclose(t.gross_pnl, 200.00, atol=0.01)
    assert np.isclose(t.spread_cost, 10.20, atol=0.01)
    assert np.isclose(t.slippage_cost, 5.10, atol=0.01)
    assert np.isclose(t.commission_cost, 15.30, atol=0.01)
    assert np.isclose(t.total_cost, 30.60, atol=0.01)
    assert np.isclose(t.net_pnl, 169.40, atol=0.01)
    assert np.isclose(res.metrics.final_equity, 100_169.40, atol=0.01)
    _assert_accounting_invariant(res, 100_000.0)


def test_hand_09_overlapping_concurrent_trades_with_repeat_skip() -> None:
    # Trade 9: Overlapping GOOGL (+$991.70, identical math to Trade 1) and MSFT (-$506.85, identical to Trade 2).
    # Repeat pick for GOOGL on Day 3 while GOOGL is already open -> SKIPPED ("already_held").
    # Combined net P&L: 991.70 - 506.85 = +$484.85  |  Final equity: $100,484.85
    bars = _make_bars(
        [
            ("GOOGL", "2025-01-06T21:00:00Z", 100.0, 101.0, 99.0, 100.0),
            ("GOOGL", "2025-01-07T21:00:00Z", 101.0, 103.0, 100.0, 102.0),
            ("GOOGL", "2025-01-08T21:00:00Z", 102.0, 104.0, 101.0, 103.0),
            ("GOOGL", "2025-01-09T21:00:00Z", 103.0, 106.0, 102.0, 105.0),
            ("GOOGL", "2025-01-10T21:00:00Z", 105.0, 111.0, 104.0, 109.0),
            ("MSFT", "2025-01-07T21:00:00Z", 200.0, 202.0, 198.0, 200.0),
            ("MSFT", "2025-01-08T21:00:00Z", 200.0, 203.0, 197.0, 199.0),
            ("MSFT", "2025-01-09T21:00:00Z", 199.0, 201.0, 189.0, 192.0),
        ]
    )
    orders = [
        TradeOrder(
            order_id="T09_GOOGL",
            asset_id="GOOGL",
            asset_class="equity",
            direction="long",
            entry_time="2025-01-06T21:00:00Z",
            entry_price=100.0,
            quantity=100,
            take_profit=110.0,
            stop_loss=95.0,
        ),
        TradeOrder(
            order_id="T09_MSFT",
            asset_id="MSFT",
            asset_class="equity",
            direction="long",
            entry_time="2025-01-07T21:00:00Z",
            entry_price=200.0,
            quantity=50,
            take_profit=220.0,
            stop_loss=190.0,
        ),
        TradeOrder(
            order_id="T09_GOOGL_DUP",
            asset_id="GOOGL",
            asset_class="equity",
            direction="long",
            entry_time="2025-01-08T21:00:00Z",
            entry_price=103.0,
            quantity=50,
            take_profit=115.0,
            stop_loss=96.0,
        ),
    ]
    res = _sim().run(orders, bars)
    assert len(res.trades) == 2
    assert len(res.rejected_orders) == 1
    assert res.rejected_orders[0].order_id == "T09_GOOGL_DUP"
    assert res.rejected_orders[0].reason == "already_held"
    assert res.equity_curve["n_open_positions"].max() == 2
    assert np.isclose(res.metrics.total_net_pnl, 484.85, atol=0.01)
    assert np.isclose(res.metrics.final_equity, 100_484.85, atol=0.01)
    _assert_accounting_invariant(res, 100_000.0)


def test_hand_10_short_cap_and_min_equity_rejection() -> None:
    # Trade 10A: $1,999.99 equity account tries to short $50 (ETB, <3% cap) -> REJECTED.
    bars_a = _make_bars(
        [
            ("XOM", "2025-01-06T21:00:00Z", 50.0, 51.0, 49.0, 50.0),
            ("XOM", "2025-01-07T21:00:00Z", 49.0, 50.0, 45.0, 46.0),
        ]
    )
    order_a = TradeOrder(
        order_id="T10_LOW_EQ",
        asset_id="XOM",
        asset_class="equity",
        direction="short",
        entry_time="2025-01-06T21:00:00Z",
        entry_price=50.0,
        quantity=1,
        take_profit=45.0,
        stop_loss=55.0,
        is_easy_to_borrow=True,
    )
    res_a = _sim(initial_equity=1_999.99).run([order_a], bars_a)
    assert len(res_a.trades) == 0
    assert len(res_a.rejected_orders) == 1
    assert res_a.rejected_orders[0].reason == "insufficient_equity_for_short"
    assert np.isclose(res_a.metrics.final_equity, 1_999.99, atol=0.01)

    # Trade 10B: $100,000 equity tries to short $3,000.01 (>3% cap) -> REJECTED;
    # exact $3,000.00 short (30 shares @ $100, TP=$94, 2 nights) -> ACCEPTED.
    # Gross P&L:  30 * (100 - 94) = +$180.00
    # Spread:     30*100*0.0002 + 30*94*0.0002 = 0.60 + 0.564 = $1.164
    # Slippage:   30*100*0.0001 + 30*94*0.0001 = 0.30 + 0.282 = $0.582
    # Commission: 30*0.01 + 30*0.01 = $0.60
    # Borrow:     3000 * 0.0365 * (2/365) = $0.60
    # Total cost: $2.946
    # Net P&L:    180.00 - 2.946 = +$177.054  |  Final equity: $100,177.054
    bars_b = _make_bars(
        [
            ("SPY", "2025-01-06T21:00:00Z", 100.0, 101.0, 99.0, 100.0),
            ("SPY", "2025-01-07T21:00:00Z", 99.0, 100.0, 96.0, 97.0),
            ("SPY", "2025-01-08T21:00:00Z", 97.0, 98.0, 93.0, 94.0),
        ]
    )
    orders_b = [
        TradeOrder(
            order_id="T10_OVER_CAP",
            asset_id="SPY",
            asset_class="equity",
            direction="short",
            entry_time="2025-01-06T21:00:00Z",
            entry_price=100.0,
            quantity=30.0001,
            take_profit=94.0,
            stop_loss=105.0,
            is_easy_to_borrow=True,
        ),
        TradeOrder(
            order_id="T10_EXACT_CAP",
            asset_id="SPY",
            asset_class="equity",
            direction="short",
            entry_time="2025-01-06T21:00:00Z",
            entry_price=100.0,
            quantity=30.0,
            take_profit=94.0,
            stop_loss=105.0,
            is_easy_to_borrow=True,
        ),
    ]
    res_b = _sim(initial_equity=100_000.0).run(orders_b, bars_b)
    assert len(res_b.rejected_orders) == 1
    assert res_b.rejected_orders[0].order_id == "T10_OVER_CAP"
    assert res_b.rejected_orders[0].reason == "short_cap_exceeded"
    assert len(res_b.trades) == 1
    t = res_b.trades[0]
    assert t.order_id == "T10_EXACT_CAP"
    assert t.borrow_days == 2
    assert np.isclose(t.gross_pnl, 180.00, atol=0.01)
    assert np.isclose(t.borrow_cost, 0.60, atol=0.01)
    assert np.isclose(t.total_cost, 2.946, atol=0.01)
    assert np.isclose(t.net_pnl, 177.054, atol=0.01)
    assert np.isclose(res_b.metrics.final_equity, 100_177.054, atol=0.01)
    _assert_accounting_invariant(res_b, 100_000.0)


# ---------------------------------------------------------------------------
# Edge cases, trading rules, calendar nuances, metrics, and fake-data replay
# ---------------------------------------------------------------------------


def test_gap_up_past_tp_long_and_gap_down_past_tp_short() -> None:
    zero_costs = CostModelConfig(
        equity_half_spread_bps=0.0,
        equity_slippage_bps=0.0,
        equity_short_borrow_apr=0.0,
    )
    bars = _make_bars(
        [
            ("AAA", "2025-01-06T21:00:00Z", 100.0, 101.0, 99.0, 100.0),
            ("AAA", "2025-01-07T21:00:00Z", 118.0, 120.0, 90.0, 115.0),
            ("BBB", "2025-01-06T21:00:00Z", 100.0, 101.0, 99.0, 100.0),
            ("BBB", "2025-01-07T21:00:00Z", 82.0, 112.0, 80.0, 85.0),
        ]
    )
    orders = [
        TradeOrder("L_GAP_TP", "AAA", "equity", "long", "2025-01-06T21:00:00Z", 110.0, 95.0, quantity=10, entry_price=100.0),
        TradeOrder("S_GAP_TP", "BBB", "equity", "short", "2025-01-06T21:00:00Z", 90.0, 105.0, quantity=10, entry_price=100.0),
    ]
    res = _sim(cost_config=zero_costs).run(orders, bars)
    by_id = {t.order_id: t for t in res.trades}
    assert by_id["L_GAP_TP"].exit_reason == "take_profit"
    assert by_id["L_GAP_TP"].is_gap_fill
    assert np.isclose(by_id["L_GAP_TP"].exit_ref_price, 118.0)
    assert np.isclose(by_id["L_GAP_TP"].net_pnl, 180.0)
    assert by_id["S_GAP_TP"].exit_reason == "take_profit"
    assert by_id["S_GAP_TP"].is_gap_fill
    assert np.isclose(by_id["S_GAP_TP"].exit_ref_price, 82.0)
    assert np.isclose(by_id["S_GAP_TP"].net_pnl, 180.0)


def test_day14_calendar_juneteenth_weekend_and_early_close() -> None:
    # Juneteenth (Thu 2025-06-19) rolls back to Wed 2025-06-18 close (20:00 UTC EDT)
    ts_j, d_j = compute_day14_exit_time("2025-06-05T20:00:00Z", "equity", max_calendar_days=14)
    assert ts_j == pd.Timestamp("2025-06-18T20:00:00Z")
    assert d_j == pd.Timestamp("2025-06-18").date()

    # Early close: 2024-06-19 + 14 days = 2024-07-03 (1:00 PM EDT = 17:00 UTC)
    ts_ec, d_ec = compute_day14_exit_time("2024-06-19T20:00:00Z", "equity", max_calendar_days=14)
    assert ts_ec == pd.Timestamp("2024-07-03T17:00:00Z")
    assert d_ec == pd.Timestamp("2024-07-03").date()

    # Weekend rollback: Mon 2025-01-06 + 12 days = Sat 2025-01-18 -> Fri 2025-01-17
    ts_wk, d_wk = compute_day14_exit_time("2025-01-06T21:00:00Z", "equity", max_calendar_days=12)
    assert ts_wk == pd.Timestamp("2025-01-17T21:00:00Z")
    assert d_wk == pd.Timestamp("2025-01-17").date()

    # Crypto never rolls back on holiday or weekend
    ts_c, d_c = compute_day14_exit_time("2025-01-06T21:00:00Z", "crypto", max_calendar_days=14)
    assert ts_c == pd.Timestamp("2025-01-20T21:00:00Z")
    assert d_c is None


def test_stock_day14_intraday_30m_closes_at_session_close_only() -> None:
    cal = get_xnys()
    rows = []
    for s in cal.sessions_in_range("2025-01-06", "2025-01-17"):
        open_utc = cal.session_open(s).tz_convert("UTC")
        for k in range(1, 14):
            ts = open_utc + pd.Timedelta(minutes=30 * k)
            c = 109.0 if (s == pd.Timestamp("2025-01-17") and k == 13) else 101.0
            rows.append(("AAPL", ts.isoformat(), 100.0, max(102.0, c), 99.0, c))
    order = TradeOrder(
        order_id="INTRA",
        asset_id="AAPL",
        asset_class="equity",
        direction="long",
        entry_time="2025-01-06T15:00:00Z",
        quantity=10,
        take_profit=130.0,
        stop_loss=80.0,
    )
    zero = CostModelConfig(equity_half_spread_bps=0.0, equity_slippage_bps=0.0)
    res = _sim(cost_config=zero).run([order], _make_bars(rows))
    assert len(res.trades) == 1
    assert res.trades[0].exit_reason == "day14_exit"
    assert res.trades[0].exit_time == pd.Timestamp("2025-01-17T21:00:00Z")
    assert np.isclose(res.trades[0].exit_ref_price, 109.0)


def test_trading_rule_rejections_and_cancel_ordering() -> None:
    bars = _make_bars(
        [
            ("AAPL", "2025-01-06T21:00:00Z", 100.0, 101.0, 99.0, 100.0),
            ("AAPL", "2025-01-07T21:00:00Z", 100.0, 111.0, 99.0, 108.0),
            ("BTC/USD", "2025-01-06T21:00:00Z", 50_000.0, 51_000.0, 49_000.0, 50_000.0),
            ("AVAX/USD", "2025-01-06T21:00:00Z", 30.0, 31.0, 29.0, 30.0),
            ("MSFT", "2025-01-06T21:00:00Z", 100.0, 101.0, 99.0, 100.0),
            ("GOOGL", "2025-01-06T21:00:00Z", 100.0, 101.0, 99.0, 100.0),
            ("NVDA", "2025-01-06T21:00:00Z", 100.0, 101.0, 99.0, 100.0),
            ("SPY", "2025-01-06T21:00:00Z", 100.0, 101.0, 99.0, 100.0),
        ]
    )
    orders = [
        TradeOrder("HTB", "MSFT", "equity", "short", "2025-01-06T21:00:00Z", 90.0, 110.0, quantity=10, entry_price=100.0, is_easy_to_borrow=False),
        TradeOrder("CRYPTO_SHORT", "BTC/USD", "crypto", "short", "2025-01-06T21:00:00Z", 45_000.0, 55_000.0, quantity=0.05, entry_price=50_000.0),
        TradeOrder("ALT_LOCKED", "AVAX/USD", "crypto", "long", "2025-01-06T21:00:00Z", 35.0, 25.0, quantity=10, entry_price=30.0, is_alt_coin=True, alt_coins_unlocked=False),
        TradeOrder("DISAGREE", "GOOGL", "equity", "long", "2025-01-06T21:00:00Z", 110.0, 95.0, quantity=10, entry_price=100.0, ranker_direction="long", chart_direction="short"),
        TradeOrder("MKT_OFF", "NVDA", "equity", "long", "2025-01-06T21:00:00Z", 110.0, 95.0, quantity=10, entry_price=100.0, market_enabled=False),
        TradeOrder("BAD_GEOM", "SPY", "equity", "long", "2025-01-06T21:00:00Z", 95.0, 105.0, quantity=10, entry_price=100.0),
        TradeOrder("OK_AAPL", "AAPL", "equity", "long", "2025-01-06T21:00:00Z", 110.0, 95.0, quantity=10, entry_price=100.0, ranker_direction="long", chart_direction="long"),
    ]
    res = _sim().run(orders, bars)
    reasons = {r.order_id: r.reason for r in res.rejected_orders}
    assert reasons == {
        "HTB": "not_easy_to_borrow",
        "CRYPTO_SHORT": "crypto_short_forbidden",
        "ALT_LOCKED": "alt_coin_locked",
        "DISAGREE": "ranker_chart_disagreement",
        "MKT_OFF": "market_disabled",
        "BAD_GEOM": "invalid_exit_levels",
    }
    assert len(res.trades) == 1
    assert res.trades[0].order_id == "OK_AAPL"
    event_names = [e["event"] for e in res.events if e.get("order_id") == "OK_AAPL"]
    assert event_names == ["POSITION_OPENED", "CANCEL_LEFTOVER_EXITS", "POSITION_CLOSED"]

    # Exact $2,000.00 equity IS allowed to short <= $60 (3% cap)
    res_eq2k = _sim(initial_equity=2_000.0).run(
        [TradeOrder("EQ2K", "MSFT", "equity", "short", "2025-01-06T21:00:00Z", 90.0, 110.0, quantity=0.5, entry_price=100.0)],
        bars,
    )
    assert len(res_eq2k.trades) == 1


def test_short_cap_clip_and_starting_exit_levels_and_reg_t() -> None:
    tp_l, sl_l = compute_starting_exit_levels(100.0, 0.02, "long")
    assert np.isclose(tp_l, 105.6)
    assert np.isclose(sl_l, 97.2)
    tp_s, sl_s = compute_starting_exit_levels(100.0, 0.02, "short")
    assert np.isclose(tp_s, 94.4)
    assert np.isclose(sl_s, 102.8)

    bars = _make_bars(
        [
            ("SPY", "2025-01-06T21:00:00Z", 100.0, 101.0, 99.0, 100.0),
            ("SPY", "2025-01-07T21:00:00Z", 99.0, 100.0, 94.0, 95.0),
            ("AAPL", "2025-01-06T21:00:00Z", 100.0, 101.0, 99.0, 100.0),
        ]
    )
    res_clip = _sim(initial_equity=100_000.0, short_cap_mode="clip").run(
        [TradeOrder("CLIP", "SPY", "equity", "short", "2025-01-06T21:00:00Z", 94.4, 102.8, notional_usd=10_000.0, entry_price=100.0)],
        bars,
    )
    assert len(res_clip.trades) == 1
    assert np.isclose(res_clip.trades[0].quantity, 30.0)

    # Reg-T 1.5x margin: $3,000 short adds $3,000 proceeds (cash=$103,000) and locks $4,500,
    # leaving $98,500 free cash ($1,500 own equity tied up). Blocks $98,600 long; allows $98,500.
    zero = CostModelConfig(equity_half_spread_bps=0.0, equity_slippage_bps=0.0, equity_short_borrow_apr=0.0)
    res_margin = _sim(initial_equity=100_000.0, cost_config=zero, short_margin_requirement=1.5).run(
        [
            TradeOrder("S1", "SPY", "equity", "short", "2025-01-06T21:00:00Z", 90.0, 110.0, quantity=30.0, entry_price=100.0),
            TradeOrder("L1", "AAPL", "equity", "long", "2025-01-06T21:00:00Z", 120.0, 90.0, quantity=986.0, entry_price=100.0),
        ],
        bars,
    )
    assert len(res_margin.trades) == 1
    assert len(res_margin.rejected_orders) == 1
    assert res_margin.rejected_orders[0].reason == "insufficient_cash"

    res_margin_ok = _sim(initial_equity=100_000.0, cost_config=zero, short_margin_requirement=1.5).run(
        [
            TradeOrder("S1", "SPY", "equity", "short", "2025-01-06T21:00:00Z", 90.0, 110.0, quantity=30.0, entry_price=100.0),
            TradeOrder("L1_OK", "AAPL", "equity", "long", "2025-01-06T21:00:00Z", 120.0, 90.0, quantity=985.0, entry_price=100.0),
        ],
        bars,
    )
    assert len(res_margin_ok.trades) == 2
    assert len(res_margin_ok.rejected_orders) == 0


def test_metrics_determinism_bar_validation_and_missed_day14() -> None:
    bars = _make_bars(
        [
            ("AAPL", "2025-01-06T21:00:00Z", 100.0, 101.0, 99.0, 100.0),
            ("AAPL", "2025-01-07T21:00:00Z", 100.0, 105.0, 98.0, 104.0),
            ("AAPL", "2025-01-08T21:00:00Z", 104.0, 104.0, 99.0, 101.0),
            ("AAPL", "2025-01-09T21:00:00Z", 101.0, 107.0, 100.0, 106.0),
            ("AAPL", "2025-01-10T21:00:00Z", 106.0, 112.0, 105.0, 111.0),
        ]
    )
    order = TradeOrder("M1", "AAPL", "equity", "long", "2025-01-06T21:00:00Z", 110.0, 95.0, quantity=100)
    sim = _sim()
    r1 = sim.run([order], bars)
    r2 = sim.run([order], bars)
    assert r1.metrics.to_dict() == r2.metrics.to_dict()
    assert r1.trades_df().equals(r2.trades_df())
    assert r1.metrics.sharpe_ratio > 0.0
    assert r1.metrics.sortino_ratio > 0.0
    assert r1.metrics.max_drawdown > 0.0
    assert r1.metrics.turnover > 0.0
    assert r1.metrics.win_rate == 1.0
    assert r1.metrics.n_take_profit == 1
    assert np.isfinite(r1.metrics.sharpe_ratio)

    # Bad bars rejected
    with pytest.raises(ValueError, match="Duplicate bar"):
        sim.run([], _make_bars([("AAPL", "2025-01-06T21:00:00Z", 100, 101, 99, 100), ("AAPL", "2025-01-06T21:00:00Z", 100, 101, 99, 100)]))
    with pytest.raises(ValueError, match="high < low"):
        sim.run([], _make_bars([("AAPL", "2025-01-06T21:00:00Z", 100, 98, 99, 98.5)]))
    with pytest.raises(ValueError, match="non-positive"):
        sim.run([], _make_bars([("AAPL", "2025-01-06T21:00:00Z", 0, 1, 0, 0.5)]))

    # Missed Day-14 session exits at next available open
    gap_bars = _make_bars(
        [
            ("JPM", "2025-01-06T21:00:00Z", 100.0, 101.0, 99.0, 100.0),
            ("JPM", "2025-01-21T21:00:00Z", 107.0, 109.0, 106.0, 108.0),
        ]
    )
    res_missed = _sim(cost_config=CostModelConfig(equity_half_spread_bps=0.0, equity_slippage_bps=0.0)).run(
        [TradeOrder("MISS", "JPM", "equity", "long", "2025-01-06T21:00:00Z", 130.0, 80.0, quantity=10, entry_price=100.0)],
        gap_bars,
    )
    assert res_missed.trades[0].exit_reason == "day14_exit"
    assert res_missed.trades[0].exit_detail == "day14_missed_session_next_open"
    assert res_missed.trades[0].is_gap_fill
    assert np.isclose(res_missed.trades[0].exit_ref_price, 107.0)

    # close_open_at_end=False leaves position open with mark-to-market equity
    open_bars = _make_bars(
        [
            ("AAPL", "2025-01-06T21:00:00Z", 100.0, 101.0, 99.0, 100.0),
            ("AAPL", "2025-01-07T21:00:00Z", 100.0, 104.0, 99.0, 103.0),
        ]
    )
    zero = CostModelConfig(equity_half_spread_bps=0.0, equity_slippage_bps=0.0)
    res_open = _sim(cost_config=zero, close_open_at_end=False).run(
        [TradeOrder("OPEN", "AAPL", "equity", "long", "2025-01-06T21:00:00Z", 120.0, 90.0, quantity=10, entry_price=100.0)],
        open_bars,
    )
    assert len(res_open.trades) == 0
    assert len(res_open.open_positions) == 1
    assert np.isclose(res_open.metrics.final_equity, 100_030.0)


def test_entry_at_open_checks_entry_bar_and_bars_from_fake_series() -> None:
    # Entering at bar open without explicit entry_price checks intrabar SL on that very bar
    bars = _make_bars([("AAPL", "2025-01-06T21:00:00Z", 100.0, 101.0, 94.0, 96.0)])
    zero = CostModelConfig(equity_half_spread_bps=0.0, equity_slippage_bps=0.0)
    res = _sim(cost_config=zero).run(
        [TradeOrder("OPEN_BAR", "AAPL", "equity", "long", "2025-01-06T21:00:00Z", 110.0, 95.0, quantity=10)],
        bars,
    )
    assert len(res.trades) == 1
    assert res.trades[0].exit_reason == "stop_loss"
    assert not res.trades[0].is_gap_fill
    assert np.isclose(res.trades[0].exit_ref_price, 95.0)

    # Integration with frozen fake_data/series.parquet via bars_from_series_df
    series_df = load_fake_tables()["series"]
    ohlc = bars_from_series_df(series_df, field_suffix="1d", assets=["SPY", "AAPL", "BTC/USD"])
    assert not ohlc.empty
    first_ts = ohlc.loc[ohlc["asset_id"] == "SPY", "timestamp"].iloc[5]
    spy_open = float(ohlc.loc[(ohlc["asset_id"] == "SPY") & (ohlc["timestamp"] == first_ts), "open"].iloc[0])
    btc_open = float(ohlc.loc[(ohlc["asset_id"] == "BTC/USD") & (ohlc["timestamp"] == first_ts), "open"].iloc[0])
    tp_s, sl_s = compute_starting_exit_levels(spy_open, 0.015, "long")
    tp_b, sl_b = compute_starting_exit_levels(btc_open, 0.035, "long")
    orders = [
        TradeOrder("FAKE_SPY", "SPY", "equity", "long", first_ts, tp_s, sl_s, notional_usd=5_000.0),
        TradeOrder("FAKE_BTC", "BTC/USD", "crypto", "long", first_ts, tp_b, sl_b, notional_usd=5_000.0),
    ]
    res_fake = _sim().run(orders, ohlc)
    assert len(res_fake.trades) == 2
    assert set(t.exit_reason for t in res_fake.trades).issubset({"take_profit", "stop_loss", "day14_exit", "end_of_data"})
    _assert_accounting_invariant(res_fake, 100_000.0)


def test_cost_model_validation_and_borrow_same_day_zero() -> None:
    cm = CostModel(HAND_COSTS)
    assert cm.borrow_cost(
        entry_ref_notional=3_000.0,
        entry_time=pd.Timestamp("2025-01-06T15:00:00Z"),
        exit_time=pd.Timestamp("2025-01-06T20:30:00Z"),
        asset_class="equity",
    ) == 0.0
    assert cm.borrow_cost(
        entry_ref_notional=3_000.0,
        entry_time=pd.Timestamp("2025-01-06T15:00:00Z"),
        exit_time=pd.Timestamp("2025-01-10T15:00:00Z"),
        asset_class="crypto",
    ) == 0.0
    with pytest.raises(ValueError):
        CostModelConfig(equity_half_spread_bps=-1.0)
    with pytest.raises(ValueError):
        CostModelConfig(borrow_day_count=0.0)
