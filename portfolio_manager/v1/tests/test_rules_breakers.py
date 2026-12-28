"""Circuit breakers (spec "Circuit breakers"; component doc 05 section 10). Hand-worked values."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, date, datetime

import pandas as pd

from qt.common.config import load
from qt.rules.breakers import check_breakers, disagreement_scale, order_sanity
from qt.rules.reasons import Reason
from qt.rules.types import Book, EngineInput, EngineState, ProposedOrder, Regime

CFG = load().config.rules


def make_inp(nav=10000.0, prev_nav=10000.0, peak=10000.0, state=None, stale=()) -> EngineInput:
    """All-cash book: NAV == cash, so the numbers are exactly what the test says."""
    cands = pd.DataFrame({"price": [100.0]}, index=pd.Index([1], name="asset_id"))
    return EngineInput(
        asof=datetime(2024, 3, 4, 15, tzinfo=UTC),
        session=date(2024, 3, 4),
        is_monday_cycle=True,
        book=Book(cash=nav, positions={}, peak_nav=peak, prev_nav=prev_nav),
        candidates=cands,
        regime=Regime(None, 0.0, 0.0),
        returns=pd.DataFrame(),
        state=state or EngineState(),
        stale_feeds=stale,
    )


def test_config_values_pinned():
    b = CFG.breakers
    assert (b.daily_loss, b.dd_scale, b.dd_scale_factor, b.dd_stops_only) == (0.03, 0.10, 0.5, 0.20)
    assert (b.disagree_max_std, b.disagree_scale) == (0.20, 0.5)
    assert (b.max_order, b.max_limit_dev) == (0.10, 0.05)


def test_quiet_book_fires_nothing():
    d = check_breakers(make_inp(), CFG)
    assert not (d.skip_cycle or d.exits_only or d.stops_only)
    assert d.active_scale == 1.0 and d.reasons == ()
    assert not d.state.exits_only_next and not d.state.manual_reset_required


def test_daily_loss_sets_exits_only_for_next_cycle():
    # 10000 -> 9700 is exactly -3%: fires, but THIS cycle is not exits-only
    d = check_breakers(make_inp(nav=9700.0, prev_nav=10000.0), CFG)
    assert d.exits_only is False and d.state.exits_only_next is True
    # -2.9% does not fire
    assert not check_breakers(make_inp(nav=9710.0), CFG).state.exits_only_next
    # next cycle: the flag turns exits_only on and is cleared (NAV flat now)
    d2 = check_breakers(make_inp(nav=9700.0, prev_nav=9700.0, state=d.state), CFG)
    assert d2.exits_only is True and d2.state.exits_only_next is False


def test_daily_loss_without_history_never_fires():
    d = check_breakers(make_inp(nav=5000.0, prev_nav=0.0, peak=5000.0), CFG)
    assert not d.state.exits_only_next


def test_dd10_scales_active():
    # peak 10000, nav 9000 -> dd = 1000/10000 = 10% -> scale 0.5, not stops-only
    d = check_breakers(make_inp(nav=9000.0, prev_nav=9000.0), CFG)
    assert d.active_scale == 0.5 and not d.stops_only
    assert d.reasons == (Reason.RISK_BREAKER_DD10,)
    assert not d.state.manual_reset_required
    # 9.9% -> nothing
    assert check_breakers(make_inp(nav=9010.0, prev_nav=9010.0), CFG).active_scale == 1.0


def test_dd20_stops_only_and_sticky():
    # nav 8000 vs peak 10000 -> dd 20%: stops-only, manual reset flagged, scale also on
    d = check_breakers(make_inp(nav=8000.0, prev_nav=8000.0), CFG)
    assert d.stops_only and d.state.manual_reset_required
    assert d.active_scale == 0.5
    assert d.reasons == (Reason.RISK_BREAKER_DD10, Reason.RISK_BREAKER_DD20)
    # NAV back at the peak: still stops-only until a human clears the flag
    d2 = check_breakers(make_inp(state=d.state), CFG)
    assert d2.stops_only and d2.state.manual_reset_required
    assert d2.active_scale == 1.0 and d2.reasons == (Reason.RISK_BREAKER_DD20,)
    # manual reset (flag cleared by hand) releases it
    d3 = check_breakers(make_inp(state=replace(d.state, manual_reset_required=False)), CFG)
    assert not d3.stops_only


def test_drawdown_measured_from_max_of_peak_and_nav():
    # stored peak below NAV: dd is 0 from max(peak, nav), never negative
    d = check_breakers(make_inp(nav=11000.0, prev_nav=11000.0, peak=10000.0), CFG)
    assert d.active_scale == 1.0 and d.reasons == ()


def test_stale_feed_skips_cycle_and_ignores_everything_else():
    st = EngineState(exits_only_next=True)
    d = check_breakers(make_inp(nav=7000.0, prev_nav=10000.0, stale=("prices",), state=st), CFG)
    assert d.skip_cycle and d.reasons == (Reason.BLOCK_STALE_FEED,)
    assert d.state == st  # nothing fired, nothing cleared
    assert d.active_scale == 1.0


def test_disagreement_scale():
    idx = pd.Index([1, 2, 3, 4], name="asset_id")
    c = pd.DataFrame({"p_up_std": [0.21, 0.20, float("nan"), 0.05]}, index=idx)
    # 0.21 > 0.20 -> 0.5; exactly 0.20 is not above; NaN -> 1; 0.05 -> 1
    assert disagreement_scale(c, CFG).tolist() == [0.5, 1.0, 1.0, 1.0]
    # baseline: column missing -> all ones, same index
    s = disagreement_scale(pd.DataFrame({"s": [1, 2, 3, 4]}, index=idx), CFG)
    assert s.tolist() == [1.0] * 4 and s.index.equals(idx)


def _order(notional) -> ProposedOrder:
    return ProposedOrder(1, "AAA", "buy", 0.0, 0.05, notional, Reason.ENTRY_TIER, 5)


def test_order_sanity_size_and_limit():
    # nav 10000: max order 10% = 1000
    assert order_sanity(_order(1000.0), 10000.0, 100.0, None, CFG) is None
    assert order_sanity(_order(1000.01), 10000.0, 100.0, None, CFG) is Reason.BLOCK_SANITY
    # limit 5% off the last price is ok (105), 5.1% is not (105.1), either direction
    assert order_sanity(_order(500.0), 10000.0, 100.0, 105.0, CFG) is None
    assert order_sanity(_order(500.0), 10000.0, 100.0, 105.1, CFG) is Reason.BLOCK_SANITY
    assert order_sanity(_order(500.0), 10000.0, 100.0, 94.0, CFG) is Reason.BLOCK_SANITY
