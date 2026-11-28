"""Rules engine: one full cycle end to end, replay determinism, priority, cap and cash floor (§6.5,
§10, §11.3)."""

from dataclasses import replace
from datetime import UTC, date, datetime

import numpy as np
import pandas as pd

from qt.common.config import load
from qt.rules.engine import _priority, run_cycle
from qt.rules.reasons import Reason
from qt.rules.types import Book, EngineInput, EngineState, Mode, Position, Regime

CFG = load().config.rules
FIXED = {900: "SHY", 901: "GLD", 902: "VTI", 903: "IEF", 904: "TLT", 905: "DBC",
         910: "BTC/USD", 911: "ETH/USD", 912: "SOL/USD"}  # fmt: skip


def universe(n_eq: int = 40, seed: int = 0) -> pd.DataFrame:
    """n_eq equities (s = id, c rising with s) + the Supports ETFs + crypto core."""
    rng = np.random.default_rng(seed)
    rows = {}
    for i in range(1, n_eq + 1):
        rows[i] = dict(ticker=f"EQ{i}", asset_class="equity", sector=f"S{i % 6}", tradable=True,
                       s=float(i), c=0.45 + 0.30 * i / n_eq, price=100.0, atr=2.0,
                       sigma_63d=0.2 + 0.1 * rng.random(), history_days=1000.0, adv_usd=5e8,
                       quality_rank=i / n_eq, low_vol_rank=0.5, value_rank=0.5,
                       momentum_rank=i / n_eq, earn_sessions_next=30.0)  # fmt: skip
    for aid, tk in FIXED.items():
        cls = "crypto" if "/" in tk else "etf"
        rows[aid] = dict(ticker=tk, asset_class=cls, tradable=True, s=0.0, c=0.5, price=50.0,
                         atr=1.0, sigma_63d=0.15, history_days=3000.0, adv_usd=5e9,
                         p_sma200=0.95, mr_z=0.0)  # fmt: skip
    return pd.DataFrame.from_dict(rows, orient="index")


def make_input(cands=None, book=None, state=None, regime=None, **kw) -> EngineInput:
    cands = universe() if cands is None else cands
    rng = np.random.default_rng(1)
    rets = pd.DataFrame(rng.normal(0, 0.01, (80, len(cands))), columns=cands.index)
    return EngineInput(
        asof=datetime(2021, 1, 4, 23, tzinfo=UTC), session=date(2021, 1, 4),
        is_monday_cycle=True, book=book or Book(cash=10_000.0, peak_nav=10_000.0,
                                                prev_nav=10_000.0),
        candidates=cands, regime=regime or Regime("goldilocks", 0.1, 0.0), returns=rets,
        state=state or EngineState(), **kw,
    )  # fmt: skip


def test_first_cycle_from_cash():
    res = run_cycle(make_input(), CFG)
    assert res.mode is Mode.NORMAL
    assert 0 < len(res.orders) <= CFG.order_cap
    assert all(o.side == "buy" for o in res.orders)  # empty book: nothing to sell
    assert {o.reason for o in res.orders} <= set(Reason)
    # post-trade cash respects the normal floor (15%)
    assert 1.0 - res.targets.sum() >= CFG.modes.normal.cash_target - 1e-9
    # cut orders are logged, not lost
    cut = [b for b in res.blocked if b.reason is Reason.BLOCK_ORDER_CAP]
    assert len(res.orders) == CFG.order_cap or not cut


def test_replay_is_bit_identical():
    a, b = run_cycle(make_input(), CFG), run_cycle(make_input(), CFG)
    assert [(o.asset_id, o.side, o.notional, o.reason) for o in a.orders] == \
        [(o.asset_id, o.side, o.notional, o.reason) for o in b.orders]  # fmt: skip
    pd.testing.assert_series_equal(a.targets, b.targets)


def test_stale_feed_is_no_trade():
    res = run_cycle(make_input(stale_feeds=("bars_equity",)), CFG)
    assert res.orders == [] and res.blocked[0].reason is Reason.BLOCK_STALE_FEED


def test_priority_classes():
    assert _priority(Reason.RISK_BREAKER_DD10) == 1 and _priority(Reason.RISK_OFF) == 1
    assert _priority(Reason.STOP_TRAIL) == 2
    assert _priority(Reason.OPP_FORCED_DAY10) == 3
    assert _priority(Reason.REBAL_CORE_BAND) == 4 and _priority(Reason.EXIT_SIGNAL) == 4
    assert _priority(Reason.ENTRY_TIER) == 5


def test_stop_beats_entries_under_the_cap_and_sells_go_first():
    cands = universe()
    # a held standard far below its stop: entry 100, ATR 2 -> stop 95; price 90
    cands.loc[5, "price"] = 90.0
    pos = Position(5, "EQ5", "equity", "standards", qty=10.0, entry_date=date(2020, 12, 1),
                   entry_price=100.0, entry_atr=2.0, peak_price=100.0,
                   sessions_held=20)  # fmt: skip
    book = Book(cash=9_100.0, positions={5: pos}, peak_nav=10_000.0, prev_nav=10_000.0)
    res = run_cycle(make_input(cands, book), CFG)
    assert res.orders[0].asset_id == 5 and res.orders[0].reason is Reason.STOP_HARD
    assert res.orders[0].side == "sell"


def test_same_session_sell_blocked_but_stop_allowed():
    cands = universe()
    pos = Position(5, "EQ5", "equity", "standards", qty=10.0, entry_date=date(2021, 1, 4),
                   entry_price=100.0, entry_atr=2.0, peak_price=100.0)  # fmt: skip
    book = Book(cash=9_000.0, positions={5: pos}, peak_nav=10_000.0, prev_nav=10_000.0)
    cands.loc[5, "c"] = 0.0  # sizing gives it nothing -> a model sell
    res = run_cycle(make_input(cands, book, bought_this_session=frozenset({5})), CFG)
    assert any(b.asset_id == 5 and b.reason is Reason.BLOCK_SAME_SESSION for b in res.blocked)
    cands.loc[5, "price"] = 90.0  # now the hard stop fires: risk exits are exempt
    res = run_cycle(make_input(cands, book, bought_this_session=frozenset({5})), CFG)
    assert any(o.asset_id == 5 and o.reason is Reason.STOP_HARD for o in res.orders)


def test_risk_off_cuts_active_not_core():
    first = run_cycle(make_input(), CFG)
    # hold every first-cycle target, then a stress reading arrives
    cands = universe()
    positions = {}
    for o in first.orders:
        qty = o.notional / float(cands.loc[o.asset_id, "price"])
        tier = (
            "supports"
            if o.asset_id in (900, 901, 902)
            else ("crypto_core" if o.asset_id >= 910 else "leaders")
        )
        positions[o.asset_id] = Position(o.asset_id, o.ticker, "x", tier, qty, date(2020, 12, 1),
                                         100.0, 2.0, 100.0, sessions_held=30)  # fmt: skip
    cash = 10_000.0 - sum(o.notional for o in first.orders)
    book = Book(cash=cash, positions=positions, peak_nav=10_000.0, prev_nav=10_000.0)
    res = run_cycle(make_input(cands, book, regime=Regime("goldilocks", 0.7, 0.0)), CFG)
    assert res.mode is Mode.RISK_OFF
    sold = {o.asset_id: o.reason for o in res.orders if o.side == "sell"}
    assert not any(a in sold for a in (900, 901, 902, 910, 911, 912))  # core untouched
    assert all(r is Reason.RISK_OFF for a, r in sold.items() if positions[a].tier == "leaders")


def test_daily_loss_next_cycle_exits_only():
    res = run_cycle(make_input(book=Book(cash=10_000.0, peak_nav=10_000.0, prev_nav=10_400.0)), CFG)
    assert res.state.exits_only_next
    nxt = run_cycle(make_input(state=replace(res.state)), CFG)
    assert not any(o.side == "buy" for o in nxt.orders)
