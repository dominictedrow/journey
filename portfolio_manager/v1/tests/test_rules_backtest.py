"""Backtester: a hand-computed 3-asset toy (run_cycle stubbed), fallbacks, holdout, replay, and one
smoke run through the real engine."""

import logging
from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
import pytest

from qt.common.config import load
from qt.rules import backtest as bt
from qt.rules.reasons import Reason
from qt.rules.types import CycleResult, EngineInput, Mode, ProposedOrder, Regime
from qt.validation.holdout import HoldoutError
from test_rules_engine import universe

CFG = load().config
D = [date(2021, 1, 4), date(2021, 1, 5), date(2021, 1, 6), date(2021, 1, 7)]
# close prices per session for assets 1 (equity), 2 (equity), 3 (crypto)
CLOSE = {D[0]: (100, 20, 50000), D[1]: (110, 20, 52000), D[2]: (120, 21, 51000),
         D[3]: (130, 22, 48000)}  # fmt: skip
# fills row keyed by the DECISION session = the next session's vwap
VWAP = {D[0]: (100, 20, 50000), D[1]: (120, 20, 50000), D[2]: (130, 22, 48000)}
TIERS = {1: "leaders", 2: "standards", 3: "crypto_risk"}
# (asset, side, target_weight, notional, reason) per decision session
SCRIPT = {
    D[0]: [(1, "buy", .1, 1000, Reason.ENTRY_TIER), (3, "buy", .2, 2000, Reason.ENTRY_TIER)],
    D[1]: [(1, "sell", .05, 600, Reason.REBAL_SIZING), (2, "buy", .1, 1000, Reason.ENTRY_TIER)],
    D[2]: [(1, "sell", 0, 600, Reason.EXIT_SIGNAL), (3, "sell", 0, 2000, Reason.EXIT_SIGNAL)],
}  # fmt: skip


def toy_fills(vwap=VWAP):
    idx = [(d, a) for d in vwap for a in (1, 2, 3)]
    v = [vwap[d][a - 1] for d, a in idx]
    cls = ["equity", "equity", "crypto"] * len(vwap)
    return pd.DataFrame({"vwap": v, "open": v, "asset_class": cls},
                        index=pd.MultiIndex.from_tuples(idx, names=["d", "asset_id"]))


def toy_input(t, book, state, bought):
    c = pd.DataFrame({"ticker": ["A", "B", "C/USD"], "asset_class": ["equity", "equity", "crypto"],
                      "price": [float(x) for x in CLOSE[t]], "atr": 1.0}, index=[1, 2, 3])
    return EngineInput(datetime(t.year, t.month, t.day, 23, tzinfo=UTC), t, False, book, c,
                       Regime(None, 0.0, 0.0), pd.DataFrame(), state, bought_this_session=bought)


@pytest.fixture
def stub(monkeypatch):
    seen = {}

    def fake(inp, cfg):
        seen[inp.session] = (inp.bought_this_session, dict(inp.book.positions))
        orders = [ProposedOrder(a, "x", s, 0.0, w, n, r, 4) for a, s, w, n, r in
                  SCRIPT.get(inp.session, [])]  # fmt: skip
        return CycleResult(orders, [], Mode.NORMAL, pd.Series(dtype=float), inp.state,
                           dict(inp.book.positions), {"tiers": TIERS})  # fmt: skip

    monkeypatch.setattr(bt, "run_cycle", fake)
    return seen


def test_toy_nav_fills_costs(stub):
    run = bt.run_backtest(D, toy_input, toy_fills(), CFG)
    # d0: buy A 1000 @100 -> 10 sh, cost 10bp = 1.00; buy C 2000 @50000 -> 0.04, cost 40bp = 8.00
    #     cash 10000-1000-1-2000-8 = 6991. NAV at d0 close (pre-fill) = 10000
    # d1 close: 10*110 + .04*52000 + 6991 = 1100 + 2080 + 6991 = 10171
    #     fills @d2 vwap: sell A 600 @120 -> 5 sh, cost .60; buy B 1000 @20 -> 50 sh, cost 1.00
    #     cash 6991 + 600 - .6 - 1000 - 1 = 6589.4
    # d2 close: 5*120 + 50*21 + .04*51000 + 6589.4 = 600 + 1050 + 2040 + 6589.4 = 10279.4
    #     fills @d3 vwap: full sell A 5 @130 = 650, cost .65; full sell C .04 @48000 = 1920,
    #     cost 7.68 -> cash 6589.4 + 650 - .65 + 1920 - 7.68 = 9151.07
    # d3 close: 50*22 + 9151.07 = 10251.07
    assert run.nav.tolist() == pytest.approx([10000, 10171, 10279.4, 10251.07])
    f = run.fills
    assert f.qty.tolist() == pytest.approx([10, .04, 5, 50, 5, .04])
    assert f.cost.tolist() == pytest.approx([1, 8, .6, 1, .65, 7.68])
    assert f.session.tolist() == [D[1], D[1], D[2], D[2], D[3], D[3]]
    assert stub[D[3]][1].keys() == {2}  # A and C removed; B still held
    assert stub[D[2]][1][1].qty == pytest.approx(5)  # partial sell reduced qty, kept the position
    p = stub[D[1]][1][1]
    assert (p.entry_date, p.entry_price, p.tier, p.sessions_held) == (D[1], 100, "leaders", 1)
    assert run.reasons["ENTRY_TIER"] == 3


def test_bought_this_session_is_the_buy_set(stub):
    bt.run_backtest(D, toy_input, toy_fills(), CFG)
    assert [stub[d][0] for d in D] == [frozenset(), {1, 3}, {2}, frozenset()]


def test_nan_vwap_falls_back_to_open_then_skips(stub, caplog):
    f = toy_fills()
    f.loc[(D[0], 1), "vwap"] = np.nan
    f.loc[(D[0], 1), "open"] = 101.0
    f.loc[(D[0], 3), ["vwap", "open"]] = np.nan
    with caplog.at_level(logging.WARNING):
        run = bt.run_backtest(D, toy_input, f, CFG)
    first = run.fills.iloc[0]
    assert (first.asset_id, first.price, first.fallback) == (1, 101.0, True)
    assert 3 not in run.fills[run.fills.session == D[1]].asset_id.tolist()  # skipped
    assert "filled at open" in caplog.text and "order skipped" in caplog.text
    assert bt.summarize(run)["fallback_fills"] == 1


def test_holdout_guard(stub):
    start = CFG.validation.holdout.start
    with pytest.raises(HoldoutError):
        bt.run_backtest([D[0], start], toy_input, toy_fills(), CFG)


def test_replay_identical(stub):
    a = bt.run_backtest(D, toy_input, toy_fills(), CFG)
    b = bt.run_backtest(D, toy_input, toy_fills(), CFG)
    pd.testing.assert_series_equal(a.nav, b.nav)
    pd.testing.assert_frame_equal(a.fills, b.fills)


def test_summarize_rounding_and_turnover(stub):
    s = bt.summarize(bt.run_backtest(D, toy_input, toy_fills(), CFG))
    assert s["zero_share_buys"] == 1  # crypto buy of .04 coin
    # buys: A 10 sh (0 lost), C .04 -> .04*50000 = 2000, B 50 sh (0) -> 2000
    assert s["rounding_loss_usd"] == pytest.approx(2000)
    traded = 1000 + 2000 + 600 + 1000 + 650 + 1920
    mean_nav = np.mean([10000, 10171, 10279.4, 10251.07])
    assert s["turnover"] == pytest.approx(traded / mean_nav * 252 / 4)
    assert s["mode_days"] == {"normal": 4}


def test_smoke_real_engine():
    sess = pd.bdate_range("2021-01-04", periods=5).date.tolist()
    base = universe()
    rows = [(d, a) for d in sess for a in base.index]
    px = [float(base.loc[a, "price"]) for _, a in rows]
    fills = pd.DataFrame({"vwap": px, "open": px,
                          "asset_class": [base.loc[a, "asset_class"] for _, a in rows]},
                         index=pd.MultiIndex.from_tuples(rows, names=["d", "a"]))
    rets = pd.DataFrame(np.random.default_rng(1).normal(0, .01, (80, len(base))),
                        columns=base.index)

    def build(t, book, state, bought):
        return EngineInput(datetime(t.year, t.month, t.day, 23, tzinfo=UTC), t, t == sess[0],
                           book, base, Regime("goldilocks", 0.1, 0.0), rets, state,
                           bought_this_session=bought)

    run = bt.run_backtest(sess, build, fills, CFG)
    assert np.isfinite(run.nav).all() and (run.nav > 0).all() and len(run.fills) > 0


def test_delisted_holding_is_force_liquidated_and_engine_never_sees_nan(stub):
    seen = {}

    def build(t, book, state, bought):
        inp = toy_input(t, book, state, bought)
        if t >= D[2]:
            inp.candidates.loc[1, "price"] = np.nan  # asset 1 lost its price from D[2]
        seen[t] = [a for a in book.positions if np.isnan(inp.candidates.loc[a, "price"])]
        return inp

    run = bt.run_backtest(D, build, toy_fills(), CFG)
    assert np.isfinite(run.nav).all()
    d = run.fills[run.fills.reason == "DELIST"]
    # A: bought 10 @100 at D1, sold 5 @120 at D2 -> 5 sh left; last known close 110 (D1)
    assert d.asset_id.tolist() == [1] and d.qty.iloc[0] == pytest.approx(5)
    assert d.price.iloc[0] == pytest.approx(110 * (1 - CFG.rules.backtest.delist_haircut))
    assert d.session.iloc[0] == D[2]
    assert 1 not in stub[D[3]][1]  # position removed
    assert run.delists == 1 and bt.summarize(run)["delists"] == 1


def test_buy_beyond_cash_is_scaled_down_and_counted(stub, monkeypatch):
    monkeypatch.setitem(SCRIPT, D[0], [(1, "buy", 1.0, 20000, Reason.ENTRY_TIER)])
    run = bt.run_backtest(D, toy_input, toy_fills(), CFG)
    b = run.fills.iloc[0]
    assert b.notional + b.cost == pytest.approx(10000)  # spends exactly the cash, not more
    assert run.cash_skipped >= 1 and bt.summarize(run)["cash_skipped_buys"] == run.cash_skipped
    assert run.cash.iloc[0] == pytest.approx(0, abs=1e-6)


def test_buy_with_no_cash_is_skipped(stub, monkeypatch):
    monkeypatch.setitem(SCRIPT, D[0], [(1, "buy", 1.0, 10000, Reason.ENTRY_TIER),
                                       (2, "buy", .1, 1000, Reason.ENTRY_TIER)])
    run = bt.run_backtest(D, toy_input, toy_fills(), CFG)
    assert 2 not in run.fills[run.fills.session == D[1]].asset_id.tolist()
    assert run.cash_skipped >= 1
