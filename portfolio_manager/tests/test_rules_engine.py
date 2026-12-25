"""Rules engine: one full cycle end to end, replay determinism, priority, cap and cash floor (§6.5,
§10, §11.3)."""

from dataclasses import replace
from datetime import UTC, date, datetime
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from qt.common.config import load
from qt.rules import tiers as tiers_mod
from qt.rules.engine import _opportunity_payback, _order_key, _priority, _Targets, run_cycle
from qt.rules.reasons import Reason
from qt.rules.types import Book, EngineInput, EngineState, Mode, Position, ProposedOrder, Regime

CFG = load().config.rules
FIXED = {900: "SHY", 901: "GLD", 902: "VTI", 903: "IEF", 904: "TLT", 905: "DBC",
         910: "BTC/USD", 911: "ETH/USD", 912: "SOL/USD"}  # fmt: skip


def universe(n_eq: int = 40, seed: int = 0) -> pd.DataFrame:
    """n_eq equities (s = id, c rising with s) + the Supports ETFs + crypto core."""
    rng = np.random.default_rng(seed)
    rows = {}
    top_c = CFG.modes.opportunity.min_c
    lo_c = max(0.0, top_c - 0.06)
    for i in range(1, n_eq + 1):
        rows[i] = dict(ticker=f"EQ{i}", asset_class="equity", sector=f"S{i % 6}", tradable=True,
                       s=float(i), c=lo_c + (top_c - lo_c) * i / n_eq, price=100.0, atr=2.0,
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


def test_risk_off_cuts_active_and_scales_crypto_core_not_equity_core():
    cands = universe()
    for aid in (910, 911, 912):
        cands.loc[aid, "p_sma200"] = 1.1  # above SMA200 so normal target is full weight
    big_cfg = CFG.model_copy(update={"order_cap": 30})
    first = run_cycle(make_input(cands), big_cfg)
    # hold every first-cycle target, then a stress reading arrives
    positions = {}
    for o in first.orders:
        px = float(cands.loc[o.asset_id, "price"])
        qty = o.notional / px
        tier = (
            "supports"
            if o.asset_id in (900, 901, 902)
            else ("crypto_core" if o.asset_id >= 910 else first.log["tiers"][o.asset_id])
        )
        positions[o.asset_id] = Position(o.asset_id, o.ticker, "x", tier, qty, date(2020, 12, 1),
                                         px, 2.0, px, sessions_held=5)  # fmt: skip
    cash = 10_000.0 - sum(o.notional for o in first.orders)
    book = Book(cash=cash, positions=positions, peak_nav=10_000.0, prev_nav=10_000.0)
    res = run_cycle(make_input(cands, book, regime=Regime("goldilocks", 0.7, 0.0)), big_cfg)
    assert res.mode is Mode.RISK_OFF
    sold = {o.asset_id: o.reason for o in res.orders if o.side == "sell"}
    assert not any(a in sold for a in (900, 901, 902))  # equity core untouched
    assert sold.get(910) is Reason.RISK_OFF and sold.get(911) is Reason.RISK_OFF
    active = {a: r for a, r in sold.items() if positions[a].tier in ("leaders", "standards")}
    assert active and all(r is Reason.RISK_OFF for r in active.values())
    # When crypto_core_scale == 1.0, crypto_core is also untouched
    ro_no_core = big_cfg.modes.risk_off.model_copy(update={"crypto_core_scale": 1.0})
    modes_no_core = big_cfg.modes.model_copy(update={"risk_off": ro_no_core})
    cfg_no_core = big_cfg.model_copy(update={"modes": modes_no_core})
    res2 = run_cycle(make_input(cands, book, regime=Regime("goldilocks", 0.7, 0.0)), cfg_no_core)
    sold2 = {o.asset_id: o.reason for o in res2.orders if o.side == "sell"}
    assert not any(a in sold2 for a in (900, 901, 902, 910, 911, 912))


def test_daily_loss_next_cycle_exits_only():
    res = run_cycle(make_input(book=Book(cash=10_000.0, peak_nav=10_000.0, prev_nav=10_400.0)), CFG)
    assert res.state.exits_only_next
    nxt = run_cycle(make_input(state=replace(res.state)), CFG)
    assert not any(o.side == "buy" for o in nxt.orders)


# ---------------------------------------------------------------- Debugger 1 regressions
def _held(aid, tier, qty, price=100.0, **kw):
    return Position(aid, f"EQ{aid}", "equity", tier, qty=qty, entry_date=date(2020, 12, 1),
                    entry_price=price, entry_atr=2.0, peak_price=price,
                    sessions_held=kw.pop("sessions_held", 20), **kw)  # fmt: skip


def _book(*ps, nav=10_000.0, peak=10_000.0):
    cash = nav - sum(p.qty * 100.0 for p in ps)
    return Book(cash=cash, positions={p.asset_id: p for p in ps}, peak_nav=peak, prev_nav=nav)


def test_f1_buy_clipped_to_max_order_and_big_stop_never_clipped():
    cands = universe()
    cands.loc[910, "p_sma200"] = 1.1  # BTC/USD full core target 4.5% > 4.0% test max_order
    tight_br = CFG.breakers.model_copy(update={"max_order": 0.04})
    tight_cfg = CFG.model_copy(update={"order_cap": 30, "breakers": tight_br})
    res = run_cycle(make_input(cands), tight_cfg)
    btc = next(o for o in res.orders if o.ticker == "BTC/USD")
    assert btc.notional == pytest.approx(0.04 * 10_000.0)
    assert any(b.reason is Reason.BLOCK_SANITY for b in res.blocked)
    cands = universe()
    cands.loc[5, "price"] = 90.0  # stop fires on an 18% position
    book = Book(cash=8_200.0, positions={5: _held(5, "standards", 20.0)}, peak_nav=10_000.0,
                prev_nav=10_000.0)  # fmt: skip
    res = run_cycle(make_input(cands, book), CFG)
    stop = next(o for o in res.orders if o.asset_id == 5)
    assert stop.reason is Reason.STOP_HARD and stop.notional == pytest.approx(1_800.0)


@pytest.mark.parametrize("c", [0.3, float("nan")])
def test_f2_held_active_with_low_or_nan_c_is_held_not_sold(c):
    cands = universe()
    cands.loc[5, "c"] = c
    # sessions_held=1 < standards.min_hold_sessions (2), so exits.py does not signal-exit yet
    res = run_cycle(make_input(cands, _book(_held(5, "standards", 2.0, sessions_held=1))), CFG)
    assert not any(o.asset_id == 5 for o in res.orders)  # exits.py (min hold, runs) owns the exit


def test_f3_vol_target_and_disagree_keep_entry_reason():
    vt = CFG.vol_target.model_copy(update={"max_vol": 0.001, "target_vol": 0.001})
    res = run_cycle(make_input(), CFG.model_copy(update={"vol_target": vt}))
    assert res.log["vol_target"]["k"] < 1.0
    assert all(o.reason is not Reason.RISK_VOL_TARGET and o.priority == 5
               for o in res.orders if o.ticker.startswith("EQ"))  # fmt: skip
    cands = universe()
    cands["p_up_std"] = 0.5
    res = run_cycle(make_input(cands), CFG)
    eq = [o for o in res.orders if o.ticker.startswith("EQ")]
    assert eq and all(o.reason is Reason.ENTRY_TIER and o.priority == 5 for o in eq)


def test_f4_nan_c_sort_key_is_order_independent():
    def o(aid, c):
        return ProposedOrder(aid, "X", "buy", 0.0, 0.02, 200.0, Reason.ENTRY_TIER, 5, c)

    a = [o(1, float("nan")), o(2, 0.7), o(3, 0.6)]
    assert sorted(a, key=_order_key) == sorted(a[::-1], key=_order_key)


def test_f5_asym_buy_may_use_cash_down_to_opportunity_floor_only():
    cands = universe()
    cands.loc[40, "c"] = round(CFG.modes.opportunity.min_c - 0.01, 4)  # Opportunity mode stays off
    cands.loc[41] = cands.loc[40]
    cands.loc[41, ["ticker", "s", "sigma_63d"]] = ["EQ41", 41.0, 0.9]
    for k, v in dict(p_up=0.6, upper_barrier=0.15, p_down=0.2, lower_barrier=0.10,
                     news_shock_pct=0.95, catalyst_days_ago=1.0).items():  # fmt: skip
        cands[k] = np.nan
        cands.loc[41, k] = v
    cands.loc[41, "c"] = 0.8
    big = CFG.model_copy(update={"order_cap": 30})
    base = run_cycle(make_input(cands.drop(index=41)), big)
    floor = 1.0 - float(base.targets.sum())  # the book exactly fills the normal cash floor
    modes = CFG.modes.model_copy(update={
        "normal": CFG.modes.normal.model_copy(update={"cash_target": floor})})  # fmt: skip
    tight = big.model_copy(update={"modes": modes})
    res = run_cycle(make_input(cands), tight)
    assert any(o.asset_id == 41 and o.reason is Reason.ENTRY_ASYM for o in res.orders)
    assert {o.asset_id for o in base.orders} <= {o.asset_id for o in res.orders}  # nothing dropped
    assert 1.0 - res.targets.sum() >= CFG.modes.opportunity.cash_floor - 1e-9
    # with the opportunity floor equal to the cash left there is no room below it: no breach
    opp = modes.opportunity.model_copy(update={"cash_floor": floor})
    deep = tight.model_copy(update={"modes": modes.model_copy(update={"opportunity": opp})})
    res = run_cycle(make_input(cands), deep)
    assert 1.0 - res.targets.sum() >= floor - 1e-9


def test_f5_budgets_plus_cash_must_fit():
    d = CFG.model_dump()
    d["tiers"]["standards"]["budget"] += 0.002
    with pytest.raises(ValueError, match="exceed 1"):
        type(CFG).model_validate(d)


def test_f6_partial_taken_only_when_the_partial_is_ordered():
    cands = universe()
    cands.loc[7, "price"] = 107.0  # satellite: entry 100, ATR 2 -> partial at 106
    cands.loc[5, "price"] = 90.0  # a bigger stop outranks it
    sat = _held(7, "satellites", 10.0, sessions_held=2)
    big = _held(5, "standards", 20.0)
    book = Book(cash=10_000.0 - 1_000.0 - 1_800.0, positions={7: sat, 5: big}, peak_nav=10_000.0,
                prev_nav=10_000.0)  # fmt: skip
    res = run_cycle(make_input(cands, book), CFG)
    assert any(o.reason is Reason.STOP_PARTIAL for o in res.orders)
    assert res.positions[7].partial_taken
    res = run_cycle(make_input(cands, book), CFG.model_copy(update={"order_cap": 1}))
    assert not any(o.asset_id == 7 for o in res.orders)
    assert not res.positions[7].partial_taken  # retried next cycle


def test_f7_payback_holdback_spares_core_entries():
    inp = make_input()
    t = _Targets(pd.Series(dtype=float))
    t.w = {910: 0.5, 1: 0.4}
    md = SimpleNamespace(cash_target=0.15)
    _opportunity_payback(t, inp, md, {}, pd.Series({1: "leaders"}), pd.Series(dtype=float), 2, CFG)
    assert t.w[910] == 0.5 and t.w[1] == 0.0 and t.why[1] is Reason.OPP_NATURAL


def test_f8_c_driven_cut_is_not_labelled_a_breaker_reduction():
    cands = universe()
    # held leader: almost no edge above 0.485 baseline, sized far below its 5% weight
    cands.loc[39, "c"] = 0.486
    book = _book(_held(39, "leaders", 5.0), nav=10_000.0, peak=12_000.0)  # DD 16.7%: scale 0.5
    res = run_cycle(make_input(cands, book), CFG)
    cut = [o for o in res.orders if o.asset_id == 39]
    assert cut and cut[0].side == "sell" and cut[0].reason is Reason.REBAL_SIZING


def test_f9_held_active_turned_anchor_is_sized_once_by_the_core_rule(monkeypatch):
    monkeypatch.setattr(tiers_mod, "select_anchors", lambda inp, cfg: ((5,), inp.state))
    book = _book(_held(5, "standards", 2.0, sessions_held=1))
    res = run_cycle(make_input(universe(), book), CFG)
    assert res.targets[5] == pytest.approx(CFG.tiers["anchors"].slot_weight)


def test_f10_full_leaders_with_nan_c_holding_block_a_free_slot_entry():
    cands = universe()
    cands.loc[[1, 2, 3], "c"] = 0.72
    cands.loc[4, "c"] = np.nan
    book = _book(*[_held(i, "leaders", 3.0) for i in (1, 2, 3, 4)])
    res = run_cycle(make_input(cands, book), CFG)
    assert not any(o.asset_id in (37, 38, 39, 40) for o in res.orders)  # 4 slots are all held


def test_opportunity_only_entry_gets_a_tier():
    # two names with c >= 0.75 and top-10% s open Opportunity mode; neither passes a tier screen
    # (history too short), yet the backtest needs a tier for every bought name
    cands = universe()
    for aid in (39, 40):
        cands.loc[aid, ["c", "history_days"]] = [0.9, 10.0]
    res = run_cycle(make_input(cands), CFG)
    assert res.mode is Mode.OPPORTUNITY
    bought = {o.asset_id for o in res.orders if o.side == "buy"}
    assert {39, 40} & bought  # the opportunity names were bought ...
    assert bought <= set(res.log["tiers"])  # ... and every bought name has a tier


def test_a_reduction_never_carries_an_entry_reason():
    # EXP-001 found an ENTRY_OPPORTUNITY sell: a new Opportunity day 1 added its extra cash to a
    # base target below the current (already topped-up) holding. Hold EQ40 at 30% of NAV; the
    # Opportunity extra (2.5% each) leaves its target well below that, so the order is a sell.
    cands = universe()
    for aid in (39, 40):
        cands.loc[aid, "c"] = 0.9
    pos = Position(40, "EQ40", "equity", "leaders", qty=30.0, entry_date=date(2020, 12, 1),
                   entry_price=100.0, entry_atr=2.0, peak_price=100.0,
                   sessions_held=30)  # fmt: skip
    book = Book(cash=7_000.0, positions={40: pos}, peak_nav=10_000.0, prev_nav=10_000.0)
    res = run_cycle(make_input(cands, book), CFG)
    assert res.mode is Mode.OPPORTUNITY
    sells = [o for o in res.orders if o.side == "sell"]
    assert any(o.asset_id == 40 for o in sells)
    assert all(o.reason.family != "ENTRY" for o in sells)


def test_crypto_core_below_sma200_halves_target_weight():
    cands = universe()
    cands.loc[910, "p_sma200"] = 0.92   # BTC below SMA200 -> 0.045 * 0.5 = 0.0225
    cands.loc[911, "p_sma200"] = 1.05   # ETH above SMA200 -> 0.020
    cands.loc[912, "p_sma200"] = np.nan # SOL NaN SMA200   -> 0.010 (untouched when non-finite)
    res = run_cycle(make_input(cands), CFG.model_copy(update={"order_cap": 30}))
    assert res.targets[910] == pytest.approx(0.0225)
    assert res.targets[911] == pytest.approx(0.020)
    assert res.targets[912] == pytest.approx(0.010)


def test_non_monday_unallocated_active_does_not_trigger_sleeve_drift_bleed():
    cands = universe()
    # Set BTC/ETH/SOL below SMA200 (targets: 0.0225, 0.010, 0.005) and in RISK_OFF (x0.5 ->
    # targets: 0.01125, 0.005, 0.0025; total crypto target = 0.01875 vs static 0.115 allocation).
    # Hold BTC/ETH/SOL slightly below target after a 15% crypto drop on Tuesday (non-Monday):
    # BTC=$80 (0.8%), ETH=$38 (0.38%), SOL=$20 (0.20%) -> total cur = 0.0138 vs target 0.01875
    # (drift = 0.00495 << 0.04 sleeve_drift). Static 0.115 comparison used to force dip-buys!
    d0 = date(2020, 12, 1)
    positions = {
        910: Position(910, "BTC/USD", "crypto", "crypto_core", 1.60, d0, 50.0, 1.0, 50.0),
        911: Position(911, "ETH/USD", "crypto", "crypto_core", 0.76, d0, 50.0, 1.0, 50.0),
        912: Position(912, "SOL/USD", "crypto", "crypto_core", 0.40, d0, 50.0, 1.0, 50.0),
    }
    cash = 10_000.0 - (1.6 + 0.76 + 0.40) * 50.0
    book = Book(cash=cash, positions=positions, peak_nav=10_000.0, prev_nav=10_000.0)
    inp = replace(
        make_input(cands, book, regime=Regime("goldilocks", 0.75, 0.0)),
        is_monday_cycle=False,
        session=date(2021, 1, 5),
    )
    res = run_cycle(inp, CFG.model_copy(update={"order_cap": 30}))
    assert res.mode is Mode.RISK_OFF
    crypto_orders = [o for o in res.orders if o.asset_id in (910, 911, 912)]
    assert crypto_orders == []

    # Conversely, real >4% sleeve drift on a non-Monday DOES trigger REBAL_SLEEVE
    big_pos = {
        910: Position(910, "BTC/USD", "crypto", "crypto_core", 16.0, d0, 50.0, 1.0, 50.0),
        911: Position(911, "ETH/USD", "crypto", "crypto_core", 6.0, d0, 50.0, 1.0, 50.0),
        912: Position(912, "SOL/USD", "crypto", "crypto_core", 3.0, d0, 50.0, 1.0, 50.0),
    }  # $1,250 = 12.5% of NAV vs Normal above-SMA target 7.5% -> 5.0% > 4.0% sleeve drift
    for aid in (910, 911, 912):
        cands.loc[aid, "p_sma200"] = 1.1
    book2 = Book(cash=10_000.0 - 1_250.0, positions=big_pos, peak_nav=10_000.0, prev_nav=10_000.0)
    inp2 = replace(make_input(cands, book2), is_monday_cycle=False, session=date(2021, 1, 5))
    res2 = run_cycle(inp2, CFG.model_copy(update={"order_cap": 30}))
    rebal = [o for o in res2.orders if o.asset_id in (910, 911, 912)]
    assert len(rebal) == 3
    assert all(o.reason is Reason.REBAL_SLEEVE and o.side == "sell" for o in rebal)


def test_non_monday_risk_off_entry_cuts_crypto_core_once_without_followup_dip_buy():
    cands = universe()
    for aid in (910, 911, 912):
        cands.loc[aid, "p_sma200"] = 1.1  # above SMA200: normal weights 4.5%, 2.0%, 1.0%
    d0 = date(2020, 12, 1)
    # Full normal weights held entering Tuesday ($450 BTC, $200 ETH, $100 SOL @ $50)
    positions = {
        910: Position(910, "BTC/USD", "crypto", "crypto_core", 9.0, d0, 50.0, 1.0, 50.0),
        911: Position(911, "ETH/USD", "crypto", "crypto_core", 4.0, d0, 50.0, 1.0, 50.0),
        912: Position(912, "SOL/USD", "crypto", "crypto_core", 2.0, d0, 50.0, 1.0, 50.0),
    }
    book = Book(cash=9_250.0, positions=positions, peak_nav=10_000.0, prev_nav=10_000.0)
    tue = replace(
        make_input(cands, book, regime=Regime("goldilocks", 0.75, 0.0)),
        is_monday_cycle=False,
        session=date(2021, 1, 5),
    )
    res_tue = run_cycle(tue, CFG.model_copy(update={"order_cap": 30}))
    assert res_tue.mode is Mode.RISK_OFF
    cuts = {o.asset_id: o for o in res_tue.orders if o.asset_id in (910, 911, 912)}
    # BTC (4.5% -> 2.25%, diff 2.25% > 0.5% band) and ETH (2.0% -> 1.0%, diff 1.0% > 0.5% band)
    # cut immediately on Tuesday with RISK_OFF; SOL diff is 0.5% (at band boundary, untouched)
    assert cuts[910].side == "sell" and cuts[910].reason is Reason.RISK_OFF
    assert cuts[910].target_weight == pytest.approx(0.0225)
    assert cuts[911].side == "sell" and cuts[911].reason is Reason.RISK_OFF
    assert cuts[911].target_weight == pytest.approx(0.010)

    # Wednesday: crypto drops 15% after Tuesday's trim -> still RISK_OFF, NO dip-buys!
    cands_wed = cands.copy()
    for aid in (910, 911, 912):
        cands_wed.loc[aid, "price"] = 42.5
    pos_wed = {
        910: Position(910, "BTC/USD", "crypto", "crypto_core", 4.5, d0, 50.0, 1.0, 50.0),
        911: Position(911, "ETH/USD", "crypto", "crypto_core", 2.0, d0, 50.0, 1.0, 50.0),
        912: Position(912, "SOL/USD", "crypto", "crypto_core", 1.0, d0, 50.0, 1.0, 50.0),
    }
    book_wed = Book(cash=9_625.0, positions=pos_wed, peak_nav=10_000.0, prev_nav=10_000.0)
    reg = Regime("goldilocks", 0.75, 0.0)
    wed = replace(
        make_input(cands_wed, book_wed, state=res_tue.state, regime=reg),
        is_monday_cycle=False,
        session=date(2021, 1, 6),
    )
    res_wed = run_cycle(wed, CFG.model_copy(update={"order_cap": 30}))
    assert [o for o in res_wed.orders if o.asset_id in (910, 911, 912)] == []
