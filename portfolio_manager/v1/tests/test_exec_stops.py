"""Stop levels pinned to check_exit, and the daily re-arm plan (component doc 06 section 5)."""

from __future__ import annotations

import random
from dataclasses import replace
from datetime import date
from decimal import Decimal

import pytest

from qt.common.config import load
from qt.execution.stops import ratchet, rearm_plan, stop_level
from qt.rules.exits import check_exit
from qt.rules.reasons import Reason
from qt.rules.types import Position

CFG = load().config
RULES, EX = CFG.rules, CFG.execution
UNK = EX.unknown_position_stop_atr
SESSION = date(2026, 11, 30)


def pos(tier="standards", aid=1, cls="equity", entry=100.0, atr=2.0, peak=100.0, **kw):
    return Position(aid, f"S{aid}", cls, tier, 10.0, date(2026, 1, 5), entry, atr, peak, **kw)


def test_levels_per_tier():
    r = RULES.exits
    assert stop_level(pos("leaders", peak=150), RULES, UNK) == pytest.approx(
        150 * (1 - r["leaders"].trail_from_peak_pct)
    )
    # standards: hard until the trail arms (peak >= entry + 1 ATR), then max(hard, trail)
    assert stop_level(pos("standards", peak=101), RULES, UNK) == pytest.approx(100 - 2.5 * 2)
    assert stop_level(pos("standards", peak=120), RULES, UNK) == pytest.approx(120 - 2.5 * 2)
    # satellites: trail only after the partial
    assert stop_level(pos("satellites", peak=120), RULES, UNK) == pytest.approx(100 - 2.0 * 2)
    p = pos("satellites", peak=120, partial_taken=True)
    assert stop_level(p, RULES, UNK) == pytest.approx(120 - 1.5 * 2)
    assert stop_level(pos("asymmetric"), RULES, UNK) == pytest.approx(96.0)
    assert stop_level(pos("crypto_risk", cls="crypto", peak=500), RULES, UNK) == pytest.approx(94.0)
    assert stop_level(pos("unknown"), RULES, UNK) == pytest.approx(100 - UNK * 2)
    for t in ("anchors", "supports", "crypto_core"):
        assert stop_level(pos(t), RULES, UNK) is None


def test_ratchet():
    assert ratchet(None, 5.0) == 5.0
    assert ratchet(6.0, 5.0) == 6.0
    assert ratchet(4.0, 5.0) == 5.0
    assert ratchet(4.0, None) is None
    assert ratchet(None, None) is None


def test_stop_level_matches_check_exit():
    rng = random.Random(7)
    tiers = ["leaders", "standards", "satellites", "asymmetric", "crypto_risk", "unknown"]
    stops = {Reason.STOP_HARD, Reason.STOP_TRAIL}
    for _ in range(3000):
        tier = rng.choice(tiers)
        entry = rng.uniform(5, 500)
        atr = entry * rng.uniform(0.005, 0.08)
        peak = entry * rng.uniform(1.0, 2.0)
        p = pos(tier, entry=entry, atr=atr, peak=peak, partial_taken=rng.random() < 0.5)
        lvl = stop_level(p, RULES, UNK)
        assert lvl is not None
        probes = [rng.uniform(0.3, 2.2) * entry, lvl, lvl * (1 + 1e-9), lvl * (1 - 1e-9)]
        for price in probes:
            if tier == "unknown":  # no exits row: check_exit never fires, level is ours alone
                assert check_exit(p, price, RULES) is None
                continue
            sig = check_exit(p, price, RULES)
            fired = sig is not None and sig.reason in stops
            assert fired == (price <= lvl), (tier, p, price, lvl, sig)


# ---------------------------------------------------------------- re-arm
def _plan(positions, qty=None, orders=(), prev=None, pending=None, buys=(), atr_now=None, inc=None):
    ps = {p.asset_id: p for p in positions}
    qty = qty or {a: Decimal("10") for a in ps}
    syms = {a: p.ticker for a, p in ps.items()}
    return rearm_plan(
        ps, qty, syms, list(orders), prev or {}, RULES, EX, atr_now or {}, SESSION,
        pending, buys, inc,
    )


def order(oid, sym, typ="stop", cid="qt-stop-1-20261127-0", qty="10", stop=96.0, side="sell"):
    return dict(
        id=oid,
        symbol=sym,
        type=typ,
        side=side,
        qty=qty,
        stop_price=stop,  # fmt: skip
        limit_price=None,
        time_in_force="day",
        client_order_id=cid,
        status="new",
    )


def test_equity_cancels_leftover_and_submits_one_per_position():
    a, b = pos("standards", aid=1), pos("satellites", aid=2)
    plan = _plan(
        [a, b], orders=[order("o1", "S1"), order("e1", "S2", "limit", "qt-entry-2", side="buy")]
    )
    assert plan.cancels == ["o1"]
    assert [s.asset_id for s in plan.submits] == [1, 2]
    s = plan.submits[0]
    assert (s.order_type, s.tif, s.limit_price, s.qty) == ("stop", "day", None, Decimal("10"))
    assert s.stop_price == Decimal("95.00")
    assert s.client_order_id == "qt-stop-1-20261130-0"
    assert plan.unprotected == [] and plan.foreign == []


def test_ratchet_applied_and_cid_unique():
    plan = _plan(
        [pos("standards")], prev={1: 99.0},
        orders=[order("o1", "S1", cid="qt-stop-1-20261130-0")],
    )  # fmt: skip
    assert plan.submits[0].stop_price == Decimal("99.00")
    assert plan.submits[0].client_order_id == "qt-stop-1-20261130-1"


CINC = {3: Decimal("0.01")}


def test_crypto_keep_vs_replace():
    c = pos("crypto_risk", aid=3, cls="crypto", entry=100.0, atr=5.0)
    c = replace(c, ticker="BTC/USD")
    tgt = 100 - 3.0 * 5.0
    keep = order("k1", "BTC/USD", "stop_limit", "qt-stop-3-20261129-0", "10", tgt)
    plan = _plan([c], orders=[keep], inc=CINC)
    assert plan.cancels == [] and plan.submits == []
    plan = _plan(
        [c], inc=CINC,
        orders=[order("k1", "BTC/USD", "stop_limit", "qt-stop-3-20261129-0", "10", tgt - 1)],
    )  # fmt: skip
    assert plan.cancels == ["k1"]
    s = plan.submits[0]
    assert (s.order_type, s.tif) == ("stop_limit", "gtc")
    assert s.stop_price == Decimal("85.00")
    assert float(s.limit_price) == pytest.approx(tgt - EX.crypto_stop_limit_atr * 5.0)
    plan = _plan([c], atr_now={3: 8.0}, inc=CINC)
    assert float(plan.submits[0].limit_price) == pytest.approx(tgt - EX.crypto_stop_limit_atr * 8.0)
    plan = _plan([c], qty={3: Decimal("9")}, orders=[keep], inc=CINC)  # qty changed -> replace
    assert plan.cancels == ["k1"] and len(plan.submits) == 1


def test_crypto_without_increment_is_unprotected():
    c = replace(pos("crypto_risk", aid=3, cls="crypto", atr=5.0), ticker="BTC/USD")
    old = order("k1", "BTC/USD", "stop_limit", "qt-stop-3-20261129-0", "10", 85.0)
    plan = _plan([c], orders=[old])
    assert plan.submits == [] and plan.unprotected == [3] and plan.cancels == ["k1"]


def test_equity_stop_already_resting_is_kept():
    p = pos("standards", atr=2.003)  # 100 - 2.5 * 2.003 = 94.9925 -> rounded UP to 95.00
    rest = order("o1", "S1", cid="qt-stop-1-20261130-0", stop=95.0)
    plan = _plan([p], orders=[rest])
    assert plan.cancels == [] and plan.submits == []  # no churn every 5 minutes
    for bad in (order("o1", "S1", stop=94.99), order("o1", "S1", stop=95.0, qty="9")):
        plan = _plan([p], orders=[bad])
        assert plan.cancels == ["o1"] and plan.submits[0].stop_price == Decimal("95.00")
    dup = [rest, order("o2", "S1", cid="qt-stop-1-20261130-1", stop=95.0)]
    assert _plan([p], orders=dup).cancels == ["o2"]  # one keeper, the extra goes


def test_sells_pending_cancels_and_submits_nothing():
    plan = _plan([pos("standards")], orders=[order("o1", "S1")], pending={1: Decimal("10")})
    assert plan.cancels == ["o1"] and plan.submits == [] and plan.unprotected == []


def test_partial_sell_pending_stops_the_remainder():
    plan = _plan([pos("standards")], pending={1: Decimal("4")})
    assert [s.qty for s in plan.submits] == [Decimal("6")] and plan.unprotected == []
    rest = order("o1", "S1", cid="qt-stop-1-20261130-0", stop=95.0, qty="10")
    plan = _plan([pos("standards")], orders=[rest], pending={1: Decimal("4")})
    assert plan.cancels == ["o1"] and [s.qty for s in plan.submits] == [Decimal("6")]


def test_buy_pending_cancels_and_submits_nothing():
    plan = _plan([pos("standards")], orders=[order("o1", "S1")], buys={1})
    assert plan.cancels == ["o1"] and plan.submits == [] and plan.unprotected == []


def test_protected_tiers_nothing():
    plan = _plan([pos("anchors", aid=1), pos("crypto_core", aid=2, cls="crypto")])
    assert plan.cancels == [] and plan.submits == [] and plan.unprotected == []


def test_unknown_tier_gets_a_stop():
    plan = _plan([pos("unknown")])
    assert float(plan.submits[0].stop_price) == pytest.approx(100 - UNK * 2)


def test_missing_atr_is_unprotected():
    plan = _plan([pos("standards", atr=float("nan"))])
    assert plan.submits == [] and plan.unprotected == [1]


def test_foreign_orders_untouched():
    orders = [
        order("f1", "S1", cid="manual-stop"),
        order("n1", "S1", "limit", "qt-x-1", side="buy"),
        order("z1", "OTHER", cid="qt-stop-9-20261127-0"),
    ]
    plan = _plan([pos("standards")], orders=orders)
    assert plan.cancels == [] and plan.foreign == ["f1"]
    assert len(plan.submits) == 1
