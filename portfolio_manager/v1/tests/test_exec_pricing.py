from decimal import Decimal as D

import pytest

from qt.common.config import ExecutionCfg
from qt.execution.pricing import (
    URGENT,
    PricedOrder,
    Reject,
    anchor_ref_price,
    entry_limit,
    marketable_limit,
    price_order,
    qty_for,
    round_price,
    tick,
)
from qt.rules.reasons import Reason
from qt.rules.types import ProposedOrder

CFG = ExecutionCfg.model_validate({
    "schedule_et": {"preopen": "09:00", "place": "09:45", "sweep": "15:30", "rules": "18:30",
                    "fills_every_min": 5, "crypto_every_min": 5},
    "crypto_watchdog_min": 20, "entry_max_open_min": 15,
    "preopen_vix": {"url": "u{symbol}", "max_age_min": 30},
    "entry_limit_atr": 0.25, "marketable_pct": 0.001,
    "crypto_stop_limit_atr": 0.5, "crypto_entry_cancel_hours": 24, "qty_decimals": 9,
    "min_notional_usd": 1.0, "max_order_nav_frac": 0.10, "max_limit_dev_from_last": 0.05,
    "qty_tolerance": 1e-6, "unknown_position_stop_atr": 2.5, "late_after_min": 15,
    "max_quote_age_sec": 120, "cancel_wait_tries": 20, "cancel_wait_pause_sec": 0.5,
    "first_fill_lookback_days": 7, "fill_overlap_min": 1,
    "report": {"slippage_alert_bps": 10, "min_fills": 5, "worst_n": 10, "dir": "r",
               "weekly": {"day": "sun", "time_et": "18:00"}},
})


def po(side="buy", notional=1000.0, reason=Reason.REBAL_SIZING, tw=0.05):
    return ProposedOrder(1, "AAA", side, 0.0, tw, notional, reason, 5)


def run(o, **kw):
    a = dict(symbol="AAA", asset_class="equity", prior_close=D("100"), atr=D("2"), bid=D("99.9"),
             ask=D("100.1"), last=D("100"), nav=D("100000"), held_qty=None, cfg=CFG)
    a.update(kw)
    return price_order(o, **a)


def test_tick_boundary():
    assert tick(D("0.9999"), "equity") == D("0.0001")
    assert tick(D("1.00"), "etf") == D("0.01")
    assert tick(D("5"), "crypto", D("0.5")) == D("0.5")
    with pytest.raises(ValueError):
        tick(D("5"), "crypto")


def test_rounding_directions_and_no_float_artefacts():
    assert str(round_price(D("552.3"), "buy_limit", "equity")) == "552.30"
    assert round_price(D("10.019"), "buy_limit", "equity") == D("10.01")
    assert round_price(D("10.011"), "sell_limit", "equity") == D("10.02")
    assert round_price(D("10.011"), "sell_stop", "equity") == D("10.02")
    assert round_price(D("0.50019"), "stop_limit_limit", "equity") == D("0.5001")
    assert round_price(D("1234.7"), "buy_limit", "crypto", D("1")) == D("1234")
    assert round_price(D("1234.2"), "sell_limit", "crypto", D("1")) == D("1235")


def test_entry_and_marketable():
    assert entry_limit("buy", D("100"), D("2"), 0.25) == D("99.50")
    assert entry_limit("sell", D("100"), D("2"), 0.25) == D("100.50")
    with pytest.raises(ValueError):
        entry_limit("buy", D("1"), D("10"), 0.25)
    assert marketable_limit("buy", D("99"), D("100"), 0.001) == D("100.100")
    assert marketable_limit("sell", D("99"), D("100"), 0.001) == D("98.901")


def test_qty():
    assert qty_for(D("100"), D("3"), 9) == D("33.333333333")
    assert qty_for(D("100"), D("3"), 9, D("0.0001")) == D("33.3333")


def test_normal_vs_urgent():
    assert Reason.STOP_HARD in URGENT and Reason.REBAL_SIZING not in URGENT
    n = run(po())
    assert isinstance(n, PricedOrder) and not n.urgent and n.limit_price == D("99.50")
    assert (n.tif, n.kind, n.decision_price) == ("day", "entry", D("100"))
    u = run(po("sell", reason=Reason.STOP_HARD))
    assert u.urgent and u.limit_price == D("99.81") and u.kind == "exit"


def test_sell_all_uses_held_qty():
    assert run(po("sell", tw=0.0), held_qty=D("7.123456789123")).qty == D("7.123456789123")
    assert run(po("sell", tw=0.02), held_qty=D("5")).qty == D("5")  # computed ~10 >= 5
    assert run(po("sell", tw=0.02, notional=100.0), held_qty=D("50")).qty < D("50")


def test_rejects():
    assert run(po(notional=0.5)).reason is Reason.BLOCK_MIN_TRADE
    assert run(po(notional=20000.0)).reason is Reason.BLOCK_SANITY
    assert run(po(), last=D("90")).reason is Reason.BLOCK_SANITY
    r = run(po("sell", tw=0.0), held_qty=D("0"))
    assert isinstance(r, Reject) and r.reason is Reason.BLOCK_MIN_TRADE


def test_crypto():
    r = run(po(notional=1000.0), asset_class="crypto", prior_close=D("50000"), atr=D("1000"),
            bid=D("49990"), ask=D("50010"), last=D("50000"), price_increment=D("1"),
            min_trade_increment=D("0.0001"))
    assert r.tif == "gtc" and r.limit_price == D("49750")
    assert r.qty == D("0.0201")


def test_anchor_ref_price_and_gap_handling():
    # Crypto always anchors to live last (24/7 market)
    assert anchor_ref_price("buy", "crypto", D("50000"), D("51200")) == D("51200")
    assert anchor_ref_price("buy", "crypto", D("50000"), D("48800")) == D("48800")
    assert anchor_ref_price("sell", "crypto", D("50000"), D("48800")) == D("48800")
    # Equity/ETF buy anchors up on gap-up, keeps prior_close on gap-down
    assert anchor_ref_price("buy", "equity", D("100"), D("102")) == D("102")
    assert anchor_ref_price("buy", "etf", D("100"), D("98")) == D("100")
    # Equity/ETF sell anchors down on gap-down, keeps prior_close on gap-up
    assert anchor_ref_price("sell", "equity", D("100"), D("98")) == D("98")
    assert anchor_ref_price("sell", "etf", D("100"), D("102")) == D("100")

    # Fallback entry_limit uses anchored ref_price while preserving prior_close as decision_price
    gap_buy = run(po("buy"), prior_close=D("100"), atr=D("2"),
                  bid=D("101.9"), ask=D("102.1"), last=D("102"))
    assert isinstance(gap_buy, PricedOrder)
    assert gap_buy.limit_price == D("101.50")  # 102 - 0.25*2
    assert gap_buy.decision_price == D("100")

    gap_sell = run(po("sell", tw=0.0), prior_close=D("100"), atr=D("2"),
                   bid=D("97.9"), ask=D("98.1"), last=D("98"), held_qty=D("10"))
    assert isinstance(gap_sell, PricedOrder)
    assert gap_sell.limit_price == D("98.50")  # 98 + 0.25*2
    assert gap_sell.decision_price == D("100")


def test_stop_bearing_subshare_equity_buy_rounding_and_rejection():
    # INTU-like case: $272.37 limit on $9,600 NAV (10% cap = $960), notional = $258
    # raw_qty = 258 / 272.37 = 0.947240885 in [0.5, 1) -> rounds UP to 1 whole share
    intu = run(
        po("buy", notional=258.0),
        symbol="INTU",
        asset_class="equity",
        prior_close=D("273.37"),
        atr=D("4.00"),
        bid=D("272.90"),
        ask=D("273.10"),
        last=D("273.00"),
        nav=D("9600"),
        tier="standards",
    )
    assert isinstance(intu, PricedOrder)
    assert intu.limit_price == D("272.37")
    assert intu.qty == D("1")

    # Exact 0.5 boundary on stop-bearing leader rounds UP to 1 whole share when within NAV cap
    half = run(
        po("buy", notional=150.0),
        symbol="LDR",
        asset_class="equity",
        prior_close=D("300"),
        atr=D("0"),
        bid=D("299.9"),
        ask=D("300.1"),
        last=D("300"),
        nav=D("10000"),
        tier="leaders",
    )
    assert isinstance(half, PricedOrder) and half.qty == D("1")

    # 0.5 <= raw_qty < 1 BUT 1 * limit ($300) exceeds max_order_nav_frac * nav ($250) -> Reject
    over_cap = run(
        po("buy", notional=200.0),
        symbol="EXP",
        asset_class="equity",
        prior_close=D("300"),
        atr=D("0"),
        bid=D("299.9"),
        ask=D("300.1"),
        last=D("300"),
        nav=D("2500"),
        tier="leaders",
    )
    assert isinstance(over_cap, Reject)
    assert over_cap.reason is Reason.BLOCK_MIN_TRADE
    assert over_cap.detail == "stop-bearing equity < 1 whole share"

    # raw_qty < 0.5 (e.g. $120 / $300 = 0.40) on stop-bearing equity -> Reject BLOCK_MIN_TRADE
    under_half = run(
        po("buy", notional=120.0),
        symbol="BKNG",
        asset_class="equity",
        prior_close=D("300"),
        atr=D("0"),
        bid=D("299.9"),
        ask=D("300.1"),
        last=D("300"),
        nav=D("10000"),
        tier="satellites",
    )
    assert isinstance(under_half, Reject)
    assert under_half.reason is Reason.BLOCK_MIN_TRADE
    assert under_half.detail == "stop-bearing equity < 1 whole share"

    # Protected non-crypto tiers (anchors, supports) do not carry broker stops:
    # < 1 share stays fractional, >= 1 share still floors to whole shares.
    for prot_tier, cls in (("supports", "etf"), ("anchors", "equity")):
        sub = run(
            po("buy", notional=120.0),
            symbol="VTI",
            asset_class=cls,
            prior_close=D("300"),
            atr=D("0"),
            bid=D("299.9"),
            ask=D("300.1"),
            last=D("300"),
            nav=D("10000"),
            tier=prot_tier,
        )
        assert isinstance(sub, PricedOrder)
        assert sub.qty == D("0.400000000")

        multi = run(
            po("buy", notional=720.0),
            symbol="VTI",
            asset_class=cls,
            prior_close=D("300"),
            atr=D("0"),
            bid=D("299.9"),
            ask=D("300.1"),
            last=D("300"),
            nav=D("10000"),
            tier=prot_tier,
        )
        assert isinstance(multi, PricedOrder)
        assert multi.qty == D("2")


def test_fractional_sell_exits_full_held_qty_on_all_tiers():
    # Existing fractional holdings (VTI 1.183097 or sub-share INTU 0.947226825) always exit 100%
    vti_exit = run(
        po("sell", notional=295.0, tw=0.0),
        symbol="VTI",
        asset_class="etf",
        prior_close=D("250"),
        atr=D("2"),
        bid=D("249.9"),
        ask=D("250.1"),
        last=D("250"),
        nav=D("9600"),
        held_qty=D("1.183097"),
        tier="supports",
    )
    assert isinstance(vti_exit, PricedOrder)
    assert vti_exit.qty == D("1.183097")

    intu_exit = run(
        po("sell", notional=250.0, tw=0.0),
        symbol="INTU",
        asset_class="equity",
        prior_close=D("272"),
        atr=D("4"),
        bid=D("271.9"),
        ask=D("272.1"),
        last=D("272"),
        nav=D("9600"),
        held_qty=D("0.947226825"),
        tier="standards",
    )
    assert isinstance(intu_exit, PricedOrder)
    assert intu_exit.qty == D("0.947226825")

    # Even a partial trim whose computed raw_qty >= fractional held_qty caps cleanly to held_qty
    intu_cap = run(
        po("sell", notional=400.0, tw=0.01),
        symbol="INTU",
        asset_class="equity",
        prior_close=D("272"),
        atr=D("4"),
        bid=D("271.9"),
        ask=D("272.1"),
        last=D("272"),
        nav=D("9600"),
        held_qty=D("1.183097"),
        tier="standards",
    )
    assert isinstance(intu_cap, PricedOrder)
    assert intu_cap.qty == D("1.183097")


def test_fractional_equities_allows_subshare_stop_bearing_buys():
    frac_cfg = CFG.model_copy(update={"fractional_equities": True})
    bkng = run(
        po("buy", notional=45.0),
        symbol="BKNG",
        asset_class="equity",
        prior_close=D("300"),
        atr=D("0"),
        bid=D("299.9"),
        ask=D("300.1"),
        last=D("300"),
        nav=D("1000"),
        tier="leaders",
        cfg=frac_cfg,
    )
    assert isinstance(bkng, PricedOrder)
    assert bkng.qty == D("0.150000000")
    assert bkng.tif == "day" and bkng.order_type == "limit"
