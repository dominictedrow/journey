"""Tests for live fill-rate fixes:
1. Anchor Market Transformer & fallback ref_price to live mid_last on crypto & overnight gaps.
2. Protected held positions (no broker stop: crypto_core, anchors, defensive) are never
   canceled by arm_stops' entry_max_open_min timeout; stop-bearing held positions still
   cancel after entry_max_open_min (60m) and use held_add_target_quantile (0.85) on buys.
"""

from __future__ import annotations

from datetime import timedelta
from decimal import Decimal

import pytest
from tests.test_exec_jobs import NOSLEEP, PLACE, Env, alerted  # noqa: F401

from qt.execution import cycle
from qt.models.market_transformer import job as mt_job


@pytest.fixture
def env(settings, db, db_conn):
    return Env(settings, db, db_conn)


@pytest.mark.db
def test_arm_stops_spares_protected_core_buys_but_cancels_stop_bearing_adds(env, alerted):  # noqa: F811
    env.asset("BTC/USD", "crypto", bid="100", ask="100.1")
    env.broker.assets["BTC/USD"] = {"symbol": "BTC/USD", "price_increment": "0.01"}
    env.asset("VTI", "etf", bid="200", ask="200.1")
    env.asset("AAA", "equity", bid="100", ask="100.1")

    # Protected positions (no broker stop): crypto_core + anchors
    env.hold("BTC/USD", "crypto_core", qty="1", entry=100.0, atr=5.0, cls="crypto")
    env.hold("VTI", "anchors", qty="5", entry=200.0, atr=2.0, cls="etf")
    # Stop-bearing position: standards
    env.hold("AAA", "standards", qty="10", entry=100.0, atr=2.0, cls="equity")

    submitted = (PLACE - timedelta(minutes=75)).isoformat()  # older than entry_max_open_min=60
    for sym, tif, lp, cid in (
        ("BTC/USD", "gtc", Decimal("99"), "qt-1-entry-0"),
        ("VTI", "day", Decimal("199"), "qt-2-entry-0"),
        ("AAA", "day", Decimal("99"), "qt-3-entry-0"),
    ):
        o = env.broker.submit(
            symbol=sym, side="buy", qty=Decimal("1"), type="limit",
            tif=tif, limit_price=lp, client_order_id=cid,
        )
        o["submitted_at"] = submitted

    assert env.run(cycle.exec_fills, PLACE) == "ok"
    by_cid = {o["client_order_id"]: o["status"] for o in env.broker.order_list}
    # Protected core buys stay open (not canceled for a non-existent stop)
    assert by_cid["qt-1-entry-0"] == "accepted"
    assert by_cid["qt-2-entry-0"] == "accepted"
    # Stop-bearing add is canceled after entry_max_open_min and its stop is re-armed
    assert by_cid["qt-3-entry-0"] == "canceled"
    aaa_stops = [
        o for o in env.broker.open_orders()
        if o["symbol"] == "AAA" and o["type"] == "stop"
    ]
    assert len(aaa_stops) == 1


@pytest.mark.db
def test_exec_place_anchors_mt_ref_price_and_uses_held_add_quantile(env, alerted, monkeypatch):  # noqa: F811
    env.asset("BTC/USD", "crypto", bid="102.9", ask="103.1")  # +3% vs prior_close 100
    env.broker.assets["BTC/USD"] = {
        "symbol": "BTC/USD", "price_increment": "0.01", "min_trade_increment": "0.0001",
    }
    env.asset("GAP", "equity", bid="101.9", ask="102.1")  # +2% gap-up vs prior_close 100
    env.asset("HLD", "equity", bid="99.9", ask="100.1")  # stop-bearing held add

    env.hold("BTC/USD", "crypto_core", qty="1", entry=100.0, atr=5.0, cls="crypto")
    env.hold("HLD", "standards", qty="10", entry=100.0, atr=2.0, cls="equity")
    env.marks(**{"BTC/USD": (100.0, 5.0), "GAP": (100.0, 2.0), "HLD": (100.0, 2.0)})

    env.propose("BTC/USD", "buy", "1000")
    env.propose("GAP", "buy", "1000")
    env.propose("HLD", "buy", "1000")

    calls: list[dict] = []

    def fake_mt(conn, settings, asset_id, side, ref_price, **kw):
        calls.append({
            "asset_id": asset_id,
            "side": side,
            "ref_price": ref_price,
            "asset_class": kw.get("asset_class"),
            "target_quantile": kw.get("target_quantile"),
        })
        return ref_price * 0.995

    monkeypatch.setattr(mt_job, "limit_price_for_order", fake_mt)
    assert env.run(cycle.exec_place, PLACE, sleep=NOSLEEP) == "ok"

    by_id = {c["asset_id"]: c for c in calls}
    btc_call = by_id[env.ids["BTC/USD"]]
    gap_call = by_id[env.ids["GAP"]]
    hld_call = by_id[env.ids["HLD"]]

    # Crypto & gap-up equity anchor to live mid_last
    assert btc_call["ref_price"] == pytest.approx(103.0)
    assert gap_call["ref_price"] == pytest.approx(102.0)
    assert hld_call["ref_price"] == pytest.approx(100.0)

    # Only stop-bearing held add (HLD) overrides target_quantile to 0.85
    assert btc_call["target_quantile"] is None
    assert gap_call["target_quantile"] is None
    assert hld_call["target_quantile"] == pytest.approx(
        env.settings.config.execution.held_add_target_quantile
    )
    assert env.settings.config.execution.held_add_target_quantile == pytest.approx(0.85)
    assert env.settings.config.execution.entry_max_open_min == 60
