"""One simulated XNYS day end to end (06_executor.md section 11, item 9).

Mon 2026-03-02 18:30 rules -> Tue 2026-03-03 09:00 preopen -> 09:45 place -> 10:30 fills ->
15:30 sweep -> 15:45 sweep fill. FakeBroker + the throwaway test DB; the rules run is replaced by
what it writes (one engine_state row with marks, proposed_orders via write_proposals).
"""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal

import pytest
from tests.test_exec_jobs import NOSLEEP, SESSION, Env

from qt.common import alerts
from qt.execution import cycle
from qt.rules.reasons import Reason
from qt.rules.types import CycleResult, ProposedOrder

T_PRE = datetime(2026, 3, 3, 14, 0, tzinfo=UTC)  # 09:00 ET
T_PLACE = datetime(2026, 3, 3, 14, 45, tzinfo=UTC)  # 09:45
T_FILL = datetime(2026, 3, 3, 15, 30, tzinfo=UTC)  # 10:30
T_SWEEP = datetime(2026, 3, 3, 20, 30, tzinfo=UTC)  # 15:30
T_LATE = datetime(2026, 3, 3, 20, 45, tzinfo=UTC)  # 15:45
T_LATE2 = datetime(2026, 3, 3, 20, 50, tzinfo=UTC)  # 15:50


@pytest.fixture
def env(settings, db, db_conn):
    return Env(settings, db, db_conn)


@pytest.fixture
def alerted(monkeypatch):
    got = []
    monkeypatch.setattr(alerts, "alert", lambda sev, ev, t, b="": got.append((sev, ev)) or True)
    monkeypatch.setattr(cycle, "_ALERTED", set())
    return got


def _live_stops(env, sym=None):
    return [o for o in env.broker.open_orders()
            if o["type"] in ("stop", "stop_limit") and o["client_order_id"].startswith("qt-")
            and (sym is None or o["symbol"] == sym)]  # fmt: skip


@pytest.mark.db
def test_simulated_day(env, alerted):
    b, q = env.broker, env.q
    ts = lambda h, m: datetime(2026, 3, 3, h, m, tzinfo=UTC)  # noqa: E731
    for t, cls, bid, ask in (
        ("HLD", "equity", "99.9", "100.1"),
        ("PRO", "etf", "500", "500.1"),
        ("NEW", "equity", "49.9", "50.1"),
        ("BTC/USD", "crypto", "100", "100.1"),
    ):
        env.asset(t, cls, bid=bid, ask=ask)
    b.assets["BTC/USD"] = {"symbol": "BTC/USD", "price_increment": "0.01",
                           "min_trade_increment": "0.0001"}  # fmt: skip
    hld = env.hold("HLD", "standards", qty="100", entry=100.0, atr=2.0)
    pro = env.hold("PRO", "anchors", qty="20", entry=500.0, atr=5.0, cls="etf")
    new, btc = env.ids["NEW"], env.ids["BTC/USD"]

    # ---- 18:30 Mon rules (what run_rules_daily writes)
    env.marks(HLD=(100.0, 2.0), PRO=(500.0, 5.0), NEW=(50.0, 1.0), **{"BTC/USD": (100.0, 5.0)})
    orders = [
        ProposedOrder(hld, "HLD", "sell", 0.10, 0.05, 5000.0, Reason.REBAL_SIZING, 4),
        ProposedOrder(new, "NEW", "buy", 0.0, 0.03, 3000.0, Reason.ENTRY_TIER, 5),
        ProposedOrder(btc, "BTC/USD", "buy", 0.0, 0.02, 2000.0, Reason.ENTRY_CORE, 5),
    ]  # fmt: skip
    res = CycleResult(
        orders,
        [],
        None,
        None,
        None,
        {},
        {"tiers": {hld: "standards", new: "satellites", btc: "crypto_risk"}},
    )
    assert cycle.write_proposals(env.conn, "rules-run", res) == 3
    env.conn.commit()

    # ---- 09:00 preopen: one DAY stop for HLD, none for the protected PRO
    assert env.run(cycle.exec_preopen, T_PRE) == "ok"
    (stop,) = _live_stops(env)
    assert (stop["symbol"], stop["time_in_force"], stop["stop_price"], stop["type"]) == (
        "HLD", "day", "95.00", "stop")  # fmt: skip
    assert _live_stops(env, "PRO") == []

    # ---- 09:45 place: sells first, HLD stop cancelled before its sell
    assert env.run(cycle.exec_place, T_PLACE, sleep=NOSLEEP) == "ok"
    assert stop["status"] == "canceled"
    placed = [o for o in b.order_list if not o["client_order_id"].startswith("qt-stop-")]
    keep = 100 - Decimal(placed[0]["qty"])  # D-067: the shares the trim isn't selling keep a stop
    (hs,) = _live_stops(env, "HLD")
    assert (Decimal(hs["qty"]), hs["stop_price"]) == (keep, "95.00")
    assert [o["side"] for o in placed] == ["sell", "buy", "buy"]
    sell, nb, cb = placed
    pids = dict(q("SELECT asset_id, proposed_id FROM proposed_orders"))
    assert (sell["client_order_id"], nb["client_order_id"], cb["client_order_id"]) == (
        f"qt-{pids[hld]}-exit-0",
        f"qt-{pids[new]}-entry-0",
        f"qt-{pids[btc]}-entry-0",
    )
    assert (sell["type"], sell["time_in_force"], Decimal(sell["limit_price"]) > 100) == (
        "limit", "day", True)  # fmt: skip
    assert (nb["time_in_force"], Decimal(nb["limit_price"]) < 50) == ("day", True)
    assert (cb["time_in_force"], Decimal(cb["limit_price"]) < 100) == ("gtc", True)
    assert 0 < Decimal(sell["qty"]) < 100  # a trim, not a full exit
    rows = q("SELECT kind, status, order_type, tif FROM orders WHERE kind <> 'stop' "
             "ORDER BY order_id")  # fmt: skip
    assert rows == [("exit", "accepted", "limit", "day"), ("entry", "accepted", "limit", "day"),
                    ("entry", "accepted", "limit", "gtc")]  # fmt: skip
    assert {s for (s,) in q("SELECT status FROM proposed_orders")} == {"submitted"}
    assert q("SELECT count(*) FROM orders WHERE proposed_id IS NOT NULL") == [(3,)]

    # ---- 10:30 fills: NEW whole, BTC whole, HLD sell half
    half = Decimal(sell["qty"]) // 2
    b.fill(sell["id"], half, "100.60", ts=ts(15, 20))
    b.fill(nb["id"], nb["qty"], "49.70", ts=ts(15, 21))
    b.fill(cb["id"], cb["qty"], "99.50", ts=ts(15, 22))
    assert env.run(cycle.exec_fills, T_FILL) == "ok"
    assert q("SELECT count(*) FROM fills") == [(3,)]
    pos = {r[0]: r[1:] for r in q("SELECT asset_id, tier, qty, entry_price FROM positions")}
    assert pos[new] == ("satellites", Decimal(nb["qty"]), Decimal("49.70"))
    assert pos[btc] == ("crypto_risk", Decimal(cb["qty"]), Decimal("99.50"))
    assert pos[hld][:2] == ("standards", 100 - half) and pos[pro][0] == "anchors"
    st = dict(q("SELECT client_order_id, status FROM orders WHERE kind <> 'stop'"))
    assert (st[nb["client_order_id"]], st[cb["client_order_id"]], st[sell["client_order_id"]]) == (
        "filled", "filled", "partially_filled")  # fmt: skip
    (ns,) = _live_stops(env, "NEW")
    assert (ns["type"], ns["time_in_force"], ns["stop_price"]) == ("stop", "day", "47.70")
    (bs,) = _live_stops(env, "BTC/USD")
    assert (bs["type"], bs["time_in_force"], bs["stop_price"]) == ("stop_limit", "gtc", "84.50")
    (hs,) = _live_stops(env, "HLD")  # the partially filled sell owns only what it still sells
    assert (Decimal(hs["qty"]), hs["stop_price"]) == (keep, "95.00")

    # ---- 15:30 sweep: the unfilled remainder becomes a marketable sweep limit
    b.quotes["HLD"] = {"bid": Decimal("99.9"), "ask": Decimal("100.1")}
    assert env.run(cycle.exec_sweep, T_SWEEP, sleep=NOSLEEP) == "ok"
    assert sell["status"] == "canceled"
    sw = b.order_by_client_id(f"qt-{pids[hld]}-sweep-0")
    left = Decimal(sell["qty"]) - half
    assert (sw["side"], Decimal(sw["qty"]), sw["type"], sw["time_in_force"]) == (
        "sell", left, "limit", "day")  # fmt: skip
    assert Decimal(sw["limit_price"]) < Decimal("99.9")
    (hs,) = _live_stops(env, "HLD")
    assert Decimal(hs["qty"]) == keep == 100 - half - left
    assert len(_live_stops(env)) == 3  # NEW and BTC keep theirs

    # ---- sweep order fills; the remaining position gets its stop back
    b.fill(sw["id"], left, "99.80", ts=ts(20, 40))
    assert env.run(cycle.exec_fills, T_LATE) == "ok"
    (hs,) = _live_stops(env, "HLD")
    assert (hs["type"], Decimal(hs["qty"]), hs["stop_price"]) == (
        "stop", 100 - half - left, "95.00")  # fmt: skip
    assert env.run(cycle.exec_sweep, T_LATE2, sleep=NOSLEEP) == "ok"  # idempotent re-run
    assert len(_live_stops(env, "HLD")) == 1

    # ---- portfolio_daily
    ((d, nav, cash, sleeves),) = q("SELECT date, nav, cash, sleeve_weights FROM portfolio_daily")
    assert (d, nav, cash) == (SESSION, Decimal("100000"), Decimal("100000"))
    assert set(sleeves) == {"standards", "anchors", "satellites", "crypto_risk"}
    assert all(w > 0 for w in sleeves.values())

    # ---- the whole book
    dbq = {r[0]: r[1] for r in q("SELECT ticker, qty FROM positions")}
    bq = {p["symbol"].replace("/", ""): Decimal(p["qty"]) for p in b.positions()}
    assert {k.replace("/", ""): v for k, v in dbq.items()} == bq
    assert q(
        "SELECT count(*) FROM fills f LEFT JOIN orders o USING (order_id) WHERE o.order_id IS NULL"
    ) == [(0,)]
    assert q("SELECT count(*) FROM fills") == [(4,)]
    assert q("SELECT count(*) FROM risk_events WHERE type = 'reconcile_diff'") == [(0,)]
    live = _live_stops(env)
    assert sorted(o["symbol"] for o in live) == ["BTC/USD", "HLD", "NEW"]  # PRO is protected
    assert alerted == []
