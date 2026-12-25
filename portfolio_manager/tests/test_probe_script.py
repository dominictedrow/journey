"""scripts/probe_alpaca_orders.py on FakeBroker: the Mon market -> Tue preopen -> cleanup flow
touches only probe- orders and leaves nothing behind."""

import importlib.util
from decimal import Decimal

from tests.fakes_broker import FakeBroker

from qt.common.paths import REPO_ROOT

_spec = importlib.util.spec_from_file_location(
    "probe_alpaca_orders", REPO_ROOT / "scripts" / "probe_alpaca_orders.py"
)
probe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(probe)


class Cal:
    def is_open_at(self, now):
        return False


def test_market_preopen_cleanup_flow(tmp_path, monkeypatch):
    b = FakeBroker()
    b.quotes = {"SPY": {"bid": Decimal("600"), "ask": Decimal("600.10")},
                "BTC/USD": {"bid": Decimal("90000"), "ask": Decimal("90010")}}  # fmt: skip
    b.position_list.append({"symbol": "QQQ", "qty": "3", "avg_entry_price": "500"})  # not ours

    def fill_markets(_):  # the "market" fills market orders while the script waits
        for o in b.open_orders():
            if o["type"] == "market":
                b.fill(o["id"], o["qty"], "600.05" if o["symbol"] == "SPY" else "90005")

    monkeypatch.setattr(probe, "raw_order", lambda bk, body: bk.submit(
        symbol=body["symbol"], side=body["side"], qty=Decimal(body["qty"]), type=body["type"],
        tif=body["time_in_force"], limit_price=Decimal(body["limit_price"]),
        client_order_id=body["client_order_id"]))  # fmt: skip
    state: dict = {}
    for mode in ("market", "preopen", "cleanup"):
        p = probe.Probe(b, sleep=fill_markets, stamp=mode)
        if mode == "market":
            probe.run_market(p, state)
        elif mode == "preopen":
            probe.run_preopen(p, state, Cal())
        else:
            probe.run_cleanup(p, state)
        probe.write_report(p, mode, tmp_path / "r.md")
        if mode == "market":  # only the $5 SPY for Tue is left, BTC flattened
            assert Decimal(state["spy_qty"]) > 0 and b.open_orders() == []
            assert {x["symbol"] for x in b.position_list} == {"QQQ", "SPY"}
        if mode == "preopen":
            (st,) = b.open_orders()
            assert (st["type"], st["time_in_force"], st["side"]) == ("stop", "day", "sell")

    assert all(o["client_order_id"].startswith("probe-") for o in b.order_list)
    assert b.position_list == [{"symbol": "QQQ", "qty": "3", "avg_entry_price": "500"}]
    assert b.open_orders() == [] and state["spy_qty"] == "0"
    txt = (tmp_path / "r.md").read_text(encoding="utf-8")
    assert txt.count("## `") == 3 and "fractional DAY stop sell (market hours)" in txt
    assert "CRASH" not in txt and "| NO " not in txt and "| NO (" not in txt
