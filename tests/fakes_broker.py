"""In-memory stand-in for PaperBroker (same public methods) for executor tests."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from qt.execution.broker import BrokerReject


class FakeBroker:
    def __init__(self, equity: str = "100000", account_number: str = "PA0000001") -> None:
        self.account_number = account_number
        self.equity = equity
        self.position_list: list[dict[str, Any]] = []
        self.order_list: list[dict[str, Any]] = []
        self.fill_list: list[dict[str, Any]] = []
        self.quotes: dict[str, dict[str, Any]] = {}
        self.assets: dict[str, dict[str, Any]] = {}
        self.reject_next: BrokerReject | None = None
        self._n = 0

    def account(self) -> dict[str, Any]:
        return {"account_number": self.account_number, "equity": self.equity, "cash": self.equity}

    def verify_paper(self) -> dict[str, Any]:
        if not self.account_number.startswith("PA"):
            raise RuntimeError("refusing to trade: account_number does not start with 'PA'")
        return self.account()

    def positions(self) -> list[dict[str, Any]]:
        return list(self.position_list)

    def open_orders(self) -> list[dict[str, Any]]:
        live = ("new", "accepted", "partially_filled")
        return [o for o in self.order_list if o["status"] in live]

    def orders(self, after: datetime | None, status: str = "all") -> list[dict[str, Any]]:
        if status == "open":
            return self.open_orders()
        return list(self.order_list)

    def order_by_client_id(self, cid: str) -> dict[str, Any] | None:
        return next((o for o in self.order_list if o["client_order_id"] == cid), None)

    def submit(
        self, *, symbol: str, side: str, qty: Decimal, type: str, tif: str,
        limit_price: Decimal | None = None, stop_price: Decimal | None = None,
        client_order_id: str,
    ) -> dict[str, Any]:  # fmt: skip
        if self.reject_next is not None:
            e, self.reject_next = self.reject_next, None
            raise e
        if (dup := self.order_by_client_id(client_order_id)) is not None:
            return dup
        self._n += 1
        o = {
            "id": str(uuid.UUID(int=self._n)), "client_order_id": client_order_id, "symbol": symbol,
            "side": side, "qty": format(qty, "f"), "type": type, "time_in_force": tif,
            "limit_price": None if limit_price is None else format(limit_price, "f"),
            "stop_price": None if stop_price is None else format(stop_price, "f"),
            "status": "accepted", "submitted_at": datetime.now(UTC).isoformat(),
            "filled_qty": "0", "filled_avg_price": None, "filled_at": None,
        }  # fmt: skip
        self.order_list.append(o)
        return o

    def cancel(self, order_id: str) -> None:
        for o in self.order_list:
            if o["id"] == order_id and o["status"] in ("new", "accepted", "partially_filled"):
                o["status"] = "canceled"

    def cancel_all_for(self, symbol: str) -> int:
        live = [o for o in self.open_orders() if o["symbol"] == symbol]
        for o in live:
            self.cancel(o["id"])
        return len(live)

    def fills(self, after: datetime, page_token: str | None = None) -> list[dict[str, Any]]:
        return list(self.fill_list)

    def latest_quotes(self, symbols: list[str]) -> dict[str, dict[str, Any]]:
        return {s: self.quotes[s] for s in symbols if s in self.quotes}

    def asset(self, symbol: str) -> dict[str, Any]:
        return self.assets.get(symbol, {"symbol": symbol, "tradable": True})

    def fill(self, order_id: str, qty, price, ts: datetime | None = None) -> dict[str, Any]:
        """Test helper: fill ``qty`` of an order at ``price``; books the activity, the order's
        cumulative fill fields and the position (Alpaca shapes)."""
        o = next(x for x in self.order_list if x["id"] == order_id)
        qty, price = Decimal(str(qty)), Decimal(str(price))
        ts = ts or datetime.now(UTC)
        done = Decimal(o["filled_qty"])
        avg = Decimal(o["filled_avg_price"] or 0)
        tot = done + qty
        o["filled_avg_price"] = format((avg * done + price * qty) / tot, "f")
        o["filled_qty"] = format(tot, "f")
        o["filled_at"] = ts.isoformat()
        o["status"] = "filled" if tot >= Decimal(o["qty"]) else "partially_filled"
        act = {"id": f"{ts:%Y%m%d%H%M%S%f}-{len(self.fill_list)}", "order_id": order_id,
               "symbol": o["symbol"], "side": o["side"], "qty": format(qty, "f"),
               "price": format(price, "f"), "transaction_time": ts.isoformat()}  # fmt: skip
        self.fill_list.append(act)
        sgn = 1 if o["side"] == "buy" else -1
        bp = next((p for p in self.position_list if p["symbol"] == o["symbol"]), None)
        held = Decimal(bp["qty"]) if bp else Decimal(0)
        new = held + sgn * qty
        if bp is None:
            bp = {"symbol": o["symbol"], "avg_entry_price": format(price, "f")}
            self.position_list.append(bp)
        elif sgn > 0:
            old = Decimal(bp["avg_entry_price"])
            bp["avg_entry_price"] = format((old * held + price * qty) / new, "f")
        if new == 0:
            self.position_list.remove(bp)
        else:
            bp["qty"] = format(new, "f")
            bp["market_value"] = format(new * price, "f")
        return act
