"""In-memory stand-in for PaperBroker (same public methods) for executor tests."""

from __future__ import annotations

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
            "id": f"ord-{self._n}", "client_order_id": client_order_id, "symbol": symbol,
            "side": side, "qty": format(qty, "f"), "type": type, "time_in_force": tif,
            "limit_price": None if limit_price is None else format(limit_price, "f"),
            "stop_price": None if stop_price is None else format(stop_price, "f"),
            "status": "accepted", "submitted_at": datetime.now(UTC).isoformat(),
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
