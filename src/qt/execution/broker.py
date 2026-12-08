"""Alpaca PAPER trading client (component doc 06 sections 6 and 8).

Paper guard: the base URL is the constant ``ALPACA_PAPER_BASE_URL`` (no parameter, no config),
the key must start with ``PK``, and :meth:`PaperBroker.verify_paper` refuses an account whose
number does not start with ``PA``. Choice: ``from_settings`` does NOT touch the network; callers
run ``verify_paper()`` once at the start of a job (``connect_checked`` = construct + verify).

Quantities and prices are sent as strings built from Decimal, never floats.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any, Literal, Protocol, runtime_checkable
from urllib.parse import quote

from qt.collect.http import HttpClient, HttpError
from qt.common.config import ALPACA_PAPER_BASE_URL, AlpacaCfg, Settings

FILL_PAGE = 100


class BrokerReject(RuntimeError):
    """A 4xx the broker will not accept on retry (bad order, insufficient funds, ...)."""

    def __init__(self, status: int, body: str | None) -> None:
        super().__init__(f"broker rejected order: HTTP {status}")
        self.status, self.body = status, body


def _iso(t: datetime) -> str:
    return t.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _ts(s: str) -> datetime:
    # Alpaca sends nanosecond fractions; fromisoformat takes at most 6 digits
    s = re.sub(r"(\.\d{6})\d+", r"\1", s.replace("Z", "+00:00"))
    return datetime.fromisoformat(s).astimezone(UTC)


@runtime_checkable
class Broker(Protocol):
    """Broker-agnostic execution interface (D-091).

    Paper mode always uses :class:`PaperBroker` (Alpaca paper). Live mode dispatches to any
    registered adapter implementing this protocol via :func:`make_broker`.
    """

    def verify_mode(self, expected: Literal["paper", "live"]) -> dict[str, Any]: ...
    def account(self) -> dict[str, Any]: ...
    def positions(self) -> list[dict[str, Any]]: ...
    def asset(self, symbol: str) -> dict[str, Any]: ...
    def open_orders(self) -> list[dict[str, Any]]: ...
    def orders(self, after: datetime | None, status: str = "all") -> list[dict[str, Any]]: ...
    def order_by_client_id(self, cid: str) -> dict[str, Any] | None: ...
    def submit(
        self, *, symbol: str, side: str, qty: Decimal, type: str, tif: str,
        limit_price: Decimal | None = None, stop_price: Decimal | None = None,
        client_order_id: str,
    ) -> dict[str, Any]: ...
    def cancel(self, order_id: str) -> None: ...
    def cancel_all(self) -> int: ...
    def cancel_all_for(self, symbol: str) -> int: ...
    def fills(self, after: datetime, page_token: str | None = None) -> list[dict[str, Any]]: ...
    def latest_quotes(self, symbols: list[str]) -> dict[str, dict[str, Any]]: ...


LiveBrokerFactory = Callable[[Settings, HttpClient], Broker]
_LIVE_BROKERS: dict[str, LiveBrokerFactory] = {}


def register_live_broker(name: str, factory: LiveBrokerFactory) -> None:
    """Register a live brokerage adapter by name (e.g. ``'ibkr'``, ``'tradier'``)."""
    if not name or name == "unconfigured":
        raise ValueError(f"invalid live broker adapter name: {name!r}")
    _LIVE_BROKERS[name] = factory


def registered_live_brokers() -> tuple[str, ...]:
    return tuple(sorted(_LIVE_BROKERS))


class PaperBroker:
    def __init__(self, http: HttpClient, cfg: AlpacaCfg, key_id: str, secret: str) -> None:
        if not key_id.startswith("PK"):
            raise ValueError("Alpaca key must be a paper key (starts with 'PK')")
        self.http, self.cfg = http, cfg
        self._h = {"APCA-API-KEY-ID": key_id, "APCA-API-SECRET-KEY": secret}

    @classmethod
    def from_settings(cls, settings: Settings, http: HttpClient) -> PaperBroker:
        s = settings.secrets
        if s.alpaca_api_key_id is None or s.alpaca_api_secret_key is None:
            raise ValueError("Alpaca keys missing")
        return cls(
            http, settings.config.collect.alpaca, s.alpaca_api_key_id.get_secret_value(),
            s.alpaca_api_secret_key.get_secret_value(),
        )  # fmt: skip

    @classmethod
    def connect_checked(cls, settings: Settings, http: HttpClient) -> PaperBroker:
        b = cls.from_settings(settings, http)
        b.verify_paper()
        return b

    # ------------------------------------------------------------ plumbing
    @staticmethod
    def _t(path: str) -> str:
        return f"{ALPACA_PAPER_BASE_URL}{path}"

    def _get(self, url: str, **params: Any) -> Any:
        return self.http.get(url, params=params, headers=self._h).json()

    # ------------------------------------------------------------ account
    def account(self) -> dict[str, Any]:
        return self._get(self._t("/v2/account"))

    def verify_mode(self, expected: str) -> dict[str, Any]:
        if expected == "live":
            raise RuntimeError("PaperBroker cannot be used for live trading")
        if expected not in ("paper", "dev"):
            raise ValueError(f"unsupported broker mode: {expected!r}")
        return self.verify_paper()

    def verify_paper(self) -> dict[str, Any]:
        acct = self.account()
        if not str(acct.get("account_number", "")).startswith("PA"):
            raise RuntimeError("refusing to trade: account_number does not start with 'PA'")
        return acct

    def positions(self) -> list[dict[str, Any]]:
        return self._get(self._t("/v2/positions"))

    def asset(self, symbol: str) -> dict[str, Any]:
        return self._get(self._t(f"/v2/assets/{quote(symbol, safe='')}"))

    # ------------------------------------------------------------ orders
    def open_orders(self) -> list[dict[str, Any]]:
        return self.orders(None, status="open")

    def orders(self, after: datetime | None, status: str = "all") -> list[dict[str, Any]]:
        q: dict[str, Any] = {"status": status, "limit": 500, "direction": "asc"}
        if after is not None:
            q["after"] = _iso(after)
        return self._get(self._t("/v2/orders"), **q)

    def order_by_client_id(self, cid: str) -> dict[str, Any] | None:
        try:
            return self._get(self._t("/v2/orders:by_client_order_id"), client_order_id=cid)
        except HttpError as e:
            if e.status == 404:
                return None
            raise

    def submit(
        self, *, symbol: str, side: str, qty: Decimal, type: str, tif: str,
        limit_price: Decimal | None = None, stop_price: Decimal | None = None,
        client_order_id: str,
    ) -> dict[str, Any]:  # fmt: skip
        if not client_order_id or len(client_order_id) > 128:
            raise ValueError("client_order_id must be 1..128 chars")
        body: dict[str, str] = {
            "symbol": symbol, "side": side, "qty": format(qty, "f"), "type": type,
            "time_in_force": tif, "client_order_id": client_order_id,
        }  # fmt: skip
        if limit_price is not None:
            body["limit_price"] = format(limit_price, "f")
        if stop_price is not None:
            body["stop_price"] = format(stop_price, "f")
        try:
            return self.http.post(self._t("/v2/orders"), json=body, headers=self._h).json()
        except HttpError as e:
            dup = e.status == 422 and "client_order_id" in (e.body or "").lower()
            lost = e.status is None or e.status >= 500
            if dup or lost:
                found = self.order_by_client_id(client_order_id)
                if found is not None:
                    return found
            if lost:
                raise
            if e.status is not None and 400 <= e.status < 500:
                raise BrokerReject(e.status, e.body) from e
            raise

    def cancel(self, order_id: str) -> None:
        """Cancel one order; 404/422 (already final or unknown) is a no-op."""
        try:
            self.http.delete(self._t(f"/v2/orders/{order_id}"), headers=self._h)
        except HttpError as e:
            if e.status not in (404, 422):
                raise

    def cancel_all(self) -> int:
        n = 0
        for o in self.open_orders():
            self.cancel(str(o["id"]))
            n += 1
        return n

    def cancel_all_for(self, symbol: str) -> int:
        n = 0
        for o in self.open_orders():
            if o.get("symbol") == symbol:
                self.cancel(o["id"])
                n += 1
        return n

    # ------------------------------------------------------------ fills
    def fills(self, after: datetime, page_token: str | None = None) -> list[dict[str, Any]]:
        """All FILL activities after ``after`` (ascending), paging until a short page."""
        out: list[dict[str, Any]] = []
        while True:
            q: dict[str, Any] = {"after": _iso(after), "direction": "asc", "page_size": FILL_PAGE}
            if page_token:
                q["page_token"] = page_token
            page = self._get(self._t("/v2/account/activities/FILL"), **q)
            out += page
            if len(page) < FILL_PAGE:
                return out
            page_token = page[-1]["id"]

    # ------------------------------------------------------------ quotes
    def latest_quotes(self, symbols: list[str]) -> dict[str, dict[str, Any]]:
        stocks = [s for s in symbols if "/" not in s]
        crypto = [s for s in symbols if "/" in s]
        raw: dict[str, Any] = {}
        if stocks:
            j = self._get(
                f"{self.cfg.data_url}/v2/stocks/quotes/latest",
                symbols=",".join(stocks), feed=self.cfg.quote_feed,
            )  # fmt: skip
            raw |= j.get("quotes") or {}
        if crypto:
            j = self._get(
                f"{self.cfg.data_url}/v1beta3/crypto/us/latest/quotes", symbols=",".join(crypto)
            )
            raw |= j.get("quotes") or {}
        return {
            s: {"bid": Decimal(str(q["bp"])), "ask": Decimal(str(q["ap"])), "t": _ts(q["t"])}
            for s, q in raw.items()
        }
