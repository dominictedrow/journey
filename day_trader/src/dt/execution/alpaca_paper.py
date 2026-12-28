"""Hard paper-locked Alpaca 1x SPY / SH paper execution router for $1,000 day_trader accounts."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from decimal import ROUND_DOWN, ROUND_UP, Decimal
from typing import Any, Protocol, runtime_checkable
from urllib.parse import quote

import httpx

from dt.common.config import ALPACA_PAPER_BASE_URL, EXECUTION_MODE_LOCKED
from dt.common.schemas import OrderMode, OrderTicket


def _verify_paper_guard(alpaca_url: str, api_key_id: str, account_id: str | None = None) -> None:
    if alpaca_url != ALPACA_PAPER_BASE_URL:
        raise PermissionError(f"Live URL forbidden: must equal {ALPACA_PAPER_BASE_URL!r}")
    if not api_key_id or not api_key_id.startswith("PK"):
        raise PermissionError("Live key forbidden: Alpaca API key ID must start with 'PK'")
    if account_id is not None and not account_id.startswith("PA"):
        raise PermissionError("Live account forbidden: Alpaca account ID must start with 'PA'")


@dataclass(frozen=True)
class BrokerRouteOutcome:
    """Summary of real Alpaca PAPER order synchronization for one CBF-approved ticket."""

    broker_symbol: str | None
    broker_order_id: str | None
    client_order_id: str | None
    submitted_side: str | None
    submitted_qty: Decimal | None
    action: str


@runtime_checkable
class AlpacaPaperOrderPort(Protocol):
    """Port interface for Alpaca paper routing (real HTTP client or deterministic test double)."""

    def sync_target_ticket(
        self,
        ticket: OrderTicket,
        *,
        target_signed_units: int,
        unit_shares: float,
        market_price: float,
        tick_size: float,
        inverse_etf_symbol: str = "SH",
        inverse_etf_price: float | None = None,
    ) -> BrokerRouteOutcome: ...


def _fmt_dec(val: Decimal) -> str:
    return format(val.normalize(), "f") if val != 0 else "0"


def _round_tick(price: float, side: str) -> Decimal:
    raw = Decimal(str(max(0.01, price)))
    mode = ROUND_DOWN if side == "buy" else ROUND_UP
    return (raw / Decimal("0.01")).to_integral_value(rounding=mode) * Decimal("0.01")


def _round_shares(shares: Decimal) -> Decimal:
    if shares <= 0:
        return Decimal("0")
    return shares.quantize(Decimal("0.000000001"), rounding=ROUND_DOWN)


def _make_cid(symbol: str, side: str, ts_iso: str, qty: Decimal, mode_name: str) -> str:
    digest = hashlib.sha256(
        f"dt|{symbol}|{side}|{ts_iso}|{_fmt_dec(qty)}|{mode_name}".encode()
    ).hexdigest()[:12]
    return f"dt-{symbol.lower()}-{side}-{digest}"


class AlpacaPaperExecutionClient:
    """Routes 1x SPY (and SH 1x inverse ETF when shorting is disabled at $1k) on Alpaca PAPER."""

    def __init__(
        self,
        api_key_id: str,
        api_secret_key: str,
        *,
        base_url: str = ALPACA_PAPER_BASE_URL,
        http_client: httpx.Client | None = None,
        timeout_s: float = 10.0,
    ) -> None:
        _verify_paper_guard(base_url, api_key_id)
        if not api_secret_key or not api_secret_key.strip():
            raise ValueError("Alpaca paper API secret key is missing")
        self.base_url = ALPACA_PAPER_BASE_URL
        self._api_key_id = api_key_id
        self._headers = {
            "APCA-API-KEY-ID": api_key_id,
            "APCA-API-SECRET-KEY": api_secret_key.strip(),
        }
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(timeout=timeout_s, follow_redirects=False)
        self._verified_account_id: str | None = None

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def verify_paper_account(self) -> dict[str, Any]:
        _verify_paper_guard(self.base_url, self._api_key_id, self._verified_account_id)
        resp = self._client.get(f"{self.base_url}/v2/account", headers=self._headers)
        resp.raise_for_status()
        acct = dict(resp.json())
        acct_num = str(acct.get("account_number") or "")
        _verify_paper_guard(self.base_url, self._api_key_id, acct_num)
        self._verified_account_id = acct_num
        return acct

    def _positions_map(self) -> dict[str, Decimal]:
        resp = self._client.get(f"{self.base_url}/v2/positions", headers=self._headers)
        resp.raise_for_status()
        out: dict[str, Decimal] = {}
        for row in resp.json():
            sym = str(row.get("symbol") or "").upper()
            qty = Decimal(str(row.get("qty") or "0"))
            if sym and qty != 0:
                out[sym] = qty
        return out

    def _cancel_open_for_symbols(self, symbols: set[str]) -> None:
        resp = self._client.get(
            f"{self.base_url}/v2/orders",
            params={"status": "open", "limit": 100},
            headers=self._headers,
        )
        resp.raise_for_status()
        for o in resp.json():
            if str(o.get("symbol") or "").upper() in symbols and o.get("id"):
                oid = quote(str(o["id"]), safe="")
                self._client.delete(f"{self.base_url}/v2/orders/{oid}", headers=self._headers)

    def _latest_mid(self, symbol: str, fallback: float) -> float:
        resp = self._client.get(
            "https://data.alpaca.markets/v2/stocks/quotes/latest",
            params={"symbols": symbol, "feed": "iex"},
            headers=self._headers,
        )
        if resp.status_code == 200:
            q = (resp.json().get("quotes") or {}).get(symbol) or {}
            bp, ap = float(q.get("bp") or 0.0), float(q.get("ap") or 0.0)
            if bp > 0 and ap >= bp:
                return 0.5 * (bp + ap)
        return fallback

    def _submit_day_order(
        self,
        *,
        symbol: str,
        side: str,
        qty: Decimal,
        order_type: str,
        limit_price: Decimal | None,
        cid: str,
    ) -> dict[str, Any]:
        _verify_paper_guard(self.base_url, self._api_key_id, self._verified_account_id)
        payload: dict[str, Any] = {
            "symbol": symbol,
            "qty": _fmt_dec(qty),
            "side": side,
            "type": order_type,
            "time_in_force": "day",
            "client_order_id": cid,
        }
        if order_type == "limit" and limit_price is not None:
            payload["limit_price"] = _fmt_dec(limit_price)
        resp = self._client.post(f"{self.base_url}/v2/orders", json=payload, headers=self._headers)
        resp.raise_for_status()
        return dict(resp.json())

    def sync_target_ticket(
        self,
        ticket: OrderTicket,
        *,
        target_signed_units: int,
        unit_shares: float,
        market_price: float,
        tick_size: float,
        inverse_etf_symbol: str = "SH",
        inverse_etf_price: float | None = None,
    ) -> BrokerRouteOutcome:
        """Synchronize ``PA3A19...`` SPY / SH fractional DAY holdings to ``target_signed_units``."""
        assert EXECUTION_MODE_LOCKED == "PAPER_SIM_ONLY"
        acct = self.verify_paper_account()
        ts_iso = ticket.decision_ts_utc.isoformat()

        if ticket.mode == OrderMode.HOLD:
            return BrokerRouteOutcome(None, None, None, None, None, "hold_noop")

        long_sym = "SPY"
        inv_sym = inverse_etf_symbol.strip().upper() or "SH"
        self._cancel_open_for_symbols({long_sym, inv_sym})
        pos = self._positions_map()
        held_spy = pos.get(long_sym, Decimal("0"))
        held_inv = pos.get(inv_sym, Decimal("0"))

        # 1. FLATTEN or zero target -> close any open SPY or SH positions
        if ticket.mode == OrderMode.FLATTEN or target_signed_units == 0:
            last_oid: str | None = None
            last_sym: str | None = None
            last_cid: str | None = None
            last_qty: Decimal | None = None
            for sym, h_qty in ((long_sym, held_spy), (inv_sym, held_inv)):
                if h_qty != 0:
                    side = "sell" if h_qty > 0 else "buy"
                    q_abs = abs(h_qty)
                    cid = _make_cid(sym, side, ts_iso, q_abs, "flatten")
                    o = self._submit_day_order(
                        symbol=sym,
                        side=side,
                        qty=q_abs,
                        order_type="market",
                        limit_price=None,
                        cid=cid,
                    )
                    last_oid, last_sym, last_cid, last_qty = (
                        str(o.get("id") or ""),
                        sym,
                        cid,
                        q_abs,
                    )
            return BrokerRouteOutcome(
                last_sym,
                last_oid,
                last_cid,
                "sell" if last_sym else None,
                last_qty,
                "flattened" if last_sym else "already_flat",
            )

        equity = float(acct.get("equity") or 0.0)
        can_short_spy = bool(acct.get("shorting_enabled")) and equity >= 2000.0
        is_passive = ticket.mode in (OrderMode.PASSIVE_LONG, OrderMode.PASSIVE_SHORT)

        # 2. Bullish target (+1..+5 units -> long fractional SPY)
        if target_signed_units > 0:
            if held_inv > 0:
                cid_close = _make_cid(inv_sym, "sell", ts_iso, held_inv, "flip_close_inv")
                self._submit_day_order(
                    symbol=inv_sym,
                    side="sell",
                    qty=held_inv,
                    order_type="market",
                    limit_price=None,
                    cid=cid_close,
                )
            want_spy = _round_shares(Decimal(str(target_signed_units)) * Decimal(str(unit_shares)))
            delta = want_spy - held_spy
            if abs(delta) * Decimal(str(market_price)) < Decimal("1.00"):
                return BrokerRouteOutcome(long_sym, None, None, None, None, "delta_below_1_usd")
            side = "buy" if delta > 0 else "sell"
            q_abs = _round_shares(abs(delta))
            off = ticket.limit_offset_ticks * tick_size if is_passive else 0.0
            lim = _round_tick(market_price - off if side == "buy" else market_price + off, side)
            otype = "limit" if is_passive else "market"
            cid = _make_cid(long_sym, side, ts_iso, q_abs, ticket.mode.name)
            o = self._submit_day_order(
                symbol=long_sym,
                side=side,
                qty=q_abs,
                order_type=otype,
                limit_price=lim if otype == "limit" else None,
                cid=cid,
            )
            return BrokerRouteOutcome(
                long_sym, str(o.get("id") or ""), cid, side, q_abs, "routed_spy"
            )

        # 3. Bearish target (-1..-5 units): on <$2k cash accounts, buy fractional SH (1x inverse)
        if not can_short_spy:
            if held_spy > 0:
                cid_close = _make_cid(long_sym, "sell", ts_iso, held_spy, "flip_close_spy")
                self._submit_day_order(
                    symbol=long_sym,
                    side="sell",
                    qty=held_spy,
                    order_type="market",
                    limit_price=None,
                    cid=cid_close,
                )
            sh_px = (
                inverse_etf_price
                if (inverse_etf_price and inverse_etf_price > 0)
                else self._latest_mid(inv_sym, 11.50)
            )
            target_notional = Decimal(str(abs(target_signed_units) * unit_shares * market_price))
            want_inv = _round_shares(target_notional / Decimal(str(max(0.01, sh_px))))
            delta_inv = want_inv - held_inv
            if abs(delta_inv) * Decimal(str(sh_px)) < Decimal("1.00"):
                return BrokerRouteOutcome(inv_sym, None, None, None, None, "delta_below_1_usd")
            side = "buy" if delta_inv > 0 else "sell"
            q_abs = _round_shares(abs(delta_inv))
            off = ticket.limit_offset_ticks * 0.01 if is_passive else 0.0
            lim = _round_tick(sh_px - off if side == "buy" else sh_px + off, side)
            otype = "limit" if is_passive else "market"
            cid = _make_cid(inv_sym, side, ts_iso, q_abs, ticket.mode.name)
            o = self._submit_day_order(
                symbol=inv_sym,
                side=side,
                qty=q_abs,
                order_type=otype,
                limit_price=lim if otype == "limit" else None,
                cid=cid,
            )
            return BrokerRouteOutcome(
                inv_sym, str(o.get("id") or ""), cid, side, q_abs, "routed_inverse_etf"
            )

        # Whole-share SPY short fallback (only when account equity >= $2,000 & shorting_enabled)
        raw_sh = Decimal(str(abs(target_signed_units) * unit_shares))
        want_short = Decimal(int(raw_sh.to_integral_value(ROUND_DOWN)))
        target_spy = -want_short
        delta = target_spy - held_spy
        if delta == 0:
            return BrokerRouteOutcome(long_sym, None, None, None, None, "short_noop")
        side = "buy" if delta > 0 else "sell"
        q_abs = abs(delta)
        cid = _make_cid(long_sym, side, ts_iso, q_abs, ticket.mode.name)
        o = self._submit_day_order(
            symbol=long_sym,
            side=side,
            qty=q_abs,
            order_type="market",
            limit_price=None,
            cid=cid,
        )
        return BrokerRouteOutcome(
            long_sym, str(o.get("id") or ""), cid, side, q_abs, "routed_spy_short"
        )
