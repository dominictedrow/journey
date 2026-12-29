"""Tier C Alpaca historical 1m SIP collector and live async IEX L1 stream parser.

Enforces free-tier compliance (``recent_guard_min >= 16`` for SIP historical bars),
paper-only ``PK`` key validation via ``DtSettings``, Lee-Ready tick/quote aggressor
classification, and strict PIT ``released_at`` timestamps.
"""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pandas as pd
import websockets

from dt.common.config import DtSettings, load_settings

L1_EVENT_CODES: dict[str, int] = {
    "Bid_Add": 0,
    "Bid_Pull": 1,
    "Ask_Add": 2,
    "Ask_Pull": 3,
    "Buy_Trade": 4,
    "Sell_Trade": 5,
    "Quote_Modify": 6,
    "Neutral_Trade": 7,
}


def _ensure_utc(ts: datetime) -> datetime:
    if ts.tzinfo is None:
        raise ValueError(f"Timestamp must be timezone-aware UTC; got {ts!r}")
    return ts.astimezone(UTC)


def _parse_iso_utc(raw: str) -> datetime:
    cleaned = raw.replace("Z", "+00:00")
    dt = datetime.fromisoformat(cleaned)
    return dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


@dataclass(frozen=True)
class IexL1Event:
    """Classified Tier C L1 quote or trade event with strict receipt ``released_at``."""

    symbol: str
    ts_utc: datetime
    released_at: datetime
    kind: str  # 'quote' | 'trade'
    event_label: str
    event_code: int
    side: int  # +1 bid/buy, -1 ask/sell, 0 neutral
    price: float
    size: float
    bid_px: float | None
    bid_sz: float | None
    ask_px: float | None
    ask_sz: float | None
    trade_px: float | None
    trade_sz: float | None
    aggressor_side: int  # +1 buy, -1 sell, 0 none/neutral


class AlpacaSipCollector:
    """Historical 1-minute SIP equity/ETF bar collector with >=16m free-tier guard."""

    def __init__(
        self,
        settings: DtSettings | None = None,
        *,
        client: httpx.Client | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.settings = settings or load_settings()
        self.cfg = self.settings.data.tier_c_free.alpaca
        if self.cfg.recent_guard_min < 16:
            raise ValueError(
                f"Free-tier SIP recent_guard_min must be >= 16 minutes; got "
                f"{self.cfg.recent_guard_min}"
            )
        self._owns_client = client is None
        self._client = client or httpx.Client(
            base_url=self.cfg.data_url,
            timeout=45.0,
            transport=transport,
        )
        self._last_req_mono: float = 0.0

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> AlpacaSipCollector:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _headers(self) -> dict[str, str]:
        key_id = (
            self.settings.secrets.alpaca_api_key_id.get_secret_value()
            if self.settings.secrets.alpaca_api_key_id is not None
            else ""
        )
        secret = (
            self.settings.secrets.alpaca_api_secret_key.get_secret_value()
            if self.settings.secrets.alpaca_api_secret_key is not None
            else ""
        )
        headers: dict[str, str] = {"Accept": "application/json"}
        if key_id:
            if not key_id.startswith("PK"):
                raise ValueError("Paper trading lock: Alpaca key must start with 'PK'")
            headers["APCA-API-KEY-ID"] = key_id
        if secret:
            headers["APCA-API-SECRET-KEY"] = secret
        return headers

    def clamped_end_utc(
        self,
        end_utc: datetime,
        *,
        now_utc: datetime | None = None,
    ) -> datetime:
        """Clamp historical SIP query end time to ``now_utc - recent_guard_min``."""
        end_t = _ensure_utc(end_utc)
        ref_now = _ensure_utc(now_utc) if now_utc is not None else datetime.now(UTC)
        guard_cutoff = ref_now - timedelta(minutes=self.cfg.recent_guard_min)
        return min(end_t, guard_cutoff)

    def _throttle_get(
        self,
        path: str,
        *,
        params: dict[str, Any],
        headers: dict[str, str],
        max_rps: float | None = None,
        max_retries: int = 5,
    ) -> httpx.Response:
        min_interval = (1.0 / max_rps) if (max_rps is not None and max_rps > 0.0) else 0.0
        attempt = 0
        while True:
            if min_interval > 0.0:
                now_m = time.monotonic()
                wait_s = min_interval - (now_m - self._last_req_mono)
                if wait_s > 0.0:
                    time.sleep(wait_s)
            self._last_req_mono = time.monotonic()
            try:
                resp = self._client.get(path, params=params, headers=headers)
            except httpx.TransportError:
                if attempt >= max_retries:
                    raise
                time.sleep(min(30.0, 1.5 * (2**attempt)))
                attempt += 1
                continue

            if resp.status_code == 429 or resp.status_code >= 500:
                if attempt >= max_retries:
                    resp.raise_for_status()
                retry_hdr = resp.headers.get("Retry-After")
                if retry_hdr is not None:
                    try:
                        backoff = max(1.0, float(retry_hdr))
                    except ValueError:
                        backoff = min(30.0, 2.0 * (2**attempt))
                else:
                    backoff = min(30.0, 2.0 * (2**attempt))
                time.sleep(backoff)
                attempt += 1
                continue

            resp.raise_for_status()
            return resp

    def fetch_bars_1m(
        self,
        symbols: Sequence[str],
        start_utc: datetime,
        end_utc: datetime,
        *,
        now_utc: datetime | None = None,
        feed: str | None = None,
        adjustment: str = "raw",
        max_rps: float | None = None,
        max_retries: int = 5,
    ) -> pd.DataFrame:
        """Fetch paginated 1-minute SIP bars for equities/ETFs with PIT ``released_at``."""
        if not symbols:
            return pd.DataFrame(
                columns=[
                    "ticker",
                    "ts",
                    "open",
                    "high",
                    "low",
                    "close",
                    "volume",
                    "vwap",
                    "trade_count",
                    "source",
                    "released_at",
                ]
            )

        use_feed = feed or self.cfg.hist_feed
        start_t = _ensure_utc(start_utc)
        if use_feed == "sip":
            eff_end = self.clamped_end_utc(end_utc, now_utc=now_utc)
        else:
            ref_now = _ensure_utc(now_utc) if now_utc is not None else datetime.now(UTC)
            eff_end = min(_ensure_utc(end_utc), ref_now)
        if eff_end <= start_t:
            return pd.DataFrame(
                columns=[
                    "ticker",
                    "ts",
                    "open",
                    "high",
                    "low",
                    "close",
                    "volume",
                    "vwap",
                    "trade_count",
                    "source",
                    "released_at",
                ]
            )
        rows: list[dict[str, Any]] = []
        page_token: str | None = None
        headers = self._headers()

        while True:
            params: dict[str, Any] = {
                "symbols": ",".join(s.upper() for s in symbols),
                "timeframe": "1Min",
                "start": start_t.isoformat().replace("+00:00", "Z"),
                "end": eff_end.isoformat().replace("+00:00", "Z"),
                "feed": use_feed,
                "limit": self.cfg.page_limit,
                "adjustment": adjustment,
            }
            if page_token is not None:
                params["page_token"] = page_token

            resp = self._throttle_get(
                "/v2/stocks/bars",
                params=params,
                headers=headers,
                max_rps=max_rps,
                max_retries=max_retries,
            )
            payload = resp.json()

            bars_by_sym = payload.get("bars") or {}
            for ticker, bar_list in bars_by_sym.items():
                for b in bar_list:
                    bar_start = _parse_iso_utc(str(b["t"]))
                    bar_close = bar_start + timedelta(minutes=1)
                    if bar_close > eff_end:
                        continue
                    rows.append(
                        {
                            "ticker": str(ticker).upper(),
                            "ts": bar_start,
                            "open": float(b["o"]),
                            "high": float(b["h"]),
                            "low": float(b["l"]),
                            "close": float(b["c"]),
                            "volume": float(b["v"]),
                            "vwap": float(b["vw"]) if b.get("vw") is not None else float(b["c"]),
                            "trade_count": int(b["n"]) if b.get("n") is not None else 0,
                            "source": f"alpaca_{use_feed}",
                            "released_at": bar_close,
                        }
                    )

            page_token = payload.get("next_page_token")
            if not page_token:
                break

        df = pd.DataFrame(rows)
        if df.empty:
            return pd.DataFrame(
                columns=[
                    "ticker",
                    "ts",
                    "open",
                    "high",
                    "low",
                    "close",
                    "volume",
                    "vwap",
                    "trade_count",
                    "source",
                    "released_at",
                ]
            )
        df["ts"] = pd.to_datetime(df["ts"], utc=True)
        df["released_at"] = pd.to_datetime(df["released_at"], utc=True)
        return df.sort_values(["ticker", "ts"], kind="mergesort").reset_index(drop=True)


class IexL1StreamParser:
    """Stateful Tier C IEX L1 quote + trade stream classifier.

    Classifies quotes into ``Bid_Add``, ``Bid_Pull``, ``Ask_Add``, ``Ask_Pull`` (or
    ``Quote_Modify``) and trades via Lee-Ready quote+tick rule into ``Buy_Trade`` /
    ``Sell_Trade`` with ``released_at = receipt_utc``.
    """

    def __init__(self, eps: float = 1e-9) -> None:
        self._eps = eps
        self._state: dict[str, dict[str, float | int | None]] = {}

    def _get_state(self, sym: str) -> dict[str, float | int | None]:
        return self._state.setdefault(
            sym,
            {
                "bid_px": None,
                "bid_sz": None,
                "ask_px": None,
                "ask_sz": None,
                "last_trade_px": None,
                "last_tick_dir": 0,
            },
        )

    def parse_message(
        self,
        msg: dict[str, Any],
        *,
        receipt_utc: datetime | None = None,
    ) -> list[IexL1Event]:
        """Parse one Alpaca IEX WebSocket message dict into 0..2 classified L1 events."""
        rec_ts = _ensure_utc(receipt_utc) if receipt_utc is not None else datetime.now(UTC)
        msg_type = msg.get("T")
        sym = str(msg.get("S", "")).upper()
        if not sym or msg_type not in ("q", "t"):
            return []

        raw_ts = msg.get("t")
        ev_ts = _parse_iso_utc(str(raw_ts)) if raw_ts else rec_ts
        st = self._get_state(sym)

        if msg_type == "q":
            bp = float(msg["bp"]) if msg.get("bp") is not None else None
            bs = float(msg["bs"]) if msg.get("bs") is not None else None
            ap = float(msg["ap"]) if msg.get("ap") is not None else None
            az = float(msg["as"]) if msg.get("as") is not None else None

            events: list[IexL1Event] = []
            prev_bp = st["bid_px"]
            prev_bs = st["bid_sz"]
            prev_ap = st["ask_px"]
            prev_as = st["ask_sz"]

            # Classify Bid change
            if bp is not None and bs is not None:
                bid_label: str | None = None
                if prev_bp is None or prev_bs is None:
                    bid_label = "Bid_Add"
                elif bp > float(prev_bp) + self._eps or (
                    abs(bp - float(prev_bp)) <= self._eps and bs > float(prev_bs) + self._eps
                ):
                    bid_label = "Bid_Add"
                elif bp < float(prev_bp) - self._eps or (
                    abs(bp - float(prev_bp)) <= self._eps and bs < float(prev_bs) - self._eps
                ):
                    bid_label = "Bid_Pull"

                if bid_label is not None:
                    delta_sz = abs(bs - float(prev_bs)) if prev_bs is not None else bs
                    events.append(
                        IexL1Event(
                            symbol=sym,
                            ts_utc=ev_ts,
                            released_at=rec_ts,
                            kind="quote",
                            event_label=bid_label,
                            event_code=L1_EVENT_CODES[bid_label],
                            side=1,
                            price=bp,
                            size=max(delta_sz, bs),
                            bid_px=bp,
                            bid_sz=bs,
                            ask_px=ap if ap is not None else (
                                float(prev_ap) if prev_ap is not None else None
                            ),
                            ask_sz=az if az is not None else (
                                float(prev_as) if prev_as is not None else None
                            ),
                            trade_px=None,
                            trade_sz=None,
                            aggressor_side=0,
                        )
                    )

            # Classify Ask change
            if ap is not None and az is not None:
                ask_label: str | None = None
                if prev_ap is None or prev_as is None:
                    ask_label = "Ask_Add"
                elif ap < float(prev_ap) - self._eps or (
                    abs(ap - float(prev_ap)) <= self._eps and az > float(prev_as) + self._eps
                ):
                    ask_label = "Ask_Add"
                elif ap > float(prev_ap) + self._eps or (
                    abs(ap - float(prev_ap)) <= self._eps and az < float(prev_as) - self._eps
                ):
                    ask_label = "Ask_Pull"

                if ask_label is not None:
                    delta_sz = abs(az - float(prev_as)) if prev_as is not None else az
                    events.append(
                        IexL1Event(
                            symbol=sym,
                            ts_utc=ev_ts,
                            released_at=rec_ts,
                            kind="quote",
                            event_label=ask_label,
                            event_code=L1_EVENT_CODES[ask_label],
                            side=-1,
                            price=ap,
                            size=max(delta_sz, az),
                            bid_px=bp if bp is not None else (
                                float(prev_bp) if prev_bp is not None else None
                            ),
                            bid_sz=bs if bs is not None else (
                                float(prev_bs) if prev_bs is not None else None
                            ),
                            ask_px=ap,
                            ask_sz=az,
                            trade_px=None,
                            trade_sz=None,
                            aggressor_side=0,
                        )
                    )

            if bp is not None:
                st["bid_px"] = bp
            if bs is not None:
                st["bid_sz"] = bs
            if ap is not None:
                st["ask_px"] = ap
            if az is not None:
                st["ask_sz"] = az

            if not events and bp is not None and ap is not None:
                events.append(
                    IexL1Event(
                        symbol=sym,
                        ts_utc=ev_ts,
                        released_at=rec_ts,
                        kind="quote",
                        event_label="Quote_Modify",
                        event_code=L1_EVENT_CODES["Quote_Modify"],
                        side=0,
                        price=0.5 * (bp + ap),
                        size=float((bs or 0.0) + (az or 0.0)),
                        bid_px=bp,
                        bid_sz=bs,
                        ask_px=ap,
                        ask_sz=az,
                        trade_px=None,
                        trade_sz=None,
                        aggressor_side=0,
                    )
                )
            return events

        # Trade message ("t"): Lee-Ready quote rule -> tick rule fallback
        tp = float(msg["p"])
        tsize = float(msg["s"])
        bp_val = st["bid_px"]
        ap_val = st["ask_px"]
        last_tp = st["last_trade_px"]
        last_dir = int(st["last_tick_dir"] or 0)

        aggressor = 0
        if bp_val is not None and ap_val is not None:
            mid = 0.5 * (float(bp_val) + float(ap_val))
            if tp > mid + self._eps:
                aggressor = 1
            elif tp < mid - self._eps:
                aggressor = -1

        if aggressor == 0:
            if last_tp is not None:
                if tp > float(last_tp) + self._eps:
                    aggressor = 1
                elif tp < float(last_tp) - self._eps:
                    aggressor = -1
                else:
                    aggressor = last_dir
            else:
                aggressor = last_dir

        st["last_trade_px"] = tp
        if aggressor != 0:
            st["last_tick_dir"] = aggressor

        if aggressor > 0:
            label = "Buy_Trade"
        elif aggressor < 0:
            label = "Sell_Trade"
        else:
            label = "Neutral_Trade"

        return [
            IexL1Event(
                symbol=sym,
                ts_utc=ev_ts,
                released_at=rec_ts,
                kind="trade",
                event_label=label,
                event_code=L1_EVENT_CODES[label],
                side=aggressor,
                price=tp,
                size=tsize,
                bid_px=float(bp_val) if bp_val is not None else None,
                bid_sz=float(st["bid_sz"]) if st["bid_sz"] is not None else None,
                ask_px=float(ap_val) if ap_val is not None else None,
                ask_sz=float(st["ask_sz"]) if st["ask_sz"] is not None else None,
                trade_px=tp,
                trade_sz=tsize,
                aggressor_side=aggressor,
            )
        ]

    def parse_frame(
        self,
        raw_frame: str | bytes,
        *,
        receipt_utc: datetime | None = None,
    ) -> list[IexL1Event]:
        """Parse a raw JSON WebSocket frame containing a list or single dict."""
        rec_ts = _ensure_utc(receipt_utc) if receipt_utc is not None else datetime.now(UTC)
        raw_str = raw_frame.decode("utf-8") if isinstance(raw_frame, bytes) else raw_frame
        decoded = json.loads(raw_str)
        msgs = decoded if isinstance(decoded, list) else [decoded]
        out: list[IexL1Event] = []
        for m in msgs:
            if isinstance(m, dict):
                out.extend(self.parse_message(m, receipt_utc=rec_ts))
        return out


async def stream_iex_l1(
    symbols: Sequence[str],
    settings: DtSettings | None = None,
    *,
    max_events: int | None = None,
) -> AsyncIterator[IexL1Event]:
    """Connect to Alpaca's free IEX WebSocket feed and yield classified L1 events."""
    cfg_all = settings or load_settings()
    ws_url = cfg_all.data.tier_c_free.alpaca.ws_iex_url
    key_id = (
        cfg_all.secrets.alpaca_api_key_id.get_secret_value()
        if cfg_all.secrets.alpaca_api_key_id is not None
        else ""
    )
    secret = (
        cfg_all.secrets.alpaca_api_secret_key.get_secret_value()
        if cfg_all.secrets.alpaca_api_secret_key is not None
        else ""
    )
    if not key_id.startswith("PK") or not secret:
        raise ValueError("Paper Alpaca PK key and secret are required for IEX streaming")

    parser = IexL1StreamParser()
    sym_list = [s.upper() for s in symbols]
    emitted = 0

    async with websockets.connect(ws_url) as ws:
        await ws.send(json.dumps({"action": "auth", "key": key_id, "secret": secret}))
        await ws.send(json.dumps({"action": "subscribe", "quotes": sym_list, "trades": sym_list}))
        async for frame in ws:
            rec_ts = datetime.now(UTC)
            for ev in parser.parse_frame(frame, receipt_utc=rec_ts):
                yield ev
                emitted += 1
                if max_events is not None and emitted >= max_events:
                    return
