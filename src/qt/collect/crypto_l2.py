"""Lightweight crypto L2 orderbook snapshot collector (Phase 10b, doc 10 §4.2, D-084/D-087).

Snapshots Alpaca's free crypto L2 orderbook endpoint (``/v1beta3/crypto/{loc}/latest/orderbooks``)
for configured crypto symbols on the 15-min ``news_loop`` cadence and appends rows to
``raw_crypto_l2`` with ``released_at = ts`` (UTC).
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

from qt.collect.base import CollectResult, RunCtx, insert_rows

log = logging.getLogger("qt.collect.crypto_l2")


def _parse_ts(val: Any, fallback: datetime) -> datetime:
    if not val:
        return fallback
    s = str(val).strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return fallback
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


def summarize_orderbook(
    book: dict[str, Any],
    depth_levels: int,
) -> tuple[list[dict[str, float]], list[dict[str, float]], float | None, float | None]:
    """Extract top-``depth_levels`` bids/asks, ``spread_bps``, and depth ``imbalance``."""
    raw_bids = book.get("b") or book.get("bids") or []
    raw_asks = book.get("a") or book.get("asks") or []

    def _norm(levels: list[Any], reverse: bool) -> list[dict[str, float]]:
        parsed: list[dict[str, float]] = []
        for lv in levels:
            if not isinstance(lv, dict):
                continue
            p = lv.get("p", lv.get("price"))
            s = lv.get("s", lv.get("size"))
            if p is None or s is None:
                continue
            try:
                pf, sf = float(p), float(s)
            except (TypeError, ValueError):
                continue
            if pf > 0 and sf >= 0:
                parsed.append({"p": pf, "s": sf})
        parsed.sort(key=lambda d: d["p"], reverse=reverse)
        return parsed[:depth_levels]

    bids = _norm(raw_bids, reverse=True)
    asks = _norm(raw_asks, reverse=False)
    spread_bps: float | None = None
    if bids and asks:
        best_bid = bids[0]["p"]
        best_ask = asks[0]["p"]
        mid = 0.5 * (best_bid + best_ask)
        if mid > 0:
            spread_bps = ((best_ask - best_bid) / mid) * 1e4

    bid_sz = sum(lv["s"] for lv in bids)
    ask_sz = sum(lv["s"] for lv in asks)
    tot_sz = bid_sz + ask_sz
    imbalance = ((bid_sz - ask_sz) / tot_sz) if tot_sz > 0 else None
    return bids, asks, spread_bps, imbalance


def parse_orderbooks_response(
    payload: dict[str, Any],
    asset_id_by_symbol: dict[str, int],
    *,
    depth_levels: int,
    fetched_at: datetime,
) -> list[tuple[Any, ...]]:
    """Parse Alpaca ``latest/orderbooks`` response into ``raw_crypto_l2`` row tuples."""
    books = payload.get("orderbooks")
    if not isinstance(books, dict):
        return []
    out: list[tuple[Any, ...]] = []
    for sym, book in books.items():
        if not isinstance(book, dict):
            continue
        aid = asset_id_by_symbol.get(sym)
        if aid is None:
            continue
        ts = _parse_ts(book.get("t"), fetched_at)
        # Strict PIT: never stamp a snapshot later than fetch time.
        if ts > fetched_at:
            ts = fetched_at
        bids, asks, spread_bps, imbalance = summarize_orderbook(book, depth_levels)
        if not bids and not asks:
            continue
        out.append((aid, ts, bids, asks, spread_bps, imbalance, ts))
    return out


class CryptoL2Collector:
    """Snapshot Alpaca free crypto L2 orderbooks into append-only ``raw_crypto_l2``."""

    name = "crypto_l2"
    required_secrets: tuple[str, ...] = ()

    def collect(
        self, ctx: RunCtx, *, since: datetime | None, until: datetime
    ) -> CollectResult:
        cfg = ctx.settings.config.collect.crypto_l2
        res = CollectResult()
        if not cfg.enabled:
            res.rows["raw_crypto_l2"] = 0
            return res

        alp = ctx.settings.config.collect.alpaca
        quote = ctx.settings.config.collect.crypto.quote
        pairs = [s if "/" in s else f"{s}/{quote}" for s in cfg.symbols]

        rows = ctx.conn.execute(
            "SELECT ticker, asset_id FROM assets WHERE ticker = ANY(%s)", (pairs,)
        ).fetchall()
        aid_map = {str(r[0]): int(r[1]) for r in rows}
        if not aid_map:
            log.warning("crypto_l2_no_assets", extra={"symbols": pairs})
            res.rows["raw_crypto_l2"] = 0
            return res

        url = f"{alp.data_url}/v1beta3/crypto/{alp.crypto_loc}/latest/orderbooks"
        headers: dict[str, str] = {}
        if ctx.settings.secrets.has("alpaca_api_key_id") and ctx.settings.secrets.has(
            "alpaca_api_secret_key"
        ):
            headers["APCA-API-KEY-ID"] = ctx.settings.secrets.alpaca_api_key_id.get_secret_value()
            headers["APCA-API-SECRET-KEY"] = (
                ctx.settings.secrets.alpaca_api_secret_key.get_secret_value()
            )
        payload = ctx.http.get(
            url, params={"symbols": ",".join(sorted(aid_map))}, headers=headers
        ).json()
        parsed = parse_orderbooks_response(
            payload, aid_map, depth_levels=cfg.depth_levels, fetched_at=until
        )
        if parsed:
            from psycopg.types.json import Jsonb

            adapted = [
                (aid, ts, Jsonb(bids), Jsonb(asks), spread_bps, imb, rel)
                for aid, ts, bids, asks, spread_bps, imb, rel in parsed
            ]
            stats = insert_rows(
                ctx.conn,
                "raw_crypto_l2",
                ("asset_id", "ts", "bids", "asks", "spread_bps", "imbalance", "released_at"),
                adapted,
            )
            res.add("raw_crypto_l2", stats)
        else:
            res.rows["raw_crypto_l2"] = 0
        return res
