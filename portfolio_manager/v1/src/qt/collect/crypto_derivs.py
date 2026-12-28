"""Crypto perpetuals: funding history and OI/mark snapshots -> raw_crypto_derivs (6.10, Q9).

Raw per venue; cross-venue aggregates are Phase 3 features. ``symbol`` is the base coin (BTC),
so venues line up; the venue instrument names live in config.

**Funding (``funding``, critical).** Settled rates, ``ts`` = ``released_at`` = settlement time.

- OKX ``funding-rate-history`` (8 h, ~3 months served): paged backwards with ``after`` until we
  reach what's stored. ``realizedRate`` (what was actually paid) when present, else
  ``fundingRate``. ``funding_interval_h`` = hours since the previous settlement (OKX shortens
  the interval in volatile markets), else the configured default.
- Hyperliquid ``fundingHistory`` (1 h): paged forwards from the newest stored settlement, or
  ``derivs.funding_start``.

**OI (``crypto_oi``, non-critical per venue).** One snapshot per run from OKX, Hyperliquid,
Deribit and Kraken Futures: ``ts`` = ``released_at`` = fetch time. ``oi_contracts`` holds the
venue's native OI figure (OKX: contracts; Hyperliquid, Kraken, Deribit linear: coins; Deribit
inverse: USD); ``oi_usd`` is OKX's own USD figure, else native x mark (:func:`to_usd`).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

from qt.collect import pit
from qt.collect.base import CollectResult, RunCtx, exceeds_failure_budget, insert_rows

log = logging.getLogger("qt.collect.derivs")

DERIV_COLS = [
    "venue", "symbol", "ts", "kind", "funding_rate", "funding_interval_h", "oi_contracts",
    "oi_usd", "mark_price", "released_at",
]  # fmt: skip
HL_PAGE = 500  # Hyperliquid returns at most 500 funding rows per request
MAX_PAGES = 500  # hard cap on pagination loops


def _parse_float(val: Any, label: str) -> float:
    if val is None or val == "":
        raise ValueError(f"missing or empty numeric field {label}")
    return float(val)


def _now() -> datetime:
    return datetime.now(UTC)


def _ms(v: int | float | str) -> datetime:
    return datetime.fromtimestamp(int(v) / 1000, UTC)


def _to_ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


def annualize(rate: float, interval_h: float) -> float:
    """A per-interval funding rate as a simple annual rate (8 h: x 1095; 1 h: x 8760)."""
    if interval_h <= 0:
        raise ValueError("interval_h must be > 0")
    return rate * (24.0 / interval_h) * 365.0


def to_usd(native: float, unit: str, mark: float) -> float:
    """Native OI in ``unit`` ('usd' or 'base' coin) to USD at the mark price."""
    if unit == "usd":
        return native
    if unit == "base":
        return native * mark
    raise ValueError(f"unknown OI unit {unit!r}")


def stored_last(ctx: RunCtx, venue: str, kind: str) -> dict[str, datetime]:
    rows = ctx.conn.execute(
        "SELECT symbol, max(ts) FROM raw_crypto_derivs WHERE venue = %s AND kind = %s "
        "GROUP BY symbol",
        (venue, kind),
    ).fetchall()
    return {r[0]: r[1] for r in rows}


def funding_rows(
    venue: str,
    symbol: str,
    settlements: list[tuple[datetime, float]],
    prev: datetime | None,
    default_h: float,
    now: datetime,
) -> list[tuple]:
    """Rows for settled funding newer than ``prev``; interval = hours since the previous
    settlement, or ``default_h`` for the first one and across data gaps (> 2x the default)."""
    out = []
    for ts, rate in sorted(settlements):
        if ts > now or (prev is not None and ts <= prev):
            continue  # not settled yet, or already stored
        h = (ts - prev).total_seconds() / 3600 if prev is not None else default_h
        if h > 2 * default_h:
            h = default_h
        out.append((venue, symbol, ts, "funding", rate, h, None, None, None,
                    pit.funding_settlement(ts)))  # fmt: skip
        prev = ts
    return out


# ---------------------------------------------------------------- funding
class FundingCollector:
    name = "funding"
    required_secrets: tuple[str, ...] = ()

    def __init__(self, clock: Callable[[], datetime] = _now) -> None:
        self.clock = clock

    def collect(self, ctx: RunCtx, *, since: datetime | None, until: datetime) -> CollectResult:
        cfg = ctx.settings.config.collect.derivs
        now = self.clock()
        res = CollectResult(cursor=ctx.cursor)
        failed: dict[str, str] = {}
        venues = (("okx", self._okx), ("hyperliquid", self._hl))
        for venue, fn in venues:
            last = stored_last(ctx, venue, "funding")
            for sym in cfg.symbols:
                try:
                    rows = fn(ctx, sym, last.get(sym), now)
                    stats = insert_rows(ctx.conn, "raw_crypto_derivs", DERIV_COLS, rows)
                    res.add("raw_crypto_derivs", stats)
                    ctx.conn.commit()
                except Exception as e:  # noqa: BLE001
                    ctx.conn.rollback()
                    failed[f"{venue}:{sym}"] = f"{type(e).__name__}: {e}"
                    log.warning(
                        "funding_failed",
                        extra={"venue": venue, "symbol": sym, "error": failed[f"{venue}:{sym}"]},
                    )
        total = len(venues) * len(cfg.symbols)
        if failed:
            res.cursor["failed"] = failed
            if exceeds_failure_budget(len(failed), total):
                raise RuntimeError(f"{len(failed)}/{total} funding feeds failed: {failed}")
        else:
            res.cursor.pop("failed", None)
        return res

    @staticmethod
    def _okx(
        ctx: RunCtx,
        sym: str,
        last: datetime | None,
        now: datetime,
        max_pages: int = MAX_PAGES,
    ) -> list[tuple]:
        c = ctx.settings.config.collect.derivs.okx
        got: dict[datetime, float] = {}
        after: str | None = None
        for _ in range(max_pages):
            q: dict[str, Any] = {"instId": c.inst[sym], "limit": c.page_limit}
            if after:
                q["after"] = after
            j = ctx.http.get(f"{c.base_url}/funding-rate-history", params=q).json()
            if not isinstance(j, dict) or j.get("code") not in ("0", 0):
                code = j.get("code") if isinstance(j, dict) else type(j).__name__
                msg = j.get("msg") if isinstance(j, dict) else str(j)[:200]
                raise RuntimeError(f"OKX error {code}: {msg}")
            data = j.get("data") or []
            if not isinstance(data, list) or not data:
                break
            times: list[int] = []
            for d in data:
                if not isinstance(d, dict):
                    continue
                ft = d.get("fundingTime")
                rate = d.get("realizedRate")
                if rate is None or rate == "":
                    rate = d.get("fundingRate")
                if ft in (None, "") or rate in (None, ""):
                    continue
                ft_ms = int(ft)
                times.append(ft_ms)
                got[_ms(ft_ms)] = float(rate)
            if not times:
                break
            oldest = min(times)
            oldest_str = str(oldest)
            if after is not None and oldest >= int(after):
                log.warning("okx_funding_stalled", extra={"symbol": sym, "after": after})
                break
            if last is not None and _ms(oldest) <= last:
                break
            after = oldest_str
        else:
            log.warning("okx_funding_max_pages", extra={"symbol": sym, "max_pages": max_pages})
        # the stored row before the first new one gives the first interval
        return funding_rows("okx", sym, list(got.items()), last, c.default_interval_h, now)

    @staticmethod
    def _hl(
        ctx: RunCtx,
        sym: str,
        last: datetime | None,
        now: datetime,
        max_pages: int = MAX_PAGES,
    ) -> list[tuple]:
        cfg = ctx.settings.config.collect.derivs
        c = cfg.hyperliquid
        start = last + timedelta(milliseconds=1) if last else datetime.fromisoformat(
            cfg.funding_start).replace(tzinfo=UTC)  # fmt: skip
        got: list[tuple[datetime, float]] = []
        for _ in range(max_pages):
            if start >= now:
                break
            start_ms = _to_ms(start)
            data = ctx.http.post(
                c.url, json={"type": "fundingHistory", "coin": sym, "startTime": start_ms}
            ).json()
            if not isinstance(data, list) or not data:
                break
            times: list[int] = []
            for d in data:
                if not isinstance(d, dict):
                    continue
                t = d.get("time")
                rate = d.get("fundingRate")
                if t in (None, "") or rate in (None, ""):
                    continue
                t_ms = int(t)
                times.append(t_ms)
                got.append((_ms(t_ms), float(rate)))
            if not times:
                break
            newest = max(times)
            if newest < start_ms:
                log.warning("hl_funding_stalled", extra={"symbol": sym, "start_ms": start_ms})
                break
            if len(data) < HL_PAGE:
                break
            start = _ms(newest + 1)
        else:
            if start < now:
                log.warning("hl_funding_max_pages", extra={"symbol": sym, "max_pages": max_pages})
        # Hyperliquid settles on the hour but stamps a few ms after it: floor to the second
        clean = [(t.replace(microsecond=0), r) for t, r in got]
        return funding_rows("hyperliquid", sym, clean, last, c.interval_h, now)


# ---------------------------------------------------------------- open interest
def oi_row(venue: str, sym: str, now: datetime, native: float, usd: float,
           mark: float) -> tuple:  # fmt: skip
    return (venue, sym, now, "oi", None, None, native, usd, mark, pit.first_seen(now))


class CryptoOiCollector:
    name = "crypto_oi"
    required_secrets: tuple[str, ...] = ()

    def __init__(self, clock: Callable[[], datetime] = _now) -> None:
        self.clock = clock

    def collect(self, ctx: RunCtx, *, since: datetime | None, until: datetime) -> CollectResult:
        cfg = ctx.settings.config.collect.derivs
        now = self.clock().replace(microsecond=0)
        res = CollectResult(cursor=ctx.cursor)
        failed: dict[str, str] = {}
        venues: dict[str, Callable[[RunCtx, str, datetime], tuple]] = {
            "okx": self._okx,
            "deribit": self._deribit,
            "kraken": self._kraken,
        }
        rows: list[tuple] = []
        for venue, fn in venues.items():
            for sym in cfg.symbols:
                try:
                    rows.append(fn(ctx, sym, now))
                except Exception as e:  # noqa: BLE001
                    failed[f"{venue}:{sym}"] = f"{type(e).__name__}: {e}"
        try:
            rows += self._hl(ctx, cfg.symbols, now)
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {e}"
            for sym in cfg.symbols:
                failed[f"hyperliquid:{sym}"] = err
        res.add("raw_crypto_derivs", insert_rows(ctx.conn, "raw_crypto_derivs", DERIV_COLS, rows))
        ctx.conn.commit()
        total = (len(venues) + 1) * len(cfg.symbols)
        if failed:
            res.cursor["failed"] = failed
            log.warning("oi_venues_failed", extra={"failed": failed})
            if exceeds_failure_budget(len(failed), total):
                raise RuntimeError(f"{len(failed)}/{total} OI snapshots failed: {failed}")
        else:
            res.cursor.pop("failed", None)
        return res

    @staticmethod
    def _okx(ctx: RunCtx, sym: str, now: datetime) -> tuple:
        c = ctx.settings.config.collect.derivs.okx
        inst = c.inst[sym]
        oi_resp = ctx.http.get(
            f"{c.base_url}/open-interest", params={"instType": "SWAP", "instId": inst}
        ).json()
        oi_data = (oi_resp.get("data") if isinstance(oi_resp, dict) else None) or []
        if not isinstance(oi_data, list) or not oi_data or not isinstance(oi_data[0], dict):
            raise RuntimeError(f"OKX open-interest empty/malformed for {sym}")
        oi = oi_data[0]
        mk_resp = ctx.http.get(
            f"{c.base_url}/mark-price", params={"instType": "SWAP", "instId": inst}
        ).json()
        mk_data = (mk_resp.get("data") if isinstance(mk_resp, dict) else None) or []
        if not isinstance(mk_data, list) or not mk_data or not isinstance(mk_data[0], dict):
            raise RuntimeError(f"OKX mark-price empty/malformed for {sym}")
        mk = mk_data[0]
        return oi_row(
            "okx",
            sym,
            now,
            _parse_float(oi.get("oi"), "okx.oi"),
            _parse_float(oi.get("oiUsd"), "okx.oiUsd"),
            _parse_float(mk.get("markPx"), "okx.markPx"),
        )

    @staticmethod
    def _deribit(ctx: RunCtx, sym: str, now: datetime) -> tuple:
        c = ctx.settings.config.collect.derivs.deribit
        inst = c.inst[sym]
        resp = ctx.http.get(c.url, params={"instrument_name": inst.name}).json()
        result = (resp.get("result") if isinstance(resp, dict) else None) or []
        if not isinstance(result, list) or not result or not isinstance(result[0], dict):
            raise RuntimeError(f"Deribit empty/malformed result for {sym}")
        r = result[0]
        native = _parse_float(r.get("open_interest"), "deribit.open_interest")
        mark = _parse_float(r.get("mark_price"), "deribit.mark_price")
        return oi_row("deribit", sym, now, native, to_usd(native, inst.oi_unit, mark), mark)

    @staticmethod
    def _kraken(ctx: RunCtx, sym: str, now: datetime) -> tuple:
        c = ctx.settings.config.collect.derivs.kraken
        resp = ctx.http.get(c.url.format(symbol=c.inst[sym])).json()
        t = resp.get("ticker") if isinstance(resp, dict) else None
        if not isinstance(t, dict):
            raise RuntimeError(f"Kraken missing ticker for {sym}")
        native = _parse_float(t.get("openInterest"), "kraken.openInterest")
        mark = _parse_float(t.get("markPrice"), "kraken.markPrice")
        return oi_row("kraken", sym, now, native, to_usd(native, "base", mark), mark)

    @staticmethod
    def _hl(ctx: RunCtx, symbols: list[str], now: datetime) -> list[tuple]:
        c = ctx.settings.config.collect.derivs.hyperliquid
        payload = ctx.http.post(c.url, json={"type": "metaAndAssetCtxs"}).json()
        if not isinstance(payload, list) or len(payload) < 2:
            raise RuntimeError("Hyperliquid metaAndAssetCtxs malformed response")
        meta, ctxs = payload[0], payload[1]
        if not isinstance(meta, dict) or not isinstance(ctxs, list):
            raise RuntimeError("Hyperliquid metaAndAssetCtxs unexpected structure")
        universe = meta.get("universe")
        if not isinstance(universe, list):
            raise RuntimeError("Hyperliquid missing universe")
        idx = {
            u["name"]: i for i, u in enumerate(universe) if isinstance(u, dict) and "name" in u
        }
        out = []
        for sym in symbols:
            i = idx.get(sym)
            if i is None or i >= len(ctxs) or not isinstance(ctxs[i], dict):
                raise RuntimeError(f"Hyperliquid missing context for {sym}")
            a = ctxs[i]
            native = _parse_float(a.get("openInterest"), f"hl.{sym}.openInterest")
            mark = _parse_float(a.get("markPx"), f"hl.{sym}.markPx")
            out.append(oi_row("hyperliquid", sym, now, native, to_usd(native, "base", mark), mark))
        return out
