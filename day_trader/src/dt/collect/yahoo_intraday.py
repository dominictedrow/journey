"""Tier C free 1-minute Yahoo chart JSON poller with strict incomplete-bar filtering."""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import quote

import httpx
import pandas as pd

from dt.common.config import DtSettings, load_settings

YAHOO_CHART_BASE_URL = "https://query1.finance.yahoo.com"


def _ensure_utc(ts: datetime) -> datetime:
    if ts.tzinfo is None:
        raise ValueError(f"Timestamp must be timezone-aware UTC; got {ts!r}")
    return ts.astimezone(UTC)


def _is_valid_num(x: Any) -> bool:
    if x is None:
        return False
    try:
        val = float(x)
    except (TypeError, ValueError):
        return False
    return math.isfinite(val)


def parse_yahoo_chart_bars(
    payload: dict[str, Any],
    *,
    symbol: str,
    as_of_utc: datetime,
    bar_minutes: int = 1,
) -> pd.DataFrame:
    """Parse Yahoo ``/v8/finance/chart`` JSON into strictly closed 1m UTC bars.

    Drops any incomplete/in-progress bar whose ``bar_close_utc > as_of_utc`` or whose
    OHLC values contain ``None`` / ``NaN``. Sets ``released_at = bar_close_utc``.
    """
    ref_utc = _ensure_utc(as_of_utc)
    chart = payload.get("chart") or {}
    results = chart.get("result") or []
    cols = [
        "symbol",
        "ts",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "vwap",
        "source",
        "is_roll_adjusted",
        "released_at",
    ]
    if not results:
        return pd.DataFrame(columns=cols)

    first = results[0] or {}
    timestamps = first.get("timestamp") or []
    indicators = (first.get("indicators") or {}).get("quote") or []
    if not timestamps or not indicators:
        return pd.DataFrame(columns=cols)

    q = indicators[0] or {}
    opens = q.get("open") or []
    highs = q.get("high") or []
    lows = q.get("low") or []
    closes = q.get("close") or []
    volumes = q.get("volume") or []

    rows: list[dict[str, Any]] = []
    bar_delta = timedelta(minutes=bar_minutes)
    n = min(len(timestamps), len(opens), len(highs), len(lows), len(closes))

    for i in range(n):
        ts_raw = timestamps[i]
        if ts_raw is None:
            continue
        o, h, low, c = opens[i], highs[i], lows[i], closes[i]
        if not (_is_valid_num(o) and _is_valid_num(h) and _is_valid_num(low) and _is_valid_num(c)):
            continue

        bar_start = datetime.fromtimestamp(int(ts_raw), tz=UTC)
        bar_close = bar_start + bar_delta
        # Strict PIT rule: drop in-progress bar not yet closed at as_of_utc
        if bar_close > ref_utc:
            continue

        vol_raw = volumes[i] if i < len(volumes) else 0.0
        vol = float(vol_raw) if _is_valid_num(vol_raw) else 0.0
        of, hf, lf, cf = float(o), float(h), float(low), float(c)
        rows.append(
            {
                "symbol": symbol,
                "ts": bar_start,
                "open": of,
                "high": hf,
                "low": lf,
                "close": cf,
                "volume": vol,
                "vwap": (hf + lf + cf) / 3.0,
                "source": "yahoo_1m",
                "is_roll_adjusted": False,
                "released_at": bar_close,
            }
        )

    if not rows:
        return pd.DataFrame(columns=cols)

    df = pd.DataFrame(rows)
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    df["released_at"] = pd.to_datetime(df["released_at"], utc=True)
    return df.sort_values("ts", kind="mergesort").reset_index(drop=True)


class YahooIntradayPoller:
    """Free 1m Yahoo chart poller for ES=F, MES=F, ZN=F, ZT=F, 6J=F, ^VIX, ^VIX1D, ^VIX9D."""

    def __init__(
        self,
        settings: DtSettings | None = None,
        *,
        client: httpx.Client | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.settings = settings or load_settings()
        self.cfg = self.settings.data.tier_c_free.yahoo
        self._owns_client = client is None
        self._client = client or httpx.Client(
            base_url=YAHOO_CHART_BASE_URL,
            timeout=self.cfg.poll_timeout_s,
            headers={"User-Agent": "Mozilla/5.0 (day-trader-pit-poller)"},
            transport=transport,
        )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> YahooIntradayPoller:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def fetch_symbol(
        self,
        symbol: str,
        *,
        range_str: str = "1d",
        interval: str | None = None,
        as_of_utc: datetime | None = None,
    ) -> pd.DataFrame:
        """Fetch closed 1m bars for a single Yahoo Finance symbol."""
        use_interval = interval or self.cfg.interval
        ref_utc = _ensure_utc(as_of_utc) if as_of_utc is not None else datetime.now(UTC)
        encoded = quote(symbol, safe="")
        resp = self._client.get(
            f"/v8/finance/chart/{encoded}",
            params={"interval": use_interval, "range": range_str, "includePrePost": "true"},
        )
        resp.raise_for_status()
        return parse_yahoo_chart_bars(
            resp.json(),
            symbol=symbol,
            as_of_utc=ref_utc,
            bar_minutes=1,
        )

    def poll_all(
        self,
        symbols: Sequence[str] | None = None,
        *,
        range_str: str = "1d",
        as_of_utc: datetime | None = None,
    ) -> dict[str, pd.DataFrame]:
        """Poll all configured Yahoo symbols and return symbol -> closed 1m bars DataFrame."""
        syms = list(symbols) if symbols is not None else list(self.cfg.symbols)
        ref_utc = _ensure_utc(as_of_utc) if as_of_utc is not None else datetime.now(UTC)
        return {
            sym: self.fetch_symbol(sym, range_str=range_str, as_of_utc=ref_utc) for sym in syms
        }
