"""Pre-open live VIX and the stress score it implies (decision-time-only; nothing is stored)."""

from __future__ import annotations

import dataclasses
import logging
import math
from datetime import UTC, date, datetime, timedelta
from urllib.parse import quote

import pandas as pd

from qt.common.config import Settings
from qt.features import build, inputs, market
from qt.features.regime import stress

log = logging.getLogger("qt.execution.live_stress")


def fetch_live_vix(
    http, url_tmpl: str, symbol: str, now: datetime, max_age_min: int
) -> tuple[float, datetime] | None:
    """Last non-null 1m close of ``symbol`` from the Yahoo chart JSON, or None (never raises)."""
    try:
        r = http.get(url_tmpl.format(symbol=quote(symbol, safe="")))
        res = r.json()["chart"]["result"][0]
        ts, close = res["timestamp"], res["indicators"]["quote"][0]["close"]
        bars = [(t, c) for t, c in zip(ts, close, strict=False) if c is not None]
        if not bars:
            log.warning("live_vix_no_bar", extra={"symbol": symbol})
            return None
        t, c = bars[-1]
        when, val = datetime.fromtimestamp(int(t), UTC), float(c)
        if not math.isfinite(val) or val <= 0:
            log.warning("live_vix_bad_value", extra={"symbol": symbol})
            return None
        if now - when > timedelta(minutes=max_age_min):
            log.warning("live_vix_stale", extra={"symbol": symbol, "bar": when.isoformat()})
            return None
        return val, when
    except Exception as e:  # noqa: BLE001 - any failure means "no live value"
        log.warning("live_vix_failed", extra={"symbol": symbol, "err": type(e).__name__})
        return None


def market_state_at(conn, settings: Settings, session_prev: date) -> market.MarketState:
    """MarketState of the 18:00 build for ``session_prev``, from the stored raw tables."""
    f = settings.config.features
    asof = build.decision_time(session_prev, f.build.run_et)
    tk = f.market.tickers
    assets = inputs.load_assets(conn)
    ids = assets.loc[assets["ticker"].isin([tk["vix"], tk["vix3m"]]), "asset_id"].astype(int)
    excl = inputs.bar_exclusions(conn, settings.config.collect.identity_overrides)
    bars = inputs.load_bars(conn, asof.to_pydatetime(), f.bars, asset_ids=ids.tolist(),
                            exclude=excl)
    empty = pd.DataFrame()
    macro = inputs.load_macro(conn, ["BAA10Y", "DGS10", "DGS3MO"], asof.to_pydatetime(),
                              f.market.macro_fixes)
    inp = build.BuildInputs(
        until=asof, assets=assets, bars=bars, actions=empty, earnings=empty, facts=empty,
        membership=empty, macro=macro, fomc=empty, cpi=empty, crypto=None,
    )  # fmt: skip
    sessions = build._sessions()
    ms = inputs.MacroState(macro)
    ms.advance(asof)
    prices = build.market_prices(build.Prepared(inp), f, sessions)
    return market.MarketState(asof=asof, macro=ms, prices=prices, sessions=sessions, cfg=f.market)


def with_vix(m: market.MarketState, vix_ticker: str, day: date, value: float) -> market.MarketState:
    """Clone of ``m`` whose ``vix_ticker`` row for ``day`` is ``value`` (added if absent)."""
    px = m.prices[vix_ticker]
    px = px[px["date"] != day]
    row = pd.DataFrame({"date": [day], "value": [value], "released_at": [m.asof]})
    prices = {**m.prices, vix_ticker: pd.concat([px, row], ignore_index=True)}
    return dataclasses.replace(m, prices=prices, _cache={})


def live_stress_score(conn, cfg: Settings, session_prev: date, vix_live: float) -> float:
    """Stress score of the ``session_prev`` build with its last ^VIX sample set to ``vix_live``.

    ``cfg`` is the Settings object. NaN if any component is NaN.
    """
    f = cfg.config.features
    m = with_vix(market_state_at(conn, cfg, session_prev), f.market.tickers["vix"],
                 session_prev, vix_live)
    return stress.stress_score(m, f.market, f.regime.stress)
