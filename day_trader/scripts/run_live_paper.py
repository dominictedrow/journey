"""Live / dry-run 1-minute paper day-trading runner (strictly PAPER_SIM_ONLY).

Usage:
    python scripts/run_live_paper.py --dry-run
"""

from __future__ import annotations

import argparse
import sys
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from dt.common.config import EXECUTION_MODE_LOCKED, load_settings
from dt.db.conn import connect_readonly, is_db_reachable
from dt.db.pm_bridge import (
    fetch_news_digests_pit,
    fetch_polymarket_pit,
    fetch_regime_and_macro_pit,
    fetch_sp500_priors_pit,
)
from dt.execution.executor import assert_paper_only_lock
from dt.execution.scod_gate import FeedHealth
from dt.features.book_adapter import from_tier_c_l1_vp
from dt.orchestrator.cycle import DayTraderEnsemble


def _build_synthetic_session_bars(n_bars: int = 64) -> pd.DataFrame:
    start = datetime(2026, 12, 23, 14, 31, tzinfo=UTC)  # 09:31 ET
    rng = np.random.default_rng(42)
    rets = rng.normal(0.0, 0.0003, size=n_bars)
    closes = 6050.0 * np.exp(np.cumsum(rets))
    rows = []
    for idx in range(n_bars):
        ts = start + timedelta(minutes=idx)
        c = float(closes[idx])
        rows.append(
            {
                "ts": ts - timedelta(minutes=1),
                "released_at": ts,
                "open": c - 0.25,
                "high": c + 0.75,
                "low": c - 0.75,
                "close": c,
                "volume": float(1500 + 100 * (idx % 10)),
            }
        )
    return pd.DataFrame(rows)


def run_dry_cycle(use_db_if_available: bool = True) -> dict[str, Any]:
    """Run one end-to-end 1m paper decision cycle and return structured diagnostics."""
    settings = load_settings()
    assert_paper_only_lock(
        execution_mode=settings.risk_exec.paper_lock.execution_mode,
        alpaca_url=settings.risk_exec.paper_lock.alpaca_paper_url,
    )

    ensemble = DayTraderEnsemble(settings)
    bars = _build_synthetic_session_bars(64)
    bar_idx = len(bars) - 1
    decision_ts = pd.Timestamp(bars.iloc[bar_idx]["released_at"]).to_pydatetime()
    last_close = float(bars.iloc[bar_idx]["close"])

    pm_regime: dict[str, Any] | None = None
    pm_priors: list[dict[str, Any]] | None = None
    polymarket: dict[str, dict[str, float]] | None = None
    news_events: list[dict[str, Any]] | None = None
    pm_connected = False

    if use_db_if_available and is_db_reachable(settings):
        with connect_readonly(settings) as conn:
            pm_regime = fetch_regime_and_macro_pit(conn, decision_ts)
            news_events = fetch_news_digests_pit(conn, decision_ts)
            polymarket = fetch_polymarket_pit(conn, decision_ts)
            pm_priors = fetch_sp500_priors_pit(conn, decision_ts)
            pm_connected = True

    l1_df = pd.DataFrame(
        [
            {
                "ts": decision_ts - timedelta(seconds=5),
                "released_at": decision_ts - timedelta(seconds=5),
                "kind": "quote",
                "bid_px": (last_close / 10.0) - 0.01,
                "bid_sz": 25.0,
                "ask_px": (last_close / 10.0) + 0.01,
                "ask_sz": 25.0,
                "trade_px": np.nan,
                "trade_sz": 0.0,
                "aggressor_side": 0,
            },
            {
                "ts": decision_ts - timedelta(seconds=1),
                "released_at": decision_ts - timedelta(seconds=1),
                "kind": "trade",
                "bid_px": (last_close / 10.0) - 0.01,
                "bid_sz": 30.0,
                "ask_px": (last_close / 10.0) + 0.01,
                "ask_sz": 20.0,
                "trade_px": (last_close / 10.0) + 0.01,
                "trade_sz": 10.0,
                "aggressor_side": 1,
            },
        ]
    )
    book = from_tier_c_l1_vp(
        l1_df,
        as_of_utc=decision_ts,
        spy_to_es_basis=0.0,
        bars_1m_df=bars,
    )
    health = FeedHealth(quote_age_s=1.0, bar_age_s=1.0)
    res = ensemble.step_1m_candle_close(
        es_bars=bars,
        bar_idx=bar_idx,
        book_snapshot=book,
        feed_health=health,
        pm_regime=pm_regime,
        pm_priors=pm_priors,
        polymarket=polymarket,
        news_events=news_events,
        deterministic=True,
    )
    return {
        "execution_mode": EXECUTION_MODE_LOCKED,
        "device": str(ensemble.device),
        "pm_bridge_connected": pm_connected,
        "decision_ts_utc": decision_ts.isoformat(),
        "raw_mode": res.raw_ticket.mode.name,
        "executed_mode": res.execution_record.executed_ticket.mode.name,
        "executed_contracts": res.execution_record.executed_ticket.contracts,
        "equity_usd": res.execution_record.equity_usd,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run day_trader 1-minute paper engine.")
    ap.add_argument("--dry-run", action="store_true", help="Run a single dry-run paper cycle")
    ap.add_argument("--no-db", action="store_true", help="Skip read-only PM DB bridge lookup")
    args = ap.parse_args(argv)

    summary = run_dry_cycle(use_db_if_available=not args.no_db)
    print(
        f"[day_trader] mode={summary['execution_mode']} device={summary['device']} "
        f"pm_bridge={summary['pm_bridge_connected']} raw={summary['raw_mode']} "
        f"exec={summary['executed_mode']} qty={summary['executed_contracts']} "
        f"equity=${summary['equity_usd']:.2f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
