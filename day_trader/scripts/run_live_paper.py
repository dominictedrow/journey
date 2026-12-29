"""Live RTH / dry-run 1-minute paper day-trading runner (strictly PAPER_SIM_ONLY).

Usage:
    python scripts/run_live_paper.py --dry-run
    python scripts/run_live_paper.py --verify-account
    python scripts/run_live_paper.py --live-rth
"""

from __future__ import annotations

import argparse
import json
import logging
import signal
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dt.common.config import EXECUTION_MODE_LOCKED, load_settings
from dt.common.paths import dt_path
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
from dt.orchestrator.live_session import LiveRthSessionDaemon, verify_isolated_paper_account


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


def run_dry_cycle(
    use_db_if_available: bool = True,
    checkpoint_dir: Path | str | None = None,
    *,
    device: str | None = None,
) -> dict[str, Any]:
    """Run one end-to-end 1m paper decision cycle and return structured diagnostics."""
    settings = load_settings(prefer_local_env=True)
    assert_paper_only_lock(
        execution_mode=settings.risk_exec.paper_lock.execution_mode,
        alpaca_url=settings.risk_exec.paper_lock.alpaca_paper_url,
    )

    if checkpoint_dir is not None:
        ckpt_path: Path | None = dt_path(checkpoint_dir)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint directory not found: {ckpt_path}")
    else:
        default_graphormer = dt_path("models/exp032/graphormer.pt")
        ckpt_path = default_graphormer.parent if default_graphormer.exists() else None

    ensemble = DayTraderEnsemble(
        settings,
        device=device,
        connect_alpaca=False,
        checkpoint_dir=ckpt_path,
    )
    bars = _build_synthetic_session_bars(64)
    bar_idx = len(bars) - 1
    decision_ts = pd.Timestamp(bars.iloc[bar_idx]["released_at"]).to_pydatetime()
    last_close = float(bars.iloc[bar_idx]["close"])
    spy_market_price = last_close / 10.0
    spy_spread_ticks = 2.0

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
                "bid_px": spy_market_price - 0.01,
                "bid_sz": 25.0,
                "ask_px": spy_market_price + 0.01,
                "ask_sz": 25.0,
                "trade_px": np.nan,
                "trade_sz": 0.0,
                "aggressor_side": 0,
            },
            {
                "ts": decision_ts - timedelta(seconds=1),
                "released_at": decision_ts - timedelta(seconds=1),
                "kind": "trade",
                "bid_px": spy_market_price - 0.01,
                "bid_sz": 30.0,
                "ask_px": spy_market_price + 0.01,
                "ask_sz": 20.0,
                "trade_px": spy_market_price + 0.01,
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
        execution_market_price=spy_market_price,
        execution_spread_ticks=spy_spread_ticks,
        deterministic=True,
    )
    return {
        "execution_mode": EXECUTION_MODE_LOCKED,
        "device": str(ensemble.device),
        "checkpoint_loaded": ckpt_path is not None,
        "pm_bridge_connected": pm_connected,
        "decision_ts_utc": decision_ts.isoformat(),
        "market_price": spy_market_price,
        "raw_mode": res.raw_ticket.mode.name,
        "executed_mode": res.execution_record.executed_ticket.mode.name,
        "executed_contracts": res.execution_record.executed_ticket.contracts,
        "equity_usd": res.execution_record.equity_usd,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run day_trader 1-minute paper engine.")
    ap.add_argument("--dry-run", action="store_true", help="Run a single dry-run paper cycle")
    ap.add_argument(
        "--verify-account",
        action="store_true",
        help="Verify isolated PA3A19 Alpaca PAPER account and exit",
    )
    ap.add_argument(
        "--live-rth",
        action="store_true",
        help="Run the live RTH 1-minute paper session daemon",
    )
    ap.add_argument(
        "--checkpoint-dir",
        type=str,
        default=None,
        help="Optional model bundle checkpoint directory override",
    )
    ap.add_argument(
        "--device",
        type=str,
        default=None,
        help="Optional torch device override (e.g. cpu or cuda:0)",
    )
    ap.add_argument(
        "--max-cycles",
        type=int,
        default=None,
        help="Optional maximum number of 1m decision cycles to run",
    )
    ap.add_argument(
        "--no-ws",
        action="store_true",
        help="Disable background IEX L1 WebSocket stream",
    )
    ap.add_argument(
        "--no-db",
        action="store_true",
        help="Skip TimescaleDB writes and read-only PM DB bridge lookups",
    )
    args = ap.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

    if args.verify_account:
        settings = load_settings(prefer_local_env=True)
        acct_summary = verify_isolated_paper_account(settings)
        print(json.dumps(acct_summary, sort_keys=True))
        return 0

    if args.live_rth:
        settings = load_settings(prefer_local_env=True)
        daemon = LiveRthSessionDaemon(
            settings,
            checkpoint_dir=args.checkpoint_dir,
            device=args.device,
            enable_ws_stream=not args.no_ws,
            use_db=not args.no_db,
        )

        def _handle_stop(_signum: int, _frame: Any) -> None:
            daemon.request_stop()

        prev_sigint = signal.getsignal(signal.SIGINT)
        prev_sigterm = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGINT, _handle_stop)
        signal.signal(signal.SIGTERM, _handle_stop)
        try:
            session_summary = daemon.run_session(max_cycles=args.max_cycles)
        finally:
            signal.signal(signal.SIGINT, prev_sigint)
            signal.signal(signal.SIGTERM, prev_sigterm)

        print(json.dumps(session_summary, sort_keys=True))
        return 0

    summary = run_dry_cycle(
        use_db_if_available=not args.no_db,
        checkpoint_dir=args.checkpoint_dir,
        device=args.device,
    )
    print(
        f"[day_trader] mode={summary['execution_mode']} device={summary['device']} "
        f"ckpt={summary['checkpoint_loaded']} pm_bridge={summary['pm_bridge_connected']} "
        f"px=${summary['market_price']:.2f} raw={summary['raw_mode']} "
        f"exec={summary['executed_mode']} qty={summary['executed_contracts']} "
        f"equity=${summary['equity_usd']:.2f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
