"""Wave 4 T6 — Live Forward Paper Validation Runner for Portfolio Manager v2.1 (`PA3BRJ...`).

Isolated $1,000 paper-only execution & exit-reconciliation CLI:
  - Loads credentials strictly from ``portfolio_manager/v2/.env`` via ``AlpacaPaperClient.from_env()``.
  - Hard paper lock (``https://paper-api.alpaca.markets``, ``PK*`` key, ``PA*`` account) PLUS
    explicit cross-account contamination guard rejecting ``v1`` (``PA3BKC*``) and ``day_trader``
    (``PA3A19*``) accounts.
  - ``--mode reconcile``: Fast CPU-only reconciliation of ``OpenTradeLedger``, Day-14 closes, and
    one ``CryptoExitWatcher.step()`` cycle (safe to run every 15 minutes).
  - ``--mode rebalance`` (``--dry-run`` or ``--execute``): Appends latest live Alpaca daily equity
    & crypto bars in-memory (append-only; raw clean Parquets are never mutated), runs the full
    21-model ``v2.1`` ``load_kept_or_baseline_models`` pipeline, logs the run artifact under
    ``reports/t6_paper_runs/``, and (when ``--execute`` is passed) routes approved orders via
    ``OrderExecutor`` + arms watcher exits.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Sequence

import duckdb
import httpx
import pandas as pd
import yaml

V2_ROOT = Path(__file__).resolve().parents[2]
if str(V2_ROOT) not in sys.path:
    sys.path.insert(0, str(V2_ROOT))

from contracts.schemas import ORDER_BOOK_COLUMNS, coerce_utc_timestamps  # noqa: E402
from src.ingest.common import get_env_key  # noqa: E402
from src.live.orders import (  # noqa: E402
    DEFAULT_LEDGER_PATH,
    DEFAULT_RULES_PATH,
    AlpacaPaperClient,
    OpenTradeLedger,
    OrderExecutor,
    PaperLockError,
    load_order_rules,
)
from src.live.orders import OrderIntent as BrokerOrderIntent  # noqa: E402
from src.live.run import (  # noqa: E402
    PortfolioPipelineRunner,
    load_kept_or_baseline_models,
)
from src.live.watcher import (  # noqa: E402
    ALPACA_DATA_BASE_URL,
    DEFAULT_STATE_PATH,
    AlpacaPaperCryptoClient,
    CryptoExitWatcher,
    WatcherConfig,
)
from src.paths import CONFIGS_DIR, DATA_CLEAN_DIR, MODELS_DIR, REPORTS_DIR  # noqa: E402

logger = logging.getLogger("pm_v2.t6_paper")

# Explicit cross-account contamination guard: v2 T6 must NEVER touch v1 or day_trader accounts.
FORBIDDEN_ACCOUNT_PREFIXES: tuple[str, ...] = ("PA3BKC", "PA3A19")
T6_RUNS_DIR = REPORTS_DIR / "t6_paper_runs"


def verify_isolated_v2_account(acct: dict[str, Any]) -> str:
    """Verify paper account starts with PA and does not belong to v1 or day_trader."""
    acct_num = str(acct.get("account_number") or "").strip().upper()
    if not acct_num.startswith("PA"):
        raise PaperLockError(f"Refusing non-paper account number: {acct_num!r}")
    for forbidden in FORBIDDEN_ACCOUNT_PREFIXES:
        if acct_num.startswith(forbidden):
            raise PaperLockError(
                f"Cross-account contamination guard tripped: account {acct_num[:6]}... belongs to another pipeline!"
            )
    return acct_num


def _fetch_latest_alpaca_bars_in_memory(
    *,
    symbols: list[str],
    crypto_symbols: list[str],
    start_utc: datetime,
    end_utc: datetime,
) -> pd.DataFrame:
    """Fetch recent daily bars from Alpaca Data API strictly in-memory (raw parquets untouched)."""
    key_id = get_env_key("ALPACA_API_KEY_ID") or ""
    secret = get_env_key("ALPACA_API_SECRET_KEY") or ""
    if not key_id or not secret:
        return pd.DataFrame(columns=["asset_id", "event_time", "known_time", "field", "value", "source"])

    headers = {"APCA-API-KEY-ID": key_id, "APCA-API-SECRET-KEY": secret}
    rows: list[dict[str, Any]] = []
    start_iso = start_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    end_iso = end_utc.strftime("%Y-%m-%dT%H:%M:%SZ")

    with httpx.Client(timeout=20.0, headers=headers) as client:
        # Equities in batches of 50 (free IEX feed)
        for i in range(0, len(symbols), 50):
            batch = symbols[i : i + 50]
            try:
                resp = client.get(
                    f"{ALPACA_DATA_BASE_URL}/v2/stocks/bars",
                    params={
                        "symbols": ",".join(batch),
                        "timeframe": "1Day",
                        "start": start_iso,
                        "end": end_iso,
                        "adjustment": "split",
                        "feed": "iex",
                        "limit": 10000,
                    },
                )
                if resp.status_code != 200:
                    continue
                bars_map = resp.json().get("bars", {}) or {}
                for sym, bar_list in bars_map.items():
                    for b in bar_list or []:
                        ts = pd.Timestamp(b["t"]).tz_convert("UTC")
                        # Market-close known_time = 21:00 UTC on bar date
                        kt = ts.normalize() + pd.Timedelta(hours=21)
                        if kt > pd.Timestamp(end_utc):
                            continue
                        for fld, key in (
                            ("open_1d", "o"),
                            ("high_1d", "h"),
                            ("low_1d", "l"),
                            ("close_1d", "c"),
                            ("volume_1d", "v"),
                        ):
                            val = b.get(key)
                            if val is not None:
                                rows.append(
                                    {
                                        "asset_id": str(sym),
                                        "event_time": ts,
                                        "known_time": kt,
                                        "field": fld,
                                        "value": float(val),
                                        "source": "alpaca_live_iex",
                                    }
                                )
            except Exception as exc:
                logger.warning("Live equity bar fetch batch %d failed (continuing with clean parquet): %s", i, exc)

        # Crypto daily bars
        if crypto_symbols:
            try:
                resp = client.get(
                    f"{ALPACA_DATA_BASE_URL}/v1beta3/crypto/us/bars",
                    params={
                        "symbols": ",".join(crypto_symbols),
                        "timeframe": "1Day",
                        "start": start_iso,
                        "end": end_iso,
                        "limit": 10000,
                    },
                )
                if resp.status_code == 200:
                    bars_map = resp.json().get("bars", {}) or {}
                    for sym, bar_list in bars_map.items():
                        for b in bar_list or []:
                            ts = pd.Timestamp(b["t"]).tz_convert("UTC")
                            kt = ts + pd.Timedelta(days=1)
                            if kt > pd.Timestamp(end_utc):
                                continue
                            for fld, key in (
                                ("open_1d", "o"),
                                ("high_1d", "h"),
                                ("low_1d", "l"),
                                ("close_1d", "c"),
                                ("volume_1d", "v"),
                            ):
                                val = b.get(key)
                                if val is not None:
                                    rows.append(
                                        {
                                            "asset_id": str(sym),
                                            "event_time": ts,
                                            "known_time": kt,
                                            "field": fld,
                                            "value": float(val),
                                            "source": "alpaca_live_crypto",
                                        }
                                    )
            except Exception as exc:
                logger.warning("Live crypto bar fetch failed (continuing with clean parquet): %s", exc)

    if not rows:
        return pd.DataFrame(columns=["asset_id", "event_time", "known_time", "field", "value", "source"])
    df = pd.DataFrame(rows)
    return coerce_utc_timestamps(df, ("event_time", "known_time"))


def _load_live_pit_tables(
    *,
    run_time: pd.Timestamp,
    lookback_days: int = 420,
    fetch_live_bars: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame | None, list[str]]:
    """Load trailing PIT clean tables + optional fresh in-memory Alpaca daily bars."""
    con = duckdb.connect()
    con.execute("SET TimeZone='UTC'")
    rt_iso = run_time.isoformat()
    lb_iso = (run_time - pd.Timedelta(days=lookback_days)).isoformat()

    series_daily = str(DATA_CLEAN_DIR / "series_daily.parquet")
    series_df = con.execute(
        """
        SELECT asset_id, event_time, known_time, field, value, source
        FROM read_parquet(?)
        WHERE known_time >= ? AND known_time <= ?
        """,
        [series_daily, lb_iso, rt_iso],
    ).df()
    series_df = coerce_utc_timestamps(series_df, ("event_time", "known_time"))

    # Also load macro/sparse series from series.parquet if separate
    series_full = DATA_CLEAN_DIR / "series.parquet"
    if series_full.is_file():
        macro_df = con.execute(
            """
            SELECT asset_id, event_time, known_time, field, value, source
            FROM read_parquet(?)
            WHERE field NOT IN ('open_1d', 'high_1d', 'low_1d', 'close_1d', 'volume_1d',
                                'open_30m', 'high_30m', 'low_30m', 'close_30m', 'volume_30m',
                                'open_2h', 'high_2h', 'low_2h', 'close_2h', 'volume_2h')
              AND known_time >= ? AND known_time <= ?
            """,
            [str(series_full), (run_time - pd.Timedelta(days=900)).isoformat(), rt_iso],
        ).df()
        if not macro_df.empty:
            macro_df = coerce_utc_timestamps(macro_df, ("event_time", "known_time"))
            series_df = pd.concat([series_df, macro_df], ignore_index=True)

    # Load PIT S&P 500 membership
    mem_path = DATA_CLEAN_DIR / "sp500_membership.parquet"
    membership_df = pd.read_parquet(mem_path) if mem_path.is_file() else None

    assets_cfg = yaml.safe_load((CONFIGS_DIR / "assets.yaml").read_text(encoding="utf-8"))
    crypto_syms = list(assets_cfg.get("crypto_core", [])) + list(assets_cfg.get("crypto_alts_candidates", []))
    eq_syms = sorted(
        {
            str(a)
            for a in series_df.loc[series_df["field"] == "close_1d", "asset_id"].astype(str).unique()
            if "/" not in str(a)
        }
    )

    if fetch_live_bars:
        max_existing = series_df["known_time"].max() if not series_df.empty else (run_time - pd.Timedelta(days=14))
        fetch_start = max(max_existing - pd.Timedelta(days=3), run_time - pd.Timedelta(days=30)).to_pydatetime()
        live_bars = _fetch_latest_alpaca_bars_in_memory(
            symbols=eq_syms,
            crypto_symbols=crypto_syms,
            start_utc=fetch_start,
            end_utc=run_time.to_pydatetime(),
        )
        if not live_bars.empty:
            series_df = pd.concat([series_df, live_bars], ignore_index=True)
            logger.info("Appended %d fresh live Alpaca bar rows in-memory.", len(live_bars))

    # Articles (trailing 45 days)
    art_path = DATA_CLEAN_DIR / "articles.parquet"
    art_lb = (run_time - pd.Timedelta(days=45)).isoformat()
    if art_path.is_file():
        articles_df = con.execute(
            "SELECT * FROM read_parquet(?) WHERE known_time >= ? AND known_time <= ?",
            [str(art_path), art_lb, rt_iso],
        ).df()
        articles_df = coerce_utc_timestamps(articles_df, ("published_time", "known_time"))
    else:
        articles_df = pd.DataFrame(
            columns=["article_id", "published_time", "known_time", "source", "title", "body", "symbols"]
        )

    # Order book (empty schema fallback when no live L2 snapshot)
    ob_df = pd.DataFrame(columns=list(ORDER_BOOK_COLUMNS))
    ob_df = coerce_utc_timestamps(ob_df, ("time",))
    return series_df, articles_df, ob_df, membership_df, eq_syms + crypto_syms


def run_reconcile(
    *,
    ledger_path: Path = DEFAULT_LEDGER_PATH,
    state_path: Path = DEFAULT_STATE_PATH,
    rules_path: Path = DEFAULT_RULES_PATH,
) -> dict[str, Any]:
    """Reconcile open trade ledger, close Day-14 due positions, and run 1 watcher cycle."""
    now = datetime.now(UTC)
    with AlpacaPaperClient.from_env() as broker:
        acct = broker.get_account()
        acct_num = verify_isolated_v2_account(acct)
        ledger = OpenTradeLedger(ledger_path)
        executor = OrderExecutor(broker, ledger=ledger, rules=load_order_rules(rules_path))
        transitions = executor.reconcile_ledger(now_utc=now)
        due_results = executor.close_due_positions(now_utc=now, run_id=f"t6_reconcile_{now.strftime('%Y%m%d%H%M')}")

    watcher_status = "skipped"
    watcher_events = 0
    try:
        with AlpacaPaperCryptoClient.from_env() as crypto_client:
            watcher = CryptoExitWatcher(
                crypto_client,
                config=WatcherConfig(),
                state_path=state_path,
                rules_path=rules_path,
            )
            watcher.sync_from_trade_ledger(ledger_path)
            w_res = watcher.step(now_utc=now)
            watcher_status = w_res.status
            watcher_events = len(w_res.events)
    except Exception as exc:
        watcher_status = f"error:{type(exc).__name__}"
        logger.warning("Watcher reconciliation step warning: %s", exc)

    summary = {
        "mode": "reconcile",
        "timestamp_utc": now.isoformat(),
        "account_prefix": f"{acct_num[:6]}...",
        "equity_usd": float(acct.get("equity", 0.0)),
        "cash_usd": float(acct.get("cash", 0.0)),
        "ledger_transitions": transitions,
        "day14_closed": [{"symbol": r.symbol, "status": r.status, "reason": r.reason} for r in due_results],
        "watcher_status": watcher_status,
        "watcher_events": watcher_events,
    }
    return summary


def run_rebalance(
    *,
    execute: bool = False,
    device: str = "cuda:0",
    fetch_live_bars: bool = True,
    ledger_path: Path = DEFAULT_LEDGER_PATH,
    state_path: Path = DEFAULT_STATE_PATH,
    rules_path: Path = DEFAULT_RULES_PATH,
) -> dict[str, Any]:
    """Run full 21-model v2.1 inference and optionally submit approved paper orders to PA3BRJ..."""
    t0 = time.perf_counter()
    now = datetime.now(UTC)
    rt = pd.Timestamp(now).tz_convert("UTC")
    run_id = f"v21_t6_{now.strftime('%Y%m%d_%H%M%S')}"

    # 1. Verify isolated PA3BRJ paper account + fetch live positions/equity/cash
    with AlpacaPaperClient.from_env() as broker:
        acct = broker.get_account()
        acct_num = verify_isolated_v2_account(acct)
        equity_usd = float(acct.get("equity", 1000.0))
        cash_usd = float(acct.get("cash", equity_usd))
        raw_positions = broker.get_positions()
        open_positions = [
            {
                "asset_id": str(p.get("symbol", "")),
                "qty": float(p.get("qty", 0.0)),
                "market_value": float(p.get("market_value", 0.0)),
                "side": str(p.get("side", "long")),
            }
            for p in raw_positions
        ]

        # Reconcile ledger & close any Day-14 due positions before sizing new entries
        ledger = OpenTradeLedger(ledger_path)
        executor = OrderExecutor(broker, ledger=ledger, rules=load_order_rules(rules_path))
        reconcile_tx = executor.reconcile_ledger(now_utc=now)
        due_results = executor.close_due_positions(now_utc=now, run_id=f"{run_id}_day14") if execute else []

        # 2. Load trailing PIT tables + live Alpaca daily bars in-memory
        series_df, articles_df, ob_df, membership_df, _ = _load_live_pit_tables(
            run_time=rt,
            fetch_live_bars=fetch_live_bars,
        )

        # 3. Load all 21 v2.1 models (13 KEEP + 8 live baseline adapters)
        models = load_kept_or_baseline_models(
            MODELS_DIR / "wave3",
            baselines_dir=MODELS_DIR / "wave3_baselines",
            reports_dir=REPORTS_DIR,
            device=device,
        )
        routing = {mid: type(m).__name__ for mid, m in models.items()}
        runner = PortfolioPipelineRunner(models=models, device=device)

        # 4. Run full 21-model v2.1 live inference
        pipe_res = runner.run(
            series_df=series_df,
            articles_df=articles_df,
            order_book_df=ob_df,
            run_time=rt,
            fold_id="live",
            account_equity_usd=equity_usd,
            cash_usd=cash_usd,
            open_positions=open_positions,
            membership_df=membership_df,
            enforce_oof_gap=False,
        )

        order_outcomes: list[dict[str, Any]] = []
        if execute:
            assets_cfg = yaml.safe_load((CONFIGS_DIR / "assets.yaml").read_text(encoding="utf-8"))
            alt_set = set(assets_cfg.get("crypto_alts_candidates", []))
            for intent in pipe_res.order_intents:
                b_intent = BrokerOrderIntent.from_pipeline_intent(
                    intent,
                    run_id=run_id,
                    entry_time_utc=now,
                    is_alt_coin=(intent.symbol in alt_set),
                    crypto_risk_unlocked=pipe_res.alts_unlocked,
                )
                o_res = executor.open_position(b_intent, now_utc=now)
                order_outcomes.append(
                    {
                        "symbol": o_res.symbol,
                        "status": o_res.status,
                        "reason": o_res.reason,
                        "side": o_res.side,
                        "qty": str(o_res.qty) if o_res.qty is not None else None,
                        "order_id": o_res.order_id,
                        "client_order_id": o_res.client_order_id,
                    }
                )

    # 5. Arm watcher exits immediately if orders were executed
    watcher_status = "dry_run_skipped"
    if execute:
        try:
            with AlpacaPaperCryptoClient.from_env() as crypto_client:
                watcher = CryptoExitWatcher(
                    crypto_client,
                    config=WatcherConfig(),
                    state_path=state_path,
                    rules_path=rules_path,
                )
                watcher.sync_from_trade_ledger(ledger_path)
                watcher_status = watcher.step(now_utc=now).status
        except Exception as exc:
            watcher_status = f"error:{type(exc).__name__}"

    T6_RUNS_DIR.mkdir(parents=True, exist_ok=True)
    pipe_summary = pipe_res.to_summary_dict()
    payload = {
        "run_id": run_id,
        "mode": "execute" if execute else "dry_run",
        "timestamp_utc": now.isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "account_prefix": f"{acct_num[:6]}...",
        "equity_usd": equity_usd,
        "cash_usd": cash_usd,
        "n_open_positions": len(open_positions),
        "reconcile_transitions": reconcile_tx,
        "day14_closed": [{"symbol": r.symbol, "status": r.status, "reason": r.reason} for r in due_results],
        "n_models_emitted": pipe_summary["n_models_emitted"],
        "effective_market_switches": pipe_summary["effective_market_switches"],
        "alts_unlocked": pipe_summary["alts_unlocked"],
        "n_order_intents": pipe_summary["n_order_intents"],
        "order_intents": pipe_summary["order_intents"],
        "order_outcomes": order_outcomes,
        "watcher_status": watcher_status,
        "routing_summary": {k: v for k, v in sorted(routing.items())},
    }
    out_path = T6_RUNS_DIR / f"{run_id}.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    payload["report_path"] = str(out_path)
    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Portfolio Manager v2.1 T6 live forward paper runner (PA3BRJ...).")
    parser.add_argument("--mode", choices=("rebalance", "reconcile"), default="rebalance")
    parser.add_argument("--execute", action="store_true", help="Actually submit approved paper orders to PA3BRJ...")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--no-live-bars", action="store_true", help="Skip live Alpaca bar fetch (offline test).")
    parser.add_argument("--ledger-path", type=Path, default=DEFAULT_LEDGER_PATH)
    parser.add_argument("--state-path", type=Path, default=DEFAULT_STATE_PATH)
    parser.add_argument("--rules-path", type=Path, default=DEFAULT_RULES_PATH)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = build_arg_parser().parse_args(argv)
    if args.mode == "reconcile":
        res = run_reconcile(
            ledger_path=args.ledger_path,
            state_path=args.state_path,
            rules_path=args.rules_path,
        )
    else:
        res = run_rebalance(
            execute=bool(args.execute),
            device=args.device,
            fetch_live_bars=(not args.no_live_bars),
            ledger_path=args.ledger_path,
            state_path=args.state_path,
            rules_path=args.rules_path,
        )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
