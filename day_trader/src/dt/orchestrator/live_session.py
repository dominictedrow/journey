"""Live RTH 1-minute session daemon, append-only DB writers, and paper account guard."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import logging
import math
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psycopg
import websockets

from dt.collect.alpaca_sip_iex import AlpacaSipCollector, IexL1Event, IexL1StreamParser
from dt.collect.yahoo_intraday import YahooIntradayPoller
from dt.common.calendar import ET, IntradaySessionCalendar, _parse_hhmm
from dt.common.config import EXECUTION_MODE_LOCKED, DtSettings, load_settings
from dt.common.paths import dt_path
from dt.common.schemas import OrderMode, OrderTicket
from dt.db.conn import connect as default_connect
from dt.db.conn import connect_readonly as default_connect_readonly
from dt.db.pm_bridge import (
    fetch_news_digests_pit,
    fetch_polymarket_pit,
    fetch_regime_and_macro_pit,
    fetch_sp500_priors_pit,
)
from dt.execution.alpaca_paper import AlpacaPaperExecutionClient, BrokerRouteOutcome
from dt.execution.executor import ExecutionAuditRecord, assert_paper_only_lock
from dt.execution.scod_gate import FeedHealth
from dt.features.book_adapter import from_tier_c_l1_vp
from dt.features.pipeline import _causal_log_returns
from dt.orchestrator.cycle import DayTraderEnsemble

logger = logging.getLogger(__name__)


def _to_utc_dt(val: Any) -> datetime:
    if isinstance(val, pd.Timestamp):
        dt = val.to_pydatetime()
    elif isinstance(val, datetime):
        dt = val
    else:
        dt = pd.Timestamp(val).to_pydatetime()
    if dt.tzinfo is None:
        raise ValueError(f"Timestamp must be timezone-aware UTC; got {val!r}")
    return dt.astimezone(UTC)


def _opt_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        if pd.isna(val):
            return None
    except (TypeError, ValueError):
        pass
    fval = float(val)
    return fval if math.isfinite(fval) else None


def _opt_int(val: Any) -> int | None:
    fval = _opt_float(val)
    return int(fval) if fval is not None else None


def _invoke_connect(fn: Callable[..., Any], settings: DtSettings) -> Any:
    try:
        sig = inspect.signature(fn)
        accepts_pos = any(
            p.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.VAR_POSITIONAL,
            )
            for p in sig.parameters.values()
        )
        if not accepts_pos:
            return fn()
    except (TypeError, ValueError):
        pass
    return fn(settings)


@contextmanager
def _managed_conn(conn: Any) -> Iterator[Any]:
    if hasattr(conn, "__enter__") and hasattr(conn, "__exit__"):
        with conn as active:
            yield active
    else:
        try:
            yield conn
        finally:
            if hasattr(conn, "close"):
                conn.close()


def insert_l1_ticks(
    conn: Any,
    events: Sequence[IexL1Event],
    *,
    source: str = "alpaca_iex_ws",
) -> int:
    """Append-only batch insert of classified IEX L1 ticks/quotes into ``dt.raw_l1_ticks``."""
    if not events:
        return 0

    rows = [
        (
            str(ev.symbol).upper(),
            _to_utc_dt(ev.ts_utc),
            str(ev.kind),
            _opt_float(ev.bid_px),
            _opt_float(ev.bid_sz),
            _opt_float(ev.ask_px),
            _opt_float(ev.ask_sz),
            _opt_float(ev.trade_px),
            _opt_float(ev.trade_sz),
            int(ev.aggressor_side),
            str(source),
            _to_utc_dt(ev.released_at),
        )
        for ev in events
    ]
    query = """
        INSERT INTO dt.raw_l1_ticks (
            symbol, ts, kind, bid_px, bid_sz, ask_px, ask_sz,
            trade_px, trade_sz, aggressor_side, source, released_at
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    """
    with conn.cursor() as cur:
        cur.executemany(query, rows)
    conn.commit()
    return len(rows)


def insert_equity_1m_bars(conn: Any, df: pd.DataFrame) -> int:
    """Append-only batch insert of 1-minute equity/ETF bars into ``dt.raw_equity_1m``."""
    if df is None or df.empty:
        return 0

    rows: list[tuple[Any, ...]] = []
    for rec in df.to_dict("records"):
        ts_utc = _to_utc_dt(rec["ts"])
        rel_raw = rec.get("released_at")
        rel_utc = _to_utc_dt(rel_raw) if rel_raw is not None else (ts_utc + timedelta(minutes=1))
        rows.append(
            (
                str(rec["ticker"]).upper(),
                ts_utc,
                float(rec["open"]),
                float(rec["high"]),
                float(rec["low"]),
                float(rec["close"]),
                float(rec.get("volume", 0.0) or 0.0),
                _opt_float(rec.get("vwap")),
                _opt_int(rec.get("trade_count")),
                str(rec.get("source") or "alpaca_iex"),
                rel_utc,
            )
        )
    query = """
        INSERT INTO dt.raw_equity_1m (
            ticker, ts, open, high, low, close, volume,
            vwap, trade_count, source, released_at
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (ticker, ts, source) DO NOTHING
    """
    with conn.cursor() as cur:
        cur.executemany(query, rows)
    conn.commit()
    return len(rows)


def insert_futures_1m_bars(conn: Any, df: pd.DataFrame) -> int:
    """Append-only batch insert of 1-minute Yahoo futures/index bars into ``dt.raw_futures_1m``."""
    if df is None or df.empty:
        return 0

    rows: list[tuple[Any, ...]] = []
    for rec in df.to_dict("records"):
        ts_utc = _to_utc_dt(rec["ts"])
        rel_raw = rec.get("released_at")
        rel_utc = _to_utc_dt(rel_raw) if rel_raw is not None else (ts_utc + timedelta(minutes=1))
        is_roll = bool(rec.get("is_roll_adjusted", False))
        rows.append(
            (
                str(rec["symbol"]),
                ts_utc,
                float(rec["open"]),
                float(rec["high"]),
                float(rec["low"]),
                float(rec["close"]),
                float(rec.get("volume", 0.0) or 0.0),
                _opt_float(rec.get("vwap")),
                str(rec.get("source") or "yahoo_1m"),
                is_roll,
                rel_utc,
            )
        )
    query = """
        INSERT INTO dt.raw_futures_1m (
            symbol, ts, open, high, low, close, volume,
            vwap, source, is_roll_adjusted, released_at
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (symbol, ts, source, is_roll_adjusted) DO NOTHING
    """
    with conn.cursor() as cur:
        cur.executemany(query, rows)
    conn.commit()
    return len(rows)


def record_paper_execution_audit(
    conn: Any,
    record: ExecutionAuditRecord,
    *,
    limit_price: float | None = None,
) -> int | None:
    """Append non-noop paper order & fill audit rows to ``dt.paper_orders`` / ``dt.paper_fills``."""
    if record.execution_mode != EXECUTION_MODE_LOCKED:
        raise PermissionError(
            f"Paper ledger requires execution_mode={EXECUTION_MODE_LOCKED!r}, "
            f"got {record.execution_mode!r}"
        )

    raw_t = record.raw_ticket
    exec_t = record.executed_ticket
    if (
        raw_t.mode == OrderMode.HOLD
        and exec_t.mode == OrderMode.HOLD
        and record.position_before == record.position_after
    ):
        return None

    if exec_t.mode in (OrderMode.PASSIVE_LONG, OrderMode.MARKETABLE_LONG) or (
        exec_t.mode == OrderMode.FLATTEN and record.position_before < 0
    ):
        side = "buy"
    elif exec_t.mode in (OrderMode.PASSIVE_SHORT, OrderMode.MARKETABLE_SHORT) or (
        exec_t.mode == OrderMode.FLATTEN and record.position_before > 0
    ):
        side = "sell"
    else:
        side = "flat"

    decision_ts = _to_utc_dt(exec_t.decision_ts_utc)
    symbol = str(record.broker_symbol or exec_t.symbol)
    if record.client_order_id:
        cid = str(record.client_order_id)
    else:
        payload = (
            f"{decision_ts.isoformat()}|{symbol}|{exec_t.mode.name}|"
            f"{record.position_before}|{record.position_after}"
        )
        cid = f"dt-sim-{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:16]}"

    delta = int(record.position_after - record.position_before)
    contracts = max(0, int(exec_t.contracts)) if exec_t.contracts > 0 else abs(delta)
    if record.broker_action:
        status = str(record.broker_action)
    elif record.fill_price is not None and abs(delta) > 0:
        status = "filled"
    elif exec_t.mode == OrderMode.HOLD:
        status = "gated_hold"
    else:
        status = "working"

    order_sql = """
        INSERT INTO dt.paper_orders (
            client_order_id, decision_ts, symbol, mode, side, contracts,
            limit_price, stop_ticks, target_ticks, execution_mode, status, reason
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (client_order_id) DO NOTHING
        RETURNING order_id
    """
    fill_sql = """
        INSERT INTO dt.paper_fills (
            order_id, fill_ts, symbol, side, contracts,
            fill_price, fee_usd, slippage_ticks, execution_mode
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
    """

    order_id: int | None = None
    with conn.cursor() as cur:
        cur.execute(
            order_sql,
            (
                cid,
                decision_ts,
                symbol,
                exec_t.mode.name,
                side,
                contracts,
                _opt_float(limit_price),
                int(exec_t.stop_ticks),
                int(exec_t.target_ticks),
                EXECUTION_MODE_LOCKED,
                status,
                str(exec_t.reason or ""),
            ),
        )
        row = cur.fetchone()
        if row is not None:
            order_id = int(row[0])

        if order_id is not None and record.fill_price is not None and abs(delta) > 0:
            fill_side = "buy" if delta > 0 else "sell"
            fill_sym = str(record.broker_symbol or exec_t.symbol)
            cur.execute(
                fill_sql,
                (
                    order_id,
                    decision_ts,
                    fill_sym,
                    fill_side,
                    abs(delta),
                    float(record.fill_price),
                    float(record.fee_usd),
                    0.0,
                    EXECUTION_MODE_LOCKED,
                ),
            )

    conn.commit()
    return order_id


def verify_isolated_paper_account(
    settings: DtSettings,
    *,
    broker_client: Any | None = None,
) -> dict[str, Any]:
    """Verify Alpaca PAPER account lock and reject reserved ``portfolio_manager`` accounts."""
    key_id = (
        settings.secrets.alpaca_api_key_id.get_secret_value()
        if settings.secrets.alpaca_api_key_id is not None
        else None
    )
    secret_key = (
        settings.secrets.alpaca_api_secret_key.get_secret_value()
        if settings.secrets.alpaca_api_secret_key is not None
        else None
    )

    assert_paper_only_lock(
        execution_mode=settings.risk_exec.paper_lock.execution_mode,
        alpaca_url=settings.risk_exec.paper_lock.alpaca_paper_url,
        api_key_id=key_id,
    )

    owns_client = broker_client is None
    if owns_client:
        if not key_id:
            raise PermissionError("Missing ALPACA_API_KEY_ID for paper account verification")
        if not secret_key:
            raise PermissionError("Missing ALPACA_API_SECRET_KEY for paper account verification")
        client: Any = AlpacaPaperExecutionClient(
            api_key_id=key_id,
            api_secret_key=secret_key,
            base_url=settings.risk_exec.paper_lock.alpaca_paper_url,
        )
    else:
        client = broker_client

    try:
        acct = client.verify_paper_account()
        acct_num = str(acct.get("account_number") or "")
        assert_paper_only_lock(
            execution_mode=settings.risk_exec.paper_lock.execution_mode,
            alpaca_url=settings.risk_exec.paper_lock.alpaca_paper_url,
            api_key_id=key_id,
            account_id=acct_num,
        )
        for prefix in settings.data.live_session.forbidden_account_prefixes:
            if acct_num.startswith(prefix):
                raise PermissionError(
                    f"Forbidden cross-account contamination: {acct_num} matches "
                    f"reserved prefix {prefix}"
                )
        return {
            "account_number": acct_num,
            "equity": float(acct.get("equity") or 0.0),
            "buying_power": float(acct.get("buying_power") or 0.0),
            "status": str(acct.get("status") or ""),
            "execution_mode": EXECUTION_MODE_LOCKED,
        }
    finally:
        if owns_client and hasattr(client, "close"):
            client.close()


def is_within_rth_window(
    calendar: IntradaySessionCalendar,
    now_utc: datetime,
    *,
    warmup_start_et: str = "09:25",
    shutdown_delay_min: int = 1,
) -> bool:
    """Return True iff ``now_utc`` falls inside an XNYS session's warmup-to-shutdown window."""
    now_t = _to_utc_dt(now_utc)
    now_et = now_t.astimezone(ET)
    d = now_et.date()
    if not calendar.is_session(d):
        return False

    warmup_t = _parse_hhmm(warmup_start_et)
    warmup_utc = datetime.combine(d, warmup_t, tzinfo=ET).astimezone(UTC)
    _, close_utc = calendar.session_open_close_utc(d)
    end_utc = close_utc + timedelta(minutes=shutdown_delay_min)
    return warmup_utc <= now_t <= end_utc


def _align_close_asof(
    target_rel_us: np.ndarray,
    src_df: pd.DataFrame | None,
    fallback: np.ndarray | float,
) -> np.ndarray:
    """Causally align ``src_df['close']`` onto ``target_rel_us`` with ``released_at <= bar_ts``."""
    n = len(target_rel_us)
    if np.ndim(fallback) == 0:
        out = np.full(n, float(fallback), dtype=np.float64)
    else:
        out = np.asarray(fallback, dtype=np.float64).copy()

    if src_df is None or src_df.empty:
        return out

    src_us = np.array(
        [int(_to_utc_dt(x).timestamp() * 1_000_000) for x in src_df["released_at"]],
        dtype=np.int64,
    )
    src_closes = src_df["close"].to_numpy(dtype=np.float64)
    order = np.argsort(src_us, kind="mergesort")
    src_us = src_us[order]
    src_closes = src_closes[order]

    idx = np.searchsorted(src_us, target_rel_us, side="right") - 1
    valid = idx >= 0
    if np.any(valid):
        matched = src_closes[idx[valid]]
        finite = np.isfinite(matched) & (matched > 0.0)
        valid_indices = np.flatnonzero(valid)
        out[valid_indices[finite]] = matched[finite]
    return out


class LiveRthSessionDaemon:
    """Live RTH 1-minute paper trading daemon with IEX L1 streaming and hard 15:55 ET flatten."""

    def __init__(
        self,
        settings: DtSettings | None = None,
        *,
        checkpoint_dir: Path | str | None = None,
        device: str | None = None,
        connect_fn: Callable[..., Any] | None = None,
        readonly_connect_fn: Callable[..., Any] | None = None,
        broker_client: Any | None = None,
        sip_collector: AlpacaSipCollector | None = None,
        yahoo_poller: YahooIntradayPoller | None = None,
        enable_ws_stream: bool = True,
        use_db: bool = True,
    ) -> None:
        self.settings = settings or load_settings(prefer_local_env=True)
        self.live_cfg = self.settings.data.live_session

        key_id = (
            self.settings.secrets.alpaca_api_key_id.get_secret_value()
            if self.settings.secrets.alpaca_api_key_id is not None
            else None
        )
        assert_paper_only_lock(
            execution_mode=self.settings.risk_exec.paper_lock.execution_mode,
            alpaca_url=self.settings.risk_exec.paper_lock.alpaca_paper_url,
            api_key_id=key_id,
        )

        if checkpoint_dir is not None:
            resolved_ckpt = dt_path(checkpoint_dir)
            if not resolved_ckpt.exists():
                raise FileNotFoundError(f"Checkpoint directory does not exist: {resolved_ckpt}")
            ckpt_path: Path | None = resolved_ckpt
        else:
            default_ckpt = dt_path(self.live_cfg.default_checkpoint_dir)
            ckpt_path = default_ckpt if default_ckpt.exists() else None
        self.checkpoint_dir: Path | None = ckpt_path

        use_device = device or self.live_cfg.inference_device
        self.calendar = IntradaySessionCalendar(
            exchange=self.settings.data.calendar.exchange,
            flat_by_et=self.settings.risk_exec.cbf_qp.flat_by_et,
            early_flat_by_et=self.settings.risk_exec.cbf_qp.early_flat_by_et,
            moc_cutoff_et=self.settings.data.calendar.moc_cutoff_et,
        )

        connect_alpaca = (
            broker_client is None
            and self.settings.risk_exec.paper_lock.route_alpaca_paper_orders
        )
        self.ensemble = DayTraderEnsemble(
            self.settings,
            device=use_device,
            connect_alpaca=connect_alpaca,
            checkpoint_dir=ckpt_path,
        )
        if broker_client is not None:
            self.ensemble.executor.alpaca_broker = broker_client
        self._owns_broker = broker_client is None

        self._use_db = bool(use_db)
        self._connect_fn: Callable[..., Any] = connect_fn or default_connect
        self._readonly_connect_fn: Callable[..., Any] = (
            readonly_connect_fn or default_connect_readonly
        )

        self._owns_sip = sip_collector is None
        self.sip_collector = sip_collector or AlpacaSipCollector(self.settings)
        self._owns_yahoo = yahoo_poller is None
        self.yahoo_poller = yahoo_poller or YahooIntradayPoller(self.settings)

        self._enable_ws_stream = bool(enable_ws_stream)
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._ws_thread: threading.Thread | None = None

        self._l1_ring: deque[IexL1Event] = deque(maxlen=self.live_cfg.l1_ring_max_events)
        self._pending_ticks: list[IexL1Event] = []
        self._last_tick_flush_mono: float = time.monotonic()
        self._total_ticks_flushed: int = 0
        self._latest_quotes: dict[str, dict[str, Any]] = {}
        self._equity_bars: dict[str, pd.DataFrame] = {}
        self._futures_bars: dict[str, pd.DataFrame] = {}

    @property
    def max_buffer_bars(self) -> int:
        return max(int(self.live_cfg.history_bars_warmup) * 2, 320)

    def request_stop(self) -> None:
        """Signal the WebSocket streamer and session loop to stop cleanly."""
        self._stop_event.set()

    def close(self) -> None:
        """Close owned HTTP collectors and Alpaca paper broker client."""
        if self._owns_sip:
            self.sip_collector.close()
        if self._owns_yahoo:
            self.yahoo_poller.close()
        broker = self.ensemble.executor.alpaca_broker
        if self._owns_broker and broker is not None and hasattr(broker, "close"):
            broker.close()

    def _merge_bar_buffer(
        self,
        store: dict[str, pd.DataFrame],
        key: str,
        incoming: pd.DataFrame,
        *,
        as_of_utc: datetime,
    ) -> None:
        if incoming is None or incoming.empty:
            return
        df = incoming.copy()
        df["ts"] = pd.to_datetime(df["ts"], utc=True)
        df["released_at"] = pd.to_datetime(df["released_at"], utc=True)
        df = df[df["released_at"] <= as_of_utc]
        if df.empty:
            return

        with self._lock:
            existing = store.get(key)
            combined = pd.concat([existing, df], ignore_index=True) if existing is not None else df
            sort_cols = ["ts", "source"] if "source" in combined.columns else ["ts"]
            combined = (
                combined.sort_values(sort_cols, kind="mergesort")
                .drop_duplicates(subset=["ts"], keep="last")
                .sort_values("released_at", kind="mergesort")
            )
            if len(combined) > self.max_buffer_bars:
                combined = combined.iloc[-self.max_buffer_bars :]
            store[key] = combined.reset_index(drop=True)

    def ingest_l1_events(
        self,
        events: Sequence[IexL1Event],
        *,
        flush_force: bool = False,
    ) -> int:
        """Append L1 events to thread-safe ring buffer & quote cache, flushing batches to DB."""
        if not events and not flush_force:
            return 0

        should_flush = False
        with self._lock:
            for ev in events:
                self._l1_ring.append(ev)
                self._pending_ticks.append(ev)
                sym = str(ev.symbol).upper()
                rel_t = _to_utc_dt(ev.released_at)
                if (
                    ev.bid_px is not None
                    and ev.ask_px is not None
                    and ev.bid_px > 0.0
                    and ev.ask_px >= ev.bid_px
                ):
                    prev = self._latest_quotes.get(sym)
                    if prev is None or rel_t >= prev["released_at"]:
                        self._latest_quotes[sym] = {
                            "bid_px": float(ev.bid_px),
                            "ask_px": float(ev.ask_px),
                            "bid_sz": float(ev.bid_sz or 0.0),
                            "ask_sz": float(ev.ask_sz or 0.0),
                            "released_at": rel_t,
                        }

            now_mono = time.monotonic()
            if self._pending_ticks and (
                flush_force
                or len(self._pending_ticks) >= self.live_cfg.tick_flush_batch_size
                or (now_mono - self._last_tick_flush_mono) >= self.live_cfg.tick_flush_every_s
            ):
                should_flush = True

        if should_flush:
            self.flush_pending_ticks()
        return len(events)

    def flush_pending_ticks(self) -> int:
        """Flush buffered L1 ticks to ``dt.raw_l1_ticks`` if DB is enabled and reachable."""
        with self._lock:
            if not self._pending_ticks:
                return 0
            if not self._use_db:
                self._pending_ticks.clear()
                self._last_tick_flush_mono = time.monotonic()
                return 0
            batch = list(self._pending_ticks)
            self._pending_ticks.clear()
            self._last_tick_flush_mono = time.monotonic()

        try:
            with _managed_conn(_invoke_connect(self._connect_fn, self.settings)) as conn:
                inserted = insert_l1_ticks(conn, batch, source="alpaca_iex_ws")
            with self._lock:
                self._total_ticks_flushed += inserted
            return inserted
        except (psycopg.Error, OSError) as exc:
            logger.warning("Transient DB failure flushing %d L1 ticks: %s", len(batch), exc)
            with self._lock:
                merged = batch + self._pending_ticks
                self._pending_ticks = merged[-self.live_cfg.l1_ring_max_events :]
            return 0

    def start_ws_stream(self) -> None:
        """Launch background asyncio IEX L1 WebSocket thread."""
        if self._ws_thread is not None and self._ws_thread.is_alive():
            return
        if self._stop_event.is_set():
            return
        self._ws_thread = threading.Thread(
            target=self._ws_thread_main,
            name="dt-iex-l1-ws",
            daemon=True,
        )
        self._ws_thread.start()

    def stop_ws_stream(self, timeout_s: float = 5.0) -> None:
        """Stop background IEX L1 WebSocket thread cleanly."""
        self._stop_event.set()
        if self._ws_thread is not None and self._ws_thread.is_alive():
            self._ws_thread.join(timeout=timeout_s)
        self._ws_thread = None

    def _ws_thread_main(self) -> None:
        try:
            asyncio.run(self._ws_stream_loop())
        except Exception:
            if not self._stop_event.is_set():
                logger.exception("Unhandled error in IEX L1 WebSocket thread")

    async def _ws_stream_loop(self) -> None:
        ws_url = self.settings.data.tier_c_free.alpaca.ws_iex_url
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
        if not key_id.startswith("PK") or not secret:
            logger.warning("Skipping IEX L1 WS stream: paper PK credentials not configured")
            return

        symbols = [s.upper() for s in self.live_cfg.l1_symbols]
        parser = IexL1StreamParser()
        backoff_s = float(self.live_cfg.ws_reconnect_backoff_s)

        while not self._stop_event.is_set():
            try:
                async with websockets.connect(
                    ws_url,
                    open_timeout=10.0,
                    close_timeout=2.0,
                ) as ws:
                    await ws.send(json.dumps({"action": "auth", "key": key_id, "secret": secret}))
                    await ws.send(
                        json.dumps({"action": "subscribe", "quotes": symbols, "trades": symbols})
                    )
                    while not self._stop_event.is_set():
                        try:
                            frame = await asyncio.wait_for(ws.recv(), timeout=1.0)
                        except TimeoutError:
                            if (
                                time.monotonic() - self._last_tick_flush_mono
                            ) >= self.live_cfg.tick_flush_every_s:
                                self.flush_pending_ticks()
                            continue
                        rec_ts = datetime.now(UTC)
                        evs = parser.parse_frame(frame, receipt_utc=rec_ts)
                        if evs:
                            self.ingest_l1_events(evs)
            except Exception as exc:
                if self._stop_event.is_set():
                    break
                logger.warning(
                    "IEX L1 WebSocket disconnected (%s); reconnecting in %.1fs",
                    type(exc).__name__,
                    backoff_s,
                )
                rem = backoff_s
                while rem > 0.0 and not self._stop_event.is_set():
                    step = min(0.5, rem)
                    await asyncio.sleep(step)
                    rem -= step

    def warmup_history_from_db(self, as_of_utc: datetime) -> int:
        """Load trailing PIT 1m bars (``released_at <= as_of_utc``) from ``dt`` raw tables."""
        ref_utc = _to_utc_dt(as_of_utc)
        if not self._use_db:
            return 0

        limit_n = int(self.live_cfg.history_bars_warmup)
        etf_syms = list(dict.fromkeys(s.upper() for s in self.live_cfg.bar_poll_etfs))
        fut_syms = list(dict.fromkeys(self.settings.data.tier_c_free.yahoo.symbols))

        eq_sql = """
            SELECT ticker, ts, open, high, low, close, volume, vwap, trade_count, source,
                   released_at
            FROM (
                SELECT ticker, ts, open, high, low, close, volume, vwap, trade_count, source,
                       released_at,
                       ROW_NUMBER() OVER (
                           PARTITION BY ticker ORDER BY released_at DESC, source DESC
                       ) AS rn
                FROM dt.raw_equity_1m
                WHERE ticker = ANY(%s)
                  AND released_at <= %s
            ) sub
            WHERE rn <= %s
            ORDER BY ticker ASC, ts ASC
        """
        fut_sql = """
            SELECT symbol, ts, open, high, low, close, volume, vwap, source, is_roll_adjusted,
                   released_at
            FROM (
                SELECT symbol, ts, open, high, low, close, volume, vwap, source, is_roll_adjusted,
                       released_at,
                       ROW_NUMBER() OVER (
                           PARTITION BY symbol ORDER BY released_at DESC
                       ) AS rn
                FROM dt.raw_futures_1m
                WHERE symbol = ANY(%s)
                  AND released_at <= %s
            ) sub
            WHERE rn <= %s
            ORDER BY symbol ASC, ts ASC
        """

        total_rows = 0
        try:
            with _managed_conn(_invoke_connect(self._connect_fn, self.settings)) as conn:
                with conn.cursor() as cur:
                    cur.execute(eq_sql, (etf_syms, ref_utc, limit_n * 2))
                    eq_rows = cur.fetchall()
                    cur.execute(fut_sql, (fut_syms, ref_utc, limit_n))
                    fut_rows = cur.fetchall()
        except (psycopg.Error, OSError) as exc:
            logger.warning("Skipping DB history warmup (DB unreachable): %s", exc)
            return 0

        if eq_rows:
            eq_df = pd.DataFrame(
                eq_rows,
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
                ],
            )
            for ticker, grp in eq_df.groupby("ticker", sort=False):
                self._merge_bar_buffer(
                    self._equity_bars,
                    str(ticker).upper(),
                    grp,
                    as_of_utc=ref_utc,
                )
            total_rows += len(eq_df)

        if fut_rows:
            fut_df = pd.DataFrame(
                fut_rows,
                columns=[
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
                ],
            )
            for sym, grp in fut_df.groupby("symbol", sort=False):
                self._merge_bar_buffer(self._futures_bars, str(sym), grp, as_of_utc=ref_utc)
            total_rows += len(fut_df)

        return total_rows

    def poll_and_persist_1m_bars(self, as_of_utc: datetime) -> dict[str, int]:
        """Poll closed IEX, delayed SIP, and Yahoo 1m bars at ``as_of_utc`` and persist to DB."""
        ref_utc = _to_utc_dt(as_of_utc)
        etfs = [s.upper() for s in self.live_cfg.bar_poll_etfs]

        iex_df = pd.DataFrame()
        try:
            iex_df = self.sip_collector.fetch_bars_1m(
                etfs,
                ref_utc - timedelta(minutes=10),
                ref_utc,
                now_utc=ref_utc,
                feed="iex",
            )
            if not iex_df.empty:
                iex_df = iex_df[pd.to_datetime(iex_df["released_at"], utc=True) <= ref_utc]
        except Exception as exc:
            logger.warning("Transient IEX 1m bar poll failure at %s: %s", ref_utc.isoformat(), exc)
            iex_df = pd.DataFrame()

        sip_df = pd.DataFrame()
        try:
            sip_df = self.sip_collector.fetch_bars_1m(
                etfs,
                ref_utc - timedelta(minutes=45),
                ref_utc,
                now_utc=ref_utc,
                feed="sip",
            )
            if not sip_df.empty:
                sip_df = sip_df[pd.to_datetime(sip_df["released_at"], utc=True) <= ref_utc]
        except Exception as exc:
            logger.warning("Transient SIP 1m bar poll failure at %s: %s", ref_utc.isoformat(), exc)
            sip_df = pd.DataFrame()

        yahoo_frames: list[pd.DataFrame] = []
        yahoo_map: dict[str, pd.DataFrame] = {}
        try:
            yahoo_map = self.yahoo_poller.poll_all(range_str="1d", as_of_utc=ref_utc)
        except Exception as exc:
            logger.warning("Yahoo batch poll error (%s); retrying symbol-by-symbol", exc)
            if hasattr(self.yahoo_poller, "fetch_symbol"):
                for sym in self.settings.data.tier_c_free.yahoo.symbols:
                    try:
                        yahoo_map[sym] = self.yahoo_poller.fetch_symbol(
                            sym,
                            range_str="1d",
                            as_of_utc=ref_utc,
                        )
                    except Exception as sym_exc:
                        logger.warning("Yahoo poll failed for %s: %s", sym, sym_exc)

        for sym, ydf in yahoo_map.items():
            if ydf is not None and not ydf.empty:
                pit_ydf = ydf[pd.to_datetime(ydf["released_at"], utc=True) <= ref_utc]
                if not pit_ydf.empty:
                    yahoo_frames.append(pit_ydf)
                    self._merge_bar_buffer(self._futures_bars, str(sym), pit_ydf, as_of_utc=ref_utc)

        yahoo_df = pd.concat(yahoo_frames, ignore_index=True) if yahoo_frames else pd.DataFrame()

        if not iex_df.empty:
            for ticker, grp in iex_df.groupby("ticker", sort=False):
                self._merge_bar_buffer(
                    self._equity_bars,
                    str(ticker).upper(),
                    grp,
                    as_of_utc=ref_utc,
                )

        if not sip_df.empty:
            for ticker, grp in sip_df.groupby("ticker", sort=False):
                self._merge_bar_buffer(
                    self._equity_bars,
                    str(ticker).upper(),
                    grp,
                    as_of_utc=ref_utc,
                )

        if self._use_db and (not iex_df.empty or not sip_df.empty or not yahoo_df.empty):
            try:
                with _managed_conn(_invoke_connect(self._connect_fn, self.settings)) as conn:
                    if not iex_df.empty:
                        insert_equity_1m_bars(conn, iex_df)
                    if not sip_df.empty:
                        insert_equity_1m_bars(conn, sip_df)
                    if not yahoo_df.empty:
                        insert_futures_1m_bars(conn, yahoo_df)
            except (psycopg.Error, OSError) as exc:
                logger.warning("Transient DB persistence failure for 1m bars: %s", exc)

        return {
            "equity_iex_rows": int(len(iex_df)),
            "equity_sip_rows": int(len(sip_df)),
            "yahoo_rows": int(len(yahoo_df)),
        }

    def enforce_broker_flatten(
        self,
        as_of_utc: datetime,
        *,
        market_price: float = 585.0,
    ) -> BrokerRouteOutcome | None:
        """Force internal paper ledger and Alpaca paper broker flat (0 target units)."""
        t_utc = _to_utc_dt(as_of_utc)
        exec_obj = self.ensemble.executor
        flatten_ticket = OrderTicket(
            decision_ts_utc=t_utc,
            symbol=self.settings.risk_exec.paper_lock.default_contract,
            mode=OrderMode.FLATTEN,
            contracts=0,
            limit_offset_ticks=0,
            bracket_idx=0,
            stop_ticks=4,
            target_ticks=6,
            expected_edge_usd=0.0,
            cvar_95_usd=0.0,
            reason="hard_flat_by_close_guard",
        )

        if exec_obj.position_contracts != 0 or exec_obj.working_order is not None:
            exec_obj._apply_paper_fill(flatten_ticket, float(market_price), 1.0)
            eq = exec_obj._equity(float(market_price))
            exec_obj.peak_equity_usd = max(exec_obj.peak_equity_usd, eq)
            dd_pct = max(0.0, (exec_obj.peak_equity_usd - eq) / exec_obj.initial_cash_usd)
            mins_to_flat = self.calendar.minutes_to_flat(t_utc)
            self.ensemble.feedback = type(self.ensemble.feedback)(
                norm_position=0.0,
                raw_contracts=0,
                unrealized_pnl_bps=0.0,
                working_order_flag=0.0,
                working_order_age_bars=0.0,
                daily_drawdown_pct=float(dd_pct),
                time_to_1555_flat_norm=float(min(1.0, max(0.0, mins_to_flat / 385.0))),
                spread_to_vol_ratio=self.ensemble.feedback.spread_to_vol_ratio,
            )

        assert exec_obj.position_contracts == 0

        if exec_obj.alpaca_broker is None:
            return None

        return exec_obj.alpaca_broker.sync_target_ticket(
            flatten_ticket,
            target_signed_units=0,
            unit_shares=exec_obj.spec.unit_shares,
            market_price=float(market_price),
            tick_size=exec_obj.spec.tick_size,
            inverse_etf_symbol=exec_obj.paper_lock.inverse_etf_symbol,
        )

    def _pit_buffer_slice(
        self,
        store: dict[str, pd.DataFrame],
        key: str,
        t_utc: datetime,
    ) -> pd.DataFrame:
        with self._lock:
            df = store.get(key)
            if df is None or df.empty:
                return pd.DataFrame()
            rel = pd.to_datetime(df["released_at"], utc=True)
            sliced = df[rel <= t_utc].copy()
        if sliced.empty:
            return sliced
        return sliced.sort_values("released_at", kind="mergesort").reset_index(drop=True)

    def run_1m_decision(self, decision_ts_utc: datetime) -> dict[str, Any]:
        """Run one strictly PIT 1-minute candle-close ensemble decision and audit step."""
        t_utc = _to_utc_dt(decision_ts_utc)
        self.flush_pending_ticks()

        pm_regime: dict[str, Any] | None = None
        pm_priors: list[dict[str, Any]] | None = None
        polymarket: dict[str, dict[str, float]] | None = None
        news_events: list[dict[str, Any]] | None = None
        pm_connected = False

        if self._use_db:
            try:
                with _managed_conn(
                    _invoke_connect(self._readonly_connect_fn, self.settings)
                ) as ro_conn:
                    pm_schema = self.settings.data.db.pm_schema
                    pm_regime = fetch_regime_and_macro_pit(ro_conn, t_utc, pm_schema=pm_schema)
                    news_events = fetch_news_digests_pit(
                        ro_conn,
                        t_utc,
                        news_emb_dim=self.settings.models.cgcma.news_emb_dim,
                        max_events=self.settings.models.cgcma.max_events,
                        pm_schema=pm_schema,
                    )
                    polymarket = fetch_polymarket_pit(ro_conn, t_utc, pm_schema=pm_schema)
                    pm_priors = fetch_sp500_priors_pit(ro_conn, t_utc, pm_schema=pm_schema)
                    pm_connected = True
            except (psycopg.Error, OSError) as exc:
                logger.warning("PM read-only bridge unavailable at %s: %s", t_utc.isoformat(), exc)

        with self._lock:
            spy_l1 = [
                ev
                for ev in self._l1_ring
                if ev.symbol == "SPY" and _to_utc_dt(ev.released_at) <= t_utc
            ]
            cached_spy_q = self._latest_quotes.get("SPY")

        spy_df = self._pit_buffer_slice(self._equity_bars, "SPY", t_utc)
        es_raw_df = self._pit_buffer_slice(self._futures_bars, "ES=F", t_utc)
        ratio = float(self.settings.data.tier_c_free.yahoo.basis_ratio_spy_to_es)

        real_bar_timestamps: list[datetime] = []
        spy_bar_close: float | None = None
        if not spy_df.empty:
            spy_last_ts = _to_utc_dt(spy_df["released_at"].iloc[-1])
            real_bar_timestamps.append(spy_last_ts)
            spy_bar_close = float(spy_df["close"].iloc[-1])
        if not es_raw_df.empty:
            real_bar_timestamps.append(_to_utc_dt(es_raw_df["released_at"].iloc[-1]))

        critical_feed_missing = len(real_bar_timestamps) == 0
        bar_age_s = (
            max(0.0, (t_utc - max(real_bar_timestamps)).total_seconds())
            if real_bar_timestamps
            else float("inf")
        )

        spy_bid: float | None = None
        spy_ask: float | None = None
        latest_l1_ts: datetime | None = None
        latest_l1_px: float | None = None

        if spy_l1:
            latest_l1_ts = max(_to_utc_dt(ev.released_at) for ev in spy_l1)
            if spy_l1[-1].price > 0.0:
                latest_l1_px = float(spy_l1[-1].price)
            for ev in reversed(spy_l1):
                if (
                    ev.bid_px is not None
                    and ev.ask_px is not None
                    and ev.bid_px > 0.0
                    and ev.ask_px >= ev.bid_px
                ):
                    spy_bid = float(ev.bid_px)
                    spy_ask = float(ev.ask_px)
                    break
        elif cached_spy_q is not None and _to_utc_dt(cached_spy_q["released_at"]) <= t_utc:
            spy_bid = float(cached_spy_q["bid_px"])
            spy_ask = float(cached_spy_q["ask_px"])
            latest_l1_ts = _to_utc_dt(cached_spy_q["released_at"])

        spy_tick = float(self.settings.rl_train.contracts["SPY"].tick_size)
        if spy_bid is not None and spy_ask is not None:
            spy_mid = 0.5 * (spy_bid + spy_ask)
            spy_spread_ticks = max(1.0, (spy_ask - spy_bid) / spy_tick)
        elif spy_bar_close is not None and spy_bar_close > 0.0:
            spy_mid = spy_bar_close
            spy_spread_ticks = 1.0
        elif latest_l1_px is not None and latest_l1_px > 0.0:
            spy_mid = latest_l1_px
            spy_spread_ticks = 1.0
        elif not es_raw_df.empty:
            spy_mid = float(es_raw_df["close"].iloc[-1]) / ratio
            spy_spread_ticks = 1.0
        else:
            spy_mid = 585.0
            spy_spread_ticks = 1.0

        ws_quote_age_s = (
            max(0.0, (t_utc - latest_l1_ts).total_seconds())
            if latest_l1_ts is not None
            else float("inf")
        )
        quote_age_s = min(ws_quote_age_s, bar_age_s)

        if len(es_raw_df) >= 8:
            es_bars = (
                es_raw_df[["ts", "released_at", "open", "high", "low", "close", "volume"]]
                .copy()
                .reset_index(drop=True)
            )
        elif not spy_df.empty:
            es_bars = pd.DataFrame(
                {
                    "ts": pd.to_datetime(spy_df["ts"], utc=True).reset_index(drop=True),
                    "released_at": pd.to_datetime(
                        spy_df["released_at"], utc=True
                    ).reset_index(drop=True),
                    "open": spy_df["open"].to_numpy(dtype=np.float64) * ratio,
                    "high": spy_df["high"].to_numpy(dtype=np.float64) * ratio,
                    "low": spy_df["low"].to_numpy(dtype=np.float64) * ratio,
                    "close": spy_df["close"].to_numpy(dtype=np.float64) * ratio,
                    "volume": spy_df["volume"].to_numpy(dtype=np.float64),
                }
            )
        elif not es_raw_df.empty:
            es_bars = (
                es_raw_df[["ts", "released_at", "open", "high", "low", "close", "volume"]]
                .copy()
                .reset_index(drop=True)
            )
        else:
            es_bars = pd.DataFrame(
                columns=["ts", "released_at", "open", "high", "low", "close", "volume"]
            )

        if not es_bars.empty and _to_utc_dt(es_bars["released_at"].iloc[-1]) < t_utc:
            carry_px = float(es_bars["close"].iloc[-1])
            carry_row = pd.DataFrame(
                [
                    {
                        "ts": pd.Timestamp(t_utc - timedelta(minutes=1)),
                        "released_at": pd.Timestamp(t_utc),
                        "open": carry_px,
                        "high": carry_px,
                        "low": carry_px,
                        "close": carry_px,
                        "volume": 0.0,
                    }
                ]
            )
            es_bars = pd.concat([es_bars, carry_row], ignore_index=True)

        if len(es_bars) < 8:
            if es_bars.empty:
                ref_px = float(spy_mid * ratio)
                anchor_end = t_utc
                pad_n = 8
            else:
                ref_px = float(es_bars["open"].iloc[0])
                anchor_end = _to_utc_dt(es_bars["released_at"].iloc[0]) - timedelta(minutes=1)
                pad_n = 8 - len(es_bars)

            prefix_rows = []
            for k in range(pad_n):
                rel_k = anchor_end - timedelta(minutes=(pad_n - 1 - k))
                prefix_rows.append(
                    {
                        "ts": pd.Timestamp(rel_k - timedelta(minutes=1)),
                        "released_at": pd.Timestamp(rel_k),
                        "open": ref_px,
                        "high": ref_px,
                        "low": ref_px,
                        "close": ref_px,
                        "volume": 0.0,
                    }
                )
            prefix_df = pd.DataFrame(prefix_rows)
            es_bars = (
                prefix_df
                if es_bars.empty
                else pd.concat([prefix_df, es_bars], ignore_index=True)
            )

        target_rel_us = np.array(
            [int(_to_utc_dt(x).timestamp() * 1_000_000) for x in es_bars["released_at"]],
            dtype=np.int64,
        )
        es_closes = es_bars["close"].to_numpy(dtype=np.float64)

        spy_close = _align_close_asof(target_rel_us, spy_df, es_closes / ratio)

        zn_src = self._pit_buffer_slice(self._futures_bars, "ZN=F", t_utc)
        if zn_src.empty:
            zn_src = self._pit_buffer_slice(self._equity_bars, "TLT", t_utc)
        zn_close = _align_close_asof(target_rel_us, zn_src, 110.0)

        jpy_src = self._pit_buffer_slice(self._futures_bars, "6J=F", t_utc)
        if jpy_src.empty:
            jpy_src = self._pit_buffer_slice(self._equity_bars, "FXY", t_utc)
        jpy_close = _align_close_asof(target_rel_us, jpy_src, 0.0065)

        vix_src = self._pit_buffer_slice(self._futures_bars, "^VIX", t_utc)
        if vix_src.empty:
            vix_src = self._pit_buffer_slice(self._equity_bars, "VIXY", t_utc)
        vix_arr = _align_close_asof(target_rel_us, vix_src, 16.0)

        vix1d_src = self._pit_buffer_slice(self._futures_bars, "^VIX1D", t_utc)
        vix1d_arr = _align_close_asof(target_rel_us, vix1d_src, vix_arr)

        vix9d_src = self._pit_buffer_slice(self._futures_bars, "^VIX9D", t_utc)
        vix9d_arr = _align_close_asof(target_rel_us, vix9d_src, vix_arr)

        sector_syms = self.settings.data.exp032_backfill.sector_etfs
        spy_ret_fallback = _causal_log_returns(spy_close)
        sec_cols: list[np.ndarray] = []
        any_sector_bars = False
        for s_sym in sector_syms:
            s_df = self._pit_buffer_slice(self._equity_bars, s_sym.upper(), t_utc)
            if not s_df.empty:
                any_sector_bars = True
                s_closes = _align_close_asof(target_rel_us, s_df, spy_close)
                sec_cols.append(_causal_log_returns(s_closes))
            else:
                sec_cols.append(spy_ret_fallback)
        sector_returns = np.column_stack(sec_cols) if any_sector_bars else None

        spy_to_es_basis = float(es_closes[-1] - ratio * spy_mid)
        if spy_l1:
            l1_input: Sequence[IexL1Event] | pd.DataFrame = spy_l1
        elif not spy_df.empty:
            last_spy_rel = _to_utc_dt(spy_df["released_at"].iloc[-1])
            l1_input = pd.DataFrame(
                [
                    {
                        "ts": last_spy_rel,
                        "released_at": last_spy_rel,
                        "kind": "quote",
                        "event_label": "Quote_Modify",
                        "bid_px": max(0.01, spy_mid - 0.5 * spy_tick),
                        "bid_sz": 100.0,
                        "ask_px": spy_mid + 0.5 * spy_tick,
                        "ask_sz": 100.0,
                        "trade_px": np.nan,
                        "trade_sz": 0.0,
                        "aggressor_side": 0,
                    }
                ]
            )
        else:
            l1_input = ()

        book = from_tier_c_l1_vp(
            l1_input,
            as_of_utc=t_utc,
            spy_to_es_basis=spy_to_es_basis,
            basis_ratio=ratio,
            bars_1m_df=es_bars,
            calendar=self.calendar,
            cfg=self.settings.features.book_adapter,
        )

        feed_health = FeedHealth(
            quote_age_s=float(quote_age_s),
            bar_age_s=float(bar_age_s),
            critical_feed_missing=bool(critical_feed_missing),
        )
        cycle_res = self.ensemble.step_1m_candle_close(
            es_bars=es_bars,
            bar_idx=len(es_bars) - 1,
            book_snapshot=book,
            feed_health=feed_health,
            spy_close=spy_close,
            zn_close=zn_close,
            jpy_close=jpy_close,
            vix=vix_arr,
            vix1d=vix1d_arr,
            vix9d=vix9d_arr,
            sector_returns=sector_returns,
            pm_regime=pm_regime,
            pm_priors=pm_priors,
            polymarket=polymarket,
            news_events=news_events,
            execution_market_price=float(spy_mid),
            execution_spread_ticks=float(spy_spread_ticks),
            deterministic=True,
        )

        rec = cycle_res.execution_record
        order_id: int | None = None
        if self._use_db:
            limit_px: float | None = None
            if rec.executed_ticket.mode == OrderMode.PASSIVE_LONG:
                limit_px = float(spy_mid - rec.executed_ticket.limit_offset_ticks * spy_tick)
            elif rec.executed_ticket.mode == OrderMode.PASSIVE_SHORT:
                limit_px = float(spy_mid + rec.executed_ticket.limit_offset_ticks * spy_tick)
            try:
                with _managed_conn(_invoke_connect(self._connect_fn, self.settings)) as conn:
                    order_id = record_paper_execution_audit(conn, rec, limit_price=limit_px)
            except (psycopg.Error, OSError) as exc:
                logger.warning("Failed writing paper execution audit row: %s", exc)

        broker_action = rec.broker_action
        session_d = t_utc.astimezone(ET).date()
        if self.calendar.is_session(session_d) and t_utc >= self.calendar.flat_by_utc(session_d):
            flat_out = self.enforce_broker_flatten(t_utc, market_price=float(spy_mid))
            if flat_out is not None and broker_action != "flattened":
                broker_action = flat_out.action

        return {
            "decision_ts_utc": t_utc.isoformat(),
            "execution_mode": EXECUTION_MODE_LOCKED,
            "raw_mode": cycle_res.raw_ticket.mode.name,
            "executed_mode": rec.executed_ticket.mode.name,
            "executed_contracts": int(rec.executed_ticket.contracts),
            "position_after": int(rec.position_after),
            "market_price": float(spy_mid),
            "spread_ticks": float(spy_spread_ticks),
            "quote_age_s": float(quote_age_s),
            "bar_age_s": float(bar_age_s),
            "equity_usd": float(rec.equity_usd),
            "broker_action": broker_action,
            "order_id": order_id,
            "pm_bridge_connected": pm_connected,
            "scod_allow_new_risk": bool(rec.scod_verdict.allow_new_risk),
            "mahalanobis_dist": float(rec.scod_verdict.mahalanobis_dist),
        }

    def _sleep_until(
        self,
        target_utc: datetime,
        *,
        clock: Callable[[], datetime],
        poll_sleep_fn: Callable[[float], None],
    ) -> None:
        anchor_now = _to_utc_dt(clock())
        synthetic_elapsed = 0.0
        while not self._stop_event.is_set():
            cur_now = _to_utc_dt(clock())
            eff_now = max(cur_now, anchor_now + timedelta(seconds=synthetic_elapsed))
            rem = (target_utc - eff_now).total_seconds()
            if rem <= 0.0:
                break
            step = min(1.0, rem)
            poll_sleep_fn(step)
            after_now = _to_utc_dt(clock())
            if after_now <= cur_now:
                synthetic_elapsed += step

    def run_session(
        self,
        *,
        now_fn: Callable[[], datetime] | None = None,
        max_cycles: int | None = None,
        poll_sleep_fn: Callable[[float], None] = time.sleep,
    ) -> dict[str, Any]:
        """Execute the full RTH 1-minute session loop from warmup through flat-by-close."""
        clock = now_fn or (lambda: datetime.now(UTC))
        start_now = _to_utc_dt(clock())
        if not is_within_rth_window(
            self.calendar,
            start_now,
            warmup_start_et=self.live_cfg.warmup_start_et,
            shutdown_delay_min=self.live_cfg.shutdown_delay_min,
        ):
            return {
                "status": "outside_rth_window",
                "cycles_run": 0,
                "account_number": None,
            }

        session_date = start_now.astimezone(ET).date()
        account_number: str | None = None
        cycles_run = 0
        last_decision: dict[str, Any] | None = None
        last_close_ts: datetime = start_now

        try:
            if self.ensemble.executor.alpaca_broker is not None:
                acct_info = verify_isolated_paper_account(
                    self.settings,
                    broker_client=self.ensemble.executor.alpaca_broker,
                )
                account_number = str(acct_info["account_number"])
                self.ensemble.executor._account_id = account_number

            self.warmup_history_from_db(start_now)
            if self._enable_ws_stream:
                self.start_ws_stream()

            upcoming_closes = [
                ts for ts in self.calendar.session_1m_closes_utc(session_date) if ts >= start_now
            ]
            offset_delta = timedelta(seconds=float(self.live_cfg.bar_poll_offset_s))

            for close_ts in upcoming_closes:
                if self._stop_event.is_set():
                    break
                if max_cycles is not None and cycles_run >= max_cycles:
                    break

                self._sleep_until(
                    close_ts + offset_delta,
                    clock=clock,
                    poll_sleep_fn=poll_sleep_fn,
                )
                if self._stop_event.is_set():
                    break

                self.poll_and_persist_1m_bars(close_ts)
                last_decision = self.run_1m_decision(close_ts)
                last_close_ts = close_ts
                cycles_run += 1

                if max_cycles is not None and cycles_run >= max_cycles:
                    break
        finally:
            self.stop_ws_stream()
            self.flush_pending_ticks()
            end_ts = max(_to_utc_dt(clock()), last_close_ts)
            last_px = float(last_decision["market_price"]) if last_decision is not None else 585.0
            if (
                end_ts >= self.calendar.flat_by_utc(session_date)
                or max_cycles is None
                or self.ensemble.executor.position_contracts != 0
            ):
                try:
                    self.enforce_broker_flatten(end_ts, market_price=last_px)
                except Exception:
                    logger.exception("Error during final broker flatten guard")
            self.close()

        return {
            "status": "completed",
            "account_number": account_number,
            "cycles_run": int(cycles_run),
            "ticks_flushed": int(self._total_ticks_flushed),
            "last_decision": last_decision,
        }
