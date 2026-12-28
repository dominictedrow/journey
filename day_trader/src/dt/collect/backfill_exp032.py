"""Resumable 7-Year (2020-2026) Historical 1-Minute SIP + Yahoo Backfiller for EXP-032.

Backfills onto D:\\quant_pipeline\\day_trader\\data\\ (via ``dt_path(...)``) while reusing
all already-downloaded EXP-030 artifacts:
1. 7-year Core + Sector ETFs (2020-01-02..2026-12-24, 21 ETFs) -> ``data/equity_1m_core_7y/``
   by fetching only missing 2020-2021 (and any tail gap) windows, merging with legacy
   ``data/equity_1m_core/`` (2022-2026), and inserting newly added rows for the 7 DB ETFs
   into ``dt.raw_equity_1m`` (append-only ``ON CONFLICT DO NOTHING``).
2. 7-year survivorship-free S&P 500 1m cross-section:
   - Years 2020..2025 -> ``data/sp500_1m_by_year/{year}/batch_NNN.parquet`` using union of
     ``portfolio_manager/v2`` ``membership_intervals.parquet`` and read-only
     ``public.index_membership``, fetched with 2 worker threads sharing a strict
     process-wide ``GlobalRateLimiter`` locked to ``<= bcfg.max_rps`` (2.50 rps).
   - Year 2026 -> verified in place from ``data/sp500_1m_2026/`` without re-downloading.
   - Single-stock 1m rows are never inserted into Postgres on C:.
3. Trailing Yahoo 1m futures & VIX complex incremental refresh -> ``data/yahoo_1m/``
   and ``dt.raw_futures_1m`` (``ON CONFLICT DO NOTHING``).

Strictly enforces ``released_at == ts + 1 minute`` on every 1m bar.
"""

from __future__ import annotations

import json
import queue
import threading
import time
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from dt.collect.alpaca_sip_iex import AlpacaSipCollector
from dt.collect.yahoo_intraday import YahooIntradayPoller
from dt.common.config import DtSettings, load_settings
from dt.common.paths import dt_path, visible_files
from dt.db.conn import connect, connect_readonly, is_db_reachable

EQUITY_COLS: tuple[str, ...] = (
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
)


def _empty_equity_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ticker": pd.Series(dtype="str"),
            "ts": pd.Series(dtype="datetime64[ns, UTC]"),
            "open": pd.Series(dtype="float32"),
            "high": pd.Series(dtype="float32"),
            "low": pd.Series(dtype="float32"),
            "close": pd.Series(dtype="float32"),
            "volume": pd.Series(dtype="float32"),
            "vwap": pd.Series(dtype="float32"),
            "trade_count": pd.Series(dtype="int32"),
            "source": pd.Series(dtype="str"),
            "released_at": pd.Series(dtype="datetime64[ns, UTC]"),
        }
    )


def _parse_date_start_utc(iso_date: str) -> datetime:
    d = date.fromisoformat(iso_date)
    return datetime(d.year, d.month, d.day, 0, 0, 0, tzinfo=UTC)


def _parse_date_end_utc(iso_date: str) -> datetime:
    d = date.fromisoformat(iso_date)
    return datetime(d.year, d.month, d.day, 23, 59, 0, tzinfo=UTC)


def _verify_bar_close_pit(df: pd.DataFrame, *, ts_col: str = "ts") -> None:
    """Assert that every 1-minute bar satisfies ``released_at == ts + 1 minute``."""
    if df.empty:
        return
    deltas = pd.to_datetime(df["released_at"], utc=True) - pd.to_datetime(df[ts_col], utc=True)
    expected = pd.Timedelta(minutes=1)
    if not (deltas == expected).all():
        bad = df.loc[deltas != expected, [ts_col, "released_at"]].head(3)
        raise ValueError(
            f"PIT violation: 1m bar released_at must equal ts + 1min; offending rows:\n{bad}"
        )


def _compact_equity_df(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return _empty_equity_df()
    _verify_bar_close_pit(df, ts_col="ts")
    out = df.loc[:, list(EQUITY_COLS)].copy()
    out["ticker"] = out["ticker"].astype(str)
    out["ts"] = pd.to_datetime(out["ts"], utc=True)
    out["released_at"] = pd.to_datetime(out["released_at"], utc=True)
    for col in ("open", "high", "low", "close", "volume", "vwap"):
        out[col] = out[col].astype("float32")
    out["trade_count"] = out["trade_count"].astype("int32")
    out["source"] = out["source"].astype(str)
    return out.sort_values(["ticker", "ts"], kind="mergesort").reset_index(drop=True)


def _atomic_replace(tmp: Path, target: Path, *, retries: int = 6) -> None:
    """Replace ``target`` with ``tmp``, retrying brief Windows file-indexer locks."""
    for attempt in range(retries):
        try:
            tmp.replace(target)
            return
        except PermissionError:
            if attempt + 1 >= retries:
                raise
            time.sleep(0.05 * (attempt + 1))


def _write_zstd_parquet(df: pd.DataFrame, target: Path) -> int:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.stem}.{threading.get_ident()}.parquet.tmp")
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(table, tmp, compression="zstd", compression_level=6)
    _atomic_replace(tmp, target)
    return len(df)


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.{threading.get_ident()}.json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    _atomic_replace(tmp, path)


def _dir_parquet_bytes(directory: Path, pattern: str = "*.parquet") -> int:
    if not directory.exists():
        return 0
    return int(sum(p.stat().st_size for p in visible_files(directory, pattern)))


class GlobalRateLimiter:
    """Thread-safe zero-burst request spacer enforcing aggregate ``RPS <= max_rps``."""

    def __init__(self, max_rps: float) -> None:
        if max_rps <= 0.0:
            raise ValueError(f"max_rps must be > 0; got {max_rps}")
        self.max_rps = float(max_rps)
        self.min_interval = 1.0 / self.max_rps
        self._lock = threading.Lock()
        self._next_allowed_mono: float = 0.0
        self._request_count: int = 0

    @property
    def request_count(self) -> int:
        with self._lock:
            return self._request_count

    def acquire(self) -> float:
        """Reserve the next monotonic request slot and sleep outside the lock until due."""
        with self._lock:
            now_m = time.monotonic()
            scheduled = max(now_m, self._next_allowed_mono)
            self._next_allowed_mono = scheduled + self.min_interval
            self._request_count += 1
            wait_s = scheduled - now_m
        if wait_s > 0.0:
            time.sleep(wait_s)
        return wait_s

    def backoff(self, delay_s: float) -> None:
        """Push all worker threads' next allowed slot forward on HTTP 429."""
        if delay_s <= 0.0:
            return
        with self._lock:
            target = time.monotonic() + delay_s
            if target > self._next_allowed_mono:
                self._next_allowed_mono = target


class RateLimitedTransport(httpx.BaseTransport):
    """Thread-safe ``httpx.BaseTransport`` gated by a shared ``GlobalRateLimiter``."""

    def __init__(
        self,
        limiter: GlobalRateLimiter,
        *,
        inner: httpx.BaseTransport | None = None,
        owns_inner: bool | None = None,
    ) -> None:
        self._limiter = limiter
        self._owns_inner = (inner is None) if owns_inner is None else owns_inner
        self._inner = inner if inner is not None else httpx.HTTPTransport(retries=0)

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        self._limiter.acquire()
        resp = self._inner.handle_request(request)
        if resp.status_code == 429:
            retry_hdr = resp.headers.get("Retry-After")
            delay = 2.0
            if retry_hdr is not None:
                try:
                    delay = max(1.0, float(retry_hdr))
                except ValueError:
                    delay = 2.0
            self._limiter.backoff(delay)
        return resp

    def close(self) -> None:
        if self._owns_inner:
            self._inner.close()


def insert_equity_bars_db(
    conn: Any,
    df: pd.DataFrame,
    *,
    chunk_size: int = 10000,
) -> int:
    """Append-only batch insert into ``dt.raw_equity_1m`` with ``ON CONFLICT DO NOTHING``."""
    if df.empty:
        return 0
    _verify_bar_close_pit(df, ts_col="ts")
    sql_ins = """
        INSERT INTO dt.raw_equity_1m
            (ticker, ts, open, high, low, close, volume, vwap, trade_count, source, released_at)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (ticker, ts, source) DO NOTHING
    """
    rows = list(
        zip(
            df["ticker"].astype(str).tolist(),
            pd.to_datetime(df["ts"], utc=True).dt.to_pydatetime().tolist(),
            df["open"].astype(float).tolist(),
            df["high"].astype(float).tolist(),
            df["low"].astype(float).tolist(),
            df["close"].astype(float).tolist(),
            df["volume"].astype(float).tolist(),
            df["vwap"].astype(float).tolist(),
            df["trade_count"].astype(int).tolist(),
            df["source"].astype(str).tolist(),
            pd.to_datetime(df["released_at"], utc=True).dt.to_pydatetime().tolist(),
            strict=True,
        )
    )
    total = 0
    with conn.cursor() as cur:
        for start in range(0, len(rows), chunk_size):
            batch = rows[start : start + chunk_size]
            cur.executemany(sql_ins, batch)
            total += len(batch)
    conn.commit()
    return total


def insert_futures_bars_db(
    conn: Any,
    df: pd.DataFrame,
    *,
    chunk_size: int = 5000,
) -> int:
    """Append-only batch insert into ``dt.raw_futures_1m`` with ``ON CONFLICT DO NOTHING``."""
    if df.empty:
        return 0
    _verify_bar_close_pit(df, ts_col="ts")
    sql_ins = """
        INSERT INTO dt.raw_futures_1m
            (symbol, ts, open, high, low, close, volume, vwap,
             source, is_roll_adjusted, released_at)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (symbol, ts, source, is_roll_adjusted) DO NOTHING
    """
    rows = list(
        zip(
            df["symbol"].astype(str).tolist(),
            pd.to_datetime(df["ts"], utc=True).dt.to_pydatetime().tolist(),
            df["open"].astype(float).tolist(),
            df["high"].astype(float).tolist(),
            df["low"].astype(float).tolist(),
            df["close"].astype(float).tolist(),
            df["volume"].astype(float).tolist(),
            df["vwap"].astype(float).tolist(),
            df["source"].astype(str).tolist(),
            df["is_roll_adjusted"].astype(bool).tolist(),
            pd.to_datetime(df["released_at"], utc=True).dt.to_pydatetime().tolist(),
            strict=True,
        )
    )
    total = 0
    with conn.cursor() as cur:
        for start in range(0, len(rows), chunk_size):
            batch = rows[start : start + chunk_size]
            cur.executemany(sql_ins, batch)
            total += len(batch)
    conn.commit()
    return total


def fetch_sp500_constituents_for_year(
    settings: DtSettings,
    year: int,
    *,
    use_db: bool = True,
    membership_parquet: Path | None = None,
) -> list[str]:
    """Build deterministic survivorship-free S&P 500 tickers active during ``year``.

    Unions:
    a) ``v2_membership_parquet`` (``membership_intervals.parquet``):
       ``start_date_utc <= YYYY-12-31T23:59:59Z`` and
       (``end_date_utc`` is null/NaT or ``end_date_utc >= YYYY-01-01T00:00:00Z``).
    b) Read-only ``public.index_membership`` (if DB is reachable):
       ``index_code = 'SPX' AND snapshot_at <= YYYY-12-31T23:59:59Z``
       ``AND snapshot_at >= (YYYY-1)-12-01T00:00:00Z``
       ``AND released_at <= YYYY-12-31T23:59:59Z``.
    """
    bcfg = settings.data.exp032_backfill
    m_path = membership_parquet or dt_path(bcfg.v2_membership_parquet)
    y_start = datetime(year, 1, 1, 0, 0, 0, tzinfo=UTC)
    y_end = datetime(year, 12, 31, 23, 59, 59, tzinfo=UTC)

    syms: set[str] = set()
    has_parquet = m_path.exists()
    if has_parquet:
        df_m = pq.read_table(m_path).to_pandas()
        start_col = pd.to_datetime(df_m["start_date_utc"], utc=True)
        end_col = pd.to_datetime(df_m["end_date_utc"], utc=True)
        mask = (start_col <= pd.Timestamp(y_end)) & (
            end_col.isna() | (end_col >= pd.Timestamp(y_start))
        )
        for raw_sym in df_m.loc[mask, "symbol"].tolist():
            if raw_sym is not None:
                cleaned = str(raw_sym).strip().upper()
                if cleaned:
                    syms.add(cleaned)

    db_ok = use_db and is_db_reachable(settings)
    if db_ok:
        snap_lo = datetime(year - 1, 12, 1, 0, 0, 0, tzinfo=UTC)
        with connect_readonly(settings) as ro:
            with ro.cursor() as cur:
                cur.execute(
                    """
                    SELECT DISTINCT ticker
                    FROM public.index_membership
                    WHERE index_code = 'SPX'
                      AND snapshot_at <= %s
                      AND snapshot_at >= %s
                      AND released_at <= %s
                    ORDER BY ticker ASC
                    """,
                    (y_end, snap_lo, y_end),
                )
                for (raw_t,) in cur.fetchall():
                    if raw_t:
                        cleaned = str(raw_t).strip().upper()
                        if cleaned:
                            syms.add(cleaned)

    if not has_parquet and not db_ok:
        raise FileNotFoundError(
            f"Cannot resolve {year} S&P 500 constituents: {m_path} missing and DB unreachable"
        )
    return sorted(syms)


def _fetch_batch_resilient(
    collector: AlpacaSipCollector,
    symbols: Sequence[str],
    start_utc: datetime,
    end_utc: datetime,
    *,
    adjustment: str,
    max_rps: float | None = None,
    now_utc: datetime | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Fetch a multi-symbol batch, subdividing automatically if one symbol causes HTTP 4xx."""
    try:
        df = collector.fetch_bars_1m(
            symbols,
            start_utc=start_utc,
            end_utc=end_utc,
            now_utc=now_utc,
            adjustment=adjustment,
            max_rps=max_rps,
            max_retries=8,
        )
        return df, []
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code in (400, 404, 422) and len(symbols) > 1:
            mid = len(symbols) // 2
            df1, bad1 = _fetch_batch_resilient(
                collector,
                symbols[:mid],
                start_utc,
                end_utc,
                adjustment=adjustment,
                max_rps=max_rps,
                now_utc=now_utc,
            )
            df2, bad2 = _fetch_batch_resilient(
                collector,
                symbols[mid:],
                start_utc,
                end_utc,
                adjustment=adjustment,
                max_rps=max_rps,
                now_utc=now_utc,
            )
            frames = [f for f in (df1, df2) if not f.empty]
            merged = pd.concat(frames, ignore_index=True) if frames else _empty_equity_df()
            return merged, bad1 + bad2
        if exc.response.status_code in (400, 404, 422) and len(symbols) == 1:
            return _empty_equity_df(), [symbols[0]]
        raise


def _missing_year_windows_for_etf(
    leg_df: pd.DataFrame,
    start_utc: datetime,
    end_utc: datetime,
    *,
    ref_end_utc: datetime,
) -> list[tuple[int, datetime, datetime]]:
    """Return 1-year ``(year, lo_utc, hi_utc)`` windows missing from ``leg_df``."""
    eff_hi = min(end_utc, ref_end_utc)
    years = list(range(start_utc.year, end_utc.year + 1))
    windows: list[tuple[int, datetime, datetime]] = []

    if leg_df.empty:
        for yr in years:
            y_lo = max(start_utc, datetime(yr, 1, 1, 0, 0, tzinfo=UTC))
            y_hi = min(end_utc, datetime(yr, 12, 31, 23, 59, tzinfo=UTC))
            if y_hi > y_lo:
                windows.append((yr, y_lo, y_hi))
        return windows

    leg_ts = pd.to_datetime(leg_df["ts"], utc=True)
    leg_min: datetime = leg_ts.min().to_pydatetime()
    leg_max: datetime = leg_ts.max().to_pydatetime()

    for yr in years:
        y_lo = max(start_utc, datetime(yr, 1, 1, 0, 0, tzinfo=UTC))
        y_hi = min(end_utc, datetime(yr, 12, 31, 23, 59, tzinfo=UTC))
        if y_hi <= y_lo:
            continue
        if y_hi < leg_min:
            # Entire year precedes legacy 2022-2026 shard (e.g. 2020, 2021)
            windows.append((yr, y_lo, y_hi))
            continue
        if y_lo < leg_min and (leg_min.date() - y_lo.date()).days > 4:
            windows.append((yr, y_lo, min(y_hi, leg_min)))
        yr_eff_hi = min(y_hi, eff_hi)
        if yr_eff_hi > leg_max and (yr_eff_hi.date() - leg_max.date()).days > 4:
            windows.append((yr, max(y_lo, leg_max), y_hi))

    return windows


def backfill_core_etfs_7y(
    settings: DtSettings | None = None,
    *,
    insert_db: bool = True,
    num_workers: int = 2,
    limiter: GlobalRateLimiter | None = None,
    transport: httpx.BaseTransport | None = None,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Backfill 2020-2026 7Y 1m SIP bars for 21 core+sector ETFs, reusing 2022-2026 shards."""
    cfg = settings or load_settings()
    bcfg = cfg.data.exp032_backfill
    out_dir = dt_path(bcfg.core_parquet_dir)
    legacy_dir = dt_path(bcfg.legacy_core_parquet_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "checkpoint.json"
    ckpt = _load_json(ckpt_path)

    done_tickers: dict[str, int] = dict(ckpt.get("completed_tickers", {}))
    reused_rows_map: dict[str, int] = dict(ckpt.get("reused_legacy_rows", {}))
    fetched_rows_map: dict[str, int] = dict(ckpt.get("fetched_new_rows", {}))
    db_synced: set[str] = set(ckpt.get("db_inserted_tickers", []))
    db_newly_inserted_map: dict[str, int] = dict(ckpt.get("db_newly_inserted_by_ticker", {}))
    db_total_rows_map: dict[str, int] = dict(ckpt.get("db_total_rows_by_ticker", {}))

    all_etfs = list(dict.fromkeys([*bcfg.core_etfs, *bcfg.sector_etfs]))
    pending = [
        s
        for s in all_etfs
        if s not in done_tickers or not (out_dir / f"{s}.parquet").exists()
    ]

    start_utc = _parse_date_start_utc(bcfg.core_start_date)
    end_utc = _parse_date_end_utc(bcfg.core_end_date)
    ref_now = now_utc if now_utc is not None else datetime.now(UTC)
    ref_end_utc = ref_now - timedelta(minutes=cfg.data.tier_c_free.alpaca.recent_guard_min)
    shared_limiter = limiter or GlobalRateLimiter(bcfg.max_rps)
    worker_cnt = max(1, int(num_workers))
    t0 = time.monotonic()

    if pending:
        group_size = 7
        for g_start in range(0, len(pending), group_size):
            grp = pending[g_start : g_start + group_size]
            legacy_by_sym: dict[str, pd.DataFrame] = {}
            # Group needed windows by exact (yr, w_lo, w_hi) so matching ETFs batch together
            window_to_syms: dict[tuple[int, datetime, datetime], list[str]] = {}

            for sym in grp:
                leg_path = legacy_dir / f"{sym}.parquet"
                if leg_path.exists():
                    leg_df = pq.read_table(leg_path).to_pandas()
                    _verify_bar_close_pit(leg_df, ts_col="ts")
                else:
                    leg_df = _empty_equity_df()
                legacy_by_sym[sym] = leg_df
                for win in _missing_year_windows_for_etf(
                    leg_df,
                    start_utc,
                    end_utc,
                    ref_end_utc=ref_end_utc,
                ):
                    window_to_syms.setdefault(win, []).append(sym)

            per_sym_new: dict[str, list[pd.DataFrame]] = {s: [] for s in grp}
            frame_lock = threading.Lock()
            work_q: queue.Queue[tuple[tuple[int, datetime, datetime], list[str]]] = queue.Queue()
            for win_key in sorted(window_to_syms.keys(), key=lambda x: (x[0], x[1])):
                work_q.put((win_key, window_to_syms[win_key]))

            errors: list[BaseException] = []

            def _etf_worker(
                wq: queue.Queue[tuple[tuple[int, datetime, datetime], list[str]]] = work_q,
                p_new: dict[str, list[pd.DataFrame]] = per_sym_new,
                f_lock: threading.Lock = frame_lock,
                errs: list[BaseException] = errors,
            ) -> None:
                rl_transport = RateLimitedTransport(
                    shared_limiter,
                    inner=transport,
                    owns_inner=(transport is None),
                )
                try:
                    with AlpacaSipCollector(cfg, transport=rl_transport) as collector:
                        while True:
                            try:
                                (yr, w_lo, w_hi), syms_win = wq.get_nowait()
                            except queue.Empty:
                                break
                            df_win, _ = _fetch_batch_resilient(
                                collector,
                                syms_win,
                                w_lo,
                                w_hi,
                                adjustment=bcfg.alpaca_adjustment,
                                max_rps=None,
                                now_utc=now_utc,
                            )
                            if not df_win.empty:
                                with f_lock:
                                    for sym_k, sub in df_win.groupby("ticker"):
                                        sym_u = str(sym_k).upper()
                                        if sym_u in p_new:
                                            p_new[sym_u].append(sub)
                            print(
                                f"[core_7y] fetched syms={syms_win} year={yr} "
                                f"({w_lo.date()}..{w_hi.date()}) rows={len(df_win):,}",
                                flush=True,
                            )
                except BaseException as exc:  # noqa: BLE001
                    errs.append(exc)
                finally:
                    rl_transport.close()

            threads = [
                threading.Thread(target=_etf_worker, daemon=True)
                for _ in range(min(worker_cnt, max(1, work_q.qsize())))
            ]
            for th in threads:
                th.start()
            for th in threads:
                th.join()
            if errors:
                raise errors[0]

            for sym in grp:
                leg_df = legacy_by_sym[sym]
                new_frames = per_sym_new[sym]
                new_count = int(sum(len(f) for f in new_frames))
                leg_count = int(len(leg_df))

                all_parts = [f for f in [*new_frames, leg_df] if not f.empty]
                if all_parts:
                    combined = _compact_equity_df(pd.concat(all_parts, ignore_index=True))
                    combined = combined.drop_duplicates(
                        subset=["ticker", "ts", "source"]
                    ).reset_index(drop=True)
                else:
                    combined = _empty_equity_df()

                n_rows = _write_zstd_parquet(combined, out_dir / f"{sym}.parquet")
                done_tickers[sym] = n_rows
                reused_rows_map[sym] = leg_count
                fetched_rows_map[sym] = new_count
                ckpt["completed_tickers"] = done_tickers
                ckpt["reused_legacy_rows"] = reused_rows_map
                ckpt["fetched_new_rows"] = fetched_rows_map
                _save_json(ckpt_path, ckpt)
                print(
                    f"[core_7y] saved {sym}.parquet total={n_rows:,} "
                    f"(new={new_count:,}, legacy_reused={leg_count:,})",
                    flush=True,
                )

    db_attempted_rows = 0
    if insert_db:
        with connect(cfg, read_only=False) as conn:
            for sym in bcfg.db_insert_etfs:
                pfile = out_dir / f"{sym}.parquet"
                if not pfile.exists() or sym in db_synced:
                    continue
                df_sym = pq.read_table(pfile).to_pandas()
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT MIN(ts), MAX(ts), COUNT(*) FROM dt.raw_equity_1m WHERE ticker = %s",
                        (sym,),
                    )
                    row_stat = cur.fetchone()
                db_min_ts = row_stat[0] if row_stat else None
                db_max_ts = row_stat[1] if row_stat else None
                pre_cnt = int(row_stat[2]) if row_stat and row_stat[2] is not None else 0

                if pre_cnt > 0 and db_min_ts is not None and db_max_ts is not None:
                    ts_s = pd.to_datetime(df_sym["ts"], utc=True)
                    to_ins = df_sym.loc[
                        (ts_s < pd.Timestamp(db_min_ts)) | (ts_s > pd.Timestamp(db_max_ts))
                    ]
                else:
                    to_ins = df_sym

                n_try = insert_equity_bars_db(conn, to_ins)
                db_attempted_rows += n_try

                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT COUNT(*) FROM dt.raw_equity_1m WHERE ticker = %s",
                        (sym,),
                    )
                    post_row = cur.fetchone()
                post_cnt = int(post_row[0]) if post_row and post_row[0] is not None else pre_cnt
                newly_added = max(0, post_cnt - pre_cnt)

                db_synced.add(sym)
                db_newly_inserted_map[sym] = newly_added
                db_total_rows_map[sym] = post_cnt
                ckpt["db_inserted_tickers"] = sorted(db_synced)
                ckpt["db_newly_inserted_by_ticker"] = db_newly_inserted_map
                ckpt["db_total_rows_by_ticker"] = db_total_rows_map
                _save_json(ckpt_path, ckpt)
                print(
                    f"[core_7y] DB synced {sym}: newly_inserted={newly_added:,} "
                    f"(attempted={n_try:,}, db_total={post_cnt:,})",
                    flush=True,
                )

    return {
        "tickers_completed": len(done_tickers),
        "rows_by_ticker": done_tickers,
        "reused_legacy_rows_by_ticker": reused_rows_map,
        "fetched_new_rows_by_ticker": fetched_rows_map,
        "total_parquet_rows": int(sum(done_tickers.values())),
        "total_bytes": _dir_parquet_bytes(out_dir),
        "db_inserted_tickers": sorted(db_synced),
        "db_attempted_rows": int(db_attempted_rows),
        "db_newly_inserted_rows": int(sum(db_newly_inserted_map.values())),
        "db_newly_inserted_by_ticker": db_newly_inserted_map,
        "db_total_rows_by_ticker": db_total_rows_map,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }


def backfill_yahoo_1m_exp032(
    settings: DtSettings | None = None,
    *,
    insert_db: bool = True,
    transport: httpx.BaseTransport | None = None,
    as_of_utc: datetime | None = None,
) -> dict[str, Any]:
    """Incremental Yahoo 1m refresh into ``data/yahoo_1m/`` & ``dt.raw_futures_1m``."""
    cfg = settings or load_settings()
    bcfg = cfg.data.exp032_backfill
    out_dir = dt_path(bcfg.yahoo_parquet_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    counts: dict[str, int] = {}
    new_rows_by_symbol: dict[str, int] = {}
    with YahooIntradayPoller(cfg, transport=transport) as poller:
        for sym in cfg.data.tier_c_free.yahoo.symbols:
            df_sym = pd.DataFrame()
            for rng_try in (bcfg.yahoo_range, "5d", "1d"):
                try:
                    df_sym = poller.fetch_symbol(sym, range_str=rng_try, as_of_utc=as_of_utc)
                    if not df_sym.empty:
                        break
                except Exception:
                    continue
            safe_name = sym.replace("^", "IDX_").replace("=", "_")
            target = out_dir / f"{safe_name}.parquet"
            old_len = 0
            if target.exists():
                old_df = pq.read_table(target).to_pandas()
                old_len = len(old_df)
            else:
                old_df = pd.DataFrame()

            if not df_sym.empty:
                _verify_bar_close_pit(df_sym, ts_col="ts")
                if not old_df.empty:
                    merged = (
                        pd.concat([old_df, df_sym], ignore_index=True)
                        .drop_duplicates(subset=["symbol", "ts", "source", "is_roll_adjusted"])
                        .sort_values("ts", kind="mergesort")
                        .reset_index(drop=True)
                    )
                else:
                    merged = df_sym.reset_index(drop=True)
                _verify_bar_close_pit(merged, ts_col="ts")
                _write_zstd_parquet(merged, target)
                counts[sym] = len(merged)
                new_rows_by_symbol[sym] = max(0, len(merged) - old_len)
            else:
                counts[sym] = old_len
                new_rows_by_symbol[sym] = 0

    db_attempted_rows = 0
    db_newly_inserted = 0
    db_total_rows = 0
    if insert_db:
        with connect(cfg, read_only=False) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM dt.raw_futures_1m")
                r0 = cur.fetchone()
            pre_total = int(r0[0]) if r0 and r0[0] is not None else 0

            for pfile in visible_files(out_dir, "*.parquet"):
                df_p = pq.read_table(pfile).to_pandas()
                db_attempted_rows += insert_futures_bars_db(conn, df_p)

            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM dt.raw_futures_1m")
                r1 = cur.fetchone()
            db_total_rows = int(r1[0]) if r1 and r1[0] is not None else pre_total
            db_newly_inserted = max(0, db_total_rows - pre_total)

    payload = {
        "counts": counts,
        "new_rows_by_symbol": new_rows_by_symbol,
        "total_rows": int(sum(counts.values())),
        "new_rows_added": int(sum(new_rows_by_symbol.values())),
        "total_bytes": _dir_parquet_bytes(out_dir),
        "db_attempted_rows": int(db_attempted_rows),
        "db_newly_inserted_rows": int(db_newly_inserted),
        "db_total_rows": int(db_total_rows),
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    _save_json(out_dir / "manifest.json", payload)
    print(
        f"[yahoo_1m] total_rows={payload['total_rows']:,} "
        f"new_rows={payload['new_rows_added']:,} db_new={db_newly_inserted:,}",
        flush=True,
    )
    return payload


def backfill_sp500_year_1m(
    year: int,
    settings: DtSettings | None = None,
    *,
    num_workers: int = 2,
    limiter: GlobalRateLimiter | None = None,
    transport: httpx.BaseTransport | None = None,
    use_db: bool = True,
    membership_parquet: Path | None = None,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Backfill one historical S&P 500 1m year (e.g. 2020..2025) to ZSTD Parquet batches."""
    cfg = settings or load_settings()
    bcfg = cfg.data.exp032_backfill
    out_dir = dt_path(bcfg.sp500_parquet_root) / str(year)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "checkpoint.json"
    ckpt = _load_json(ckpt_path)

    tickers: list[str] = list(ckpt.get("tickers") or [])
    if not tickers:
        tickers = fetch_sp500_constituents_for_year(
            cfg,
            year,
            use_db=use_db,
            membership_parquet=membership_parquet,
        )
        ckpt["year"] = year
        ckpt["tickers"] = tickers
        _save_json(ckpt_path, ckpt)

    batch_size = bcfg.multi_symbol_batch_size
    batches: list[tuple[int, list[str]]] = [
        (b_idx, tickers[i : i + batch_size])
        for b_idx, i in enumerate(range(0, len(tickers), batch_size))
    ]
    completed_batches: dict[str, int] = dict(ckpt.get("completed_batches", {}))
    http_4xx_symbols: list[str] = list(ckpt.get("http_4xx_symbols", []))
    empty_symbols: list[str] = list(ckpt.get("empty_symbols", []))
    skipped_symbols: list[str] = list(ckpt.get("skipped_symbols", []))

    min_start = _parse_date_start_utc(bcfg.sp500_start_date)
    max_end = _parse_date_end_utc(bcfg.sp500_end_date)
    start_utc = max(min_start, datetime(year, 1, 1, 0, 0, 0, tzinfo=UTC))
    end_utc = min(max_end, datetime(year, 12, 31, 23, 59, 0, tzinfo=UTC))

    pending_batches = [
        (b_idx, b_syms)
        for b_idx, b_syms in batches
        if f"batch_{b_idx:03d}" not in completed_batches
        or not (out_dir / f"batch_{b_idx:03d}.parquet").exists()
    ]

    shared_limiter = limiter or GlobalRateLimiter(bcfg.max_rps)
    worker_cnt = max(1, int(num_workers))
    t0 = time.monotonic()
    req_start = shared_limiter.request_count

    if pending_batches:
        work_q: queue.Queue[tuple[int, list[str]]] = queue.Queue()
        for item in pending_batches:
            work_q.put(item)

        ckpt_lock = threading.Lock()
        errors: list[BaseException] = []
        newly_done_count = 0

        def _batch_worker() -> None:
            nonlocal newly_done_count
            rl_transport = RateLimitedTransport(
                shared_limiter,
                inner=transport,
                owns_inner=(transport is None),
            )
            try:
                with AlpacaSipCollector(cfg, transport=rl_transport) as collector:
                    while True:
                        try:
                            b_idx, batch_syms = work_q.get_nowait()
                        except queue.Empty:
                            break
                        if errors:
                            break

                        b_key = f"batch_{b_idx:03d}"
                        target = out_dir / f"{b_key}.parquet"
                        b_t0 = time.monotonic()
                        df_b, bad_syms = _fetch_batch_resilient(
                            collector,
                            batch_syms,
                            start_utc,
                            end_utc,
                            adjustment=bcfg.alpaca_adjustment,
                            max_rps=None,
                            now_utc=now_utc,
                        )
                        if not df_b.empty:
                            df_b = _compact_equity_df(df_b).drop_duplicates(
                                subset=["ticker", "ts", "source"]
                            ).reset_index(drop=True)
                            present_syms = {str(s).upper() for s in df_b["ticker"].unique()}
                        else:
                            df_b = _empty_equity_df()
                            present_syms = set()

                        bad_set = {s.upper() for s in bad_syms}
                        emp_syms = [
                            s for s in batch_syms if s.upper() not in present_syms | bad_set
                        ]
                        n_rows = _write_zstd_parquet(df_b, target)

                        with ckpt_lock:
                            completed_batches[b_key] = n_rows
                            for bs in bad_syms:
                                if bs not in http_4xx_symbols:
                                    http_4xx_symbols.append(bs)
                                if bs not in skipped_symbols:
                                    skipped_symbols.append(bs)
                            for es in emp_syms:
                                if es not in empty_symbols:
                                    empty_symbols.append(es)
                                if es not in skipped_symbols:
                                    skipped_symbols.append(es)
                            http_4xx_symbols.sort()
                            empty_symbols.sort()
                            skipped_symbols.sort()

                            ckpt["year"] = year
                            ckpt["completed_batches"] = dict(sorted(completed_batches.items()))
                            ckpt["http_4xx_symbols"] = http_4xx_symbols
                            ckpt["empty_symbols"] = empty_symbols
                            ckpt["skipped_symbols"] = skipped_symbols
                            _save_json(ckpt_path, ckpt)

                            newly_done_count += 1
                            done_total = len(completed_batches)
                            elapsed = max(0.001, time.monotonic() - t0)
                            eff_rps = (shared_limiter.request_count - req_start) / elapsed
                            rem_batches = max(0, len(batches) - done_total)
                            avg_batch_s = elapsed / max(1, newly_done_count)
                            eta_min = (rem_batches * avg_batch_s) / 60.0
                            print(
                                f"[sp500_{year}] {b_key} ({done_total}/{len(batches)}) "
                                f"syms={len(batch_syms)} rows={n_rows:,} "
                                f"empty={len(emp_syms)} 4xx={len(bad_syms)} "
                                f"dt={time.monotonic() - b_t0:.1f}s "
                                f"rps={eff_rps:.2f} eta={eta_min:.1f}m",
                                flush=True,
                            )
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)
            finally:
                rl_transport.close()

        threads = [
            threading.Thread(target=_batch_worker, daemon=True)
            for _ in range(min(worker_cnt, len(pending_batches)))
        ]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        if errors:
            raise errors[0]

    return {
        "year": year,
        "total_constituents": len(tickers),
        "batches_completed": len(completed_batches),
        "total_batches": len(batches),
        "total_rows": int(sum(completed_batches.values())),
        "total_bytes": _dir_parquet_bytes(out_dir, "batch_*.parquet"),
        "skipped_symbols": sorted(skipped_symbols),
        "http_4xx_symbols": sorted(http_4xx_symbols),
        "empty_symbols": sorted(empty_symbols),
        "elapsed_s": round(time.monotonic() - t0, 2),
    }


def verify_legacy_sp500_2026(
    settings: DtSettings | None = None,
) -> dict[str, Any]:
    """Verify existing EXP-030 ``data/sp500_1m_2026/batch_*.parquet`` shards in place."""
    cfg = settings or load_settings()
    bcfg = cfg.data.exp032_backfill
    dir_2026 = dt_path(bcfg.legacy_sp500_2026_dir)
    batch_files = visible_files(dir_2026, "batch_*.parquet")
    if not batch_files:
        raise FileNotFoundError(
            f"Expected legacy 2026 S&P 500 shards under {dir_2026}, found none"
        )

    total_rows = 0
    total_bytes = 0
    pit_checked = False
    for bf in batch_files:
        meta = pq.read_metadata(bf)
        total_rows += int(meta.num_rows)
        total_bytes += int(bf.stat().st_size)
        col_names = set(meta.schema.names)
        if not {"ticker", "ts", "released_at"}.issubset(col_names):
            raise ValueError(f"Legacy 2026 shard {bf} missing required PIT columns: {col_names}")
        if not pit_checked and meta.num_rows > 0 and meta.num_row_groups > 0:
            pf = pq.ParquetFile(bf)
            sample = pf.read_row_group(0, columns=["ts", "released_at"]).slice(0, 1000).to_pandas()
            _verify_bar_close_pit(sample, ts_col="ts")
            pit_checked = True

    ckpt = _load_json(dir_2026 / "checkpoint.json")
    tickers = list(ckpt.get("tickers") or [])
    skipped = sorted(set(ckpt.get("skipped_symbols") or []))
    return {
        "year": 2026,
        "reused_from": bcfg.legacy_sp500_2026_dir,
        "total_constituents": len(tickers),
        "batches_verified": len(batch_files),
        "total_rows": int(total_rows),
        "total_bytes": int(total_bytes),
        "skipped_symbols": skipped,
    }


def run_exp032_backfill(
    settings: DtSettings | None = None,
    *,
    skip_core: bool = False,
    skip_yahoo: bool = False,
    skip_sp500: bool = False,
    years: Sequence[int] = (2020, 2021, 2022, 2023, 2024, 2025),
    num_workers: int = 2,
    insert_db: bool = True,
) -> dict[str, Any]:
    """Execute full EXP-032 7-year historical 1m backfill with crash-safe checkpoints."""
    cfg = settings or load_settings()
    bcfg = cfg.data.exp032_backfill
    report_path = dt_path("data/backfill_exp032_summary.json")
    summary: dict[str, Any] = _load_json(report_path)
    shared_limiter = GlobalRateLimiter(bcfg.max_rps)
    t0 = time.monotonic()

    if not skip_yahoo:
        summary["yahoo_1m"] = backfill_yahoo_1m_exp032(cfg, insert_db=insert_db)
        _save_json(report_path, summary)

    if not skip_core:
        summary["core_7y"] = backfill_core_etfs_7y(
            cfg,
            insert_db=insert_db,
            num_workers=num_workers,
            limiter=shared_limiter,
        )
        _save_json(report_path, summary)

    if not skip_sp500:
        by_year: dict[str, Any] = dict(summary.get("sp500_by_year") or {})
        for yr in years:
            by_year[str(yr)] = backfill_sp500_year_1m(
                int(yr),
                cfg,
                num_workers=num_workers,
                limiter=shared_limiter,
            )
            summary["sp500_by_year"] = by_year
            _save_json(report_path, summary)

    summary["sp500_2026"] = verify_legacy_sp500_2026(cfg)

    sp_hist_rows = sum(
        int(v.get("total_rows", 0)) for v in (summary.get("sp500_by_year") or {}).values()
    )
    sp_hist_bytes = sum(
        int(v.get("total_bytes", 0)) for v in (summary.get("sp500_by_year") or {}).values()
    )
    sp_2026_rows = int((summary.get("sp500_2026") or {}).get("total_rows", 0))
    sp_2026_bytes = int((summary.get("sp500_2026") or {}).get("total_bytes", 0))
    core_rows = int((summary.get("core_7y") or {}).get("total_parquet_rows", 0))
    core_bytes = int((summary.get("core_7y") or {}).get("total_bytes", 0))
    yahoo_rows = int((summary.get("yahoo_1m") or {}).get("total_rows", 0))
    yahoo_bytes = int((summary.get("yahoo_1m") or {}).get("total_bytes", 0))
    total_bytes = sp_hist_bytes + sp_2026_bytes + core_bytes + yahoo_bytes

    summary["totals"] = {
        "core_7y_rows": core_rows,
        "yahoo_1m_rows": yahoo_rows,
        "sp500_2020_2025_rows": sp_hist_rows,
        "sp500_2026_rows": sp_2026_rows,
        "sp500_7y_total_rows": sp_hist_rows + sp_2026_rows,
        "grand_total_1m_rows": core_rows + yahoo_rows + sp_hist_rows + sp_2026_rows,
        "new_exp032_disk_bytes": sp_hist_bytes + core_bytes + yahoo_bytes,
        "new_exp032_disk_gb": round((sp_hist_bytes + core_bytes + yahoo_bytes) / 1e9, 3),
        "total_7y_disk_bytes": total_bytes,
        "total_7y_disk_gb": round(total_bytes / 1e9, 3),
        "total_http_requests": shared_limiter.request_count,
        "run_elapsed_s": round(time.monotonic() - t0, 2),
    }
    _save_json(report_path, summary)
    return summary
