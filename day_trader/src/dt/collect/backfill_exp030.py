"""Option B Resumable Historical 1-Minute Backfiller for EXP-030.

Backfills:
1. Core 5-year 1m ETF + sector SPDR panel (2022-01-03..2026-12-24) to ZSTD Parquet
   under ``data/equity_1m_core/`` and inserts compact core ETFs into ``dt.raw_equity_1m``.
2. Available trailing Yahoo 1m futures & VIX complex bars into ``data/yahoo_1m/``
   and ``dt.raw_futures_1m``.
3. 2026 500-stock S&P 500 1m cross-section (queried read-only from ``public.index_membership``)
   via multi-symbol Alpaca SIP batches at ``rps <= 1.3`` into ``data/sp500_1m_2026/``.

Strictly enforces ``released_at = ts_open + 1 minute`` on every 1m bar.
"""

from __future__ import annotations

import json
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
from dt.common.paths import dt_path
from dt.db.conn import connect, connect_readonly


def _parse_date_start_utc(iso_date: str) -> datetime:
    d = date.fromisoformat(iso_date)
    return datetime(d.year, d.month, d.day, 0, 0, 0, tzinfo=UTC)


def _parse_date_end_utc(iso_date: str) -> datetime:
    d = date.fromisoformat(iso_date)
    return datetime(d.year, d.month, d.day, 23, 59, 0, tzinfo=UTC)


def _verify_bar_close_pit(df: pd.DataFrame, *, ts_col: str = "ts") -> None:
    """Assert that every 1-minute bar satisfies released_at == ts_open + 1 minute."""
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
        return df
    _verify_bar_close_pit(df, ts_col="ts")
    out = df.copy()
    out["ticker"] = out["ticker"].astype(str)
    out["ts"] = pd.to_datetime(out["ts"], utc=True)
    out["released_at"] = pd.to_datetime(out["released_at"], utc=True)
    for col in ("open", "high", "low", "close", "volume", "vwap"):
        out[col] = out[col].astype("float32")
    out["trade_count"] = out["trade_count"].astype("int32")
    out["source"] = out["source"].astype(str)
    return out.sort_values(["ticker", "ts"], kind="mergesort").reset_index(drop=True)


def _write_zstd_parquet(df: pd.DataFrame, target: Path) -> int:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".parquet.tmp")
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(table, tmp, compression="zstd", compression_level=6)
    tmp.replace(target)
    return len(df)


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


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


def fetch_2026_sp500_constituents_readonly(settings: DtSettings) -> list[str]:
    """Query distinct active 2026 S&P 500 tickers read-only from ``public.index_membership``."""
    bcfg = settings.data.exp030_backfill
    # Include latest snapshot entering Jan 2026 through end of 2026 window
    start_dt = _parse_date_start_utc(bcfg.sp500_start_date) - timedelta(days=14)
    end_dt = _parse_date_end_utc(bcfg.sp500_end_date)
    with connect_readonly(settings) as ro:
        with ro.cursor() as cur:
            cur.execute(
                """
                SELECT DISTINCT ticker
                FROM public.index_membership
                WHERE index_code = 'SPX'
                  AND snapshot_at >= %s
                  AND released_at <= %s
                ORDER BY ticker ASC
                """,
                (start_dt, end_dt),
            )
            return [str(r[0]).strip().upper() for r in cur.fetchall() if r[0]]


def _fetch_batch_resilient(
    collector: AlpacaSipCollector,
    symbols: Sequence[str],
    start_utc: datetime,
    end_utc: datetime,
    *,
    adjustment: str,
    max_rps: float,
) -> tuple[pd.DataFrame, list[str]]:
    """Fetch a multi-symbol batch, subdividing automatically if one symbol causes HTTP 4xx."""
    try:
        df = collector.fetch_bars_1m(
            symbols,
            start_utc=start_utc,
            end_utc=end_utc,
            adjustment=adjustment,
            max_rps=max_rps,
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
            )
            df2, bad2 = _fetch_batch_resilient(
                collector,
                symbols[mid:],
                start_utc,
                end_utc,
                adjustment=adjustment,
                max_rps=max_rps,
            )
            frames = [f for f in (df1, df2) if not f.empty]
            merged = pd.concat(frames, ignore_index=True) if frames else df1
            return merged, bad1 + bad2
        if exc.response.status_code in (400, 404, 422) and len(symbols) == 1:
            return pd.DataFrame(), [symbols[0]]
        raise


def backfill_core_etfs_5y(
    settings: DtSettings | None = None,
    *,
    insert_db: bool = True,
) -> dict[str, Any]:
    """Backfill 2022-2026 1m SIP bars for core + sector ETFs to D:\\ Parquet & dt.raw_equity_1m."""
    cfg = settings or load_settings()
    bcfg = cfg.data.exp030_backfill
    out_dir = dt_path(bcfg.core_parquet_dir)
    ckpt_path = out_dir / "checkpoint.json"
    ckpt = _load_json(ckpt_path)
    done_tickers: dict[str, int] = dict(ckpt.get("completed_tickers", {}))
    db_synced: set[str] = set(ckpt.get("db_inserted_tickers", []))

    all_etfs = list(dict.fromkeys([*bcfg.core_etfs, *bcfg.sector_etfs]))
    pending = [
        s
        for s in all_etfs
        if s not in done_tickers or not (out_dir / f"{s}.parquet").exists()
    ]

    start_utc = _parse_date_start_utc(bcfg.core_start_date)
    end_utc = _parse_date_end_utc(bcfg.core_end_date)
    t0 = time.monotonic()

    if pending:
        # Fetch in multi-symbol groups of up to 7 symbols across 1-year windows to bound RAM
        years = list(range(start_utc.year, end_utc.year + 1))
        group_size = 7
        with AlpacaSipCollector(cfg) as collector:
            for g_start in range(0, len(pending), group_size):
                grp = pending[g_start : g_start + group_size]
                per_sym_frames: dict[str, list[pd.DataFrame]] = {s: [] for s in grp}
                for yr in years:
                    y_lo = max(start_utc, datetime(yr, 1, 1, 0, 0, tzinfo=UTC))
                    y_hi = min(end_utc, datetime(yr, 12, 31, 23, 59, tzinfo=UTC))
                    if y_hi <= y_lo:
                        continue
                    df_yr, _ = _fetch_batch_resilient(
                        collector,
                        grp,
                        y_lo,
                        y_hi,
                        adjustment=bcfg.alpaca_adjustment,
                        max_rps=bcfg.max_rps,
                    )
                    if not df_yr.empty:
                        for sym, sub in df_yr.groupby("ticker"):
                            sym_s = str(sym).upper()
                            if sym_s in per_sym_frames:
                                per_sym_frames[sym_s].append(sub)
                    print(
                        f"[core_5y] fetched group={grp} year={yr} rows={len(df_yr)}",
                        flush=True,
                    )

                for sym in grp:
                    frames = per_sym_frames[sym]
                    merged = (
                        _compact_equity_df(pd.concat(frames, ignore_index=True))
                        if frames
                        else pd.DataFrame()
                    )
                    if not merged.empty:
                        merged = merged.drop_duplicates(subset=["ticker", "ts", "source"])
                        n_rows = _write_zstd_parquet(merged, out_dir / f"{sym}.parquet")
                    else:
                        n_rows = 0
                    done_tickers[sym] = n_rows
                    ckpt["completed_tickers"] = done_tickers
                    _save_json(ckpt_path, ckpt)

    db_attempted_rows = 0
    if insert_db:
        with connect(cfg, read_only=False) as conn:
            for sym in bcfg.db_insert_etfs:
                pfile = out_dir / f"{sym}.parquet"
                if not pfile.exists() or sym in db_synced:
                    continue
                df_sym = pq.read_table(pfile).to_pandas()
                n_ins = insert_equity_bars_db(conn, df_sym)
                db_attempted_rows += n_ins
                db_synced.add(sym)
                ckpt["db_inserted_tickers"] = sorted(db_synced)
                _save_json(ckpt_path, ckpt)
                print(f"[core_5y] inserted {sym} ({n_ins} rows) -> dt.raw_equity_1m", flush=True)

    return {
        "tickers_completed": len(done_tickers),
        "rows_by_ticker": done_tickers,
        "total_parquet_rows": int(sum(done_tickers.values())),
        "db_inserted_tickers": sorted(db_synced),
        "db_attempted_rows": db_attempted_rows,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }


def backfill_yahoo_1m(
    settings: DtSettings | None = None,
    *,
    insert_db: bool = True,
) -> dict[str, Any]:
    """Poll trailing Yahoo 1m futures/VIX bars into ``data/yahoo_1m/`` & ``dt.raw_futures_1m``."""
    cfg = settings or load_settings()
    bcfg = cfg.data.exp030_backfill
    out_dir = dt_path(bcfg.yahoo_parquet_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    counts: dict[str, int] = {}
    db_rows = 0
    with YahooIntradayPoller(cfg) as poller:
        for sym in cfg.data.tier_c_free.yahoo.symbols:
            df_sym = pd.DataFrame()
            for rng_try in (bcfg.yahoo_range, "5d", "1d"):
                try:
                    df_sym = poller.fetch_symbol(sym, range_str=rng_try)
                    if not df_sym.empty:
                        break
                except Exception:
                    continue
            safe_name = sym.replace("^", "IDX_").replace("=", "_")
            if not df_sym.empty:
                _verify_bar_close_pit(df_sym, ts_col="ts")
                target = out_dir / f"{safe_name}.parquet"
                if target.exists():
                    old_df = pq.read_table(target).to_pandas()
                    df_sym = (
                        pd.concat([old_df, df_sym], ignore_index=True)
                        .drop_duplicates(subset=["symbol", "ts", "source", "is_roll_adjusted"])
                        .sort_values("ts", kind="mergesort")
                        .reset_index(drop=True)
                    )
                _write_zstd_parquet(df_sym, target)
            counts[sym] = len(df_sym)

    if insert_db:
        with connect(cfg, read_only=False) as conn:
            for pfile in sorted(out_dir.glob("*.parquet")):
                df_p = pq.read_table(pfile).to_pandas()
                db_rows += insert_futures_bars_db(conn, df_p)

    _save_json(out_dir / "manifest.json", {"counts": counts, "db_rows_synced": db_rows})
    print(f"[yahoo_1m] counts={counts} db_rows={db_rows}", flush=True)
    return {"counts": counts, "total_rows": int(sum(counts.values())), "db_rows": db_rows}


def backfill_sp500_2026_1m(
    settings: DtSettings | None = None,
) -> dict[str, Any]:
    """Backfill 2026 500-stock S&P 500 1m SIP cross-section to ZSTD Parquet on D:\\."""
    cfg = settings or load_settings()
    bcfg = cfg.data.exp030_backfill
    out_dir = dt_path(bcfg.sp500_parquet_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "checkpoint.json"
    ckpt = _load_json(ckpt_path)

    tickers = ckpt.get("tickers")
    if not tickers:
        tickers = fetch_2026_sp500_constituents_readonly(cfg)
        ckpt["tickers"] = tickers
        _save_json(ckpt_path, ckpt)

    batch_size = bcfg.multi_symbol_batch_size
    batches: list[list[str]] = [
        tickers[i : i + batch_size] for i in range(0, len(tickers), batch_size)
    ]
    completed_batches: dict[str, int] = dict(ckpt.get("completed_batches", {}))
    skipped_symbols: list[str] = list(ckpt.get("skipped_symbols", []))

    start_utc = _parse_date_start_utc(bcfg.sp500_start_date)
    end_utc = _parse_date_end_utc(bcfg.sp500_end_date)
    t0 = time.monotonic()

    with AlpacaSipCollector(cfg) as collector:
        for b_idx, batch_syms in enumerate(batches):
            b_key = f"batch_{b_idx:03d}"
            target = out_dir / f"{b_key}.parquet"
            if b_key in completed_batches and target.exists():
                continue

            b_t0 = time.monotonic()
            df_b, bad_syms = _fetch_batch_resilient(
                collector,
                batch_syms,
                start_utc,
                end_utc,
                adjustment=bcfg.alpaca_adjustment,
                max_rps=bcfg.max_rps,
            )
            if bad_syms:
                for bs in bad_syms:
                    if bs not in skipped_symbols:
                        skipped_symbols.append(bs)

            if not df_b.empty:
                df_b = _compact_equity_df(df_b).drop_duplicates(
                    subset=["ticker", "ts", "source"]
                )
                n_rows = _write_zstd_parquet(df_b, target)
            else:
                n_rows = 0
                _write_zstd_parquet(_compact_equity_df(df_b), target)

            completed_batches[b_key] = n_rows
            ckpt["completed_batches"] = completed_batches
            ckpt["skipped_symbols"] = skipped_symbols
            _save_json(ckpt_path, ckpt)

            done_cnt = len(completed_batches)
            elapsed = time.monotonic() - t0
            rate = elapsed / max(1, done_cnt)
            eta_min = (len(batches) - done_cnt) * rate / 60.0
            print(
                f"[sp500_2026] {b_key} ({done_cnt}/{len(batches)}) syms={len(batch_syms)} "
                f"rows={n_rows:,} dt={time.monotonic() - b_t0:.1f}s eta={eta_min:.1f}m",
                flush=True,
            )

    return {
        "total_constituents": len(tickers),
        "batches_completed": len(completed_batches),
        "total_rows": int(sum(completed_batches.values())),
        "skipped_symbols": skipped_symbols,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }


def run_exp030_backfill(
    settings: DtSettings | None = None,
    *,
    skip_core: bool = False,
    skip_yahoo: bool = False,
    skip_sp500: bool = False,
) -> dict[str, Any]:
    """Execute full Option B historical 1m backfill in sequence with checkpoint resume."""
    cfg = settings or load_settings()
    summary: dict[str, Any] = {}
    if not skip_yahoo:
        summary["yahoo_1m"] = backfill_yahoo_1m(cfg, insert_db=True)
    if not skip_core:
        summary["core_5y"] = backfill_core_etfs_5y(cfg, insert_db=True)
    if not skip_sp500:
        summary["sp500_2026"] = backfill_sp500_2026_1m(cfg)

    report_path = dt_path("data/backfill_exp030_summary.json")
    _save_json(report_path, summary)
    return summary
