"""One-off PIT-safe historical crypto daily OHLCV backfill into ``raw_prices`` (source='yfinance').

Backfills daily (``1d``) crypto bars prior to each asset's earliest existing bar in
``raw_prices`` (and strictly before the sealed holdout boundary ``2025-12-01`` UTC).
If an asset has no existing ``1d`` rows, the upper bound is capped at ``2020-12-31`` inclusive
(``ts < 2021-01-01 00:00:00 UTC``).

Conventions matched to ``src/qt/collect/bars.py`` and ``src/qt/collect/pit.py``:
- ``ts``: 00:00:00 UTC on the bar's calendar date (``pit.midnight_utc(d)``).
- ``released_at``: ``ts + 1 day`` at 00:00:00 UTC (``pit.crypto_bar(ts)``).
- ``source``: ``'yfinance'``, ``timeframe``: ``'1d'``, ``vwap``/``trade_count``: ``None``.
- Append-only / idempotent via ``ON CONFLICT DO NOTHING``.
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

# Ensure repo ``src/`` is importable when executed directly as ``python scripts/...``
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from qt.collect import pit  # noqa: E402
from qt.collect.bars import PRICE_COLS  # noqa: E402
from qt.collect.base import insert_rows  # noqa: E402
from qt.common import config  # noqa: E402
from qt.db import conn as dbconn  # noqa: E402

log = logging.getLogger("qt.scripts.backfill_crypto_bars")

SOURCE = "yfinance"
TIMEFRAME = "1d"
DEFAULT_START_DATE = date(2016, 1, 1)
HOLDOUT_CUTOFF_UTC = datetime(2025, 12, 1, 0, 0, tzinfo=UTC)
NO_EXISTING_CAP_EXCLUSIVE_UTC = datetime(2021, 1, 1, 0, 0, tzinfo=UTC)  # inclusive 2020-12-31
YF_TIMEOUT_S = 30
YF_RETRIES = 3

FetchFn = Callable[[str, date, date], Any]


@dataclass(frozen=True)
class TickerSummary:
    ticker: str
    yf_ticker: str
    fetched: int
    valid: int
    inserted: int
    dropped: int
    min_ts: datetime | None
    max_ts: datetime | None
    earliest_existing: datetime | None
    error: str | None = None


def to_yf_ticker(ticker: str) -> str:
    """Map an asset table crypto ticker (e.g. ``BTC/USD``) to a yfinance symbol (``BTC-USD``)."""
    clean = ticker.strip().upper()
    if not clean:
        raise ValueError("ticker must be non-empty")
    if "/" in clean:
        base, quote = clean.split("/", 1)
        if not base or not quote:
            raise ValueError(f"malformed crypto ticker: {ticker!r}")
        return f"{base}-{quote}"
    if "-" in clean:
        return clean
    return f"{clean}-USD"


def compute_cutoff_utc(
    earliest_existing: datetime | None,
    holdout_cutoff: datetime = HOLDOUT_CUTOFF_UTC,
) -> datetime:
    """Return the strict exclusive UTC upper bound for backfilling an asset.

    - If ``earliest_existing`` is present: ``min(earliest_existing_utc, holdout_cutoff)``.
    - If ``earliest_existing`` is None: ``min(2021-01-01T00:00Z, holdout_cutoff)`` (caps at
      ``2020-12-31`` inclusive).
    """
    if holdout_cutoff.tzinfo is None or holdout_cutoff.utcoffset() is None:
        raise ValueError("holdout_cutoff must be timezone-aware")
    holdout_utc = holdout_cutoff.astimezone(UTC)
    if earliest_existing is None:
        return min(NO_EXISTING_CAP_EXCLUSIVE_UTC, holdout_utc)
    if earliest_existing.tzinfo is None or earliest_existing.utcoffset() is None:
        existing_utc = earliest_existing.replace(tzinfo=UTC)
    else:
        existing_utc = earliest_existing.astimezone(UTC)
    return min(existing_utc, holdout_utc)


def normalize_ts_utc(raw_idx: Any) -> datetime:
    """Normalize a yfinance index value to ``00:00:00 UTC`` on its calendar date."""
    if isinstance(raw_idx, datetime):
        d = raw_idx.astimezone(UTC).date() if raw_idx.tzinfo is not None else raw_idx.date()
        return pit.midnight_utc(d)
    if isinstance(raw_idx, date):
        return pit.midnight_utc(raw_idx)
    if hasattr(raw_idx, "to_pydatetime"):
        py_dt = raw_idx.to_pydatetime()
        d = py_dt.astimezone(UTC).date() if py_dt.tzinfo is not None else py_dt.date()
        return pit.midnight_utc(d)
    if hasattr(raw_idx, "date") and callable(raw_idx.date):
        return pit.midnight_utc(raw_idx.date())
    return pit.midnight_utc(date.fromisoformat(str(raw_idx)[:10]))


def _positive_finite(val: Any) -> float | None:
    if val is None:
        return None
    try:
        x = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(x) or x <= 0.0:
        return None
    return x


def _nonneg_finite(val: Any) -> float | None:
    if val is None:
        return None
    try:
        x = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(x) or x < 0.0:
        return None
    return x


def build_crypto_bar_rows(
    asset_id: int,
    df: Any,
    *,
    start_date: date,
    earliest_existing: datetime | None,
    holdout_cutoff: datetime = HOLDOUT_CUTOFF_UTC,
    source: str = SOURCE,
) -> tuple[list[tuple[Any, ...]], int]:
    """Convert a yfinance daily OHLCV DataFrame into ``raw_prices`` row tuples.

    Applies strict PIT bounds ``[start_date 00:00Z, cutoff_utc)``, normalizes ``ts`` to
    ``00:00:00 UTC``, computes ``released_at = pit.crypto_bar(ts)`` (``ts + 1 day``),
    and drops rows with missing/NaN/inf/non-positive OHLC values or inconsistent high/low.
    """
    if df is None or len(df) == 0:
        return [], 0

    start_utc = pit.midnight_utc(start_date)
    cutoff_utc = compute_cutoff_utc(earliest_existing, holdout_cutoff=holdout_cutoff)
    if start_utc >= cutoff_utc:
        return [], len(df)

    rows: list[tuple[Any, ...]] = []
    dropped = 0
    seen_ts: set[datetime] = set()

    for idx, rec in df.iterrows():
        try:
            ts = normalize_ts_utc(idx)
        except (TypeError, ValueError):
            dropped += 1
            continue

        if ts < start_utc or ts >= cutoff_utc or ts in seen_ts:
            dropped += 1
            continue

        o = _positive_finite(rec.get("Open"))
        h = _positive_finite(rec.get("High"))
        low = _positive_finite(rec.get("Low"))
        c = _positive_finite(rec.get("Close"))
        if o is None or h is None or low is None or c is None or low > h:
            dropped += 1
            continue

        vol = _nonneg_finite(rec.get("Volume"))
        rel = pit.crypto_bar(ts)
        seen_ts.add(ts)
        rows.append((asset_id, TIMEFRAME, ts, o, h, low, c, vol, None, None, source, rel))

    rows.sort(key=lambda r: r[2])
    return rows, dropped


def fetch_yf_history(
    yf_ticker: str,
    start: date,
    end: date,
    *,
    retries: int = YF_RETRIES,
    sleep: Callable[[float], None] = time.sleep,
) -> Any:
    """Fetch daily OHLCV bars from yfinance for ``[start, end)`` with exponential backoff."""
    import yfinance as yf

    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            return yf.Ticker(yf_ticker).history(
                start=start.isoformat(),
                end=end.isoformat(),
                interval="1d",
                auto_adjust=False,
                actions=False,
                timeout=YF_TIMEOUT_S,
            )
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if attempt == retries:
                raise
            delay = float(2 ** (attempt - 1))
            log.warning(
                "yfinance_crypto_fetch_retry",
                extra={
                    "yf_ticker": yf_ticker,
                    "attempt": attempt,
                    "delay_s": delay,
                    "error": str(exc),
                },
            )
            sleep(delay)
    assert last_err is not None
    raise last_err


def _normalize_ticker_filter(tickers: Sequence[str] | None) -> set[str] | None:
    if not tickers:
        return None
    out: set[str] = set()
    for item in tickers:
        for tok in item.split(","):
            clean = tok.strip().upper()
            if clean:
                out.add(clean)
    return out or None


def backfill_crypto_bars(
    conn: Any,
    *,
    start_date: date = DEFAULT_START_DATE,
    tickers: Sequence[str] | None = None,
    dry_run: bool = False,
    fetcher: FetchFn = fetch_yf_history,
    holdout_cutoff: datetime = HOLDOUT_CUTOFF_UTC,
    sleep_s: float = 0.25,
) -> list[TickerSummary]:
    """Backfill historical crypto 1d bars from yfinance into ``raw_prices``."""
    assets = conn.execute(
        "SELECT asset_id, ticker FROM assets "
        "WHERE asset_class = 'crypto' AND alpaca_tradable "
        "ORDER BY ticker"
    ).fetchall()

    wanted = _normalize_ticker_filter(tickers)
    if wanted is not None:
        assets = [(aid, t) for aid, t in assets if t.upper() in wanted]

    summaries: list[TickerSummary] = []
    start_utc = pit.midnight_utc(start_date)

    for i, (asset_id, ticker) in enumerate(assets):
        yf_ticker = to_yf_ticker(ticker)
        row = conn.execute(
            "SELECT min(ts) FROM raw_prices WHERE asset_id = %s AND timeframe = %s",
            (asset_id, TIMEFRAME),
        ).fetchone()
        earliest_existing: datetime | None = row[0] if row else None
        cutoff_utc = compute_cutoff_utc(earliest_existing, holdout_cutoff=holdout_cutoff)

        if start_utc >= cutoff_utc:
            summaries.append(
                TickerSummary(
                    ticker=ticker,
                    yf_ticker=yf_ticker,
                    fetched=0,
                    valid=0,
                    inserted=0,
                    dropped=0,
                    min_ts=None,
                    max_ts=None,
                    earliest_existing=earliest_existing,
                )
            )
            continue

        # Request an extra calendar day if cutoff has a non-zero time-of-day, then filter strictly
        has_tod = (cutoff_utc.hour, cutoff_utc.minute, cutoff_utc.second) != (0, 0, 0)
        end_date = cutoff_utc.date() + (timedelta(days=1) if has_tod else timedelta(0))

        try:
            df = fetcher(yf_ticker, start_date, end_date)
        except Exception as exc:  # noqa: BLE001
            log.warning(
                "yfinance_crypto_fetch_failed",
                extra={"ticker": ticker, "yf_ticker": yf_ticker, "error": str(exc)},
            )
            summaries.append(
                TickerSummary(
                    ticker=ticker,
                    yf_ticker=yf_ticker,
                    fetched=0,
                    valid=0,
                    inserted=0,
                    dropped=0,
                    min_ts=None,
                    max_ts=None,
                    earliest_existing=earliest_existing,
                    error=f"{type(exc).__name__}: {exc}",
                )
            )
            continue

        fetched_count = 0 if df is None else len(df)
        rows, dropped = build_crypto_bar_rows(
            asset_id,
            df,
            start_date=start_date,
            earliest_existing=earliest_existing,
            holdout_cutoff=holdout_cutoff,
            source=SOURCE,
        )

        inserted = 0
        if rows and not dry_run:
            stats = insert_rows(conn, "raw_prices", PRICE_COLS, rows)
            conn.commit()
            inserted = stats.inserted

        min_ts = rows[0][2] if rows else None
        max_ts = rows[-1][2] if rows else None
        summaries.append(
            TickerSummary(
                ticker=ticker,
                yf_ticker=yf_ticker,
                fetched=fetched_count,
                valid=len(rows),
                inserted=inserted,
                dropped=dropped,
                min_ts=min_ts,
                max_ts=max_ts,
                earliest_existing=earliest_existing,
            )
        )

        if sleep_s > 0 and i + 1 < len(assets):
            time.sleep(sleep_s)

    return summaries


def _fmt_dt(dt: datetime | None) -> str:
    return dt.astimezone(UTC).strftime("%Y-%m-%d") if dt is not None else "-"


def format_summary_table(summaries: Sequence[TickerSummary], *, dry_run: bool = False) -> str:
    """Format a clean fixed-width summary table for CLI output."""
    header = (
        f"{'Ticker':<12} {'YF':<12} {'Fetched':>8} {'Valid':>8} {'Inserted':>8} "
        f"{'Min TS':<12} {'Max TS':<12} {'EarliestDB':<12} {'Status'}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    tot_fetched = tot_valid = tot_inserted = 0
    for s in summaries:
        tot_fetched += s.fetched
        tot_valid += s.valid
        tot_inserted += s.inserted
        status = f"ERROR: {s.error}" if s.error else ("dry-run" if dry_run else "ok")
        lines.append(
            f"{s.ticker:<12} {s.yf_ticker:<12} {s.fetched:>8} {s.valid:>8} {s.inserted:>8} "
            f"{_fmt_dt(s.min_ts):<12} {_fmt_dt(s.max_ts):<12} "
            f"{_fmt_dt(s.earliest_existing):<12} {status}"
        )
    lines.append(sep)
    mode = "DRY-RUN" if dry_run else "COMMITTED"
    lines.append(
        f"{'TOTAL':<12} {len(summaries):<12} {tot_fetched:>8} {tot_valid:>8} {tot_inserted:>8} "
        f"{'':<12} {'':<12} {'':<12} {mode}"
    )
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Backfill historical crypto 1d OHLCV bars from yfinance into raw_prices."
    )
    parser.add_argument(
        "--start",
        default=DEFAULT_START_DATE.isoformat(),
        help=f"Inclusive start date (YYYY-MM-DD, default {DEFAULT_START_DATE.isoformat()}).",
    )
    parser.add_argument(
        "--tickers",
        nargs="+",
        default=None,
        help="Optional subset of crypto tickers (e.g. BTC/USD ETH/USD or BTC/USD,ETH/USD).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Fetch and validate rows without writing anything to Postgres.",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=0.25,
        help="Seconds to sleep between yfinance requests (default 0.25).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    start_date = date.fromisoformat(args.start)
    settings = config.load()
    logging.basicConfig(
        level=getattr(logging, settings.config.app.logging.level, logging.INFO),
        format="%(asctime)s %(levelname)-7s %(message)s",
    )
    logging.getLogger("yfinance").setLevel(logging.WARNING)

    with dbconn.connect(settings) as conn:
        summaries = backfill_crypto_bars(
            conn,
            start_date=start_date,
            tickers=args.tickers,
            dry_run=args.dry_run,
            sleep_s=args.sleep,
        )

    print(format_summary_table(summaries, dry_run=args.dry_run))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
