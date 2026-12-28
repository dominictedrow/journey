"""Labels job and backfill CLI (component doc §4): ``python -m qt.labels.build``.

Each asset's whole adjusted close history is labelled in one pass (the EWMA sigma depends on where
the series starts, so a window would change it), then only rows with decision dates in the
requested range are written. A row's ``decision_at`` is the first feature grid time (``run_et``
every calendar day) at or after its start bar's release: the time at which that bar is the newest
one a feature can see. ``known_at`` is the release of the bar that settles the label.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, date, datetime, timedelta

import pandas as pd
import psycopg

from qt.common.calendar import ET
from qt.common.config import Settings
from qt.features import inputs
from qt.features.adjust import adjust
from qt.features.build import decision_time
from qt.labels.barrier import benchmark_for, label_asset

LABEL_NAME = "triple_barrier"
MARKET_NAME = "market_cash"  # market-level vote labels: market_labels symbols vs cash (D-068)
CLASSES = ("equity", "etf", "crypto")
COLS = ("decision_at", "asset_id", "label_name", "version", "label", "meta_target",
        "excess_ret", "sigma", "known_at", "run_id")  # fmt: skip
DEFAULT_CHUNK_SIZE = 200


def params(settings: Settings, label_name: str = LABEL_NAME) -> dict:
    """The label definition the version pins (everything but the job settings). triple_barrier
    excludes ``market_labels`` so its stored params match what was registered before market_cash."""
    skip = {"version", "daily_et", "daily_lookback_days"}
    cfg = settings.config.labels
    if label_name == MARKET_NAME:
        keep = {"horizon", "sigma_span", "sigma_min_periods", "barrier_mult", "market_labels"}
        return cfg.model_dump(mode="json", include=keep)
    return cfg.model_dump(mode="json", exclude=skip | {"market_labels"})


def sync_registry(conn: psycopg.Connection, settings: Settings,
                  label_name: str = LABEL_NAME) -> None:  # fmt: skip
    """Register this version, or refuse if the config changed under the same version."""
    v, p = settings.config.labels.version, params(settings, label_name)
    row = conn.execute("SELECT params FROM label_registry WHERE label_name = %s AND version = %s",
                       (label_name, v)).fetchone()  # fmt: skip
    if row is None:
        conn.execute("INSERT INTO label_registry (label_name, version, params) VALUES (%s, %s, %s)",
                     (label_name, v, json.dumps(p)))  # fmt: skip
    elif row[0] != p:
        raise RuntimeError(f"{label_name} config changed but labels.version is still {v}: bump it")


def decision_slots(ready: pd.Series, hhmm: str) -> pd.Series:
    """First ``hhmm`` ET grid time at or after each release time (UTC)."""
    et = pd.to_datetime(ready, utc=True).dt.tz_convert(ET)
    same = pd.Series([decision_time(d, hhmm) for d in et.dt.date], index=ready.index)
    nxt = pd.Series([decision_time(d + timedelta(days=1), hhmm) for d in et.dt.date],
                    index=ready.index)  # fmt: skip
    return same.where(pd.to_datetime(ready, utc=True) <= same, nxt)


def asset_rows(bars: pd.DataFrame, bench: pd.Series | None, cls: str, delisted: bool,
               settings: Settings) -> pd.DataFrame:  # fmt: skip
    """Label rows for one asset. ``bars``: date, adj_close, released_at (sorted by date).
    ``bench``: benchmark adjusted close by date, or None for cash."""
    close = bars["adj_close"].to_numpy(dtype=float)
    b = None if bench is None else bench.reindex(bars["date"]).to_numpy(dtype=float)
    lf = label_asset(close, b, cls, settings.config.labels, delisted=delisted)
    ok = lf.known_idx >= 0
    if not ok.any():
        return pd.DataFrame(columns=COLS[:-1])
    ready = pd.to_datetime(bars["released_at"], utc=True).reset_index(drop=True)
    out = pd.DataFrame({
        "decision_at": decision_slots(ready, settings.config.features.build.run_et)[ok].to_numpy(),
        "label": lf.label[ok].astype(int),
        "meta_target": lf.meta_target[ok],
        "excess_ret": lf.excess_ret[ok],
        "sigma": lf.sigma[ok],
        "known_at": ready.iloc[lf.known_idx[ok]].to_numpy(),
    })  # fmt: skip
    # bars released together (a late batch) share a slot: the newest one is what T sees
    out = out.drop_duplicates("decision_at", keep="last")
    return out[out["known_at"] > out["decision_at"]]


def _adjusted(b: pd.DataFrame, acts: pd.DataFrame | None, now: datetime, settings) -> pd.DataFrame:
    a = adjust(b, acts, now, settings.config.features.adjust) if acts is not None and len(acts) \
        else b.sort_values("date").assign(adj_close=b["close"])  # fmt: skip
    return a[["date", "adj_close", "released_at"]].reset_index(drop=True)


def _map_chunk_actions(
    raw_acts: pd.DataFrame,
    tickers_hist: pd.DataFrame,
    all_assets: pd.DataFrame,
    manual_acts: pd.DataFrame,
    chunk_bars: pd.DataFrame,
) -> dict[int, pd.DataFrame]:
    """Map pre-loaded corporate actions to the assets present in ``chunk_bars``."""
    out = inputs.map_actions_to_assets(raw_acts, tickers_hist, all_assets, chunk_bars).assign(
        manual=False
    )
    if not manual_acts.empty:
        chunk_ids = set(chunk_bars["asset_id"].unique())
        extra = manual_acts[manual_acts["asset_id"].isin(chunk_ids)]
        if not extra.empty:
            out = pd.concat([out, extra], ignore_index=True)
    return {int(a): g for a, g in out.groupby("asset_id")} if not out.empty else {}


def adjusted_series(conn: psycopg.Connection, settings: Settings, now: datetime,
                    tickers: set[str] | None = None):  # fmt: skip
    """``(assets, series, bench)``: the labelled assets (indexed by asset_id), each one's adjusted
    close (date, adj_close, released_at; bars released by ``now``), and ``bench(cls, ticker)``
    -> the benchmark's adjusted close by date, or None for cash. ``tickers`` limits the loaded
    bars to those assets plus every benchmark (the SVM label needs only the mentioned ones)."""
    f, lc = settings.config.features, settings.config.labels
    assets = inputs.load_assets(conn)
    assets = assets[assets["asset_class"].isin(CLASSES)].set_index("asset_id")
    by_ticker = {t: int(a) for a, t in assets["ticker"].items()}
    ids = None
    if tickers is not None:
        syms = set(tickers) | set(lc.benchmark.values()) | {lc.crypto_alt_benchmark}
        ids = [by_ticker[s] for t in syms for s in (t, f"{t}/USD") if s in by_ticker]
    excl = inputs.bar_exclusions(conn, settings.config.collect.identity_overrides)
    bars = inputs.load_bars(conn, now, f.bars, asset_ids=ids, exclude=excl)
    acts = inputs.mapped_corp_actions(conn, now, bars, f.adjust.manual)
    acts_map = {int(a): g for a, g in acts.groupby("asset_id")} if not acts.empty else {}
    del acts
    series = {int(a): _adjusted(g, acts_map.get(int(a)), now, settings)
              for a, g in bars.groupby("asset_id") if int(a) in assets.index}  # fmt: skip
    del bars, acts_map

    def bench(cls: str, ticker: str) -> pd.Series | None:
        sym = benchmark_for(cls, ticker, lc)
        if sym is None:
            return None
        aid = by_ticker.get(sym, by_ticker.get(f"{sym}/USD"))
        s = series.get(aid) if aid is not None else None
        if s is None:
            raise RuntimeError(f"benchmark {sym} has no bars")
        return s.set_index("date")["adj_close"]

    return assets, series, bench


def _flush_stage(cur: psycopg.Cursor) -> int:
    cur.execute(
        f"INSERT INTO labels ({', '.join(COLS)}) SELECT {', '.join(COLS)} "
        "FROM _labels_stage ON CONFLICT DO NOTHING"
    )
    n = cur.rowcount
    cur.execute("TRUNCATE _labels_stage")
    return max(n, 0)


def build(conn: psycopg.Connection, settings: Settings, since: date, until: date,
          run_id: str | None = None, now: datetime | None = None,
          chunk_size: int = DEFAULT_CHUNK_SIZE) -> int:  # fmt: skip
    """Write label rows with decision dates (ET) in [since, until]. Returns rows written.

    Streams bars and label computation in chunks of ``chunk_size`` assets and flushes
    ``_labels_stage`` per chunk so peak RAM stays bounded regardless of universe size.
    """
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    now = now or datetime.now(UTC)
    f, lc = settings.config.features, settings.config.labels
    sync_registry(conn, settings)
    sync_registry(conn, settings, MARKET_NAME)

    all_assets = inputs.load_assets(conn)
    assets = all_assets[all_assets["asset_class"].isin(CLASSES)].set_index("asset_id")
    by_ticker = {t: int(a) for a, t in assets["ticker"].items()}
    excl = inputs.bar_exclusions(conn, settings.config.collect.identity_overrides)

    # Pre-load compact corporate-action metadata once; map per asset chunk below.
    raw_acts = inputs.load_corp_actions(conn, now)
    tickers_hist = inputs.with_name_changes(inputs.ticker_history(conn), raw_acts, all_assets)
    manual_acts = inputs.manual_actions(f.adjust.manual, all_assets)
    if not manual_acts.empty:
        manual_acts = manual_acts[manual_acts["released_at"] <= pd.Timestamp(now)]

    # Pre-load only benchmark and market_labels series (a handful of assets).
    bench_syms = set(lc.benchmark.values()) | {lc.crypto_alt_benchmark}
    market_syms = set(lc.market_labels.values())
    special_ids = sorted(
        {
            by_ticker[s]
            for t in (bench_syms | market_syms)
            for s in (t, f"{t}/USD")
            if s in by_ticker
        }
    )
    special_series: dict[int, pd.DataFrame] = {}
    if special_ids:
        sp_bars = inputs.load_bars(conn, now, f.bars, asset_ids=special_ids, exclude=excl)
        if not sp_bars.empty:
            sp_acts = _map_chunk_actions(raw_acts, tickers_hist, all_assets, manual_acts, sp_bars)
            for a, g in sp_bars.groupby("asset_id"):
                aid = int(a)
                if aid in assets.index:
                    special_series[aid] = _adjusted(g, sp_acts.get(aid), now, settings)
            del sp_acts
        del sp_bars
    bench_close: dict[int, pd.Series] = {
        aid: s.set_index("date")["adj_close"] for aid, s in special_series.items()
    }

    def bench(cls: str, ticker: str) -> pd.Series | None:
        sym = benchmark_for(cls, ticker, lc)
        if sym is None:
            return None
        aid = by_ticker.get(sym, by_ticker.get(f"{sym}/USD"))
        s = bench_close.get(aid) if aid is not None else None
        if s is None:
            raise RuntimeError(f"benchmark {sym} has no bars")
        return s

    lo, hi = decision_time(since, f.build.run_et), decision_time(until, f.build.run_et)
    v = lc.version
    written = 0
    all_aids = [int(a) for a in assets.index]

    with conn.cursor() as cur:
        cur.execute("CREATE TEMP TABLE IF NOT EXISTS _labels_stage (LIKE labels "
                    "INCLUDING DEFAULTS) ON COMMIT PRESERVE ROWS")  # fmt: skip
        cur.execute("TRUNCATE _labels_stage")

        for start in range(0, len(all_aids), chunk_size):
            chunk_ids = all_aids[start : start + chunk_size]
            chunk_bars = inputs.load_bars(conn, now, f.bars, asset_ids=chunk_ids, exclude=excl)
            if chunk_bars.empty:
                continue
            chunk_acts = _map_chunk_actions(
                raw_acts, tickers_hist, all_assets, manual_acts, chunk_bars
            )
            with cur.copy(f"COPY _labels_stage ({', '.join(COLS)}) FROM STDIN") as cp:
                for a, g in chunk_bars.groupby("asset_id"):
                    aid = int(a)
                    if aid not in assets.index:
                        continue
                    s = _adjusted(g, chunk_acts.get(aid), now, settings)
                    row_meta = assets.loc[aid]
                    rows = asset_rows(
                        s,
                        bench(row_meta["asset_class"], row_meta["ticker"]),
                        row_meta["asset_class"],
                        pd.notna(row_meta["listed_until"]),
                        settings,
                    )
                    rows = rows[(rows["decision_at"] >= lo) & (rows["decision_at"] <= hi)]
                    for r in rows.itertuples(index=False):
                        cp.write_row((r.decision_at, aid, LABEL_NAME, v, r.label, r.meta_target,
                                      r.excess_ret, r.sigma, r.known_at, run_id))  # fmt: skip
            written += _flush_stage(cur)
            del chunk_bars, chunk_acts

        # market_cash: the market_labels symbols vs cash, in their configured class
        with cur.copy(f"COPY _labels_stage ({', '.join(COLS)}) FROM STDIN") as cp:
            for cls, sym in lc.market_labels.items():
                aid = by_ticker.get(sym, by_ticker.get(f"{sym}/USD"))
                if aid not in special_series:
                    continue
                rows = asset_rows(
                    special_series[aid],
                    None,
                    cls,
                    pd.notna(assets.loc[aid, "listed_until"]),
                    settings,
                )
                rows = rows[(rows["decision_at"] >= lo) & (rows["decision_at"] <= hi)]
                for r in rows.itertuples(index=False):
                    cp.write_row((r.decision_at, aid, MARKET_NAME, v, r.label, r.meta_target,
                                  r.excess_ret, r.sigma, r.known_at, run_id))  # fmt: skip
        written += _flush_stage(cur)
    conn.commit()
    return written


def run(settings: Settings, connect, since: date, until: date, job: str = "labels_backfill") -> int:
    from qt.common.runs import run_context

    with run_context(job, settings, connect) as r, connect() as conn:
        return build(conn, settings, since, until, run_id=r.run_id)


def run_daily(settings: Settings, connect, now: datetime | None = None) -> int:
    today = pd.Timestamp(now or datetime.now(UTC)).tz_convert(ET).date()
    since = today - timedelta(days=settings.config.labels.daily_lookback_days)
    return run(settings, connect, since, today, job="labels_daily")


def main(argv: list[str] | None = None) -> int:
    from qt.common import config
    from qt.common import logging as qtlog
    from qt.db import conn as dbconn

    ap = argparse.ArgumentParser(prog="python -m qt.labels.build")
    ap.add_argument("--since", type=date.fromisoformat)
    ap.add_argument("--until", type=date.fromisoformat)
    ap.add_argument("--daily", action="store_true", help="the last daily_lookback_days only")
    a = ap.parse_args(argv)
    settings = config.load()
    connect = lambda: dbconn.connect(settings)  # noqa: E731
    qtlog.setup(settings, connect=connect)
    if a.daily:
        n = run_daily(settings, connect)
    elif a.since:
        n = run(settings, connect, a.since, a.until or pd.Timestamp.now(tz=ET).date())
    else:
        ap.print_usage()
        return 2
    print(f"labels: {n:,} rows written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
