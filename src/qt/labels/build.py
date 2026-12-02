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
    acts = {int(a): g for a, g in acts.groupby("asset_id")} if not acts.empty else {}
    series = {int(a): _adjusted(g, acts.get(int(a)), now, settings)
              for a, g in bars.groupby("asset_id") if int(a) in assets.index}  # fmt: skip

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


def build(conn: psycopg.Connection, settings: Settings, since: date, until: date,
          run_id: str | None = None, now: datetime | None = None) -> int:  # fmt: skip
    """Write label rows with decision dates (ET) in [since, until]. Returns rows written."""
    now = now or datetime.now(UTC)
    f = settings.config.features
    sync_registry(conn, settings)
    sync_registry(conn, settings, MARKET_NAME)
    assets, series, bench = adjusted_series(conn, settings, now)
    by_ticker = {t: int(a) for a, t in assets["ticker"].items()}

    lo, hi = decision_time(since, f.build.run_et), decision_time(until, f.build.run_et)
    v = settings.config.labels.version
    written = 0
    with conn.cursor() as cur:
        cur.execute("CREATE TEMP TABLE IF NOT EXISTS _labels_stage (LIKE labels "
                    "INCLUDING DEFAULTS) ON COMMIT PRESERVE ROWS")  # fmt: skip
        cur.execute("TRUNCATE _labels_stage")
        with cur.copy(f"COPY _labels_stage ({', '.join(COLS)}) FROM STDIN") as cp:
            for aid, s in series.items():
                a = assets.loc[aid]
                rows = asset_rows(s, bench(a["asset_class"], a["ticker"]), a["asset_class"],
                                  pd.notna(a["listed_until"]), settings)  # fmt: skip
                rows = rows[(rows["decision_at"] >= lo) & (rows["decision_at"] <= hi)]
                for r in rows.itertuples(index=False):
                    cp.write_row((r.decision_at, aid, LABEL_NAME, v, r.label, r.meta_target,
                                  r.excess_ret, r.sigma, r.known_at, run_id))  # fmt: skip
            # market_cash: the market_labels symbols vs cash, in their configured class
            for cls, sym in settings.config.labels.market_labels.items():
                aid = by_ticker.get(sym, by_ticker.get(f"{sym}/USD"))
                if aid not in series:
                    continue
                rows = asset_rows(series[aid], None, cls, pd.notna(assets.loc[aid, "listed_until"]),
                                  settings)  # fmt: skip
                rows = rows[(rows["decision_at"] >= lo) & (rows["decision_at"] <= hi)]
                for r in rows.itertuples(index=False):
                    cp.write_row((r.decision_at, aid, MARKET_NAME, v, r.label, r.meta_target,
                                  r.excess_ret, r.sigma, r.known_at, run_id))  # fmt: skip
        cur.execute(f"INSERT INTO labels ({', '.join(COLS)}) SELECT {', '.join(COLS)} "
                    "FROM _labels_stage ON CONFLICT DO NOTHING")  # fmt: skip
        written = cur.rowcount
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
