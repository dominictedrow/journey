"""Builds one ``EngineInput`` per decision time T from the DB (component doc 05 section 3).

``InputBuilder`` preloads the whole window once (features, bars, fundamentals, assets, membership,
calendar) and then ``build(session, ...)`` only slices memory, so a 1,200-session backtest runs
no per-session query. Point-in-time rules:

- ``features``: a row's ``asof`` is the decision time it was built for (the feature build already
  cut every input at ``released_at <= T``), so session T reads the rows with ``asof`` on T's date.
- ``raw_prices``: a bar is usable from the first decision time T >= its ``released_at``
  (``key_dates``). Equity bars key to their own session; a UTC-day crypto bar is released at
  00:xx Z and so keys to the next ET day.
- ``raw_fundamentals``: facts with ``released_at <= T`` only (``features.fundamentals`` replays
  every filing vintage; one snapshot per release time).
- ``index_membership``: newest snapshot released by T (``features.inputs.members_at``).
- Not point-in-time (reference snapshots): ``assets.alpaca_tradable`` and ``assets.gics_sector``.
"""

from __future__ import annotations

import bisect
import math
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd

from qt.common.calendar import TradingCalendar
from qt.common.config import Config
from qt.features import fundamentals as fund
from qt.features import inputs as finputs
from qt.features.build import decision_time
from qt.features.inputs import ET
from qt.rules.types import (
    CANDIDATE_COLUMNS,
    Book,
    EngineInput,
    EngineState,
    Regime,
)

QUADS = ("goldilocks", "reflation", "stagflation", "deflation")
# candidate column <- (feature name); atr and the specials are derived in build()
FEATURE_COLUMNS = {
    "sigma_63d": "rvol_63d", "vol_252d": "rvol_252d", "beta_252d": "beta_252d",
    "history_days": "history_days", "quality_rank": "comp_quality",
    "low_vol_rank": "comp_low_vol", "value_rank": "comp_value", "momentum_rank": "comp_momentum",
    "earn_sessions_next": "earn_days_next", "p_sma200": "p_sma200", "mr_z": "mr_z_63d",
    "net_debt_ebitda": "net_debt_ebitda",
}  # fmt: skip
FEATURE_NAMES = (*FEATURE_COLUMNS.values(), "atr_14_pct", "ret_1d")
REGIME_NAMES = (*(f"quad_{q}" for q in QUADS), "hmm_p_stress", "stress_score")
NEWS_SHOCK_FEATURE = "news_shock"
_MIN_EQUITIES_FOR_FRESHNESS_CHECK = 50
_MIN_FRESH_EQUITY_FEATURE_COVERAGE = 0.5


# ---------------------------------------------------------------- pure transforms
def _day(ts: pd.Series) -> pd.Series:
    return ts.dt.normalize().dt.tz_localize(None)


def asof_dates(asof: pd.Series) -> pd.Series:
    """ET calendar date (naive midnight) of each decision-time ``asof``."""
    return _day(pd.to_datetime(asof, utc=True).dt.tz_convert(ET))


def key_dates(released_at: pd.Series, run_et: str) -> pd.Series:
    """First decision date whose T (``run_et`` ET) is at or after each ``released_at``."""
    h, m = (int(x) for x in run_et.split(":")[:2])
    et = pd.to_datetime(released_at, utc=True).dt.tz_convert(ET)
    late = (et.dt.hour * 60 + et.dt.minute) > h * 60 + m
    return _day(et) + pd.to_timedelta(late.astype(int), unit="D")


def pivot_wide(long: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
    """Long ``date, asset_id, value`` -> wide frame (date index, asset_id columns)."""
    if long.empty:
        return pd.DataFrame(dtype=float)
    long = long.sort_values([date_col, "asset_id"], kind="stable")  # ties keep the input order
    w = long.drop_duplicates([date_col, "asset_id"], keep="last")
    return w.pivot(index=date_col, columns="asset_id", values="value").sort_index()


def trailing_mean(wide: pd.DataFrame, window: int) -> pd.DataFrame:
    """Mean of the last ``window`` rows; NaN until the window is full (a missing bar breaks it)."""
    return wide.rolling(window, min_periods=window).mean()


def count_fcf_positive(cfo_q: dict, capex_q: dict, n: int) -> float:
    """Of the last ``n`` quarters with both CFO and capex, how many had FCF > 0 (NaN if none)."""
    ends = sorted(set(cfo_q) & set(capex_q))[-n:]
    if not ends:
        return float("nan")
    return float(sum(cfo_q[e] - capex_q[e] > 0 for e in ends))


def first_sessions_of_week(sessions: list[date]) -> set[date]:
    """The first XNYS session of each ISO week (a holiday Monday moves it to the next session)."""
    out: set[date] = set()
    prev = None
    for s in sorted(sessions):
        wk = s.isocalendar()[:2]
        if wk != prev:
            out.add(s)
        prev = wk
    return out


def fill_dates(sessions, next_session) -> pd.DataFrame:
    """Per decision session: the bar date an equity/etf order and a crypto order fills on."""
    return pd.DataFrame({
        "decision_session": list(sessions),
        "equity": [pd.Timestamp(next_session(s)) for s in sessions],
        "crypto": [pd.Timestamp(s) + pd.Timedelta(days=1) for s in sessions],
    })  # fmt: skip


def fill_rows(bars: pd.DataFrame, sessions, next_session) -> pd.DataFrame:
    """Rows ``(decision_session, asset_id) -> vwap, open, asset_class`` of the fill bars.

    ``bars``: asset_id, date (bar date: ET for equity/etf, UTC for crypto), open, vwap,
    asset_class. Equity/etf fill on the next XNYS session's bar; crypto on the first UTC-day bar
    that starts after T, i.e. the UTC day after T's ET date.
    """
    fd = fill_dates(sessions, next_session)
    parts = []
    for cls, mask in (("crypto", bars["asset_class"] == "crypto"),
                      ("equity", bars["asset_class"].isin(["equity", "etf"]))):  # fmt: skip
        m = fd.rename(columns={cls: "date"})[["decision_session", "date"]]
        parts.append(m.merge(bars[mask], on="date"))
    out = pd.concat(parts, ignore_index=True)
    out = out.sort_values(["decision_session", "asset_id"])
    return out.set_index(["decision_session", "asset_id"])[["vwap", "open", "asset_class"]]


def cut_released(df: pd.DataFrame, t: datetime, col: str = "released_at") -> pd.DataFrame:
    """Point-in-time filter: rows released at or before ``t``."""
    return df[pd.to_datetime(df[col], utc=True) <= pd.Timestamp(t)]


def news_shock_percentiles(shock_wide: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional percentile rank of ``news_shock`` per date; non-positive shocks -> NaN."""
    if shock_wide.empty:
        return pd.DataFrame(dtype=float)
    pct = shock_wide.rank(axis=1, pct=True)
    return pct.where(shock_wide > 0)


def latest_news_events(
    shock_pct: pd.DataFrame, asof_date: pd.Timestamp, ids: list[int]
) -> tuple[pd.Series, pd.Series]:
    """Per asset_id at ``asof_date``: (news_shock_pct, catalyst_days_ago) of latest event <= d."""
    idx = pd.Index(ids, name="asset_id")
    if shock_pct.empty or not ids:
        nan = pd.Series(np.nan, index=idx, dtype=float)
        return nan, nan.copy()
    sub = shock_pct.loc[:asof_date]
    if sub.empty:
        nan = pd.Series(np.nan, index=idx, dtype=float)
        return nan, nan.copy()
    pct_out: dict[int, float] = {}
    days_out: dict[int, float] = {}
    for aid in ids:
        if aid not in sub.columns:
            continue
        col = sub[aid].dropna()
        if col.empty:
            continue
        last_dt = col.index[-1]
        pct_out[aid] = float(col.iloc[-1])
        days_out[aid] = float((asof_date - last_dt).days)
    return (
        pd.Series(pct_out, index=idx, dtype=float),
        pd.Series(days_out, index=idx, dtype=float),
    )


def summarize_votes(votes_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate ``model_votes`` rows by ``(date, market)`` -> ``p_up, p_down, p_up_std``."""
    empty_idx = pd.MultiIndex.from_tuples([], names=["date", "market"])
    cols = ["p_up", "p_down", "p_up_std"]
    if votes_df.empty:
        return pd.DataFrame(columns=cols, index=empty_idx, dtype=float)
    df = votes_df.sort_values("asof", kind="stable").copy()
    df["date"] = asof_dates(df["asof"])
    df = df.drop_duplicates(subset=["date", "market", "model"], keep="last")
    g = df.groupby(["date", "market"], sort=True)
    return pd.DataFrame(
        {
            "p_up": g["p_up"].mean(),
            "p_down": g["p_down"].mean(),
            "p_up_std": g["p_up"].std(),
        },
        dtype=float,
    )


def label_barriers(asset_class: pd.Series, sigma_63d: pd.Series, cfg: Config) -> pd.Series:
    """Symmetric triple-barrier return magnitude: ``barrier_mult * sigma_daily * sqrt(horizon)``."""
    lc = cfg.labels
    scale = asset_class.map(
        lambda cls: (
            lc.barrier_mult[cls]
            * math.sqrt(lc.horizon[cls] / (365.0 if cls == "crypto" else 252.0))
            if cls in lc.barrier_mult and cls in lc.horizon
            else np.nan
        )
    ).astype(float)
    return sigma_63d.astype(float) * scale


def check_equity_feature_freshness(
    assets: pd.DataFrame,
    members: set[int],
    row: dict[str, pd.Series],
) -> tuple[str, ...]:
    """Return ``('features',)`` when a >=50-equity universe has <50% core feature coverage on T."""
    if "asset_class" not in assets.columns:
        return ()
    cls = assets["asset_class"]
    if "tradable" in assets.columns:
        trad = assets["tradable"].fillna(False).astype(bool)
    else:
        trad = pd.Series(True, index=assets.index, dtype=bool)
    tradable_eq = assets.index[(cls == "equity") & trad]
    if len(tradable_eq) < _MIN_EQUITIES_FOR_FRESHNESS_CHECK:
        return ()
    mem_eq = tradable_eq.intersection(pd.Index(list(members))) if members else pd.Index([])
    ref_eq = mem_eq if len(mem_eq) >= _MIN_EQUITIES_FOR_FRESHNESS_CHECK else tradable_eq
    atr_ok = row.get("atr_14_pct", pd.Series(dtype=float)).reindex(ref_eq).notna()
    vol_key = "rvol_63d" if "rvol_63d" in row else ("vol_21d" if "vol_21d" in row else None)
    core_ok = (atr_ok & row[vol_key].reindex(ref_eq).notna()) if vol_key is not None else atr_ok
    if float(core_ok.mean()) < _MIN_FRESH_EQUITY_FEATURE_COVERAGE:
        return ("features",)
    return ()


# ---------------------------------------------------------------- the builder
class InputBuilder:
    def __init__(self, conn, cfg: Config, start: date, end: date, *, live: bool = False) -> None:
        """``live=True`` (D-063): the live cycle may READ inputs dated after holdout.start to
        make today's decision. Nothing here fits on labels; fits stay pre-holdout
        (baseline.fit_live_c)."""
        self.cfg, self.rc = cfg, cfg.rules
        ic = self.rc.inputs
        self.run_et = cfg.features.build.run_et
        self.cal = TradingCalendar(cfg.calendar)
        lo = start - timedelta(days=ic.warmup_days)
        hi = end + timedelta(days=ic.fill_lookahead_days)
        self._conn = conn
        self._lo = lo
        self._start = start
        self._end = end
        self._live = live
        self._news_loaded = False
        self._news_shock: pd.DataFrame = pd.DataFrame(dtype=float)
        self._news_shock_pct: pd.DataFrame = pd.DataFrame(dtype=float)
        self._votes_loaded = False
        self._votes: pd.DataFrame = summarize_votes(pd.DataFrame())
        ho = cfg.validation.holdout  # the sealed holdout is never read: clip every upper bound
        self._cap = None if (ho.unlock or live) else pd.Timestamp(ho.start, tz="UTC")
        if self._cap is not None:
            hi = min(hi, ho.start)
        self.sessions = self.cal.sessions(lo, hi)
        self._first_week = first_sessions_of_week(self.sessions)
        self.assets = finputs.load_assets(conn).set_index("asset_id")
        self.assets["tradable"] = self._tradable(conn)
        self._load_features(conn, lo, end)
        self._load_bars(conn, lo, hi)
        self._load_membership(conn, end)
        self._load_fundamentals(conn, start, end)
        self._derive(lo, end)

    # -- loading -----------------------------------------------------------
    def _tradable(self, conn) -> pd.Series:
        rows = conn.execute("SELECT asset_id, alpaca_tradable FROM assets").fetchall()
        return pd.Series(dict(rows), dtype=bool)

    def _clip(self, t: pd.Timestamp) -> pd.Timestamp:
        """Upper bound of a released_at load: never at or past the sealed holdout."""
        return t if self._cap is None else min(t, self._cap - pd.Timedelta(microseconds=1))

    def _t(self, d: date) -> pd.Timestamp:
        return decision_time(d, self.run_et)

    def _load_features(self, conn, lo: date, end: date) -> None:
        ic = self.rc.inputs
        t0, t1 = self._t(lo) - pd.Timedelta(days=1), self._t(end) + pd.Timedelta(hours=1)
        if self._cap is not None:
            t1 = min(t1, self._cap)  # asof < holdout.start
        self.feat: dict[str, pd.DataFrame] = {}
        self.reg: dict[str, pd.Series] = {}
        for name in FEATURE_NAMES + REGIME_NAMES:
            ver = ic.feature_versions.get(name, ic.default_version)
            null = "asset_id IS NULL" if name in REGIME_NAMES else "asset_id IS NOT NULL"
            rows = conn.execute(
                "SELECT asof, asset_id, value FROM features WHERE feature_name = %s "
                f"AND feature_version = %s AND {null} AND asof >= %s AND asof < %s",
                (name, ver, t0.to_pydatetime(), t1.to_pydatetime())).fetchall()  # fmt: skip
            df = pd.DataFrame(rows, columns=["asof", "asset_id", "value"])
            df = df.sort_values("asof", kind="stable")  # the newest build of a date is "last"
            df["date"] = asof_dates(df["asof"]) if len(df) else pd.Series(dtype="datetime64[ns]")
            if name in REGIME_NAMES:
                self.reg[name] = df.drop_duplicates("date", keep="last").set_index("date")["value"]
            else:
                self.feat[name] = pivot_wide(df)

    def _load_bars(self, conn, lo: date, hi: date) -> None:
        bc = self.cfg.features.bars
        rows = conn.execute(
            "SELECT asset_id, ts, open, close, volume, vwap, source, released_at FROM raw_prices "
            "WHERE timeframe = '1d' AND ts >= %s AND ts < %s AND source = ANY(%s)",
            (datetime(lo.year, lo.month, lo.day, tzinfo=UTC),
             datetime(hi.year, hi.month, hi.day, tzinfo=UTC), list(bc.source_priority))
        ).fetchall()  # fmt: skip
        df = pd.DataFrame(rows, columns=["asset_id", "ts", "open", "close", "volume", "vwap",
                                         "source", "released_at"])  # fmt: skip
        cls = self.assets["asset_class"]
        df["asset_class"] = df["asset_id"].map(cls)
        excl = set(finputs.bar_exclusions(conn, self.cfg.collect.identity_overrides))
        if excl:
            keys = pd.Series(list(zip(df["asset_id"], df["source"], strict=True)), index=df.index)
            df = df[~keys.isin(excl)]
        df = df[(df["source"] != "yfinance") | df["asset_class"].isin(bc.yfinance_classes)]
        df = df[~(df["asset_class"].isin(bc.drop_zero_volume_classes) & ~(df["volume"] > 0))]
        rank = {s: i for i, s in enumerate(bc.source_priority)}
        df = df.assign(_r=df["source"].map(rank), date=pd.to_datetime(
            finputs.bar_date(df["ts"], df["asset_class"])))  # fmt: skip
        df = df.sort_values(["asset_id", "date", "_r"]).drop_duplicates(["asset_id", "date"])
        df["key"] = key_dates(df["released_at"], self.run_et)
        for c in ("open", "close", "volume", "vwap"):
            df[c] = df[c].astype(float)
        self.bars = df

    def _load_membership(self, conn, end: date) -> None:
        cutoff = self._clip(self._t(end)).to_pydatetime()
        if self._live or self._start == self._end:
            rows = conn.execute(
                "SELECT snapshot_at, ticker, source, asset_id, released_at "
                "FROM index_membership "
                "WHERE index_code = %s AND released_at <= %s "
                "AND snapshot_at = ("
                "  SELECT max(snapshot_at) FROM index_membership "
                "  WHERE index_code = %s AND released_at <= %s"
                ") ORDER BY released_at, snapshot_at",
                ("SPX", cutoff, "SPX", cutoff),
            ).fetchall()
            m = pd.DataFrame(
                rows, columns=["snapshot_at", "ticker", "source", "asset_id", "released_at"]
            )
            for c in ("snapshot_at", "released_at"):
                m[c] = pd.to_datetime(m[c], utc=True)
        else:
            m = finputs.load_membership(conn, cutoff, "SPX")
        self._mem_rel = sorted(m["released_at"].unique())  # tz-aware Timestamps
        self._mem = m
        self._mem_cache: dict[int, set[int]] = {}

    def _members(self, t: pd.Timestamp) -> set[int]:
        n = bisect.bisect_right(self._mem_rel, t)
        if n not in self._mem_cache:
            self._mem_cache[n] = finputs.members_at(self._mem, t.to_pydatetime())
        return self._mem_cache[n]

    def _held_asset_ids(self, conn) -> set[int]:
        try:
            rows = conn.execute("SELECT asset_id FROM positions WHERE qty > 0").fetchall()
            return {int(r[0]) for r in rows}
        except Exception:  # noqa: BLE001
            return set()

    def _load_fundamentals(self, conn, start: date, end: date) -> None:
        """Per equity asset one snapshot per filing release time (>= the last one before start)."""
        fc = self.cfg.features.fundamentals
        cutoff_ts = self._clip(self._t(end))
        cutoff = cutoff_ts.to_pydatetime()
        eq = self.assets.index[self.assets["asset_class"] == "equity"]
        since_dt: datetime | None = None
        if self._live or self._start == self._end:
            needed = self._members(cutoff_ts) | self._held_asset_ids(conn)
            eq_list = [int(a) for a in eq if int(a) in needed] if needed else list(eq)
            since_dt = cutoff - timedelta(days=5 * 366)
        else:
            eq_list = list(eq)
        if not eq_list:
            self._fund = {}
            return
        facts = finputs.load_fundamentals(
            conn, cutoff, fund.tags_used(fc), eq_list, since=since_dt
        )
        t_lo = self._t(start).value
        tl_by: dict[int, pd.DataFrame] = {}
        n = self.rc.inputs.fcf_quarters
        for aid, g in facts.groupby("asset_id"):
            p = fund.parse(g)
            if p.empty:
                continue
            hists = {i: fund._histories(p, fc.concepts[i], fc.unit(i))
                     for i in fund.FLOWS + fund.INSTANTS + fund.AVERAGES}  # fmt: skip
            uniq = np.unique(p["rel"].to_numpy())
            keep = uniq[uniq >= (uniq[uniq <= t_lo].max() if (uniq <= t_lo).any() else 0)]
            rows = []
            for r in keep:
                res = {i: fund._cut(h, int(r)) for i, h in hists.items()}
                s = fund.snapshot(res, fc)
                q = {k: fund.quarters({a: b for a, b in res[k].items() if isinstance(a, tuple)},
                                      fc) for k in ("cfo", "capex")}  # fmt: skip
                sh = s["shares"] if s["shares"] is not None else s["shares2"]
                rev, fcf = s["revenue_ttm"], s["fcf_ttm"]
                rows.append({
                    "shares": np.nan if sh is None else float(sh),
                    "fcf_margin": fcf / rev if fcf is not None and rev and rev > 0 else np.nan,
                    "fcf_pos_quarters": count_fcf_positive(q["cfo"], q["capex"], n),
                })  # fmt: skip
            tl_by[int(aid)] = pd.DataFrame(rows, index=pd.to_datetime(keep, utc=True))
        self._fund = tl_by

    def _window_bounds(self) -> tuple[pd.Timestamp, pd.Timestamp]:
        t0 = self._t(self._lo) - pd.Timedelta(days=1)
        t1 = self._t(self._end) + pd.Timedelta(hours=1)
        if self._cap is not None:
            t1 = min(t1, self._cap)
        return t0, t1

    def refresh_news(self, conn=None) -> None:
        """Load (or reload) LLM ``news_shock`` features lazily so live cycles see fresh rows."""
        c = self._conn if conn is None else conn
        if c is None:
            self._news_loaded = True
            return
        t0, t1 = self._window_bounds()
        ver = 1 + self.cfg.models.llm.infer.news_feature_version_offset
        rows = c.execute(
            "SELECT asof, asset_id, value FROM features WHERE feature_name = %s "
            "AND feature_version = %s AND asset_id IS NOT NULL AND asof >= %s AND asof < %s",
            (NEWS_SHOCK_FEATURE, ver, t0.to_pydatetime(), t1.to_pydatetime()),
        ).fetchall()
        df = pd.DataFrame(rows, columns=["asof", "asset_id", "value"])
        df = df.sort_values("asof", kind="stable")
        df["date"] = asof_dates(df["asof"]) if len(df) else pd.Series(dtype="datetime64[ns]")
        self._news_shock = pivot_wide(df)
        self._news_shock_pct = news_shock_percentiles(self._news_shock)
        self._news_loaded = True

    def refresh_votes(self, conn=None) -> None:
        """Load (or reload) ``model_votes`` lazily so live cycles see fresh slot-chain rows."""
        c = self._conn if conn is None else conn
        if c is None:
            self._votes_loaded = True
            return
        t0, t1 = self._window_bounds()
        kind = "live" if self._live else "oof"
        rows = c.execute(
            "SELECT asof, market, model, p_up, p_down FROM model_votes "
            "WHERE asof >= %s AND asof < %s AND kind = %s ORDER BY asof, id",
            (t0.to_pydatetime(), t1.to_pydatetime(), kind),
        ).fetchall()
        df = pd.DataFrame(rows, columns=["asof", "market", "model", "p_up", "p_down"])
        self._votes = summarize_votes(df)
        self._votes_loaded = True

    def _votes_at(self, d: pd.Timestamp, asset_class: pd.Series) -> dict[str, pd.Series]:
        nan = pd.Series(np.nan, index=asset_class.index, dtype=float)
        if self._votes.empty or d not in self._votes.index.get_level_values("date"):
            return {"p_up": nan, "p_down": nan.copy(), "p_up_std": nan.copy()}
        day_votes = self._votes.loc[d]
        mkt = asset_class.map(lambda k: "crypto" if k == "crypto" else "equity")
        return {
            col: mkt.map(day_votes[col]).astype(float) for col in ("p_up", "p_down", "p_up_std")
        }

    # -- derived frames ------------------------------------------------------
    def _derive(self, lo: date, end: date) -> None:
        ic = self.rc.inputs
        days = pd.date_range(lo, end + timedelta(days=1))
        b = self.bars
        if len(b):
            b = b.sort_values("date", kind="stable").drop_duplicates(
                subset=["asset_id", "key"], keep="last"
            )
        px = b.pivot(index="key", columns="asset_id", values="close").sort_index()
        # ponytail: the limit is in calendar days (sessions x 7/5, covers a weekend); exact
        # session counting if a holiday-heavy gap ever matters
        lim = -(-ic.max_price_staleness_sessions * 7 // 5)
        self.px = px.reindex(days.union(px.index)).ffill(limit=lim).reindex(days)
        dv = (b["close"] * b["volume"]).rename("v")
        dvw = b.assign(v=dv).pivot(index="key", columns="asset_id", values="v").sort_index()
        sess_idx = pd.DatetimeIndex(pd.to_datetime(self.sessions))
        adv = {}
        for cls, w in ic.adv_window_days.items():
            ids = self.assets.index[self.assets["asset_class"] == cls].intersection(dvw.columns)
            if cls == "crypto":  # a UTC bar every calendar day
                adv[cls] = trailing_mean(dvw[ids].reindex(days), w)
            else:  # one bar per XNYS session
                adv[cls] = trailing_mean(dvw[ids].reindex(sess_idx), w)
        self.adv = pd.concat(adv.values(), axis=1, sort=True)
        # adjusted cumulative log return, sampled on sessions (crypto weekends accumulate)
        lr = self.feat["ret_1d"]
        sidx = sess_idx[(sess_idx >= pd.Timestamp(lo)) & (sess_idx <= pd.Timestamp(end))]
        cum = lr.reindex(days).fillna(0.0).cumsum().reindex(sidx)
        valid = lr.reindex(sidx).notna()
        self.rets = np.expm1(cum.diff().where(valid))
        n = self.rc.opportunity.strength_high_days
        self.high_n = (cum >= cum.rolling(n, min_periods=n).max()) & valid
        self.sessions_idx = sidx

    def _fund_at(self, col: str, t: pd.Timestamp) -> pd.Series:
        out = {}
        for aid, tl in self._fund.items():
            i = tl.index.searchsorted(t, side="right") - 1  # newest filing released by t
            if i >= 0:
                out[aid] = tl[col].iloc[i]
        return pd.Series(out, dtype=float)

    # -- public --------------------------------------------------------------
    def build(self, session: date, book: Book, state: EngineState, bought: frozenset[int],
              scores: pd.DataFrame) -> EngineInput:  # fmt: skip
        if self._conn is not None and (not self._news_loaded or self._live):
            self.refresh_news()
        if self._conn is not None and (not self._votes_loaded or self._live):
            self.refresh_votes()
        t = self._t(session)
        d = pd.Timestamp(session)
        row = {n: (f.loc[d] if d in f.index else pd.Series(dtype=float))
               for n, f in self.feat.items()}  # fmt: skip
        in_feat = row["atr_14_pct"].dropna().index
        cls = self.assets["asset_class"]
        mem = self._members(t)
        uni = [a for a in in_feat if cls.get(a) != "equity" or a in mem]
        ids = sorted(set(uni) | set(book.positions))
        c = pd.DataFrame(index=pd.Index(ids, name="asset_id"))
        c["ticker"] = self.assets["ticker"].reindex(ids)
        c["asset_class"] = cls.reindex(ids)
        c["sector"] = self.assets["gics_sector"].reindex(ids)
        c["tradable"] = self.assets["tradable"].reindex(ids).fillna(False).astype(bool)
        sc = scores.reindex(ids) if len(scores) else pd.DataFrame(index=ids)
        for k in ("s", "c"):
            c[k] = sc[k].astype(float) if k in sc.columns else np.nan
        votes = self._votes_at(d, c["asset_class"])
        for k in ("p_up_std", "p_up", "p_down"):
            fb = votes[k]
            c[k] = sc[k].astype(float).combine_first(fb) if k in sc.columns else fb
        c["price"] = self.px.loc[d].reindex(ids) if d in self.px.index else np.nan
        c["atr"] = row["atr_14_pct"].reindex(ids) * c["price"]
        for col, name in FEATURE_COLUMNS.items():
            c[col] = row[name].reindex(ids)
        bar = label_barriers(c["asset_class"], c["sigma_63d"], self.cfg)
        for k in ("upper_barrier", "lower_barrier"):
            c[k] = sc[k].astype(float).combine_first(bar) if k in sc.columns else bar
        nsp, cda = latest_news_events(self._news_shock_pct, d, ids)
        for k, fb in (("news_shock_pct", nsp), ("catalyst_days_ago", cda)):
            c[k] = sc[k].astype(float).combine_first(fb) if k in sc.columns else fb
        c["adv_usd"] = self.adv.loc[d].reindex(ids) if d in self.adv.index else np.nan
        c["market_cap_usd"] = self._fund_at("shares", t).reindex(ids) * c["price"]
        c["fcf_pos_quarters"] = self._fund_at("fcf_pos_quarters", t).reindex(ids)
        c["fcf_margin"] = self._fund_at("fcf_margin", t).reindex(ids)
        hn = self.high_n.loc[d] if d in self.high_n.index else pd.Series(dtype=bool)
        c["close_high_n"] = hn.reindex(ids).fillna(False).astype(bool)
        reg = {n: (s.get(d, np.nan)) for n, s in self.reg.items()}
        q = np.array([reg[f"quad_{x}"] for x in QUADS], dtype=float)
        quad = None if np.isnan(q).all() else QUADS[int(np.nanargmax(q))]
        regime = Regime(quad, float(reg["hmm_p_stress"]), float(reg["stress_score"]))
        n = self.rc.inputs.returns_rows
        pos = self.sessions_idx.searchsorted(d, side="right")
        rets = self.rets.iloc[max(0, pos - n) : pos].reindex(columns=ids)
        rets.index = rets.index.date
        stale = check_equity_feature_freshness(self.assets, mem, row)
        return EngineInput(
            asof=t.to_pydatetime().astimezone(UTC), session=session,
            is_monday_cycle=session in self._first_week, book=book, candidates=c,
            regime=regime, returns=rets, state=state, stale_feeds=stale,
            bought_this_session=bought)  # fmt: skip

    def fills(self, sessions) -> pd.DataFrame:
        """(decision_session, asset_id) -> vwap, open, asset_class of each order's fill bar."""
        b = self.bars[["asset_id", "date", "open", "vwap", "asset_class"]]
        return fill_rows(b, list(sessions), self.cal.next_session)


__all__ = ["CANDIDATE_COLUMNS", "InputBuilder"]
