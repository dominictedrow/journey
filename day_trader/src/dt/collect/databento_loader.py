"""Tier B Databento (GLBX.MDP3) historical loader and causal continuous roll adjuster.

Supports Parquet and CSV archives via pyarrow/pandas, plus optional lazy ``databento``
``.dbn`` / ``.dbn.zst`` reading when the optional ``databento`` package is installed.
"""

from __future__ import annotations

from datetime import UTC, timedelta
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from dt.common.calendar import ET
from dt.common.config import load_settings


def _read_archive_table(path: Path) -> pd.DataFrame:
    """Load a Parquet, CSV, or optional Databento DBN archive into a DataFrame."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Databento archive not found: {p}")

    suffixes = [s.lower() for s in p.suffixes]
    if ".parquet" in suffixes or ".pq" in suffixes:
        return pq.read_table(p).to_pandas()
    if ".csv" in suffixes:
        return pd.read_csv(p)
    if ".dbn" in suffixes:
        try:
            import databento as db  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "Optional package 'databento' is required to read .dbn archives; "
                "export to Parquet/CSV or install databento."
            ) from exc
        store = db.DBNStore.from_file(p)
        return store.to_df().reset_index()
    raise ValueError(f"Unsupported archive format for {p.name}; expected parquet, csv, or dbn")


def _to_utc_series(series: pd.Series) -> pd.Series:
    """Convert numeric nanoseconds/seconds or timestamp strings/objects to UTC timestamps."""
    if pd.api.types.is_integer_dtype(series):
        # Databento ts_event integers are typically Unix nanoseconds
        max_abs = int(np.nanmax(np.abs(series.to_numpy(dtype=np.int64)))) if len(series) else 0
        unit = "ns" if max_abs > 10**14 else "s"
        return pd.to_datetime(series, unit=unit, utc=True)
    return pd.to_datetime(series, utc=True)


def load_databento_mbo(
    path: Path,
    *,
    symbol: str | None = None,
) -> pd.DataFrame:
    """Load Tier B Level-3 Market-By-Order (MBO) records with strict UTC ``released_at``."""
    df = _read_archive_table(path).copy()
    if "ts_event" not in df.columns:
        if "ts" in df.columns:
            df = df.rename(columns={"ts": "ts_event"})
        else:
            raise ValueError("MBO archive must contain 'ts_event' or 'ts' column")

    required = {"order_id", "action", "side", "price", "size"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"MBO archive missing columns: {sorted(missing)}")

    df["ts_event"] = _to_utc_series(df["ts_event"])
    if "symbol" not in df.columns:
        df["symbol"] = symbol or "ES"
    elif symbol is not None:
        df = df[df["symbol"] == symbol].copy()

    df["order_id"] = df["order_id"].astype("int64")
    df["action"] = df["action"].astype(str).str.upper()
    df["side"] = df["side"].astype(str).str.upper()
    df["price"] = df["price"].astype("float64")
    df["size"] = df["size"].astype("float64")
    if "released_at" not in df.columns:
        df["released_at"] = df["ts_event"]
    else:
        df["released_at"] = _to_utc_series(df["released_at"])

    sort_cols = ["ts_event"]
    if "sequence" in df.columns:
        sort_cols.append("sequence")
    sort_cols.append("order_id")
    df = df.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)
    return df


def load_databento_mbp10(
    path: Path,
    *,
    symbol: str | None = None,
    levels: int | None = None,
) -> pd.DataFrame:
    """Load Tier B Level-2 MBP-10 snapshots standardized to UTC with ``released_at``."""
    cfg = load_settings().data.tier_b_databento
    n_levels = levels if levels is not None else cfg.mbp_levels

    df = _read_archive_table(path).copy()
    if "ts_event" not in df.columns:
        if "ts" in df.columns:
            df = df.rename(columns={"ts": "ts_event"})
        else:
            raise ValueError("MBP-10 archive must contain 'ts_event' or 'ts' column")

    df["ts_event"] = _to_utc_series(df["ts_event"])
    if "symbol" not in df.columns:
        df["symbol"] = symbol or "ES"
    elif symbol is not None:
        df = df[df["symbol"] == symbol].copy()

    expected_cols: list[str] = []
    for lvl in range(n_levels):
        # Support either 0-indexed Databento naming (bid_px_00) or 1-indexed (bid_px_1)
        idx0 = f"{lvl:02d}"
        idx1 = str(lvl + 1)
        for prefix in ("ask_px", "ask_sz", "bid_px", "bid_sz"):
            c0 = f"{prefix}_{idx0}"
            c1 = f"{prefix}_{idx1}"
            if c0 in df.columns:
                expected_cols.append(c0)
            elif c1 in df.columns:
                df[c0] = df[c1]
                expected_cols.append(c0)
            else:
                raise ValueError(f"MBP archive missing level column {c0!r} (or {c1!r})")
            df[c0] = df[c0].astype("float64")

    if "released_at" not in df.columns:
        df["released_at"] = df["ts_event"]
    else:
        df["released_at"] = _to_utc_series(df["released_at"])

    df = df.sort_values("ts_event", kind="mergesort").reset_index(drop=True)
    keep = ["symbol", "ts_event", "released_at", *expected_cols]
    return df[keep]


def load_databento_1m(
    path: Path,
    *,
    symbol: str | None = None,
    bar_minutes: int = 1,
) -> pd.DataFrame:
    """Load Databento 1-minute OHLCV bars and set ``released_at = bar_close_utc``."""
    df = _read_archive_table(path).copy()
    if "ts" not in df.columns:
        if "ts_event" in df.columns:
            df = df.rename(columns={"ts_event": "ts"})
        else:
            raise ValueError("1m archive must contain 'ts' or 'ts_event' column")

    required = {"open", "high", "low", "close", "volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"1m archive missing OHLCV columns: {sorted(missing)}")

    df["ts"] = _to_utc_series(df["ts"])
    if "symbol" not in df.columns:
        df["symbol"] = symbol or "ES"
    elif symbol is not None:
        df = df[df["symbol"] == symbol].copy()

    for col in ("open", "high", "low", "close", "volume"):
        df[col] = df[col].astype("float64")
    if "vwap" not in df.columns:
        df["vwap"] = (df["high"] + df["low"] + df["close"]) / 3.0
    else:
        df["vwap"] = df["vwap"].astype("float64")

    df["source"] = df["source"].astype(str) if "source" in df.columns else "databento_glbx"
    df["is_roll_adjusted"] = (
        df["is_roll_adjusted"].astype(bool) if "is_roll_adjusted" in df.columns else False
    )
    # Strict PIT: 1m bar is only knowable at bar close
    df["released_at"] = df["ts"] + timedelta(minutes=bar_minutes)
    df = df.sort_values(["ts", "symbol"], kind="mergesort").reset_index(drop=True)
    return df


def build_continuous_front_month_causal(
    bars_df: pd.DataFrame,
    *,
    root_symbol: str = "ES",
    crossover_sessions: int | None = None,
    method: Literal["panama_additive", "ratio"] = "panama_additive",
    bar_minutes: int = 1,
) -> pd.DataFrame:
    """Construct a strictly causal volume-crossover continuous front-month 1m series.

    Causality invariant:
    - The active front-month contract for session ``d`` is determined exclusively from
      completed sessions ``<= d - 1`` (never peeking at session ``d`` total volume).
    - A roll from ``active_sym`` to ``candidate_sym`` fires only after ``candidate_sym``
      strictly leads session volume for ``crossover_sessions`` consecutive completed
      sessions.
    - Forward-causal Panama additive (or ratio) adjustment shifts post-roll bars using
      the completed prior-session closing spread ``close_old(d-1) - close_new(d-1)`` so
      historical bars prior to the roll are NEVER mutated by future roll events.
    """
    cfg = load_settings().data.tier_b_databento
    req_sessions = (
        crossover_sessions
        if crossover_sessions is not None
        else cfg.roll_volume_crossover_sessions
    )
    if req_sessions < 1:
        raise ValueError("crossover_sessions must be >= 1")

    required = {"symbol", "ts", "open", "high", "low", "close", "volume"}
    missing = required - set(bars_df.columns)
    if missing:
        raise ValueError(f"bars_df missing columns: {sorted(missing)}")
    if bars_df.empty:
        return bars_df.copy()

    work = bars_df.copy()
    work["ts"] = _to_utc_series(work["ts"])
    work["session_date"] = work["ts"].dt.tz_convert(ET).dt.date

    sessions = sorted(work["session_date"].unique())
    # Pre-aggregate per-session volume and last close per contract (used ONLY after session closes)
    sess_vol = work.groupby(["session_date", "symbol"], sort=False)["volume"].sum()
    sess_last_close = (
        work.sort_values("ts", kind="mergesort")
        .groupby(["session_date", "symbol"], sort=False)["close"]
        .last()
    )

    # Initialize active contract on first session using earliest opening bar volume / symbol sort
    first_sess_df = work[work["session_date"] == sessions[0]]
    first_ts = first_sess_df["ts"].min()
    first_bar = first_sess_df[first_sess_df["ts"] == first_ts].sort_values(
        ["volume", "symbol"], ascending=[False, True]
    )
    active_sym: str = str(first_bar.iloc[0]["symbol"])

    candidate_sym: str | None = None
    candidate_streak = 0
    cum_offset = 0.0
    cum_ratio = 1.0

    out_frames: list[pd.DataFrame] = []
    price_cols = ["open", "high", "low", "close"]
    if "vwap" in work.columns:
        price_cols.append("vwap")

    for sdate in sessions:
        day_df = work[work["session_date"] == sdate]
        chosen = day_df[day_df["symbol"] == active_sym].copy()
        if chosen.empty:
            # Fallback if active contract expired before crossover completed
            avail = sorted(day_df["symbol"].unique())
            if not avail:
                continue
            active_sym = str(avail[0])
            chosen = day_df[day_df["symbol"] == active_sym].copy()

        chosen["raw_contract"] = chosen["symbol"]
        chosen["symbol"] = root_symbol
        chosen["roll_offset"] = cum_offset
        chosen["roll_ratio"] = cum_ratio
        for col in price_cols:
            if method == "panama_additive":
                chosen[col] = chosen[col].astype("float64") + cum_offset
            else:
                chosen[col] = chosen[col].astype("float64") * cum_ratio

        chosen["is_roll_adjusted"] = True
        chosen["released_at"] = chosen["ts"] + timedelta(minutes=bar_minutes)
        if "source" not in chosen.columns:
            chosen["source"] = "databento_glbx"
        out_frames.append(chosen)

        # End-of-session causal check: update streak for NEXT session
        vol_today = sess_vol.loc[sdate]
        leader = str(vol_today.idxmax())
        if leader != active_sym:
            if leader == candidate_sym:
                candidate_streak += 1
            else:
                candidate_sym = leader
                candidate_streak = 1

            if candidate_streak >= req_sessions:
                old_close = sess_last_close.get((sdate, active_sym))
                new_close = sess_last_close.get((sdate, leader))
                if old_close is not None and new_close is not None and new_close > 0:
                    if method == "panama_additive":
                        cum_offset += float(old_close - new_close)
                    else:
                        cum_ratio *= float(old_close / new_close)
                active_sym = leader
                candidate_sym = None
                candidate_streak = 0
        else:
            candidate_sym = None
            candidate_streak = 0

    if not out_frames:
        return work.iloc[0:0].drop(columns=["session_date"])

    result = pd.concat(out_frames, ignore_index=True)
    result = result.drop(columns=["session_date"])
    result["ts"] = pd.to_datetime(result["ts"], utc=True)
    result["released_at"] = pd.to_datetime(result["released_at"], utc=True)
    result = result.sort_values("ts", kind="mergesort").reset_index(drop=True)
    return result


def now_utc_iso() -> str:
    """Return current UTC ISO-8601 timestamp string."""
    return pd.Timestamp.now(tz=UTC).isoformat()
