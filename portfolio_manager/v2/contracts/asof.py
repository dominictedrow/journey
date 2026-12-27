"""Strictly causal point-in-time (PIT) as-of joins using DuckDB and pandas.

Every join uses known_time <= run_time (NEVER event_time alone).
"""

from __future__ import annotations

import duckdb
import pandas as pd

from contracts.validators import (
    ContractViolationError,
    _require_utc_series,
    _to_utc_ts,
    validate_articles,
    validate_order_book,
    validate_scores,
    validate_series,
)


def filter_pit(
    df: pd.DataFrame,
    run_time: pd.Timestamp | str,
    *,
    time_col: str = "known_time",
    reject_future: bool = False,
) -> pd.DataFrame:
    """Filter a DataFrame to rows known at or before run_time, strictly rejecting NaT and non-UTC."""
    if time_col not in df.columns:
        raise ContractViolationError(f"Missing PIT timestamp column '{time_col}'.")
    rt = _to_utc_ts(run_time)
    if df.empty:
        return df.copy()
    ts = _require_utc_series(df[time_col], time_col, "filter_pit")
    future_mask = ts > rt
    if reject_future and future_mask.any():
        raise ContractViolationError(
            f"Point-in-time violation: {int(future_mask.sum())} row(s) have {time_col} > run_time ({rt.isoformat()})."
        )
    return df.loc[~future_mask].copy()


def asof_join_series(
    queries: pd.DataFrame,
    series: pd.DataFrame,
    *,
    max_staleness: pd.Timedelta | None = None,
    reject_future_rows: bool = False,
    first_published_only: bool = False,
) -> pd.DataFrame:
    """Point-in-time as-of join from (asset_id, field, run_time) to series on known_time <= run_time.

    - Default (first_published_only=False): selects the latest vintage known at or before run_time,
      deterministic tie-breaking by (known_time DESC, event_time DESC, source ASC, value ASC).
    - Macro first-published mode (first_published_only=True, PLAN.md Rule 3): collapses each
      (asset_id, field, event_time) to its earliest known_time (initial release) before joining so
      later macro revisions are never used.
    """
    required_q = {"asset_id", "field", "run_time"}
    if not required_q.issubset(queries.columns):
        raise ContractViolationError(f"queries must contain columns {sorted(required_q)}")

    if queries.empty:
        return queries.assign(
            event_time=pd.Series(dtype="datetime64[ns, UTC]"),
            known_time=pd.Series(dtype="datetime64[ns, UTC]"),
            value=pd.Series(dtype="float64"),
            source=pd.Series(dtype="object"),
        )

    rt_ser = _require_utc_series(queries["run_time"], "run_time", "queries")
    max_rt = rt_ser.max()
    validate_series(series, run_time=max_rt if reject_future_rows else None)

    work_series = series
    if first_published_only and not series.empty:
        work_series = (
            series.sort_values(["asset_id", "field", "event_time", "known_time", "source", "value"])
            .drop_duplicates(subset=["asset_id", "field", "event_time"], keep="first")
            .reset_index(drop=True)
        )

    keep_cols = [c for c in queries.columns if c not in ("event_time", "known_time", "value", "source")]
    q_df = queries.loc[:, keep_cols].copy().reset_index(drop=True)
    q_df["_qid"] = q_df.index
    q_df["_run_ns"] = q_df["run_time"].dt.tz_convert("UTC").astype("datetime64[ns, UTC]").astype("int64")

    s_df = work_series.copy().reset_index(drop=True)
    s_df["_known_ns"] = s_df["known_time"].dt.tz_convert("UTC").astype("datetime64[ns, UTC]").astype("int64")
    s_df["_event_ns"] = s_df["event_time"].dt.tz_convert("UTC").astype("datetime64[ns, UTC]").astype("int64")

    con = duckdb.connect()
    try:
        con.register("q_tbl", q_df)
        con.register("s_tbl", s_df)
        staleness_clause = ""
        if max_staleness is not None:
            staleness_ns = int(max_staleness.value)
            staleness_clause = f"AND s._known_ns >= q._run_ns - {staleness_ns}"

        sql = f"""
        WITH ranked AS (
            SELECT
                q._qid,
                s._event_ns AS matched_event_ns,
                s._known_ns AS matched_known_ns,
                s.value AS matched_value,
                s.source AS matched_source,
                ROW_NUMBER() OVER (
                    PARTITION BY q._qid
                    ORDER BY s._known_ns DESC, s._event_ns DESC, s.source ASC, s.value ASC
                ) AS rn
            FROM q_tbl q
            LEFT JOIN s_tbl s
                ON s.asset_id = q.asset_id
               AND s.field = q.field
               AND s._known_ns <= q._run_ns
               {staleness_clause}
        )
        SELECT
            q.*,
            r.matched_event_ns,
            r.matched_known_ns,
            r.matched_value AS value,
            r.matched_source AS source
        FROM q_tbl q
        LEFT JOIN ranked r
            ON r._qid = q._qid AND r.rn = 1
        ORDER BY q._qid
        """
        out = con.execute(sql).df()
    finally:
        con.close()

    out["event_time"] = pd.to_datetime(out["matched_event_ns"], unit="ns", utc=True)
    out["known_time"] = pd.to_datetime(out["matched_known_ns"], unit="ns", utc=True)
    out["run_time"] = pd.to_datetime(out["_run_ns"], unit="ns", utc=True)
    out = out.drop(columns=["_qid", "_run_ns", "matched_event_ns", "matched_known_ns"])

    matched = out["known_time"].notna()
    if matched.any() and (out.loc[matched, "known_time"] > out.loc[matched, "run_time"]).any():
        raise ContractViolationError("Internal PIT invariant breach: matched known_time > run_time.")
    return out


def slice_articles_pit(
    articles: pd.DataFrame,
    run_time: pd.Timestamp | str,
    *,
    lookback: pd.Timedelta | None = None,
    reject_future_rows: bool = False,
) -> pd.DataFrame:
    """Return articles strictly known at or before run_time (and within optional lookback)."""
    rt = _to_utc_ts(run_time)
    validate_articles(articles, run_time=rt if reject_future_rows else None)
    out = filter_pit(articles, rt, time_col="known_time", reject_future=reject_future_rows)
    if lookback is not None:
        out = out.loc[out["known_time"] >= rt - lookback].copy()
    return out.sort_values("known_time", ascending=True).reset_index(drop=True)


def slice_order_book_pit(
    order_book: pd.DataFrame,
    run_time: pd.Timestamp | str,
    *,
    asset_id: str | None = None,
    lookback: pd.Timedelta | None = None,
    reject_future_rows: bool = False,
) -> pd.DataFrame:
    """Return order book snapshots strictly at or before run_time."""
    rt = _to_utc_ts(run_time)
    validate_order_book(order_book, run_time=rt if reject_future_rows else None)
    out = filter_pit(order_book, rt, time_col="time", reject_future=reject_future_rows)
    if asset_id is not None:
        out = out.loc[out["asset_id"] == asset_id].copy()
    if lookback is not None:
        out = out.loc[out["time"] >= rt - lookback].copy()
    return out.sort_values(["time", "side", "level"]).reset_index(drop=True)


def asof_join_scores(
    run_times: pd.DataFrame,
    scores: pd.DataFrame,
    *,
    model_ids: list[str] | tuple[str, ...],
    enforce_oof_gap: bool = True,
    allow_live: bool = False,
) -> pd.DataFrame:
    """Per-query PIT join of upstream scores aligned to queried run_times, enforcing OOF purge gap."""
    if not {"run_time"}.issubset(run_times.columns):
        raise ContractViolationError("run_times must contain 'run_time'.")
    if run_times.empty:
        return scores.iloc[0:0].copy()

    q_rt = _require_utc_series(run_times["run_time"], "run_time", "run_times")
    sub = scores.loc[scores["model_id"].isin(model_ids)].copy()
    validate_scores(sub, enforce_oof_gap=enforce_oof_gap, allow_live=allow_live)
    if sub.empty:
        return sub.iloc[0:0].copy()

    # Exact per-query alignment: return only scores matching queried run_times (or latest <= query_rt per key)
    q_df = pd.DataFrame({"query_run_time": q_rt.drop_duplicates().sort_values().reset_index(drop=True)})
    q_df["_q_ns"] = q_df["query_run_time"].dt.tz_convert("UTC").astype("datetime64[ns, UTC]").astype("int64")
    sub = sub.copy().reset_index(drop=True)
    sub["_rt_ns"] = sub["run_time"].dt.tz_convert("UTC").astype("datetime64[ns, UTC]").astype("int64")
    sub["_tt_ns"] = sub["trained_through"].dt.tz_convert("UTC").astype("datetime64[ns, UTC]").astype("int64")

    con = duckdb.connect()
    try:
        con.register("q_rt", q_df)
        con.register("sc", sub)
        sql = """
        WITH ranked AS (
            SELECT
                q._q_ns,
                s.model_id,
                s.output_name,
                s.asset_id,
                s.value,
                s.missing_flag,
                s.fold_id,
                s._tt_ns,
                ROW_NUMBER() OVER (
                    PARTITION BY q._q_ns, s.model_id, s.output_name, s.asset_id
                    ORDER BY s._rt_ns DESC, s._tt_ns DESC
                ) AS rn
            FROM q_rt q
            JOIN sc s
                ON s._rt_ns <= q._q_ns
        )
        SELECT
            _q_ns,
            model_id,
            output_name,
            asset_id,
            value,
            missing_flag,
            fold_id,
            _tt_ns
        FROM ranked
        WHERE rn = 1
        ORDER BY _q_ns, model_id, output_name, asset_id
        """
        out = con.execute(sql).df()
    finally:
        con.close()

    out["run_time"] = pd.to_datetime(out["_q_ns"], unit="ns", utc=True)
    out["trained_through"] = pd.to_datetime(out["_tt_ns"], unit="ns", utc=True)
    return out[["run_time", "model_id", "output_name", "asset_id", "value", "missing_flag", "fold_id", "trained_through"]]
