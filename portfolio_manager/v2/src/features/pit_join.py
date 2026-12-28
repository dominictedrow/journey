"""Unified DuckDB/contracts-backed point-in-time (PIT) feature & label joiner.

Enforces all Wave 0 leak-prevention rules:
1. Every series/macro/earnings/membership row joins strictly on ``known_time <= run_time``.
2. All timestamps are timezone-aware UTC (nanosecond precision).
3. Macro (and optionally earnings) default to ``first_published_only=True``.
4. Optional upstream scores join via ``contracts.asof.asof_join_scores`` enforcing exact XNYS
   out-of-fold purge gaps.
5. Sealed test period guard blocks ``run_time >= sealed_cutoff`` (and forward labels with
   ``label_end_time >= sealed_cutoff``) via ``ExpandingWalkForwardSplitter`` when
   ``allow_sealed=False`` (the default).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from contracts.asof import asof_join_scores
from contracts.folds import ExpandingWalkForwardSplitter, SealedPeriodError
from contracts.schemas import (
    LABELS_COLUMNS,
    SERIES_COLUMNS,
    coerce_utc_timestamps,
    read_parquet,
)
from contracts.validators import _to_utc_ts, validate_labels, validate_series
from src.features.asset_features import (
    _normalize_run_times,
    build_asset_features,
    filter_pit_sp500_members,
)
from src.features.macro_features import build_macro_features
from src.paths import DATA_CLEAN_DIR, DATA_LABELS_DIR

NON_DATA_CALENDAR_FIELDS: tuple[str, ...] = ("xnys_is_open", "xnys_is_early_close")


def _infer_max_dataset_time(
    series_df: pd.DataFrame | None,
    labels_df: pd.DataFrame | None,
    run_times: pd.DatetimeIndex,
) -> pd.Timestamp | None:
    """Infer dataset end timestamp excluding forward public exchange-calendar rows."""
    candidates: list[pd.Timestamp] = []
    if series_df is not None and not series_df.empty and "known_time" in series_df.columns:
        non_cal = series_df.loc[~series_df["field"].isin(NON_DATA_CALENDAR_FIELDS)]
        if not non_cal.empty:
            kt = pd.to_datetime(non_cal["known_time"], utc=True).max()
            if pd.notna(kt):
                candidates.append(pd.Timestamp(kt).tz_convert("UTC"))
    if labels_df is not None and not labels_df.empty and "label_end_time" in labels_df.columns:
        le = pd.to_datetime(labels_df["label_end_time"], utc=True).max()
        if pd.notna(le):
            candidates.append(pd.Timestamp(le).tz_convert("UTC"))
    if not run_times.empty:
        candidates.append(pd.Timestamp(run_times.max()).tz_convert("UTC"))
    return max(candidates) if candidates else None


def check_sealed_guard(
    run_times: pd.Series | pd.DatetimeIndex | Sequence[pd.Timestamp | str],
    *,
    label_end_times: pd.Series | pd.DatetimeIndex | None = None,
    max_dataset_time: pd.Timestamp | str | None = None,
    sealed_start: pd.Timestamp | str | None = None,
    purge_gap_trading_days: int = 10,
    enforce_usable_end: bool = False,
    allow_sealed: bool = False,
) -> pd.Timestamp | None:
    """Enforce the sealed test period holdout using ``ExpandingWalkForwardSplitter``.

    Note on ``contracts-v1`` ``check_sealed_access``: its internal
    ``ref_max = min(ts_max, max_dataset_time)`` unconditionally rejects any non-empty
    series when called on strictly pre-sealed rows. Here we resolve the authoritative
    ``sealed_cutoff`` and ``usable_end`` against ``max_dataset_time`` first, and delegate
    to ``splitter.check_sealed_access(..., allow_sealed=False)`` whenever a timestamp
    reaches ``sealed_cutoff`` (raising ``SealedPeriodError``).
    """
    if allow_sealed:
        return None
    rt_idx = _normalize_run_times(run_times)
    if rt_idx.empty and (label_end_times is None or len(label_end_times) == 0):
        return None

    ref_max = _to_utc_ts(max_dataset_time) if max_dataset_time is not None else None
    if ref_max is None:
        cands: list[pd.Timestamp] = []
        if not rt_idx.empty:
            cands.append(pd.Timestamp(rt_idx.max()).tz_convert("UTC"))
        if label_end_times is not None and len(label_end_times) > 0:
            le_max = pd.to_datetime(label_end_times, utc=True).max()
            if pd.notna(le_max):
                cands.append(pd.Timestamp(le_max).tz_convert("UTC"))
        ref_max = max(cands)

    splitter = ExpandingWalkForwardSplitter(
        purge_gap_trading_days=purge_gap_trading_days,
        sealed_start=sealed_start,
    )
    sealed_cutoff = splitter.resolve_sealed_start(ref_max)
    usable_end = splitter.resolve_usable_end(ref_max)

    if not rt_idx.empty:
        bad_rt = rt_idx[rt_idx >= sealed_cutoff]
        if len(bad_rt) > 0:
            splitter.check_sealed_access(
                bad_rt,
                max_dataset_time=ref_max,
                allow_sealed=False,
            )
            raise SealedPeriodError(
                f"Access to sealed test period (>= {sealed_cutoff.isoformat()}) is blocked until Wave 4."
            )
        if enforce_usable_end and (rt_idx > usable_end).any():
            raise SealedPeriodError(
                f"run_time exceeds purge-safe usable_end ({usable_end.isoformat()}) "
                f"for sealed_cutoff ({sealed_cutoff.isoformat()}) with {purge_gap_trading_days} XNYS purge gap."
            )

    if label_end_times is not None and len(label_end_times) > 0:
        le_idx = _normalize_run_times(label_end_times)
        bad_le = le_idx[le_idx >= sealed_cutoff]
        if len(bad_le) > 0:
            splitter.check_sealed_access(
                bad_le,
                max_dataset_time=ref_max,
                allow_sealed=False,
            )
            raise SealedPeriodError(
                f"Label window touches sealed test period (>= {sealed_cutoff.isoformat()}); blocked until Wave 4."
            )

    return sealed_cutoff


def load_clean_series_tables(
    clean_dir: Path | str | None = None,
    *,
    include_price: bool = True,
    include_macro: bool = True,
    include_earnings: bool = True,
    include_membership: bool = True,
    max_known_time: pd.Timestamp | str | None = None,
) -> pd.DataFrame:
    """Load clean Wave 1 Parquet series via DuckDB with optional PIT ``known_time`` pushdown.

    Pass ``max_known_time`` strictly before ``sealed_start`` to guarantee sealed rows are
    never even read into memory.
    """
    root = Path(clean_dir) if clean_dir is not None else DATA_CLEAN_DIR
    file_groups: list[list[Path]] = []

    if include_price:
        for sub, pat in (
            ("d1_alpaca_bars", "*_1Day.parquet"),
            ("d3_crypto_bars", "*_1d.parquet"),
            ("d5_commodities", "*_1d.parquet"),
        ):
            d = root / sub
            if d.is_dir():
                found = sorted(d.glob(pat))
                if found:
                    file_groups.append(found)
    if include_macro:
        for sub in ("d7_gdelt_fed", "d8_alfred_macro", "d9_foreign_macro", "d10_sentiment_flows"):
            p = root / sub / "series.parquet"
            if p.is_file():
                file_groups.append([p])
    if include_earnings:
        p = root / "d11_earnings" / "series.parquet"
        if p.is_file():
            file_groups.append([p])
    if include_membership:
        p = root / "d12_sp500_membership" / "series.parquet"
        if p.is_file():
            file_groups.append([p])

    if not file_groups:
        empty = pd.DataFrame(columns=list(SERIES_COLUMNS))
        empty["event_time"] = pd.Series(dtype="datetime64[ns, UTC]")
        empty["known_time"] = pd.Series(dtype="datetime64[ns, UTC]")
        empty["value"] = pd.Series(dtype="float64")
        return empty

    cutoff_dt = _to_utc_ts(max_known_time).to_pydatetime() if max_known_time is not None else None
    frames: list[pd.DataFrame] = []
    con = duckdb.connect()
    try:
        for files in file_groups:
            paths_str = [str(f) for f in files]
            if cutoff_dt is not None:
                sql = (
                    "SELECT asset_id, event_time, known_time, field, value, source "
                    "FROM read_parquet(?) "
                    "WHERE known_time <= ?"
                )
                df = con.execute(sql, [paths_str, cutoff_dt]).df()
            else:
                sql = (
                    "SELECT asset_id, event_time, known_time, field, value, source "
                    "FROM read_parquet(?)"
                )
                df = con.execute(sql, [paths_str]).df()
            if not df.empty:
                frames.append(coerce_utc_timestamps(df, ("event_time", "known_time")))
    finally:
        con.close()

    if not frames:
        empty = pd.DataFrame(columns=list(SERIES_COLUMNS))
        empty["event_time"] = pd.Series(dtype="datetime64[ns, UTC]")
        empty["known_time"] = pd.Series(dtype="datetime64[ns, UTC]")
        empty["value"] = pd.Series(dtype="float64")
        return empty

    out = pd.concat(frames, ignore_index=True)
    out = coerce_utc_timestamps(out, ("event_time", "known_time"))
    out["value"] = pd.to_numeric(out["value"], errors="coerce").astype("float64")
    return out


def load_membership_intervals(
    clean_dir: Path | str | None = None,
    *,
    max_known_time: pd.Timestamp | str | None = None,
) -> pd.DataFrame:
    """Load D12 ``membership_intervals.parquet`` with optional ``known_time`` pushdown."""
    root = Path(clean_dir) if clean_dir is not None else DATA_CLEAN_DIR
    p = root / "d12_sp500_membership" / "membership_intervals.parquet"
    if not p.is_file():
        return pd.DataFrame(columns=["symbol", "start_date_utc", "end_date_utc", "sector", "known_time"])
    con = duckdb.connect()
    try:
        if max_known_time is not None:
            cutoff_dt = _to_utc_ts(max_known_time).to_pydatetime()
            df = con.execute("SELECT * FROM read_parquet(?) WHERE known_time <= ?", [str(p), cutoff_dt]).df()
        else:
            df = con.execute("SELECT * FROM read_parquet(?)", [str(p)]).df()
    finally:
        con.close()
    for col in ("start_date_utc", "end_date_utc", "known_time"):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], utc=True)
    return df


def load_labels_table(
    labels_path: Path | str | None = None,
    *,
    label_name: str | None = None,
    max_label_end_time: pd.Timestamp | str | None = None,
    max_run_time: pd.Timestamp | str | None = None,
) -> pd.DataFrame:
    """Load validated labels Parquet via DuckDB with optional pre-sealed pushdown."""
    path = Path(labels_path) if labels_path is not None else (DATA_LABELS_DIR / "labels.parquet")
    if not path.is_file():
        empty = pd.DataFrame(columns=list(LABELS_COLUMNS))
        empty["run_time"] = pd.Series(dtype="datetime64[ns, UTC]")
        empty["label_end_time"] = pd.Series(dtype="datetime64[ns, UTC]")
        empty["value"] = pd.Series(dtype="float64")
        return empty

    clauses: list[str] = []
    params: list[Any] = [str(path)]
    if label_name is not None:
        clauses.append("label_name = ?")
        params.append(str(label_name))
    if max_label_end_time is not None:
        clauses.append("label_end_time < ?")
        params.append(_to_utc_ts(max_label_end_time).to_pydatetime())
    if max_run_time is not None:
        clauses.append("run_time <= ?")
        params.append(_to_utc_ts(max_run_time).to_pydatetime())

    where_sql = f" WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = f"SELECT asset_id, run_time, label_name, value, label_end_time FROM read_parquet(?){where_sql}"

    con = duckdb.connect()
    try:
        df = con.execute(sql, params).df()
    finally:
        con.close()
    if df.empty:
        return read_parquet(path, "labels").iloc[0:0].copy() if not clauses else pd.DataFrame(columns=list(LABELS_COLUMNS))
    out = coerce_utc_timestamps(df, ("run_time", "label_end_time"))
    out["value"] = pd.to_numeric(out["value"], errors="coerce").astype("float64")
    return out


def join_feature_and_label_tables_duckdb(
    features_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    *,
    label_name: str | None = None,
    how: str = "inner",
) -> pd.DataFrame:
    """Join PIT feature table with labels strictly on ``(asset_id, run_time)`` via DuckDB."""
    join_type = how.upper()
    if join_type not in ("INNER", "LEFT"):
        raise ValueError(f"Unsupported join type '{how}'. Use 'inner' or 'left'.")
    if labels_df.empty:
        out = features_df.copy()
        out["label_name"] = pd.Series(dtype="object")
        out["label_value"] = pd.Series(dtype="float64")
        out["label_end_time"] = pd.Series(dtype="datetime64[ns, UTC]")
        return out.iloc[0:0].copy() if join_type == "INNER" else out

    validate_labels(labels_df)
    lbl = labels_df.copy()
    if label_name is not None:
        lbl = lbl.loc[lbl["label_name"] == str(label_name)].copy()
    if lbl.empty:
        out = features_df.copy()
        out["label_name"] = pd.Series(dtype="object")
        out["label_value"] = pd.Series(dtype="float64")
        out["label_end_time"] = pd.Series(dtype="datetime64[ns, UTC]")
        return out.iloc[0:0].copy() if join_type == "INNER" else out

    f_work = features_df.copy().reset_index(drop=True)
    f_work["_rt_ns"] = pd.to_datetime(f_work["run_time"], utc=True).astype("datetime64[ns, UTC]").astype("int64")
    l_work = lbl.loc[:, ["asset_id", "run_time", "label_name", "value", "label_end_time"]].copy().reset_index(drop=True)
    l_work["_rt_ns"] = pd.to_datetime(l_work["run_time"], utc=True).astype("datetime64[ns, UTC]").astype("int64")
    l_work["_end_ns"] = pd.to_datetime(l_work["label_end_time"], utc=True).astype("datetime64[ns, UTC]").astype("int64")

    f_cols = [c for c in f_work.columns if c != "_rt_ns"]
    select_f = ", ".join(f'f."{c}"' for c in f_cols)

    con = duckdb.connect()
    try:
        con.register("f_tbl", f_work)
        con.register("l_tbl", l_work)
        sql = f"""
        SELECT
            {select_f},
            l.label_name,
            l.value AS label_value,
            l._end_ns AS _label_end_ns
        FROM f_tbl f
        {join_type} JOIN l_tbl l
            ON f.asset_id = l.asset_id
           AND f._rt_ns = l._rt_ns
        ORDER BY f._rt_ns, f.asset_id, l.label_name
        """
        out = con.execute(sql).df()
    finally:
        con.close()

    out["run_time"] = pd.to_datetime(out["run_time"], utc=True).astype("datetime64[ns, UTC]")
    out["label_end_time"] = pd.to_datetime(out["_label_end_ns"], unit="ns", utc=True)
    out = out.drop(columns=["_label_end_ns"])
    return out


def _attach_pit_scores(
    features_df: pd.DataFrame,
    scores_df: pd.DataFrame,
    *,
    run_times: pd.DatetimeIndex,
    model_ids: Sequence[str] | None = None,
    enforce_oof_gap: bool = True,
    allow_live: bool = False,
) -> pd.DataFrame:
    """Attach PIT upstream model scores via ``contracts.asof.asof_join_scores``."""
    if features_df.empty or scores_df.empty:
        return features_df
    mids = tuple(str(m) for m in (model_ids if model_ids is not None else sorted(scores_df["model_id"].astype(str).unique())))
    q_rt = pd.DataFrame({"run_time": pd.Series(run_times, dtype="datetime64[ns, UTC]")})
    aligned = asof_join_scores(
        q_rt,
        scores_df,
        model_ids=mids,
        enforce_oof_gap=enforce_oof_gap,
        allow_live=allow_live,
    )
    if aligned.empty:
        return features_df

    # Compute per-(run_time, model_id, output_name) mean value (excluding missing_flag=1) + miss flag
    agg_rows: list[pd.DataFrame] = []
    for (mid, out_name), grp in aligned.groupby(["model_id", "output_name"], sort=True):
        val_col = f"score_{mid}_{out_name}"
        miss_col = f"miss_{mid}_{out_name}"
        g = grp.copy()
        g["_valid_val"] = np.where((g["missing_flag"] == 0) & np.isfinite(g["value"]), g["value"], np.nan)
        summary = g.groupby("run_time", as_index=False).agg(
            _val=("_valid_val", "mean"),
        )
        summary[val_col] = summary["_val"].astype("float64")
        summary[miss_col] = np.where(np.isfinite(summary["_val"]), 0.0, 1.0)
        agg_rows.append(summary[["run_time", val_col, miss_col]])

    out = features_df.copy()
    for part in agg_rows:
        out = out.merge(part, on="run_time", how="left")
        miss_col = [c for c in part.columns if c.startswith("miss_")][0]
        out[miss_col] = out[miss_col].fillna(1.0)
    return out


def build_pit_feature_table(
    series_df: pd.DataFrame,
    *,
    labels_df: pd.DataFrame | None = None,
    run_times: pd.Series | pd.DatetimeIndex | Sequence[pd.Timestamp | str] | None = None,
    assets: Sequence[str] | None = None,
    membership_df: pd.DataFrame | None = None,
    label_name: str | None = None,
    include_macro: bool = True,
    first_published_macro: bool = True,
    first_published_earnings: bool = True,
    filter_sp500_pit: bool = False,
    macro_fields: Sequence[str] | None = None,
    economies: Sequence[str] | None = None,
    include_unrevised_gdp_qoq: bool = False,
    macro_zscore_window: int = 20,
    macro_zscore_min_periods: int = 5,
    include_macro_age_days: bool = False,
    include_scores: pd.DataFrame | None = None,
    score_model_ids: Sequence[str] | None = None,
    enforce_oof_gap: bool = True,
    allow_live_scores: bool = False,
    benchmark: str = "SPY",
    sector_map: Mapping[str, int | float | str] | None = None,
    sealed_start: pd.Timestamp | str | None = None,
    max_dataset_time: pd.Timestamp | str | None = None,
    purge_gap_trading_days: int = 10,
    allow_sealed: bool = False,
    reject_future_rows: bool = False,
    label_join_how: str = "inner",
) -> pd.DataFrame:
    """Build a strictly causal PIT feature matrix optionally joined to labels and OOF scores.

    Enforces ``allow_sealed=False`` by default via ``ExpandingWalkForwardSplitter``.
    """
    if not series_df.empty:
        validate_series(series_df)

    lbl_sub: pd.DataFrame | None = None
    if labels_df is not None and not labels_df.empty:
        validate_labels(labels_df)
        lbl_sub = labels_df.copy()
        if label_name is not None:
            lbl_sub = lbl_sub.loc[lbl_sub["label_name"] == str(label_name)].copy()

    # Determine run_times grid
    if run_times is not None:
        rt_idx = _normalize_run_times(run_times)
    elif lbl_sub is not None and not lbl_sub.empty:
        rt_idx = _normalize_run_times(lbl_sub["run_time"])
    elif not series_df.empty:
        close_rows = series_df.loc[series_df["field"] == "close_1d", "known_time"]
        rt_idx = _normalize_run_times(close_rows) if not close_rows.empty else pd.DatetimeIndex([], tz="UTC")
    else:
        rt_idx = pd.DatetimeIndex([], tz="UTC")

    # Enforce sealed-period guard BEFORE building features or touching label values
    ref_max = (
        _to_utc_ts(max_dataset_time)
        if max_dataset_time is not None
        else _infer_max_dataset_time(series_df, lbl_sub, rt_idx)
    )
    lbl_ends_check: pd.Series | None = None
    if lbl_sub is not None and not lbl_sub.empty and not rt_idx.empty:
        matching_lbl = lbl_sub.loc[lbl_sub["run_time"].isin(rt_idx)]
        if not matching_lbl.empty:
            lbl_ends_check = matching_lbl["label_end_time"]

    check_sealed_guard(
        rt_idx,
        label_end_times=lbl_ends_check,
        max_dataset_time=ref_max,
        sealed_start=sealed_start,
        purge_gap_trading_days=purge_gap_trading_days,
        enforce_usable_end=lbl_sub is not None and not lbl_sub.empty,
        allow_sealed=allow_sealed,
    )

    if rt_idx.empty:
        return pd.DataFrame(columns=["asset_id", "run_time"])

    # Determine asset universe
    if assets is not None:
        asset_list = [str(a) for a in assets]
    elif lbl_sub is not None and not lbl_sub.empty:
        asset_list = sorted(lbl_sub["asset_id"].astype(str).unique().tolist())
    elif not series_df.empty:
        price_assets = series_df.loc[series_df["field"] == "close_1d", "asset_id"].astype(str).unique()
        asset_list = sorted(price_assets.tolist())
    else:
        asset_list = []

    if not asset_list:
        return pd.DataFrame(columns=["asset_id", "run_time"])

    # Build per-asset features strictly on known_time <= run_time
    feats = build_asset_features(
        series_df,
        rt_idx,
        asset_list,
        benchmark=benchmark,
        sector_map=sector_map,
        membership_df=membership_df,
        first_published_earnings=first_published_earnings,
        reject_future_rows=reject_future_rows,
    )

    # Optional PIT S&P 500 membership filter for equities
    if filter_sp500_pit:
        keep_mask = np.ones(len(feats), dtype=bool)
        is_crypto = feats["asset_class"].to_numpy(dtype=np.float64) > 0.5
        eq_candidates = set(feats.loc[~is_crypto, "asset_id"].astype(str).unique().tolist())
        for rt, grp_idx in feats.groupby("run_time", sort=False).groups.items():
            members, _ = filter_pit_sp500_members(
                pd.Timestamp(rt).tz_convert("UTC"),
                membership_df=membership_df,
                series_df=series_df,
                candidate_equities=eq_candidates,
            )
            idx_arr = np.asarray(list(grp_idx), dtype=int)
            aids = feats.loc[idx_arr, "asset_id"].astype(str).to_numpy()
            cr = is_crypto[idx_arr]
            keep_mask[idx_arr] = cr | np.isin(aids, list(members))
        feats = feats.loc[keep_mask].reset_index(drop=True)

    # Optional macro panel (first_published_only=True by default!) joined strictly on run_time
    if include_macro:
        macro_df = build_macro_features(
            series_df,
            rt_idx,
            macro_fields=macro_fields,
            economies=economies,
            include_unrevised_gdp_qoq=include_unrevised_gdp_qoq,
            first_published_only=first_published_macro,
            zscore_window=macro_zscore_window,
            zscore_min_periods=macro_zscore_min_periods,
            include_age_days=include_macro_age_days,
            reject_future_rows=reject_future_rows,
        )
        # DuckDB-exact UTC merge on run_time
        feats["_rt_ns"] = pd.to_datetime(feats["run_time"], utc=True).astype("datetime64[ns, UTC]").astype("int64")
        macro_df = macro_df.copy()
        macro_df["_rt_ns"] = pd.to_datetime(macro_df["run_time"], utc=True).astype("datetime64[ns, UTC]").astype("int64")
        macro_cols = [c for c in macro_df.columns if c not in ("run_time", "_rt_ns")]
        feats = feats.merge(macro_df[["_rt_ns", *macro_cols]], on="_rt_ns", how="left").drop(columns=["_rt_ns"])

    # Optional upstream OOF scores (strictly enforced XNYS purge gap)
    if include_scores is not None and not include_scores.empty:
        feats = _attach_pit_scores(
            feats,
            include_scores,
            run_times=rt_idx,
            model_ids=score_model_ids,
            enforce_oof_gap=enforce_oof_gap,
            allow_live=allow_live_scores,
        )

    # Optional labels joined strictly on (asset_id, run_time) via DuckDB
    if lbl_sub is not None:
        feats = join_feature_and_label_tables_duckdb(
            feats,
            lbl_sub,
            label_name=label_name,
            how=label_join_how,
        )

    sort_cols = ["run_time", "asset_id", "label_name"] if "label_name" in feats.columns else ["run_time", "asset_id"]
    return feats.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)
