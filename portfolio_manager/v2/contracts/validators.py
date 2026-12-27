"""Strict data-contract and point-in-time validators for Portfolio Manager v2."""

from __future__ import annotations

import numpy as np
import pandas as pd

from contracts.calendar import count_xnys_sessions_between
from contracts.schemas import TABLE_COLUMNS, TableName
from contracts.wiring import WIRING_TABLE


class ContractViolationError(ValueError):
    """Raised when a table violates schema, UTC, or point-in-time invariants."""


def _require_columns(df: pd.DataFrame, table_name: TableName) -> None:
    expected = TABLE_COLUMNS[table_name]
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise ContractViolationError(f"[{table_name}] Missing required columns: {missing}")


def _require_utc_series(ser: pd.Series, col: str, table_name: str) -> pd.Series:
    if ser.isna().any():
        raise ContractViolationError(f"[{table_name}] Column '{col}' contains null/NaT timestamps.")
    if not isinstance(ser.dtype, pd.DatetimeTZDtype):
        raise ContractViolationError(
            f"[{table_name}] Column '{col}' must be timezone-aware UTC, got dtype={ser.dtype}."
        )
    tz_str = str(ser.dt.tz)
    if tz_str.upper() not in ("UTC", "ETC/UTC"):
        raise ContractViolationError(
            f"[{table_name}] Column '{col}' must use UTC timezone, got '{tz_str}'."
        )
    return ser


def _to_utc_ts(ts: pd.Timestamp | str) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    if pd.isna(t):
        raise ContractViolationError("Timestamp cannot be NaT.")
    if t.tzinfo is None:
        raise ContractViolationError(f"Timestamp '{ts}' must be timezone-aware UTC.")
    return t.tz_convert("UTC")


def validate_series(
    df: pd.DataFrame,
    *,
    run_time: pd.Timestamp | str | None = None,
    allow_nan_values: bool = True,
) -> None:
    _require_columns(df, "series")
    if df.empty:
        return
    ev = _require_utc_series(df["event_time"], "event_time", "series")
    kn = _require_utc_series(df["known_time"], "known_time", "series")

    if (kn < ev).any():
        bad = df.loc[kn < ev, ["asset_id", "field", "event_time", "known_time"]].head(3)
        raise ContractViolationError(
            f"[series] known_time precedes event_time (impossible causality):\n{bad}"
        )
    if run_time is not None:
        rt = _to_utc_ts(run_time)
        if (kn > rt).any():
            bad = df.loc[kn > rt, ["asset_id", "field", "known_time"]].head(3)
            raise ContractViolationError(
                f"[series] Future known_time > run_time ({rt.isoformat()}) detected:\n{bad}"
            )
    for col in ("asset_id", "field", "source"):
        if df[col].isna().any() or (df[col].astype(str).str.len() == 0).any():
            raise ContractViolationError(f"[series] Empty or null values in '{col}'.")
    vals = pd.to_numeric(df["value"], errors="coerce")
    if np.isinf(vals.dropna()).any():
        raise ContractViolationError("[series] Infinite values found in 'value'.")
    if not allow_nan_values and vals.isna().any():
        raise ContractViolationError("[series] NaN values found in 'value'.")


def validate_articles(
    df: pd.DataFrame,
    *,
    run_time: pd.Timestamp | str | None = None,
) -> None:
    _require_columns(df, "articles")
    if df.empty:
        return
    pub = _require_utc_series(df["published_time"], "published_time", "articles")
    kn = _require_utc_series(df["known_time"], "known_time", "articles")

    if (kn < pub).any():
        bad = df.loc[kn < pub, ["article_id", "published_time", "known_time"]].head(3)
        raise ContractViolationError(f"[articles] known_time precedes published_time:\n{bad}")
    if run_time is not None:
        rt = _to_utc_ts(run_time)
        if (kn > rt).any():
            bad = df.loc[kn > rt, ["article_id", "known_time"]].head(3)
            raise ContractViolationError(
                f"[articles] Future known_time > run_time ({rt.isoformat()}) detected:\n{bad}"
            )
    if df["article_id"].isna().any() or df["article_id"].duplicated().any():
        raise ContractViolationError("[articles] article_id must be non-null and unique.")
    if df["headline"].isna().any():
        raise ContractViolationError("[articles] headline cannot be null.")


def validate_order_book(
    df: pd.DataFrame,
    *,
    run_time: pd.Timestamp | str | None = None,
) -> None:
    _require_columns(df, "order_book")
    if df.empty:
        return
    ts = _require_utc_series(df["time"], "time", "order_book")
    if run_time is not None:
        rt = _to_utc_ts(run_time)
        if (ts > rt).any():
            bad = df.loc[ts > rt, ["asset_id", "time"]].head(3)
            raise ContractViolationError(
                f"[order_book] Future order_book time > run_time ({rt.isoformat()}):\n{bad}"
            )
    valid_sides = {"bid", "ask"}
    bad_sides = set(df["side"].astype(str).str.lower().unique()) - valid_sides
    if bad_sides:
        raise ContractViolationError(f"[order_book] Invalid side values: {sorted(bad_sides)}")
    if df["level"].isna().any() or (df["level"] < 0).any():
        raise ContractViolationError("[order_book] level must be non-null and >= 0.")
    if df["price"].isna().any() or (df["price"] <= 0).any() or np.isinf(df["price"]).any():
        raise ContractViolationError("[order_book] price must be finite, non-null, and > 0.")
    if df["size"].isna().any() or (df["size"] < 0).any() or np.isinf(df["size"]).any():
        raise ContractViolationError("[order_book] size must be finite, non-null, and >= 0.")


def validate_labels(df: pd.DataFrame) -> None:
    _require_columns(df, "labels")
    if df.empty:
        return
    rt = _require_utc_series(df["run_time"], "run_time", "labels")
    end = _require_utc_series(df["label_end_time"], "label_end_time", "labels")
    if (end <= rt).any():
        bad = df.loc[end <= rt, ["asset_id", "label_name", "run_time", "label_end_time"]].head(3)
        raise ContractViolationError(
            f"[labels] label_end_time must be strictly AFTER run_time (future move only):\n{bad}"
        )
    if np.isinf(pd.to_numeric(df["value"], errors="coerce").dropna()).any():
        raise ContractViolationError("[labels] Infinite values in 'value'.")


def validate_scores(
    df: pd.DataFrame,
    *,
    enforce_oof_gap: bool = True,
    allow_live: bool = False,
) -> None:
    """Validate score schema, output_name membership, and exact XNYS trading-day OOF purge gap.

    By default ``allow_live=False`` rejects ``fold_id="live"`` when ``enforce_oof_gap=True`` so
    training pipelines can never accidentally bypass the OOF purge gap by tagging rows ``live``.
    """
    _require_columns(df, "scores")
    if df.empty:
        return
    rt = _require_utc_series(df["run_time"], "run_time", "scores")
    tt = _require_utc_series(df["trained_through"], "trained_through", "scores")

    unknown_models = set(df["model_id"].astype(str).unique()) - set(WIRING_TABLE)
    if unknown_models:
        raise ContractViolationError(f"[scores] Unknown model_id(s): {sorted(unknown_models)}")
    bad_flags = set(df["missing_flag"].dropna().unique()) - {0, 1}
    if bad_flags or df["missing_flag"].isna().any():
        raise ContractViolationError(f"[scores] missing_flag must be 0 or 1, got {bad_flags}")
    if not np.isfinite(df["value"].to_numpy(dtype=float)).all():
        raise ContractViolationError("[scores] All score values must be finite (use missing_flag=1 for skipped).")

    for mid, grp in df.groupby("model_id"):
        spec = WIRING_TABLE[str(mid)]
        bad_outputs = set(grp["output_name"].astype(str).unique()) - set(spec.output_names)
        if bad_outputs:
            raise ContractViolationError(
                f"[scores] Unknown output_name(s) for {mid}: {sorted(bad_outputs)}. "
                f"Expected subset of {list(spec.output_names)}."
            )

        is_live = grp["fold_id"].astype(str).str.lower() == "live"
        if is_live.any():
            if enforce_oof_gap and not allow_live:
                raise ContractViolationError(
                    f"[scores] fold_id='live' is forbidden when enforce_oof_gap=True (allow_live=False) for {mid}."
                )
            viol_live = tt.loc[grp.index[is_live]] > rt.loc[grp.index[is_live]]
            if viol_live.any():
                raise ContractViolationError(f"[scores] Live score trained_through > run_time for {mid}.")

        if enforce_oof_gap and (~is_live).any():
            oof_idx = grp.index[~is_live]
            req_sessions = spec.purge_gap_trading_days
            # Check unique (trained_through, run_time) pairs against exact XNYS calendar
            pairs = pd.DataFrame({"tt": tt.loc[oof_idx], "rt": rt.loc[oof_idx]}).drop_duplicates()
            for row in pairs.itertuples(index=False):
                n_sess = count_xnys_sessions_between(row.tt, row.rt)
                if n_sess < req_sessions:
                    raise ContractViolationError(
                        f"[scores] OOF XNYS purge gap violation for {mid}: trained_through={row.tt.isoformat()}, "
                        f"run_time={row.rt.isoformat()} has only {n_sess} strict XNYS sessions (need >= {req_sessions})."
                    )


def validate_table(table_name: TableName, df: pd.DataFrame, **kwargs) -> None:
    dispatch = {
        "series": validate_series,
        "articles": validate_articles,
        "order_book": validate_order_book,
        "labels": validate_labels,
        "scores": validate_scores,
    }
    if table_name not in dispatch:
        raise ContractViolationError(f"Unknown table_name '{table_name}'.")
    dispatch[table_name](df, **kwargs)
