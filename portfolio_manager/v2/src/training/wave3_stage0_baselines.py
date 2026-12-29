"""Wave 3 Stage 0 CPU-Only CatBoost Tracker Baselines & Deterministic Benchmark Comparators.

Executes Stage 0 of ``docs/PLAN.md`` "Training order" strictly on CPU behind the signed data gate
and strict sealed-period lock (``SEALED_START = 2026-06-28T00:00:00Z``):
  1. Expanding walk-forward CatBoost tracker baselines sequentially ``P1 -> P2 -> P3 -> P4 -> P5``
     respecting ``WIRING_TABLE`` upstream OOF score dependencies and 10-session XNYS purge gaps.
  2. Tabular CatBoost baseline for ``X1`` (``BTC/USD`` ``scaled_20d_return``, 20-session XNYS gap)
     and Ridge/AR-Mean panel baseline for ``X4`` (``gdp_first_pub``, 10-session XNYS gap).
  3. Deterministic rule-based benchmark comparators across pre-sealed validation years
     (``2019 .. 2026-06``): ``N1`` keyword filter, ``N2`` always-both, ``N3..N6`` lexicon
     sentiment, and ``F1`` 20-day PIT S&P 500 + core crypto momentum ranker.
  4. Saves validated OOF Parquet tables to ``data/scores/baselines/<MODEL_ID>_baseline_oof.parquet``,
     fitted pre-sealed checkpoints to ``models/wave3_baselines/<MODEL_ID>/``, and comprehensive
     yearly + overall scorecards to ``reports/W3_stage0_baselines.{json,md}``.
"""

from __future__ import annotations

import os

# HARD RULE: Strictly CPU-only before importing any numeric/ML library so GPUs are NEVER touched.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import gc
import json
import math
import re
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import catboost
import duckdb
import numpy as np
import pandas as pd
import yaml
from catboost import CatBoostRegressor

from contracts.calendar import count_xnys_sessions_between
from contracts.folds import ExpandingWalkForwardSplitter, SealedPeriodError, WalkForwardFold
from contracts.schemas import SCORES_COLUMNS, coerce_utc_timestamps, read_parquet
from contracts.wiring import WIRING_TABLE
from src.baselines.benchmarks import (
    AlwaysBothDeciderBaseline,
    KeywordFilterBaseline,
    LexiconSentimentBaseline,
    MomentumRankerBaseline,
    load_baselines_config,
)
from src.baselines.catboost_trackers import (
    ALL_CANDLE_FIELDS,
    TRACKER_IDS,
    CatBoostTrackerBaseline,
    _dedupe_first_published,
    _safe_key,
    _safe_log_ret,
    build_tracker_baseline,
    extract_tracker_raw_inputs_from_series,
    featurize_tracker_inputs,
    load_tracker_baseline_config,
)
from src.baselines.scoring import (
    SCORE_KEY_COLUMNS,
    compute_metrics_bundle,
    compute_yearly_metrics,
    save_scores,
    score_tracker_predictions,
    validate_oof_scores,
)
from src.features.asset_features import filter_pit_sp500_members
from src.lock import enforce_cpu_when_locked, require_data_gate
from src.models.f1.dataset import compute_ranking_metrics, returns_to_relevance_grades
from src.models.n3_n6.dataset import load_assets_universe, resolve_model_assets
from src.models.x1 import dataset as x1_ds
from src.models.x4.dataset import (
    X4_DAILY_SERIES,
    X4_ECONOMIES,
    X4_MONTHLY_SERIES,
    X4_QUARTERLY_SERIES,
    build_gdp_target_labels,
)
from src.paths import CONFIGS_DIR, DATA_CLEAN_DIR, DATA_DIR, DATA_LABELS_DIR, MODELS_DIR, REPORTS_DIR

SEALED_START_STR = "2026-06-28T00:00:00Z"
SEALED_START = pd.Timestamp(SEALED_START_STR)
# Scalar calendar bound so ExpandingWalkForwardSplitter resolves sealed_start == 2026-06-28T00:00:00Z
# without ever reading a single sealed row from disk.
DATASET_UPPER_BOUND = pd.Timestamp("2026-12-28T00:00:00Z")

BASELINES_SCORES_DIR = DATA_DIR / "scores" / "baselines"
WAVE3_BASELINES_MODELS_DIR = MODELS_DIR / "wave3_baselines"
REPORT_JSON_PATH = REPORTS_DIR / "W3_stage0_baselines.json"
REPORT_MD_PATH = REPORTS_DIR / "W3_stage0_baselines.md"


def _json_safe(obj: Any) -> Any:
    """Recursively sanitize NaN/Inf/numpy scalars/Timestamps for strict JSON serialization."""
    if isinstance(obj, Mapping):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        return fv if math.isfinite(fv) else None
    return obj


def _ts_to_ns(ser_or_idx: pd.Series | pd.DatetimeIndex) -> np.ndarray:
    idx = pd.to_datetime(ser_or_idx, utc=True)
    if isinstance(idx, pd.Series):
        return idx.astype("datetime64[ns, UTC]").astype("int64").to_numpy()
    return idx.astype("datetime64[ns, UTC]").asi8.copy()


def _assert_strictly_pre_sealed(df: pd.DataFrame, cols: Sequence[str], table_label: str) -> None:
    """Verify zero rows in ``df`` touch or cross ``SEALED_START``."""
    if df.empty:
        return
    for col in cols:
        if col not in df.columns:
            continue
        ts = pd.to_datetime(df[col], utc=True)
        if (ts >= SEALED_START).any():
            bad_max = ts.max()
            raise SealedPeriodError(
                f"[{table_label}] Sealed period violation in '{col}': max={bad_max.isoformat()} "
                f">= {SEALED_START.isoformat()}"
            )


def _build_yearly_folds(
    run_times: pd.Series | pd.DatetimeIndex,
    *,
    model_id: str,
    purge_gap_trading_days: int,
    min_train_years: int = 3,
) -> tuple[list[WalkForwardFold], pd.Timestamp]:
    """Build expanding yearly walk-forward folds strictly pre-sealed with exact XNYS purge gaps."""
    ser = pd.Series(pd.to_datetime(run_times, utc=True)).drop_duplicates().sort_values().reset_index(drop=True)
    if (ser >= SEALED_START).any():
        raise SealedPeriodError(f"[{model_id}] run_times contain timestamps >= {SEALED_START.isoformat()}.")
    splitter = ExpandingWalkForwardSplitter(
        purge_gap_trading_days=purge_gap_trading_days,
        model_id=model_id,
        sealed_start=SEALED_START,
    )
    resolved_sealed = splitter.resolve_sealed_start(DATASET_UPPER_BOUND)
    if resolved_sealed != SEALED_START:
        raise SealedPeriodError(
            f"[{model_id}] Expected resolved sealed_start={SEALED_START.isoformat()}, "
            f"got {resolved_sealed.isoformat()}."
        )
    usable_end = splitter.resolve_usable_end(DATASET_UPPER_BOUND)
    with_bound = pd.concat([ser, pd.Series([DATASET_UPPER_BOUND])], ignore_index=True)
    folds = splitter.split_yearly(with_bound, min_train_years=min_train_years, allow_sealed=False)
    if not folds:
        raise ValueError(f"[{model_id}] Zero walk-forward folds constructed.")
    for fold in folds:
        if fold.val_end > usable_end or fold.val_end >= SEALED_START or fold.train_end >= SEALED_START:
            raise SealedPeriodError(
                f"[{model_id}] Fold {fold.fold_id} leaked past usable_end ({usable_end.isoformat()})."
            )
        n_sess = count_xnys_sessions_between(fold.train_end, fold.val_start)
        if n_sess < purge_gap_trading_days:
            raise ValueError(
                f"[{model_id}] Fold {fold.fold_id} purge gap violation: {n_sess} < {purge_gap_trading_days}."
            )
    return folds, usable_end


def _validate_and_persist_baseline_oof(
    df: pd.DataFrame,
    *,
    model_id: str,
    usable_end: pd.Timestamp,
    out_path: Path,
) -> Path:
    """Validate SCORES_SCHEMA, XNYS OOF purge gaps, unique keys, and strict sealed period lock."""
    if df.empty:
        raise ValueError(f"[{model_id}] Refusing to save empty baseline OOF score table.")
    ordered = coerce_utc_timestamps(df.loc[:, list(SCORES_COLUMNS)], ("run_time", "trained_through"))
    ordered["value"] = ordered["value"].astype("float64")
    ordered["missing_flag"] = ordered["missing_flag"].astype("int8")
    ordered = ordered.sort_values(list(SCORE_KEY_COLUMNS), kind="mergesort").reset_index(drop=True)

    _assert_strictly_pre_sealed(ordered, ("run_time", "trained_through"), f"scores:{model_id}")
    if (ordered["run_time"] > usable_end).any():
        bad = ordered["run_time"].max()
        raise SealedPeriodError(
            f"[scores:{model_id}] Validation run_time {bad.isoformat()} exceeds usable_end "
            f"{usable_end.isoformat()} (within purge gap of sealed_start)."
        )

    validate_oof_scores(
        ordered,
        enforce_oof_gap=True,
        allow_live=False,
        require_unique_keys=True,
    )
    return save_scores(
        ordered,
        out_path,
        enforce_oof_gap=True,
        allow_live=False,
        require_unique_keys=True,
    )


def _load_presealed_tracker_and_macro_series(needed_fields: Sequence[str]) -> tuple[pd.DataFrame, int]:
    """Load strictly pre-sealed series_core filtered to needed fields via DuckDB pushdown."""
    con = duckdb.connect()
    try:
        con.execute("SET threads TO 2")
        total_presealed = int(
            con.execute(
                """
                SELECT count(*)
                FROM read_parquet(?)
                WHERE known_time < CAST(? AS TIMESTAMPTZ)
                  AND event_time < CAST(? AS TIMESTAMPTZ)
                """,
                [str(DATA_CLEAN_DIR / "series_core.parquet"), SEALED_START_STR, SEALED_START_STR],
            ).fetchone()[0]
        )
        df = con.execute(
            """
            SELECT asset_id, event_time, known_time, field, value, source
            FROM read_parquet(?)
            WHERE list_contains(?, field)
              AND known_time < CAST(? AS TIMESTAMPTZ)
              AND event_time < CAST(? AS TIMESTAMPTZ)
            """,
            [
                str(DATA_CLEAN_DIR / "series_core.parquet"),
                list(needed_fields),
                SEALED_START_STR,
                SEALED_START_STR,
            ],
        ).df()
    finally:
        con.close()
    df = coerce_utc_timestamps(df, ("event_time", "known_time"))
    _assert_strictly_pre_sealed(df, ("event_time", "known_time"), "series_core")
    return df, total_presealed


def _load_presealed_labels_subset(
    *,
    label_names: Sequence[str],
    asset_ids: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Load strictly pre-sealed labels filtered by label_name (and optional asset_ids)."""
    con = duckdb.connect()
    try:
        con.execute("SET threads TO 2")
        if asset_ids is not None:
            df = con.execute(
                """
                SELECT asset_id, run_time, label_name, value, label_end_time
                FROM read_parquet(?)
                WHERE list_contains(?, label_name)
                  AND list_contains(?, asset_id)
                  AND label_end_time < CAST(? AS TIMESTAMPTZ)
                  AND run_time < CAST(? AS TIMESTAMPTZ)
                """,
                [
                    str(DATA_LABELS_DIR / "labels.parquet"),
                    list(label_names),
                    list(asset_ids),
                    SEALED_START_STR,
                    SEALED_START_STR,
                ],
            ).df()
        else:
            df = con.execute(
                """
                SELECT asset_id, run_time, label_name, value, label_end_time
                FROM read_parquet(?)
                WHERE list_contains(?, label_name)
                  AND label_end_time < CAST(? AS TIMESTAMPTZ)
                  AND run_time < CAST(? AS TIMESTAMPTZ)
                """,
                [
                    str(DATA_LABELS_DIR / "labels.parquet"),
                    list(label_names),
                    SEALED_START_STR,
                    SEALED_START_STR,
                ],
            ).df()
    finally:
        con.close()
    df = coerce_utc_timestamps(df, ("run_time", "label_end_time"))
    _assert_strictly_pre_sealed(df, ("run_time", "label_end_time"), "labels")
    return df


def _count_presealed_labels_total() -> int:
    con = duckdb.connect()
    try:
        return int(
            con.execute(
                """
                SELECT count(*)
                FROM read_parquet(?)
                WHERE label_end_time < CAST(? AS TIMESTAMPTZ)
                  AND run_time < CAST(? AS TIMESTAMPTZ)
                """,
                [str(DATA_LABELS_DIR / "labels.parquet"), SEALED_START_STR, SEALED_START_STR],
            ).fetchone()[0]
        )
    finally:
        con.close()


def _load_presealed_articles() -> pd.DataFrame:
    con = duckdb.connect()
    try:
        con.execute("SET threads TO 2")
        df = con.execute(
            """
            SELECT article_id, published_time, known_time, symbols, headline, body, source
            FROM read_parquet(?)
            WHERE known_time < CAST(? AS TIMESTAMPTZ)
              AND published_time < CAST(? AS TIMESTAMPTZ)
            """,
            [str(DATA_CLEAN_DIR / "articles.parquet"), SEALED_START_STR, SEALED_START_STR],
        ).df()
    finally:
        con.close()
    df = coerce_utc_timestamps(df, ("published_time", "known_time"))
    _assert_strictly_pre_sealed(df, ("published_time", "known_time"), "articles")
    return df


def _load_presealed_daily_close_and_membership() -> tuple[pd.DataFrame, pd.DataFrame]:
    con = duckdb.connect()
    try:
        con.execute("SET threads TO 2")
        series_daily_close = con.execute(
            """
            SELECT asset_id, event_time, known_time, field, value, source
            FROM read_parquet(?)
            WHERE field = 'close_1d'
              AND known_time < CAST(? AS TIMESTAMPTZ)
              AND event_time < CAST(? AS TIMESTAMPTZ)
            """,
            [str(DATA_CLEAN_DIR / "series_daily.parquet"), SEALED_START_STR, SEALED_START_STR],
        ).df()
        membership = con.execute(
            """
            SELECT *
            FROM read_parquet(?)
            WHERE known_time < CAST(? AS TIMESTAMPTZ)
            """,
            [
                str(DATA_CLEAN_DIR / "d12_sp500_membership" / "membership_intervals.parquet"),
                SEALED_START_STR,
            ],
        ).df()
    finally:
        con.close()
    series_daily_close = coerce_utc_timestamps(series_daily_close, ("event_time", "known_time"))
    membership = coerce_utc_timestamps(membership, ("start_date_utc", "end_date_utc", "known_time"))
    _assert_strictly_pre_sealed(series_daily_close, ("event_time", "known_time"), "series_daily")
    _assert_strictly_pre_sealed(membership, ("known_time",), "membership_intervals")
    return series_daily_close, membership


# ---------------------------------------------------------------------------
# Fast Pre-Indexed PIT Series Store (exact match to catboost_trackers.py & X1)
# ---------------------------------------------------------------------------


class FastPITSeriesStore:
    """Pre-indexed point-in-time series store supporting first-published and latest-known queries."""

    def __init__(self, series_df: pd.DataFrame, *, fields: set[str] | None = None) -> None:
        work = series_df if fields is None else series_df.loc[series_df["field"].isin(fields)].copy()
        self._first_pub: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, bool]] = {}
        self._latest_known: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray, bool]] = {}

        if work.empty:
            return

        # 1. First-published store: earliest known_time per (asset_id, field, event_time), ordered by event_time.
        # Because min(known_time) <= any revision's known_time, filtering known_time <= rt on first-published
        # rows is mathematically identical to filtering known_time <= rt before deduplicating.
        fp_df = _dedupe_first_published(work)
        for (aid, fld), grp in fp_df.groupby(["asset_id", "field"], sort=False):
            ordered = grp.sort_values("event_time", kind="mergesort")
            kn_ns = _ts_to_ns(ordered["known_time"])
            vals = pd.to_numeric(ordered["value"], errors="coerce").to_numpy(dtype=np.float64)
            monotone = bool(kn_ns.size <= 1 or np.all(kn_ns[1:] >= kn_ns[:-1]))
            self._first_pub[(str(aid), str(fld))] = (kn_ns, vals, monotone)

        # 2. Latest-known store for price bars (used by X1 latest-known PIT helper).
        for (aid, fld), grp in work.groupby(["asset_id", "field"], sort=False):
            ordered = grp.sort_values(
                ["event_time", "known_time", "source", "value"], kind="mergesort"
            )
            ev_ns = _ts_to_ns(ordered["event_time"])
            kn_ns = _ts_to_ns(ordered["known_time"])
            vals = pd.to_numeric(ordered["value"], errors="coerce").to_numpy(dtype=np.float64)
            unique_ev = bool(ev_ns.size <= 1 or np.all(ev_ns[1:] > ev_ns[:-1]))
            monotone = unique_ev and bool(kn_ns.size <= 1 or np.all(kn_ns[1:] >= kn_ns[:-1]))
            self._latest_known[(str(aid), str(fld))] = (ev_ns, kn_ns, vals, monotone)

    def trailing_first_pub(
        self,
        asset_id: str,
        field: str,
        rt_ns: int,
        max_len: int = 0,
        *,
        drop_nan: bool = False,
    ) -> np.ndarray:
        entry = self._first_pub.get((asset_id, field))
        if entry is None:
            return np.empty(0, dtype=np.float64)
        kn_ns, vals, monotone = entry
        if monotone:
            end = int(np.searchsorted(kn_ns, rt_ns, side="right"))
            if end <= 0:
                return np.empty(0, dtype=np.float64)
            if not drop_nan:
                start = max(0, end - max_len) if max_len > 0 else 0
                return vals[start:end]
            sub = vals[:end]
        else:
            sub = vals[kn_ns <= rt_ns]
            if sub.size == 0:
                return np.empty(0, dtype=np.float64)
        if drop_nan:
            sub = sub[np.isfinite(sub)]
        if max_len > 0 and sub.size > max_len:
            sub = sub[-max_len:]
        return sub

    def trailing_latest_known_finite(
        self,
        asset_id: str,
        field: str,
        rt_ns: int,
    ) -> np.ndarray:
        entry = self._latest_known.get((asset_id, field))
        if entry is None:
            return np.empty(0, dtype=np.float64)
        ev_ns, kn_ns, vals, monotone = entry
        if monotone:
            end = int(np.searchsorted(kn_ns, rt_ns, side="right"))
            if end <= 0:
                return np.empty(0, dtype=np.float64)
            sub = vals[:end]
            return sub[np.isfinite(sub)]
        mask = kn_ns <= rt_ns
        if not np.any(mask):
            return np.empty(0, dtype=np.float64)
        ev_m = ev_ns[mask]
        val_m = vals[mask]
        # Keep last occurrence of each event_time (already sorted by event_time, known_time, source, value)
        keep_last = np.ones(ev_m.size, dtype=bool)
        if ev_m.size > 1:
            keep_last[:-1] = ev_m[:-1] != ev_m[1:]
        dedup = val_m[keep_last]
        return dedup[np.isfinite(dedup)]


def _fast_candle_features(
    store: FastPITSeriesStore,
    rt_ns: int,
    asset_id: str,
    prefix: str,
    windows: Mapping[str, Any],
    *,
    is_crypto: bool,
) -> dict[str, float]:
    """Bit-identical fast version of ``catboost_trackers._extract_candle_features``."""
    feats: dict[str, float] = {}
    max_1d = int(windows.get("max_lookback_daily", 60))
    max_30m = int(
        windows.get("max_lookback_30m_crypto", 96)
        if is_crypto
        else windows.get("max_lookback_30m_equity", 26)
    )
    ret_h = [int(h) for h in windows.get("daily_ret_horizons", [1, 2, 5, 10, 20, 60])]
    vol_w = [int(w) for w in windows.get("vol_windows", [5, 20, 60])]
    intra_h = [
        int(h)
        for h in windows.get(
            "intraday_ret_horizons_crypto" if is_crypto else "intraday_ret_horizons_equity",
            [1, 4, 16, 48, 96] if is_crypto else [1, 4, 13, 26],
        )
    ]

    close_1d = store.trailing_first_pub(asset_id, "close_1d", rt_ns, max_1d + 1)
    open_1d = store.trailing_first_pub(asset_id, "open_1d", rt_ns, max_1d + 1)
    high_1d = store.trailing_first_pub(asset_id, "high_1d", rt_ns, max_1d + 1)
    low_1d = store.trailing_first_pub(asset_id, "low_1d", rt_ns, max_1d + 1)
    vol_1d = store.trailing_first_pub(asset_id, "volume_1d", rt_ns, max_1d + 1)
    close_30m = store.trailing_first_pub(asset_id, "close_30m", rt_ns, max_30m + 1)
    vol_30m = store.trailing_first_pub(asset_id, "volume_30m", rt_ns, max_30m + 1)

    has_1d = close_1d.size >= 2 and np.isfinite(close_1d[-1])
    has_30m = close_30m.size >= 2 and np.isfinite(close_30m[-1])
    feats[f"{prefix}_all_missing"] = 0.0 if (has_1d or has_30m) else 1.0
    feats[f"{prefix}_d_missing"] = 0.0 if has_1d else 1.0
    feats[f"{prefix}_30m_missing"] = 0.0 if has_30m else 1.0

    for h in ret_h:
        feats[f"{prefix}_d_ret_{h}"] = (
            _safe_log_ret(close_1d[-1], close_1d[-1 - h]) if close_1d.size > h else float("nan")
        )

    if close_1d.size >= 2:
        valid_pos = (
            (close_1d[1:] > 0.0)
            & (close_1d[:-1] > 0.0)
            & np.isfinite(close_1d[1:])
            & np.isfinite(close_1d[:-1])
        )
        d_rets = np.full(close_1d.size - 1, np.nan, dtype=np.float64)
        d_rets[valid_pos] = np.log(close_1d[1:][valid_pos] / close_1d[:-1][valid_pos])
    else:
        d_rets = np.empty(0, dtype=np.float64)

    for w in vol_w:
        tail = d_rets[-w:] if d_rets.size >= 2 else np.empty(0, dtype=np.float64)
        fin = tail[np.isfinite(tail)]
        if fin.size >= 2:
            feats[f"{prefix}_d_vol_{w}"] = float(np.std(fin, ddof=1))
            feats[f"{prefix}_d_mean_{w}"] = float(np.mean(fin))
        else:
            feats[f"{prefix}_d_vol_{w}"] = float("nan")
            feats[f"{prefix}_d_mean_{w}"] = float("nan")

    feats[f"{prefix}_d_hl_range"] = (
        _safe_log_ret(high_1d[-1], low_1d[-1])
        if (high_1d.size >= 1 and low_1d.size >= 1 and close_1d.size >= 1)
        else float("nan")
    )
    feats[f"{prefix}_d_co_body"] = (
        _safe_log_ret(close_1d[-1], open_1d[-1])
        if (open_1d.size >= 1 and close_1d.size >= 1)
        else float("nan")
    )
    feats[f"{prefix}_d_gap_open"] = (
        _safe_log_ret(open_1d[-1], close_1d[-2])
        if (open_1d.size >= 1 and close_1d.size >= 2)
        else float("nan")
    )

    fin_c = close_1d[np.isfinite(close_1d)]
    if fin_c.size >= 5:
        c_min = float(np.min(fin_c))
        c_max = float(np.max(fin_c))
        feats[f"{prefix}_d_range_pos"] = float((fin_c[-1] - c_min) / (c_max - c_min)) if c_max > c_min else 0.5
        feats[f"{prefix}_d_dist_high"] = _safe_log_ret(fin_c[-1], c_max)
    else:
        feats[f"{prefix}_d_range_pos"] = float("nan")
        feats[f"{prefix}_d_dist_high"] = float("nan")

    fin_v = vol_1d[np.isfinite(vol_1d) & (vol_1d >= 0.0)]
    if fin_v.size >= 2:
        v_ma = float(np.mean(fin_v[-20:]))
        feats[f"{prefix}_d_vol_ratio"] = float(fin_v[-1] / v_ma) if v_ma > 0.0 else float("nan")
        feats[f"{prefix}_d_vol_chg1"] = float(np.log((fin_v[-1] + 1.0) / (fin_v[-2] + 1.0)))
    else:
        feats[f"{prefix}_d_vol_ratio"] = float("nan")
        feats[f"{prefix}_d_vol_chg1"] = float("nan")

    for h in intra_h:
        feats[f"{prefix}_30m_ret_{h}"] = (
            _safe_log_ret(close_30m[-1], close_30m[-1 - h]) if close_30m.size > h else float("nan")
        )

    if close_30m.size >= 3:
        vp = (
            (close_30m[1:] > 0.0)
            & (close_30m[:-1] > 0.0)
            & np.isfinite(close_30m[1:])
            & np.isfinite(close_30m[:-1])
        )
        i_rets = np.log(close_30m[1:][vp] / close_30m[:-1][vp]) if vp.any() else np.empty(0, dtype=np.float64)
        feats[f"{prefix}_30m_vol"] = float(np.std(i_rets, ddof=1)) if i_rets.size >= 2 else float("nan")
    else:
        feats[f"{prefix}_30m_vol"] = float("nan")

    fin_iv = vol_30m[np.isfinite(vol_30m) & (vol_30m >= 0.0)]
    if fin_iv.size >= 2:
        iv_ma = float(np.mean(fin_iv))
        feats[f"{prefix}_30m_vol_ratio"] = float(fin_iv[-1] / iv_ma) if iv_ma > 0.0 else float("nan")
    else:
        feats[f"{prefix}_30m_vol_ratio"] = float("nan")
    return feats


def _fast_tracker_raw_features_at_time(
    model_id: str,
    store: FastPITSeriesStore,
    rt: pd.Timestamp,
    cfg: Mapping[str, Any],
) -> tuple[list[dict[str, float]], list[str], dict[str, int]]:
    """Extract raw (non-upstream-score) feature dicts, row_assets, and missing_flags at ``rt``."""
    rt_ns = int(rt.value)
    t_cfg = cfg["tracker"]
    ref = cfg["reference_assets"]
    win = cfg["feature_windows"]

    sp500 = str(ref["sp500"])
    intl = list(ref["intl_etfs"])
    crypto = list(ref["crypto_core"])
    comms = list(ref["commodities"])
    fat_caps = list(ref["fat_caps"])
    rate_fields = list(ref["rate_fields"])
    frate_field = str(ref["foreign_rate_field"])
    econs = list(ref["gdp_economies_intl"])
    vol_field = str(ref["volume_field"])
    earn_field = str(ref["earnings_field"])
    liq_field = str(ref["global_liquidity_field"])
    rate_h = [int(h) for h in win.get("rate_horizons", [1, 5, 20])]
    liq_h = [int(h) for h in win.get("liquidity_horizons", [5, 20])]
    vol_ws = [int(w) for w in win.get("volume_windows", [5, 20])]

    raw_keys = WIRING_TABLE[model_id].raw_inputs
    shared: dict[str, float] = {}

    def _xm(assets: Sequence[str], prefix: str, horizons: Sequence[int]) -> None:
        max_h = max(horizons) if horizons else 20
        for aid in assets:
            ak = _safe_key(aid)
            closes = store.trailing_first_pub(aid, "close_1d", rt_ns, max_h + 1)
            for h in horizons:
                shared[f"{prefix}_{ak}_ret_{h}"] = (
                    _safe_log_ret(closes[-1], closes[-1 - h]) if closes.size > h else float("nan")
                )

    if "sp500_change" in raw_keys:
        _xm([sp500], "xm_spy", (1, 5, 20))
    if "commodity_changes" in raw_keys:
        _xm(comms, "xm_comm", (1, 5))
    if "crypto_changes" in raw_keys:
        _xm(crypto, "xm_cry", (1, 5))
    if "intl_changes" in raw_keys:
        _xm(intl, "xm_intl", (1, 5))

    vol_assets_map = {
        "P1": [sp500],
        "P2": [sp500, *intl],
        "P3": [sp500, *crypto],
        "P4": [sp500, *comms],
        "P5": [sp500, *fat_caps],
    }
    earn_assets_map = {
        "P1": [sp500],
        "P2": [sp500, *intl],
        "P3": [sp500, *crypto],
        "P4": [sp500, "XLE", "XLB", "XLP"],
        "P5": [sp500, "XLK", "XLC", "XLY", *fat_caps],
    }

    max_vw = max(vol_ws) if vol_ws else 20
    for aid in vol_assets_map[model_id]:
        ak = _safe_key(aid)
        vols = store.trailing_first_pub(aid, vol_field, rt_ns, max_vw + 1)
        fin = vols[np.isfinite(vols) & (vols >= 0.0)]
        for w in vol_ws:
            if fin.size >= 2:
                avg = float(np.mean(fin[-w:]))
                shared[f"vol_{ak}_ratio_{w}"] = float(fin[-1] / avg) if avg > 0.0 else float("nan")
            else:
                shared[f"vol_{ak}_ratio_{w}"] = float("nan")

    vals_all: list[float] = []
    for aid in earn_assets_map[model_id]:
        ak = _safe_key(aid)
        arr = store.trailing_first_pub(aid, earn_field, rt_ns, 4)
        fin = arr[np.isfinite(arr)]
        if fin.size >= 1:
            shared[f"earn_{ak}_last"] = float(fin[-1])
            shared[f"earn_{ak}_diff"] = float(fin[-1] - fin[-2]) if fin.size >= 2 else float("nan")
            vals_all.append(float(fin[-1]))
        else:
            shared[f"earn_{ak}_last"] = float("nan")
            shared[f"earn_{ak}_diff"] = float("nan")
    shared["earn_mean_last"] = float(np.mean(vals_all)) if vals_all else float("nan")

    max_rh = max(rate_h) if rate_h else 20
    latest_us: dict[str, float] = {}
    for fld in rate_fields:
        arr = store.trailing_first_pub("MACRO", fld, rt_ns, max_rh + 1)
        fin = arr[np.isfinite(arr)]
        latest = float(fin[-1]) if fin.size >= 1 else float("nan")
        shared[f"rate_{fld}_last"] = latest
        latest_us[fld] = latest
        for h in rate_h:
            if arr.size > h and np.isfinite(arr[-1]) and np.isfinite(arr[-1 - h]):
                shared[f"rate_{fld}_chg_{h}"] = float(arr[-1] - arr[-1 - h])
            else:
                shared[f"rate_{fld}_chg_{h}"] = float("nan")
    if "us_10y_yield" in latest_us and "us_2y_yield" in latest_us:
        if np.isfinite(latest_us["us_10y_yield"]) and np.isfinite(latest_us["us_2y_yield"]):
            shared["rate_10y_2y_spread"] = float(latest_us["us_10y_yield"] - latest_us["us_2y_yield"])
        else:
            shared["rate_10y_2y_spread"] = float("nan")
    if model_id in ("P2", "P3"):
        for econ in econs:
            arr = store.trailing_first_pub(econ, frate_field, rt_ns, 4)
            fin = arr[np.isfinite(arr)]
            shared[f"frate_{econ}_last"] = float(fin[-1]) if fin.size >= 1 else float("nan")
            shared[f"frate_{econ}_chg1"] = float(fin[-1] - fin[-2]) if fin.size >= 2 else float("nan")

    max_lh = max(liq_h) if liq_h else 20
    larr = store.trailing_first_pub("MACRO", liq_field, rt_ns, max_lh + 1)
    lfin = larr[np.isfinite(larr)]
    shared["liq_last"] = float(lfin[-1]) if lfin.size >= 1 else float("nan")
    for h in liq_h:
        if larr.size > h and np.isfinite(larr[-1]) and np.isfinite(larr[-1 - h]):
            shared[f"liq_chg_{h}"] = float(larr[-1] - larr[-1 - h])
        else:
            shared[f"liq_chg_{h}"] = float("nan")

    rows: list[dict[str, float]] = []
    row_assets: list[str] = []
    missing_flags: dict[str, int] = {}

    if model_id == "P1":
        own = _fast_candle_features(store, rt_ns, sp500, "own", win, is_crypto=False)
        out_aid = str(t_cfg.get("asset_id", sp500))
        rows.append({**own, **shared})
        row_assets.append(out_aid)
        missing_flags[out_aid] = int(own["own_all_missing"] >= 0.5)
    elif model_id == "P3":
        row = dict(shared)
        all_miss = True
        for coin in crypto:
            ck = _safe_key(coin)
            cf = _fast_candle_features(store, rt_ns, coin, f"coin_{ck}", win, is_crypto=True)
            row.update(cf)
            if cf[f"coin_{ck}_all_missing"] < 0.5:
                all_miss = False
        out_aid = str(t_cfg.get("asset_id", crypto[0]))
        rows.append(row)
        row_assets.append(out_aid)
        missing_flags[out_aid] = 1 if all_miss else 0
    else:
        target_assets = list(t_cfg["target_assets"])
        for aid in target_assets:
            one_hot = {f"is_asset_{_safe_key(a)}": (1.0 if a == aid else 0.0) for a in target_assets}
            own = _fast_candle_features(store, rt_ns, aid, "own", win, is_crypto=False)
            rows.append({**one_hot, **own, **shared})
            row_assets.append(aid)
            missing_flags[aid] = int(own["own_all_missing"] >= 0.5)

    return rows, row_assets, missing_flags


class FastUpstreamScoreIndex:
    """O(log N) causal lookup of upstream OOF scores matching ``_extract_upstream_score_features``."""

    def __init__(self, scores_df: pd.DataFrame | None) -> None:
        self._by_triple: dict[tuple[str, str, str], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        self._by_pair: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        if scores_df is None or scores_df.empty:
            return
        ordered = scores_df.sort_values("run_time", kind="mergesort")
        for (mid, out_nm, aid), grp in ordered.groupby(["model_id", "output_name", "asset_id"], sort=False):
            rt_ns = _ts_to_ns(grp["run_time"])
            tt_ns = _ts_to_ns(grp["trained_through"])
            vals = grp["value"].to_numpy(dtype=np.float64)
            miss = grp["missing_flag"].to_numpy(dtype=np.int8)
            self._by_triple[(str(mid), str(out_nm), str(aid))] = (rt_ns, tt_ns, vals, miss)
        for (mid, out_nm), grp in ordered.groupby(["model_id", "output_name"], sort=False):
            rt_ns = _ts_to_ns(grp["run_time"])
            tt_ns = _ts_to_ns(grp["trained_through"])
            vals = grp["value"].to_numpy(dtype=np.float64)
            miss = grp["missing_flag"].to_numpy(dtype=np.int8)
            self._by_pair[(str(mid), str(out_nm))] = (rt_ns, tt_ns, vals, miss)

    def extract_for_tracker(
        self,
        model_id: str,
        rt_ns: int,
        cfg: Mapping[str, Any],
        *,
        max_trained_through_ns: int | None = None,
    ) -> dict[str, float]:
        spec = WIRING_TABLE[model_id]
        if not spec.upstream_scores:
            return {}
        ref = cfg["reference_assets"]
        expected_assets_by_model: dict[str, list[tuple[str, str]]] = {
            "P1": [("sp500_score", str(ref["sp500"]))],
            "P2": [("intl_etf_score", a) for a in ref["intl_etfs"]],
            "P3": [("crypto_market_score", str(ref["crypto_core"][0]))],
            "P4": [("commodity_score", a) for a in ref["commodities"]]
            + [("commodity_market_score", "COMMODITIES")],
        }
        feats: dict[str, float] = {}
        for up_id in spec.upstream_scores:
            entries = expected_assets_by_model.get(up_id, [])
            for out_nm, aid in entries:
                key = f"up_{up_id}_{out_nm}_{_safe_key(aid)}"
                pack = self._by_triple.get((up_id, out_nm, aid))
                if pack is None and len(entries) == 1:
                    pack = self._by_pair.get((up_id, out_nm))
                val = float("nan")
                miss_f = 1.0
                if pack is not None:
                    rt_arr, tt_arr, v_arr, m_arr = pack
                    idx = int(np.searchsorted(rt_arr, rt_ns, side="right")) - 1
                    while idx >= 0 and max_trained_through_ns is not None and tt_arr[idx] > max_trained_through_ns:
                        idx -= 1
                    if idx >= 0:
                        raw_m = int(m_arr[idx])
                        raw_v = float(v_arr[idx])
                        if raw_m == 0 and np.isfinite(raw_v):
                            val = raw_v
                            miss_f = 0.0
                feats[key] = val
                feats[f"{key}_missing"] = miss_f
        return feats


def _query_reference_series_slice(rt: pd.Timestamp) -> pd.DataFrame:
    """Query a compact strictly PIT pre-sealed slice via DuckDB for equivalence verification."""
    # 30m candles only need 15 days lookback; daily/macro rows are tiny across full pre-sealed history
    rt_str = rt.isoformat()
    cutoff_30m_str = (rt - pd.Timedelta(days=15)).isoformat()
    con = duckdb.connect()
    try:
        con.execute("SET threads TO 2")
        df = con.execute(
            """
            SELECT asset_id, event_time, known_time, field, value, source
            FROM read_parquet(?)
            WHERE known_time <= CAST(? AS TIMESTAMPTZ)
              AND known_time < CAST(? AS TIMESTAMPTZ)
              AND event_time < CAST(? AS TIMESTAMPTZ)
              AND (
                  field NOT LIKE '%_30m' AND field NOT LIKE '%_2h'
                  OR known_time >= CAST(? AS TIMESTAMPTZ)
              )
            """,
            [
                str(DATA_CLEAN_DIR / "series_core.parquet"),
                rt_str,
                SEALED_START_STR,
                SEALED_START_STR,
                cutoff_30m_str,
            ],
        ).df()
    finally:
        con.close()
    return coerce_utc_timestamps(df, ("event_time", "known_time"))


def _verify_fast_tracker_equivalence(
    model_id: str,
    store: FastPITSeriesStore,
    up_scores: pd.DataFrame | None,
    up_index: FastUpstreamScoreIndex,
    sample_rts: Sequence[pd.Timestamp],
    cfg: Mapping[str, Any],
) -> None:
    """Assert bit-exact equivalence between fast pre-indexed extractor and catboost_trackers.py."""
    spec = WIRING_TABLE[model_id]
    for rt in sample_rts:
        s_win = _query_reference_series_slice(rt)
        raw_ref = extract_tracker_raw_inputs_from_series(model_id, s_win, rt, cfg)
        sc_ref: dict[str, pd.DataFrame] | None = None
        if spec.upstream_scores:
            sc_ref = {}
            for up_id in spec.upstream_scores:
                if up_scores is not None and not up_scores.empty:
                    sub = up_scores.loc[(up_scores["model_id"] == up_id) & (up_scores["run_time"] <= rt)].copy()
                    sc_ref[up_id] = sub
                else:
                    sc_ref[up_id] = pd.DataFrame()
        X_ref, assets_ref, miss_ref = featurize_tracker_inputs(
            model_id,
            run_time=rt,
            raw_inputs=raw_ref,
            score_inputs=sc_ref,
            config=cfg,
        )

        raw_rows, assets_fast, miss_fast = _fast_tracker_raw_features_at_time(model_id, store, rt, cfg)
        up_feats = up_index.extract_for_tracker(model_id, int(rt.value), cfg)
        X_fast = pd.DataFrame([{**r, **up_feats} for r in raw_rows], dtype=np.float64)
        X_fast = X_fast.reindex(sorted(X_fast.columns), axis=1).replace([np.inf, -np.inf], np.nan)

        if list(X_fast.columns) != list(X_ref.columns):
            raise AssertionError(f"[{model_id}] Column mismatch at {rt}: {X_fast.columns} vs {X_ref.columns}")
        if assets_fast != assets_ref or miss_fast != miss_ref:
            raise AssertionError(f"[{model_id}] Asset/missing mismatch at {rt}")
        np.testing.assert_allclose(
            X_fast.to_numpy(dtype=np.float64),
            X_ref.to_numpy(dtype=np.float64),
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )


def _resolve_tracker_target_table(
    model_id: str,
    labels_df: pd.DataFrame,
    cfg: Mapping[str, Any],
) -> pd.DataFrame:
    """Resolve pre-sealed (run_time, asset_id, y, label_end_time) target table for P1..P5."""
    t_cfg = cfg["tracker"]
    label_name = str(t_cfg["label_name"])
    target_assets = list(t_cfg["target_assets"])

    if model_id == "P1":
        sub = labels_df.loc[
            (labels_df["asset_id"] == t_cfg["asset_id"]) & (labels_df["label_name"] == label_name)
        ].dropna(subset=["value"])
        return sub.rename(columns={"value": "y"})[["run_time", "asset_id", "y", "label_end_time"]].reset_index(
            drop=True
        )
    if model_id == "P3":
        sub = labels_df.loc[
            (labels_df["asset_id"].isin(target_assets)) & (labels_df["label_name"] == label_name)
        ].dropna(subset=["value"])
        agg = sub.groupby("run_time", as_index=False).agg(
            y=("value", "mean"), label_end_time=("label_end_time", "max")
        )
        agg["asset_id"] = str(t_cfg["asset_id"])
        return agg[["run_time", "asset_id", "y", "label_end_time"]].sort_values("run_time").reset_index(
            drop=True
        )
    sub = labels_df.loc[
        (labels_df["asset_id"].isin(target_assets)) & (labels_df["label_name"] == label_name)
    ].dropna(subset=["value"])
    return sub.rename(columns={"value": "y"})[["run_time", "asset_id", "y", "label_end_time"]].reset_index(
        drop=True
    )


def run_catboost_trackers_stage0(
    store: FastPITSeriesStore,
    labels_df: pd.DataFrame,
    *,
    reuse_completed: bool = True,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Train P1 -> P2 -> P3 -> P4 -> P5 expanding walk-forward CatBoost baselines + final checkpoints."""
    enforce_cpu_when_locked("cpu")

    oof_by_tracker: dict[str, pd.DataFrame] = {}
    summary_by_tracker: dict[str, Any] = {}

    for mid in TRACKER_IDS:
        t0 = time.monotonic()
        cfg = load_tracker_baseline_config(mid)
        t_cfg = cfg["tracker"]
        spec = WIRING_TABLE[mid]
        purge_gap = int(t_cfg.get("purge_gap_trading_days", 10))
        out_name = str(t_cfg["output_name"])
        horizon_days = int(t_cfg.get("horizon_days", 5))
        avg_assets = list(t_cfg["target_assets"]) if mid == "P3" else None

        target_tbl = _resolve_tracker_target_table(mid, labels_df, cfg)
        unique_rts = sorted(pd.DatetimeIndex(target_tbl["run_time"]).unique())
        rt_series = pd.Series(unique_rts)
        folds, usable_end = _build_yearly_folds(
            rt_series,
            model_id=mid,
            purge_gap_trading_days=purge_gap,
            min_train_years=3,
        )

        # Assemble upstream OOF scores strictly permitted by WIRING_TABLE[mid]
        up_frames = [oof_by_tracker[u] for u in spec.upstream_scores if u in oof_by_tracker]
        up_scores_df = pd.concat(up_frames, ignore_index=True) if up_frames else None
        up_index = FastUpstreamScoreIndex(up_scores_df)

        # Verify exact equivalence against src/baselines/catboost_trackers.py on 2 sampled timestamps
        sample_check_rts = [unique_rts[len(unique_rts) // 2], unique_rts[-25]]
        _verify_fast_tracker_equivalence(
            mid, store, up_scores_df, up_index, sample_check_rts, cfg
        )

        out_parquet = BASELINES_SCORES_DIR / f"{mid}_baseline_oof.parquet"
        ckpt_dir = WAVE3_BASELINES_MODELS_DIR / mid
        if reuse_completed and out_parquet.is_file() and (ckpt_dir / "metadata.json").is_file():
            existing_oof = read_parquet(out_parquet, "scores")
            _validate_and_persist_baseline_oof(
                existing_oof, model_id=mid, usable_end=usable_end, out_path=out_parquet
            )
            reloaded_ckpt = CatBoostTrackerBaseline.load(ckpt_dir)
            oof_by_tracker[mid] = existing_oof
            scorecard = score_tracker_predictions(
                existing_oof,
                labels_df,
                model_id=mid,
                output_name=out_name,
                label_name=str(t_cfg["label_name"]),
                horizon_days=horizon_days,
                average_label_assets=avg_assets,
            )
            fold_logs_existing = [
                {
                    "fold_id": f.fold_id,
                    "train_start": f.train_start.isoformat(),
                    "train_end": f.train_end.isoformat(),
                    "val_start": f.val_start.isoformat(),
                    "val_end": f.val_end.isoformat(),
                    "n_train_rows": int((target_tbl["label_end_time"] <= f.train_end).sum()),
                    "n_val_rows": int((existing_oof["fold_id"] == f.fold_id).sum()),
                }
                for f in folds
            ]
            elapsed = round(time.monotonic() - t0, 2)
            print(
                f"[Stage 0] {mid} CatBoost baseline verified & loaded in {elapsed:.1f}s: "
                f"oof_rows={len(existing_oof)}, joined={scorecard['n_joined']}, "
                f"overall_ic={scorecard['overall']['spearman_ic']:.4f}, "
                f"overall_rmse={scorecard['overall']['rmse']:.4f}, "
                f"dir_acc={scorecard['overall']['direction_accuracy']:.4f}, "
                f"leak_alarm={scorecard['overall']['leak_alarm']}"
            )
            summary_by_tracker[mid] = {
                "model_id": mid,
                "baseline_type": "CatBoostRegressor (CPU)",
                "upstream_scores": list(spec.upstream_scores),
                "output_names": list(spec.output_names),
                "primary_output_name": out_name,
                "label_name": str(t_cfg["label_name"]),
                "horizon_days": horizon_days,
                "purge_gap_trading_days": purge_gap,
                "usable_end": usable_end.isoformat(),
                "oof_parquet": str(out_parquet.relative_to(DATA_DIR.parent).as_posix()),
                "checkpoint_dir": str(ckpt_dir.relative_to(DATA_DIR.parent).as_posix()),
                "oof_rows": int(len(existing_oof)),
                "n_joined_eval": int(scorecard["n_joined"]),
                "n_features": len(reloaded_ckpt.feature_columns_),
                "final_checkpoint_train_rows": int((target_tbl["label_end_time"] <= usable_end).sum()),
                "complexity": reloaded_ckpt.model_complexity_summary(),
                "folds": fold_logs_existing,
                "overall": scorecard["overall"],
                "by_year": scorecard["by_year"],
                "elapsed_sec": elapsed,
            }
            del reloaded_ckpt
            gc.collect()
            continue

        # Precompute raw + causal OOF upstream feature matrix once across all pre-sealed run_times
        all_rows: list[dict[str, float]] = []
        meta_rts: list[pd.Timestamp] = []
        meta_rt_ns: list[int] = []
        meta_assets: list[str] = []
        meta_miss: list[int] = []

        for rt in unique_rts:
            rt_ts = pd.Timestamp(rt).tz_convert("UTC")
            rt_ns = int(rt_ts.value)
            raw_rows, row_assets, miss_map = _fast_tracker_raw_features_at_time(mid, store, rt_ts, cfg)
            # Note: every row in up_scores_df is an OOF validation prediction whose trained_through
            # precedes its own run_time by >= 10 XNYS sessions; hence for any row at rt_ts, any
            # upstream OOF score with up.run_time <= rt_ts automatically has up.trained_through < rt_ts.
            up_feats = up_index.extract_for_tracker(mid, rt_ns, cfg)
            for r_dict, aid in zip(raw_rows, row_assets):
                all_rows.append({**r_dict, **up_feats})
                meta_rts.append(rt_ts)
                meta_rt_ns.append(rt_ns)
                meta_assets.append(aid)
                meta_miss.append(int(miss_map.get(aid, 0)))

        X_master = pd.DataFrame(all_rows, dtype=np.float64)
        X_master = X_master.reindex(sorted(X_master.columns), axis=1).replace([np.inf, -np.inf], np.nan)
        meta_df = pd.DataFrame(
            {
                "row_idx": np.arange(len(all_rows), dtype=np.int64),
                "run_time": coerce_utc_timestamps(pd.DataFrame({"rt": meta_rts}), ("rt",))["rt"],
                "rt_ns": np.asarray(meta_rt_ns, dtype=np.int64),
                "asset_id": meta_assets,
                "missing_flag": np.asarray(meta_miss, dtype=np.int8),
            }
        )

        # Merge labels onto feature rows for training lookup
        labeled_meta = meta_df.merge(
            target_tbl,
            on=["run_time", "asset_id"],
            how="inner",
        )
        labeled_meta = labeled_meta.loc[np.isfinite(labeled_meta["y"].to_numpy(dtype=np.float64))].reset_index(
            drop=True
        )

        out_name = str(t_cfg["output_name"])
        oof_parts: list[pd.DataFrame] = []
        fold_logs: list[dict[str, Any]] = []

        for fold in folds:
            tr_sub = labeled_meta.loc[labeled_meta["label_end_time"] <= fold.train_end]
            if tr_sub.empty:
                raise ValueError(f"[{mid}] Empty training set on fold {fold.fold_id}.")
            tr_idx = tr_sub["row_idx"].to_numpy(dtype=np.int64)
            X_tr = X_master.iloc[tr_idx].reset_index(drop=True)
            y_tr = tr_sub["y"].to_numpy(dtype=np.float64)

            # Assert no upstream OOF feature in X_tr came from a model trained past fold.train_end
            # (guaranteed because up_scores_df only contains validation rows with run_time <= tr_rt <= fold.train_end,
            # and every OOF row has trained_through <= run_time - 10 XNYS sessions < fold.train_end).
            model: CatBoostTrackerBaseline = build_tracker_baseline(mid)
            fit_info = model.fit(
                {"X": X_tr, "y": y_tr, "trained_through": fold.train_end},
                device="cpu",
            )

            val_mask = (meta_df["run_time"] >= fold.val_start) & (meta_df["run_time"] <= fold.val_end)
            val_meta = meta_df.loc[val_mask]
            val_idx = val_meta["row_idx"].to_numpy(dtype=np.int64)
            X_val = X_master.iloc[val_idx]
            preds = model.predict_matrix(X_val)

            part = pd.DataFrame(
                {
                    "run_time": val_meta["run_time"].to_numpy(),
                    "model_id": mid,
                    "output_name": out_name,
                    "asset_id": val_meta["asset_id"].to_numpy(),
                    "value": np.where(np.isfinite(preds), preds, 0.0).astype(np.float64),
                    "missing_flag": val_meta["missing_flag"].to_numpy(dtype=np.int8),
                    "fold_id": fold.fold_id,
                    "trained_through": fold.train_end,
                }
            )
            part = coerce_utc_timestamps(part, ("run_time", "trained_through"))

            if mid == "P4":
                market_out = str(t_cfg.get("market_output_name", "commodity_market_score"))
                market_aid = str(t_cfg.get("market_asset_id", "COMMODITIES"))
                mkt_rows: list[dict[str, Any]] = []
                for rt_val, grp in part.groupby("run_time", sort=True):
                    avail = grp.loc[grp["missing_flag"] == 0, "value"].to_numpy(dtype=np.float64)
                    if avail.size > 0:
                        m_val = float(np.mean(avail))
                        m_miss = 0
                    else:
                        m_val = float(grp["value"].mean()) if not grp.empty else 0.0
                        m_miss = 1
                    mkt_rows.append(
                        {
                            "run_time": rt_val,
                            "model_id": "P4",
                            "output_name": market_out,
                            "asset_id": market_aid,
                            "value": m_val,
                            "missing_flag": m_miss,
                            "fold_id": fold.fold_id,
                            "trained_through": fold.train_end,
                        }
                    )
                mkt_df = coerce_utc_timestamps(pd.DataFrame(mkt_rows), ("run_time", "trained_through"))
                mkt_df["value"] = mkt_df["value"].astype("float64")
                mkt_df["missing_flag"] = mkt_df["missing_flag"].astype("int8")
                part = pd.concat([part, mkt_df], ignore_index=True)

            oof_parts.append(part)
            fold_logs.append(
                {
                    "fold_id": fold.fold_id,
                    "train_start": fold.train_start.isoformat(),
                    "train_end": fold.train_end.isoformat(),
                    "val_start": fold.val_start.isoformat(),
                    "val_end": fold.val_end.isoformat(),
                    "n_train_rows": int(len(tr_sub)),
                    "n_val_rows": int(len(part)),
                    "train_rmse": float(fit_info["train_rmse"]),
                }
            )
            del model, X_tr, X_val
            gc.collect()

        oof_df = pd.concat(oof_parts, ignore_index=True)
        out_parquet = BASELINES_SCORES_DIR / f"{mid}_baseline_oof.parquet"
        _validate_and_persist_baseline_oof(oof_df, model_id=mid, usable_end=usable_end, out_path=out_parquet)
        oof_by_tracker[mid] = oof_df

        # Fit & save final pre-sealed CatBoost baseline checkpoint (trained_through = usable_end_10d)
        final_sub = labeled_meta.loc[labeled_meta["label_end_time"] <= usable_end]
        final_idx = final_sub["row_idx"].to_numpy(dtype=np.int64)
        final_model = build_tracker_baseline(mid)
        final_fit_info = final_model.fit(
            {
                "X": X_master.iloc[final_idx].reset_index(drop=True),
                "y": final_sub["y"].to_numpy(dtype=np.float64),
                "trained_through": usable_end,
            },
            device="cpu",
        )
        ckpt_dir = WAVE3_BASELINES_MODELS_DIR / mid
        final_model.save(ckpt_dir)
        # Round-trip load check
        reloaded = CatBoostTrackerBaseline.load(ckpt_dir)
        sample_p1 = final_model.predict_matrix(X_master.iloc[:4])
        sample_p2 = reloaded.predict_matrix(X_master.iloc[:4])
        np.testing.assert_allclose(sample_p1, sample_p2, rtol=1e-12, atol=1e-12)

        # Evaluate OOF scorecard via score_tracker_predictions
        horizon_days = int(t_cfg.get("horizon_days", 5))
        avg_assets = list(t_cfg["target_assets"]) if mid == "P3" else None
        scorecard = score_tracker_predictions(
            oof_df,
            labels_df,
            model_id=mid,
            output_name=out_name,
            label_name=str(t_cfg["label_name"]),
            horizon_days=horizon_days,
            average_label_assets=avg_assets,
        )

        elapsed = round(time.monotonic() - t0, 2)
        print(
            f"[Stage 0] {mid} CatBoost baseline complete in {elapsed:.1f}s: "
            f"oof_rows={len(oof_df)}, joined={scorecard['n_joined']}, "
            f"overall_ic={scorecard['overall']['spearman_ic']:.4f}, "
            f"overall_rmse={scorecard['overall']['rmse']:.4f}, "
            f"dir_acc={scorecard['overall']['direction_accuracy']:.4f}, "
            f"leak_alarm={scorecard['overall']['leak_alarm']}"
        )
        summary_by_tracker[mid] = {
            "model_id": mid,
            "baseline_type": "CatBoostRegressor (CPU)",
            "upstream_scores": list(spec.upstream_scores),
            "output_names": list(spec.output_names),
            "primary_output_name": out_name,
            "label_name": str(t_cfg["label_name"]),
            "horizon_days": horizon_days,
            "purge_gap_trading_days": purge_gap,
            "usable_end": usable_end.isoformat(),
            "oof_parquet": str(out_parquet.relative_to(DATA_DIR.parent).as_posix()),
            "checkpoint_dir": str(ckpt_dir.relative_to(DATA_DIR.parent).as_posix()),
            "oof_rows": int(len(oof_df)),
            "n_joined_eval": int(scorecard["n_joined"]),
            "n_features": int(X_master.shape[1]),
            "final_checkpoint_train_rows": int(len(final_sub)),
            "final_checkpoint_train_rmse": float(final_fit_info["train_rmse"]),
            "complexity": final_model.model_complexity_summary(),
            "folds": fold_logs,
            "overall": scorecard["overall"],
            "by_year": scorecard["by_year"],
            "elapsed_sec": elapsed,
        }
        del X_master, meta_df, labeled_meta, final_model, reloaded
        gc.collect()

    return oof_by_tracker, summary_by_tracker


# ---------------------------------------------------------------------------
# Task 4A: X1 Tabular CatBoost Baseline (20-day XNYS purge gap)
# ---------------------------------------------------------------------------


def _fast_x1_features_at_time(
    store: FastPITSeriesStore,
    rt_ns: int,
    cfg: Mapping[str, Any],
) -> tuple[np.ndarray, bool]:
    """Fast exact version of ``src.models.x1.dataset.raw_inputs_to_x1_features``."""
    inp = cfg.get("inputs", {})
    cryptos = tuple(inp.get("cryptos", x1_ds.DEFAULT_CRYPTOS))
    commodities = tuple(inp.get("commodities", x1_ds.DEFAULT_COMMODITIES))
    economies = tuple(inp.get("economies", x1_ds.DEFAULT_ECONOMIES))

    dollar_field = str(inp.get("dollar_field", "dxy"))
    move_field = str(inp.get("move_field", "move_index"))
    etf_field = str(inp.get("etf_flow_field", "crypto_etf_net_flow"))
    infl_field = str(inp.get("inflation_field", "us_cpi_yoy"))
    unemp_field = str(inp.get("unemployment_field", "us_unemployment"))
    liq_field = str(inp.get("global_liquidity_field", "global_liquidity"))
    fcb_rate_field = str(inp.get("foreign_cb_rate_field", "foreign_cb_rate"))
    fcb_sent_field = str(inp.get("foreign_cb_sentiment_field", "foreign_cb_sentiment"))
    policy_rate_field = str(inp.get("policy_rate_field", "policy_rate"))

    def _lvl_diffs(vals: np.ndarray, lags: tuple[int, ...]) -> list[float]:
        if vals.size == 0:
            return [float("nan")] * (1 + len(lags))
        out = [float(vals[-1])]
        for lag in lags:
            out.append(float(vals[-1] - vals[-(lag + 1)]) if vals.size > lag else float("nan"))
        return out

    def _lvl_mean_diff(vals: np.ndarray, mean_win: int, diff_lag: int) -> list[float]:
        if vals.size == 0:
            return [float("nan"), float("nan"), float("nan")]
        lvl = float(vals[-1])
        w = vals[-min(mean_win, vals.size) :]
        m = float(np.mean(w)) if w.size > 0 else float("nan")
        d = float(vals[-1] - vals[-(diff_lag + 1)]) if vals.size > diff_lag else float("nan")
        return [lvl, m, d]

    def _lret(px: np.ndarray, lag: int) -> float:
        if px.size <= lag:
            return float("nan")
        p1, p0 = float(px[-1]), float(px[-(lag + 1)])
        if p1 <= 0.0 or p0 <= 0.0 or not (np.isfinite(p1) and np.isfinite(p0)):
            return float("nan")
        return float(np.log(p1 / p0))

    def _rvol(px: np.ndarray, win: int = 20) -> float:
        if px.size <= win:
            return float("nan")
        tail = px[-(win + 1) :]
        if np.any(tail <= 0.0) or not np.all(np.isfinite(tail)):
            return float("nan")
        rets = np.diff(np.log(tail))
        return float(np.std(rets, ddof=1)) if rets.size >= 2 else float("nan")

    feats: list[float] = []
    feats.extend(_lvl_diffs(store.trailing_first_pub("MACRO", dollar_field, rt_ns, drop_nan=True), (5, 20)))
    feats.extend(_lvl_diffs(store.trailing_first_pub("MACRO", move_field, rt_ns, drop_nan=True), (5, 20)))

    coin_ret20: dict[str, float] = {}
    for coin in cryptos:
        px = store.trailing_latest_known_finite(coin, "close_1d", rt_ns)
        r5 = _lret(px, 5)
        r20 = _lret(px, 20)
        v20 = _rvol(px, 20)
        coin_ret20[coin] = r20
        feats.extend([r5, r20, v20])
    b20 = coin_ret20.get("BTC/USD", float("nan"))
    e20 = coin_ret20.get("ETH/USD", float("nan"))
    feats.append(float(b20 - e20) if (np.isfinite(b20) and np.isfinite(e20)) else float("nan"))

    feats.extend(
        _lvl_mean_diff(
            store.trailing_first_pub("MACRO", etf_field, rt_ns, drop_nan=True),
            mean_win=5,
            diff_lag=20,
        )
    )
    for comm in commodities:
        px = store.trailing_latest_known_finite(comm, "close_1d", rt_ns)
        feats.extend([_lret(px, 5), _lret(px, 20)])

    feats.extend(_lvl_diffs(store.trailing_first_pub("MACRO", infl_field, rt_ns, drop_nan=True), (1,)))
    feats.extend(_lvl_diffs(store.trailing_first_pub("MACRO", unemp_field, rt_ns, drop_nan=True), (1,)))
    feats.extend(_lvl_diffs(store.trailing_first_pub("MACRO", liq_field, rt_ns, drop_nan=True), (5, 20)))

    feats.extend(_lvl_diffs(store.trailing_first_pub("MACRO", fcb_rate_field, rt_ns, drop_nan=True), (1,)))
    feats.extend(_lvl_diffs(store.trailing_first_pub("MACRO", fcb_sent_field, rt_ns, drop_nan=True), (1,)))
    pol_latest: list[float] = []
    for econ in economies:
        pvals = store.trailing_first_pub(econ, policy_rate_field, rt_ns, drop_nan=True)
        if pvals.size > 0:
            pol_latest.append(float(pvals[-1]))
    if pol_latest:
        feats.append(float(np.mean(pol_latest)))
        feats.append(float(np.std(pol_latest, ddof=0)))
    else:
        feats.extend([float("nan"), float("nan")])

    arr = np.asarray(feats, dtype=np.float64)
    arr = np.where(np.isfinite(arr), arr, np.nan)
    all_miss = bool(np.all(~np.isfinite(arr)))
    return arr, all_miss


def run_x1_catboost_baseline(
    store: FastPITSeriesStore,
    labels_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Train expanding walk-forward CPU CatBoost baseline for X1 (20-day XNYS purge gap)."""
    t0 = time.monotonic()
    enforce_cpu_when_locked("cpu")
    x1_cfg = yaml.safe_load((CONFIGS_DIR / "models" / "x1.yaml").read_text(encoding="utf-8")) or {}
    base_cfg = yaml.safe_load((CONFIGS_DIR / "models" / "baselines.yaml").read_text(encoding="utf-8")) or {}
    cb_params = dict(base_cfg["catboost"]["default"])
    cb_params["task_type"] = "CPU"
    cb_params["allow_writing_files"] = False
    cb_params["thread_count"] = 1

    asset_id = str(x1_cfg.get("asset_id", "BTC/USD"))
    label_name = str(x1_cfg.get("label_name", "scaled_20d_return"))
    output_name = str(x1_cfg.get("output_name", "crypto_macro_risk"))
    purge_gap = int(x1_cfg.get("purge_gap_trading_days", 20))

    sub_lbl = (
        labels_df.loc[(labels_df["asset_id"] == asset_id) & (labels_df["label_name"] == label_name)]
        .dropna(subset=["value"])
        .sort_values("run_time")
        .reset_index(drop=True)
    )
    folds, usable_end = _build_yearly_folds(
        sub_lbl["run_time"],
        model_id="X1",
        purge_gap_trading_days=purge_gap,
        min_train_years=3,
    )

    # Equivalence check against src/models/x1/dataset.py on 2 sampled timestamps
    unique_rts = sorted(pd.DatetimeIndex(sub_lbl["run_time"]).unique())
    for check_rt in (unique_rts[len(unique_rts) // 2], unique_rts[-20]):
        rt_ts = pd.Timestamp(check_rt).tz_convert("UTC")
        s_win = _query_reference_series_slice(rt_ts)
        raw_ref = x1_ds.extract_x1_raw_inputs_from_series(s_win, rt_ts, x1_cfg)
        x_ref, _, miss_ref = x1_ds.raw_inputs_to_x1_features(raw_ref, rt_ts, x1_cfg, strict_required=True)
        x_fast, miss_fast = _fast_x1_features_at_time(store, int(rt_ts.value), x1_cfg)
        assert miss_fast == miss_ref
        np.testing.assert_allclose(x_fast, x_ref.astype(np.float64), rtol=1e-5, atol=1e-5, equal_nan=True)

    feat_rows: list[np.ndarray] = []
    miss_flags: list[int] = []
    for row in sub_lbl.itertuples(index=False):
        rt_ns = int(pd.Timestamp(row.run_time).tz_convert("UTC").value)
        vec, all_miss = _fast_x1_features_at_time(store, rt_ns, x1_cfg)
        feat_rows.append(vec)
        miss_flags.append(1 if all_miss else 0)

    X_all = pd.DataFrame(np.stack(feat_rows, axis=0), columns=list(x1_ds.X1_FEATURE_NAMES), dtype=np.float64)
    y_all = sub_lbl["value"].to_numpy(dtype=np.float64)
    miss_arr = np.asarray(miss_flags, dtype=np.int8)

    oof_parts: list[pd.DataFrame] = []
    fold_logs: list[dict[str, Any]] = []
    for fold in folds:
        tr_mask = (sub_lbl["label_end_time"] <= fold.train_end).to_numpy()
        val_mask = ((sub_lbl["run_time"] >= fold.val_start) & (sub_lbl["run_time"] <= fold.val_end)).to_numpy()
        X_tr = X_all.loc[tr_mask].reset_index(drop=True)
        y_tr = y_all[tr_mask]
        reg = CatBoostRegressor(**cb_params)
        reg.fit(X_tr, y_tr)
        tr_preds = np.asarray(reg.predict(X_tr), dtype=np.float64)
        tr_rmse = float(np.sqrt(np.mean((tr_preds - y_tr) ** 2)))

        val_preds = np.asarray(reg.predict(X_all.loc[val_mask]), dtype=np.float64)
        val_preds = np.nan_to_num(val_preds, nan=0.0, posinf=0.0, neginf=0.0)
        part = pd.DataFrame(
            {
                "run_time": sub_lbl.loc[val_mask, "run_time"].to_numpy(),
                "model_id": "X1",
                "output_name": output_name,
                "asset_id": asset_id,
                "value": val_preds.astype(np.float64),
                "missing_flag": miss_arr[val_mask],
                "fold_id": fold.fold_id,
                "trained_through": fold.train_end,
            }
        )
        oof_parts.append(coerce_utc_timestamps(part, ("run_time", "trained_through")))
        fold_logs.append(
            {
                "fold_id": fold.fold_id,
                "train_start": fold.train_start.isoformat(),
                "train_end": fold.train_end.isoformat(),
                "val_start": fold.val_start.isoformat(),
                "val_end": fold.val_end.isoformat(),
                "n_train_rows": int(tr_mask.sum()),
                "n_val_rows": int(val_mask.sum()),
                "train_rmse": tr_rmse,
            }
        )
        del reg, X_tr
        gc.collect()

    oof_df = pd.concat(oof_parts, ignore_index=True)
    out_parquet = BASELINES_SCORES_DIR / "X1_baseline_oof.parquet"
    _validate_and_persist_baseline_oof(oof_df, model_id="X1", usable_end=usable_end, out_path=out_parquet)

    # Fit & save final pre-sealed X1 CatBoost baseline checkpoint (trained_through = usable_end_20d)
    final_mask = (sub_lbl["label_end_time"] <= usable_end).to_numpy()
    final_reg = CatBoostRegressor(**cb_params)
    final_reg.fit(X_all.loc[final_mask].reset_index(drop=True), y_all[final_mask])
    ckpt_dir = WAVE3_BASELINES_MODELS_DIR / "X1"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    final_reg.save_model(str(ckpt_dir / "model.cbm"), format="cbm")
    (ckpt_dir / "metadata.json").write_text(
        json.dumps(
            {
                "model_id": "X1",
                "backend": "catboost_cpu_baseline",
                "catboost_version": str(catboost.__version__),
                "feature_columns": list(x1_ds.X1_FEATURE_NAMES),
                "catboost_params": cb_params,
                "purge_gap_trading_days": purge_gap,
                "trained_through": usable_end.isoformat(),
                "n_train_rows": int(final_mask.sum()),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    scorecard = score_tracker_predictions(
        oof_df,
        labels_df,
        model_id="X1",
        output_name=output_name,
        label_name=label_name,
        horizon_days=20,
    )
    elapsed = round(time.monotonic() - t0, 2)
    print(
        f"[Stage 0] X1 CatBoost baseline complete in {elapsed:.1f}s: "
        f"oof_rows={len(oof_df)}, overall_ic={scorecard['overall']['spearman_ic']:.4f}, "
        f"overall_rmse={scorecard['overall']['rmse']:.4f}"
    )
    return oof_df, {
        "model_id": "X1",
        "baseline_type": "CatBoostRegressor (CPU, 20d XNYS purge gap)",
        "upstream_scores": [],
        "output_names": [output_name],
        "primary_output_name": output_name,
        "label_name": label_name,
        "horizon_days": 20,
        "purge_gap_trading_days": purge_gap,
        "usable_end": usable_end.isoformat(),
        "oof_parquet": str(out_parquet.relative_to(DATA_DIR.parent).as_posix()),
        "checkpoint_dir": str(ckpt_dir.relative_to(DATA_DIR.parent).as_posix()),
        "oof_rows": int(len(oof_df)),
        "n_joined_eval": int(scorecard["n_joined"]),
        "n_features": len(x1_ds.X1_FEATURE_NAMES),
        "folds": fold_logs,
        "overall": scorecard["overall"],
        "by_year": scorecard["by_year"],
        "elapsed_sec": elapsed,
    }


# ---------------------------------------------------------------------------
# Task 4B: X4 Ridge + Economy-Mean MIDAS-Summary Baseline (10-day purge gap)
# ---------------------------------------------------------------------------


def _build_x4_tabular_features_by_time(
    store: FastPITSeriesStore,
    run_times: Sequence[pd.Timestamp],
    economies: tuple[str, ...] = X4_ECONOMIES,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Build strictly causal mixed-frequency summary matrix (T, E, F) and all_missing (T, E) for X4.

    Uses only WIRING_TABLE['X4'] raw macro inputs (first-published vintages); upstream X3 is absent
    in Stage 0 and represented explicitly as missing.
    """
    global_macro_fields = (
        "dxy",
        "us_10y_yield",
        "us_2y_yield",
        "fed_funds_rate",
        "move_index",
        "sofr",
        "crypto_etf_net_flow",
        "global_liquidity",
        "us_cpi_yoy",
        "us_unemployment",
        "us_real_estate",
        "fear_greed_index",
        "cftc_sp500_net_pos",
        "cftc_btc_net_pos",
        "consumer_sentiment_umich",
        "fomc_tone",
        "foreign_cb_rate",
        "foreign_cb_sentiment",
        "us_gdp_qoq",
    )
    market_assets = ("BTC/USD", "ETH/USD", "SOL/USD", "MSTR", "COIN", "MARA", "RIOT", "CLSK")
    n_econ = len(economies)

    feat_names: list[str] = []
    for fld in global_macro_fields:
        feat_names.extend([f"g_{fld}_lvl", f"g_{fld}_chg", f"g_{fld}_miss"])
    for sym in market_assets:
        sk = _safe_key(sym)
        feat_names.extend([f"mkt_{sk}_ret20", f"mkt_{sk}_miss"])
    feat_names.extend(
        [
            "econ_pol_lvl",
            "econ_pol_chg",
            "econ_pol_miss",
            "econ_gdp_lag1",
            "econ_gdp_lag2",
            "econ_gdp_mean4",
            "econ_gdp_diff1",
            "econ_gdp_miss",
        ]
    )
    for econ in economies:
        feat_names.append(f"is_econ_{econ}")

    n_feat = len(feat_names)
    n_t = len(run_times)
    X_out = np.zeros((n_t, n_econ, n_feat), dtype=np.float64)
    all_miss_out = np.zeros((n_t, n_econ), dtype=bool)

    for t_idx, rt in enumerate(run_times):
        rt_ns = int(rt.value)
        g_vec: list[float] = []
        any_global_valid = False
        for fld in global_macro_fields:
            vals = store.trailing_first_pub("MACRO", fld, rt_ns, max_len=5, drop_nan=True)
            if vals.size >= 1:
                any_global_valid = True
                lvl = float(vals[-1])
                chg = float(vals[-1] - vals[-2]) if vals.size >= 2 else 0.0
                g_vec.extend([lvl, chg, 0.0])
            else:
                g_vec.extend([0.0, 0.0, 1.0])
        for sym in market_assets:
            px = store.trailing_latest_known_finite(sym, "close_1d", rt_ns)
            if px.size > 20 and px[-1] > 0.0 and px[-21] > 0.0:
                any_global_valid = True
                g_vec.extend([float(np.log(px[-1] / px[-21])), 0.0])
            else:
                g_vec.extend([0.0, 1.0])

        g_arr = np.asarray(g_vec, dtype=np.float64)
        g_len = g_arr.size

        for e_idx, econ in enumerate(economies):
            X_out[t_idx, e_idx, :g_len] = g_arr
            pol = store.trailing_first_pub(econ, "policy_rate", rt_ns, max_len=4, drop_nan=True)
            gdp_lags = store.trailing_first_pub(econ, "gdp_first_pub", rt_ns, max_len=4, drop_nan=True)
            any_econ_valid = any_global_valid or (pol.size > 0) or (gdp_lags.size > 0)

            e_vec: list[float] = []
            if pol.size >= 1:
                e_vec.extend([float(pol[-1]), float(pol[-1] - pol[-2]) if pol.size >= 2 else 0.0, 0.0])
            else:
                e_vec.extend([0.0, 0.0, 1.0])

            if gdp_lags.size >= 1:
                l1 = float(gdp_lags[-1])
                l2 = float(gdp_lags[-2]) if gdp_lags.size >= 2 else l1
                m4 = float(np.mean(gdp_lags))
                d1 = float(l1 - l2) if gdp_lags.size >= 2 else 0.0
                e_vec.extend([l1, l2, m4, d1, 0.0])
            else:
                e_vec.extend([0.0, 0.0, 0.0, 0.0, 1.0])

            X_out[t_idx, e_idx, g_len : g_len + len(e_vec)] = np.asarray(e_vec, dtype=np.float64)
            X_out[t_idx, e_idx, g_len + len(e_vec) + e_idx] = 1.0
            all_miss_out[t_idx, e_idx] = not any_econ_valid

    return X_out, all_miss_out, feat_names


def _fit_ridge_closed_form(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    econ_tr: np.ndarray,
    n_economies: int,
    *,
    l2_alpha: float = 25.0,
    ar_blend: float = 0.5,
) -> dict[str, Any]:
    """Fit train-only standardized Ridge regression blended with per-economy expanding mean prior."""
    global_mean = float(np.mean(y_tr)) if y_tr.size > 0 else 0.0
    econ_means = np.full(n_economies, global_mean, dtype=np.float64)
    econ_has_obs = np.zeros(n_economies, dtype=bool)
    for e in range(n_economies):
        sub_y = y_tr[econ_tr == e]
        if sub_y.size > 0:
            econ_means[e] = float(np.mean(sub_y))
            econ_has_obs[e] = True

    mu = np.mean(X_tr, axis=0)
    sd = np.std(X_tr, axis=0, ddof=0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    Z = np.clip((X_tr - mu) / sd, -10.0, 10.0)

    # Center target around per-economy training mean so Ridge learns macro/AR deviations cleanly
    y_centered = y_tr - econ_means[econ_tr]
    n_f = Z.shape[1]
    gram = (Z.T @ Z) / max(float(Z.shape[0]), 1.0) + float(l2_alpha) * np.eye(n_f, dtype=np.float64)
    rhs = (Z.T @ y_centered) / max(float(Z.shape[0]), 1.0)
    weights = np.linalg.solve(gram, rhs)

    return {
        "mu": mu,
        "sd": sd,
        "weights": weights,
        "global_mean": global_mean,
        "econ_means": econ_means,
        "econ_has_obs": econ_has_obs,
        "l2_alpha": float(l2_alpha),
        "ar_blend": float(ar_blend),
    }


def _predict_ridge_x4(model_state: Mapping[str, Any], X: np.ndarray, econ_idx: np.ndarray) -> np.ndarray:
    mu = np.asarray(model_state["mu"], dtype=np.float64)
    sd = np.asarray(model_state["sd"], dtype=np.float64)
    w = np.asarray(model_state["weights"], dtype=np.float64)
    econ_means = np.asarray(model_state["econ_means"], dtype=np.float64)
    blend = float(model_state.get("ar_blend", 0.5))

    Z = np.clip((X - mu) / sd, -10.0, 10.0)
    base = econ_means[econ_idx]
    delta = Z @ w
    preds = base + blend * delta
    return np.nan_to_num(preds, nan=float(model_state["global_mean"]), posinf=0.0, neginf=0.0)


def run_x4_ridge_baseline(
    store: FastPITSeriesStore,
    spy_run_times: Sequence[pd.Timestamp],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Train expanding walk-forward Ridge/Mean baseline for X4 (gdp_first_pub, 10-day purge gap)."""
    t0 = time.monotonic()
    enforce_cpu_when_locked("cpu")
    x4_cfg = yaml.safe_load((CONFIGS_DIR / "models" / "x4.yaml").read_text(encoding="utf-8")) or {}
    economies = tuple(x4_cfg.get("economies", X4_ECONOMIES))
    econ_to_idx = {e: i for i, e in enumerate(economies)}
    output_name = str(x4_cfg.get("output_name", "gdp_projection"))
    label_name = str(x4_cfg.get("label_name", "gdp_first_pub"))
    purge_gap = int(x4_cfg.get("purge_gap_trading_days", 10))

    rt_list = [pd.Timestamp(t).tz_convert("UTC") for t in spy_run_times]
    rt_to_t = {rt: idx for idx, rt in enumerate(rt_list)}

    gdp_only_series, _ = _load_presealed_tracker_and_macro_series([label_name])
    gdp_labels = build_gdp_target_labels(
        gdp_only_series,
        economies=economies,
        gdp_field=label_name,
        run_times=rt_list,
    )
    del gdp_only_series
    gdp_labels = gdp_labels.loc[
        (gdp_labels["label_end_time"] < SEALED_START) & (gdp_labels["run_time"] < SEALED_START)
    ].reset_index(drop=True)
    _assert_strictly_pre_sealed(gdp_labels, ("run_time", "label_end_time"), "x4_gdp_labels")

    folds, usable_end = _build_yearly_folds(
        pd.Series(rt_list),
        model_id="X4",
        purge_gap_trading_days=purge_gap,
        min_train_years=3,
    )

    X_panel, all_miss_panel, feat_names = _build_x4_tabular_features_by_time(store, rt_list, economies)

    # Index GDP training rows into X_panel
    gdp_work = gdp_labels.loc[gdp_labels["asset_id"].isin(econ_to_idx)].copy()
    gdp_work["t_idx"] = [rt_to_t[pd.Timestamp(t).tz_convert("UTC")] for t in gdp_work["run_time"]]
    gdp_work["e_idx"] = [econ_to_idx[str(a)] for a in gdp_work["asset_id"]]

    oof_parts: list[pd.DataFrame] = []
    fold_logs: list[dict[str, Any]] = []
    rt_series = pd.Series(rt_list)

    for fold in folds:
        tr_sub = gdp_work.loc[gdp_work["label_end_time"] <= fold.train_end]
        if tr_sub.empty:
            raise ValueError(f"[X4] Empty training set on fold {fold.fold_id}.")
        t_tr = tr_sub["t_idx"].to_numpy(dtype=np.int64)
        e_tr = tr_sub["e_idx"].to_numpy(dtype=np.int64)
        X_tr = X_panel[t_tr, e_tr, :]
        y_tr = tr_sub["value"].to_numpy(dtype=np.float64)

        ridge_state = _fit_ridge_closed_form(X_tr, y_tr, e_tr, len(economies), l2_alpha=25.0, ar_blend=0.5)
        tr_preds = _predict_ridge_x4(ridge_state, X_tr, e_tr)
        tr_rmse = float(np.sqrt(np.mean((tr_preds - y_tr) ** 2)))

        val_t_indices = np.where((rt_series >= fold.val_start) & (rt_series <= fold.val_end))[0]
        rows: list[dict[str, Any]] = []
        econ_idx_all = np.arange(len(economies), dtype=np.int64)
        for t_i in val_t_indices:
            rt_val = rt_list[int(t_i)]
            preds_e = _predict_ridge_x4(ridge_state, X_panel[int(t_i)], econ_idx_all)
            for e_i, econ in enumerate(economies):
                # Mark economies without public first-published vintage archive (CN, TW) or all-missing inputs
                miss_flag = 1 if (bool(all_miss_panel[int(t_i), e_i]) or not bool(ridge_state["econ_has_obs"][e_i])) else 0
                rows.append(
                    {
                        "run_time": rt_val,
                        "model_id": "X4",
                        "output_name": output_name,
                        "asset_id": econ,
                        "value": float(preds_e[e_i]),
                        "missing_flag": miss_flag,
                        "fold_id": fold.fold_id,
                        "trained_through": fold.train_end,
                    }
                )
        part = coerce_utc_timestamps(pd.DataFrame(rows), ("run_time", "trained_through"))
        oof_parts.append(part)
        fold_logs.append(
            {
                "fold_id": fold.fold_id,
                "train_start": fold.train_start.isoformat(),
                "train_end": fold.train_end.isoformat(),
                "val_start": fold.val_start.isoformat(),
                "val_end": fold.val_end.isoformat(),
                "n_train_rows": int(len(tr_sub)),
                "n_val_rows": int(len(part)),
                "train_rmse": tr_rmse,
            }
        )

    oof_df = pd.concat(oof_parts, ignore_index=True)
    out_parquet = BASELINES_SCORES_DIR / "X4_baseline_oof.parquet"
    _validate_and_persist_baseline_oof(oof_df, model_id="X4", usable_end=usable_end, out_path=out_parquet)

    # Save final pre-sealed X4 Ridge baseline checkpoint (trained_through = usable_end_10d)
    final_sub = gdp_work.loc[gdp_work["label_end_time"] <= usable_end]
    final_state = _fit_ridge_closed_form(
        X_panel[final_sub["t_idx"].to_numpy(dtype=np.int64), final_sub["e_idx"].to_numpy(dtype=np.int64), :],
        final_sub["value"].to_numpy(dtype=np.float64),
        final_sub["e_idx"].to_numpy(dtype=np.int64),
        len(economies),
        l2_alpha=25.0,
        ar_blend=0.5,
    )
    ckpt_dir = WAVE3_BASELINES_MODELS_DIR / "X4"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "metadata.json").write_text(
        json.dumps(
            {
                "model_id": "X4",
                "backend": "ridge_ar_mean_cpu_baseline",
                "economies": list(economies),
                "feature_names": feat_names,
                "trained_through": usable_end.isoformat(),
                "purge_gap_trading_days": purge_gap,
                "n_train_rows": int(len(final_sub)),
                "global_mean": float(final_state["global_mean"]),
                "econ_means": [float(v) for v in final_state["econ_means"]],
                "econ_has_obs": [bool(v) for v in final_state["econ_has_obs"]],
                "l2_alpha": float(final_state["l2_alpha"]),
                "ar_blend": float(final_state["ar_blend"]),
                "mu": [float(v) for v in final_state["mu"]],
                "sd": [float(v) for v in final_state["sd"]],
                "weights": [float(v) for v in final_state["weights"]],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    scorecard = score_tracker_predictions(
        oof_df,
        gdp_labels,
        model_id="X4",
        output_name=output_name,
        label_name=label_name,
        horizon_days=63,
    )
    elapsed = round(time.monotonic() - t0, 2)
    print(
        f"[Stage 0] X4 Ridge/Mean baseline complete in {elapsed:.1f}s: "
        f"oof_rows={len(oof_df)}, joined={scorecard['n_joined']}, "
        f"overall_ic={scorecard['overall']['spearman_ic']:.4f}, "
        f"overall_rmse={scorecard['overall']['rmse']:.4f}"
    )
    return oof_df, {
        "model_id": "X4",
        "baseline_type": "Ridge AR + Economy-Mean Panel Baseline (CPU, 10d XNYS purge gap)",
        "upstream_scores": ["X3 (empty in Stage 0)"],
        "output_names": [output_name],
        "primary_output_name": output_name,
        "label_name": label_name,
        "horizon_days": 63,
        "purge_gap_trading_days": purge_gap,
        "usable_end": usable_end.isoformat(),
        "oof_parquet": str(out_parquet.relative_to(DATA_DIR.parent).as_posix()),
        "checkpoint_dir": str(ckpt_dir.relative_to(DATA_DIR.parent).as_posix()),
        "oof_rows": int(len(oof_df)),
        "n_joined_eval": int(scorecard["n_joined"]),
        "n_features": len(feat_names),
        "economies_with_first_pub_gdp": [
            econ for econ, ok in zip(economies, final_state["econ_has_obs"]) if bool(ok)
        ],
        "documented_vintage_gaps": [
            econ for econ, ok in zip(economies, final_state["econ_has_obs"]) if not bool(ok)
        ],
        "folds": fold_logs,
        "overall": scorecard["overall"],
        "by_year": scorecard["by_year"],
        "elapsed_sec": elapsed,
    }


# ---------------------------------------------------------------------------
# Task 5: Deterministic Rule-Based Benchmark Comparators (N1..N6, F1)
# ---------------------------------------------------------------------------


def _normalize_sym_set(val: Any) -> frozenset[str]:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return frozenset()
    if isinstance(val, (list, tuple, set)):
        return frozenset(str(s).strip().upper() for s in val if str(s).strip())
    if hasattr(val, "tolist") and not isinstance(val, (str, bytes)):
        seq = val.tolist()
        if isinstance(seq, list):
            return frozenset(str(s).strip().upper() for s in seq if str(s).strip())
    txt = str(val).strip()
    if not txt:
        return frozenset()
    return frozenset(t.strip().upper() for t in txt.split(",") if t.strip())


def run_news_benchmark_baselines(
    articles_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    spy_run_times: Sequence[pd.Timestamp],
    btc_run_times: Sequence[pd.Timestamp],
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Generate deterministic rule-based OOF baseline tables for N1, N2, N3, N4, N5, and N6."""
    enforce_cpu_when_locked("cpu")
    oof_out: dict[str, pd.DataFrame] = {}
    summaries: dict[str, Any] = {}

    kw_baseline = KeywordFilterBaseline()
    n2_baseline = AlwaysBothDeciderBaseline()
    lex_models = {mid: LexiconSentimentBaseline(mid) for mid in ("N3", "N4", "N5", "N6")}

    # --- 1. Pre-score all pre-sealed articles once (strictly per-article text, zero future info) ---
    t_art0 = time.monotonic()
    art_sorted = articles_df.sort_values("known_time", kind="mergesort").reset_index(drop=True)
    art_kn_ns = _ts_to_ns(art_sorted["known_time"])
    art_ids = art_sorted["article_id"].astype(str).tolist()
    art_sources = [str(s or "").strip().lower() for s in art_sorted["source"].tolist()]
    art_syms = [_normalize_sym_set(s) for s in art_sorted["symbols"].tolist()]

    hl_list = art_sorted["headline"].tolist()
    bd_list = art_sorted["body"].tolist()
    n_arts = len(art_sorted)
    art_has_text = np.zeros(n_arts, dtype=bool)
    art_n1_score = np.zeros(n_arts, dtype=np.float64)
    art_lex_sent = np.zeros(n_arts, dtype=np.float64)

    lex_ref = lex_models["N3"]
    for i in range(n_arts):
        hl = hl_list[i]
        bd = bd_list[i]
        parts: list[str] = []
        if hl is not None and not (isinstance(hl, float) and np.isnan(hl)):
            parts.append(str(hl))
        if bd is not None and not (isinstance(bd, float) and np.isnan(bd)):
            parts.append(str(bd))
        txt = " ".join(parts).strip()
        if txt:
            art_has_text[i] = True
            art_n1_score[i] = kw_baseline.score_text(txt)
            art_lex_sent[i] = lex_ref.score_text(txt)

    universe = load_assets_universe()
    crypto_set = {s.upper() for s in universe["crypto_core"]} | {
        s.upper() for s in universe["crypto_alts_candidates"]
    }
    crypto_bases = {s.split("/")[0] for s in crypto_set}
    dat_set = {s.upper() for s in universe["dat_stocks"]}
    macro_sources = {"fed", "fed_fomc", "gdelt", "gdelt_doc"}
    crypto_hl_re = re.compile(
        r"\b(?:bitcoin|btc|ethereum|ether|solana|dogecoin|cardano|avalanche|chainlink|"
        r"uniswap|litecoin|ripple|xrp|cryptocurrency|crypto\s+etf|spot\s+bitcoin)\b",
        flags=re.IGNORECASE,
    )

    is_eq_stream = np.zeros(n_arts, dtype=bool)
    is_cr_stream = np.zeros(n_arts, dtype=bool)
    is_macro_src = np.zeros(n_arts, dtype=bool)
    for i in range(n_arts):
        src = art_sources[i]
        syms = art_syms[i]
        hl_i = str(hl_list[i] or "")
        has_cr_sym = bool(syms & crypto_set) or bool(syms & crypto_bases) or any("/USD" in s for s in syms)
        has_cr_dat_or_hl = bool(syms & dat_set) or bool(crypto_hl_re.search(hl_i))
        has_eq = bool(syms - crypto_set) and not (syms <= crypto_set)
        macro_art = (src in macro_sources) or ("MACRO" in syms) or (len(syms) == 0)
        is_eq_stream[i] = macro_art or has_eq or bool(syms & dat_set) or (not has_cr_sym)
        is_cr_stream[i] = macro_art or has_cr_sym or has_cr_dat_or_hl
        is_macro_src[i] = src in lex_ref.macro_sources

    print(f"[Stage 0] Pre-scored {n_arts:,} pre-sealed articles in {time.monotonic() - t_art0:.2f}s.")

    # --- 2. N1 Keyword Filter Baseline on labeled validation articles ---
    t_n1 = time.monotonic()
    rel_lbl = (
        labels_df.loc[labels_df["label_name"] == "article_relevance"]
        .dropna(subset=["value"])
        .sort_values("run_time")
        .reset_index(drop=True)
    )
    folds_n1, usable_end_n1 = _build_yearly_folds(
        rel_lbl["run_time"], model_id="N1", purge_gap_trading_days=10, min_train_years=3
    )
    art_lookup_df = art_sorted.set_index("article_id", drop=False)
    n1_parts: list[pd.DataFrame] = []
    for fold in folds_n1:
        val_lbl = rel_lbl.loc[(rel_lbl["run_time"] >= fold.val_start) & (rel_lbl["run_time"] <= fold.val_end)]
        for rt_val, grp in val_lbl.groupby("run_time", sort=True):
            rt_ts = pd.Timestamp(rt_val).tz_convert("UTC")
            aids = [a for a in grp["asset_id"].astype(str).tolist() if a in art_lookup_df.index]
            if not aids:
                continue
            sub_arts = art_lookup_df.loc[aids].copy()
            sub_arts = sub_arts.loc[sub_arts["known_time"] <= rt_ts].reset_index(drop=True)
            if sub_arts.empty:
                continue
            pred_df = kw_baseline.predict(
                run_time=rt_ts,
                raw_inputs={"articles_since_last_run": sub_arts},
                fold_id=fold.fold_id,
                trained_through=fold.train_end,
            )
            if not pred_df.empty:
                n1_parts.append(pred_df)

    n1_oof = pd.concat(n1_parts, ignore_index=True)
    n1_path = BASELINES_SCORES_DIR / "N1_baseline_oof.parquet"
    _validate_and_persist_baseline_oof(n1_oof, model_id="N1", usable_end=usable_end_n1, out_path=n1_path)
    n1_scorecard = score_tracker_predictions(
        n1_oof,
        labels_df,
        model_id="N1",
        output_name="relevance",
        label_name="article_relevance",
        horizon_days=0,
    )
    oof_out["N1"] = n1_oof
    summaries["N1"] = {
        "model_id": "N1",
        "baseline_type": "KeywordFilterBaseline (rule-based comparator)",
        "upstream_scores": [],
        "output_names": ["relevance"],
        "primary_output_name": "relevance",
        "label_name": "article_relevance",
        "horizon_days": 0,
        "purge_gap_trading_days": 10,
        "usable_end": usable_end_n1.isoformat(),
        "oof_parquet": str(n1_path.relative_to(DATA_DIR.parent).as_posix()),
        "oof_rows": int(len(n1_oof)),
        "n_joined_eval": int(n1_scorecard["n_joined"]),
        "overall": n1_scorecard["overall"],
        "by_year": n1_scorecard["by_year"],
        "elapsed_sec": round(time.monotonic() - t_n1, 2),
    }
    print(
        f"[Stage 0] N1 KeywordFilterBaseline complete: oof_rows={len(n1_oof)}, "
        f"ic={n1_scorecard['overall']['spearman_ic']:.4f}, rmse={n1_scorecard['overall']['rmse']:.4f}"
    )

    # --- 3. N2 Always-Both Baseline across combined equity & crypto validation run_times ---
    t_n2 = time.monotonic()
    union_rts = pd.Series(sorted(set(spy_run_times) | set(btc_run_times)))
    folds_union, usable_end_union = _build_yearly_folds(
        union_rts, model_id="N2", purge_gap_trading_days=10, min_train_years=3
    )
    n2_parts: list[pd.DataFrame] = []
    for fold in folds_union:
        val_rts = union_rts.loc[(union_rts >= fold.val_start) & (union_rts <= fold.val_end)].tolist()
        if not val_rts:
            continue
        # Verify wiring check through AlwaysBothDeciderBaseline.predict on fold's first timestamp
        _ = n2_baseline.predict(
            run_time=val_rts[0],
            score_inputs={"N1": None},
            raw_inputs={"filtered_articles": None},
            fold_id=fold.fold_id,
            trained_through=fold.train_end,
        )
        eq_val = float(n2_baseline.config.get("trade_equities_prob", 1.0))
        cr_val = float(n2_baseline.config.get("trade_crypto_prob", 1.0))
        part_eq = pd.DataFrame(
            {
                "run_time": val_rts,
                "model_id": "N2",
                "output_name": "trade_equities_prob",
                "asset_id": n2_baseline.equities_asset_id,
                "value": eq_val,
                "missing_flag": np.int8(0),
                "fold_id": fold.fold_id,
                "trained_through": fold.train_end,
            }
        )
        part_cr = pd.DataFrame(
            {
                "run_time": val_rts,
                "model_id": "N2",
                "output_name": "trade_crypto_prob",
                "asset_id": n2_baseline.crypto_asset_id,
                "value": cr_val,
                "missing_flag": np.int8(0),
                "fold_id": fold.fold_id,
                "trained_through": fold.train_end,
            }
        )
        n2_parts.extend(
            [
                coerce_utc_timestamps(part_eq, ("run_time", "trained_through")),
                coerce_utc_timestamps(part_cr, ("run_time", "trained_through")),
            ]
        )

    n2_oof = pd.concat(n2_parts, ignore_index=True)
    n2_path = BASELINES_SCORES_DIR / "N2_baseline_oof.parquet"
    _validate_and_persist_baseline_oof(n2_oof, model_id="N2", usable_end=usable_end_union, out_path=n2_path)
    oof_out["N2"] = n2_oof

    # Classification evaluation for N2 (equities switch, crypto switch, and combined)
    n2_eq_lbl = labels_df.loc[labels_df["label_name"] == "n2_equities_switch"].rename(columns={"value": "y_true"})[
        ["run_time", "asset_id", "y_true"]
    ]
    n2_cr_lbl = labels_df.loc[labels_df["label_name"] == "n2_crypto_switch"].rename(columns={"value": "y_true"})[
        ["run_time", "asset_id", "y_true"]
    ]
    n2_eq_joined = (
        n2_oof.loc[n2_oof["output_name"] == "trade_equities_prob"]
        .rename(columns={"value": "y_pred"})
        .merge(n2_eq_lbl, on=["run_time", "asset_id"], how="inner")
    )
    n2_cr_joined = (
        n2_oof.loc[n2_oof["output_name"] == "trade_crypto_prob"]
        .rename(columns={"value": "y_pred"})
        .merge(n2_cr_lbl, on=["run_time", "asset_id"], how="inner")
    )
    n2_all_joined = pd.concat([n2_eq_joined, n2_cr_joined], ignore_index=True).sort_values("run_time")
    n2_overall = compute_metrics_bundle(n2_all_joined, task="classification")
    n2_by_year = compute_yearly_metrics(n2_all_joined, time_col="run_time", task="classification")
    n2_eq_by_year = compute_yearly_metrics(n2_eq_joined, time_col="run_time", task="classification")
    n2_cr_by_year = compute_yearly_metrics(n2_cr_joined, time_col="run_time", task="classification")

    summaries["N2"] = {
        "model_id": "N2",
        "baseline_type": "AlwaysBothDeciderBaseline (prob=1.0 for equities & crypto)",
        "upstream_scores": ["N1"],
        "output_names": ["trade_equities_prob", "trade_crypto_prob"],
        "primary_output_name": "trade_equities_prob+trade_crypto_prob",
        "label_name": "n2_equities_switch+n2_crypto_switch",
        "horizon_days": None,
        "purge_gap_trading_days": 10,
        "usable_end": usable_end_union.isoformat(),
        "oof_parquet": str(n2_path.relative_to(DATA_DIR.parent).as_posix()),
        "oof_rows": int(len(n2_oof)),
        "n_joined_eval": int(len(n2_all_joined)),
        "overall": n2_overall,
        "by_year": n2_by_year,
        "equities_switch_by_year": n2_eq_by_year,
        "crypto_switch_by_year": n2_cr_by_year,
        "elapsed_sec": round(time.monotonic() - t_n2, 2),
    }
    print(
        f"[Stage 0] N2 AlwaysBothDeciderBaseline complete: oof_rows={len(n2_oof)}, "
        f"brier={n2_overall['brier_score']:.4f}"
    )

    # --- 4. N3..N6 LexiconSentimentBaseline across pre-sealed validation years (2019..2026-06) ---
    spy_rt_ser = pd.Series(sorted(spy_run_times))
    btc_rt_ser = pd.Series(sorted(btc_run_times))
    folds_eq, usable_end_eq = _build_yearly_folds(
        spy_rt_ser, model_id="N3", purge_gap_trading_days=10, min_train_years=3
    )
    lookback_ns = int(pd.Timedelta(days=2.0).value)

    n36_specs = [
        ("N3", True, spy_rt_ser, folds_eq, usable_end_eq, "equity_risk_10d_sharpe", 10),
        ("N4", False, btc_rt_ser, folds_union, usable_end_union, "crypto_alt_rel_14d", 14),
        ("N5", True, spy_rt_ser, folds_eq, usable_end_eq, "raw_5d_return", 5),
        ("N6", False, btc_rt_ser, folds_union, usable_end_union, "raw_7d_return", 7),
    ]

    for mid, is_eq, grid_ser, m_folds, m_usable_end, lbl_name, h_days in n36_specs:
        t_m = time.monotonic()
        lex = lex_models[mid]
        out_name = WIRING_TABLE[mid].output_names[0]
        targets = resolve_model_assets(mid)
        art_key = "equity_articles" if is_eq else "crypto_articles"
        stream_mask = is_eq_stream if is_eq else is_cr_stream
        scale = (
            1.0
            if mid in ("N3", "N4")
            else float(
                lex.config.get("return_scale_n5", 0.02)
                if mid == "N5"
                else lex.config.get("return_scale_n6", 0.04)
            )
        )

        # Precompute target symbol match masks for N5/N6
        target_match_masks: dict[str, np.ndarray] = {}
        if mid in ("N5", "N6"):
            for aid in targets:
                aid_u = aid.upper()
                t_base = aid_u.split("/")[0]
                m_arr = np.fromiter(
                    (
                        (aid_u in art_syms[i]) or (t_base in art_syms[i]) or bool(is_macro_src[i])
                        for i in range(n_arts)
                    ),
                    dtype=bool,
                    count=n_arts,
                )
                target_match_masks[aid] = m_arr

        # Equivalence self-test on 2 validation timestamps against LexiconSentimentBaseline.predict
        check_fold = m_folds[-1]
        check_rts = grid_ser.loc[(grid_ser >= check_fold.val_start) & (grid_ser <= check_fold.val_end)].tolist()[:2]
        for crt in check_rts:
            crt_ns = int(crt.value)
            lo = int(np.searchsorted(art_kn_ns, crt_ns - lookback_ns, side="left"))
            hi = int(np.searchsorted(art_kn_ns, crt_ns, side="right"))
            idx_win = np.arange(lo, hi)[stream_mask[lo:hi]]
            win_df = art_sorted.iloc[idx_win].reset_index(drop=True)
            n1_w_map = {art_ids[int(k)]: float(art_n1_score[int(k)]) for k in idx_win}
            ref_pred = lex.predict(
                run_time=crt,
                score_inputs={"N1": n1_w_map, "N2": {"trade_equities_prob": 1.0, "trade_crypto_prob": 1.0}},
                raw_inputs={art_key: win_df},
                fold_id=check_fold.fold_id,
                trained_through=check_fold.train_end,
            )
            # Fast calculation
            valid_w = art_has_text[idx_win] & (art_n1_score[idx_win] > 0.0)
            if np.any(valid_w):
                w_sub = art_n1_score[idx_win][valid_w]
                s_sub = art_lex_sent[idx_win][valid_w]
                mkt_sent = float(np.clip(np.sum(w_sub * s_sub) / np.sum(w_sub), -1.0, 1.0))
                mkt_miss = 0
            else:
                mkt_sent, mkt_miss = 0.0, 1
            if mid in ("N3", "N4"):
                np.testing.assert_allclose([mkt_sent], ref_pred["value"].to_numpy(), rtol=1e-12, atol=1e-12)
                assert int(ref_pred["missing_flag"].iloc[0]) == mkt_miss
            else:
                fast_vals: list[float] = []
                for aid in targets:
                    sub_m = valid_w & target_match_masks[aid][idx_win]
                    if np.any(sub_m):
                        ws = art_n1_score[idx_win][sub_m]
                        ss = art_lex_sent[idx_win][sub_m]
                        sv = float(np.clip(np.sum(ws * ss) / np.sum(ws), -1.0, 1.0)) * scale
                    elif target_match_masks[aid][idx_win].any():
                        sv = 0.0
                    else:
                        sv = mkt_sent * scale
                    fast_vals.append(sv)
                np.testing.assert_allclose(fast_vals, ref_pred["value"].to_numpy(), rtol=1e-12, atol=1e-12)

        parts_m: list[pd.DataFrame] = []
        for fold in m_folds:
            val_rts = grid_ser.loc[(grid_ser >= fold.val_start) & (grid_ser <= fold.val_end)].tolist()
            if not val_rts:
                continue
            rows_m: list[dict[str, Any]] = []
            for rt in val_rts:
                rt_ns = int(rt.value)
                lo = int(np.searchsorted(art_kn_ns, rt_ns - lookback_ns, side="left"))
                hi = int(np.searchsorted(art_kn_ns, rt_ns, side="right"))
                idx_win = np.arange(lo, hi)[stream_mask[lo:hi]]
                valid_w = art_has_text[idx_win] & (art_n1_score[idx_win] > 0.0)
                if np.any(valid_w):
                    w_sub = art_n1_score[idx_win][valid_w]
                    s_sub = art_lex_sent[idx_win][valid_w]
                    mkt_sent = float(np.clip(np.sum(w_sub * s_sub) / np.sum(w_sub), -1.0, 1.0))
                    mkt_miss = 0
                else:
                    mkt_sent, mkt_miss = 0.0, 1

                if mid in ("N3", "N4"):
                    rows_m.append(
                        {
                            "run_time": rt,
                            "model_id": mid,
                            "output_name": out_name,
                            "asset_id": targets[0],
                            "value": mkt_sent,
                            "missing_flag": mkt_miss,
                            "fold_id": fold.fold_id,
                            "trained_through": fold.train_end,
                        }
                    )
                else:
                    for aid in targets:
                        t_mask = target_match_masks[aid][idx_win]
                        if np.any(t_mask):
                            sub_valid = valid_w & t_mask
                            if np.any(sub_valid):
                                ws = art_n1_score[idx_win][sub_valid]
                                ss = art_lex_sent[idx_win][sub_valid]
                                sent_val = float(np.clip(np.sum(ws * ss) / np.sum(ws), -1.0, 1.0))
                                miss_val = 0
                            else:
                                sent_val, miss_val = 0.0, 1
                        else:
                            sent_val, miss_val = mkt_sent, mkt_miss
                        rows_m.append(
                            {
                                "run_time": rt,
                                "model_id": mid,
                                "output_name": out_name,
                                "asset_id": aid,
                                "value": float(sent_val * scale),
                                "missing_flag": miss_val,
                                "fold_id": fold.fold_id,
                                "trained_through": fold.train_end,
                            }
                        )
            parts_m.append(coerce_utc_timestamps(pd.DataFrame(rows_m), ("run_time", "trained_through")))

        oof_m = pd.concat(parts_m, ignore_index=True)
        out_p = BASELINES_SCORES_DIR / f"{mid}_baseline_oof.parquet"
        _validate_and_persist_baseline_oof(oof_m, model_id=mid, usable_end=m_usable_end, out_path=out_p)
        sc_m = score_tracker_predictions(
            oof_m,
            labels_df,
            model_id=mid,
            output_name=out_name,
            label_name=lbl_name,
            horizon_days=h_days,
            include_missing_flagged=False,
        )
        oof_out[mid] = oof_m
        elapsed_m = round(time.monotonic() - t_m, 2)
        print(
            f"[Stage 0] {mid} LexiconSentimentBaseline complete in {elapsed_m:.1f}s: "
            f"oof_rows={len(oof_m)}, non_missing_joined={sc_m['n_joined']}, "
            f"ic={sc_m['overall']['spearman_ic']:.4f}, rmse={sc_m['overall']['rmse']:.4f}"
        )
        summaries[mid] = {
            "model_id": mid,
            "baseline_type": "LexiconSentimentBaseline (N1-weighted rule-based comparator)",
            "upstream_scores": ["N1", "N2"],
            "output_names": [out_name],
            "primary_output_name": out_name,
            "label_name": lbl_name,
            "horizon_days": h_days,
            "purge_gap_trading_days": 10,
            "usable_end": m_usable_end.isoformat(),
            "oof_parquet": str(out_p.relative_to(DATA_DIR.parent).as_posix()),
            "oof_rows": int(len(oof_m)),
            "n_joined_eval": int(sc_m["n_joined"]),
            "overall": sc_m["overall"],
            "by_year": sc_m["by_year"],
            "elapsed_sec": elapsed_m,
        }

    return oof_out, summaries


def run_f1_momentum_baseline(
    series_daily_close: pd.DataFrame,
    membership_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    spy_run_times: Sequence[pd.Timestamp],
    btc_run_times: Sequence[pd.Timestamp],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Generate deterministic 20-day PIT momentum ranker baseline OOF scores for F1."""
    t0 = time.monotonic()
    enforce_cpu_when_locked("cpu")
    mom_baseline = MomentumRankerBaseline()
    lookback = int(mom_baseline.lookback_days)
    min_obs = int(mom_baseline.min_obs)

    assets_cfg = load_assets_universe()
    core_crypto = [str(c) for c in assets_cfg["crypto_core"]]
    all_crypto_set = set(core_crypto) | {str(c) for c in assets_cfg["crypto_alts_candidates"]}

    # Pre-index first-published close_1d arrays per asset (matches MomentumRankerBaseline verbatim)
    dedup = (
        series_daily_close.sort_values(["asset_id", "event_time", "known_time", "source", "value"])
        .drop_duplicates(subset=["asset_id", "event_time"], keep="first")
        .sort_values(["asset_id", "event_time"])
    )
    close_index: dict[str, tuple[np.ndarray, np.ndarray, bool]] = {}
    for aid, grp in dedup.groupby("asset_id", sort=False):
        vals = pd.to_numeric(grp["value"], errors="coerce").to_numpy(dtype=np.float64)
        kn = _ts_to_ns(grp["known_time"])
        ok = np.isfinite(vals) & (vals > 0.0)
        vals = vals[ok]
        kn = kn[ok]
        if vals.size > 0:
            mono = bool(kn.size <= 1 or np.all(kn[1:] >= kn[:-1]))
            close_index[str(aid)] = (kn, vals, mono)

    def _fast_ret20(aid: str, rt_ns: int) -> float:
        entry = close_index.get(aid)
        if entry is None:
            return float("nan")
        kn, vals, mono = entry
        if mono:
            end = int(np.searchsorted(kn, rt_ns, side="right"))
            if end < min_obs:
                return float("nan")
            step = min(lookback, end - 1)
            ret = float(vals[end - 1] / vals[end - 1 - step] - 1.0)
            return ret if np.isfinite(ret) else float("nan")
        sub = vals[kn <= rt_ns]
        if sub.size < min_obs:
            return float("nan")
        step = min(lookback, sub.size - 1)
        ret = float(sub[-1] / sub[-1 - step] - 1.0)
        return ret if np.isfinite(ret) else float("nan")

    # Pre-index membership intervals for fast PIT S&P 500 lookup (WHERE known_time <= run_time)
    mem_kn_ns = _ts_to_ns(membership_df["known_time"])
    mem_start_ns = _ts_to_ns(membership_df["start_date_utc"])
    has_end = membership_df["end_date_utc"].notna().to_numpy()
    end_filled = membership_df["end_date_utc"].fillna(pd.Timestamp("2099-01-01T00:00:00Z"))
    mem_end_ns = _ts_to_ns(end_filled)
    mem_syms = membership_df["symbol"].astype(str).to_numpy()

    def _fast_pit_members(rt_ns: int) -> list[str]:
        active = (mem_kn_ns <= rt_ns) & (mem_start_ns <= rt_ns) & ((~has_end) | (rt_ns <= mem_end_ns))
        return sorted(set(mem_syms[active].tolist()))

    # Verify exact equivalence against filter_pit_sp500_members and MomentumRankerBaseline.predict
    spy_rt_set = set(spy_run_times)
    union_rts = pd.Series(sorted(spy_rt_set | set(btc_run_times)))
    folds_f1, usable_end_f1 = _build_yearly_folds(
        union_rts, model_id="F1", purge_gap_trading_days=10, min_train_years=3
    )

    sample_eq_rt = [rt for rt in spy_run_times if rt >= folds_f1[0].val_start][10]
    ref_members, _ = filter_pit_sp500_members(sample_eq_rt, membership_df)
    fast_members = _fast_pit_members(int(sample_eq_rt.value))
    if fast_members != sorted(ref_members):
        raise AssertionError("Fast PIT membership lookup differed from filter_pit_sp500_members.")

    sample_cands = fast_members[:25] + core_crypto
    s_slice = series_daily_close.loc[
        series_daily_close["asset_id"].isin(sample_cands) & (series_daily_close["known_time"] <= sample_eq_rt)
    ]
    ref_f1_pred = mom_baseline.predict(
        run_time=sample_eq_rt,
        raw_inputs={"asset_features": s_slice},
        score_inputs={"N2": {"trade_equities_prob": 1.0, "trade_crypto_prob": 1.0}},
        candidate_assets=sample_cands,
        fold_id=folds_f1[0].fold_id,
        trained_through=folds_f1[0].train_end,
    )
    fast_map = {a: _fast_ret20(a, int(sample_eq_rt.value)) for a in sample_cands}
    fast_f1_pred = mom_baseline.predict(
        run_time=sample_eq_rt,
        raw_inputs={"asset_features": fast_map},
        score_inputs={"N2": {"trade_equities_prob": 1.0, "trade_crypto_prob": 1.0}},
        candidate_assets=sample_cands,
        fold_id=folds_f1[0].fold_id,
        trained_through=folds_f1[0].train_end,
    )
    np.testing.assert_allclose(
        fast_f1_pred["value"].to_numpy(),
        ref_f1_pred["value"].to_numpy(),
        rtol=1e-12,
        atol=1e-12,
    )
    assert (fast_f1_pred["missing_flag"].to_numpy() == ref_f1_pred["missing_flag"].to_numpy()).all()

    f1_parts: list[pd.DataFrame] = []
    for fold in folds_f1:
        val_rts = union_rts.loc[(union_rts >= fold.val_start) & (union_rts <= fold.val_end)].tolist()
        if not val_rts:
            continue
        rows_fold: list[dict[str, Any]] = []
        for rt in val_rts:
            rt_ns = int(rt.value)
            if rt in spy_rt_set:
                cands = _fast_pit_members(rt_ns) + core_crypto
            else:
                cands = list(core_crypto)
            seen: set[str] = set()
            for aid in cands:
                if aid in seen:
                    continue
                seen.add(aid)
                val = _fast_ret20(aid, rt_ns)
                if np.isfinite(val):
                    out_v, miss = float(val), 0
                else:
                    out_v, miss = 0.0, 1
                rows_fold.append(
                    {
                        "run_time": rt,
                        "model_id": "F1",
                        "output_name": "rank_score",
                        "asset_id": aid,
                        "value": out_v,
                        "missing_flag": miss,
                        "fold_id": fold.fold_id,
                        "trained_through": fold.train_end,
                    }
                )
        f1_parts.append(coerce_utc_timestamps(pd.DataFrame(rows_fold), ("run_time", "trained_through")))

    f1_oof = pd.concat(f1_parts, ignore_index=True)
    f1_path = BASELINES_SCORES_DIR / "F1_baseline_oof.parquet"
    _validate_and_persist_baseline_oof(f1_oof, model_id="F1", usable_end=usable_end_f1, out_path=f1_path)

    # Evaluate F1 against scaled_5d_return (PIT S&P 500 equities) + scaled_7d_return (core crypto)
    is_cr_lbl = labels_df["asset_id"].astype(str).isin(all_crypto_set) | labels_df["asset_id"].astype(
        str
    ).str.endswith("/USD")
    f1_lbl = labels_df.loc[
        ((~is_cr_lbl) & (labels_df["label_name"] == "scaled_5d_return"))
        | (is_cr_lbl & (labels_df["label_name"] == "scaled_7d_return"))
    ].dropna(subset=["value"])[["run_time", "asset_id", "value"]].rename(columns={"value": "y_true"})

    f1_valid = f1_oof.loc[f1_oof["missing_flag"] == 0].rename(columns={"value": "y_pred"})
    joined = f1_valid.merge(f1_lbl, on=["run_time", "asset_id"], how="inner").sort_values(
        ["run_time", "asset_id"]
    )
    overall = compute_metrics_bundle(joined, k=10, horizon_days=5)
    by_year = compute_yearly_metrics(joined, time_col="run_time", k=10, horizon_days=5)

    # Also compute LightGBM-style 5-grade NDCG@5 per year so Stage 4 F1 trainer has both NDCG@10 and NDCG@5
    joined["_year"] = joined["run_time"].dt.year.astype(int)
    ndcg5_by_year: dict[int, dict[str, float]] = {}
    for yr, grp_yr in joined.groupby("_year", sort=True):
        grp_sizes = grp_yr.groupby("run_time", sort=True).size().to_numpy(dtype=np.int32)
        y_c = grp_yr["y_true"].to_numpy(dtype=np.float64)
        y_p = grp_yr["y_pred"].to_numpy(dtype=np.float64)
        y_rel = returns_to_relevance_grades(y_c, grp_sizes, n_levels=5)
        ndcg5_by_year[int(yr)] = compute_ranking_metrics(y_c, y_p, grp_sizes, y_rel=y_rel, n_levels=5, k=5)

    elapsed = round(time.monotonic() - t0, 2)
    print(
        f"[Stage 0] F1 MomentumRankerBaseline complete in {elapsed:.1f}s: "
        f"oof_rows={len(f1_oof):,}, joined={len(joined):,}, "
        f"mean_run_ic={overall['mean_run_ic']:.4f}, mean_ndcg@10={overall['mean_ndcg_at_k']:.4f}"
    )
    return f1_oof, {
        "model_id": "F1",
        "baseline_type": "MomentumRankerBaseline (20-day PIT return across PIT S&P 500 + core crypto)",
        "upstream_scores": list(WIRING_TABLE["F1"].upstream_scores),
        "output_names": ["rank_score"],
        "primary_output_name": "rank_score",
        "label_name": "scaled_5d_return (equities) + scaled_7d_return (crypto)",
        "horizon_days": 5,
        "purge_gap_trading_days": 10,
        "usable_end": usable_end_f1.isoformat(),
        "oof_parquet": str(f1_path.relative_to(DATA_DIR.parent).as_posix()),
        "oof_rows": int(len(f1_oof)),
        "n_joined_eval": int(len(joined)),
        "overall": overall,
        "by_year": by_year,
        "lgbm_grade_ranking_by_year": ndcg5_by_year,
        "elapsed_sec": elapsed,
    }


# ---------------------------------------------------------------------------
# Report Generation (JSON + Markdown)
# ---------------------------------------------------------------------------


def _fmt_num(val: Any, digits: int = 4) -> str:
    if val is None:
        return "—"
    if isinstance(val, bool):
        return "YES" if val else "no"
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return str(val)
    if not math.isfinite(fv):
        return "—"
    return f"{fv:.{digits}f}"


def write_stage0_reports(payload: Mapping[str, Any]) -> tuple[Path, Path]:
    """Write ``reports/W3_stage0_baselines.json`` and ``reports/W3_stage0_baselines.md``."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    safe_payload = _json_safe(payload)
    REPORT_JSON_PATH.write_text(json.dumps(safe_payload, indent=2), encoding="utf-8")

    models: Mapping[str, Any] = payload["models"]
    lines: list[str] = [
        "# Wave 3 — Stage 0 CPU CatBoost & Benchmark Baselines Report",
        "",
        f"- **Executed UTC:** `{payload['executed_utc']}`",
        f"- **Total Wall Time:** `{payload['elapsed_sec']:.2f}s`",
        f"- **Compute Device:** `CPU only` (`CUDA_VISIBLE_DEVICES=\"{os.environ.get('CUDA_VISIBLE_DEVICES', '')}\"`)",
        f"- **Data Gate Signed By:** `{payload['data_gate']['signed_by']}` on `{payload['data_gate']['signed_date']}` (`{payload['data_gate']['approved_mode']}`)",
        f"- **Sealed Holdout Lock:** `SEALED_START = {SEALED_START_STR}` (`0` rows read, trained, or scored `>= {SEALED_START_STR}`)",
        "",
        "## 1. Overall OOF Baseline Scorecard (`2019 .. 2026-06` Pre-Sealed Validation)",
        "",
        "| Model | Baseline Comparator | OOF Rows | Eval Rows | Spearman IC | Mean Run IC | RMSE | MAE | Dir Acc | Brier | Mean NDCG@10 | Leak Alarm | Parquet |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | --- |",
    ]

    ordered_ids = ("P1", "P2", "P3", "P4", "P5", "X1", "X4", "N1", "N2", "N3", "N4", "N5", "N6", "F1")
    for mid in ordered_ids:
        if mid not in models:
            continue
        info = models[mid]
        ov = info["overall"]
        lines.append(
            f"| `{mid}` | {info['baseline_type']} | {info['oof_rows']:,} | {info['n_joined_eval']:,} | "
            f"{_fmt_num(ov.get('spearman_ic'))} | {_fmt_num(ov.get('mean_run_ic'))} | "
            f"{_fmt_num(ov.get('rmse'))} | {_fmt_num(ov.get('mae'))} | "
            f"{_fmt_num(ov.get('direction_accuracy'))} | {_fmt_num(ov.get('brier_score'))} | "
            f"{_fmt_num(ov.get('mean_ndcg_at_k'))} | {_fmt_num(ov.get('leak_alarm'))} | "
            f"`{info['oof_parquet']}` |"
        )

    lines.extend(
        [
            "",
            "## 2. Per-Year Validation Metrics (`When to keep a model` Reference Tables)",
            "",
        ]
    )

    for mid in ordered_ids:
        if mid not in models:
            continue
        info = models[mid]
        lines.extend(
            [
                f"### `{mid}` — {info['baseline_type']}",
                f"- **Primary Output / Label:** `{info['primary_output_name']}` vs `{info['label_name']}` "
                f"(purge gap = `{info['purge_gap_trading_days']}` XNYS sessions, usable_end = `{info['usable_end']}`)",
            ]
        )
        if "checkpoint_dir" in info:
            lines.append(f"- **Final Pre-Sealed Checkpoint:** `{info['checkpoint_dir']}`")
        lines.extend(
            [
                "",
                "| Year | Samples | Spearman IC | Mean Run IC | RMSE | MAE | Dir Acc | Brier | Mean NDCG@10 | Leak Alarm |",
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
            ]
        )
        by_yr = info.get("by_year", {})
        for yr in sorted(int(y) for y in by_yr):
            ym = by_yr[yr] if yr in by_yr else by_yr[str(yr)]
            lines.append(
                f"| {yr} | {int(ym.get('n_samples', 0)):,} | {_fmt_num(ym.get('spearman_ic'))} | "
                f"{_fmt_num(ym.get('mean_run_ic'))} | {_fmt_num(ym.get('rmse'))} | "
                f"{_fmt_num(ym.get('mae'))} | {_fmt_num(ym.get('direction_accuracy'))} | "
                f"{_fmt_num(ym.get('brier_score'))} | {_fmt_num(ym.get('mean_ndcg_at_k'))} | "
                f"{_fmt_num(ym.get('leak_alarm'))} |"
            )
        lines.append("")

    lines.extend(
        [
            "## 3. Integrity, Causality & Known Gaps",
            "",
            "- **Strict CPU Execution:** `os.environ[\"CUDA_VISIBLE_DEVICES\"] = \"\"` set prior to all imports; CatBoost configured with `task_type=\"CPU\"`, `thread_count=1`, `allow_writing_files=False`. Neither GPU (`cuda:0`, `cuda:1`) was queried or allocated.",
            f"- **Strict Sealed Period Lock:** All five DuckDB Parquet loaders pushed `< '{SEALED_START_STR}'` directly into SQL predicates, and every emitted OOF score table passed `run_time <= usable_end < {SEALED_START_STR}` and `trained_through < {SEALED_START_STR}` plus exact XNYS session purge-gap verification (`>= 10` sessions, `>= 20` sessions for `X1`).",
            "- **Exact Feature Equivalence Self-Tests:** Fast pre-indexed NumPy extractors passed `np.testing.assert_allclose` equivalence checks against `src/baselines/catboost_trackers.py::featurize_tracker_inputs`, `src/models/x1/dataset.py::raw_inputs_to_x1_features`, `src/baselines/benchmarks.py::LexiconSentimentBaseline.predict`, `src/baselines/benchmarks.py::MomentumRankerBaseline.predict`, and `src/features/asset_features.py::filter_pit_sp500_members`.",
            "- **Known Gaps:**",
            "  1. `CN` and `TW` lack public first-published historical GDP vintage archives in D9 (`reports/D9.md`); `X4_baseline_oof.parquet` emits all 10 economies per `WIRING_TABLE[\"X4\"]` with `missing_flag=1` on `CN` and `TW`, while year-by-year evaluation covers the 8 first-published economies (`CA, DE, EU, IN, JP, KR, UK, US`).",
            "  2. Pre-2026-04-29 news coverage consists of SEC EDGAR Form 8-K filings, GDELT macro headlines, and Fed FOMC statements (`reports/data_gate.json`); days without crypto-tagged headlines in the trailing 2-day lookback emit `missing_flag=1` in `N4`/`N6` lexicon baselines as designed.",
            "  3. `contracts/folds.py::ExpandingWalkForwardSplitter.check_sealed_access` (frozen under `contracts-v1`) computes `min(sealed_start, ser.max() - 183d)`, which is unconditionally `<= ser.max()` when passed already-pre-sealed timestamps without the dataset's `2026-12-28T00:00:00Z` upper bound; Stage 0 therefore enforces both `validate_oof_scores(..., enforce_oof_gap=True, allow_live=False, require_unique_keys=True)` and explicit `run_time <= usable_end < 2026-06-28T00:00:00Z` + `trained_through < 2026-06-28T00:00:00Z` assertions without modifying `contracts/`.",
            "",
        ]
    )

    REPORT_MD_PATH.write_text("\n".join(lines), encoding="utf-8")
    return REPORT_JSON_PATH, REPORT_MD_PATH


def run_wave3_stage0_baselines(*, reuse_completed: bool = True) -> dict[str, Any]:
    """Entry point for Wave 3 Stage 0 CPU CatBoost & Benchmark Baselines."""
    gate = require_data_gate()
    enforce_cpu_when_locked("cpu")
    t_start = time.monotonic()

    BASELINES_SCORES_DIR.mkdir(parents=True, exist_ok=True)
    WAVE3_BASELINES_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    p1_cfg = load_tracker_baseline_config("P1")
    ref = p1_cfg["reference_assets"]
    needed_core_fields = sorted(
        set(ALL_CANDLE_FIELDS)
        | set(ref["rate_fields"])
        | set(X4_DAILY_SERIES)
        | set(X4_MONTHLY_SERIES)
        | set(X4_QUARTERLY_SERIES)
        | {
            str(ref["foreign_rate_field"]),
            str(ref["volume_field"]),
            str(ref["earnings_field"]),
            str(ref["global_liquidity_field"]),
            "dxy",
            "move_index",
            "crypto_etf_net_flow",
            "us_cpi_yoy",
            "us_unemployment",
            "foreign_cb_rate",
            "foreign_cb_sentiment",
            "policy_rate",
            "gdp_first_pub",
            "us_gdp_qoq",
        }
    )

    print("[Stage 0] Indexing strictly pre-sealed series_core (< 2026-06-28T00:00:00Z) in low-memory mode...")
    t_idx = time.monotonic()
    series_core_sub, n_series_core_total = _load_presealed_tracker_and_macro_series(needed_core_fields)
    n_series_core_used = int(len(series_core_sub))
    store = FastPITSeriesStore(series_core_sub)
    del series_core_sub
    gc.collect()
    print(
        f"[Stage 0] FastPITSeriesStore indexed {n_series_core_used:,} / {n_series_core_total:,} "
        f"pre-sealed series_core rows in {time.monotonic() - t_idx:.2f}s (DataFrame freed)."
    )

    n_labels_total = _count_presealed_labels_total()
    core_tracker_assets = sorted(
        {
            str(ref["sp500"]),
            *ref["intl_etfs"],
            *ref["crypto_core"],
            *ref["commodities"],
            *ref["fat_caps"],
        }
    )
    tracker_labels = _load_presealed_labels_subset(
        label_names=["scaled_5d_return", "scaled_7d_return", "scaled_5d_excess_return", "scaled_20d_return"],
        asset_ids=core_tracker_assets,
    )
    spy_rts = sorted(
        pd.DatetimeIndex(
            tracker_labels.loc[
                (tracker_labels["asset_id"] == "SPY") & (tracker_labels["label_name"] == "scaled_5d_return"),
                "run_time",
            ].unique()
        )
    )
    btc_rts = sorted(
        pd.DatetimeIndex(
            tracker_labels.loc[
                (tracker_labels["asset_id"] == "BTC/USD") & (tracker_labels["label_name"] == "scaled_7d_return"),
                "run_time",
            ].unique()
        )
    )

    # 1. Trackers P1 -> P2 -> P3 -> P4 -> P5
    _, tracker_summaries = run_catboost_trackers_stage0(
        store, tracker_labels, reuse_completed=reuse_completed
    )

    # 2. Macro baselines X1 (CatBoost, 20d purge) & X4 (Ridge/AR-Mean, 10d purge)
    _, x1_summary = run_x1_catboost_baseline(store, tracker_labels)
    _, x4_summary = run_x4_ridge_baseline(store, spy_rts)
    del store, tracker_labels
    gc.collect()

    # 3. Rule-based news benchmark comparators N1..N6
    articles = _load_presealed_articles()
    n_articles = int(len(articles))
    news_labels = _load_presealed_labels_subset(
        label_names=[
            "article_relevance",
            "n2_equities_switch",
            "n2_crypto_switch",
            "equity_risk_10d_sharpe",
            "crypto_alt_rel_14d",
            "raw_5d_return",
            "raw_7d_return",
        ]
    )
    _, news_summaries = run_news_benchmark_baselines(articles, news_labels, spy_rts, btc_rts)
    del articles, news_labels
    gc.collect()

    # 4. F1 20-day PIT S&P 500 + core crypto momentum ranker baseline
    series_daily_close, membership = _load_presealed_daily_close_and_membership()
    n_series_daily_close = int(len(series_daily_close))
    n_membership = int(len(membership))
    f1_labels = _load_presealed_labels_subset(label_names=["scaled_5d_return", "scaled_7d_return"])
    _, f1_summary = run_f1_momentum_baseline(series_daily_close, membership, f1_labels, spy_rts, btc_rts)
    del series_daily_close, membership, f1_labels
    gc.collect()

    all_models: dict[str, Any] = {
        **tracker_summaries,
        "X1": x1_summary,
        "X4": x4_summary,
        **news_summaries,
        "F1": f1_summary,
    }

    any_leak_alarm = any(bool(m["overall"].get("leak_alarm", False)) for m in all_models.values())
    payload: dict[str, Any] = {
        "stage": "Wave 3 Stage 0 — CPU CatBoost & Benchmark Baselines",
        "executed_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "sealed_start_utc": SEALED_START_STR,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "data_gate": {
            "signed_by": gate.get("signed_by"),
            "signed_date": gate.get("signed_date"),
            "approved_mode": gate.get("approved_mode"),
        },
        "presealed_row_counts": {
            "series_core": n_series_core_total,
            "series_core_indexed_fields": n_series_core_used,
            "series_daily_close": n_series_daily_close,
            "articles": n_articles,
            "labels": n_labels_total,
            "membership_intervals": n_membership,
        },
        "baselines_config_snapshot": load_baselines_config(),
        "any_leak_alarm": any_leak_alarm,
        "elapsed_sec": round(time.monotonic() - t_start, 2),
        "models": all_models,
    }

    json_p, md_p = write_stage0_reports(payload)
    print(f"[Stage 0] Reports written to {json_p} and {md_p} (total={payload['elapsed_sec']:.2f}s).")
    return payload


if __name__ == "__main__":
    run_wave3_stage0_baselines()
