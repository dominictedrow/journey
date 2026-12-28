"""Strictly causal macro, sentiment, foreign-rate, and GDP feature builder.

Rules enforced:
- Uses ``first_published_only=True`` by default (PLAN.md Rule 3: initial macro
  releases only, never later revisions).
- Every observation obeys ``known_time <= run_time`` strictly (filtered BEFORE
  vintage deduplication so future rows can never alter earlier timestamps).
- Zero ``bfill()`` anywhere; causal changes and rolling z-scores require sufficient
  past distinct observations or emit ``NaN``.
- Foreign GDP defaults to ``gdp_first_pub`` (8/10 economies in D9); revised/unvintage
  ``gdp_qoq`` (used by D9 only for CN/TW fallback) is excluded unless explicitly opted in.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from numpy.lib.stride_tricks import sliding_window_view

from contracts.asof import asof_join_series, filter_pit
from contracts.validators import validate_series
from src.features.asset_features import _normalize_run_times, _ts_to_ns_array
from src.paths import CONFIGS_DIR

DEFAULT_ASSETS_CONFIG_PATH = CONFIGS_DIR / "assets.yaml"

# Union of frozen assets.yaml macro_series_fields and actual D7/D8/D10 clean Parquet field names
EXTRA_CLEAN_MACRO_FIELDS: tuple[str, ...] = (
    "us_broad_dollar",
    "us_cpi_index",
    "us_fed_assets",
    "us_m2",
    "us_housing_starts",
    "us_gdp_nominal",
    "fomc_statement_flag",
)

_NS_PER_DAY = 86_400_000_000_000.0


def _load_assets_yaml(path: Path | str | None = None) -> dict[str, Any]:
    cfg_path = Path(path) if path is not None else DEFAULT_ASSETS_CONFIG_PATH
    return yaml.safe_load(cfg_path.read_text(encoding="utf-8"))


def get_default_macro_fields(assets_cfg: dict[str, Any] | None = None) -> tuple[str, ...]:
    acfg = assets_cfg if assets_cfg is not None else _load_assets_yaml()
    base = [str(f) for f in acfg.get("macro_series_fields", [])]
    seen: set[str] = set()
    ordered: list[str] = []
    for name in (*base, *EXTRA_CLEAN_MACRO_FIELDS):
        if name not in seen:
            seen.add(name)
            ordered.append(name)
    return tuple(ordered)


def get_default_gdp_economies(assets_cfg: dict[str, Any] | None = None) -> tuple[str, ...]:
    acfg = assets_cfg if assets_cfg is not None else _load_assets_yaml()
    return tuple(str(e) for e in acfg.get("gdp_economies", []))


def _build_macro_specs(
    *,
    macro_fields: Sequence[str] | None = None,
    economies: Sequence[str] | None = None,
    include_unrevised_gdp_qoq: bool = False,
    assets_cfg: dict[str, Any] | None = None,
) -> list[tuple[str, str, str]]:
    """Return deterministic list of ``(asset_id, field, output_base_name)`` tuples."""
    mfields = tuple(macro_fields) if macro_fields is not None else get_default_macro_fields(assets_cfg)
    econs = tuple(economies) if economies is not None else get_default_gdp_economies(assets_cfg)
    specs: list[tuple[str, str, str]] = []
    for fld in mfields:
        specs.append(("MACRO", str(fld), f"macro_{fld}"))
    for econ in econs:
        e = str(econ)
        specs.append((e, "policy_rate", f"macro_policy_rate_{e}"))
        specs.append((e, "gdp_first_pub", f"macro_gdp_first_pub_{e}"))
        if include_unrevised_gdp_qoq:
            specs.append((e, "gdp_qoq", f"macro_gdp_qoq_{e}"))
    return specs


def macro_feature_names(
    *,
    macro_fields: Sequence[str] | None = None,
    economies: Sequence[str] | None = None,
    include_unrevised_gdp_qoq: bool = False,
    include_age_days: bool = False,
    assets_cfg: dict[str, Any] | None = None,
) -> tuple[str, ...]:
    """Ordered output feature column names (excluding ``run_time``) for ``build_macro_features``."""
    specs = _build_macro_specs(
        macro_fields=macro_fields,
        economies=economies,
        include_unrevised_gdp_qoq=include_unrevised_gdp_qoq,
        assets_cfg=assets_cfg,
    )
    names: list[str] = []
    for _, _, base in specs:
        names.extend((base, f"{base}_chg_1", f"{base}_zscore"))
        if include_age_days:
            names.append(f"{base}_age_days")
    names.append("macro_yield_spread_10y_2y")
    return tuple(names)


def join_macro_panel_asof(
    series_df: pd.DataFrame,
    run_times: pd.Series | pd.DatetimeIndex | Sequence[pd.Timestamp | str],
    *,
    macro_fields: Sequence[str] | None = None,
    economies: Sequence[str] | None = None,
    include_unrevised_gdp_qoq: bool = False,
    first_published_only: bool = True,
    max_staleness: pd.Timedelta | None = None,
    reject_future_rows: bool = False,
    assets_cfg: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """DuckDB-backed PIT level join via ``contracts.asof.asof_join_series``."""
    rt_idx = _normalize_run_times(run_times)
    specs = _build_macro_specs(
        macro_fields=macro_fields,
        economies=economies,
        include_unrevised_gdp_qoq=include_unrevised_gdp_qoq,
        assets_cfg=assets_cfg,
    )
    col_names = [base for _, _, base in specs]
    if rt_idx.empty or not specs:
        empty = pd.DataFrame(columns=["run_time", *col_names])
        empty["run_time"] = pd.Series(dtype="datetime64[ns, UTC]")
        return empty

    n_rt = len(rt_idx)
    q_parts = [
        pd.DataFrame(
            {
                "asset_id": np.full(n_rt, aid, dtype=object),
                "field": np.full(n_rt, fld, dtype=object),
                "run_time": rt_idx,
                "_col_name": np.full(n_rt, base, dtype=object),
            }
        )
        for aid, fld, base in specs
    ]
    queries = pd.concat(q_parts, ignore_index=True)

    target_assets = {aid for aid, _, _ in specs}
    target_fields = {fld for _, fld, _ in specs}
    if series_df.empty:
        sub = series_df.copy()
    else:
        sub = series_df.loc[
            series_df["asset_id"].isin(target_assets) & series_df["field"].isin(target_fields)
        ].copy()

    joined = asof_join_series(
        queries,
        sub,
        max_staleness=max_staleness,
        reject_future_rows=reject_future_rows,
        first_published_only=first_published_only,
    )
    pivoted = joined.pivot(index="run_time", columns="_col_name", values="value")
    pivoted = pivoted.reindex(index=rt_idx, columns=col_names)
    pivoted.index.name = "run_time"
    out = pivoted.reset_index()
    for c in col_names:
        out[c] = pd.to_numeric(out[c], errors="coerce").astype("float64")
    return out


def _causal_zscore_last(values: np.ndarray, window: int, min_periods: int) -> float:
    tail = values[-window:]
    tail = tail[np.isfinite(tail)]
    if tail.size < min_periods:
        return float("nan")
    last = float(values[-1])
    if not np.isfinite(last):
        return float("nan")
    sd = float(np.std(tail, ddof=0))
    if not np.isfinite(sd) or sd < 1e-12:
        return 0.0
    return float((last - np.mean(tail)) / sd)


def _compute_single_macro_fast(
    vals: np.ndarray,
    known_ns: np.ndarray,
    run_ns: np.ndarray,
    *,
    zscore_window: int,
    zscore_min_periods: int,
    include_age_days: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """O(N) strictly causal macro level, 1-obs change, and rolling z-score."""
    n_rt = run_ns.size
    lvl_out = np.full(n_rt, np.nan, dtype=np.float64)
    chg_out = np.full(n_rt, np.nan, dtype=np.float64)
    z_out = np.full(n_rt, np.nan, dtype=np.float64)
    age_out = np.full(n_rt, np.nan, dtype=np.float64) if include_age_days else None

    n = vals.size
    if n == 0 or n_rt == 0:
        return lvl_out, chg_out, z_out, age_out

    idx = np.searchsorted(known_ns, run_ns, side="right") - 1
    ok = idx >= 0
    if not np.any(ok):
        return lvl_out, chg_out, z_out, age_out

    # Precompute strictly backward arrays (each entry i depends ONLY on 0..i)
    chg_arr = np.full(n, np.nan, dtype=np.float64)
    if n >= 2:
        c = vals[1:]
        p = vals[:-1]
        both = np.isfinite(c) & np.isfinite(p)
        res = np.full(c.size, np.nan, dtype=np.float64)
        res[both] = c[both] - p[both]
        chg_arr[1:] = res

    z_arr = np.full(n, np.nan, dtype=np.float64)
    warmup_end = min(n, zscore_window - 1)
    for i in range(zscore_min_periods - 1, warmup_end):
        z_arr[i] = _causal_zscore_last(vals[: i + 1], zscore_window, zscore_min_periods)
    if n >= zscore_window:
        win = sliding_window_view(vals, window_shape=zscore_window)
        for j in range(win.shape[0]):
            lv = win[j, -1]
            if not np.isfinite(lv):
                continue
            row = win[j]
            row = row[np.isfinite(row)]
            if row.size < zscore_min_periods:
                continue
            sd = float(np.std(row, ddof=0))
            z_arr[zscore_window - 1 + j] = (
                0.0 if (not np.isfinite(sd) or sd < 1e-12) else float((lv - np.mean(row)) / sd)
            )

    q = idx[ok]
    lvl_out[ok] = vals[q]
    chg_out[ok] = chg_arr[q]
    z_out[ok] = z_arr[q]
    if age_out is not None:
        age_out[ok] = np.maximum((run_ns[ok] - known_ns[q]) / _NS_PER_DAY, 0.0)
    return lvl_out, chg_out, z_out, age_out


def _compute_single_macro_exact(
    ev_ns: np.ndarray,
    kn_ns: np.ndarray,
    vals: np.ndarray,
    sources: np.ndarray,
    run_ns: np.ndarray,
    *,
    first_published_only: bool,
    zscore_window: int,
    zscore_min_periods: int,
    include_age_days: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Exact per-run_time PIT fallback for revised or out-of-order macro vintages.

    Filters ``known_time <= run_time`` FIRST, then collapses each ``event_time`` to its
    earliest (first-published) or latest vintage before computing changes and z-scores.
    """
    n_rt = run_ns.size
    lvl_out = np.full(n_rt, np.nan, dtype=np.float64)
    chg_out = np.full(n_rt, np.nan, dtype=np.float64)
    z_out = np.full(n_rt, np.nan, dtype=np.float64)
    age_out = np.full(n_rt, np.nan, dtype=np.float64) if include_age_days else None

    if vals.size == 0 or n_rt == 0:
        return lvl_out, chg_out, z_out, age_out

    tmp = pd.DataFrame({"ev": ev_ns, "kn": kn_ns, "src": sources, "val": vals})
    keep = "first" if first_published_only else "last"
    for i, rt in enumerate(run_ns):
        pit = tmp.loc[tmp["kn"] <= rt]
        if pit.empty:
            continue
        dedup = (
            pit.sort_values(["ev", "kn", "src", "val"])
            .drop_duplicates(subset=["ev"], keep=keep)
            .sort_values(["ev", "kn"])
        )
        arr = dedup["val"].to_numpy(dtype=np.float64)
        lvl_out[i] = float(arr[-1])
        if arr.size >= 2 and np.isfinite(arr[-1]) and np.isfinite(arr[-2]):
            chg_out[i] = float(arr[-1] - arr[-2])
        z_out[i] = _causal_zscore_last(arr, zscore_window, zscore_min_periods)
        if age_out is not None:
            age_out[i] = max((float(rt) - float(dedup["kn"].iloc[-1])) / _NS_PER_DAY, 0.0)
    return lvl_out, chg_out, z_out, age_out


def build_macro_features(
    series_df: pd.DataFrame,
    run_times: pd.Series | pd.DatetimeIndex | Sequence[pd.Timestamp | str],
    *,
    macro_fields: Sequence[str] | None = None,
    economies: Sequence[str] | None = None,
    include_unrevised_gdp_qoq: bool = False,
    first_published_only: bool = True,
    zscore_window: int = 20,
    zscore_min_periods: int = 5,
    include_age_days: bool = False,
    reject_future_rows: bool = False,
    assets_cfg: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Build strictly causal macro/sentiment/foreign-rate/GDP feature panel.

    Guarantees:
      - ``first_published_only=True`` by default (never leaks later revisions).
      - ``known_time <= run_time`` enforced strictly BEFORE deduplication and rolling stats.
      - Zero ``bfill()``; returns ``NaN`` until enough past observations exist.
    """
    if zscore_window < 2:
        raise ValueError(f"zscore_window must be >= 2, got {zscore_window}.")
    if zscore_min_periods < 2 or zscore_min_periods > zscore_window:
        raise ValueError(
            f"zscore_min_periods must be in [2, zscore_window={zscore_window}], got {zscore_min_periods}."
        )

    rt_idx = _normalize_run_times(run_times)
    specs = _build_macro_specs(
        macro_fields=macro_fields,
        economies=economies,
        include_unrevised_gdp_qoq=include_unrevised_gdp_qoq,
        assets_cfg=assets_cfg,
    )
    out_names = macro_feature_names(
        macro_fields=macro_fields,
        economies=economies,
        include_unrevised_gdp_qoq=include_unrevised_gdp_qoq,
        include_age_days=include_age_days,
        assets_cfg=assets_cfg,
    )
    if rt_idx.empty:
        empty = pd.DataFrame(columns=["run_time", *out_names])
        empty["run_time"] = pd.Series(dtype="datetime64[ns, UTC]")
        return empty

    if not series_df.empty:
        validate_series(series_df, run_time=rt_idx.max() if reject_future_rows else None)

    run_ns = _ts_to_ns_array(rt_idx)
    target_assets = {aid for aid, _, _ in specs}
    target_fields = {fld for _, fld, _ in specs}

    grouped: dict[tuple[str, str], pd.DataFrame] = {}
    if not series_df.empty:
        sub = series_df.loc[
            series_df["asset_id"].isin(target_assets) & series_df["field"].isin(target_fields)
        ]
        sub = filter_pit(sub, rt_idx.max(), time_col="known_time", reject_future=reject_future_rows)
        if not sub.empty:
            for (aid, fld), grp in sub.groupby(["asset_id", "field"], sort=False):
                grouped[(str(aid), str(fld))] = grp

    cols: dict[str, Any] = {"run_time": rt_idx}
    for aid, fld, base in specs:
        grp = grouped.get((aid, fld))
        if grp is None or grp.empty:
            n_rt = len(rt_idx)
            cols[base] = np.full(n_rt, np.nan, dtype=np.float64)
            cols[f"{base}_chg_1"] = np.full(n_rt, np.nan, dtype=np.float64)
            cols[f"{base}_zscore"] = np.full(n_rt, np.nan, dtype=np.float64)
            if include_age_days:
                cols[f"{base}_age_days"] = np.full(n_rt, np.nan, dtype=np.float64)
            continue

        ev = _ts_to_ns_array(grp["event_time"])
        kn = _ts_to_ns_array(grp["known_time"])
        val = pd.to_numeric(grp["value"], errors="coerce").to_numpy(dtype=np.float64)
        src = grp["source"].astype(str).to_numpy()
        valid = np.isfinite(val)
        ev, kn, val, src = ev[valid], kn[valid], val[valid], src[valid]

        if ev.size == 0:
            n_rt = len(rt_idx)
            cols[base] = np.full(n_rt, np.nan, dtype=np.float64)
            cols[f"{base}_chg_1"] = np.full(n_rt, np.nan, dtype=np.float64)
            cols[f"{base}_zscore"] = np.full(n_rt, np.nan, dtype=np.float64)
            if include_age_days:
                cols[f"{base}_age_days"] = np.full(n_rt, np.nan, dtype=np.float64)
            continue

        order = np.lexsort((src, kn, ev))
        ev, kn, val, src = ev[order], kn[order], val[order], src[order]
        monotone_unique = (ev.size <= 1) or (
            not np.any(ev[1:] == ev[:-1]) and not np.any(kn[1:] < kn[:-1])
        )
        if monotone_unique:
            lvl, chg, zs, age = _compute_single_macro_fast(
                val,
                kn,
                run_ns,
                zscore_window=zscore_window,
                zscore_min_periods=zscore_min_periods,
                include_age_days=include_age_days,
            )
        else:
            lvl, chg, zs, age = _compute_single_macro_exact(
                ev,
                kn,
                val,
                src,
                run_ns,
                first_published_only=first_published_only,
                zscore_window=zscore_window,
                zscore_min_periods=zscore_min_periods,
                include_age_days=include_age_days,
            )
        cols[base] = lvl
        cols[f"{base}_chg_1"] = chg
        cols[f"{base}_zscore"] = zs
        if include_age_days and age is not None:
            cols[f"{base}_age_days"] = age

    # Derived causal yield curve slope (10y - 2y)
    y10 = cols.get("macro_us_10y_yield")
    y2 = cols.get("macro_us_2y_yield")
    if y10 is not None and y2 is not None:
        spread = np.where(np.isfinite(y10) & np.isfinite(y2), y10 - y2, np.nan)
    else:
        spread = np.full(len(rt_idx), np.nan, dtype=np.float64)
    cols["macro_yield_spread_10y_2y"] = spread

    return pd.DataFrame(cols, columns=["run_time", *out_names])
