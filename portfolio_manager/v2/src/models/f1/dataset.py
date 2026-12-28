"""Point-in-time feature assembly, PIT S&P 500 filtering, and cross-sectional dataset builder for F1."""

from __future__ import annotations

import copy
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr
from sklearn.metrics import ndcg_score

from contracts.asof import asof_join_scores, filter_pit
from contracts.validators import _to_utc_ts, validate_scores, validate_series
from contracts.wiring import WIRING_TABLE
from src.paths import CONFIGS_DIR

DEFAULT_F1_CONFIG_PATH = CONFIGS_DIR / "models" / "f1.yaml"
DEFAULT_ASSETS_CONFIG_PATH = CONFIGS_DIR / "assets.yaml"
DEFAULT_RULES_CONFIG_PATH = CONFIGS_DIR / "rules.yaml"

F1_UPSTREAM_MODELS: tuple[str, ...] = WIRING_TABLE["F1"].upstream_scores
F1_RAW_INPUT_KEYS: tuple[str, ...] = WIRING_TABLE["F1"].raw_inputs

F1_UPSTREAM_OUTPUT_PAIRS: tuple[tuple[str, str], ...] = tuple(
    (mid, out_name)
    for mid in F1_UPSTREAM_MODELS
    for out_name in WIRING_TABLE[mid].output_names
)

# GICS codes matching src/ingest/d12_sp500_membership/downloader.py -> configs/assets.yaml sector ETFs
GICS_SECTOR_CODES: dict[str, int] = {
    "Energy": 10,
    "Materials": 15,
    "Industrials": 20,
    "Consumer Discretionary": 25,
    "Consumer Staples": 30,
    "Health Care": 35,
    "Financials": 40,
    "Information Technology": 45,
    "Communication Services": 50,
    "Utilities": 55,
    "Real Estate": 60,
}

GICS_SECTOR_TO_ETF: dict[int, str] = {
    10: "XLE",
    15: "XLB",
    20: "XLI",
    25: "XLY",
    30: "XLP",
    35: "XLV",
    40: "XLF",
    45: "XLK",
    50: "XLC",
    55: "XLU",
    60: "XLRE",
}

F1_ASSET_FEATURE_NAMES: tuple[str, ...] = (
    "ret_1d",
    "ret_5d",
    "ret_20d",
    "ret_60d",
    "rel_ret_5d_vs_spy",
    "rel_ret_20d_vs_spy",
    "realized_vol_5d",
    "realized_vol_20d",
    "realized_vol_60d",
    "volume_zscore_20d",
    "dollar_volume_zscore_20d",
    "log_dollar_volume_20d",
    "sector_code",
    "eps_actual_latest",
    "eps_change_prev",
    "eps_surprise",
    "days_since_earnings",
    "eps_missing_flag",
    "asset_class",
    "is_crypto_alt",
)

F1_SP500_FEATURE_NAMES: tuple[str, ...] = (
    "sp500_ret_1d",
    "sp500_ret_5d",
    "sp500_ret_20d",
    "sp500_change_missing",
)

F1_PORTFOLIO_FEATURE_NAMES: tuple[str, ...] = (
    "cash_frac",
    "open_count",
    "held_flag",
    "portfolio_status_missing",
)

F1_SCORE_VALUE_NAMES: tuple[str, ...] = tuple(
    f"score_{mid}_{out_name}" for mid, out_name in F1_UPSTREAM_OUTPUT_PAIRS
)
F1_SCORE_MISS_NAMES: tuple[str, ...] = tuple(
    f"miss_{mid}_{out_name}" for mid, out_name in F1_UPSTREAM_OUTPUT_PAIRS
)
F1_ASSET_UPSTREAM_NAMES: tuple[str, ...] = (
    "asset_n5_sector_return",
    "miss_asset_n5_sector_return",
    "asset_n6_coin_return",
    "miss_asset_n6_coin_return",
    "asset_p5_fat_cap_score",
    "miss_asset_p5_fat_cap_score",
)

F1_FEATURE_NAMES: tuple[str, ...] = (
    *F1_ASSET_FEATURE_NAMES,
    *F1_SP500_FEATURE_NAMES,
    *F1_PORTFOLIO_FEATURE_NAMES,
    *F1_SCORE_VALUE_NAMES,
    *F1_SCORE_MISS_NAMES,
    *F1_ASSET_UPSTREAM_NAMES,
)


def load_f1_config(path: Path | str | None = None, *, tiny: bool = False) -> dict[str, Any]:
    """Load F1 YAML config; when tiny=True, replace ranker params with tiny CPU smoke settings."""
    cfg_path = Path(path) if path is not None else DEFAULT_F1_CONFIG_PATH
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if tiny and "tiny" in cfg:
        cfg = copy.deepcopy(cfg)
        cfg["ranker"] = dict(cfg["tiny"])
    return cfg


def load_assets_config(path: Path | str | None = None) -> dict[str, Any]:
    """Load frozen configs/assets.yaml."""
    cfg_path = Path(path) if path is not None else DEFAULT_ASSETS_CONFIG_PATH
    return yaml.safe_load(cfg_path.read_text(encoding="utf-8"))


def load_rules_config(path: Path | str | None = None) -> dict[str, Any]:
    """Load frozen configs/rules.yaml."""
    cfg_path = Path(path) if path is not None else DEFAULT_RULES_CONFIG_PATH
    return yaml.safe_load(cfg_path.read_text(encoding="utf-8"))


def _resolve_crypto_sets(assets_cfg: dict[str, Any] | None = None) -> tuple[set[str], set[str]]:
    acfg = assets_cfg if assets_cfg is not None else load_assets_config()
    core = {str(x) for x in acfg.get("crypto_core", [])}
    alts = {str(x) for x in acfg.get("crypto_alts_candidates", [])}
    return core, alts


def _is_crypto_symbol(asset_id: str, crypto_core: set[str], crypto_alts: set[str]) -> bool:
    return asset_id in crypto_core or asset_id in crypto_alts or asset_id.endswith("/USD")


def _sector_to_code(val: Any) -> float:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return float("nan")
    if isinstance(val, (int, float, np.integer, np.floating)):
        fval = float(val)
        return fval if np.isfinite(fval) else float("nan")
    text = str(val).strip()
    if not text:
        return float("nan")
    if text in GICS_SECTOR_CODES:
        return float(GICS_SECTOR_CODES[text])
    lower_map = {k.lower(): float(v) for k, v in GICS_SECTOR_CODES.items()}
    return lower_map.get(text.lower(), float("nan"))


def compute_x1_unlock_threshold(
    x1_history: Sequence[float] | np.ndarray | pd.Series | None,
    *,
    top_percentile: float = 0.40,
) -> float | None:
    """Compute strictly causal X1 score cutoff corresponding to top ``top_percentile`` fraction."""
    if x1_history is None:
        return None
    if not (0.0 < top_percentile <= 1.0):
        raise ValueError(f"top_percentile must be in (0, 1], got {top_percentile}.")
    arr = np.asarray(x1_history, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return None
    return float(np.quantile(finite, 1.0 - float(top_percentile)))


def is_alt_coins_unlocked(
    x1_score: float | None,
    *,
    x1_missing_flag: int = 0,
    x1_history: Sequence[float] | np.ndarray | pd.Series | None = None,
    x1_threshold: float | None = None,
    top_percentile: float = 0.40,
) -> bool:
    """Return True iff X1 crypto risk score is finite, non-missing, and in its top ``top_percentile``.

    Conservatively returns False when X1 is missing or neither a causal reference history nor an
    explicit threshold is available.
    """
    if int(x1_missing_flag) != 0 or x1_score is None:
        return False
    score_val = float(x1_score)
    if not np.isfinite(score_val):
        return False
    thresh = (
        float(x1_threshold)
        if x1_threshold is not None and np.isfinite(float(x1_threshold))
        else compute_x1_unlock_threshold(x1_history, top_percentile=top_percentile)
    )
    if thresh is None or not np.isfinite(thresh):
        return False
    return score_val >= thresh


def filter_pit_sp500_members(
    run_time: pd.Timestamp | str,
    membership_df: pd.DataFrame | None = None,
    *,
    series_df: pd.DataFrame | None = None,
    candidate_equities: Collection[str] | None = None,
) -> tuple[set[str], dict[str, int]]:
    """Return PIT S&P 500 member symbols and sector_code map known at or before ``run_time``.

    Supports:
      1. D12 ``membership_intervals.parquet`` schema:
         ``symbol`` (or ``asset_id``), ``start_date_utc``, ``end_date_utc`` (nullable),
         optional ``known_time``, optional ``sector`` / ``sector_code``.
      2. D12 ``series.parquet`` schema:
         rows with ``field == "sp500_member"`` (and optional ``field == "sector_code"``),
         strictly filtered by ``known_time <= run_time``.
    """
    rt = _to_utc_ts(run_time)
    members: set[str] = set()
    sectors: dict[str, int] = {}

    if membership_df is not None and not membership_df.empty:
        mdf = membership_df.copy()
        if "known_time" in mdf.columns:
            mdf["known_time"] = pd.to_datetime(mdf["known_time"], utc=True)
            mdf = filter_pit(mdf, rt, time_col="known_time", reject_future=False)
        sym_col = "symbol" if "symbol" in mdf.columns else "asset_id"
        if sym_col not in mdf.columns:
            raise ValueError("membership_df must contain 'symbol' or 'asset_id'.")

        if "start_date_utc" in mdf.columns:
            starts = pd.to_datetime(mdf["start_date_utc"], utc=True)
            if "end_date_utc" in mdf.columns:
                ends = pd.to_datetime(mdf["end_date_utc"], utc=True)
                active = (starts <= rt) & (ends.isna() | (rt <= ends))
            else:
                active = starts <= rt
            mdf = mdf.loc[active]
        elif "is_member" in mdf.columns:
            mdf = mdf.loc[mdf["is_member"].astype(bool)]
        elif "value" in mdf.columns:
            mdf = mdf.loc[pd.to_numeric(mdf["value"], errors="coerce") >= 0.5]

        for row in mdf.itertuples(index=False):
            sym = str(getattr(row, sym_col))
            members.add(sym)
            if hasattr(row, "sector_code"):
                sc = _sector_to_code(getattr(row, "sector_code"))
                if np.isfinite(sc):
                    sectors[sym] = int(sc)
            elif hasattr(row, "sector"):
                sc = _sector_to_code(getattr(row, "sector"))
                if np.isfinite(sc):
                    sectors[sym] = int(sc)
    elif series_df is not None and not series_df.empty:
        s_pit = filter_pit(series_df, rt, time_col="known_time", reject_future=False)
        mem_rows = s_pit.loc[s_pit["field"] == "sp500_member"].copy()
        if not mem_rows.empty:
            mem_rows = mem_rows.sort_values(["asset_id", "known_time", "event_time"])
            latest = mem_rows.drop_duplicates(subset=["asset_id"], keep="last")
            members = {
                str(r.asset_id)
                for r in latest.itertuples(index=False)
                if pd.notna(r.value) and float(r.value) >= 0.5
            }
        sec_rows = s_pit.loc[s_pit["field"] == "sector_code"].copy()
        if not sec_rows.empty:
            sec_rows = sec_rows.sort_values(["asset_id", "known_time", "event_time"])
            latest_sec = sec_rows.drop_duplicates(subset=["asset_id"], keep="last")
            for r in latest_sec.itertuples(index=False):
                if pd.notna(r.value) and np.isfinite(float(r.value)):
                    sectors[str(r.asset_id)] = int(round(float(r.value)))

    if candidate_equities is not None:
        members &= {str(s) for s in candidate_equities}
    return members, sectors


def _dedup_pit_series(series_df: pd.DataFrame, run_time: pd.Timestamp) -> pd.DataFrame:
    if series_df.empty:
        return series_df.copy()
    validate_series(series_df)
    pit = filter_pit(series_df, run_time, time_col="known_time", reject_future=False)
    if pit.empty:
        return pit
    return (
        pit.sort_values(["asset_id", "field", "event_time", "known_time"])
        .drop_duplicates(subset=["asset_id", "field", "event_time"], keep="last")
        .reset_index(drop=True)
    )


def _trailing_return(values: np.ndarray, window: int) -> float:
    if values.size <= window:
        return float("nan")
    cur = float(values[-1])
    prev = float(values[-(window + 1)])
    if not (np.isfinite(cur) and np.isfinite(prev)) or prev <= 0.0:
        return float("nan")
    return (cur / prev) - 1.0


def _realized_vol(values: np.ndarray, window: int) -> float:
    if values.size < window + 1:
        return float("nan")
    tail = values[-(window + 1) :]
    if not np.all(np.isfinite(tail)) or np.any(tail <= 0.0):
        return float("nan")
    rets = (tail[1:] / tail[:-1]) - 1.0
    if rets.size < 2 or not np.all(np.isfinite(rets)):
        return float("nan")
    return float(np.std(rets, ddof=1))


def _trailing_zscore(values: np.ndarray, window: int) -> float:
    if values.size < 2:
        return float("nan")
    tail = values[-window:]
    tail = tail[np.isfinite(tail)]
    if tail.size < 2:
        return float("nan")
    sd = float(np.std(tail, ddof=0))
    if not np.isfinite(sd) or sd < 1e-12:
        return 0.0
    return float((tail[-1] - np.mean(tail)) / sd)


def compute_sp500_change_at_time(
    series_df: pd.DataFrame,
    run_time: pd.Timestamp | str,
    *,
    benchmark: str = "SPY",
) -> dict[str, float]:
    """Compute strictly causal SPY 1d/5d/20d returns at ``run_time``."""
    rt = _to_utc_ts(run_time)
    out = {
        "sp500_ret_1d": float("nan"),
        "sp500_ret_5d": float("nan"),
        "sp500_ret_20d": float("nan"),
    }
    if series_df.empty:
        return out
    pit = _dedup_pit_series(
        series_df.loc[(series_df["asset_id"] == benchmark) & (series_df["field"] == "close_1d")],
        rt,
    )
    if pit.empty:
        return out
    closes = pit.sort_values("event_time")["value"].to_numpy(dtype=np.float64)
    out["sp500_ret_1d"] = _trailing_return(closes, 1)
    out["sp500_ret_5d"] = _trailing_return(closes, 5)
    out["sp500_ret_20d"] = _trailing_return(closes, 20)
    return out


def compute_asset_features_at_time(
    series_df: pd.DataFrame,
    run_time: pd.Timestamp | str,
    assets: Sequence[str],
    *,
    sector_map: Mapping[str, int | float | str] | None = None,
    sp500_change: Mapping[str, float] | None = None,
    assets_cfg: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Build per-asset PIT feature rows strictly using ``known_time <= run_time``."""
    rt = _to_utc_ts(run_time)
    crypto_core, crypto_alts = _resolve_crypto_sets(assets_cfg)
    spy_chg = dict(sp500_change) if sp500_change is not None else compute_sp500_change_at_time(series_df, rt)
    spy_5d = float(spy_chg.get("sp500_ret_5d", float("nan")))
    spy_20d = float(spy_chg.get("sp500_ret_20d", float("nan")))

    target_fields = ("close_1d", "volume_1d", "eps_actual", "eps_surprise", "sector_code")
    if series_df.empty or not assets:
        pit = pd.DataFrame(columns=["asset_id", "field", "event_time", "known_time", "value"])
    else:
        sub = series_df.loc[
            series_df["asset_id"].isin(list(assets)) & series_df["field"].isin(target_fields)
        ]
        pit = _dedup_pit_series(sub, rt)

    grouped: dict[tuple[str, str], pd.DataFrame] = {}
    if not pit.empty:
        for (aid, fld), grp in pit.groupby(["asset_id", "field"], sort=False):
            grouped[(str(aid), str(fld))] = grp.sort_values("event_time")

    rows: list[dict[str, Any]] = []
    for asset_id in assets:
        aid = str(asset_id)
        is_crypto = _is_crypto_symbol(aid, crypto_core, crypto_alts)
        is_alt = is_crypto and (aid not in crypto_core)

        c_df = grouped.get((aid, "close_1d"))
        v_df = grouped.get((aid, "volume_1d"))
        closes = c_df["value"].to_numpy(dtype=np.float64) if c_df is not None else np.array([], dtype=np.float64)

        ret_1d = _trailing_return(closes, 1)
        ret_5d = _trailing_return(closes, 5)
        ret_20d = _trailing_return(closes, 20)
        ret_60d = _trailing_return(closes, 60)

        rel_5d = ret_5d - spy_5d if (np.isfinite(ret_5d) and np.isfinite(spy_5d)) else float("nan")
        rel_20d = ret_20d - spy_20d if (np.isfinite(ret_20d) and np.isfinite(spy_20d)) else float("nan")

        rvol_5d = _realized_vol(closes, 5)
        rvol_20d = _realized_vol(closes, 20)
        rvol_60d = _realized_vol(closes, 60)

        vol_z20 = float("nan")
        dvol_z20 = float("nan")
        log_dvol_20 = float("nan")
        if v_df is not None and not v_df.empty:
            vols = v_df["value"].to_numpy(dtype=np.float64)
            vol_z20 = _trailing_zscore(vols, 20)
            if c_df is not None and not c_df.empty:
                merged = pd.merge(
                    c_df[["event_time", "value"]].rename(columns={"value": "c"}),
                    v_df[["event_time", "value"]].rename(columns={"value": "v"}),
                    on="event_time",
                    how="inner",
                ).sort_values("event_time")
                if not merged.empty:
                    dvol = (merged["c"] * merged["v"]).to_numpy(dtype=np.float64)
                    dvol_z20 = _trailing_zscore(dvol, 20)
                    tail_dvol = dvol[-20:]
                    tail_dvol = tail_dvol[np.isfinite(tail_dvol) & (tail_dvol >= 0.0)]
                    if tail_dvol.size > 0:
                        log_dvol_20 = float(np.log1p(np.mean(tail_dvol)))

        # Sector code: explicit sector_map first, then PIT series sector_code
        sec_code = float("nan")
        if not is_crypto:
            if sector_map is not None and aid in sector_map:
                sec_code = _sector_to_code(sector_map[aid])
            elif (aid, "sector_code") in grouped:
                sec_vals = grouped[(aid, "sector_code")]["value"].to_numpy(dtype=np.float64)
                sec_vals = sec_vals[np.isfinite(sec_vals)]
                if sec_vals.size > 0:
                    sec_code = float(sec_vals[-1])

        # PIT earnings / EPS features
        eps_latest = float("nan")
        eps_change = float("nan")
        eps_surprise = float("nan")
        days_since_eps = float("nan")
        eps_df = grouped.get((aid, "eps_actual"))
        if eps_df is not None and not eps_df.empty:
            eps_valid = eps_df.loc[eps_df["value"].notna() & np.isfinite(eps_df["value"])].sort_values(
                "known_time"
            )
            if not eps_valid.empty:
                eps_latest = float(eps_valid["value"].iloc[-1])
                last_kt = pd.Timestamp(eps_valid["known_time"].iloc[-1]).tz_convert("UTC")
                days_since_eps = float(max((rt - last_kt).total_seconds() / 86400.0, 0.0))
                if len(eps_valid) >= 2:
                    eps_change = float(eps_valid["value"].iloc[-1] - eps_valid["value"].iloc[-2])

        surp_df = grouped.get((aid, "eps_surprise"))
        if surp_df is not None and not surp_df.empty:
            surp_valid = surp_df.loc[surp_df["value"].notna() & np.isfinite(surp_df["value"])].sort_values(
                "known_time"
            )
            if not surp_valid.empty:
                eps_surprise = float(surp_valid["value"].iloc[-1])

        eps_missing = 0.0 if (np.isfinite(eps_latest) or np.isfinite(eps_surprise)) else 1.0

        rows.append(
            {
                "asset_id": aid,
                "ret_1d": ret_1d,
                "ret_5d": ret_5d,
                "ret_20d": ret_20d,
                "ret_60d": ret_60d,
                "rel_ret_5d_vs_spy": rel_5d,
                "rel_ret_20d_vs_spy": rel_20d,
                "realized_vol_5d": rvol_5d,
                "realized_vol_20d": rvol_20d,
                "realized_vol_60d": rvol_60d,
                "volume_zscore_20d": vol_z20,
                "dollar_volume_zscore_20d": dvol_z20,
                "log_dollar_volume_20d": log_dvol_20,
                "sector_code": sec_code,
                "eps_actual_latest": eps_latest,
                "eps_change_prev": eps_change,
                "eps_surprise": eps_surprise,
                "days_since_earnings": days_since_eps,
                "eps_missing_flag": eps_missing,
                "asset_class": 1.0 if is_crypto else 0.0,
                "is_crypto_alt": 1.0 if is_alt else 0.0,
            }
        )

    return pd.DataFrame(rows, columns=["asset_id", *F1_ASSET_FEATURE_NAMES])


def _extract_upstream_score_dict(
    scores_df: pd.DataFrame | None,
    run_time: pd.Timestamp,
    *,
    enforce_oof_gap: bool = True,
    allow_live: bool = False,
) -> dict[str, pd.DataFrame | None]:
    """Slice all 15 F1 upstream models causally up to ``run_time`` into a wiring-keyed dict."""
    result: dict[str, pd.DataFrame | None] = {mid: None for mid in F1_UPSTREAM_MODELS}
    if scores_df is None or scores_df.empty:
        return result

    q_rt = pd.DataFrame({"run_time": pd.Series([run_time], dtype="datetime64[ns, UTC]")})
    sub = scores_df.loc[scores_df["model_id"].isin(F1_UPSTREAM_MODELS)].copy()
    if sub.empty:
        return result

    joined = asof_join_scores(
        q_rt,
        sub,
        model_ids=F1_UPSTREAM_MODELS,
        enforce_oof_gap=enforce_oof_gap,
        allow_live=allow_live,
    )
    if joined.empty:
        return result

    for mid in F1_UPSTREAM_MODELS:
        m_df = joined.loc[joined["model_id"] == mid].reset_index(drop=True)
        result[mid] = m_df if not m_df.empty else None
    return result


def _summarize_model_outputs(
    score_inputs: Mapping[str, Any],
) -> tuple[dict[tuple[str, str], float], dict[tuple[str, str], float], dict[tuple[str, str], dict[str, tuple[float, int]]]]:
    """Aggregate upstream score DataFrames into scalar values, missing flags, and per-asset lookups."""
    pair_vals: dict[tuple[str, str], float] = {pair: float("nan") for pair in F1_UPSTREAM_OUTPUT_PAIRS}
    pair_miss: dict[tuple[str, str], float] = {pair: 1.0 for pair in F1_UPSTREAM_OUTPUT_PAIRS}
    by_asset: dict[tuple[str, str], dict[str, tuple[float, int]]] = {
        pair: {} for pair in F1_UPSTREAM_OUTPUT_PAIRS
    }

    for mid in F1_UPSTREAM_MODELS:
        payload = score_inputs.get(mid)
        if payload is None:
            continue
        if isinstance(payload, pd.DataFrame):
            if payload.empty:
                continue
            valid_outputs = set(WIRING_TABLE[mid].output_names)
            for out_name, grp in payload.groupby("output_name", sort=False):
                out_str = str(out_name)
                if out_str not in valid_outputs:
                    continue
                pair = (mid, out_str)
                good_vals: list[float] = []
                for r in grp.itertuples(index=False):
                    mflag = int(r.missing_flag)
                    v = float(r.value)
                    aid = str(r.asset_id)
                    if mflag == 0 and np.isfinite(v):
                        good_vals.append(v)
                        by_asset[pair][aid] = (v, 0)
                    else:
                        by_asset[pair][aid] = (float("nan"), 1)
                if good_vals:
                    pair_vals[pair] = float(np.mean(good_vals))
                    pair_miss[pair] = 0.0
                else:
                    pair_vals[pair] = float("nan")
                    pair_miss[pair] = 1.0
        elif isinstance(payload, Mapping):
            for out_name in WIRING_TABLE[mid].output_names:
                pair = (mid, out_name)
                if out_name not in payload:
                    continue
                raw_v = payload[out_name]
                if raw_v is None:
                    continue
                if isinstance(raw_v, tuple) and len(raw_v) == 2:
                    v, mflag = float(raw_v[0]), int(raw_v[1])
                else:
                    v, mflag = float(raw_v), 0
                if mflag == 0 and np.isfinite(v):
                    pair_vals[pair] = v
                    pair_miss[pair] = 0.0
                else:
                    pair_vals[pair] = float("nan")
                    pair_miss[pair] = 1.0
        elif isinstance(payload, (int, float, np.integer, np.floating)):
            out_names = WIRING_TABLE[mid].output_names
            if len(out_names) == 1:
                v = float(payload)
                pair = (mid, out_names[0])
                if np.isfinite(v):
                    pair_vals[pair] = v
                    pair_miss[pair] = 0.0
    return pair_vals, pair_miss, by_asset


def _parse_sp500_change(payload: Any) -> dict[str, float]:
    out = {
        "sp500_ret_1d": float("nan"),
        "sp500_ret_5d": float("nan"),
        "sp500_ret_20d": float("nan"),
        "sp500_change_missing": 1.0,
    }
    if payload is None:
        return out
    if isinstance(payload, (int, float, np.integer, np.floating)):
        v = float(payload)
        if np.isfinite(v):
            out["sp500_ret_5d"] = v
            out["sp500_change_missing"] = 0.0
        return out
    if isinstance(payload, pd.DataFrame):
        if payload.empty:
            return out
        payload = payload.iloc[-1].to_dict()
    if isinstance(payload, pd.Series):
        payload = payload.to_dict()
    if isinstance(payload, Mapping):
        key_map = {
            "sp500_ret_1d": ("sp500_ret_1d", "ret_1d"),
            "sp500_ret_5d": ("sp500_ret_5d", "ret_5d", "value"),
            "sp500_ret_20d": ("sp500_ret_20d", "ret_20d"),
        }
        any_valid = False
        for dst, candidates in key_map.items():
            for k in candidates:
                if k in payload and payload[k] is not None:
                    v = float(payload[k])
                    if np.isfinite(v):
                        out[dst] = v
                        any_valid = True
                    break
        out["sp500_change_missing"] = 0.0 if any_valid else 1.0
    return out


def _parse_portfolio_status(
    payload: Any,
    asset_ids: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(asset_ids)
    cash_frac = np.full(n, np.nan, dtype=np.float64)
    open_count = np.full(n, np.nan, dtype=np.float64)
    held_flag = np.zeros(n, dtype=np.float64)
    miss = np.ones(n, dtype=np.float64)

    if payload is None:
        return cash_frac, open_count, held_flag, miss

    if isinstance(payload, pd.DataFrame):
        if payload.empty:
            return cash_frac, open_count, held_flag, miss
        if "asset_id" in payload.columns:
            idx_map = {str(r["asset_id"]): r for _, r in payload.iterrows()}
            for i, aid in enumerate(asset_ids):
                if aid not in idx_map:
                    continue
                row = idx_map[aid]
                cf = float(row["cash_frac"]) if "cash_frac" in row and pd.notna(row["cash_frac"]) else float("nan")
                oc = float(row["open_count"]) if "open_count" in row and pd.notna(row["open_count"]) else float("nan")
                hf = float(row["held_flag"]) if "held_flag" in row and pd.notna(row["held_flag"]) else 0.0
                cash_frac[i] = cf if np.isfinite(cf) else float("nan")
                open_count[i] = oc if np.isfinite(oc) else float("nan")
                held_flag[i] = 1.0 if hf > 0.5 else 0.0
                miss[i] = 0.0 if (np.isfinite(cf) or np.isfinite(oc)) else 1.0
            return cash_frac, open_count, held_flag, miss
        payload = payload.iloc[-1].to_dict()

    if isinstance(payload, pd.Series):
        payload = payload.to_dict()

    if isinstance(payload, Mapping):
        cf_raw = payload.get("cash_frac")
        oc_raw = payload.get("open_count")
        held_raw = payload.get("held_assets")
        held_set = {str(a) for a in held_raw} if held_raw is not None else set()
        if oc_raw is None and held_raw is not None:
            oc_raw = float(len(held_set))
        cf = float(cf_raw) if cf_raw is not None and np.isfinite(float(cf_raw)) else float("nan")
        oc = float(oc_raw) if oc_raw is not None and np.isfinite(float(oc_raw)) else float("nan")
        any_valid = np.isfinite(cf) or np.isfinite(oc) or (held_raw is not None)
        cash_frac[:] = cf
        open_count[:] = oc
        held_flag[:] = np.array([1.0 if aid in held_set else 0.0 for aid in asset_ids], dtype=np.float64)
        miss[:] = 0.0 if any_valid else 1.0
    return cash_frac, open_count, held_flag, miss


def assemble_feature_matrix(
    run_time: pd.Timestamp | str,
    score_inputs: Mapping[str, Any] | None,
    raw_inputs: Mapping[str, Any] | None,
    *,
    assets_cfg: dict[str, Any] | None = None,
    sector_map: Mapping[str, int | float | str] | None = None,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Assemble exact ``(n_assets, len(F1_FEATURE_NAMES))`` matrix from F1 wiring inputs.

    Returns ``(asset_meta_df, X_float64, asset_all_missing_flag)``.
    """
    _to_utc_ts(run_time)
    s_in = score_inputs or {}
    r_in = raw_inputs or {}
    crypto_core, crypto_alts = _resolve_crypto_sets(assets_cfg)

    af_raw = r_in.get("asset_features")
    if af_raw is None:
        return (
            pd.DataFrame(columns=["asset_id", "asset_class", "is_crypto_alt", "sector_code"]),
            np.empty((0, len(F1_FEATURE_NAMES)), dtype=np.float64),
            np.empty((0,), dtype=np.int8),
        )
    if isinstance(af_raw, pd.DataFrame):
        af_df = af_raw.copy().reset_index(drop=True)
    elif isinstance(af_raw, Sequence) and not isinstance(af_raw, (str, bytes)):
        af_df = pd.DataFrame(list(af_raw))
    else:
        raise ValueError("raw_inputs['asset_features'] must be a DataFrame or sequence of dicts.")

    if af_df.empty:
        return (
            pd.DataFrame(columns=["asset_id", "asset_class", "is_crypto_alt", "sector_code"]),
            np.empty((0, len(F1_FEATURE_NAMES)), dtype=np.float64),
            np.empty((0,), dtype=np.int8),
        )
    if "asset_id" not in af_df.columns:
        raise ValueError("raw_inputs['asset_features'] must contain an 'asset_id' column.")

    asset_ids = [str(a) for a in af_df["asset_id"].tolist()]
    n_rows = len(asset_ids)

    # Numeric per-asset matrix
    asset_mat = np.full((n_rows, len(F1_ASSET_FEATURE_NAMES)), np.nan, dtype=np.float64)
    core_numeric_cols = F1_ASSET_FEATURE_NAMES[:12]  # returns, rel returns, vol, volume z-scores
    for j, col in enumerate(F1_ASSET_FEATURE_NAMES):
        if col in af_df.columns:
            if col == "sector_code":
                vals = np.array([_sector_to_code(v) for v in af_df[col].tolist()], dtype=np.float64)
            else:
                vals = pd.to_numeric(af_df[col], errors="coerce").to_numpy(dtype=np.float64)
            vals = np.where(np.isfinite(vals), vals, np.nan)
            asset_mat[:, j] = vals

    # Fill asset_class / is_crypto_alt / sector_code if missing in table
    ac_idx = F1_ASSET_FEATURE_NAMES.index("asset_class")
    alt_idx = F1_ASSET_FEATURE_NAMES.index("is_crypto_alt")
    sec_idx = F1_ASSET_FEATURE_NAMES.index("sector_code")
    eps_miss_idx = F1_ASSET_FEATURE_NAMES.index("eps_missing_flag")
    eps_act_idx = F1_ASSET_FEATURE_NAMES.index("eps_actual_latest")
    eps_surp_idx = F1_ASSET_FEATURE_NAMES.index("eps_surprise")

    for i, aid in enumerate(asset_ids):
        is_cr = _is_crypto_symbol(aid, crypto_core, crypto_alts)
        if not np.isfinite(asset_mat[i, ac_idx]):
            asset_mat[i, ac_idx] = 1.0 if is_cr else 0.0
        if not np.isfinite(asset_mat[i, alt_idx]):
            asset_mat[i, alt_idx] = 1.0 if (is_cr and aid not in crypto_core) else 0.0
        if not np.isfinite(asset_mat[i, sec_idx]) and not is_cr and sector_map and aid in sector_map:
            asset_mat[i, sec_idx] = _sector_to_code(sector_map[aid])
        if not np.isfinite(asset_mat[i, eps_miss_idx]):
            has_eps = np.isfinite(asset_mat[i, eps_act_idx]) or np.isfinite(asset_mat[i, eps_surp_idx])
            asset_mat[i, eps_miss_idx] = 0.0 if has_eps else 1.0

    # Mark rows where all core price/vol/eps numeric features are missing (used for output missing_flag)
    all_missing = np.all(~np.isfinite(asset_mat[:, : len(core_numeric_cols)]), axis=1) & (
        asset_mat[:, eps_miss_idx] > 0.5
    )

    sp_info = _parse_sp500_change(r_in.get("sp500_change"))
    sp_mat = np.tile(
        np.array(
            [
                sp_info["sp500_ret_1d"],
                sp_info["sp500_ret_5d"],
                sp_info["sp500_ret_20d"],
                sp_info["sp500_change_missing"],
            ],
            dtype=np.float64,
        ),
        (n_rows, 1),
    )

    cf, oc, hf, pm = _parse_portfolio_status(r_in.get("portfolio_status"), asset_ids)
    pf_mat = np.column_stack([cf, oc, hf, pm])

    pair_vals, pair_miss, by_asset = _summarize_model_outputs(s_in)
    sc_val_vec = np.array([pair_vals[p] for p in F1_UPSTREAM_OUTPUT_PAIRS], dtype=np.float64)
    sc_miss_vec = np.array([pair_miss[p] for p in F1_UPSTREAM_OUTPUT_PAIRS], dtype=np.float64)
    sc_val_mat = np.tile(sc_val_vec, (n_rows, 1))
    sc_miss_mat = np.tile(sc_miss_vec, (n_rows, 1))

    # Asset-specific upstream score alignment (N5 sector ETF, N6 coin, P5 fat cap)
    asset_up = np.zeros((n_rows, 6), dtype=np.float64)
    asset_up[:, [0, 2, 4]] = np.nan
    asset_up[:, [1, 3, 5]] = 1.0
    n5_map = by_asset[("N5", "sector_projected_return")]
    n6_map = by_asset[("N6", "coin_projected_return")]
    p5_map = by_asset[("P5", "fat_cap_score")]

    for i, aid in enumerate(asset_ids):
        is_cr = asset_mat[i, ac_idx] > 0.5
        if not is_cr:
            # Direct ETF match or GICS sector -> sector ETF match
            if aid in n5_map and n5_map[aid][1] == 0:
                asset_up[i, 0], asset_up[i, 1] = n5_map[aid][0], 0.0
            else:
                sec = asset_mat[i, sec_idx]
                if np.isfinite(sec):
                    etf = GICS_SECTOR_TO_ETF.get(int(round(sec)))
                    if etf and etf in n5_map and n5_map[etf][1] == 0:
                        asset_up[i, 0], asset_up[i, 1] = n5_map[etf][0], 0.0
            if aid in p5_map and p5_map[aid][1] == 0:
                asset_up[i, 4], asset_up[i, 5] = p5_map[aid][0], 0.0
        else:
            if aid in n6_map and n6_map[aid][1] == 0:
                asset_up[i, 2], asset_up[i, 3] = n6_map[aid][0], 0.0

    x_mat = np.concatenate([asset_mat, sp_mat, pf_mat, sc_val_mat, sc_miss_mat, asset_up], axis=1)
    x_mat = np.where(np.isfinite(x_mat), x_mat, np.nan).astype(np.float64)

    meta_df = pd.DataFrame(
        {
            "asset_id": asset_ids,
            "asset_class": asset_mat[:, ac_idx],
            "is_crypto_alt": asset_mat[:, alt_idx],
            "sector_code": asset_mat[:, sec_idx],
        }
    )
    return meta_df, x_mat, all_missing.astype(np.int8)


def extract_f1_inputs_at_time(
    series_df: pd.DataFrame,
    scores_df: pd.DataFrame | None,
    run_time: pd.Timestamp | str,
    *,
    assets: Sequence[str] | None = None,
    membership_df: pd.DataFrame | None = None,
    portfolio_status: Mapping[str, Any] | pd.DataFrame | None = None,
    sector_map: Mapping[str, int | float | str] | None = None,
    config: dict[str, Any] | None = None,
    assets_cfg: dict[str, Any] | None = None,
    rules_cfg: dict[str, Any] | None = None,
    allow_missing_membership: bool = False,
    enforce_oof_gap: bool = True,
    allow_live: bool = False,
    x1_history: Sequence[float] | np.ndarray | pd.Series | None = None,
    x1_threshold: float | None = None,
    gate_alts: bool = True,
    alt_history_years: Mapping[str, float] | None = None,
) -> tuple[dict[str, pd.DataFrame | None], dict[str, Any], dict[str, Any]]:
    """Extract exact F1 wiring inputs ``(score_inputs, raw_inputs, meta)`` strictly at ``run_time``."""
    rt = _to_utc_ts(run_time)
    cfg = config if config is not None else load_f1_config()
    acfg = assets_cfg if assets_cfg is not None else load_assets_config()
    rcfg = rules_cfg if rules_cfg is not None else load_rules_config()
    crypto_core, crypto_alts = _resolve_crypto_sets(acfg)

    score_inputs = _extract_upstream_score_dict(
        scores_df,
        rt,
        enforce_oof_gap=enforce_oof_gap,
        allow_live=allow_live,
    )

    # Determine causal X1 score & alt-coin unlock state
    pair_vals, pair_miss, _ = _summarize_model_outputs(score_inputs)
    x1_pair = ("X1", "crypto_macro_risk")
    x1_score = pair_vals[x1_pair] if pair_miss[x1_pair] == 0.0 else None
    x1_mflag = int(pair_miss[x1_pair])
    top_pct = float(
        rcfg.get("alt_coins", {}).get(
            "unlock_crypto_risk_top_percentile",
            cfg.get("selection", {}).get("alt_unlock_top_percentile", 0.40),
        )
    )
    alts_unlocked = is_alt_coins_unlocked(
        x1_score,
        x1_missing_flag=x1_mflag,
        x1_history=x1_history,
        x1_threshold=x1_threshold,
        top_percentile=top_pct,
    )
    min_alt_years = float(rcfg.get("filters", {}).get("min_alt_coin_history_years", 3.0))

    # Resolve candidate assets & enforce PIT S&P 500 membership on equities
    pit_members, pit_sectors = filter_pit_sp500_members(rt, membership_df, series_df=series_df)
    has_pit_membership = (membership_df is not None and not membership_df.empty) or (
        not series_df.empty and (series_df["field"] == "sp500_member").any()
    )

    merged_sectors: dict[str, int | float | str] = dict(pit_sectors)
    if sector_map is not None:
        merged_sectors.update(sector_map)

    if assets is None:
        if has_pit_membership:
            eq_candidates = sorted(pit_members)
        elif allow_missing_membership:
            commodities = set(acfg.get("commodities", {}).values())
            macro_ids = {"MACRO", *acfg.get("gdp_economies", [])}
            all_ids = set(series_df["asset_id"].astype(str).unique()) if not series_df.empty else set()
            eq_candidates = sorted(
                a
                for a in all_ids
                if a not in commodities and a not in macro_ids and not _is_crypto_symbol(a, crypto_core, crypto_alts)
            )
        else:
            raise ValueError(
                "PIT S&P 500 membership is required for F1 real-data feature extraction. "
                "Provide membership_df or series_df rows with field='sp500_member', or set "
                "allow_missing_membership=True for fake-data smoke tests only."
            )
        cr_candidates = sorted(crypto_core | crypto_alts)
        candidate_list = eq_candidates + cr_candidates
    else:
        candidate_list = [str(a) for a in assets]
        if not has_pit_membership and not allow_missing_membership:
            eq_present = [a for a in candidate_list if not _is_crypto_symbol(a, crypto_core, crypto_alts)]
            if eq_present:
                raise ValueError(
                    "PIT S&P 500 membership is required when equities are present in F1. "
                    "Pass membership_df or allow_missing_membership=True for smoke tests only."
                )

    eligible_assets: list[str] = []
    for aid in candidate_list:
        if _is_crypto_symbol(aid, crypto_core, crypto_alts):
            is_alt = aid not in crypto_core
            if is_alt and gate_alts:
                if not alts_unlocked:
                    continue
                if alt_history_years is not None and float(alt_history_years.get(aid, 0.0)) < min_alt_years:
                    continue
            eligible_assets.append(aid)
        else:
            if has_pit_membership:
                if aid not in pit_members:
                    continue
            eligible_assets.append(aid)

    benchmark = str(cfg.get("features", {}).get("benchmark_asset", acfg.get("benchmarks", {}).get("sp500", "SPY")))
    sp500_change = compute_sp500_change_at_time(series_df, rt, benchmark=benchmark)
    asset_features_df = compute_asset_features_at_time(
        series_df,
        rt,
        eligible_assets,
        sector_map=merged_sectors,
        sp500_change=sp500_change,
        assets_cfg=acfg,
    )
    raw_inputs: dict[str, Any] = {
        "asset_features": asset_features_df,
        "sp500_change": sp500_change,
        "portfolio_status": portfolio_status,
    }
    meta = {
        "run_time": rt,
        "x1_score": x1_score,
        "x1_missing_flag": x1_mflag,
        "alts_unlocked": alts_unlocked,
        "has_pit_membership": has_pit_membership,
        "n_eligible_assets": len(eligible_assets),
    }
    return score_inputs, raw_inputs, meta


def returns_to_relevance_grades(
    y_cont: np.ndarray,
    groups: Sequence[int] | np.ndarray,
    *,
    n_levels: int = 5,
) -> np.ndarray:
    """Convert continuous future returns into integer cross-sectional relevance grades ``0..n_levels-1``."""
    y = np.asarray(y_cont, dtype=np.float64)
    grp = np.asarray(groups, dtype=np.int64)
    if int(np.sum(grp)) != y.shape[0]:
        raise ValueError(f"sum(groups)={int(np.sum(grp))} does not match len(y)={y.shape[0]}.")
    if n_levels < 2:
        raise ValueError("n_levels must be >= 2.")

    rel = np.zeros(y.shape[0], dtype=np.int32)
    offset = 0
    for g in grp:
        g_int = int(g)
        if g_int <= 0:
            continue
        seg = y[offset : offset + g_int]
        if g_int == 1 or not np.all(np.isfinite(seg)) or float(np.ptp(seg)) <= 1e-12:
            # Handle partial NaNs safely: rank finite values, assign 0 to non-finite
            finite_mask = np.isfinite(seg)
            if int(finite_mask.sum()) >= 2 and float(np.ptp(seg[finite_mask])) > 1e-12:
                ranks = pd.Series(seg[finite_mask]).rank(method="average", ascending=True).to_numpy()
                scaled = (ranks - 1.0) / max(len(ranks) - 1.0, 1.0)
                rel_slice = np.zeros(g_int, dtype=np.int32)
                rel_slice[finite_mask] = np.clip(
                    np.floor(scaled * n_levels).astype(np.int32), 0, n_levels - 1
                )
                rel[offset : offset + g_int] = rel_slice
            else:
                rel[offset : offset + g_int] = 0
        else:
            ranks = pd.Series(seg).rank(method="average", ascending=True).to_numpy()
            scaled = (ranks - 1.0) / max(g_int - 1.0, 1.0)
            rel[offset : offset + g_int] = np.clip(
                np.floor(scaled * n_levels).astype(np.int32), 0, n_levels - 1
            )
        offset += g_int
    return rel


def compute_ranking_metrics(
    y_true_cont: np.ndarray,
    y_pred: np.ndarray,
    groups: Sequence[int] | np.ndarray,
    *,
    y_rel: np.ndarray | None = None,
    n_levels: int = 5,
    k: int = 5,
) -> dict[str, float]:
    """Compute mean cross-sectional NDCG@k and Spearman rank correlation across groups."""
    y_c = np.asarray(y_true_cont, dtype=np.float64)
    p = np.asarray(y_pred, dtype=np.float64)
    grp = np.asarray(groups, dtype=np.int64)
    rel = (
        np.asarray(y_rel, dtype=np.int32)
        if y_rel is not None
        else returns_to_relevance_grades(y_c, grp, n_levels=n_levels)
    )

    ndcgs: list[float] = []
    spearmans: list[float] = []
    offset = 0
    for g in grp:
        g_int = int(g)
        y_seg = y_c[offset : offset + g_int]
        r_seg = rel[offset : offset + g_int]
        p_seg = p[offset : offset + g_int]
        offset += g_int
        if g_int < 2:
            continue
        if float(np.sum(r_seg)) > 0.0:
            ndcgs.append(float(ndcg_score([r_seg], [p_seg], k=min(k, g_int))))
        if float(np.ptp(y_seg)) > 1e-12 and float(np.ptp(p_seg)) > 1e-12:
            corr = spearmanr(y_seg, p_seg).statistic
            if corr is not None and np.isfinite(float(corr)):
                spearmans.append(float(corr))
        elif float(np.ptp(y_seg)) > 1e-12:
            spearmans.append(0.0)

    return {
        f"ndcg_at_{k}": float(np.mean(ndcgs)) if ndcgs else 0.0,
        "spearman": float(np.mean(spearmans)) if spearmans else 0.0,
        "n_groups_evaluated": float(len(ndcgs)),
    }


def build_f1_dataset_from_tables(
    series_df: pd.DataFrame,
    scores_df: pd.DataFrame | None,
    labels_df: pd.DataFrame,
    *,
    membership_df: pd.DataFrame | None = None,
    portfolio_status_by_time: Mapping[pd.Timestamp, Mapping[str, Any] | pd.DataFrame] | None = None,
    sector_map: Mapping[str, int | float | str] | None = None,
    config: dict[str, Any] | None = None,
    assets_cfg: dict[str, Any] | None = None,
    rules_cfg: dict[str, Any] | None = None,
    max_run_times: int | None = None,
    max_label_end_time: pd.Timestamp | str | None = None,
    min_group_size: int = 2,
    allow_missing_membership: bool = False,
    enforce_oof_gap: bool = True,
    allow_live: bool = False,
    gate_alts: bool = True,
    alt_history_years: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Build strictly causal cross-sectional LightGBM ranking dataset from contract tables."""
    cfg = config if config is not None else load_f1_config()
    acfg = assets_cfg if assets_cfg is not None else load_assets_config()
    rcfg = rules_cfg if rules_cfg is not None else load_rules_config()
    crypto_core, crypto_alts = _resolve_crypto_sets(acfg)

    if scores_df is not None and not scores_df.empty:
        sub_scores = scores_df.loc[scores_df["model_id"].isin(F1_UPSTREAM_MODELS)].copy()
        if not sub_scores.empty:
            validate_scores(sub_scores, enforce_oof_gap=enforce_oof_gap, allow_live=allow_live)
    else:
        sub_scores = pd.DataFrame()

    lcfg = cfg.get("labels", {})
    eq_label = str(lcfg.get("equity_label_name", "scaled_5d_return"))
    cr_label = str(lcfg.get("crypto_label_name", "scaled_7d_return"))
    n_levels = int(lcfg.get("n_relevance_levels", 5))
    top_pct = float(rcfg.get("alt_coins", {}).get("unlock_crypto_risk_top_percentile", 0.40))

    lbl = labels_df.copy()
    if lbl.empty:
        raise ValueError("labels_df is empty; cannot build F1 ranking dataset.")
    lbl["run_time"] = pd.to_datetime(lbl["run_time"], utc=True)
    lbl["label_end_time"] = pd.to_datetime(lbl["label_end_time"], utc=True)

    is_cr_lbl = lbl["asset_id"].astype(str).apply(lambda a: _is_crypto_symbol(a, crypto_core, crypto_alts))
    keep_mask = ((~is_cr_lbl) & (lbl["label_name"] == eq_label)) | (
        is_cr_lbl & (lbl["label_name"] == cr_label)
    )
    lbl = lbl.loc[keep_mask & lbl["value"].notna() & np.isfinite(lbl["value"])].copy()
    if max_label_end_time is not None:
        cutoff = _to_utc_ts(max_label_end_time)
        lbl = lbl.loc[lbl["label_end_time"] <= cutoff].copy()
    if lbl.empty:
        raise ValueError(f"No valid F1 labels matched equity='{eq_label}', crypto='{cr_label}'.")

    # Pre-index causal X1 history (strictly <= run_time at each cross-section)
    x1_rows = (
        sub_scores.loc[
            (sub_scores["model_id"] == "X1")
            & (sub_scores["output_name"] == "crypto_macro_risk")
            & (sub_scores["missing_flag"] == 0)
        ]
        .sort_values("run_time")
        .copy()
        if not sub_scores.empty
        else pd.DataFrame()
    )

    sorted_rts = sorted(pd.Timestamp(t).tz_convert("UTC") for t in lbl["run_time"].unique())
    if max_run_times is not None and max_run_times > 0:
        sorted_rts = sorted_rts[-max_run_times:]

    x_blocks: list[np.ndarray] = []
    y_blocks: list[np.ndarray] = []
    groups: list[int] = []
    out_rts: list[pd.Timestamp] = []
    out_aids: list[str] = []
    x1_train_hist: list[float] = []

    for rt in sorted_rts:
        grp_lbl = lbl.loc[lbl["run_time"] == rt].sort_values("asset_id")
        if len(grp_lbl) < min_group_size:
            continue
        lbl_assets = grp_lbl["asset_id"].astype(str).tolist()
        lbl_map = dict(zip(lbl_assets, grp_lbl["value"].to_numpy(dtype=np.float64)))

        # Strictly causal X1 history: ONLY run_times <= rt
        if not x1_rows.empty:
            x1_past = x1_rows.loc[x1_rows["run_time"] <= rt, "value"].to_numpy(dtype=np.float64)
            x1_past = x1_past[np.isfinite(x1_past)]
        else:
            x1_past = np.array([], dtype=np.float64)

        pf_status = portfolio_status_by_time.get(rt) if portfolio_status_by_time else None
        score_in, raw_in, meta = extract_f1_inputs_at_time(
            series_df,
            sub_scores,
            rt,
            assets=lbl_assets,
            membership_df=membership_df,
            portfolio_status=pf_status,
            sector_map=sector_map,
            config=cfg,
            assets_cfg=acfg,
            rules_cfg=rcfg,
            allow_missing_membership=allow_missing_membership,
            enforce_oof_gap=enforce_oof_gap,
            allow_live=allow_live,
            x1_history=x1_past,
            gate_alts=gate_alts,
            alt_history_years=alt_history_years,
        )
        asset_meta, x_mat, _ = assemble_feature_matrix(
            rt,
            score_in,
            raw_in,
            assets_cfg=acfg,
            sector_map=sector_map,
        )
        if len(asset_meta) < min_group_size:
            continue

        aids = asset_meta["asset_id"].tolist()
        y_vec = np.array([lbl_map[a] for a in aids], dtype=np.float64)
        x_blocks.append(x_mat)
        y_blocks.append(y_vec)
        groups.append(len(aids))
        out_rts.extend([rt] * len(aids))
        out_aids.extend(aids)
        if meta["x1_score"] is not None and meta["x1_missing_flag"] == 0:
            x1_train_hist.append(float(meta["x1_score"]))

    if not groups:
        raise ValueError("No valid cross-sectional groups produced for F1 dataset.")

    x_all = np.concatenate(x_blocks, axis=0)
    y_all = np.concatenate(y_blocks, axis=0)
    grp_arr = np.asarray(groups, dtype=np.int32)
    y_rel = returns_to_relevance_grades(y_all, grp_arr, n_levels=n_levels)
    x1_thresh = compute_x1_unlock_threshold(x1_train_hist, top_percentile=top_pct)

    return {
        "X": x_all,
        "y": y_all,
        "y_rel": y_rel,
        "groups": grp_arr,
        "run_times": out_rts,
        "asset_ids": out_aids,
        "feature_names": list(F1_FEATURE_NAMES),
        "trained_through": max(out_rts) if out_rts else None,
        "x1_history": x1_train_hist,
        "x1_unlock_threshold": x1_thresh,
    }
