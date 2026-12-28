"""Point-in-time dataset builder for Model X2 (Consumer well-being — VSSM).

Matches contracts.wiring.WIRING_TABLE["X2"] verbatim:
  - upstream_scores: ()
  - raw_inputs: ("dollar_value", "sofr", "inflation", "global_liquidity",
                 "real_estate", "unemployment", "interest_rate_movement",
                 "sentiment_positioning")
  - output_names: ("consumer_wellbeing",)
  - output: 1 scalar row per run_time (asset_id="MACRO")
  - purge_gap_trading_days: 10

All macro series are collapsed to first-published values (earliest known_time per
(asset_id, field, event_time)) and strictly filtered to known_time <= run_time.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd

from contracts.asof import filter_pit
from contracts.schemas import SERIES_COLUMNS
from contracts.validators import _to_utc_ts
from contracts.wiring import WIRING_TABLE, validate_wiring_inputs

X2_RAW_KEYS: tuple[str, ...] = WIRING_TABLE["X2"].raw_inputs
X2_UPSTREAM_SCORES: tuple[str, ...] = WIRING_TABLE["X2"].upstream_scores

X2_FEATURE_NAMES: tuple[str, ...] = (
    "dxy",
    "sofr",
    "us_cpi_yoy",
    "global_liquidity",
    "us_real_estate",
    "us_unemployment",
    "us_10y_yield",
    "us_2y_yield",
    "fed_funds_rate",
    "aaii_bull_bear",
    "fear_greed_index",
    "cftc_sp500_net_pos",
    "cftc_btc_net_pos",
    "consumer_sentiment_umich",
)

X2_DEFAULT_REFERENCE_FIELD = "consumer_sentiment_umich"


def _empty_series_df() -> pd.DataFrame:
    df = pd.DataFrame(columns=list(SERIES_COLUMNS))
    df["event_time"] = pd.Series(dtype="datetime64[ns, UTC]")
    df["known_time"] = pd.Series(dtype="datetime64[ns, UTC]")
    df["value"] = pd.Series(dtype="float64")
    return df


def _first_published_pit(df: pd.DataFrame | None, run_time: pd.Timestamp) -> pd.DataFrame:
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return _empty_series_df()
    pit = filter_pit(df, run_time, time_col="known_time", reject_future=False)
    if pit.empty:
        return _empty_series_df()
    return (
        pit.sort_values(["asset_id", "field", "event_time", "known_time", "source", "value"])
        .drop_duplicates(subset=["asset_id", "field", "event_time"], keep="first")
        .reset_index(drop=True)
    )


def _ts_array_ns(ser: pd.Series) -> np.ndarray:
    return pd.to_datetime(ser, utc=True).astype("datetime64[ns, UTC]").astype("int64").to_numpy()


def _sample_causal_sequence(
    df: pd.DataFrame,
    field: str,
    run_time: pd.Timestamp,
    seq_len: int,
    step_days: int,
    *,
    asset_id: str | None = "MACRO",
) -> tuple[np.ndarray, np.ndarray]:
    """Return oldest-to-newest causal sequence ending at run_time of shape (seq_len,)."""
    out_v = np.zeros(seq_len, dtype=np.float32)
    out_m = np.ones(seq_len, dtype=np.float32)
    if df.empty:
        return out_v, out_m

    mask = df["field"] == field
    if asset_id is not None:
        mask = mask & (df["asset_id"] == asset_id)
    sub = df.loc[mask]
    if sub.empty:
        return out_v, out_m

    vals = pd.to_numeric(sub["value"], errors="coerce").to_numpy(dtype=np.float64)
    k_ns = _ts_array_ns(sub["known_time"])
    valid = np.isfinite(vals)
    if not np.any(valid):
        return out_v, out_m

    k_ns = k_ns[valid]
    vals = vals[valid]
    order = np.argsort(k_ns, kind="mergesort")
    k_ns = k_ns[order]
    vals = vals[order]

    rt_ns = int(_to_utc_ts(run_time).value)
    step_ns = int(pd.Timedelta(days=step_days).value)
    for t in range(seq_len):
        # t = 0 is oldest, t = seq_len - 1 is run_time
        lag_steps = (seq_len - 1) - t
        cutoff = rt_ns - lag_steps * step_ns
        idx = int(np.searchsorted(k_ns, cutoff, side="right")) - 1
        if idx >= 0:
            v = float(vals[idx])
            if np.isfinite(v):
                out_v[t] = np.float32(v)
                out_m[t] = 0.0
    return out_v, out_m


def _get_field_cfg(config: dict[str, Any] | None) -> dict[str, Any]:
    inp = (config or {}).get("inputs", {})
    return {
        "seq_len": int(inp.get("seq_len", 32)),
        "step_days": int(inp.get("step_days", 2)),
        "dollar_field": str(inp.get("dollar_field", "dxy")),
        "sofr_field": str(inp.get("sofr_field", "sofr")),
        "inflation_field": str(inp.get("inflation_field", "us_cpi_yoy")),
        "global_liquidity_field": str(inp.get("global_liquidity_field", "global_liquidity")),
        "real_estate_field": str(inp.get("real_estate_field", "us_real_estate")),
        "unemployment_field": str(inp.get("unemployment_field", "us_unemployment")),
        "rate_fields": tuple(inp.get("rate_fields", ("us_10y_yield", "us_2y_yield", "fed_funds_rate"))),
        "sentiment_fields": tuple(
            inp.get(
                "sentiment_fields",
                (
                    "aaii_bull_bear",
                    "fear_greed_index",
                    "cftc_sp500_net_pos",
                    "cftc_btc_net_pos",
                    "consumer_sentiment_umich",
                ),
            )
        ),
    }


def x2_feature_names(config: dict[str, Any] | None = None) -> tuple[str, ...]:
    """Ordered feature names produced for Model X2."""
    fc = _get_field_cfg(config)
    return (
        fc["dollar_field"],
        fc["sofr_field"],
        fc["inflation_field"],
        fc["global_liquidity_field"],
        fc["real_estate_field"],
        fc["unemployment_field"],
        *fc["rate_fields"],
        *fc["sentiment_fields"],
    )


def extract_x2_inputs_from_tables(
    series_df: pd.DataFrame,
    run_time: pd.Timestamp | str,
    config: dict[str, Any] | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Slice strictly causal MACRO series matching X2's exact wiring table."""
    rt = _to_utc_ts(run_time)
    fc = _get_field_cfg(config)
    pit = (
        filter_pit(series_df, rt, time_col="known_time", reject_future=False)
        if not series_df.empty
        else _empty_series_df()
    )
    macro_pit = pit.loc[pit["asset_id"] == "MACRO"]

    raw_inputs: dict[str, pd.DataFrame] = {
        "dollar_value": macro_pit.loc[macro_pit["field"] == fc["dollar_field"]].copy(),
        "sofr": macro_pit.loc[macro_pit["field"] == fc["sofr_field"]].copy(),
        "inflation": macro_pit.loc[macro_pit["field"] == fc["inflation_field"]].copy(),
        "global_liquidity": macro_pit.loc[macro_pit["field"] == fc["global_liquidity_field"]].copy(),
        "real_estate": macro_pit.loc[macro_pit["field"] == fc["real_estate_field"]].copy(),
        "unemployment": macro_pit.loc[macro_pit["field"] == fc["unemployment_field"]].copy(),
        "interest_rate_movement": macro_pit.loc[macro_pit["field"].isin(fc["rate_fields"])].copy(),
        "sentiment_positioning": macro_pit.loc[macro_pit["field"].isin(fc["sentiment_fields"])].copy(),
    }
    return {}, raw_inputs


def inputs_to_x2_tensors(
    score_inputs: dict[str, Any] | None,
    raw_inputs: dict[str, Any] | None,
    run_time: pd.Timestamp | str,
    config: dict[str, Any] | None = None,
    *,
    strict_required: bool = True,
) -> dict[str, np.ndarray]:
    """Convert X2 wiring inputs into causal sequence arrays (seq_len, n_features) at run_time."""
    rt = _to_utc_ts(run_time)
    s_in = score_inputs or {}
    r_in = raw_inputs or {}
    validate_wiring_inputs(
        "X2",
        score_models=s_in.keys(),
        raw_input_keys=r_in.keys(),
        strict_required=strict_required,
    )

    fc = _get_field_cfg(config)
    seq_len = fc["seq_len"]
    step_days = fc["step_days"]

    dollar_df = _first_published_pit(r_in.get("dollar_value"), rt)
    sofr_df = _first_published_pit(r_in.get("sofr"), rt)
    infl_df = _first_published_pit(r_in.get("inflation"), rt)
    liq_df = _first_published_pit(r_in.get("global_liquidity"), rt)
    re_df = _first_published_pit(r_in.get("real_estate"), rt)
    unemp_df = _first_published_pit(r_in.get("unemployment"), rt)
    rates_df = _first_published_pit(r_in.get("interest_rate_movement"), rt)
    sent_df = _first_published_pit(r_in.get("sentiment_positioning"), rt)

    pairs: list[tuple[np.ndarray, np.ndarray]] = [
        _sample_causal_sequence(dollar_df, fc["dollar_field"], rt, seq_len, step_days),
        _sample_causal_sequence(sofr_df, fc["sofr_field"], rt, seq_len, step_days),
        _sample_causal_sequence(infl_df, fc["inflation_field"], rt, seq_len, step_days),
        _sample_causal_sequence(liq_df, fc["global_liquidity_field"], rt, seq_len, step_days),
        _sample_causal_sequence(re_df, fc["real_estate_field"], rt, seq_len, step_days),
        _sample_causal_sequence(unemp_df, fc["unemployment_field"], rt, seq_len, step_days),
    ]
    for rf in fc["rate_fields"]:
        pairs.append(_sample_causal_sequence(rates_df, rf, rt, seq_len, step_days))
    for sf in fc["sentiment_fields"]:
        pairs.append(_sample_causal_sequence(sent_df, sf, rt, seq_len, step_days))

    x = np.stack([p[0] for p in pairs], axis=-1).astype(np.float32)  # (seq_len, D)
    m = np.stack([p[1] for p in pairs], axis=-1).astype(np.float32)  # (seq_len, D)
    all_missing = bool(np.all(m > 0.5))
    return {"x": x, "m": m, "all_missing": np.array(all_missing, dtype=bool)}


def build_x2_dataset_from_tables(
    series_df: pd.DataFrame,
    config: dict[str, Any],
    *,
    run_times: Iterable[pd.Timestamp | str] | None = None,
    max_run_time: pd.Timestamp | str | None = None,
    max_samples: int | None = None,
) -> dict[str, Any]:
    """Construct strictly causal sequence dataset for unsupervised Model X2 training."""
    if series_df.empty:
        raise ValueError("Cannot build X2 dataset from an empty series table.")

    feat_names = x2_feature_names(config)
    ref_field = str(config.get("reference_field", X2_DEFAULT_REFERENCE_FIELD))
    if ref_field not in feat_names:
        raise ValueError(f"X2 reference_field '{ref_field}' must be in feature names {feat_names}.")
    ref_idx = feat_names.index(ref_field)

    if run_times is None:
        macro_rows = series_df.loc[series_df["asset_id"] == "MACRO"]
        if not macro_rows.empty:
            all_ts = pd.to_datetime(macro_rows["known_time"], utc=True).drop_duplicates().sort_values()
        else:
            all_ts = pd.to_datetime(series_df["event_time"], utc=True).drop_duplicates().sort_values()
        grid = [pd.Timestamp(t).tz_convert("UTC") for t in all_ts]
    else:
        grid = sorted({_to_utc_ts(t) for t in run_times})

    if max_run_time is not None:
        cutoff = _to_utc_ts(max_run_time)
        grid = [t for t in grid if t <= cutoff]

    if not grid:
        raise ValueError("No valid run_times available to build X2 dataset.")

    if max_samples is not None and len(grid) > max_samples:
        grid = grid[-int(max_samples) :]

    xs, ms, ref_vs, ref_ms, rts = [], [], [], [], []
    for rt in grid:
        s_in, r_in = extract_x2_inputs_from_tables(series_df, rt, config)
        pack = inputs_to_x2_tensors(s_in, r_in, rt, config, strict_required=True)
        xs.append(pack["x"])
        ms.append(pack["m"])
        ref_vs.append(pack["x"][:, ref_idx].copy())
        ref_ms.append(pack["m"][:, ref_idx].copy())
        rts.append(rt)

    x_arr = np.stack(xs, axis=0)
    m_arr = np.stack(ms, axis=0)
    ref_v_arr = np.stack(ref_vs, axis=0)
    ref_m_arr = np.stack(ref_ms, axis=0)
    return {
        "x": x_arr,
        "m": m_arr,
        "ref_values": ref_v_arr,
        "ref_mask": ref_m_arr,
        "run_times": rts,
        "trained_through": max(rts),
    }
