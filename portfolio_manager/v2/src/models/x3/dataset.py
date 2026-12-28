"""Point-in-time dataset builder for Model X3 (Global health score — MAE).

Matches contracts.wiring.WIRING_TABLE["X3"] verbatim:
  - upstream_scores: ("P2",)
  - raw_inputs: FULL_MACRO_SET_RAW (all 16 macro raw keys)
  - output_names: ("global_health_1", "global_health_2", "global_health_3", "global_health_4")
  - output: 4 rows per run_time (asset_id="MACRO")
  - purge_gap_trading_days: 10

The sign-pinning reference series (``world_industrial_production``) is extracted
separately strictly from training-split PIT data and NEVER passed into model features
or ``raw_inputs``, keeping wiring compliance exact.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd

from contracts.asof import filter_pit
from contracts.schemas import SCORES_COLUMNS, SERIES_COLUMNS
from contracts.validators import _to_utc_ts, validate_scores
from contracts.wiring import FULL_MACRO_SET_RAW, WIRING_TABLE, validate_wiring_inputs

X3_RAW_KEYS: tuple[str, ...] = FULL_MACRO_SET_RAW
X3_UPSTREAM_SCORES: tuple[str, ...] = WIRING_TABLE["X3"].upstream_scores
X3_OUTPUT_NAMES: tuple[str, ...] = WIRING_TABLE["X3"].output_names

X3_INTL_ETFS: tuple[str, ...] = ("MCHI", "EWJ", "VGK", "EWU", "EWG", "INDA", "EWY", "EWC", "EWT")
X3_ECONOMIES: tuple[str, ...] = ("CN", "JP", "EU", "UK", "DE", "IN", "KR", "CA", "US", "TW")
DEFAULT_CRYPTOS: tuple[str, ...] = ("BTC/USD", "ETH/USD", "SOL/USD")
DEFAULT_DAT_STOCKS: tuple[str, ...] = ("MSTR", "COIN", "MARA", "RIOT", "CLSK")
X3_DEFAULT_REFERENCE_FIELD = "world_industrial_production"


def _empty_series_df() -> pd.DataFrame:
    df = pd.DataFrame(columns=list(SERIES_COLUMNS))
    df["event_time"] = pd.Series(dtype="datetime64[ns, UTC]")
    df["known_time"] = pd.Series(dtype="datetime64[ns, UTC]")
    df["value"] = pd.Series(dtype="float64")
    return df


def _empty_scores_df() -> pd.DataFrame:
    df = pd.DataFrame(columns=list(SCORES_COLUMNS))
    df["run_time"] = pd.Series(dtype="datetime64[ns, UTC]")
    df["trained_through"] = pd.Series(dtype="datetime64[ns, UTC]")
    df["value"] = pd.Series(dtype="float64")
    df["missing_flag"] = pd.Series(dtype="int8")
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


def _latest_known_pit(df: pd.DataFrame | None, run_time: pd.Timestamp) -> pd.DataFrame:
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return _empty_series_df()
    pit = filter_pit(df, run_time, time_col="known_time", reject_future=False)
    if pit.empty:
        return _empty_series_df()
    return (
        pit.sort_values(["asset_id", "field", "event_time", "known_time", "source", "value"])
        .drop_duplicates(subset=["asset_id", "field", "event_time"], keep="last")
        .reset_index(drop=True)
    )


def _ts_array_ns(ser: pd.Series) -> np.ndarray:
    return pd.to_datetime(ser, utc=True).astype("datetime64[ns, UTC]").astype("int64").to_numpy()


def _latest_field_value(
    df: pd.DataFrame,
    field: str,
    run_time: pd.Timestamp,
    *,
    asset_id: str | None = "MACRO",
    diff: bool = False,
) -> tuple[float, float]:
    """Return (value, missing_flag) using latest finite obs with known_time <= run_time."""
    if df.empty:
        return 0.0, 1.0
    mask = df["field"] == field
    if asset_id is not None:
        mask = mask & (df["asset_id"] == asset_id)
    sub = df.loc[mask].sort_values(["event_time", "known_time"])
    if sub.empty:
        return 0.0, 1.0
    vals = pd.to_numeric(sub["value"], errors="coerce").to_numpy(dtype=np.float64)
    k_ns = _ts_array_ns(sub["known_time"])
    valid = np.isfinite(vals)
    vals = vals[valid]
    k_ns = k_ns[valid]
    if vals.size == 0:
        return 0.0, 1.0

    rt_ns = int(_to_utc_ts(run_time).value)
    keep = k_ns <= rt_ns
    vals = vals[keep]
    if diff:
        if vals.size < 2:
            return 0.0, 1.0
        dv = float(vals[-1] - vals[-2])
        return (dv, 0.0) if np.isfinite(dv) else (0.0, 1.0)
    if vals.size == 0:
        return 0.0, 1.0
    v = float(vals[-1])
    return (v, 0.0) if np.isfinite(v) else (0.0, 1.0)


def _horizon_log_return(
    df: pd.DataFrame,
    asset_id: str,
    run_time: pd.Timestamp,
    horizon_days: int = 5,
) -> tuple[float, float]:
    """Compute strictly causal log return close(t) - close(t - horizon_days)."""
    if df.empty:
        return 0.0, 1.0
    sub = df.loc[(df["asset_id"] == asset_id) & (df["field"] == "close_1d")].sort_values(
        ["event_time", "known_time"]
    )
    if len(sub) < 2:
        return 0.0, 1.0
    px = pd.to_numeric(sub["value"], errors="coerce").to_numpy(dtype=np.float64)
    k_ns = _ts_array_ns(sub["known_time"])
    good = np.isfinite(px) & (px > 0.0)
    px = px[good]
    k_ns = k_ns[good]
    if px.size < 2:
        return 0.0, 1.0

    order = np.argsort(k_ns, kind="mergesort")
    k_ns = k_ns[order]
    px = px[order]

    rt_ns = int(_to_utc_ts(run_time).value)
    idx_now = int(np.searchsorted(k_ns, rt_ns, side="right")) - 1
    if idx_now < 1:
        return 0.0, 1.0
    cutoff_prev = rt_ns - int(pd.Timedelta(days=horizon_days).value)
    idx_prev = int(np.searchsorted(k_ns, cutoff_prev, side="right")) - 1
    if idx_prev < 0:
        idx_prev = max(idx_now - 1, 0)
    if idx_prev == idx_now:
        idx_prev = idx_now - 1
    ret = float(np.log(px[idx_now] / px[idx_prev]))
    return (ret, 0.0) if np.isfinite(ret) else (0.0, 1.0)


def _cross_sectional_median(
    df: pd.DataFrame,
    field: str,
    run_time: pd.Timestamp,
    *,
    asset_ids: tuple[str, ...] | None = None,
) -> tuple[float, float]:
    """Latest finite cross-sectional median across assets at or before run_time."""
    if df.empty:
        return 0.0, 1.0
    mask = df["field"] == field
    if asset_ids is not None:
        mask = mask & df["asset_id"].isin(asset_ids)
    sub = df.loc[mask].copy()
    if sub.empty:
        return 0.0, 1.0
    sub["_val"] = pd.to_numeric(sub["value"], errors="coerce")
    sub = sub.loc[np.isfinite(sub["_val"])]
    if sub.empty:
        return 0.0, 1.0
    sub["_k_ns"] = _ts_array_ns(sub["known_time"])
    rt_ns = int(_to_utc_ts(run_time).value)
    sub = sub.loc[sub["_k_ns"] <= rt_ns]
    if sub.empty:
        return 0.0, 1.0
    latest = sub.sort_values(["asset_id", "event_time", "_k_ns"]).drop_duplicates(
        subset=["asset_id"], keep="last"
    )
    med = float(latest["_val"].median())
    return (med, 0.0) if np.isfinite(med) else (0.0, 1.0)


def _extract_p2_features(
    score_inputs: dict[str, Any] | None,
    run_time: pd.Timestamp,
    intl_etfs: tuple[str, ...],
) -> tuple[list[tuple[float, float]], bool]:
    """Extract 9 per-ETF P2 scores + cross-sectional P2 mean strictly <= run_time.

    Whenever a latest P2 row has missing_flag == 1 or non-finite value, its slot is
    (0.0, 1.0) and the raw value is completely discarded.
    """
    n_slots = len(intl_etfs) + 1
    empty = [(0.0, 1.0)] * n_slots
    if not score_inputs:
        return empty, True

    p2_df = score_inputs.get("P2")
    if p2_df is None or not isinstance(p2_df, pd.DataFrame) or p2_df.empty:
        return empty, True

    sub = p2_df.loc[p2_df["model_id"].astype(str) == "P2"].copy()
    if "output_name" in sub.columns:
        sub = sub.loc[sub["output_name"].astype(str) == "intl_etf_score"]
    if sub.empty:
        return empty, True

    rt = _to_utc_ts(run_time)
    pit = filter_pit(sub, rt, time_col="run_time", reject_future=False)
    if pit.empty:
        return empty, True

    # Always inspect the latest row per asset_id so a newer missing_flag=1 overrides older rows
    latest_per_asset = (
        pit.sort_values(["run_time", "trained_through"])
        .drop_duplicates(subset=["asset_id"], keep="last")
    )

    slot_map: dict[str, tuple[float, float]] = {}
    valid_vals: list[float] = []
    for row in latest_per_asset.itertuples(index=False):
        aid = str(row.asset_id)
        mf = int(row.missing_flag) if pd.notna(row.missing_flag) else 1
        val = float(row.value) if pd.notna(row.value) else float("nan")
        if mf == 0 and np.isfinite(val):
            slot_map[aid] = (val, 0.0)
            valid_vals.append(val)
        else:
            slot_map[aid] = (0.0, 1.0)

    pairs: list[tuple[float, float]] = []
    for etf in intl_etfs:
        pairs.append(slot_map.get(etf, (0.0, 1.0)))

    if valid_vals:
        p2_mean = float(np.mean(valid_vals))
        pairs.append((p2_mean, 0.0) if np.isfinite(p2_mean) else (0.0, 1.0))
        return pairs, False
    pairs.append((0.0, 1.0))
    return pairs, True


def x3_feature_names(config: dict[str, Any] | None = None) -> tuple[str, ...]:
    """Ordered feature names for Model X3 (FULL_MACRO_SET_RAW + P2)."""
    cfg = config or {}
    inp = cfg.get("inputs", {})
    intl_etfs = tuple(cfg.get("intl_etfs", X3_INTL_ETFS))
    economies = tuple(cfg.get("economies", X3_ECONOMIES))
    cryptos = tuple(inp.get("cryptos", DEFAULT_CRYPTOS))
    dat_stocks = tuple(inp.get("dat_stocks", DEFAULT_DAT_STOCKS))
    rate_fields = tuple(inp.get("rate_fields", ("us_10y_yield", "us_2y_yield", "fed_funds_rate")))
    sent_fields = tuple(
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
    )
    names: list[str] = [
        str(inp.get("dollar_field", "dxy")),
        *rate_fields,
        str(inp.get("real_estate_field", "us_real_estate")),
        str(inp.get("etf_flow_field", "crypto_etf_net_flow")),
        *[f"crypto_ret_{c}" for c in cryptos],
        "earnings_median_eps",
        *[f"dat_ret_{s}" for s in dat_stocks],
        str(inp.get("move_field", "move_index")),
        *sent_fields,
        str(inp.get("sofr_field", "sofr")),
        str(inp.get("inflation_field", "us_cpi_yoy")),
        str(inp.get("global_liquidity_field", "global_liquidity")),
        str(inp.get("fomc_field", "fomc_tone")),
        "us_cpi_diff",
        str(inp.get("us_gdp_field", "us_gdp_qoq")),
        str(inp.get("unemployment_field", "us_unemployment")),
        str(inp.get("foreign_cb_rate_field", "foreign_cb_rate")),
        str(inp.get("foreign_cb_sentiment_field", "foreign_cb_sentiment")),
        "gdp_first_pub_median",
        *[f"policy_rate_{e}" for e in economies],
        *[f"p2_{etf}" for etf in intl_etfs],
        "p2_mean",
    ]
    return tuple(names)


def extract_x3_inputs_from_tables(
    series_df: pd.DataFrame,
    scores_df: pd.DataFrame | None,
    run_time: pd.Timestamp | str,
    config: dict[str, Any] | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Slice strictly causal series and P2 score rows matching X3's exact wiring table."""
    rt = _to_utc_ts(run_time)
    cfg = config or {}
    inp = cfg.get("inputs", {})
    economies = tuple(cfg.get("economies", X3_ECONOMIES))
    cryptos = tuple(inp.get("cryptos", DEFAULT_CRYPTOS))
    dat_stocks = tuple(inp.get("dat_stocks", DEFAULT_DAT_STOCKS))
    rate_fields = list(inp.get("rate_fields", ["us_10y_yield", "us_2y_yield", "fed_funds_rate"]))
    sent_fields = list(
        inp.get(
            "sentiment_fields",
            [
                "aaii_bull_bear",
                "fear_greed_index",
                "cftc_sp500_net_pos",
                "cftc_btc_net_pos",
                "consumer_sentiment_umich",
            ],
        )
    )

    dollar_field = str(inp.get("dollar_field", "dxy"))
    move_field = str(inp.get("move_field", "move_index"))
    sofr_field = str(inp.get("sofr_field", "sofr"))
    etf_field = str(inp.get("etf_flow_field", "crypto_etf_net_flow"))
    liq_field = str(inp.get("global_liquidity_field", "global_liquidity"))
    infl_field = str(inp.get("inflation_field", "us_cpi_yoy"))
    re_field = str(inp.get("real_estate_field", "us_real_estate"))
    unemp_field = str(inp.get("unemployment_field", "us_unemployment"))
    fomc_field = str(inp.get("fomc_field", "fomc_tone"))
    fcb_rate_field = str(inp.get("foreign_cb_rate_field", "foreign_cb_rate"))
    fcb_sent_field = str(inp.get("foreign_cb_sentiment_field", "foreign_cb_sentiment"))
    policy_rate_field = str(inp.get("policy_rate_field", "policy_rate"))
    us_gdp_field = str(inp.get("us_gdp_field", "us_gdp_qoq"))
    gdp_field = str(inp.get("gdp_field", "gdp_first_pub"))
    earnings_field = str(inp.get("earnings_field", "eps_actual"))

    pit = (
        filter_pit(series_df, rt, time_col="known_time", reject_future=False)
        if not series_df.empty
        else _empty_series_df()
    )
    macro_pit = pit.loc[pit["asset_id"] == "MACRO"]

    raw_inputs: dict[str, pd.DataFrame] = {
        "dollar_value": macro_pit.loc[macro_pit["field"] == dollar_field].copy(),
        "interest_rate_movement": macro_pit.loc[macro_pit["field"].isin(rate_fields)].copy(),
        "real_estate": macro_pit.loc[macro_pit["field"] == re_field].copy(),
        "etf_positioning": macro_pit.loc[macro_pit["field"] == etf_field].copy(),
        "crypto_performance": pit.loc[pit["asset_id"].isin(cryptos) & (pit["field"] == "close_1d")].copy(),
        "earnings": pit.loc[pit["field"] == earnings_field].copy(),
        "dat_prices": pit.loc[pit["asset_id"].isin(dat_stocks) & (pit["field"] == "close_1d")].copy(),
        "move_index": macro_pit.loc[macro_pit["field"] == move_field].copy(),
        "sentiment_positioning": macro_pit.loc[macro_pit["field"].isin(sent_fields)].copy(),
        "sofr": macro_pit.loc[macro_pit["field"] == sofr_field].copy(),
        "inflation": macro_pit.loc[macro_pit["field"] == infl_field].copy(),
        "global_liquidity": macro_pit.loc[macro_pit["field"] == liq_field].copy(),
        "fomc": macro_pit.loc[macro_pit["field"] == fomc_field].copy(),
        "cpi": macro_pit.loc[macro_pit["field"].isin([infl_field, us_gdp_field])].copy(),
        "unemployment": macro_pit.loc[macro_pit["field"] == unemp_field].copy(),
        "foreign_cb_sentiment_and_rates": pit.loc[
            ((pit["asset_id"] == "MACRO") & pit["field"].isin([fcb_rate_field, fcb_sent_field, us_gdp_field]))
            | (pit["asset_id"].isin(economies) & pit["field"].isin([policy_rate_field, gdp_field]))
        ].copy(),
    }

    if scores_df is not None and not scores_df.empty:
        p2_sub = scores_df.loc[scores_df["model_id"].astype(str) == "P2"].copy()
        if not p2_sub.empty:
            p2_sub = filter_pit(p2_sub, rt, time_col="run_time", reject_future=False)
        score_inputs: dict[str, pd.DataFrame] = {"P2": p2_sub}
    else:
        score_inputs = {"P2": _empty_scores_df()}

    return score_inputs, raw_inputs


def inputs_to_x3_tensors(
    score_inputs: dict[str, Any] | None,
    raw_inputs: dict[str, Any] | None,
    run_time: pd.Timestamp | str,
    config: dict[str, Any] | None = None,
    *,
    strict_required: bool = True,
) -> dict[str, np.ndarray]:
    """Convert X3 wiring inputs into flat macro+P2 arrays (n_features,) at run_time."""
    rt = _to_utc_ts(run_time)
    s_in = score_inputs or {}
    r_in = raw_inputs or {}
    validate_wiring_inputs(
        "X3",
        score_models=s_in.keys(),
        raw_input_keys=r_in.keys(),
        strict_required=strict_required,
    )

    cfg = config or {}
    inp = cfg.get("inputs", {})
    intl_etfs = tuple(cfg.get("intl_etfs", X3_INTL_ETFS))
    economies = tuple(cfg.get("economies", X3_ECONOMIES))
    cryptos = tuple(inp.get("cryptos", DEFAULT_CRYPTOS))
    dat_stocks = tuple(inp.get("dat_stocks", DEFAULT_DAT_STOCKS))
    horizon = int(inp.get("return_horizon_days", 5))
    rate_fields = tuple(inp.get("rate_fields", ("us_10y_yield", "us_2y_yield", "fed_funds_rate")))
    sent_fields = tuple(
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
    )

    dollar_field = str(inp.get("dollar_field", "dxy"))
    move_field = str(inp.get("move_field", "move_index"))
    sofr_field = str(inp.get("sofr_field", "sofr"))
    etf_field = str(inp.get("etf_flow_field", "crypto_etf_net_flow"))
    liq_field = str(inp.get("global_liquidity_field", "global_liquidity"))
    infl_field = str(inp.get("inflation_field", "us_cpi_yoy"))
    re_field = str(inp.get("real_estate_field", "us_real_estate"))
    unemp_field = str(inp.get("unemployment_field", "us_unemployment"))
    fomc_field = str(inp.get("fomc_field", "fomc_tone"))
    fcb_rate_field = str(inp.get("foreign_cb_rate_field", "foreign_cb_rate"))
    fcb_sent_field = str(inp.get("foreign_cb_sentiment_field", "foreign_cb_sentiment"))
    policy_rate_field = str(inp.get("policy_rate_field", "policy_rate"))
    us_gdp_field = str(inp.get("us_gdp_field", "us_gdp_qoq"))
    gdp_field = str(inp.get("gdp_field", "gdp_first_pub"))
    earnings_field = str(inp.get("earnings_field", "eps_actual"))

    # Macro inputs collapsed to first-published PIT vintages
    dxy_df = _first_published_pit(r_in.get("dollar_value"), rt)
    ir_df = _first_published_pit(r_in.get("interest_rate_movement"), rt)
    re_df = _first_published_pit(r_in.get("real_estate"), rt)
    etf_df = _first_published_pit(r_in.get("etf_positioning"), rt)
    crypto_df = _latest_known_pit(r_in.get("crypto_performance"), rt)
    earn_df = _first_published_pit(r_in.get("earnings"), rt)
    dat_df = _latest_known_pit(r_in.get("dat_prices"), rt)
    move_df = _first_published_pit(r_in.get("move_index"), rt)
    sent_df = _first_published_pit(r_in.get("sentiment_positioning"), rt)
    sofr_df = _first_published_pit(r_in.get("sofr"), rt)
    infl_df = _first_published_pit(r_in.get("inflation"), rt)
    liq_df = _first_published_pit(r_in.get("global_liquidity"), rt)
    fomc_df = _first_published_pit(r_in.get("fomc"), rt)
    cpi_df = _first_published_pit(r_in.get("cpi"), rt)
    unemp_df = _first_published_pit(r_in.get("unemployment"), rt)
    fcb_df = _first_published_pit(r_in.get("foreign_cb_sentiment_and_rates"), rt)

    pairs: list[tuple[float, float]] = [
        _latest_field_value(dxy_df, dollar_field, rt),
        *[_latest_field_value(ir_df, rf, rt) for rf in rate_fields],
        _latest_field_value(re_df, re_field, rt),
        _latest_field_value(etf_df, etf_field, rt),
        *[_horizon_log_return(crypto_df, c, rt, horizon_days=horizon) for c in cryptos],
        _cross_sectional_median(earn_df, earnings_field, rt),
        *[_horizon_log_return(dat_df, s, rt, horizon_days=horizon) for s in dat_stocks],
        _latest_field_value(move_df, move_field, rt),
        *[_latest_field_value(sent_df, sf, rt) for sf in sent_fields],
        _latest_field_value(sofr_df, sofr_field, rt),
        _latest_field_value(infl_df, infl_field, rt),
        _latest_field_value(liq_df, liq_field, rt),
        _latest_field_value(fomc_df, fomc_field, rt),
        _latest_field_value(cpi_df, infl_field, rt, diff=True),
        _latest_field_value(
            cpi_df if (not cpi_df.empty and (cpi_df["field"] == us_gdp_field).any()) else fcb_df,
            us_gdp_field,
            rt,
        ),
        _latest_field_value(unemp_df, unemp_field, rt),
        _latest_field_value(fcb_df, fcb_rate_field, rt, asset_id="MACRO"),
        _latest_field_value(fcb_df, fcb_sent_field, rt, asset_id="MACRO"),
        _cross_sectional_median(fcb_df, gdp_field, rt, asset_ids=economies),
        *[_latest_field_value(fcb_df, policy_rate_field, rt, asset_id=econ) for econ in economies],
    ]

    p2_pairs, p2_missing = _extract_p2_features(s_in, rt, intl_etfs)
    pairs.extend(p2_pairs)

    x = np.asarray([p[0] for p in pairs], dtype=np.float32)
    m = np.asarray([p[1] for p in pairs], dtype=np.float32)
    all_missing = bool(np.all(m > 0.5))
    return {
        "x": x,
        "m": m,
        "p2_missing": np.array(p2_missing, dtype=bool),
        "all_missing": np.array(all_missing, dtype=bool),
    }


def _extract_reference_series_at_time(
    series_df: pd.DataFrame,
    ref_field: str,
    run_time: pd.Timestamp,
) -> tuple[float, float]:
    """Extract first-published PIT sign-pinning reference (NOT part of model input features)."""
    if series_df.empty:
        return 0.0, 1.0
    sub = series_df.loc[(series_df["asset_id"] == "MACRO") & (series_df["field"] == ref_field)]
    if sub.empty:
        return 0.0, 1.0
    fp = _first_published_pit(sub, run_time)
    return _latest_field_value(fp, ref_field, run_time, asset_id="MACRO")


def build_x3_dataset_from_tables(
    series_df: pd.DataFrame,
    scores_df: pd.DataFrame | None,
    config: dict[str, Any],
    *,
    run_times: Iterable[pd.Timestamp | str] | None = None,
    max_run_time: pd.Timestamp | str | None = None,
    max_samples: int | None = None,
    enforce_p2_oof_gap: bool = True,
) -> dict[str, Any]:
    """Construct strictly causal feature matrix + separate sign-pinning reference for X3."""
    if series_df.empty:
        raise ValueError("Cannot build X3 dataset from an empty series table.")

    if scores_df is not None and not scores_df.empty and enforce_p2_oof_gap:
        p2_only = scores_df.loc[scores_df["model_id"].astype(str) == "P2"]
        if not p2_only.empty:
            validate_scores(p2_only, enforce_oof_gap=True, allow_live=False)

    ref_field = str(config.get("reference_field", X3_DEFAULT_REFERENCE_FIELD))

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
        raise ValueError("No valid run_times available to build X3 dataset.")

    if max_samples is not None and len(grid) > max_samples:
        grid = grid[-int(max_samples) :]

    xs, ms, ref_vs, ref_ms, rts = [], [], [], [], []
    for rt in grid:
        s_in, r_in = extract_x3_inputs_from_tables(series_df, scores_df, rt, config)
        pack = inputs_to_x3_tensors(s_in, r_in, rt, config, strict_required=True)
        rv, rm = _extract_reference_series_at_time(series_df, ref_field, rt)
        xs.append(pack["x"])
        ms.append(pack["m"])
        ref_vs.append(rv)
        ref_ms.append(rm)
        rts.append(rt)

    return {
        "x": np.stack(xs, axis=0),
        "m": np.stack(ms, axis=0),
        "ref_values": np.asarray(ref_vs, dtype=np.float32),
        "ref_mask": np.asarray(ref_ms, dtype=np.float32),
        "run_times": rts,
        "trained_through": max(rts),
    }
