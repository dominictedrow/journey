"""Point-in-time mixed-frequency dataset builder for Model X4 (GDP projection — MIDAS).

Matches contracts.wiring.WIRING_TABLE["X4"] verbatim:
  - upstream_scores: ("X3",)  -> global_health_1 .. global_health_4
  - raw_inputs: FULL_MACRO_SET_RAW (all 16 macro raw keys)
  - output_names: ("gdp_projection",)
  - outputs: 10 rows per run_time (CN, JP, EU, UK, DE, IN, KR, CA, US, TW)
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
from contracts.schemas import SCORES_COLUMNS, SERIES_COLUMNS
from contracts.validators import _to_utc_ts, validate_scores
from contracts.wiring import FULL_MACRO_SET_RAW, WIRING_TABLE, validate_wiring_inputs

X4_RAW_KEYS: tuple[str, ...] = FULL_MACRO_SET_RAW
X4_UPSTREAM_SCORES: tuple[str, ...] = WIRING_TABLE["X4"].upstream_scores

X4_ECONOMIES: tuple[str, ...] = ("CN", "JP", "EU", "UK", "DE", "IN", "KR", "CA", "US", "TW")
X4_X3_OUTPUTS: tuple[str, ...] = (
    "global_health_1",
    "global_health_2",
    "global_health_3",
    "global_health_4",
)

DEFAULT_CRYPTOS: tuple[str, ...] = ("BTC/USD", "ETH/USD", "SOL/USD")
DEFAULT_DAT_STOCKS: tuple[str, ...] = ("MSTR", "COIN", "MARA", "RIOT", "CLSK")

X4_DAILY_SERIES: tuple[str, ...] = (
    "dxy",
    "us_10y_yield",
    "us_2y_yield",
    "fed_funds_rate",
    "move_index",
    "sofr",
    "crypto_etf_net_flow",
    "btc_ret_1d",
    "eth_ret_1d",
    "sol_ret_1d",
    "mstr_ret_1d",
    "coin_ret_1d",
    "mara_ret_1d",
    "riot_ret_1d",
    "clsk_ret_1d",
    "global_liquidity",
)

X4_MONTHLY_SERIES: tuple[str, ...] = (
    "us_cpi_yoy",
    "us_cpi_diff",
    "us_unemployment",
    "us_real_estate",
    "aaii_bull_bear",
    "fear_greed_index",
    "cftc_sp500_net_pos",
    "cftc_btc_net_pos",
    "consumer_sentiment_umich",
    "fomc_tone",
    "foreign_cb_rate",
    "foreign_cb_sentiment",
)

X4_QUARTERLY_SERIES: tuple[str, ...] = (
    "earnings_median_eps",
    "us_gdp_qoq",
    "econ_policy_rate",
    "econ_gdp_ar",
)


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
    if df is None or df.empty:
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
    if df is None or df.empty:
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


def _sample_causal_lags(
    known_ns: np.ndarray,
    values: np.ndarray,
    run_time: pd.Timestamp,
    n_lags: int,
    step_days: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample value[lag k] = latest finite obs with known_time <= run_time - k*step_days."""
    out_v = np.zeros(n_lags, dtype=np.float32)
    out_m = np.ones(n_lags, dtype=np.float32)
    if known_ns.size == 0 or values.size == 0:
        return out_v, out_m

    valid = np.isfinite(values)
    if not np.any(valid):
        return out_v, out_m
    k_ns = known_ns[valid]
    v = values[valid]
    order = np.argsort(k_ns, kind="mergesort")
    k_ns = k_ns[order]
    v = v[order]

    rt_ns = int(_to_utc_ts(run_time).value)
    step_ns = int(pd.Timedelta(days=step_days).value)
    for k in range(n_lags):
        cutoff = rt_ns - k * step_ns
        idx = int(np.searchsorted(k_ns, cutoff, side="right")) - 1
        if idx >= 0:
            val = float(v[idx])
            if np.isfinite(val):
                out_v[k] = np.float32(val)
                out_m[k] = 0.0
    return out_v, out_m


def _extract_field_lags(
    df: pd.DataFrame,
    field: str,
    run_time: pd.Timestamp,
    n_lags: int,
    step_days: int,
    *,
    asset_id: str | None = None,
    diff: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    if df.empty:
        return np.zeros(n_lags, dtype=np.float32), np.ones(n_lags, dtype=np.float32)
    mask = df["field"] == field
    if asset_id is not None:
        mask = mask & (df["asset_id"] == asset_id)
    sub = df.loc[mask].sort_values(["event_time", "known_time"])
    if sub.empty:
        return np.zeros(n_lags, dtype=np.float32), np.ones(n_lags, dtype=np.float32)
    vals = pd.to_numeric(sub["value"], errors="coerce").to_numpy(dtype=np.float64)
    k_ns = _ts_array_ns(sub["known_time"])
    if diff:
        if vals.size < 2:
            return np.zeros(n_lags, dtype=np.float32), np.ones(n_lags, dtype=np.float32)
        vals = np.diff(vals)
        k_ns = k_ns[1:]
    return _sample_causal_lags(k_ns, vals, run_time, n_lags, step_days)


def _extract_log_ret_lags(
    df: pd.DataFrame,
    asset_id: str,
    run_time: pd.Timestamp,
    n_lags: int,
    step_days: int,
) -> tuple[np.ndarray, np.ndarray]:
    if df.empty:
        return np.zeros(n_lags, dtype=np.float32), np.ones(n_lags, dtype=np.float32)
    sub = df.loc[(df["asset_id"] == asset_id) & (df["field"] == "close_1d")].sort_values(
        ["event_time", "known_time"]
    )
    if len(sub) < 2:
        return np.zeros(n_lags, dtype=np.float32), np.ones(n_lags, dtype=np.float32)
    px = pd.to_numeric(sub["value"], errors="coerce").to_numpy(dtype=np.float64)
    k_ns = _ts_array_ns(sub["known_time"])
    good = np.isfinite(px) & (px > 0.0)
    px = px[good]
    k_ns = k_ns[good]
    if px.size < 2:
        return np.zeros(n_lags, dtype=np.float32), np.ones(n_lags, dtype=np.float32)
    rets = np.diff(np.log(px))
    return _sample_causal_lags(k_ns[1:], rets, run_time, n_lags, step_days)


def _extract_earnings_median_lags(
    df: pd.DataFrame,
    field: str,
    run_time: pd.Timestamp,
    n_lags: int,
    step_days: int,
) -> tuple[np.ndarray, np.ndarray]:
    out_v = np.zeros(n_lags, dtype=np.float32)
    out_m = np.ones(n_lags, dtype=np.float32)
    if df.empty:
        return out_v, out_m
    sub = df.loc[df["field"] == field]
    if sub.empty:
        return out_v, out_m
    rt_ns = int(_to_utc_ts(run_time).value)
    step_ns = int(pd.Timedelta(days=step_days).value)
    k_ns = _ts_array_ns(sub["known_time"])
    work = sub.copy()
    work["_k_ns"] = k_ns
    work["_val"] = pd.to_numeric(work["value"], errors="coerce")
    work = work.loc[np.isfinite(work["_val"])]
    if work.empty:
        return out_v, out_m
    for k in range(n_lags):
        cutoff = rt_ns - k * step_ns
        avail = work.loc[work["_k_ns"] <= cutoff]
        if avail.empty:
            continue
        latest_per_asset = (
            avail.sort_values(["asset_id", "event_time", "_k_ns"])
            .drop_duplicates(subset=["asset_id"], keep="last")
        )
        med = float(latest_per_asset["_val"].median())
        if np.isfinite(med):
            out_v[k] = np.float32(med)
            out_m[k] = 0.0
    return out_v, out_m


def _extract_x3_vector(
    score_inputs: dict[str, Any] | None,
    run_time: pd.Timestamp,
    x3_outputs: tuple[str, ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Extract X3 global health scores (4 numbers) strictly at or before run_time.

    If X3 is absent, empty, or the latest row has missing_flag == 1, return value=0.0, mask=1.0.
    """
    n_out = len(x3_outputs)
    vals = np.zeros(n_out, dtype=np.float32)
    mask = np.ones(n_out, dtype=np.float32)
    if not score_inputs:
        return vals, mask
    x3_df = score_inputs.get("X3")
    if x3_df is None or not isinstance(x3_df, pd.DataFrame) or x3_df.empty:
        return vals, mask

    sub = x3_df.loc[x3_df["model_id"].astype(str) == "X3"].copy()
    if sub.empty:
        return vals, mask
    rt = _to_utc_ts(run_time)
    pit = filter_pit(sub, rt, time_col="run_time", reject_future=False)
    if pit.empty:
        return vals, mask

    pit = pit.sort_values(["run_time", "trained_through"])
    for idx, out_name in enumerate(x3_outputs):
        rows = pit.loc[pit["output_name"].astype(str) == out_name]
        if rows.empty:
            continue
        last = rows.iloc[-1]
        mf = int(last["missing_flag"]) if pd.notna(last["missing_flag"]) else 1
        v = float(last["value"]) if pd.notna(last["value"]) else float("nan")
        if mf == 0 and np.isfinite(v):
            vals[idx] = np.float32(v)
            mask[idx] = 0.0
        else:
            vals[idx] = 0.0
            mask[idx] = 1.0
    return vals, mask


def extract_x4_inputs_from_tables(
    series_df: pd.DataFrame,
    scores_df: pd.DataFrame | None,
    run_time: pd.Timestamp | str,
    config: dict[str, Any] | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Slice strictly causal series and X3 score rows matching X4's exact wiring table."""
    rt = _to_utc_ts(run_time)
    cfg = config or {}
    inp = cfg.get("inputs", {})
    economies = tuple(cfg.get("economies", X4_ECONOMIES))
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

    pit = filter_pit(series_df, rt, time_col="known_time", reject_future=False) if not series_df.empty else _empty_series_df()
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

    score_inputs: dict[str, pd.DataFrame] = {}
    if scores_df is not None and not scores_df.empty:
        x3_sub = scores_df.loc[scores_df["model_id"].astype(str) == "X3"].copy()
        if not x3_sub.empty:
            x3_sub = filter_pit(x3_sub, rt, time_col="run_time", reject_future=False)
        score_inputs["X3"] = x3_sub
    else:
        score_inputs["X3"] = _empty_scores_df()

    return score_inputs, raw_inputs


def inputs_to_x4_tensors(
    score_inputs: dict[str, Any] | None,
    raw_inputs: dict[str, Any] | None,
    run_time: pd.Timestamp | str,
    config: dict[str, Any] | None = None,
    *,
    strict_required: bool = True,
) -> dict[str, np.ndarray]:
    """Convert X4 wiring inputs into mixed-frequency arrays for all 10 economies at run_time.

    Returns dict with:
      - daily_x, daily_m:         (E, 16, L_daily)
      - monthly_x, monthly_m:     (E, 12, L_monthly)
      - quarterly_x, quarterly_m: (E, 4, L_quarterly)
      - x3_x, x3_m:               (E, 4)
      - econ_idx:                 (E,)
      - all_missing:              (E,) bool
    """
    rt = _to_utc_ts(run_time)
    s_in = score_inputs or {}
    r_in = raw_inputs or {}
    validate_wiring_inputs(
        "X4",
        score_models=s_in.keys(),
        raw_input_keys=r_in.keys(),
        strict_required=strict_required,
    )

    cfg = config or {}
    inp = cfg.get("inputs", {})
    economies = tuple(cfg.get("economies", X4_ECONOMIES))
    x3_outputs = tuple(cfg.get("x3_outputs", X4_X3_OUTPUTS))
    n_econ = len(economies)

    l_daily = int(inp.get("daily_lags", 20))
    l_monthly = int(inp.get("monthly_lags", 6))
    l_quarterly = int(inp.get("quarterly_lags", 4))
    step_d = int(inp.get("daily_step_days", 1))
    step_m = int(inp.get("monthly_step_days", 21))
    step_q = int(inp.get("quarterly_step_days", 63))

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

    # Collapse macro inputs to first-published PIT vintages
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

    # 1. Daily bank (16 series)
    daily_pairs = [
        _extract_field_lags(dxy_df, dollar_field, rt, l_daily, step_d),
        _extract_field_lags(ir_df, "us_10y_yield", rt, l_daily, step_d),
        _extract_field_lags(ir_df, "us_2y_yield", rt, l_daily, step_d),
        _extract_field_lags(ir_df, "fed_funds_rate", rt, l_daily, step_d),
        _extract_field_lags(move_df, move_field, rt, l_daily, step_d),
        _extract_field_lags(sofr_df, sofr_field, rt, l_daily, step_d),
        _extract_field_lags(etf_df, etf_field, rt, l_daily, step_d),
        _extract_log_ret_lags(crypto_df, "BTC/USD", rt, l_daily, step_d),
        _extract_log_ret_lags(crypto_df, "ETH/USD", rt, l_daily, step_d),
        _extract_log_ret_lags(crypto_df, "SOL/USD", rt, l_daily, step_d),
        _extract_log_ret_lags(dat_df, "MSTR", rt, l_daily, step_d),
        _extract_log_ret_lags(dat_df, "COIN", rt, l_daily, step_d),
        _extract_log_ret_lags(dat_df, "MARA", rt, l_daily, step_d),
        _extract_log_ret_lags(dat_df, "RIOT", rt, l_daily, step_d),
        _extract_log_ret_lags(dat_df, "CLSK", rt, l_daily, step_d),
        _extract_field_lags(liq_df, liq_field, rt, l_daily, step_d),
    ]
    d_x_1 = np.stack([p[0] for p in daily_pairs], axis=0)
    d_m_1 = np.stack([p[1] for p in daily_pairs], axis=0)

    # 2. Monthly bank (12 series)
    monthly_pairs = [
        _extract_field_lags(infl_df, infl_field, rt, l_monthly, step_m),
        _extract_field_lags(cpi_df, infl_field, rt, l_monthly, step_m, diff=True),
        _extract_field_lags(unemp_df, unemp_field, rt, l_monthly, step_m),
        _extract_field_lags(re_df, re_field, rt, l_monthly, step_m),
        _extract_field_lags(sent_df, "aaii_bull_bear", rt, l_monthly, step_m),
        _extract_field_lags(sent_df, "fear_greed_index", rt, l_monthly, step_m),
        _extract_field_lags(sent_df, "cftc_sp500_net_pos", rt, l_monthly, step_m),
        _extract_field_lags(sent_df, "cftc_btc_net_pos", rt, l_monthly, step_m),
        _extract_field_lags(sent_df, "consumer_sentiment_umich", rt, l_monthly, step_m),
        _extract_field_lags(fomc_df, fomc_field, rt, l_monthly, step_m),
        _extract_field_lags(fcb_df, fcb_rate_field, rt, l_monthly, step_m, asset_id="MACRO"),
        _extract_field_lags(fcb_df, fcb_sent_field, rt, l_monthly, step_m, asset_id="MACRO"),
    ]
    m_x_1 = np.stack([p[0] for p in monthly_pairs], axis=0)
    m_m_1 = np.stack([p[1] for p in monthly_pairs], axis=0)

    # 3. Quarterly bank (2 global + 2 per-economy = 4 series)
    earn_q = _extract_earnings_median_lags(earn_df, earnings_field, rt, l_quarterly, step_q)
    us_gdp_source = cpi_df if (not cpi_df.empty and (cpi_df["field"] == us_gdp_field).any()) else fcb_df
    us_gdp_q = _extract_field_lags(us_gdp_source, us_gdp_field, rt, l_quarterly, step_q, asset_id="MACRO")

    q_x_list: list[np.ndarray] = []
    q_m_list: list[np.ndarray] = []
    for econ in economies:
        pol_q = _extract_field_lags(fcb_df, policy_rate_field, rt, l_quarterly, step_q, asset_id=econ)
        gdp_ar_q = _extract_field_lags(fcb_df, gdp_field, rt, l_quarterly, step_q, asset_id=econ)
        q_x_list.append(np.stack([earn_q[0], us_gdp_q[0], pol_q[0], gdp_ar_q[0]], axis=0))
        q_m_list.append(np.stack([earn_q[1], us_gdp_q[1], pol_q[1], gdp_ar_q[1]], axis=0))

    # 4. Upstream X3 global health score (4 values)
    x3_v_1, x3_m_1 = _extract_x3_vector(s_in, rt, x3_outputs)

    daily_x = np.broadcast_to(d_x_1[None, :, :], (n_econ, len(X4_DAILY_SERIES), l_daily)).copy()
    daily_m = np.broadcast_to(d_m_1[None, :, :], (n_econ, len(X4_DAILY_SERIES), l_daily)).copy()
    monthly_x = np.broadcast_to(m_x_1[None, :, :], (n_econ, len(X4_MONTHLY_SERIES), l_monthly)).copy()
    monthly_m = np.broadcast_to(m_m_1[None, :, :], (n_econ, len(X4_MONTHLY_SERIES), l_monthly)).copy()
    quarterly_x = np.stack(q_x_list, axis=0)
    quarterly_m = np.stack(q_m_list, axis=0)
    x3_x = np.broadcast_to(x3_v_1[None, :], (n_econ, len(x3_outputs))).copy()
    x3_m = np.broadcast_to(x3_m_1[None, :], (n_econ, len(x3_outputs))).copy()
    econ_idx = np.arange(n_econ, dtype=np.int64)

    all_missing = np.array(
        [
            bool(
                np.all(daily_m[i] > 0.5)
                and np.all(monthly_m[i] > 0.5)
                and np.all(quarterly_m[i] > 0.5)
                and np.all(x3_m[i] > 0.5)
            )
            for i in range(n_econ)
        ],
        dtype=bool,
    )

    return {
        "daily_x": daily_x,
        "daily_m": daily_m,
        "monthly_x": monthly_x,
        "monthly_m": monthly_m,
        "quarterly_x": quarterly_x,
        "quarterly_m": quarterly_m,
        "x3_x": x3_x,
        "x3_m": x3_m,
        "econ_idx": econ_idx,
        "all_missing": all_missing,
    }


def build_gdp_target_labels(
    series_df: pd.DataFrame,
    economies: tuple[str, ...] = X4_ECONOMIES,
    *,
    gdp_field: str = "gdp_first_pub",
    run_times: Iterable[pd.Timestamp] | None = None,
) -> pd.DataFrame:
    """Build strictly future first-published GDP target labels (event_time > run_time).

    Collapses GDP revisions to first-published vintage (earliest known_time per
    (asset_id, field, event_time)). For each (economy, run_time), targets the next
    unseen GDP release whose event_time is strictly AFTER run_time.
    """
    gdp = series_df.loc[
        series_df["asset_id"].isin(economies) & (series_df["field"] == gdp_field)
    ].copy()
    if gdp.empty:
        return pd.DataFrame(columns=["asset_id", "run_time", "label_name", "value", "label_end_time"])

    gdp = (
        gdp.sort_values(["asset_id", "field", "event_time", "known_time", "source", "value"])
        .drop_duplicates(subset=["asset_id", "field", "event_time"], keep="first")
        .reset_index(drop=True)
    )
    gdp["event_time"] = pd.to_datetime(gdp["event_time"], utc=True)
    gdp["known_time"] = pd.to_datetime(gdp["known_time"], utc=True)

    if run_times is None:
        all_days = (
            series_df.loc[series_df["field"] == "close_1d", "event_time"]
            .drop_duplicates()
            .sort_values()
        )
        grid = [pd.Timestamp(t).tz_convert("UTC") for t in all_days.iloc[20::2]]
    else:
        grid = sorted({_to_utc_ts(t) for t in run_times})

    rows: list[dict[str, Any]] = []
    for econ in economies:
        sub = gdp.loc[gdp["asset_id"] == econ].sort_values("event_time")
        if sub.empty:
            continue
        ev_arr = sub["event_time"].tolist()
        kn_arr = sub["known_time"].tolist()
        val_arr = pd.to_numeric(sub["value"], errors="coerce").to_numpy(dtype=np.float64)
        for rt in grid:
            # Earliest release whose reference period is strictly after run_time
            chosen = None
            for ev, kn, v in zip(ev_arr, kn_arr, val_arr):
                if ev > rt and np.isfinite(v):
                    chosen = (ev, kn, float(v))
                    break
            if chosen is not None:
                _, kn_ts, val = chosen
                rows.append(
                    {
                        "asset_id": econ,
                        "run_time": rt,
                        "label_name": gdp_field,
                        "value": val,
                        "label_end_time": max(kn_ts, rt + pd.Timedelta(seconds=1)),
                    }
                )
    return pd.DataFrame(rows)


def build_x4_dataset_from_tables(
    series_df: pd.DataFrame,
    scores_df: pd.DataFrame | None,
    labels_df: pd.DataFrame | None,
    config: dict[str, Any],
    *,
    max_samples: int | None = None,
    max_label_end_time: pd.Timestamp | None = None,
    allow_synthetic_gdp_labels: bool = False,
    enforce_x3_oof_gap: bool = True,
) -> dict[str, Any]:
    """Construct strictly causal mixed-frequency panel dataset for Model X4."""
    economies = tuple(config.get("economies", X4_ECONOMIES))
    econ_to_idx = {e: i for i, e in enumerate(economies)}
    label_name = str(config.get("label_name", "gdp_first_pub"))

    if scores_df is not None and not scores_df.empty and enforce_x3_oof_gap:
        x3_only = scores_df.loc[scores_df["model_id"].astype(str) == "X3"]
        if not x3_only.empty:
            validate_scores(x3_only, enforce_oof_gap=True, allow_live=False)

    sub_labels = pd.DataFrame()
    if labels_df is not None and not labels_df.empty:
        sub_labels = labels_df.loc[
            labels_df["asset_id"].isin(economies) & (labels_df["label_name"] == label_name)
        ].copy()

    if sub_labels.empty:
        if not allow_synthetic_gdp_labels:
            raise ValueError(f"No GDP labels found for label_name='{label_name}'.")
        sub_labels = build_gdp_target_labels(series_df, economies=economies, gdp_field=label_name)

    if sub_labels.empty:
        raise ValueError("No X4 GDP target rows available.")

    sub_labels["run_time"] = pd.to_datetime(sub_labels["run_time"], utc=True)
    sub_labels["label_end_time"] = pd.to_datetime(sub_labels["label_end_time"], utc=True)
    sub_labels = sub_labels.dropna(subset=["value"]).sort_values(["run_time", "asset_id"]).reset_index(drop=True)

    if max_label_end_time is not None:
        cutoff = _to_utc_ts(max_label_end_time)
        sub_labels = sub_labels.loc[sub_labels["label_end_time"] <= cutoff].copy()

    if sub_labels.empty:
        raise ValueError("No X4 label rows remain after max_label_end_time filtering.")

    if max_samples is not None and len(sub_labels) > max_samples:
        sub_labels = sub_labels.iloc[-int(max_samples) :].reset_index(drop=True)

    # Cache per unique run_time to avoid redundant PIT slicing across 10 economies
    cache: dict[pd.Timestamp, dict[str, np.ndarray]] = {}
    daily_x, daily_m = [], []
    monthly_x, monthly_m = [], []
    quarterly_x, quarterly_m = [], []
    x3_x, x3_m = [], []
    econ_idx_list, y_list, rt_list, end_list = [], [], [], []

    for row in sub_labels.itertuples(index=False):
        econ = str(row.asset_id)
        if econ not in econ_to_idx:
            continue
        rt = _to_utc_ts(row.run_time)
        end_t = _to_utc_ts(row.label_end_time)
        y_val = float(row.value)
        if not np.isfinite(y_val):
            continue

        if rt not in cache:
            s_in, r_in = extract_x4_inputs_from_tables(series_df, scores_df, rt, config)
            cache[rt] = inputs_to_x4_tensors(s_in, r_in, rt, config, strict_required=True)

        pack = cache[rt]
        i = econ_to_idx[econ]
        daily_x.append(pack["daily_x"][i])
        daily_m.append(pack["daily_m"][i])
        monthly_x.append(pack["monthly_x"][i])
        monthly_m.append(pack["monthly_m"][i])
        quarterly_x.append(pack["quarterly_x"][i])
        quarterly_m.append(pack["quarterly_m"][i])
        x3_x.append(pack["x3_x"][i])
        x3_m.append(pack["x3_m"][i])
        econ_idx_list.append(i)
        y_list.append(y_val)
        rt_list.append(rt)
        end_list.append(end_t)

    if not y_list:
        raise ValueError("No finite X4 panel examples produced.")

    return {
        "daily_x": np.stack(daily_x, axis=0),
        "daily_m": np.stack(daily_m, axis=0),
        "monthly_x": np.stack(monthly_x, axis=0),
        "monthly_m": np.stack(monthly_m, axis=0),
        "quarterly_x": np.stack(quarterly_x, axis=0),
        "quarterly_m": np.stack(quarterly_m, axis=0),
        "x3_x": np.stack(x3_x, axis=0),
        "x3_m": np.stack(x3_m, axis=0),
        "econ_idx": np.asarray(econ_idx_list, dtype=np.int64),
        "y": np.asarray(y_list, dtype=np.float32),
        "run_times": rt_list,
        "label_end_times": end_list,
        "trained_through": max(end_list),
    }
