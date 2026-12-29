"""Wave 2 Task C8 tests: PIT feature builders, leak checks, and shuffled-label null audit."""

from __future__ import annotations

import json

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge

from contracts.calendar import count_xnys_sessions_between
from contracts.folds import ExpandingWalkForwardSplitter, SealedPeriodError
from contracts.schemas import read_parquet
from contracts.validators import ContractViolationError
from src.features import (
    ASSET_FEATURE_COLUMNS,
    SP500_BENCHMARK_COLUMNS,
    FeatureScaler,
    build_macro_features,
    build_pit_feature_table,
    compute_asset_features_at_time,
    join_macro_panel_asof,
    load_clean_series_tables,
    load_labels_table,
    load_membership_intervals,
)
from src.features.asset_features import _compute_close_panel_exact, _compute_close_panel_fast
from src.paths import DATA_CLEAN_DIR, DATA_LABELS_DIR, FAKE_DATA_DIR

# Real dataset end is ~2026-12-28 (labels max_end=2026-12-27); pre-sealed cutoff is strictly >= 183d prior.
REAL_DATASET_MAX_TIME = pd.Timestamp("2026-12-28T00:00:00Z")
REAL_SEALED_CUTOFF = ExpandingWalkForwardSplitter(purge_gap_trading_days=10).resolve_sealed_start(
    REAL_DATASET_MAX_TIME
)
REAL_USABLE_END = ExpandingWalkForwardSplitter(purge_gap_trading_days=10).resolve_usable_end(
    REAL_DATASET_MAX_TIME
)


def _has_real_clean_data() -> bool:
    return (DATA_CLEAN_DIR / "d1_alpaca_bars" / "SPY_1Day.parquet").is_file() and (
        DATA_LABELS_DIR / "labels.parquet"
    ).is_file()


def _load_fake_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    series = read_parquet(FAKE_DATA_DIR / "series.parquet", "series")
    labels = read_parquet(FAKE_DATA_DIR / "labels.parquet", "labels")
    return series, labels


def _real_sample_equities(limit: int = 36) -> list[str]:
    all_syms = sorted(
        f.stem.replace("_1Day", "")
        for f in (DATA_CLEAN_DIR / "d1_alpaca_bars").glob("*_1Day.parquet")
    )
    picked = all_syms[:limit]
    if "SPY" in all_syms and "SPY" not in picked:
        picked = [*picked[:-1], "SPY"]
    return sorted(set(picked))


_REAL_PRESEALED_CACHE: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame] | None = None


def _load_real_presealed() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load real 36-asset + macro pre-sealed slice strictly BEFORE sealed_cutoff via DuckDB pushdown."""
    global _REAL_PRESEALED_CACHE
    if _REAL_PRESEALED_CACHE is not None:
        return _REAL_PRESEALED_CACHE

    import duckdb

    from contracts.schemas import coerce_utc_timestamps

    strict_pre = REAL_SEALED_CUTOFF - pd.Timedelta(seconds=1)
    sample_syms = _real_sample_equities(36)
    d1_files = [
        str(DATA_CLEAN_DIR / "d1_alpaca_bars" / f"{sym}_1Day.parquet")
        for sym in sample_syms
        if (DATA_CLEAN_DIR / "d1_alpaca_bars" / f"{sym}_1Day.parquet").is_file()
    ]
    macro_part = load_clean_series_tables(
        DATA_CLEAN_DIR,
        include_price=False,
        include_macro=True,
        include_earnings=False,
        include_membership=True,
        max_known_time=strict_pre,
    )
    con = duckdb.connect()
    try:
        cutoff_dt = strict_pre.to_pydatetime()
        price_df = coerce_utc_timestamps(
            con.execute(
                "SELECT asset_id, event_time, known_time, field, value, source "
                "FROM read_parquet(?) WHERE known_time <= ?",
                [d1_files, cutoff_dt],
            ).df(),
            ("event_time", "known_time"),
        )
        d11_path = DATA_CLEAN_DIR / "d11_earnings" / "series.parquet"
        if d11_path.is_file():
            earn_df = coerce_utc_timestamps(
                con.execute(
                    "SELECT asset_id, event_time, known_time, field, value, source "
                    "FROM read_parquet(?) WHERE known_time <= ? AND asset_id IN (SELECT UNNEST(?))",
                    [str(d11_path), cutoff_dt, sample_syms],
                ).df(),
                ("event_time", "known_time"),
            )
        else:
            earn_df = price_df.iloc[0:0].copy()
    finally:
        con.close()

    series = pd.concat([price_df, macro_part, earn_df], ignore_index=True)
    series["value"] = pd.to_numeric(series["value"], errors="coerce").astype("float64")
    labels = load_labels_table(
        DATA_LABELS_DIR / "labels.parquet",
        label_name="raw_5d_return",
        max_label_end_time=REAL_SEALED_CUTOFF,
        max_run_time=REAL_USABLE_END,
    )
    labels = labels.loc[labels["asset_id"].isin(sample_syms)].reset_index(drop=True)
    membership = load_membership_intervals(DATA_CLEAN_DIR, max_known_time=strict_pre)
    _REAL_PRESEALED_CACHE = (series, labels, membership)
    return _REAL_PRESEALED_CACHE


def _perturb_future_series(series: pd.DataFrame, cutoff_rt: pd.Timestamp) -> pd.DataFrame:
    out = series.copy()
    mask = out["known_time"] > cutoff_rt
    assert mask.any(), f"Expected future rows after {cutoff_rt.isoformat()} for perturbation test."
    out.loc[mask, "value"] = 1e9
    return out


def _assert_frames_bit_exact(df_a: pd.DataFrame, df_b: pd.DataFrame) -> None:
    assert list(df_a.columns) == list(df_b.columns)
    assert len(df_a) == len(df_b)
    for col in df_a.columns:
        sa = df_a[col]
        sb = df_b[col]
        if pd.api.types.is_numeric_dtype(sa):
            a = sa.to_numpy(dtype=np.float64)
            b = sb.to_numpy(dtype=np.float64)
            assert np.array_equal(a, b, equal_nan=True), f"Column '{col}' differs after future perturbation!"
        else:
            assert sa.equals(sb), f"Non-numeric column '{col}' differs after future perturbation!"


def _naive_single_rt_close_features(
    series: pd.DataFrame, asset_id: str, run_times: list[pd.Timestamp]
) -> dict[str, np.ndarray]:
    sub = series.loc[(series["asset_id"] == asset_id) & (series["field"] == "close_1d")].copy()
    out: dict[str, np.ndarray] = {
        k: np.full(len(run_times), np.nan, dtype=np.float64)
        for k in (
            "ret_1d",
            "ret_5d",
            "ret_20d",
            "ret_60d",
            "realized_vol_5d",
            "realized_vol_20d",
            "realized_vol_60d",
        )
    }
    for i, rt in enumerate(run_times):
        pit = sub.loc[sub["known_time"] <= rt]
        if pit.empty:
            continue
        dedup = pit.sort_values(["event_time", "known_time"]).drop_duplicates("event_time", keep="last")
        c = dedup["value"].to_numpy(dtype=np.float64)
        for w in (1, 5, 20, 60):
            if c.size > w and c[-(w + 1)] > 0:
                out[f"ret_{w}d"][i] = c[-1] / c[-(w + 1)] - 1.0
        for w in (5, 20, 60):
            if c.size >= w + 1 and np.all(c[-(w + 1) :] > 0):
                t = c[-(w + 1) :]
                r = t[1:] / t[:-1] - 1.0
                out[f"realized_vol_{w}d"][i] = float(np.std(r, ddof=1))
    return out


def test_fake_data_pit_join_schema_and_no_bfill() -> None:
    series, labels = _load_fake_tables()
    # Fake data spans ~175 days (<183d sealed minimum), so pass allow_sealed=True strictly for synthetic fixture
    joined = build_pit_feature_table(
        series,
        labels_df=labels,
        label_name="scaled_5d_return",
        include_macro=True,
        first_published_macro=True,
        allow_sealed=True,
    )
    assert not joined.empty
    for col in ("asset_id", "run_time", *ASSET_FEATURE_COLUMNS, *SP500_BENCHMARK_COLUMNS):
        assert col in joined.columns
    assert {"label_name", "label_value", "label_end_time"}.issubset(joined.columns)
    assert (joined["label_name"] == "scaled_5d_return").all()
    assert (joined["label_end_time"] > joined["run_time"]).all()
    assert str(joined["run_time"].dt.tz) == "UTC"
    assert str(joined["label_end_time"].dt.tz) == "UTC"

    # No infinities anywhere in numeric columns
    num_cols = [c for c in joined.columns if pd.api.types.is_numeric_dtype(joined[c])]
    for col in num_cols:
        arr = joined[col].to_numpy(dtype=np.float64)
        assert not np.isinf(arr).any(), f"Infinite value in '{col}'."

    # Verify zero bfill(): early run_times (<60 bars) MUST have NaN for 60d return and 60d vol
    earliest_rt = joined["run_time"].min()
    early_rows = joined.loc[joined["run_time"] == earliest_rt]
    assert early_rows["ret_60d"].isna().all()
    assert early_rows["realized_vol_60d"].isna().all()

    # Check crypto labels also join cleanly
    joined_cr = build_pit_feature_table(
        series,
        labels_df=labels,
        label_name="scaled_7d_return",
        include_macro=False,
        allow_sealed=True,
    )
    assert not joined_cr.empty
    assert (joined_cr["asset_class"] == 1.0).all()


def test_macro_and_earnings_first_published_only_ignores_revisions() -> None:
    ev = pd.Timestamp("2024-01-31T00:00:00Z")
    k1 = pd.Timestamp("2024-02-13T13:30:00Z")
    k2 = pd.Timestamp("2024-03-12T13:30:00Z")
    rt = pd.Timestamp("2024-03-20T16:00:00Z")

    series = pd.DataFrame(
        [
            {
                "asset_id": "MACRO",
                "event_time": ev,
                "known_time": k1,
                "field": "us_cpi_yoy",
                "value": 3.1,
                "source": "alfred_v1",
            },
            {
                "asset_id": "MACRO",
                "event_time": ev,
                "known_time": k2,
                "field": "us_cpi_yoy",
                "value": 999999.0,
                "source": "alfred_v2_revised",
            },
            {
                "asset_id": "AAPL",
                "event_time": ev,
                "known_time": k1,
                "field": "eps_diluted_q",
                "value": 2.18,
                "source": "sec_v1",
            },
            {
                "asset_id": "AAPL",
                "event_time": ev,
                "known_time": k2,
                "field": "eps_diluted_q",
                "value": 999.99,
                "source": "sec_restated",
            },
        ]
    )

    # DuckDB as-of macro helper
    asof_fp = join_macro_panel_asof(
        series, [rt], macro_fields=("us_cpi_yoy",), economies=(), first_published_only=True
    )
    assert asof_fp.loc[0, "macro_us_cpi_yoy"] == pytest.approx(3.1)

    asof_rev = join_macro_panel_asof(
        series, [rt], macro_fields=("us_cpi_yoy",), economies=(), first_published_only=False
    )
    assert asof_rev.loc[0, "macro_us_cpi_yoy"] == pytest.approx(999999.0)

    # build_macro_features
    mf_fp = build_macro_features(
        series, [rt], macro_fields=("us_cpi_yoy",), economies=(), first_published_only=True
    )
    assert mf_fp.loc[0, "macro_us_cpi_yoy"] == pytest.approx(3.1)

    mf_rev = build_macro_features(
        series, [rt], macro_fields=("us_cpi_yoy",), economies=(), first_published_only=False
    )
    assert mf_rev.loc[0, "macro_us_cpi_yoy"] == pytest.approx(999999.0)

    # Asset earnings (supports real D11 eps_diluted_q + ignores restatement when first_published_earnings=True)
    af_fp = compute_asset_features_at_time(
        series, rt, ["AAPL"], first_published_earnings=True
    )
    assert af_fp.loc[0, "eps_actual_latest"] == pytest.approx(2.18)
    expected_days = (rt - k1).total_seconds() / 86400.0
    assert af_fp.loc[0, "days_since_earnings"] == pytest.approx(expected_days)

    af_rev = compute_asset_features_at_time(
        series, rt, ["AAPL"], first_published_earnings=False
    )
    assert af_rev.loc[0, "eps_actual_latest"] == pytest.approx(999.99)


def test_fast_path_matches_naive_filter_pit_bit_exact() -> None:
    series, _ = _load_fake_tables()
    spy_sub = series.loc[(series["asset_id"] == "SPY") & (series["field"] == "close_1d")].sort_values(
        ["event_time", "known_time"]
    )
    run_times = sorted(pd.DatetimeIndex(spy_sub["known_time"]).tz_convert("UTC").tolist())
    run_ns = pd.DatetimeIndex(run_times).astype("datetime64[ns, UTC]").asi8
    kn_ns = pd.to_datetime(spy_sub["known_time"], utc=True).astype("datetime64[ns, UTC]").astype("int64").to_numpy()
    ev_ns = pd.to_datetime(spy_sub["event_time"], utc=True).astype("datetime64[ns, UTC]").astype("int64").to_numpy()
    vals = spy_sub["value"].to_numpy(dtype=np.float64)

    fast = _compute_close_panel_fast(vals, kn_ns, run_ns)
    exact = _compute_close_panel_exact(ev_ns, kn_ns, vals, run_ns)
    naive = _naive_single_rt_close_features(series, "SPY", run_times)
    for k in fast:
        assert np.array_equal(fast[k], exact[k], equal_nan=True), f"fast vs exact mismatch on {k}"
        assert np.array_equal(fast[k], naive[k], equal_nan=True), f"fast vs naive mismatch on {k}"


def test_future_perturbation_invariance_bit_exact_fake_data() -> None:
    series, labels = _load_fake_tables()
    all_rt = sorted(pd.DatetimeIndex(labels["run_time"]).tz_convert("UTC").unique().tolist())
    probe_rts = [all_rt[len(all_rt) // 4], all_rt[len(all_rt) // 2], all_rt[-2]]
    assets = sorted(labels["asset_id"].unique().tolist())

    for rt in probe_rts:
        perturbed = _perturb_future_series(series, rt)
        base = build_pit_feature_table(
            series,
            run_times=[rt],
            assets=assets,
            include_macro=True,
            first_published_macro=True,
            include_macro_age_days=True,
            allow_sealed=True,
        )
        pert = build_pit_feature_table(
            perturbed,
            run_times=[rt],
            assets=assets,
            include_macro=True,
            first_published_macro=True,
            include_macro_age_days=True,
            allow_sealed=True,
        )
        _assert_frames_bit_exact(base, pert)


def test_1day_input_delay_causal_shift_fake_data() -> None:
    series, labels = _load_fake_tables()
    assets = sorted(labels["asset_id"].unique().tolist())[:8]
    delayed = series.copy()
    delayed["known_time"] = delayed["known_time"] + pd.Timedelta(days=1)

    t_probe = pd.Timestamp("2025-05-15T21:00:00Z")
    t_prev = t_probe - pd.Timedelta(days=1)

    orig_prev = build_pit_feature_table(
        series,
        run_times=[t_prev],
        assets=assets,
        include_macro=True,
        include_macro_age_days=True,
        allow_sealed=True,
    )
    del_now = build_pit_feature_table(
        delayed,
        run_times=[t_probe],
        assets=assets,
        include_macro=True,
        include_macro_age_days=True,
        allow_sealed=True,
    )
    # Shift all known_times by +1 day: at run_time=t, every feature MUST match original at t - 1 day!
    orig_cmp = orig_prev.drop(columns=["run_time"]).reset_index(drop=True)
    del_cmp = del_now.drop(columns=["run_time"]).reset_index(drop=True)
    _assert_frames_bit_exact(orig_cmp, del_cmp)


def test_feature_scaler_train_only_guard_and_serialization() -> None:
    rng = np.random.default_rng(7)
    train_df = pd.DataFrame(
        {
            "x_cont": rng.normal(10.0, 2.0, size=40),
            "x_const": np.full(40, 5.0),
            "x_all_nan": np.full(40, np.nan),
            "flag": np.array([0.0, 1.0] * 20),
        }
    )
    train_df.iloc[0, 0] = np.nan
    val_df = pd.DataFrame(
        {
            "x_cont": np.array([10.0, 1e6, -1e6, np.nan]),
            "x_const": np.array([5.0, 9.0, 1.0, np.nan]),
            "x_all_nan": np.array([1.0, 2.0, 3.0, np.nan]),
            "flag": np.array([0.0, 1.0, 0.0, 1.0]),
        }
    )

    tr_times = pd.date_range("2024-01-01", periods=40, freq="D", tz="UTC")
    va_times_bad = pd.date_range("2024-02-05", periods=4, freq="D", tz="UTC")
    va_times_ok = pd.date_range("2024-03-01", periods=4, freq="D", tz="UTC")

    scaler = FeatureScaler(method="standard", clip_std=5.0, skip_cols=("flag",))
    with pytest.raises(ValueError, match="leak guard"):
        scaler.fit(train_df, train_times=tr_times, val_times=va_times_bad)

    with pytest.raises(SealedPeriodError):
        scaler.fit(
            train_df,
            train_times=tr_times,
            sealed_start=pd.Timestamp("2024-01-20T00:00:00Z"),
            max_dataset_time=pd.Timestamp("2024-08-01T00:00:00Z"),
        )

    scaler.fit(train_df, train_times=tr_times, val_times=va_times_ok)
    val_out = scaler.transform(val_df, fill_na=0.0)
    assert np.isfinite(val_out.to_numpy(dtype=np.float64)).all()
    assert val_out["x_cont"].max() <= 5.0
    assert val_out["x_cont"].min() >= -5.0
    assert np.array_equal(val_out["flag"].to_numpy(), val_df["flag"].to_numpy())

    # Roundtrip JSON serialization -> bit-exact transform
    reloaded = FeatureScaler.from_dict(json.loads(json.dumps(scaler.to_dict())))
    val_out_2 = reloaded.transform(val_df, fill_na=0.0)
    _assert_frames_bit_exact(val_out, val_out_2)

    # Also robust scaler handles NaNs/infs cleanly
    rob = FeatureScaler(method="robust", clip_std=8.0, skip_cols=("flag",))
    rob_out = rob.fit_transform(train_df, fill_na=0.0)
    assert np.isfinite(rob_out.to_numpy(dtype=np.float64)).all()


def test_sealed_period_guard_and_oof_score_guard() -> None:
    series, labels = _load_fake_tables()
    # Short synthetic dataset (<183 days) must block when allow_sealed=False without explicit override
    with pytest.raises(SealedPeriodError):
        build_pit_feature_table(series, labels_df=labels, allow_sealed=False)

    # Explicit real-style dataset range: sealed_start = 2026-06-28
    sealed_rt = pd.Timestamp("2026-07-15T21:00:00Z")
    with pytest.raises(SealedPeriodError):
        build_pit_feature_table(
            series.iloc[0:0].copy(),
            run_times=[sealed_rt],
            assets=["SPY"],
            max_dataset_time=REAL_DATASET_MAX_TIME,
            allow_sealed=False,
        )

    # Label whose run_time is BEFORE sealed_cutoff but label_end_time crosses INTO sealed period
    leak_rt = REAL_SEALED_CUTOFF - pd.Timedelta(days=3)
    leak_lbl = pd.DataFrame(
        [
            {
                "asset_id": "SPY",
                "run_time": leak_rt,
                "label_name": "scaled_5d_return",
                "value": 0.1,
                "label_end_time": REAL_SEALED_CUTOFF + pd.Timedelta(days=2),
            }
        ]
    )
    with pytest.raises(SealedPeriodError):
        build_pit_feature_table(
            series.iloc[0:0].copy(),
            labels_df=leak_lbl,
            run_times=[leak_rt],
            assets=["SPY"],
            max_dataset_time=REAL_DATASET_MAX_TIME,
            allow_sealed=False,
        )

    # Live / unpurged scores rejected by default
    bad_scores = pd.DataFrame(
        [
            {
                "run_time": pd.Timestamp("2025-05-01T21:00:00Z"),
                "model_id": "P1",
                "output_name": "sp500_score",
                "asset_id": "SPY",
                "value": 0.25,
                "missing_flag": 0,
                "fold_id": "live",
                "trained_through": pd.Timestamp("2025-05-01T21:00:00Z"),
            }
        ]
    )
    with pytest.raises(ContractViolationError, match="live"):
        build_pit_feature_table(
            series,
            run_times=[pd.Timestamp("2025-05-01T21:00:00Z")],
            assets=["SPY"],
            include_scores=bad_scores,
            allow_sealed=True,
        )

    # Valid OOF score (>=10 XNYS sessions purged) attaches cleanly
    good_scores = bad_scores.copy()
    good_scores["fold_id"] = "wf_2025"
    good_scores["trained_through"] = pd.Timestamp("2025-04-01T21:00:00Z")
    joined_sc = build_pit_feature_table(
        series,
        run_times=[pd.Timestamp("2025-05-01T21:00:00Z")],
        assets=["SPY"],
        include_scores=good_scores,
        include_macro=False,
        allow_sealed=True,
    )
    assert "score_P1_sp500_score" in joined_sc.columns
    assert joined_sc.loc[0, "score_P1_sp500_score"] == pytest.approx(0.25)
    assert joined_sc.loc[0, "miss_P1_sp500_score"] == pytest.approx(0.0)


def test_pit_sp500_membership_filter() -> None:
    t_before = pd.Timestamp("2025-02-01T21:00:00Z")
    t_mid = pd.Timestamp("2025-03-15T21:00:00Z")
    t_after = pd.Timestamp("2025-05-01T21:00:00Z")
    mem = pd.DataFrame(
        [
            {
                "symbol": "STAY",
                "start_date_utc": pd.Timestamp("2020-01-01T00:00:00Z"),
                "end_date_utc": pd.NaT,
                "sector": "Information Technology",
                "known_time": pd.Timestamp("2020-01-01T00:00:00Z"),
            },
            {
                "symbol": "ADD_REM",
                "start_date_utc": pd.Timestamp("2025-03-01T00:00:00Z"),
                "end_date_utc": pd.Timestamp("2025-04-15T00:00:00Z"),
                "sector": "Financials",
                "known_time": pd.Timestamp("2025-03-01T00:00:00Z"),
            },
        ]
    )
    rows = []
    for sym in ("STAY", "ADD_REM"):
        for ts in (t_before, t_mid, t_after):
            rows.append(
                {
                    "asset_id": sym,
                    "event_time": ts,
                    "known_time": ts,
                    "field": "close_1d",
                    "value": 100.0,
                    "source": "fake",
                }
            )
    series = pd.DataFrame(rows)
    out = build_pit_feature_table(
        series,
        run_times=[t_before, t_mid, t_after],
        assets=["STAY", "ADD_REM"],
        membership_df=mem,
        filter_sp500_pit=True,
        include_macro=False,
        allow_sealed=True,
    )
    by_rt = {rt: sorted(g["asset_id"].tolist()) for rt, g in out.groupby("run_time")}
    assert by_rt[t_before] == ["STAY"]
    assert by_rt[t_mid] == ["ADD_REM", "STAY"]
    assert by_rt[t_after] == ["STAY"]
    mid_add = out.loc[(out["run_time"] == t_mid) & (out["asset_id"] == "ADD_REM")]
    assert mid_add["sector_code"].iloc[0] == pytest.approx(40.0)


@pytest.mark.skipif(not _has_real_clean_data(), reason="Real data/clean/ or data/labels/labels.parquet missing.")
def test_real_presealed_future_perturbation_and_delay() -> None:
    series, _, membership = _load_real_presealed()
    assert series["known_time"].max() < REAL_SEALED_CUTOFF

    assets = _real_sample_equities(12)
    probe_rts = [
        pd.Timestamp("2020-06-15T21:00:01Z"),
        pd.Timestamp("2023-10-16T21:00:01Z"),
        pd.Timestamp("2025-03-03T21:00:01Z"),
    ]
    for rt in probe_rts:
        perturbed = _perturb_future_series(series, rt)
        base = build_pit_feature_table(
            series,
            run_times=[rt],
            assets=assets,
            membership_df=membership,
            include_macro=True,
            first_published_macro=True,
            max_dataset_time=REAL_DATASET_MAX_TIME,
            allow_sealed=False,
        )
        pert = build_pit_feature_table(
            perturbed,
            run_times=[rt],
            assets=assets,
            membership_df=membership,
            include_macro=True,
            first_published_macro=True,
            max_dataset_time=REAL_DATASET_MAX_TIME,
            allow_sealed=False,
        )
        _assert_frames_bit_exact(base, pert)

    # 1-day input delay check on real pre-sealed slice
    delayed = series.copy()
    delayed["known_time"] = delayed["known_time"] + pd.Timedelta(days=1)
    t_now = pd.Timestamp("2025-03-03T21:00:01Z")
    t_prev = t_now - pd.Timedelta(days=1)
    orig_prev = build_pit_feature_table(
        series,
        run_times=[t_prev],
        assets=assets,
        membership_df=membership,
        include_macro=True,
        first_published_macro=True,
        max_dataset_time=REAL_DATASET_MAX_TIME,
        allow_sealed=False,
    )
    del_now = build_pit_feature_table(
        delayed,
        run_times=[t_now],
        assets=assets,
        membership_df=membership,
        include_macro=True,
        first_published_macro=True,
        max_dataset_time=REAL_DATASET_MAX_TIME,
        allow_sealed=False,
    )
    _assert_frames_bit_exact(
        orig_prev.drop(columns=["run_time"]).reset_index(drop=True),
        del_now.drop(columns=["run_time"]).reset_index(drop=True),
    )


@pytest.mark.skipif(not _has_real_clean_data(), reason="Real data/clean/ or data/labels/labels.parquet missing.")
def test_real_presealed_shuffled_label_null_check() -> None:
    """Fit CPU Ridge & LightGBM on real pre-sealed features with shuffled labels across expanding folds."""
    series, labels, membership = _load_real_presealed()
    assert labels["label_end_time"].max() < REAL_SEALED_CUTOFF
    assert labels["run_time"].max() <= REAL_USABLE_END

    # Sample every 5th trading-day run_time (non-overlapping 5d equity horizon) across 36 D1 equities/ETFs
    eq_assets = _real_sample_equities(36)
    eq_labels = labels.loc[labels["asset_id"].isin(eq_assets) & (labels["run_time"] >= "2016-06-01T00:00:00Z")].copy()
    uniq_rts = sorted(pd.DatetimeIndex(eq_labels["run_time"]).tz_convert("UTC").unique().tolist())
    sampled_rts = uniq_rts[::5]

    joined = build_pit_feature_table(
        series,
        labels_df=eq_labels,
        run_times=sampled_rts,
        assets=eq_assets,
        membership_df=membership,
        label_name="raw_5d_return",
        include_macro=True,
        first_published_macro=True,
        max_dataset_time=REAL_DATASET_MAX_TIME,
        purge_gap_trading_days=10,
        allow_sealed=False,
    )
    joined = joined.dropna(subset=["label_value"]).reset_index(drop=True)
    assert not joined.empty
    assert joined["label_end_time"].max() < REAL_SEALED_CUTOFF

    drop_cols = {"asset_id", "run_time", "label_name", "label_value", "label_end_time"}
    feat_cols = [c for c in joined.columns if c not in drop_cols and pd.api.types.is_numeric_dtype(joined[c])]
    skip_cols = ("eps_missing_flag", "asset_class", "is_crypto_alt", "sector_code")

    splitter = ExpandingWalkForwardSplitter(
        purge_gap_trading_days=10,
        sealed_start=REAL_SEALED_CUTOFF,
    )
    # Feed usable_end explicitly as upper bound via REAL_DATASET_MAX_TIME check
    folds = splitter.split_yearly(
        pd.Series(joined["run_time"].tolist() + [REAL_DATASET_MAX_TIME]),
        min_train_years=3,
        allow_sealed=False,
    )
    assert len(folds) >= 5
    for f in folds:
        assert count_xnys_sessions_between(f.train_end, f.val_start) >= 10
        assert f.val_end < REAL_SEALED_CUTOFF

    X_all = joined[feat_cols].to_numpy(dtype=np.float64)
    y_raw = joined["label_value"].to_numpy(dtype=np.float64)
    rt_all = pd.to_datetime(joined["run_time"], utc=True)
    end_all = pd.to_datetime(joined["label_end_time"], utc=True)

    # Also compute median-centered / cross-sectional demeaned labels for drift-free directional check
    seeds = list(range(7))
    ridge_ics, ridge_accs, ridge_cs_ics, ridge_centered_accs = [], [], [], []
    lgb_ics, lgb_accs, lgb_cs_ics, lgb_centered_accs = [], [], [], []

    for seed in seeds:
        rng = np.random.default_rng(seed)
        y_shuf = rng.permutation(y_raw)

        for model_name in ("ridge", "lgb"):
            preds_list: list[np.ndarray] = []
            trues_list: list[np.ndarray] = []
            rts_list: list[pd.Series] = []
            for f in folds:
                tr_mask = (rt_all >= f.train_start) & (rt_all <= f.train_end) & (end_all < f.val_start)
                va_mask = (rt_all >= f.val_start) & (rt_all <= f.val_end)
                if tr_mask.sum() < 100 or va_mask.sum() < 20:
                    continue
                scaler = FeatureScaler(method="standard", clip_std=10.0, skip_cols=skip_cols)
                X_tr = scaler.fit_transform(
                    pd.DataFrame(X_all[tr_mask], columns=feat_cols),
                    fill_na=0.0,
                    train_times=rt_all.loc[tr_mask],
                    val_times=rt_all.loc[va_mask],
                    sealed_start=REAL_SEALED_CUTOFF,
                    max_dataset_time=REAL_DATASET_MAX_TIME,
                    allow_sealed=False,
                ).to_numpy(dtype=np.float64)
                X_va = scaler.transform(
                    pd.DataFrame(X_all[va_mask], columns=feat_cols),
                    fill_na=0.0,
                ).to_numpy(dtype=np.float64)
                y_tr = y_shuf[tr_mask]
                y_va = y_shuf[va_mask]

                if model_name == "ridge":
                    mdl = Ridge(alpha=100.0)
                    mdl.fit(X_tr, y_tr)
                    p_va = mdl.predict(X_va)
                else:
                    mdl = lgb.LGBMRegressor(
                        n_estimators=40,
                        learning_rate=0.05,
                        num_leaves=15,
                        min_child_samples=30,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        random_state=seed,
                        n_jobs=2,
                        verbose=-1,
                        device_type="cpu",
                    )
                    mdl.fit(X_tr, y_tr)
                    p_va = mdl.predict(X_va)

                preds_list.append(p_va)
                trues_list.append(y_va)
                rts_list.append(rt_all.loc[va_mask])

            yp = np.concatenate(preds_list)
            yt = np.concatenate(trues_list)
            rt_oos = pd.concat(rts_list, ignore_index=True)

            ic = float(spearmanr(yt, yp).statistic)
            nz = (yt != 0.0) & (yp != 0.0)
            dir_acc = float(np.mean(np.sign(yt[nz]) == np.sign(yp[nz])))
            # Centered (drift-removed) directional accuracy using OOS median prediction vs label sign
            yp_c = yp - np.median(yp)
            yt_c = yt - np.median(yt)
            nzc = (yt_c != 0.0) & (yp_c != 0.0)
            centered_acc = float(np.mean(np.sign(yt_c[nzc]) == np.sign(yp_c[nzc])))

            cs_df = pd.DataFrame({"rt": rt_oos, "yt": yt, "yp": yp})
            cs_vals = []
            for _, g in cs_df.groupby("rt"):
                if len(g) >= 5 and g["yt"].nunique() > 1 and g["yp"].nunique() > 1:
                    r = float(spearmanr(g["yt"], g["yp"]).statistic)
                    if np.isfinite(r):
                        cs_vals.append(r)
            cs_ic = float(np.mean(cs_vals))

            if model_name == "ridge":
                ridge_ics.append(ic)
                ridge_accs.append(dir_acc)
                ridge_cs_ics.append(cs_ic)
                ridge_centered_accs.append(centered_acc)
            else:
                lgb_ics.append(ic)
                lgb_accs.append(dir_acc)
                lgb_cs_ics.append(cs_ic)
                lgb_centered_accs.append(centered_acc)

    # Compare against unconditional positive-label base rate (equity 5d drift)
    pos_frac = float(np.mean(y_raw > 0.0))
    neg_frac = float(np.mean(y_raw < 0.0))
    maj_base_rate = max(pos_frac, neg_frac)

    print(
        f"\n[C8 Shuffled-Label Audit] rows={len(joined)}, feats={len(feat_cols)}, folds={len(folds)}, "
        f"pos_frac={pos_frac:.5f}, seeds={seeds}"
    )
    for i, seed in enumerate(seeds):
        print(
            f"  seed={seed} | Ridge: ic={ridge_ics[i]:+.5f}, cs_ic={ridge_cs_ics[i]:+.5f}, "
            f"raw_acc={ridge_accs[i]:.5f}, ctr_acc={ridge_centered_accs[i]:.5f} | "
            f"LightGBM: ic={lgb_ics[i]:+.5f}, cs_ic={lgb_cs_ics[i]:+.5f}, "
            f"raw_acc={lgb_accs[i]:.5f}, ctr_acc={lgb_centered_accs[i]:.5f}"
        )
    print(
        f"  MEAN   | Ridge: mean_ic={np.mean(ridge_ics):+.5f} (std={np.std(ridge_ics):.5f}), "
        f"cs_ic={np.mean(ridge_cs_ics):+.5f}, raw_dir_acc={np.mean(ridge_accs):.5f}, "
        f"centered_dir_acc={np.mean(ridge_centered_accs):.5f}\n"
        f"  MEAN   | LightGBM: mean_ic={np.mean(lgb_ics):+.5f} (std={np.std(lgb_ics):.5f}), "
        f"cs_ic={np.mean(lgb_cs_ics):+.5f}, raw_dir_acc={np.mean(lgb_accs):.5f}, "
        f"centered_dir_acc={np.mean(lgb_centered_accs):.5f}"
    )

    assert abs(float(np.mean(ridge_ics))) < 0.05
    assert abs(float(np.mean(lgb_ics))) < 0.05
    assert abs(float(np.mean(ridge_cs_ics))) < 0.05
    assert abs(float(np.mean(lgb_cs_ics))) < 0.05
    assert abs(float(np.mean(ridge_centered_accs)) - 0.50) < 0.05
    assert abs(float(np.mean(lgb_centered_accs)) - 0.50) < 0.05
    # Raw directional accuracy must stay strictly within 0.05 of chance / unconditional base rate
    assert abs(float(np.mean(ridge_accs)) - 0.50) < 0.05 or abs(float(np.mean(ridge_accs)) - maj_base_rate) < 0.05
    assert abs(float(np.mean(lgb_accs)) - maj_base_rate) < 0.05
